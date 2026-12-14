#include "chimera/train/trainable_model.hpp"

#include "train_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace chimera::train {
namespace {

using autograd::Tape;
using autograd::Value;

void validate_batch(const model::ChimeraConfig& config,
                    const std::vector<std::vector<std::uint32_t>>& inputs,
                    const std::vector<std::vector<std::int64_t>>& targets,
                    Layout& layout) {
    if (inputs.empty()) throw std::invalid_argument("training forward requires a non-empty batch");
    if (targets.size() != inputs.size()) {
        throw std::invalid_argument("training targets must have one row per input row");
    }
    layout.batch = inputs.size();
    layout.lengths.clear();
    layout.lengths.reserve(inputs.size());
    for (std::size_t b = 0; b < inputs.size(); ++b) {
        const auto& row = inputs[b];
        if (row.empty()) throw std::invalid_argument("training rows must contain at least one token");
        if (row.size() > config.context_length) {
            throw std::invalid_argument("training row exceeds the configured context length");
        }
        for (const auto id : row) {
            if (id >= config.vocab_size) throw std::out_of_range("training token ID exceeds vocabulary");
        }
        if (targets[b].size() != row.size()) {
            throw std::invalid_argument("each target row must match its input row length");
        }
        for (const auto target : targets[b]) {
            if (target < -1) {
                throw std::invalid_argument("target -1 marks an ignored label; smaller values are invalid");
            }
            if (target >= static_cast<std::int64_t>(config.vocab_size)) {
                throw std::out_of_range("target ID exceeds vocabulary");
            }
        }
        layout.sequence = std::max(layout.sequence, row.size());
        layout.lengths.push_back(row.size());
    }
}

template<class Lookup>
Value run_layer(Tape& tape, Value hidden, Value memory, const model::ChimeraConfig& config,
                const Layout& layout, std::size_t layer, const Lookup& get) {
    const auto prefix = "layers." + std::to_string(layer) + ".";
    auto normalized = tape.rms_norm(hidden, get(prefix + "norm1"), config.rms_epsilon);
    auto gates = ops::controller_gates(tape, normalized, get("controller.scorer"),
                                       get("controller.slopes"),
                                       get("controller.layer_logits"), layer);
    Value mixed;
    if (config.layer_pattern[layer] == model::LayerType::DeltaNet) {
        const auto delta = prefix + "deltanet.";
        auto query = tape.matmul(normalized, get(delta + "q"));
        auto key = tape.matmul(normalized, get(delta + "k"));
        auto value = tape.matmul(normalized, get(delta + "v"));
        auto gate = tape.matmul(normalized, get(delta + "z"));
        auto beta = tape.matmul(normalized, get(delta + "beta"));
        auto decay = tape.matmul(normalized, get(delta + "decay"));
        auto convolved_query = ops::causal_conv(tape, query, get(delta + "q_conv"), layout);
        auto convolved_key = ops::causal_conv(tape, key, get(delta + "k_conv"), layout);
        auto convolved_value = ops::causal_conv(tape, value, get(delta + "v_conv"), layout);
        auto recurrent = ops::deltanet(tape, convolved_query, convolved_key,
                                       convolved_value, gate, beta, decay,
                                       config.delta_heads, config.head_dim, layout);
        mixed = tape.matmul(recurrent, get(delta + "o"));
    } else {
        const auto attention = prefix + "attention.";
        auto query = tape.matmul(normalized, get(attention + "q"));
        auto key = tape.matmul(normalized, get(attention + "k"));
        auto value = tape.matmul(normalized, get(attention + "v"));
        auto rotated_query = ops::rope(tape, query, config.attention_heads,
                                       config.head_dim, config.rope_theta, layout);
        auto rotated_key = ops::rope(tape, key, config.kv_heads, config.head_dim,
                                     config.rope_theta, layout);
        auto context = ops::gqa_attention(tape, rotated_query, rotated_key, value,
                                          config, layout);
        mixed = tape.matmul(context, get(attention + "o"));
    }
    auto updated = ops::residual_mix(tape, hidden, memory, mixed, gates, 0, 1);
    auto feed_forward_input = tape.rms_norm(updated, get(prefix + "norm2"),
                                            config.rms_epsilon);
    auto feed_forward_gate = tape.matmul(feed_forward_input, get(prefix + "ffn.gate"));
    auto feed_forward_up = tape.matmul(feed_forward_input, get(prefix + "ffn.up"));
    auto activated = tape.silu(feed_forward_gate);
    auto product = tape.multiply(activated, feed_forward_up);
    auto feed_forward_output = tape.matmul(product, get(prefix + "ffn.down"));
    auto feed_forward_gates = ops::controller_gates(
        tape, feed_forward_input, get("controller.scorer"), get("controller.slopes"),
        get("controller.layer_logits"), layer);
    return ops::residual_mix(tape, updated, feed_forward_output,
                               feed_forward_gates, 2);
}

} // namespace

TrainableChimera::TrainableChimera(model::ChimeraConfig config, std::uint64_t seed,
                                   std::uint64_t maximum_parameter_bytes)
    : model_(std::move(config), seed, maximum_parameter_bytes) {
    parameters_ = model_.parameters();
    index_.reserve(parameters_.size());
    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        index_.emplace(parameters_[i]->name, i);
    }
}

const model::ParameterPtr& TrainableChimera::parameter(const std::string& name) const {
    const auto entry = index_.find(name);
    if (entry == index_.end()) {
        throw std::out_of_range("no trainable parameter named " + name);
    }
    return parameters_[entry->second];
}

Layout TrainableChimera::layout_for(
    const std::vector<std::vector<std::uint32_t>>& inputs) const {
    Layout layout;
    if (inputs.empty()) throw std::invalid_argument("layout requires a non-empty batch");
    layout.batch = inputs.size();
    layout.lengths.reserve(inputs.size());
    for (const auto& row : inputs) {
        if (row.empty()) throw std::invalid_argument("layout rows must be non-empty");
        if (row.size() > config().context_length) {
            throw std::invalid_argument("layout row exceeds the configured context length");
        }
        layout.sequence = std::max(layout.sequence, row.size());
        layout.lengths.push_back(row.size());
    }
    return layout;
}

TrainableChimera::Forward TrainableChimera::forward(
    Tape& tape, const std::vector<std::vector<std::uint32_t>>& inputs,
    const std::vector<std::vector<std::int64_t>>& targets, bool checkpoint_layers,
    const std::vector<std::vector<float>>& loss_mask) const {
    const auto& config = this->config();
    Layout layout;
    validate_batch(config, inputs, targets, layout);
    if (!loss_mask.empty()) {
        if (loss_mask.size() != inputs.size()) {
            throw std::invalid_argument("loss mask must have one row per input row");
        }
        for (std::size_t b = 0; b < inputs.size(); ++b) {
            if (loss_mask[b].size() != inputs[b].size()) {
                throw std::invalid_argument("each loss-mask row must match its target row length");
            }
            for (const auto weight : loss_mask[b]) {
                if (!std::isfinite(weight) || weight < 0.0F) {
                    throw std::invalid_argument(
                        "loss-mask values must be finite and non-negative");
                }
            }
        }
    }
    const auto rows = layout.rows();
    const auto hidden_size = config.hidden_size;

    std::vector<Value> values;
    values.reserve(parameters_.size());
    std::unordered_map<const model::Parameter*, Value> bound;
    bound.reserve(parameters_.size());
    for (const auto& parameter : parameters_) {
        auto value = tape.variable(parameter->value);
        bound.emplace(parameter.get(), value);
        values.push_back(value);
    }
    const auto get = [&](const std::string& name) -> Value {
        const auto entry = index_.find(name);
        if (entry == index_.end()) {
            throw std::logic_error("trainable model is missing parameter " + name);
        }
        return bound.at(parameters_[entry->second].get());
    };

    std::vector<std::uint32_t> ids(rows, 0);
    std::vector<bool> valid(rows, false);
    for (std::size_t b = 0; b < layout.batch; ++b) {
        for (std::size_t pos = 0; pos < layout.lengths[b]; ++pos) {
            const auto row = b * layout.sequence + pos;
            ids[row] = inputs[b][pos];
            valid[row] = true;
        }
    }

    auto hidden = ops::mask_rows(tape, ops::embedding(tape, get("token_embedding"), ids), valid);
    auto features = ops::engram_features(tape, get("engram.bigram_table"),
                                         get("engram.trigram_table"), inputs, config, layout);
    auto memory = tape.matmul(features, get("engram.projection"));

    for (std::size_t layer = 0; layer < config.layer_pattern.size(); ++layer) {
        if (!checkpoint_layers) {
            hidden = run_layer(tape, hidden, memory, config, layout, layer, get);
            continue;
        }
        // Capture stable names and indices only. The local tape is rebuilt from
        // the same hidden state, Engram projection and trainable inputs.
        std::vector<Value> leaves{hidden, memory};
        std::unordered_map<std::string, std::size_t> slots;
        const auto prefix = "layers." + std::to_string(layer) + ".";
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            const auto& name = parameters_[i]->name;
            if (name.starts_with(prefix) || name.starts_with("controller.")) {
                slots.emplace(name, leaves.size());
                leaves.push_back(values[i]);
            }
        }
        hidden = tape.checkpoint(leaves,
            [config, layout, layer, slots = std::move(slots)](Tape& local, std::span<const Value> v) {
                return run_layer(local, v[0], v[1], config, layout, layer,
                    [&](const std::string& name) { return v[slots.at(name)]; });
            });
    }

    auto final_hidden = tape.rms_norm(hidden, get("final_norm"), config.rms_epsilon);
    auto logits = ops::matmul_transpose_b(tape, final_hidden, get("token_embedding"));
    std::vector<std::int64_t> flat_targets(rows, -1);
    std::vector<float> flat_weights;
    if (!loss_mask.empty()) flat_weights.assign(rows, 0.0F);
    for (std::size_t b = 0; b < layout.batch; ++b) {
        for (std::size_t pos = 0; pos < layout.lengths[b]; ++pos) {
            const auto row = b * layout.sequence + pos;
            flat_targets[row] = targets[b][pos];
            if (!flat_weights.empty()) flat_weights[row] = loss_mask[b][pos];
        }
    }
    auto loss = tape.cross_entropy(logits, flat_targets, -1, flat_weights);
    (void)hidden_size;
    return Forward{loss, logits, std::move(values)};
}

} // namespace chimera::train
