#include "chimera/model/model.hpp"
#include "model_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace chimera::model {
namespace {

std::vector<ParameterGroup> build_breakdown(const ChimeraConfig& config) {
    config.validate();
    const auto product = [](std::uint64_t a, std::uint64_t b) {
        return detail::checked_multiply_u64(a, b, "parameter count");
    };
    const auto add = [](std::uint64_t a, std::uint64_t b) {
        return detail::checked_add_u64(a, b, "parameter count");
    };
    const auto hidden = static_cast<std::uint64_t>(config.hidden_size);
    const auto intermediate = static_cast<std::uint64_t>(config.ffn_intermediate_size);
    const auto kv_width = product(config.kv_heads, config.head_dim);
    const auto layers = static_cast<std::uint64_t>(config.layer_pattern.size());
    std::uint64_t delta_layers = 0;
    std::uint64_t attention_layers = 0;
    for (const auto type : config.layer_pattern) {
        if (type == LayerType::DeltaNet) ++delta_layers;
        else if (type == LayerType::GqaSparseAttention) ++attention_layers;
        else throw std::invalid_argument("layer_pattern contains an invalid layer type");
    }
    const auto delta_projection = add(product(product(hidden, hidden), 5),
                                      product(product(hidden, config.delta_heads), 2));
    const auto delta_convolution = product(product(hidden, config.delta_kernel_size), 3);
    const auto attention_matrix = add(product(product(hidden, hidden), 2),
                                      product(product(hidden, kv_width), 2));
    std::vector<ParameterGroup> groups;
    groups.push_back({"token_embedding (tied)", product(config.vocab_size, hidden)});
    groups.push_back({"swiglu_ffn", product(product(layers, 3), product(hidden, intermediate))});
    groups.push_back({"deltanet_blocks", product(delta_layers, add(delta_projection, delta_convolution))});
    groups.push_back({"gqa_blocks", product(attention_layers, attention_matrix)});
    groups.push_back({"rmsnorm_scales", product(add(product(layers, 2), 1), hidden)});
    groups.push_back({"memory_controller", add(add(hidden, 3), product(layers, 3))});
    groups.push_back({"engram_bigram_table", product(config.engram_bigram_rows, config.engram_factor_size)});
    groups.push_back({"engram_trigram_table", product(config.engram_trigram_rows, config.engram_factor_size)});
    groups.push_back({"engram_projection", product(config.engram_factor_size, hidden)});
    return groups;
}

std::uint64_t validated_parameter_count(const ChimeraConfig& config) {
    std::uint64_t total = 0;
    for (const auto& group : build_breakdown(config)) {
        total = detail::checked_add_u64(total, group.parameters, "parameter count");
    }
    return total;
}

ChimeraConfig validate_model_allocation(ChimeraConfig config,
                                        std::uint64_t maximum_parameter_bytes) {
    config.validate();
    const auto parameters = validated_parameter_count(config);
    if (parameters > maximum_parameter_bytes / sizeof(float)) {
        throw std::length_error("model parameter allocation budget exceeded: requires " +
            std::to_string(parameters * sizeof(float)) + " bytes of CPU FP32 parameter storage");
    }
    return config;
}

} // namespace

std::vector<ParameterGroup> parameter_breakdown(const ChimeraConfig& config) {
    return build_breakdown(config);
}

std::uint64_t parameter_count_from_config(const ChimeraConfig& config) {
    return validated_parameter_count(config);
}

MemoryController::MemoryController(ParameterStore& store, std::size_t hidden_size,
                                   std::size_t layer_count)
    : hidden_size_(hidden_size), layer_count_(layer_count),
      scorer_(store.add_uniform("controller.scorer", {hidden_size},
                               1.0F / std::sqrt(static_cast<float>(hidden_size)))),
      slopes_(store.add_constant("controller.slopes", {3}, 1.0F)),
      base_logits_(store.add_constant("controller.layer_logits", {layer_count, 3}, 0.0F)) {
    if (hidden_size_ == 0 || layer_count_ == 0) throw std::invalid_argument("controller dimensions must be positive");
}

tensor::Tensor MemoryController::gates(const tensor::Tensor& normalized_input,
                                       std::size_t layer_index) const {
    if (layer_index >= layer_count_) throw std::out_of_range("controller layer index out of range");
    if (normalized_input.rank() != 2 || normalized_input.shape()[1] != hidden_size_) {
        throw std::invalid_argument("controller input must be [rows, hidden]");
    }
    const auto rows = normalized_input.shape()[0];
    const auto x = normalized_input.data();
    const auto scorer = scorer_->value.data();
    const auto slopes = slopes_->value.data();
    const auto offsets = base_logits_->value.data();
    const float score_scale = 1.0F / std::sqrt(static_cast<float>(hidden_size_));
    tensor::Tensor output = tensor::Tensor::zeros({rows, 3});
    auto result = output.mutable_data();
    for (std::size_t row = 0; row < rows; ++row) {
        float score = 0.0F;
        for (std::size_t d = 0; d < hidden_size_; ++d) score += x[row * hidden_size_ + d] * scorer[d];
        score *= score_scale;
        for (std::size_t component = 0; component < 3; ++component) {
            result[row * 3 + component] = detail::sigmoid(
                slopes[component] * score + offsets[layer_index * 3 + component]);
        }
    }
    return output;
}

ChimeraModel::Block::Block(LayerType layer_type, ParameterStore& store,
                           const ChimeraConfig& config, std::size_t layer_index)
    : type(layer_type),
      norm1(store, "layers." + std::to_string(layer_index) + ".norm1",
            config.hidden_size, config.rms_epsilon),
      norm2(store, "layers." + std::to_string(layer_index) + ".norm2",
            config.hidden_size, config.rms_epsilon),
      ffn(store, "layers." + std::to_string(layer_index) + ".ffn",
          config.hidden_size, config.ffn_intermediate_size) {
    const auto prefix = "layers." + std::to_string(layer_index);
    if (type == LayerType::DeltaNet) deltanet = std::make_unique<DeltaNetLayer>(store, prefix + ".deltanet", config);
    else attention = std::make_unique<SparseGqaAttention>(store, prefix + ".attention", config);
}

ChimeraModel::ChimeraModel(ChimeraConfig config, std::uint64_t seed,
                           std::uint64_t maximum_parameter_bytes)
    : config_(validate_model_allocation(std::move(config), maximum_parameter_bytes)), store_(seed),
      embedding_(), engram_(store_, config_),
      controller_(store_, config_.hidden_size, config_.layer_pattern.size()),
      final_norm_(store_, "final_norm", config_.hidden_size, config_.rms_epsilon) {
    const auto expected = parameter_count_from_config(config_);
    const auto embedding_limit = std::sqrt(6.0F / static_cast<float>(config_.vocab_size + config_.hidden_size));
    embedding_ = store_.add_uniform("token_embedding", {config_.vocab_size, config_.hidden_size}, embedding_limit);
    blocks_.reserve(config_.layer_pattern.size());
    for (std::size_t layer = 0; layer < config_.layer_pattern.size(); ++layer) {
        blocks_.emplace_back(config_.layer_pattern[layer], store_, config_, layer);
    }
    if (store_.count_parameters() != expected) {
        throw std::logic_error("instantiated parameter count does not match config-derived parameter count");
    }
}

tensor::Tensor ChimeraModel::forward(
    const std::vector<std::vector<std::uint32_t>>& tokens) const {
    if (tokens.empty()) throw std::invalid_argument("model forward requires a non-empty batch");
    std::size_t sequence = 0;
    std::vector<std::size_t> lengths;
    lengths.reserve(tokens.size());
    for (const auto& row : tokens) {
        if (row.size() > config_.context_length) throw std::invalid_argument("input exceeds configured context length");
        for (const auto id : row) if (id >= config_.vocab_size) throw std::out_of_range("token ID exceeds vocabulary");
        lengths.push_back(row.size());
        sequence = std::max(sequence, row.size());
    }
    if (sequence == 0) throw std::invalid_argument("model forward requires at least one token in the batch");
    const auto batch = tokens.size();
    tensor::Tensor hidden = tensor::Tensor::zeros({batch, sequence, config_.hidden_size});
    auto h_data = hidden.mutable_data();
    const auto embedding = embedding_->value.data();
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t pos = 0; pos < lengths[b]; ++pos) {
            const auto source = static_cast<std::size_t>(tokens[b][pos]) * config_.hidden_size;
            const auto destination = (b * sequence + pos) * config_.hidden_size;
            std::copy_n(embedding.begin() + static_cast<std::ptrdiff_t>(source), config_.hidden_size,
                        h_data.begin() + static_cast<std::ptrdiff_t>(destination));
        }
    }
    const auto memory = engram_.lookup(tokens);
    for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
        const auto& block = blocks_[layer];
        auto normalized = block.norm1.forward(hidden.reshape({batch * sequence, config_.hidden_size}));
        auto gates = controller_.gates(normalized, layer);
        tensor::Tensor mixed;
        if (block.type == LayerType::DeltaNet) {
            DeltaNetState state(batch, config_.delta_heads, config_.head_dim,
                                config_.delta_kernel_size, config_.hidden_size);
            auto recurrent = block.deltanet->forward(
                normalized.reshape({batch, sequence, config_.hidden_size}), state, lengths);
            mixed = recurrent;
        } else {
            mixed = block.attention->forward(
                normalized.reshape({batch, sequence, config_.hidden_size}), lengths);
        }
        const auto hidden_data = hidden.data();
        const auto memory_data = memory.data();
        const auto mixed_data = mixed.data();
        const auto gate_data = gates.data();
        auto updated = tensor::Tensor::zeros({batch * sequence, config_.hidden_size});
        auto updated_data = updated.mutable_data();
        for (std::size_t row = 0; row < batch * sequence; ++row) {
            const std::size_t b = row / sequence;
            const std::size_t pos = row % sequence;
            if (pos >= lengths[b]) continue;
            const float memory_gate = gate_data[row * 3];
            const float mixer_gate = gate_data[row * 3 + 1];
            for (std::size_t d = 0; d < config_.hidden_size; ++d) {
                const auto index = row * config_.hidden_size + d;
                updated_data[index] = hidden_data[index] + memory_gate * memory_data[index] + mixer_gate * mixed_data[index];
            }
        }
        auto ff_input = block.norm2.forward(updated);
        auto ffn = block.ffn.forward(ff_input);
        const auto ffn_data = ffn.data();
        const auto ffn_gates = controller_.gates(ff_input, layer);
        const auto ffn_gate_data = ffn_gates.data();
        for (std::size_t row = 0; row < batch * sequence; ++row) {
            const std::size_t b = row / sequence;
            const std::size_t pos = row % sequence;
            if (pos >= lengths[b]) continue;
            const float ffn_gate = ffn_gate_data[row * 3 + 2];
            for (std::size_t d = 0; d < config_.hidden_size; ++d) {
                const auto index = row * config_.hidden_size + d;
                updated_data[index] += ffn_gate * ffn_data[index];
            }
        }
        hidden = updated.reshape({batch, sequence, config_.hidden_size});
    }
    return final_norm_.forward(hidden.reshape({batch * sequence, config_.hidden_size}))
        .reshape({batch, sequence, config_.hidden_size});
}

DecodeState ChimeraModel::make_decode_state(std::size_t batch,
                                            std::size_t kv_capacity) const {
    if (batch == 0) throw std::invalid_argument("decode state batch must be positive");
    const auto capacity = kv_capacity == 0 ? config_.context_length : kv_capacity;
    DecodeState state;
    state.batch = batch;
    state.position.assign(batch, 0);
    state.recent.assign(batch, std::vector<std::uint32_t>{});
    for (const auto& block : blocks_) {
        if (block.type == LayerType::DeltaNet) {
            state.deltanet.emplace_back(batch, config_.delta_heads, config_.head_dim,
                                        config_.delta_kernel_size, config_.hidden_size);
        } else {
            state.caches.emplace_back(batch, config_.kv_heads, config_.head_dim, capacity);
        }
    }
    return state;
}

tensor::Tensor ChimeraModel::forward_step(const std::vector<std::uint32_t>& tokens,
                                          DecodeState& state) const {
    if (tokens.empty()) throw std::invalid_argument("decode step requires at least one token");
    const auto batch = tokens.size();
    if (state.batch != batch || state.position.size() != batch || state.recent.size() != batch) {
        throw std::invalid_argument("decode state batch does not match the token batch");
    }
    // The blocking limit is the KV cache, not the training context: the cache is a ring
    // buffer and the attention layer skips positions it has already evicted, so a larger
    // --kv-capacity can legitimately run past the length the model was trained on.
    const auto limit = state.caches.empty()
                           ? std::max(config_.context_length, config_.target_context_length)
                           : state.caches.front().capacity();
    const auto position = state.position[0];
    for (std::size_t row = 0; row < batch; ++row) {
        if (tokens[row] >= config_.vocab_size) {
            throw std::out_of_range("decode token ID exceeds vocabulary");
        }
        if (state.position[row] != position) {
            throw std::invalid_argument("decode rows must advance at the same absolute position");
        }
        if (position >= limit) {
            throw std::out_of_range("decode position exceeds the configured context length");
        }
    }

    const auto hidden_size = config_.hidden_size;
    tensor::Tensor hidden = tensor::Tensor::zeros({batch, hidden_size});
    {
        auto values = hidden.mutable_data();
        const auto embedding = embedding_->value.data();
        for (std::size_t row = 0; row < batch; ++row) {
            const auto source = static_cast<std::size_t>(tokens[row]) * hidden_size;
            std::copy_n(embedding.begin() + static_cast<std::ptrdiff_t>(source), hidden_size,
                        values.begin() + static_cast<std::ptrdiff_t>(row * hidden_size));
        }
    }
    tensor::Tensor memory = tensor::Tensor::zeros({batch, hidden_size});
    {
        auto values = memory.mutable_data();
        for (std::size_t row = 0; row < batch; ++row) {
            const auto contribution = engram_.lookup_context(
                std::span<const std::uint32_t>(state.recent[row].data(), state.recent[row].size()));
            std::copy(contribution.data().begin(), contribution.data().end(),
                      values.begin() + static_cast<std::ptrdiff_t>(row * hidden_size));
        }
    }

    std::size_t delta_index = 0;
    std::size_t attention_index = 0;
    const bool profiling = profile.enabled;
    using ProfileClock = std::chrono::steady_clock;
    auto mark = [&](double& slot, ProfileClock::time_point& since) {
        const auto now = ProfileClock::now();
        slot += std::chrono::duration<double>(now - since).count();
        since = now;
    };
    ProfileClock::time_point stamp = ProfileClock::now();
    for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
        const auto& block = blocks_[layer];
        const auto normalized = block.norm1.forward(hidden);
        if (profiling) mark(profile.norm1, stamp);
        const auto gates = controller_.gates(normalized, layer);
        if (profiling) mark(profile.gates1, stamp);
        tensor::Tensor mixed;
        if (block.type == LayerType::DeltaNet) {
            if (delta_index >= state.deltanet.size()) {
                throw std::logic_error("decode state is missing a DeltaNet recurrent state");
            }
            mixed = block.deltanet->forward(normalized.reshape({batch, 1, hidden_size}),
                                            state.deltanet[delta_index++])
                        .reshape({batch, hidden_size});
        } else {
            if (attention_index >= state.caches.size()) {
                throw std::logic_error("decode state is missing a KV cache");
            }
            mixed = block.attention->forward_step(normalized,
                                                  state.caches[attention_index++], position);
        }
        if (profiling) mark(profile.mixer, stamp);
        const auto hidden_data = hidden.data();
        const auto memory_data = memory.data();
        const auto mixed_data = mixed.data();
        const auto gate_data = gates.data();
        tensor::Tensor updated = tensor::Tensor::zeros({batch, hidden_size});
        auto updated_data = updated.mutable_data();
        for (std::size_t row = 0; row < batch; ++row) {
            const float memory_gate = gate_data[row * 3];
            const float mixer_gate = gate_data[row * 3 + 1];
            for (std::size_t d = 0; d < hidden_size; ++d) {
                const auto index = row * hidden_size + d;
                updated_data[index] = hidden_data[index] + memory_gate * memory_data[index] +
                                      mixer_gate * mixed_data[index];
            }
        }
        const auto ff_input = block.norm2.forward(updated);
        if (profiling) mark(profile.norm2, stamp);
        const auto ffn = block.ffn.forward(ff_input);
        if (profiling) mark(profile.ffn, stamp);
        const auto ffn_gates = controller_.gates(ff_input, layer);
        if (profiling) mark(profile.gates2, stamp);
        const auto ffn_data = ffn.data();
        const auto ffn_gate_data = ffn_gates.data();
        for (std::size_t row = 0; row < batch; ++row) {
            const float ffn_gate = ffn_gate_data[row * 3 + 2];
            for (std::size_t d = 0; d < hidden_size; ++d) {
                updated_data[row * hidden_size + d] += ffn_gate * ffn_data[row * hidden_size + d];
            }
        }
        if (profiling) {
            mark(profile.mix, stamp);
            ++profile.calls;
        }
        hidden = updated;
    }

    auto normalized = final_norm_.forward(hidden);
    for (std::size_t row = 0; row < batch; ++row) {
        auto& recent = state.recent[row];
        recent.push_back(tokens[row]);
        if (recent.size() > 3) recent.erase(recent.begin());
        ++state.position[row];
    }
    ++state.steps;
    return normalized;
}

tensor::Tensor ChimeraModel::project_logits(const tensor::Tensor& hidden) const {
    if (hidden.rank() != 2 || hidden.shape()[1] != config_.hidden_size) {
        throw std::invalid_argument("project_logits expects a [rows, hidden] tensor");
    }
    if (!output_weights_) {
        output_weights_ = embedding_->value.transpose(0, 1).contiguous();
    }
    return backend::cpu::matmul(hidden, *output_weights_);
}

std::uint64_t ChimeraModel::count_parameters() const {
    return store_.count_parameters();
}

} // namespace chimera::model
