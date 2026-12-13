#include "chimera/model/model.hpp"
#include "model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace chimera::model {
namespace {

std::size_t checked_state_size(std::size_t batch, std::size_t heads,
                               std::size_t head_dim, std::size_t kernel_size,
                               std::size_t hidden_size) {
    if (batch == 0 || heads == 0 || head_dim == 0 || hidden_size == 0 || kernel_size < 2) {
        throw std::invalid_argument("DeltaNet state dimensions must be positive; kernel size must be at least two");
    }
    if (detail::checked_multiply(heads, head_dim, "DeltaNet state") != hidden_size) {
        throw std::invalid_argument("DeltaNet hidden size must equal heads times head dimension");
    }
    return detail::checked_multiply(detail::checked_multiply(detail::checked_multiply(batch, heads, "DeltaNet state"),
                                    head_dim, "DeltaNet state"), head_dim, "DeltaNet state");
}

std::size_t checked_history_size(std::size_t batch, std::size_t hidden_size,
                                 std::size_t kernel_size) {
    return detail::checked_multiply(
        detail::checked_multiply(batch, hidden_size, "DeltaNet convolution history"),
        kernel_size - 1, "DeltaNet convolution history");
}

std::size_t recurrent_index(const DeltaNetState& state, std::size_t batch,
                            std::size_t head, std::size_t key, std::size_t value) {
    return ((((batch * state.heads + head) * state.head_dim + key) * state.head_dim) + value);
}

std::size_t history_index(const DeltaNetState& state, std::size_t batch,
                          std::size_t channel, std::size_t age) {
    return ((batch * state.hidden_size + channel) * (state.kernel_size - 1) + age);
}

void validate_lengths(const std::vector<std::size_t>& lengths, std::size_t batch,
                      std::size_t sequence) {
    if (!lengths.empty() && lengths.size() != batch) {
        throw std::invalid_argument("valid_lengths must have one entry per batch row");
    }
    for (const auto length : lengths) {
        if (length > sequence) throw std::invalid_argument("valid sequence length exceeds input width");
    }
}

// Adjacent-pair RoPE applied at one absolute position. Shared by the full-sequence
// path and the cached single-token path so both rotate identically.
void rope_row(float* queries, float* keys, const ChimeraConfig& config,
              std::size_t position) {
    const auto rotate = [&](float* base, std::size_t head_dim) {
        for (std::size_t pair = 0; pair + 1 < head_dim; pair += 2) {
            const double angle = static_cast<double>(position) /
                std::pow(config.rope_theta, static_cast<double>(pair) /
                                              static_cast<double>(head_dim));
            const float cosine = static_cast<float>(std::cos(angle));
            const float sine = static_cast<float>(std::sin(angle));
            const float even = base[pair];
            const float odd = base[pair + 1];
            base[pair] = even * cosine - odd * sine;
            base[pair + 1] = even * sine + odd * cosine;
        }
    };
    for (std::size_t head = 0; head < config.attention_heads; ++head) {
        rotate(queries + head * config.head_dim, config.head_dim);
    }
    for (std::size_t head = 0; head < config.kv_heads; ++head) {
        rotate(keys + head * config.head_dim, config.head_dim);
    }
}

void apply_rope(tensor::Tensor& q, tensor::Tensor& k, const ChimeraConfig& config,
                std::size_t batch, std::size_t sequence,
                const std::vector<std::size_t>& lengths) {
    const auto queries = q.mutable_data();
    auto keys = k.mutable_data();
    const auto kv_width = config.kv_heads * config.head_dim;
    for (std::size_t b = 0; b < batch; ++b) {
        const auto valid = lengths.empty() ? sequence : lengths[b];
        for (std::size_t pos = 0; pos < valid; ++pos) {
            rope_row(queries.data() + (b * sequence + pos) * config.hidden_size,
                     keys.data() + (b * sequence + pos) * kv_width, config, pos);
        }
    }
}

} // namespace

void attention_key_positions(const ChimeraConfig& config, std::size_t query_position,
                             std::vector<std::size_t>& output) {
    output.clear();
    output.reserve(config.local_attention_window +
                   config.historical_attention_blocks.size() * config.historical_block_size);
    const auto start = query_position + 1 > config.local_attention_window
        ? query_position + 1 - config.local_attention_window : 0;
    for (std::size_t pos = start; pos <= query_position; ++pos) output.push_back(pos);
    for (const auto block : config.historical_attention_blocks) {
        const auto block_start = block * config.historical_block_size;
        const auto block_end = std::min(block_start + config.historical_block_size,
                                        query_position + 1);
        for (std::size_t pos = block_start; pos < block_end; ++pos) {
            if (query_position - pos < config.local_attention_window) continue;
            output.push_back(pos);
        }
    }
    std::sort(output.begin(), output.end());
    output.erase(std::unique(output.begin(), output.end()), output.end());
}

DeltaNetState::DeltaNetState(std::size_t batch_size, std::size_t head_count,
                             std::size_t width, std::size_t kernel,
                             std::size_t hidden)
    : batch(batch_size), heads(head_count), head_dim(width), kernel_size(kernel),
      hidden_size(hidden),
      recurrent(checked_state_size(batch_size, head_count, width, kernel, hidden), 0.0F),
      q_history(checked_history_size(batch_size, hidden, kernel), 0.0F),
      k_history(checked_history_size(batch_size, hidden, kernel), 0.0F),
      v_history(checked_history_size(batch_size, hidden, kernel), 0.0F) {}

void DeltaNetState::reset() {
    std::fill(recurrent.begin(), recurrent.end(), 0.0F);
    std::fill(q_history.begin(), q_history.end(), 0.0F);
    std::fill(k_history.begin(), k_history.end(), 0.0F);
    std::fill(v_history.begin(), v_history.end(), 0.0F);
}

std::vector<std::byte> DeltaNetState::serialize() const {
    constexpr std::uint64_t magic = 0x4348494D53544154ULL;
    constexpr std::uint32_t version = 1;
    std::vector<std::byte> result;
    const auto append = [&](const auto& value) {
        const auto* bytes = reinterpret_cast<const std::byte*>(&value);
        result.insert(result.end(), bytes, bytes + sizeof(value));
    };
    append(magic);
    append(version);
    const std::uint64_t dims[] = {batch, heads, head_dim, kernel_size, hidden_size};
    for (const auto dim : dims) append(dim);
    const auto append_float_vector = [&](const std::vector<float>& values) {
        const std::uint64_t count = values.size();
        append(count);
        const auto* bytes = reinterpret_cast<const std::byte*>(values.data());
        result.insert(result.end(), bytes, bytes + values.size() * sizeof(float));
    };
    append_float_vector(recurrent);
    append_float_vector(q_history);
    append_float_vector(k_history);
    append_float_vector(v_history);
    return result;
}

DeltaNetState DeltaNetState::deserialize(std::span<const std::byte> bytes) {
    std::size_t offset = 0;
    const auto read = [&](auto& value) {
        if (offset + sizeof(value) > bytes.size()) throw std::invalid_argument("truncated DeltaNet state");
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        offset += sizeof(value);
    };
    std::uint64_t magic = 0;
    std::uint32_t version = 0;
    read(magic);
    read(version);
    if (magic != 0x4348494D53544154ULL || version != 1) {
        throw std::invalid_argument("unsupported DeltaNet state format");
    }
    std::uint64_t dims[5]{};
    for (auto& dim : dims) read(dim);
    for (const auto dim : dims) {
        if (dim > std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("DeltaNet state dimensions overflow");
    }
    DeltaNetState state(static_cast<std::size_t>(dims[0]), static_cast<std::size_t>(dims[1]),
                        static_cast<std::size_t>(dims[2]), static_cast<std::size_t>(dims[3]),
                        static_cast<std::size_t>(dims[4]));
    const auto read_float_vector = [&](std::vector<float>& values) {
        std::uint64_t count = 0;
        read(count);
        if (count != values.size()) throw std::invalid_argument("DeltaNet state vector size mismatch");
        const auto byte_count = detail::checked_multiply(values.size(), sizeof(float), "DeltaNet state bytes");
        if (byte_count > bytes.size() - offset) throw std::invalid_argument("truncated DeltaNet state data");
        if (byte_count != 0) std::memcpy(values.data(), bytes.data() + offset, byte_count);
        offset += byte_count;
    };
    read_float_vector(state.recurrent);
    read_float_vector(state.q_history);
    read_float_vector(state.k_history);
    read_float_vector(state.v_history);
    if (offset != bytes.size()) throw std::invalid_argument("trailing bytes in DeltaNet state");
    return state;
}

DeltaNetLayer::DeltaNetLayer(ParameterStore& store, std::string name,
                             const ChimeraConfig& config)
    : config_(detail::validated_config(config)),
      query_(store, name + ".q", config.hidden_size, config.hidden_size),
      key_(store, name + ".k", config.hidden_size, config.hidden_size),
      value_(store, name + ".v", config.hidden_size, config.hidden_size),
      gate_(store, name + ".z", config.hidden_size, config.hidden_size),
      output_(store, name + ".o", config.hidden_size, config.hidden_size),
      beta_(store, name + ".beta", config.hidden_size, config.delta_heads),
      decay_(store, name + ".decay", config.hidden_size, config.delta_heads),
      query_conv_(store.add_constant(name + ".q_conv", {config.hidden_size, config.delta_kernel_size},
                                     1.0F / static_cast<float>(config.delta_kernel_size))),
      key_conv_(store.add_constant(name + ".k_conv", {config.hidden_size, config.delta_kernel_size},
                                   1.0F / static_cast<float>(config.delta_kernel_size))),
      value_conv_(store.add_constant(name + ".v_conv", {config.hidden_size, config.delta_kernel_size},
                                     1.0F / static_cast<float>(config.delta_kernel_size))) {
    config_.validate();
}

tensor::Tensor DeltaNetLayer::forward(const tensor::Tensor& input, DeltaNetState& state,
                                      const std::vector<std::size_t>& valid_lengths) const {
    if (input.rank() != 3 || input.shape()[2] != config_.hidden_size) {
        throw std::invalid_argument("DeltaNet input must have shape [batch, sequence, hidden]");
    }
    const auto batch = input.shape()[0];
    const auto sequence = input.shape()[1];
    if (batch == 0 || sequence == 0) throw std::invalid_argument("DeltaNet input batch and sequence must be non-empty");
    if (state.batch != batch || state.heads != config_.delta_heads ||
        state.head_dim != config_.head_dim || state.kernel_size != config_.delta_kernel_size ||
        state.hidden_size != config_.hidden_size) {
        throw std::invalid_argument("DeltaNet recurrent state shape does not match layer/input");
    }
    validate_lengths(valid_lengths, batch, sequence);

    tensor::Tensor flat = input.reshape({batch * sequence, config_.hidden_size});
    auto q = query_.forward(flat);
    auto k = key_.forward(flat);
    auto v = value_.forward(flat);
    auto z = gate_.forward(flat);
    auto beta = beta_.forward(flat);
    auto decay = decay_.forward(flat);
    const auto q_coeff = query_conv_->value.data();
    const auto k_coeff = key_conv_->value.data();
    const auto v_coeff = value_conv_->value.data();
    const std::vector<float> q_projected(q.data().begin(), q.data().end());
    const std::vector<float> k_projected(k.data().begin(), k.data().end());
    const std::vector<float> v_projected(v.data().begin(), v.data().end());
    auto q_values = q.mutable_data();
    auto k_values = k.mutable_data();
    auto v_values = v.mutable_data();
    const auto hidden = config_.hidden_size;
    const auto kernel = config_.delta_kernel_size;

    for (std::size_t b = 0; b < batch; ++b) {
        const auto length = valid_lengths.empty() ? sequence : valid_lengths[b];
        for (std::size_t pos = 0; pos < length; ++pos) {
            const auto row = (b * sequence + pos) * hidden;
            for (std::size_t channel = 0; channel < hidden; ++channel) {
                float q_sum = 0.0F;
                float k_sum = 0.0F;
                float v_sum = 0.0F;
                for (std::size_t tap = 0; tap < kernel; ++tap) {
                    const auto history_age = kernel - tap - 1;
                    const float q_input = tap == 0
                        ? q_projected[row + channel]
                        : state.q_history[history_index(state, b, channel, history_age)];
                    const float k_input = tap == 0
                        ? k_projected[row + channel]
                        : state.k_history[history_index(state, b, channel, history_age)];
                    const float v_input = tap == 0
                        ? v_projected[row + channel]
                        : state.v_history[history_index(state, b, channel, history_age)];
                    q_sum += q_coeff[channel * kernel + tap] * q_input;
                    k_sum += k_coeff[channel * kernel + tap] * k_input;
                    v_sum += v_coeff[channel * kernel + tap] * v_input;
                }
                q_values[row + channel] = q_sum;
                k_values[row + channel] = k_sum;
                v_values[row + channel] = v_sum;
            }
            for (std::size_t b_hist = 0; b_hist < hidden; ++b_hist) {
                auto* qh = state.q_history.data() + history_index(state, b, b_hist, 0);
                auto* kh = state.k_history.data() + history_index(state, b, b_hist, 0);
                auto* vh = state.v_history.data() + history_index(state, b, b_hist, 0);
                std::move(qh + 1, qh + kernel - 1, qh);
                std::move(kh + 1, kh + kernel - 1, kh);
                std::move(vh + 1, vh + kernel - 1, vh);
                qh[kernel - 2] = q_projected[row + b_hist];
                kh[kernel - 2] = k_projected[row + b_hist];
                vh[kernel - 2] = v_projected[row + b_hist];
            }
        }
    }

    const auto q_data = q.data();
    const auto k_data = k.data();
    const auto v_data = v.data();
    const auto beta_data = beta.data();
    const auto decay_data = decay.data();
    tensor::Tensor mixed = tensor::Tensor::zeros({batch * sequence, hidden});
    auto mixed_data = mixed.mutable_data();
    const float epsilon = 1.0e-6F;

    for (std::size_t b = 0; b < batch; ++b) {
        const auto length = valid_lengths.empty() ? sequence : valid_lengths[b];
        for (std::size_t pos = 0; pos < length; ++pos) {
            const auto token_row = (b * sequence + pos) * hidden;
            for (std::size_t head = 0; head < config_.delta_heads; ++head) {
                const auto channel = head * config_.head_dim;
                float q_norm_sq = 0.0F;
                float k_norm_sq = 0.0F;
                for (std::size_t d = 0; d < config_.head_dim; ++d) {
                    const float qv = q_data[token_row + channel + d];
                    const float kv = k_data[token_row + channel + d];
                    q_norm_sq += qv * qv;
                    k_norm_sq += kv * kv;
                }
                const float q_scale = 1.0F / std::max(std::sqrt(q_norm_sq), epsilon);
                const float k_scale = 1.0F / std::max(std::sqrt(k_norm_sq), epsilon);
                const float beta_gate = detail::sigmoid(beta_data[(b * sequence + pos) * config_.delta_heads + head]);
                const float decay_gate = detail::sigmoid(decay_data[(b * sequence + pos) * config_.delta_heads + head]);
                std::vector<float> prediction(config_.head_dim, 0.0F);
                for (std::size_t key_dim = 0; key_dim < config_.head_dim; ++key_dim) {
                    const float key_value = k_data[token_row + channel + key_dim] * k_scale;
                    for (std::size_t value_dim = 0; value_dim < config_.head_dim; ++value_dim) {
                        prediction[value_dim] += key_value *
                            state.recurrent[recurrent_index(state, b, head, key_dim, value_dim)];
                    }
                }
                for (std::size_t key_dim = 0; key_dim < config_.head_dim; ++key_dim) {
                    const float key_value = k_data[token_row + channel + key_dim] * k_scale;
                    for (std::size_t value_dim = 0; value_dim < config_.head_dim; ++value_dim) {
                        auto& recurrent = state.recurrent[recurrent_index(state, b, head, key_dim, value_dim)];
                        const float residual = v_data[token_row + channel + value_dim] - prediction[value_dim];
                        recurrent = decay_gate * recurrent + beta_gate * key_value * residual;
                    }
                }
                for (std::size_t value_dim = 0; value_dim < config_.head_dim; ++value_dim) {
                    float result = 0.0F;
                    for (std::size_t key_dim = 0; key_dim < config_.head_dim; ++key_dim) {
                        result += q_data[token_row + channel + key_dim] * q_scale *
                            state.recurrent[recurrent_index(state, b, head, key_dim, value_dim)];
                    }
                    mixed_data[token_row + channel + value_dim] =
                        detail::silu(z.data()[token_row + channel + value_dim]) * result;
                }
            }
        }
    }
    auto output = output_.forward(mixed);
    // Invalid/padded token outputs are forced to zero; state is untouched for those positions.
    auto output_values = output.mutable_data();
    for (std::size_t b = 0; b < batch; ++b) {
        const auto length = valid_lengths.empty() ? sequence : valid_lengths[b];
        std::fill(output_values.begin() + static_cast<std::ptrdiff_t>((b * sequence + length) * hidden),
                  output_values.begin() + static_cast<std::ptrdiff_t>((b + 1) * sequence * hidden), 0.0F);
    }
    return output.reshape({batch, sequence, hidden});
}

SparseGqaAttention::SparseGqaAttention(ParameterStore& store, std::string name,
                                       const ChimeraConfig& config)
    : config_(detail::validated_config(config)),
      query_(store, name + ".q", config.hidden_size, config.hidden_size),
      key_(store, name + ".k", config.hidden_size, config.kv_heads * config.head_dim),
      value_(store, name + ".v", config.hidden_size, config.kv_heads * config.head_dim),
      output_(store, name + ".o", config.hidden_size, config.hidden_size) {
    config_.validate();
}

tensor::Tensor SparseGqaAttention::forward(const tensor::Tensor& input,
                                          const std::vector<std::size_t>& valid_lengths) const {
    if (input.rank() != 3 || input.shape()[2] != config_.hidden_size) {
        throw std::invalid_argument("GQA input must have shape [batch, sequence, hidden]");
    }
    const auto batch = input.shape()[0];
    const auto sequence = input.shape()[1];
    if (batch == 0 || sequence == 0) throw std::invalid_argument("GQA input batch and sequence must be non-empty");
    validate_lengths(valid_lengths, batch, sequence);
    const auto flat = input.reshape({batch * sequence, config_.hidden_size});
    auto q = query_.forward(flat).reshape({batch, sequence, config_.attention_heads, config_.head_dim});
    auto k = key_.forward(flat).reshape({batch, sequence, config_.kv_heads, config_.head_dim});
    auto v = value_.forward(flat).reshape({batch, sequence, config_.kv_heads, config_.head_dim});
    apply_rope(q, k, config_, batch, sequence, valid_lengths);
    const auto q_data = q.data();
    const auto k_data = k.data();
    const auto v_data = v.data();
    tensor::Tensor context = tensor::Tensor::zeros({batch, sequence, config_.hidden_size});
    auto context_data = context.mutable_data();
    const auto group = config_.attention_heads / config_.kv_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));

    for (std::size_t b = 0; b < batch; ++b) {
        const auto length = valid_lengths.empty() ? sequence : valid_lengths[b];
        for (std::size_t query_pos = 0; query_pos < length; ++query_pos) {
            std::vector<std::size_t> key_positions;
            attention_key_positions(config_, query_pos, key_positions);
            for (std::size_t query_head = 0; query_head < config_.attention_heads; ++query_head) {
                const auto kv_head = query_head / group;
                std::vector<float> scores(key_positions.size(), 0.0F);
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t index = 0; index < key_positions.size(); ++index) {
                    const auto key_pos = key_positions[index];
                    float score = 0.0F;
                    for (std::size_t d = 0; d < config_.head_dim; ++d) {
                        const auto qi = ((b * sequence + query_pos) * config_.attention_heads + query_head) * config_.head_dim + d;
                        const auto ki = ((b * sequence + key_pos) * config_.kv_heads + kv_head) * config_.head_dim + d;
                        score += q_data[qi] * k_data[ki];
                    }
                    scores[index] = score * scale;
                    maximum = std::max(maximum, scores[index]);
                }
                float denominator = 0.0F;
                for (auto& score : scores) {
                    score = std::exp(score - maximum);
                    denominator += score;
                }
                for (std::size_t index = 0; index < key_positions.size(); ++index) {
                    const float probability = scores[index] / denominator;
                    const auto key_pos = key_positions[index];
                    for (std::size_t d = 0; d < config_.head_dim; ++d) {
                        const auto vi = ((b * sequence + key_pos) * config_.kv_heads + kv_head) * config_.head_dim + d;
                        const auto oi = (b * sequence + query_pos) * config_.hidden_size + query_head * config_.head_dim + d;
                        context_data[oi] += probability * v_data[vi];
                    }
                }
            }
        }
    }
    return output_.forward(context.reshape({batch * sequence, config_.hidden_size}))
        .reshape({batch, sequence, config_.hidden_size});
}

tensor::Tensor SparseGqaAttention::forward_step(const tensor::Tensor& input, KvCache& cache,
                                               std::size_t position) const {
    if (input.rank() != 2 || input.shape()[1] != config_.hidden_size) {
        throw std::invalid_argument("GQA decode input must have shape [batch, hidden]");
    }
    const auto batch = input.shape()[0];
    if (batch == 0) throw std::invalid_argument("GQA decode input batch must be non-empty");
    if (cache.batch() != batch || cache.kv_heads() != config_.kv_heads ||
        cache.head_dim() != config_.head_dim) {
        throw std::invalid_argument("KV cache shape does not match the attention layer");
    }
    if (position >= std::max(config_.context_length, config_.target_context_length)) {
        throw std::out_of_range("decode position exceeds the configured context length");
    }
    const auto kv_width = config_.kv_heads * config_.head_dim;
    auto queries = query_.forward(input);
    auto keys = key_.forward(input);
    auto values = value_.forward(input);
    auto query_data = queries.mutable_data();
    auto key_data = keys.mutable_data();
    for (std::size_t row = 0; row < batch; ++row) {
        rope_row(query_data.data() + row * config_.hidden_size,
                 key_data.data() + row * kv_width, config_, position);
    }
    std::vector<std::size_t> candidates;
    attention_key_positions(config_, position, candidates);
    std::vector<std::size_t> available;
    available.reserve(candidates.size());
    tensor::Tensor context = tensor::Tensor::zeros({batch, config_.hidden_size});
    auto context_data = context.mutable_data();
    const auto group = config_.attention_heads / config_.kv_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));

    for (std::size_t row = 0; row < batch; ++row) {
        cache.append(row, position, keys.data().subspan(row * kv_width, kv_width),
                     values.data().subspan(row * kv_width, kv_width));
        available.clear();
        for (const auto key_position : candidates) {
            if (cache.contains(row, key_position)) available.push_back(key_position);
        }
        if (available.empty()) continue;
        for (std::size_t query_head = 0; query_head < config_.attention_heads; ++query_head) {
            const auto kv_head = query_head / group;
            const auto head_offset = kv_head * config_.head_dim;
            std::vector<float> scores(available.size(), 0.0F);
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t index = 0; index < available.size(); ++index) {
                const auto cached_key = cache.key(row, available[index]);
                float score = 0.0F;
                for (std::size_t d = 0; d < config_.head_dim; ++d) {
                    score += query_data[row * config_.hidden_size +
                                        query_head * config_.head_dim + d] *
                             cached_key[head_offset + d];
                }
                scores[index] = score * scale;
                maximum = std::max(maximum, scores[index]);
            }
            float denominator = 0.0F;
            for (auto& score : scores) {
                score = std::exp(score - maximum);
                denominator += score;
            }
            for (std::size_t index = 0; index < available.size(); ++index) {
                const float probability = scores[index] / denominator;
                const auto cached_value = cache.value(row, available[index]);
                for (std::size_t d = 0; d < config_.head_dim; ++d) {
                    context_data[row * config_.hidden_size +
                                 query_head * config_.head_dim + d] +=
                        probability * cached_value[head_offset + d];
                }
            }
        }
    }
    return output_.forward(context);
}

} // namespace chimera::model
