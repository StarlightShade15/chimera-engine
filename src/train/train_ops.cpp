#include "train_ops.hpp"

#include "chimera/backend/cpu.hpp"
#include "chimera/model/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace chimera::train::ops {
namespace {

using autograd::Tape;
using autograd::Value;
using tensor::Tensor;

// Same clamp the inference DeltaNet kernel uses when normalising queries and keys.
constexpr float kDeltaEpsilon = 1.0e-6F;

void require_rank2(const Tensor& value, const char* what) {
    if (value.rank() != 2) throw std::invalid_argument(std::string(what) + " must be rank-2");
}

void require_shape(const Tensor& value, std::size_t rows, std::size_t width,
                   const char* what) {
    require_rank2(value, what);
    if (value.shape()[0] != rows || value.shape()[1] != width) {
        throw std::invalid_argument(std::string(what) + " has an unexpected shape");
    }
}

float sigmoid(float value) {
    if (value >= 0.0F) {
        const float exponential = std::exp(-value);
        return 1.0F / (1.0F + exponential);
    }
    const float exponential = std::exp(value);
    return exponential / (1.0F + exponential);
}

float silu(float value) { return value * sigmoid(value); }

float silu_gradient(float value) {
    const float s = sigmoid(value);
    return s * (1.0F + value * (1.0F - s));
}

void normalize(const float* raw, std::size_t width, float* normalized, float& scale) {
    double squares = 0.0;
    for (std::size_t d = 0; d < width; ++d) squares += static_cast<double>(raw[d]) * raw[d];
    const float norm = static_cast<float>(std::sqrt(squares));
    scale = 1.0F / std::max(norm, kDeltaEpsilon);
    for (std::size_t d = 0; d < width; ++d) normalized[d] = raw[d] * scale;
}

// Backward of x -> x / max(||x||, eps). When the norm is clamped the scale is a
// constant, so the gradient is only rescaled.
void normalize_backward(const float* raw, const float* d_normalized, std::size_t width,
                        float* d_raw) {
    double squares = 0.0;
    for (std::size_t d = 0; d < width; ++d) squares += static_cast<double>(raw[d]) * raw[d];
    const float norm = static_cast<float>(std::sqrt(squares));
    if (norm <= kDeltaEpsilon) {
        const float scale = 1.0F / kDeltaEpsilon;
        for (std::size_t d = 0; d < width; ++d) d_raw[d] = d_normalized[d] * scale;
        return;
    }
    double dot = 0.0;
    for (std::size_t d = 0; d < width; ++d) {
        dot += static_cast<double>(d_normalized[d]) * raw[d];
    }
    const float inverse = 1.0F / norm;
    const float projection = static_cast<float>(dot) / (norm * norm);
    for (std::size_t d = 0; d < width; ++d) {
        d_raw[d] = (d_normalized[d] - raw[d] * projection) * inverse;
    }
}

std::vector<std::size_t> selected_key_positions(std::size_t query_position,
                                                const model::ChimeraConfig& config) {
    std::vector<std::size_t> positions;
    const auto start = query_position + 1 > config.local_attention_window
        ? query_position + 1 - config.local_attention_window : 0;
    for (std::size_t pos = start; pos <= query_position; ++pos) positions.push_back(pos);
    for (const auto block : config.historical_attention_blocks) {
        const auto block_start = block * config.historical_block_size;
        const auto block_end = std::min(block_start + config.historical_block_size,
                                        query_position + 1);
        for (std::size_t pos = block_start; pos < block_end; ++pos) {
            if (query_position - pos < config.local_attention_window) continue;
            positions.push_back(pos);
        }
    }
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
    return positions;
}

} // namespace

Value embedding(Tape& tape, Value table, const std::vector<std::uint32_t>& ids) {
    const auto table_value = table.data();
    require_rank2(table_value, "embedding table");
    const auto vocabulary = table_value.shape()[0];
    const auto width = table_value.shape()[1];
    for (const auto id : ids) {
        if (id >= vocabulary) throw std::out_of_range("embedding token ID exceeds vocabulary");
    }
    Tensor output = Tensor::zeros({ids.size(), width});
    {
        auto destination = output.mutable_data();
        const auto source = table_value.data();
        for (std::size_t row = 0; row < ids.size(); ++row) {
            const auto offset = static_cast<std::size_t>(ids[row]) * width;
            std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(offset), width,
                        destination.begin() + static_cast<std::ptrdiff_t>(row * width));
        }
    }
    return tape.apply({table}, std::move(output),
        [ids, width](const Tensor& gradient, std::span<Tensor> gradients) {
            auto table_gradient = gradients[0].mutable_data();
            const auto upstream = gradient.data();
            for (std::size_t row = 0; row < ids.size(); ++row) {
                const auto offset = static_cast<std::size_t>(ids[row]) * width;
                for (std::size_t d = 0; d < width; ++d) {
                    table_gradient[offset + d] += upstream[row * width + d];
                }
            }
        });
}

Value mask_rows(Tape& tape, Value input, const std::vector<bool>& valid) {
    const auto input_value = input.data();
    require_rank2(input_value, "mask input");
    if (input_value.shape()[0] != valid.size()) {
        throw std::invalid_argument("mask vector length does not match row count");
    }
    const auto width = input_value.shape()[1];
    Tensor output = Tensor::zeros(input_value.shape());
    {
        auto destination = output.mutable_data();
        const auto source = input_value.data();
        for (std::size_t row = 0; row < valid.size(); ++row) {
            if (!valid[row]) continue;
            std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(row * width), width,
                        destination.begin() + static_cast<std::ptrdiff_t>(row * width));
        }
    }
    return tape.apply({input}, std::move(output),
        [valid, width](const Tensor& gradient, std::span<Tensor> gradients) {
            auto destination = gradients[0].mutable_data();
            const auto upstream = gradient.data();
            for (std::size_t row = 0; row < valid.size(); ++row) {
                if (!valid[row]) continue;
                for (std::size_t d = 0; d < width; ++d) {
                    destination[row * width + d] = upstream[row * width + d];
                }
            }
        });
}

Value engram_features(Tape& tape, Value bigram, Value trigram,
                      const std::vector<std::vector<std::uint32_t>>& tokens,
                      const model::ChimeraConfig& config, const Layout& layout) {
    const auto bigram_value = bigram.data();
    const auto trigram_value = trigram.data();
    const auto factor = config.engram_factor_size;
    require_shape(bigram_value, config.engram_bigram_rows, factor, "Engram bigram table");
    require_shape(trigram_value, config.engram_trigram_rows, factor, "Engram trigram table");
    if (tokens.size() != layout.batch) {
        throw std::invalid_argument("Engram batch does not match the layout");
    }
    const auto rows = layout.rows();
    constexpr std::uint32_t kBos = 0xffffffffU;
    std::vector<std::size_t> bigram_rows(rows, 0);
    std::vector<std::size_t> trigram_rows(rows, 0);
    std::vector<bool> valid(rows, false);
    for (std::size_t b = 0; b < layout.batch; ++b) {
        if (tokens[b].size() != layout.length(b)) {
            throw std::invalid_argument("Engram token row length does not match the layout");
        }
        for (std::size_t pos = 0; pos < tokens[b].size(); ++pos) {
            if (tokens[b][pos] >= config.vocab_size) {
                throw std::out_of_range("Engram token ID exceeds vocabulary");
            }
            const std::vector<std::uint32_t> bigram_key = {
                pos >= 2 ? tokens[b][pos - 2] : kBos,
                pos >= 1 ? tokens[b][pos - 1] : kBos};
            const std::vector<std::uint32_t> trigram_key = {
                pos >= 3 ? tokens[b][pos - 3] : kBos,
                pos >= 2 ? tokens[b][pos - 2] : kBos,
                pos >= 1 ? tokens[b][pos - 1] : kBos};
            const auto row = b * layout.sequence + pos;
            bigram_rows[row] = static_cast<std::size_t>(
                model::EngramMemory::hash_ngram(bigram_key, config.engram_bigram_seed) %
                config.engram_bigram_rows);
            trigram_rows[row] = static_cast<std::size_t>(
                model::EngramMemory::hash_ngram(trigram_key, config.engram_trigram_seed) %
                config.engram_trigram_rows);
            valid[row] = true;
        }
    }
    Tensor features = Tensor::zeros({rows, factor});
    {
        auto destination = features.mutable_data();
        const auto bigram_data = bigram_value.data();
        const auto trigram_data = trigram_value.data();
        for (std::size_t row = 0; row < rows; ++row) {
            if (!valid[row]) continue;
            const auto bi = bigram_rows[row] * factor;
            const auto tri = trigram_rows[row] * factor;
            for (std::size_t d = 0; d < factor; ++d) {
                destination[row * factor + d] = bigram_data[bi + d] + trigram_data[tri + d];
            }
        }
    }
    return tape.apply({bigram, trigram}, std::move(features),
        [bigram_rows, trigram_rows, valid, factor](const Tensor& gradient,
                                                   std::span<Tensor> gradients) {
            auto bigram_gradient = gradients[0].mutable_data();
            auto trigram_gradient = gradients[1].mutable_data();
            const auto upstream = gradient.data();
            for (std::size_t row = 0; row < valid.size(); ++row) {
                if (!valid[row]) continue;
                const auto bi = bigram_rows[row] * factor;
                const auto tri = trigram_rows[row] * factor;
                for (std::size_t d = 0; d < factor; ++d) {
                    bigram_gradient[bi + d] += upstream[row * factor + d];
                    trigram_gradient[tri + d] += upstream[row * factor + d];
                }
            }
        });
}

Value matmul_transpose_b(Tape& tape, Value a, Value b) {
    const auto a_value = a.data();
    const auto b_value = b.data();
    require_rank2(a_value, "matmul_transpose_b left operand");
    require_rank2(b_value, "matmul_transpose_b right operand");
    if (a_value.shape()[1] != b_value.shape()[1]) {
        throw std::invalid_argument("matmul_transpose_b inner dimensions do not match");
    }
    const auto transposed = b_value.transpose(0, 1).contiguous();
    Tensor output = backend::cpu::matmul(a_value, transposed);
    return tape.apply({a, b}, std::move(output),
        [a_value, b_value](const Tensor& gradient, std::span<Tensor> gradients) {
            gradients[0] = backend::cpu::matmul(gradient, b_value);
            gradients[1] = backend::cpu::matmul(gradient.transpose(0, 1).contiguous(), a_value);
        });
}

Value causal_conv(Tape& tape, Value input, Value coefficients, const Layout& layout) {
    const auto input_value = input.data();
    const auto coefficient_value = coefficients.data();
    require_rank2(input_value, "causal convolution input");
    require_rank2(coefficient_value, "causal convolution coefficients");
    const auto width = input_value.shape()[1];
    const auto kernel = coefficient_value.shape()[1];
    if (coefficient_value.shape()[0] != width) {
        throw std::invalid_argument("causal convolution coefficients must be [channels, kernel]");
    }
    if (input_value.shape()[0] != layout.rows()) {
        throw std::invalid_argument("causal convolution input rows do not match the layout");
    }
    if (kernel < 2) throw std::invalid_argument("causal convolution kernel must be at least two");
    Tensor output = Tensor::zeros(input_value.shape());
    {
        auto destination = output.mutable_data();
        const auto source = input_value.data();
        const auto weights = coefficient_value.data();
        for (std::size_t b = 0; b < layout.batch; ++b) {
            const auto length = layout.length(b);
            for (std::size_t pos = 0; pos < length; ++pos) {
                const auto row = b * layout.sequence + pos;
                for (std::size_t channel = 0; channel < width; ++channel) {
                    float total = 0.0F;
                    for (std::size_t tap = 0; tap < kernel && tap <= pos; ++tap) {
                        total += weights[channel * kernel + tap] *
                                 source[(row - tap) * width + channel];
                    }
                    destination[row * width + channel] = total;
                }
            }
        }
    }
    return tape.apply({input, coefficients}, std::move(output),
        [input_value, coefficient_value, width, kernel, layout](const Tensor& gradient,
                                                               std::span<Tensor> gradients) {
            auto input_gradient = gradients[0].mutable_data();
            auto coefficient_gradient = gradients[1].mutable_data();
            const auto source = input_value.data();
            const auto weights = coefficient_value.data();
            const auto upstream = gradient.data();
            for (std::size_t b = 0; b < layout.batch; ++b) {
                const auto length = layout.length(b);
                for (std::size_t pos = 0; pos < length; ++pos) {
                    const auto row = b * layout.sequence + pos;
                    for (std::size_t channel = 0; channel < width; ++channel) {
                        const auto upstream_value = upstream[row * width + channel];
                        for (std::size_t tap = 0; tap < kernel && tap <= pos; ++tap) {
                            coefficient_gradient[channel * kernel + tap] +=
                                upstream_value * source[(row - tap) * width + channel];
                            input_gradient[(row - tap) * width + channel] +=
                                upstream_value * weights[channel * kernel + tap];
                        }
                    }
                }
            }
        });
}

Value rope(Tape& tape, Value input, std::size_t heads, std::size_t head_dim, double theta,
           const Layout& layout) {
    const auto input_value = input.data();
    if (heads == 0 || head_dim == 0 || head_dim % 2 != 0) {
        throw std::invalid_argument("RoPE requires a positive even head dimension");
    }
    if (!(theta > 0.0) || !std::isfinite(theta)) {
        throw std::invalid_argument("RoPE theta must be finite and positive");
    }
    const auto width = heads * head_dim;
    require_shape(input_value, layout.rows(), width, "RoPE input");
    const auto pairs = head_dim / 2;
    std::vector<float> cosines(layout.sequence * pairs, 1.0F);
    std::vector<float> sines(layout.sequence * pairs, 0.0F);
    for (std::size_t pos = 0; pos < layout.sequence; ++pos) {
        for (std::size_t pair = 0; pair < pairs; ++pair) {
            const double angle = static_cast<double>(pos) /
                std::pow(theta, static_cast<double>(2 * pair) / static_cast<double>(head_dim));
            cosines[pos * pairs + pair] = static_cast<float>(std::cos(angle));
            sines[pos * pairs + pair] = static_cast<float>(std::sin(angle));
        }
    }
    Tensor output = Tensor::zeros(input_value.shape());
    {
        auto destination = output.mutable_data();
        const auto source = input_value.data();
        for (std::size_t b = 0; b < layout.batch; ++b) {
            const auto length = layout.length(b);
            for (std::size_t pos = 0; pos < length; ++pos) {
                const auto row = b * layout.sequence + pos;
                for (std::size_t head = 0; head < heads; ++head) {
                    for (std::size_t pair = 0; pair < pairs; ++pair) {
                        const float cosine = cosines[pos * pairs + pair];
                        const float sine = sines[pos * pairs + pair];
                        const auto base = row * width + head * head_dim + 2 * pair;
                        const float even = source[base];
                        const float odd = source[base + 1];
                        destination[base] = even * cosine - odd * sine;
                        destination[base + 1] = even * sine + odd * cosine;
                    }
                }
            }
        }
    }
    return tape.apply({input}, std::move(output),
        [heads, head_dim, layout, pairs, cosines, sines]
        (const Tensor& gradient, std::span<Tensor> gradients) {
            auto destination = gradients[0].mutable_data();
            const auto width = heads * head_dim;
            const auto upstream = gradient.data();
            for (std::size_t b = 0; b < layout.batch; ++b) {
                const auto length = layout.length(b);
                for (std::size_t pos = 0; pos < length; ++pos) {
                    const auto row = b * layout.sequence + pos;
                    for (std::size_t head = 0; head < heads; ++head) {
                        for (std::size_t pair = 0; pair < pairs; ++pair) {
                            const auto base = row * width + head * head_dim + 2 * pair;
                            const float cosine = cosines[pos * pairs + pair];
                            const float sine = sines[pos * pairs + pair];
                            const float even = upstream[base];
                            const float odd = upstream[base + 1];
                            destination[base] = even * cosine + odd * sine;
                            destination[base + 1] = -even * sine + odd * cosine;
                        }
                    }
                }
            }
        });
}

Value gqa_attention(Tape& tape, Value q, Value k, Value v,
                    const model::ChimeraConfig& config, const Layout& layout) {
    const auto q_value = q.data();
    const auto k_value = k.data();
    const auto v_value = v.data();
    if (config.kv_heads == 0 || config.attention_heads % config.kv_heads != 0 ||
        config.attention_heads < config.kv_heads) {
        throw std::invalid_argument("attention_heads must be a positive multiple of kv_heads");
    }
    const auto rows = layout.rows();
    const auto query_width = config.attention_heads * config.head_dim;
    const auto key_width = config.kv_heads * config.head_dim;
    require_shape(q_value, rows, query_width, "attention query");
    require_shape(k_value, rows, key_width, "attention key");
    require_shape(v_value, rows, key_width, "attention value");
    const auto group = config.attention_heads / config.kv_heads;
    const auto head_dim = config.head_dim;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    Tensor context = Tensor::zeros({rows, query_width});
    {
        auto destination = context.mutable_data();
        const auto queries = q_value.data();
        const auto keys = k_value.data();
        const auto values = v_value.data();
        std::vector<float> scores;
        std::vector<std::size_t> positions;
        for (std::size_t b = 0; b < layout.batch; ++b) {
            const auto length = layout.length(b);
            for (std::size_t query_pos = 0; query_pos < length; ++query_pos) {
                positions = selected_key_positions(query_pos, config);
                scores.resize(positions.size());
                const auto query_row = b * layout.sequence + query_pos;
                for (std::size_t head = 0; head < config.attention_heads; ++head) {
                    const auto kv_head = head / group;
                    const auto query_base = query_row * query_width + head * head_dim;
                    float maximum = -std::numeric_limits<float>::infinity();
                    for (std::size_t index = 0; index < positions.size(); ++index) {
                        const auto key_base = (b * layout.sequence + positions[index]) * key_width +
                                              kv_head * head_dim;
                        float score = 0.0F;
                        for (std::size_t d = 0; d < head_dim; ++d) {
                            score += queries[query_base + d] * keys[key_base + d];
                        }
                        scores[index] = score * scale;
                        maximum = std::max(maximum, scores[index]);
                    }
                    float denominator = 0.0F;
                    for (auto& score : scores) {
                        score = std::exp(score - maximum);
                        denominator += score;
                    }
                    for (std::size_t index = 0; index < positions.size(); ++index) {
                        const float probability = scores[index] / denominator;
                        const auto value_base = (b * layout.sequence + positions[index]) *
                                                key_width + kv_head * head_dim;
                        for (std::size_t d = 0; d < head_dim; ++d) {
                            destination[query_base + d] += probability * values[value_base + d];
                        }
                    }
                }
            }
        }
    }
    return tape.apply({q, k, v}, std::move(context),
        [q_value, k_value, v_value, config, layout, scale](const Tensor& gradient,
                                                          std::span<Tensor> gradients) {
            auto d_q = gradients[0].mutable_data();
            auto d_k = gradients[1].mutable_data();
            auto d_v = gradients[2].mutable_data();
            const auto queries = q_value.data();
            const auto keys = k_value.data();
            const auto values = v_value.data();
            const auto upstream = gradient.data();
            const auto query_width = config.attention_heads * config.head_dim;
            const auto key_width = config.kv_heads * config.head_dim;
            const auto head_dim = config.head_dim;
            const auto group = config.attention_heads / config.kv_heads;
            std::vector<float> scores;
            std::vector<float> output_dots;
            std::vector<std::size_t> positions;
            for (std::size_t b = 0; b < layout.batch; ++b) {
                const auto length = layout.length(b);
                for (std::size_t query_pos = 0; query_pos < length; ++query_pos) {
                    positions = selected_key_positions(query_pos, config);
                    scores.resize(positions.size());
                    output_dots.resize(positions.size());
                    const auto query_row = b * layout.sequence + query_pos;
                    for (std::size_t head = 0; head < config.attention_heads; ++head) {
                        const auto kv_head = head / group;
                        const auto query_base = query_row * query_width + head * head_dim;
                        float maximum = -std::numeric_limits<float>::infinity();
                        for (std::size_t index = 0; index < positions.size(); ++index) {
                            const auto key_base = (b * layout.sequence + positions[index]) *
                                                  key_width + kv_head * head_dim;
                            float score = 0.0F;
                            for (std::size_t d = 0; d < head_dim; ++d) {
                                score += queries[query_base + d] * keys[key_base + d];
                            }
                            scores[index] = score * scale;
                            maximum = std::max(maximum, scores[index]);
                        }
                        float denominator = 0.0F;
                        for (auto& score : scores) {
                            score = std::exp(score - maximum);
                            denominator += score;
                        }
                        for (auto& score : scores) score /= denominator;
                        double weighted = 0.0;
                        for (std::size_t index = 0; index < positions.size(); ++index) {
                            const auto value_base = (b * layout.sequence + positions[index]) *
                                                    key_width + kv_head * head_dim;
                            double dot = 0.0;
                            for (std::size_t d = 0; d < head_dim; ++d) {
                                dot += static_cast<double>(upstream[query_base + d]) *
                                       values[value_base + d];
                            }
                            output_dots[index] = static_cast<float>(dot);
                            weighted += static_cast<double>(scores[index]) * dot;
                        }
                        for (std::size_t index = 0; index < positions.size(); ++index) {
                            const auto key_row = b * layout.sequence + positions[index];
                            const auto key_base = key_row * key_width + kv_head * head_dim;
                            const float probability = scores[index];
                            const auto d_score = probability *
                                (output_dots[index] - static_cast<float>(weighted));
                            for (std::size_t d = 0; d < head_dim; ++d) {
                                d_q[query_base + d] += d_score * scale * keys[key_base + d];
                                d_k[key_base + d] += d_score * scale * queries[query_base + d];
                                d_v[key_base + d] += probability * upstream[query_base + d];
                            }
                        }
                    }
                }
            }
        });
}

Value deltanet(Tape& tape, Value q, Value k, Value v, Value z, Value beta, Value decay,
               std::size_t heads, std::size_t head_dim, const Layout& layout) {
    if (heads == 0 || head_dim == 0) {
        throw std::invalid_argument("DeltaNet head geometry must be positive");
    }
    const auto width = heads * head_dim;
    const auto rows = layout.rows();
    const auto q_value = q.data();
    const auto k_value = k.data();
    const auto v_value = v.data();
    const auto z_value = z.data();
    const auto beta_value = beta.data();
    const auto decay_value = decay.data();
    require_shape(q_value, rows, width, "DeltaNet query");
    require_shape(k_value, rows, width, "DeltaNet key");
    require_shape(v_value, rows, width, "DeltaNet value");
    require_shape(z_value, rows, width, "DeltaNet gate");
    require_shape(beta_value, rows, heads, "DeltaNet beta");
    require_shape(decay_value, rows, heads, "DeltaNet decay");
    const auto state_size = head_dim * head_dim;
    Tensor mixed = Tensor::zeros({rows, width});
    {
        auto destination = mixed.mutable_data();
        const auto queries = q_value.data();
        const auto keys = k_value.data();
        const auto values = v_value.data();
        const auto gates = z_value.data();
        const auto bets = beta_value.data();
        const auto decays = decay_value.data();
        std::vector<float> state(state_size);
        std::vector<float> normalized_q(head_dim);
        std::vector<float> normalized_k(head_dim);
        std::vector<float> prediction(head_dim);
        for (std::size_t b = 0; b < layout.batch; ++b) {
            const auto length = layout.length(b);
            for (std::size_t head = 0; head < heads; ++head) {
                std::fill(state.begin(), state.end(), 0.0F);
                for (std::size_t pos = 0; pos < length; ++pos) {
                    const auto row = b * layout.sequence + pos;
                    const auto base = row * width + head * head_dim;
                    float q_scale = 0.0F;
                    float k_scale = 0.0F;
                    normalize(queries.data() + base, head_dim, normalized_q.data(), q_scale);
                    normalize(keys.data() + base, head_dim, normalized_k.data(), k_scale);
                    const auto gate_row = row * heads + head;
                    const float beta_gate = sigmoid(bets[gate_row]);
                    const float decay_gate = sigmoid(decays[gate_row]);
                    std::fill(prediction.begin(), prediction.end(), 0.0F);
                    for (std::size_t di = 0; di < head_dim; ++di) {
                        const float key_value = normalized_k[di];
                        for (std::size_t dv = 0; dv < head_dim; ++dv) {
                            prediction[dv] += key_value * state[di * head_dim + dv];
                        }
                    }
                    for (std::size_t di = 0; di < head_dim; ++di) {
                        const float write = beta_gate * normalized_k[di];
                        for (std::size_t dv = 0; dv < head_dim; ++dv) {
                            auto& recurrent = state[di * head_dim + dv];
                            recurrent = decay_gate * recurrent +
                                write * (values[base + dv] - prediction[dv]);
                        }
                    }
                    for (std::size_t dv = 0; dv < head_dim; ++dv) {
                        float result = 0.0F;
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            result += normalized_q[di] * state[di * head_dim + dv];
                        }
                        destination[base + dv] = silu(gates[base + dv]) * result;
                    }
                }
            }
        }
    }
    return tape.apply({q, k, v, z, beta, decay}, std::move(mixed),
        [q_value, k_value, v_value, z_value, beta_value, decay_value, heads, head_dim,
         layout, state_size](const Tensor& gradient, std::span<Tensor> gradients) {
            auto d_q = gradients[0].mutable_data();
            auto d_k = gradients[1].mutable_data();
            auto d_v = gradients[2].mutable_data();
            auto d_z = gradients[3].mutable_data();
            auto d_beta = gradients[4].mutable_data();
            auto d_decay = gradients[5].mutable_data();
            const auto queries = q_value.data();
            const auto keys = k_value.data();
            const auto values = v_value.data();
            const auto gates = z_value.data();
            const auto bets = beta_value.data();
            const auto decays = decay_value.data();
            const auto upstream = gradient.data();
            const auto width = heads * head_dim;
            std::vector<float> history;
            std::vector<float> state(state_size);
            std::vector<float> adjoint(state_size);
            std::vector<float> next_adjoint(state_size);
            std::vector<float> normalized_q(head_dim);
            std::vector<float> normalized_k(head_dim);
            std::vector<float> residual(head_dim);
            std::vector<float> dy(head_dim);
            std::vector<float> y(head_dim);
            std::vector<float> d_normalized(head_dim);
            std::vector<float> d_raw(head_dim);
            std::vector<float> dr(head_dim);
            for (std::size_t b = 0; b < layout.batch; ++b) {
                const auto length = layout.length(b);
                for (std::size_t head = 0; head < heads; ++head) {
                    if (length == 0) continue;
                    // Recompute the forward recurrent states for this (batch, head)
                    // slice; memory is O(sequence * head_dim^2), independent of batch.
                    history.assign(length * state_size, 0.0F);
                    std::fill(state.begin(), state.end(), 0.0F);
                    for (std::size_t pos = 0; pos < length; ++pos) {
                        const auto row = b * layout.sequence + pos;
                        const auto base = row * width + head * head_dim;
                        float q_scale = 0.0F;
                        float k_scale = 0.0F;
                        normalize(queries.data() + base, head_dim, normalized_q.data(), q_scale);
                        normalize(keys.data() + base, head_dim, normalized_k.data(), k_scale);
                        const auto gate_row = row * heads + head;
                        const float beta_gate = sigmoid(bets[gate_row]);
                        const float decay_gate = sigmoid(decays[gate_row]);
                        std::fill(residual.begin(), residual.end(), 0.0F);
                        for (std::size_t dv = 0; dv < head_dim; ++dv) {
                            float prediction = 0.0F;
                            for (std::size_t di = 0; di < head_dim; ++di) {
                                prediction += normalized_k[di] * state[di * head_dim + dv];
                            }
                            residual[dv] = values[base + dv] - prediction;
                        }
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            const float write = beta_gate * normalized_k[di];
                            for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                state[di * head_dim + dv] = decay_gate * state[di * head_dim + dv] +
                                    write * residual[dv];
                            }
                        }
                        std::copy(state.begin(), state.end(),
                                  history.begin() + static_cast<std::ptrdiff_t>(pos * state_size));
                    }
                    std::fill(adjoint.begin(), adjoint.end(), 0.0F);
                    for (std::size_t pos = length; pos-- > 0;) {
                        const auto row = b * layout.sequence + pos;
                        const auto base = row * width + head * head_dim;
                        const auto gate_row = row * heads + head;
                        float q_scale = 0.0F;
                        float k_scale = 0.0F;
                        normalize(queries.data() + base, head_dim, normalized_q.data(), q_scale);
                        normalize(keys.data() + base, head_dim, normalized_k.data(), k_scale);
                        const float beta_gate = sigmoid(bets[gate_row]);
                        const float decay_gate = sigmoid(decays[gate_row]);
                        const float* previous = pos == 0
                            ? nullptr
                            : history.data() + static_cast<std::ptrdiff_t>((pos - 1) * state_size);
                        const float* current = history.data() +
                            static_cast<std::ptrdiff_t>(pos * state_size);
                        for (std::size_t dv = 0; dv < head_dim; ++dv) {
                            float prediction = 0.0F;
                            if (previous != nullptr) {
                                for (std::size_t di = 0; di < head_dim; ++di) {
                                    prediction += normalized_k[di] *
                                                  previous[di * head_dim + dv];
                                }
                            }
                            residual[dv] = values[base + dv] - prediction;
                            float result = 0.0F;
                            for (std::size_t di = 0; di < head_dim; ++di) {
                                result += normalized_q[di] * current[di * head_dim + dv];
                            }
                            y[dv] = result;
                            const float upstream_value = upstream[base + dv];
                            dy[dv] = upstream_value * silu(gates[base + dv]);
                            d_z[base + dv] = upstream_value * result *
                                             silu_gradient(gates[base + dv]);
                        }
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                adjoint[di * head_dim + dv] += normalized_q[di] * dy[dv];
                            }
                        }
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            float total = 0.0F;
                            for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                total += current[di * head_dim + dv] * dy[dv];
                            }
                            d_normalized[di] = total;
                        }
                        normalize_backward(queries.data() + base, d_normalized.data(), head_dim,
                                           d_raw.data());
                        for (std::size_t d = 0; d < head_dim; ++d) d_q[base + d] += d_raw[d];

                        double d_gamma = 0.0;
                        if (previous != nullptr) {
                            for (std::size_t i = 0; i < state_size; ++i) {
                                d_gamma += static_cast<double>(adjoint[i]) * previous[i];
                            }
                        }
                        double d_beta_value = 0.0;
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                d_beta_value += static_cast<double>(adjoint[di * head_dim + dv]) *
                                                normalized_k[di] * residual[dv];
                            }
                        }
                        for (std::size_t dv = 0; dv < head_dim; ++dv) {
                            float total = 0.0F;
                            for (std::size_t di = 0; di < head_dim; ++di) {
                                total += adjoint[di * head_dim + dv] * normalized_k[di];
                            }
                            dr[dv] = beta_gate * total;
                        }
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            float total = 0.0F;
                            for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                total += adjoint[di * head_dim + dv] * residual[dv];
                            }
                            total *= beta_gate;
                            if (previous != nullptr) {
                                for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                    total -= previous[di * head_dim + dv] * dr[dv];
                                }
                            }
                            d_normalized[di] = total;
                        }
                        normalize_backward(keys.data() + base, d_normalized.data(), head_dim,
                                           d_raw.data());
                        for (std::size_t d = 0; d < head_dim; ++d) d_k[base + d] += d_raw[d];
                        for (std::size_t dv = 0; dv < head_dim; ++dv) d_v[base + dv] += dr[dv];
                        for (std::size_t di = 0; di < head_dim; ++di) {
                            for (std::size_t dv = 0; dv < head_dim; ++dv) {
                                next_adjoint[di * head_dim + dv] =
                                    decay_gate * adjoint[di * head_dim + dv] -
                                    normalized_k[di] * dr[dv];
                            }
                        }
                        adjoint.swap(next_adjoint);
                        d_beta[gate_row] += static_cast<float>(d_beta_value) *
                                            beta_gate * (1.0F - beta_gate);
                        d_decay[gate_row] += static_cast<float>(d_gamma) *
                                             decay_gate * (1.0F - decay_gate);
                    }
                }
            }
        });
}

Value controller_gates(Tape& tape, Value normalized, Value scorer, Value slopes,
                       Value base_logits, std::size_t layer_index) {
    const auto normalized_value = normalized.data();
    const auto scorer_value = scorer.data();
    const auto slopes_value = slopes.data();
    const auto base_value = base_logits.data();
    require_rank2(normalized_value, "controller input");
    const auto rows = normalized_value.shape()[0];
    const auto hidden = normalized_value.shape()[1];
    if (scorer_value.rank() != 1 || scorer_value.shape()[0] != hidden) {
        throw std::invalid_argument("controller scorer must have the hidden width");
    }
    if (slopes_value.rank() != 1 || slopes_value.shape()[0] != 3) {
        throw std::invalid_argument("controller slopes must have three components");
    }
    if (base_value.rank() != 2 || base_value.shape()[1] != 3 ||
        layer_index >= base_value.shape()[0]) {
        throw std::invalid_argument("controller base logits have an unexpected shape");
    }
    const float score_scale = 1.0F / std::sqrt(static_cast<float>(hidden));
    Tensor output = Tensor::zeros({rows, 3});
    {
        auto destination = output.mutable_data();
        const auto source = normalized_value.data();
        const auto weights = scorer_value.data();
        const auto slope_data = slopes_value.data();
        const auto offsets = base_value.data();
        for (std::size_t row = 0; row < rows; ++row) {
            float score = 0.0F;
            for (std::size_t d = 0; d < hidden; ++d) score += source[row * hidden + d] * weights[d];
            score *= score_scale;
            for (std::size_t component = 0; component < 3; ++component) {
                destination[row * 3 + component] = sigmoid(
                    slope_data[component] * score + offsets[layer_index * 3 + component]);
            }
        }
    }
    return tape.apply({normalized, scorer, slopes, base_logits}, std::move(output),
        [normalized_value, scorer_value, slopes_value, base_value, rows, hidden, score_scale,
         layer_index](const Tensor& gradient, std::span<Tensor> gradients) {
            auto d_normalized = gradients[0].mutable_data();
            auto d_scorer = gradients[1].mutable_data();
            auto d_slopes = gradients[2].mutable_data();
            auto d_base = gradients[3].mutable_data();
            const auto source = normalized_value.data();
            const auto weights = scorer_value.data();
            const auto slope_data = slopes_value.data();
            const auto offsets = base_value.data();
            const auto upstream = gradient.data();
            for (std::size_t row = 0; row < rows; ++row) {
                float score = 0.0F;
                for (std::size_t d = 0; d < hidden; ++d) score += source[row * hidden + d] * weights[d];
                score *= score_scale;
                float d_score = 0.0F;
                for (std::size_t component = 0; component < 3; ++component) {
                    const float gate = sigmoid(slope_data[component] * score +
                                               offsets[layer_index * 3 + component]);
                    const float d_logit = upstream[row * 3 + component] * gate * (1.0F - gate);
                    d_score += d_logit * slope_data[component];
                    d_slopes[component] += d_logit * score;
                    d_base[layer_index * 3 + component] += d_logit;
                }
                for (std::size_t d = 0; d < hidden; ++d) {
                    d_scorer[d] += d_score * score_scale * source[row * hidden + d];
                    d_normalized[row * hidden + d] = d_score * score_scale * weights[d];
                }
            }
        });
}

Value residual_mix(Tape& tape, Value base, Value a, Value b, Value gates,
                   std::size_t component_a, std::size_t component_b) {
    const auto base_value = base.data();
    const auto a_value = a.data();
    const auto b_value = b.data();
    const auto gates_value = gates.data();
    require_rank2(base_value, "residual base");
    require_rank2(a_value, "residual contribution a");
    require_rank2(b_value, "residual contribution b");
    require_rank2(gates_value, "residual gates");
    const auto rows = base_value.shape()[0];
    const auto width = base_value.shape()[1];
    if (a_value.shape()[0] != rows || a_value.shape()[1] != width ||
        b_value.shape()[0] != rows || b_value.shape()[1] != width) {
        throw std::invalid_argument("residual contributions must match the base shape");
    }
    if (gates_value.shape()[0] != rows || gates_value.shape()[1] != 3) {
        throw std::invalid_argument("residual gates must be [rows, 3]");
    }
    if (component_a >= 3 || component_b >= 3 || component_a == component_b) {
        throw std::invalid_argument("residual gate components must differ and be in range");
    }
    Tensor output = Tensor::zeros(base_value.shape());
    {
        auto destination = output.mutable_data();
        const auto base_data = base_value.data();
        const auto a_data = a_value.data();
        const auto b_data = b_value.data();
        const auto gate_data = gates_value.data();
        for (std::size_t row = 0; row < rows; ++row) {
            const float gate_a = gate_data[row * 3 + component_a];
            const float gate_b = gate_data[row * 3 + component_b];
            for (std::size_t d = 0; d < width; ++d) {
                const auto index = row * width + d;
                destination[index] = base_data[index] + gate_a * a_data[index] +
                                     gate_b * b_data[index];
            }
        }
    }
    return tape.apply({base, a, b, gates}, std::move(output),
        [a_value, b_value, gates_value, rows, width, component_a, component_b]
        (const Tensor& gradient, std::span<Tensor> gradients) {
            auto d_base = gradients[0].mutable_data();
            auto d_a = gradients[1].mutable_data();
            auto d_b = gradients[2].mutable_data();
            auto d_gates = gradients[3].mutable_data();
            const auto a_data = a_value.data();
            const auto b_data = b_value.data();
            const auto gate_data = gates_value.data();
            const auto upstream = gradient.data();
            for (std::size_t row = 0; row < rows; ++row) {
                const float gate_a = gate_data[row * 3 + component_a];
                const float gate_b = gate_data[row * 3 + component_b];
                float sum_a = 0.0F;
                float sum_b = 0.0F;
                for (std::size_t d = 0; d < width; ++d) {
                    const auto index = row * width + d;
                    const float upstream_value = upstream[index];
                    d_base[index] = upstream_value;
                    d_a[index] = gate_a * upstream_value;
                    d_b[index] = gate_b * upstream_value;
                    sum_a += upstream_value * a_data[index];
                    sum_b += upstream_value * b_data[index];
                }
                d_gates[row * 3 + component_a] = sum_a;
                d_gates[row * 3 + component_b] = sum_b;
            }
        });
}

Value residual_mix(Tape& tape, Value base, Value a, Value gates, std::size_t component) {
    const auto base_value = base.data();
    const auto a_value = a.data();
    const auto gates_value = gates.data();
    require_rank2(base_value, "residual base");
    require_rank2(a_value, "residual contribution");
    require_rank2(gates_value, "residual gates");
    const auto rows = base_value.shape()[0];
    const auto width = base_value.shape()[1];
    if (a_value.shape()[0] != rows || a_value.shape()[1] != width) {
        throw std::invalid_argument("residual contribution must match the base shape");
    }
    if (gates_value.shape()[0] != rows || gates_value.shape()[1] != 3) {
        throw std::invalid_argument("residual gates must be [rows, 3]");
    }
    if (component >= 3) throw std::invalid_argument("residual gate component is out of range");
    Tensor output = Tensor::zeros(base_value.shape());
    {
        auto destination = output.mutable_data();
        const auto base_data = base_value.data();
        const auto a_data = a_value.data();
        const auto gate_data = gates_value.data();
        for (std::size_t row = 0; row < rows; ++row) {
            const float gate = gate_data[row * 3 + component];
            for (std::size_t d = 0; d < width; ++d) {
                const auto index = row * width + d;
                destination[index] = base_data[index] + gate * a_data[index];
            }
        }
    }
    return tape.apply({base, a, gates}, std::move(output),
        [a_value, gates_value, rows, width, component](const Tensor& gradient,
                                                       std::span<Tensor> gradients) {
            auto d_base = gradients[0].mutable_data();
            auto d_a = gradients[1].mutable_data();
            auto d_gates = gradients[2].mutable_data();
            const auto a_data = a_value.data();
            const auto gate_data = gates_value.data();
            const auto upstream = gradient.data();
            for (std::size_t row = 0; row < rows; ++row) {
                const float gate = gate_data[row * 3 + component];
                float total = 0.0F;
                for (std::size_t d = 0; d < width; ++d) {
                    const auto index = row * width + d;
                    const float upstream_value = upstream[index];
                    d_base[index] = upstream_value;
                    d_a[index] = gate * upstream_value;
                    total += upstream_value * a_data[index];
                }
                d_gates[row * 3 + component] = total;
            }
        });
}

} // namespace chimera::train::ops
