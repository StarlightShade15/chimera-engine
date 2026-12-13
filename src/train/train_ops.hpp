#pragma once

#include "chimera/autograd/tape.hpp"
#include "chimera/model/config.hpp"
#include "chimera/train/trainable_model.hpp"

#include <cstdint>
#include <vector>

namespace chimera::train::ops {

// Every op below is a differentiable composite with a hand-derived backward pass.
// Tensors are rank-2 and laid out as [(batch*sequence), features], which is the same
// row order the inference layers use after their [batch, sequence, hidden] reshape.

[[nodiscard]] autograd::Value embedding(autograd::Tape& tape, autograd::Value table,
                                        const std::vector<std::uint32_t>& ids);

// Zeroes padded rows (and their gradients). Padding must contribute nothing, exactly
// like the inference forward, which leaves padded hidden rows at zero.
[[nodiscard]] autograd::Value mask_rows(autograd::Tape& tape, autograd::Value input,
                                        const std::vector<bool>& valid);

// Hashed bigram/trigram factor table lookup. Backward scatters into the touched rows
// only; repeated rows accumulate, which is the correct sum for a shared embedding.
[[nodiscard]] autograd::Value engram_features(
    autograd::Tape& tape, autograd::Value bigram, autograd::Value trigram,
    const std::vector<std::vector<std::uint32_t>>& tokens,
    const model::ChimeraConfig& config, const Layout& layout);

// out = a * b^T with a [rows, inner] and b [columns, inner].
[[nodiscard]] autograd::Value matmul_transpose_b(autograd::Tape& tape, autograd::Value a,
                                                  autograd::Value b);

[[nodiscard]] autograd::Value causal_conv(autograd::Tape& tape, autograd::Value input,
                                          autograd::Value coefficients, const Layout& layout);

[[nodiscard]] autograd::Value rope(autograd::Tape& tape, autograd::Value input,
                                   std::size_t heads, std::size_t head_dim, double theta,
                                   const Layout& layout);

[[nodiscard]] autograd::Value gqa_attention(autograd::Tape& tape, autograd::Value q,
                                            autograd::Value k, autograd::Value v,
                                            const model::ChimeraConfig& config,
                                            const Layout& layout);

[[nodiscard]] autograd::Value deltanet(autograd::Tape& tape, autograd::Value q,
                                       autograd::Value k, autograd::Value v,
                                       autograd::Value z, autograd::Value beta,
                                       autograd::Value decay, std::size_t heads,
                                       std::size_t head_dim, const Layout& layout);

[[nodiscard]] autograd::Value controller_gates(autograd::Tape& tape,
                                               autograd::Value normalized,
                                               autograd::Value scorer,
                                               autograd::Value slopes,
                                               autograd::Value base_logits,
                                               std::size_t layer_index);

// out = base + gates[:, component_a] * a + gates[:, component_b] * b
[[nodiscard]] autograd::Value residual_mix(autograd::Tape& tape, autograd::Value base,
                                           autograd::Value a, autograd::Value b,
                                           autograd::Value gates,
                                           std::size_t component_a,
                                           std::size_t component_b);

// out = base + gates[:, component] * a
[[nodiscard]] autograd::Value residual_mix(autograd::Tape& tape, autograd::Value base,
                                           autograd::Value a, autograd::Value gates,
                                           std::size_t component);

} // namespace chimera::train::ops
