#include "chimera/model/model.hpp"
#include "model_internal.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace chimera::model {
namespace {
constexpr std::uint32_t kBos = 0xffffffffU;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t splitmix_finalize(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

float projection_init_limit(const ChimeraConfig& config) {
    if (config.engram_factor_size > std::numeric_limits<std::size_t>::max() - config.hidden_size) {
        throw std::overflow_error("Engram projection initialization dimensions overflow");
    }
    return std::sqrt(6.0F / static_cast<float>(config.engram_factor_size + config.hidden_size));
}

} // namespace

EngramMemory::EngramMemory(ParameterStore& store, const ChimeraConfig& config)
    : config_(detail::validated_config(config)),
      bigram_table_(store.add_uniform("engram.bigram_table",
          {config_.engram_bigram_rows, config_.engram_factor_size}, 0.01F)),
      trigram_table_(store.add_uniform("engram.trigram_table",
          {config_.engram_trigram_rows, config_.engram_factor_size}, 0.01F)),
      projection_(store.add_uniform("engram.projection",
          {config_.engram_factor_size, config_.hidden_size}, projection_init_limit(config_))) {}

std::uint64_t EngramMemory::hash_ngram(std::span<const std::uint32_t> tokens,
                                      std::uint64_t seed) {
    std::uint64_t hash = kFnvOffset ^ seed;
    for (const auto token : tokens) {
        for (unsigned int byte = 0; byte < 4; ++byte) {
            hash ^= static_cast<std::uint8_t>((token >> (byte * 8)) & 0xffU);
            hash *= kFnvPrime;
        }
    }
    return splitmix_finalize(hash);
}

tensor::Tensor EngramMemory::lookup(
    const std::vector<std::vector<std::uint32_t>>& tokens) const {
    std::size_t sequence = 0;
    for (const auto& row : tokens) sequence = std::max(sequence, row.size());
    if (sequence > config_.context_length) throw std::invalid_argument("Engram sequence exceeds context length");
    for (const auto& row : tokens) {
        for (const auto token : row) {
            if (token >= config_.vocab_size) throw std::out_of_range("Engram token ID exceeds vocabulary");
        }
    }
    const auto batch = tokens.size();
    const auto positions = detail::checked_multiply(batch, sequence, "Engram lookup positions");
    tensor::Tensor features = tensor::Tensor::zeros({positions, config_.engram_factor_size});
    auto feature_data = features.mutable_data();
    const auto bigram = bigram_table_->value.data();
    const auto trigram = trigram_table_->value.data();
    const auto factor_size = config_.engram_factor_size;

    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t pos = 0; pos < tokens[b].size(); ++pos) {
            // Position pos sees only earlier IDs: [t-2,t-1] and [t-3,t-2,t-1].
            const std::array<std::uint32_t, 2> bi = {
                pos >= 2 ? tokens[b][pos - 2] : kBos,
                pos >= 1 ? tokens[b][pos - 1] : kBos
            };
            const std::array<std::uint32_t, 3> tri = {
                pos >= 3 ? tokens[b][pos - 3] : kBos,
                pos >= 2 ? tokens[b][pos - 2] : kBos,
                pos >= 1 ? tokens[b][pos - 1] : kBos
            };
            const auto bi_row = hash_ngram(bi, config_.engram_bigram_seed) % config_.engram_bigram_rows;
            const auto tri_row = hash_ngram(tri, config_.engram_trigram_seed) % config_.engram_trigram_rows;
            const auto output_row = (b * sequence + pos) * factor_size;
            const auto bigram_row = static_cast<std::size_t>(bi_row) * factor_size;
            const auto trigram_row = static_cast<std::size_t>(tri_row) * factor_size;
            for (std::size_t d = 0; d < factor_size; ++d) {
                feature_data[output_row + d] = bigram[bigram_row + d] + trigram[trigram_row + d];
            }
        }
    }
    return backend::cpu::matmul(features, projection_->value)
        .reshape({batch, sequence, config_.hidden_size});
}

tensor::Tensor EngramMemory::lookup_context(std::span<const std::uint32_t> previous) const {
    if (previous.size() > 3) {
        throw std::invalid_argument("Engram context accepts at most three prior token IDs");
    }
    for (const auto token : previous) {
        if (token >= config_.vocab_size) throw std::out_of_range("Engram token ID exceeds vocabulary");
    }
    // Same padding rule as the batched lookup: missing history is the BOS sentinel.
    const std::array<std::uint32_t, 2> bi = {
        previous.size() >= 2 ? previous[previous.size() - 2] : kBos,
        previous.size() >= 1 ? previous[previous.size() - 1] : kBos
    };
    const std::array<std::uint32_t, 3> tri = {
        previous.size() >= 3 ? previous[previous.size() - 3] : kBos,
        previous.size() >= 2 ? previous[previous.size() - 2] : kBos,
        previous.size() >= 1 ? previous[previous.size() - 1] : kBos
    };
    const auto bigram = bigram_table_->value.data();
    const auto trigram = trigram_table_->value.data();
    const auto factor_size = config_.engram_factor_size;
    const auto bi_row = static_cast<std::size_t>(
        hash_ngram(bi, config_.engram_bigram_seed) % config_.engram_bigram_rows);
    const auto tri_row = static_cast<std::size_t>(
        hash_ngram(tri, config_.engram_trigram_seed) % config_.engram_trigram_rows);
    tensor::Tensor features = tensor::Tensor::zeros({1, factor_size});
    auto feature_data = features.mutable_data();
    for (std::size_t d = 0; d < factor_size; ++d) {
        feature_data[d] = bigram[bi_row * factor_size + d] + trigram[tri_row * factor_size + d];
    }
    return backend::cpu::matmul(features, projection_->value);
}

} // namespace chimera::model
