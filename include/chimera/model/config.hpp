#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace chimera::model {

enum class LayerType { DeltaNet, GqaSparseAttention };

struct ChimeraConfig {
    std::size_t hidden_size = 1280;
    std::size_t vocab_size = 64000;
    std::size_t ffn_intermediate_size = 3712;
    std::size_t context_length = 2048;
    std::size_t target_context_length = 8192;
    std::size_t delta_heads = 20;
    std::size_t attention_heads = 20;
    std::size_t kv_heads = 4;
    std::size_t head_dim = 64;
    std::size_t delta_kernel_size = 4;
    std::size_t local_attention_window = 512;
    std::size_t historical_block_size = 128;
    std::size_t engram_bigram_rows = 99488;
    std::size_t engram_trigram_rows = 149232;
    std::size_t engram_factor_size = 256;
    std::uint64_t engram_bigram_seed = 0x00C1A0B1ULL;
    std::uint64_t engram_trigram_seed = 0x00C1A0B3ULL;
    bool tie_word_embeddings = true;
    double rope_theta = 10000.0;
    float rms_epsilon = 1.0e-5F;
    std::vector<LayerType> layer_pattern;
    std::vector<std::size_t> historical_attention_blocks;

    [[nodiscard]] static ChimeraConfig chimera_600m();
    void validate() const;
    [[nodiscard]] std::string to_json() const;
    [[nodiscard]] static ChimeraConfig from_json(const std::string& json);
};

[[nodiscard]] const char* to_string(LayerType type) noexcept;
[[nodiscard]] LayerType layer_type_from_string(const std::string& value);

} // namespace chimera::model
