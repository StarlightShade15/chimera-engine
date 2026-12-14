#pragma once

#include "chimera/model/config.hpp"
#include "chimera/model/kv_cache.hpp"
#include "chimera/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace chimera::model {

struct Parameter {
    std::string name;
    tensor::Tensor value;
};
using ParameterPtr = std::shared_ptr<Parameter>;

class ParameterStore {
public:
    explicit ParameterStore(std::uint64_t seed = 1);
    ParameterPtr add_uniform(std::string name, tensor::Shape shape, float limit);
    ParameterPtr add_constant(std::string name, tensor::Shape shape, float value);
    [[nodiscard]] const std::vector<ParameterPtr>& parameters() const noexcept { return parameters_; }
    [[nodiscard]] ParameterPtr find(const std::string& name) const;
    [[nodiscard]] std::uint64_t count_parameters() const;

private:
    std::uint64_t next_random();
    float uniform(float low, float high);
    std::uint64_t random_state_;
    std::vector<ParameterPtr> parameters_;
};

// Per-component parameter ledger for a configuration. The groups sum exactly to
// parameter_count_from_config(), and the same arithmetic drives model construction, so a
// mismatch is caught by the constructor's ledger check.
struct ParameterGroup {
    std::string name;
    std::uint64_t parameters = 0;
};
[[nodiscard]] std::vector<ParameterGroup> parameter_breakdown(const ChimeraConfig& config);
[[nodiscard]] std::uint64_t parameter_count_from_config(const ChimeraConfig& config);

class Linear {
public:
    Linear(ParameterStore& store, std::string name, std::size_t input_size,
           std::size_t output_size);
    [[nodiscard]] tensor::Tensor forward(const tensor::Tensor& input) const;
    [[nodiscard]] std::size_t input_size() const noexcept { return input_size_; }
    [[nodiscard]] std::size_t output_size() const noexcept { return output_size_; }
    [[nodiscard]] const ParameterPtr& weight() const noexcept { return weight_; }
private:
    std::size_t input_size_;
    std::size_t output_size_;
    ParameterPtr weight_;
};

class RMSNorm {
public:
    RMSNorm(ParameterStore& store, std::string name, std::size_t width, float epsilon);
    [[nodiscard]] tensor::Tensor forward(const tensor::Tensor& input) const;
private:
    float epsilon_;
    ParameterPtr weight_;
};

class SwiGLU {
public:
    SwiGLU(ParameterStore& store, std::string name, std::size_t hidden_size,
           std::size_t intermediate_size);
    [[nodiscard]] tensor::Tensor forward(const tensor::Tensor& input) const;
private:
    Linear gate_;
    Linear up_;
    Linear down_;
};

class DeltaNetState {
public:
    DeltaNetState(std::size_t batch, std::size_t heads, std::size_t head_dim,
                  std::size_t kernel_size, std::size_t hidden_size);
    void reset();
    [[nodiscard]] std::vector<std::byte> serialize() const;
    [[nodiscard]] static DeltaNetState deserialize(std::span<const std::byte> bytes);

    std::size_t batch;
    std::size_t heads;
    std::size_t head_dim;
    std::size_t kernel_size;
    std::size_t hidden_size;
    std::vector<float> recurrent;
    std::vector<float> q_history;
    std::vector<float> k_history;
    std::vector<float> v_history;
};

class DeltaNetLayer {
public:
    DeltaNetLayer(ParameterStore& store, std::string name, const ChimeraConfig& config);
    [[nodiscard]] tensor::Tensor forward(const tensor::Tensor& input,
                                         DeltaNetState& state,
                                         const std::vector<std::size_t>& valid_lengths = {}) const;
private:
    ChimeraConfig config_;
    Linear query_;
    Linear key_;
    Linear value_;
    Linear gate_;
    Linear output_;
    Linear beta_;
    Linear decay_;
    ParameterPtr query_conv_;
    ParameterPtr key_conv_;
    ParameterPtr value_conv_;
};

// Key positions attended by `query_position` under the configured sparse policy: the
// causal local window plus any selected historical blocks. Exposed so alternative
// selection strategies can be swapped in and tested without rewriting the model.
void attention_key_positions(const ChimeraConfig& config, std::size_t query_position,
                             std::vector<std::size_t>& output);

class SparseGqaAttention {
public:
    SparseGqaAttention(ParameterStore& store, std::string name, const ChimeraConfig& config);
    [[nodiscard]] tensor::Tensor forward(const tensor::Tensor& input,
                                         const std::vector<std::size_t>& valid_lengths = {}) const;
    // Cached single-token step: input is [batch, hidden], `position` is the absolute
    // position of that token. Attends over the retained keys selected by
    // attention_key_positions() and appends the new key/value pair to `cache`.
    [[nodiscard]] tensor::Tensor forward_step(const tensor::Tensor& input, KvCache& cache,
                                             std::size_t position) const;
private:
    ChimeraConfig config_;
    Linear query_;
    Linear key_;
    Linear value_;
    Linear output_;
};

class EngramMemory {
public:
    EngramMemory(ParameterStore& store, const ChimeraConfig& config);
    [[nodiscard]] tensor::Tensor lookup(const std::vector<std::vector<std::uint32_t>>& tokens) const;
    // Single-position lookup for streaming decode: `previous` holds at most the three
    // ids before the position being decoded (oldest first); returns [1, hidden].
    [[nodiscard]] tensor::Tensor lookup_context(std::span<const std::uint32_t> previous) const;
    [[nodiscard]] static std::uint64_t hash_ngram(std::span<const std::uint32_t> tokens,
                                                  std::uint64_t seed);
private:
    ChimeraConfig config_;
    ParameterPtr bigram_table_;
    ParameterPtr trigram_table_;
    ParameterPtr projection_;
};

class MemoryController {
public:
    MemoryController(ParameterStore& store, std::size_t hidden_size, std::size_t layer_count);
    [[nodiscard]] tensor::Tensor gates(const tensor::Tensor& normalized_input,
                                       std::size_t layer_index) const;
private:
    std::size_t hidden_size_;
    std::size_t layer_count_;
    ParameterPtr scorer_;
    ParameterPtr slopes_;
    ParameterPtr base_logits_;
};

// Streaming decode state: one recurrent state per DeltaNet layer, one KV cache per
// sparse-attention layer, the next absolute position and the last three token ids used
// by the Engram bigram/trigram lookup. Building it allocates the whole decode footprint
// up front, so a generation loop performs no per-token allocation of state.
struct DecodeState {
    std::size_t batch = 0;
    std::vector<std::size_t> position;
    std::vector<std::vector<std::uint32_t>> recent;
    std::vector<DeltaNetState> deltanet;
    std::vector<KvCache> caches;
    std::uint64_t steps = 0;
};

// Per-section wall time of forward_step, filled only when `profile` is set. The
// arithmetic is untouched; the clocks are six per layer, far below the millisecond
// scale of a token.
struct DecodeProfile {
    bool enabled = false;
    double norm1 = 0.0;
    double gates1 = 0.0;
    double mixer = 0.0;
    double norm2 = 0.0;
    double ffn = 0.0;
    double gates2 = 0.0;
    double mix = 0.0;
    std::uint64_t calls = 0;
};

class ChimeraModel {
public:
    explicit ChimeraModel(ChimeraConfig config,
                          std::uint64_t seed = 1,
                          std::uint64_t maximum_parameter_bytes = 512ULL * 1024ULL * 1024ULL);
    [[nodiscard]] tensor::Tensor forward(const std::vector<std::vector<std::uint32_t>>& tokens) const;
    [[nodiscard]] std::uint64_t count_parameters() const;
    [[nodiscard]] const std::vector<ParameterPtr>& parameters() const noexcept { return store_.parameters(); }
    [[nodiscard]] const ChimeraConfig& config() const noexcept { return config_; }
    [[nodiscard]] ParameterPtr find_parameter(const std::string& name) const { return store_.find(name); }

    // Streaming decode. `kv_capacity` defaults to context_length; a smaller capacity
    // evicts the oldest keys, which turns attention into the sliding-window policy.
    [[nodiscard]] DecodeState make_decode_state(std::size_t batch,
                                                std::size_t kv_capacity = 0) const;
    // Advances every row by one token at its current position and returns the final
    // normalised hidden state [batch, hidden]. All rows must share one position.
    [[nodiscard]] tensor::Tensor forward_step(const std::vector<std::uint32_t>& tokens,
                                              DecodeState& state) const;
    // Tied output projection: [rows, hidden] -> [rows, vocab]. The transposed embedding
    // is cached; call invalidate_output_weights() after mutating parameters.
    [[nodiscard]] tensor::Tensor project_logits(const tensor::Tensor& hidden) const;
    void invalidate_output_weights() const { output_weights_.reset(); }

    mutable DecodeProfile profile;

private:
    struct Block {
        Block(LayerType layer_type, ParameterStore& store, const ChimeraConfig& config,
              std::size_t layer_index);
        LayerType type;
        RMSNorm norm1;
        RMSNorm norm2;
        SwiGLU ffn;
        std::unique_ptr<DeltaNetLayer> deltanet;
        std::unique_ptr<SparseGqaAttention> attention;
    };

    ChimeraConfig config_;
    ParameterStore store_;
    ParameterPtr embedding_;
    EngramMemory engram_;
    MemoryController controller_;
    std::vector<Block> blocks_;
    RMSNorm final_norm_;
    mutable std::optional<tensor::Tensor> output_weights_;
};

} // namespace chimera::model
