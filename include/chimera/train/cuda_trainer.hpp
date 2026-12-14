#pragma once

#include "chimera/checkpoint/checkpoint.hpp"
#include "chimera/model/config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace chimera::train {

// GPU training path for the Chimera architecture.
//
// Batch is global. Replicas process disjoint rows and reduce gradients to
// tensor owners before a single global clip and AdamW step.
enum class ActivationPolicy { Auto, Keep, Recompute, Host };
enum class Storage { Float32, Float16, BFloat16 };
//
// This is a second implementation of the same maths, not a device backend for the
// CPU autograd tape. The tape is a closure graph over host tensors; making it
// device-aware would mean rewriting every raw access site. A duplicated path that
// can be diffed against the tape is the smaller risk, and `chimera_gpu_train
// --check` performs exactly that diff before any training happens.
struct CudaTrainConfig {
    model::ChimeraConfig model;
    std::size_t batch = 2;
    std::size_t sequence = 32;
    float learning_rate = 3.0e-4F;
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float epsilon = 1.0e-8F;
    float weight_decay = 0.0F;
    float clip_grad_norm = 1.0F;
    // Model initialisation seed, passed to the same initialiser the CPU model uses.
    std::uint64_t seed = 1;

    // Optional per-device scratch ceiling. Zero selects the planned size.
    std::size_t arena_bytes = 0;
    std::vector<int> devices{0};
    std::size_t micro_batch = 0; // upper bound per GPU, zero for automatic
    std::size_t device_budget = 0; // per GPU, bytes, zero uses available memory
    std::size_t host_budget = 0;   // total offload buffers, bytes
    ActivationPolicy activations = ActivationPolicy::Auto;
    Storage checkpoint_storage = Storage::Float32;
    bool auto_offload = false; // allow host placement when a row otherwise cannot fit
    bool offload_optimizer = false;
    bool offload_weights = false;
    bool compress_moments = false; // blockwise 8-bit storage in host RAM
    // Data-parallel: every device holds the full model and processes a slice of the
    // global batch. Gradients are summed at the tensor owners and the updated weights
    // are published back, exactly like shared tensors always are. Uses more VRAM than
    // layer sharding (one full weight copy per device) and is the fast mode when the
    // model fits several times over.
    bool replicate = false;

    // Per-section device timing. Each section boundary synchronises, so this costs
    // a few milliseconds per step and is a diagnostic, not a run mode.
    bool profile_sections = false;
};

// Wall-clock split of one step, in seconds. Only the fields enabled by
// CudaTrainConfig::profile_sections are filled; the rest stay zero.
struct CudaProfile {
    double clear_gradients = 0.0;
    double engram_and_embedding = 0.0;
    double deltanet_forward = 0.0;
    double attention_forward = 0.0;
    double head = 0.0;  // final norm, tied logits, cross entropy
    double tail_backward = 0.0;
    double deltanet_backward = 0.0;
    double attention_backward = 0.0;
    // The three kernels plus the two RoPE passes, so the 10 ms the single 6M attention
    // layer spends here can be attributed rather than guessed at.
    double attention_score_backward = 0.0;
    double attention_query_backward = 0.0;
    double attention_kv_backward = 0.0;
    double embedding_backward = 0.0;
    double gradient_norm = 0.0;
    double optimizer = 0.0;
    double reduction = 0.0;
    // Layer decomposition, summed over the backward loop. `layer_setup` covers
    // activation prefetch or replay; the other three partition the rest.
    double layer_setup = 0.0;
    double layer_ffn_backward = 0.0;
    double layer_kernel_backward = 0.0;
    double layer_project_backward = 0.0;
    std::uint64_t transferred_bytes = 0;
};

struct CudaStepStats {
    double loss = 0.0;
    double gradient_norm = 0.0;
    double forward_seconds = 0.0;
    double backward_seconds = 0.0;
    double update_seconds = 0.0;
    bool updated = false;
    bool skipped_nonfinite = false;
    CudaProfile profile;
};

class CudaTrainer {
public:
    explicit CudaTrainer(const CudaTrainConfig& config);
    CudaTrainer(const CudaTrainConfig& config, const std::string& path,
                checkpoint::Checkpoint& metadata);
    ~CudaTrainer();

    CudaTrainer(const CudaTrainer&) = delete;
    CudaTrainer& operator=(const CudaTrainer&) = delete;
    CudaTrainer(CudaTrainer&&) noexcept;
    CudaTrainer& operator=(CudaTrainer&&) noexcept;

    [[nodiscard]] static bool available() noexcept;
    [[nodiscard]] static std::string device_name(int device = 0);
    // "N MiB free of M MiB", straight from the driver. On a rented card this is the first
    // thing to look at when an allocation fails.
    [[nodiscard]] static std::string memory_summary(int device = 0);
    [[nodiscard]] std::string memory_report(bool detailed = false) const;
    void set_learning_rate(float rate);

    [[nodiscard]] const model::ChimeraConfig& config() const noexcept;
    [[nodiscard]] std::uint64_t parameter_count() const noexcept;
    [[nodiscard]] std::uint64_t optimizer_step() const noexcept;

    // Device <- host copies of every parameter value, matched by name. Parameters
    // present in the trainer but absent here keep their initialisation.
    void load_parameters(const std::vector<checkpoint::TensorRecord>& records);
    [[nodiscard]] std::vector<checkpoint::TensorRecord> parameters() const;
    [[nodiscard]] std::vector<std::vector<float>> first_moments() const;
    [[nodiscard]] std::vector<std::vector<float>> second_moments() const;
    void save_checkpoint(const std::string& path, const checkpoint::Checkpoint& metadata) const;
    void restore_optimizer(std::uint64_t step, const std::vector<std::vector<float>>& first,
                           const std::vector<std::vector<float>>& second);

    // One optimisation step. `ids` and `targets` are row-major batch * sequence;
    // targets equal to `ignore_index` contribute no loss and no gradient. The device
    // loss carries no separate weight vector, so a per-token prompt mask is expressed
    // by writing `ignore_index` into the masked target positions; the loss is then
    // averaged over the remaining targets, matching the CPU masked mean.
    //
    // `lengths`, when non-empty, gives the number of real tokens per row. Positions at
    // or beyond a row's length are never read by attention, the convolution or the
    // DeltaNet recurrence, and their loss gradient rows are zero, so padding cannot
    // leak into a real position or into any parameter gradient. An empty vector means
    // every row is `sequence` long.
    CudaStepStats step(const std::vector<std::uint32_t>& ids,
                       const std::vector<std::int64_t>& targets,
                       std::int64_t ignore_index = -1,
                       const std::vector<int>& lengths = {});

    // Forward + backward with gradients accumulated, weights untouched.
    [[nodiscard]] std::vector<std::vector<float>> gradients_for(
        const std::vector<std::uint32_t>& ids, const std::vector<std::int64_t>& targets,
        std::int64_t ignore_index, double* loss, const std::vector<int>& lengths = {});
    [[nodiscard]] std::vector<std::string> parameter_names() const;

    void zero_gradients();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace chimera::train
