#pragma once

#include "chimera/train/schedule.hpp"
#include "chimera/train/trainable_model.hpp"
#include "chimera/training/optimizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace chimera::train {

struct TrainingConfig {
    // Peak learning rate. Before the schedule was wired in this was the constant rate for
    // every update, which is why long text runs plateaued instead of settling.
    float learning_rate = 3.0e-4F;
    ScheduleType schedule = ScheduleType::Constant;
    double minimum_learning_rate = 0.0;
    std::uint64_t warmup_steps = 0;
    // Length of the decay in updates, counted from `schedule_origin`. 0 means "no decay"
    // (constant after warmup). The schedule is evaluated from the absolute step, so
    // resuming mid-run reproduces exactly the learning rate the uninterrupted run would
    // have used.
    std::uint64_t total_steps = 0;
    // Global step at which the schedule's local step 0 sits. Set this to the resume step
    // for a fine-tune: a cosine fine-tune started at step 1000 with origin 1000 and
    // total_steps 100 begins at the peak and ends at the floor. Default 0 preserves the
    // original "schedule starts at step 0" behaviour.
    std::uint64_t schedule_origin = 0;
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float epsilon = 1.0e-8F;
    float weight_decay = 0.01F;
    double max_gradient_norm = 1.0;
    std::size_t gradient_accumulation = 1;
    std::uint64_t seed = 1;
    bool checkpoint_layers = false;

    void validate() const;
};

struct Batch {
    std::vector<std::vector<std::uint32_t>> inputs;
    std::vector<std::vector<std::int64_t>> targets;
    // Optional per-target loss weights aligned with `targets`: 0 on a prompt token,
    // 1 on a supervised token. The data loader fills this from the chat template;
    // an empty vector keeps the original "every target counts" behaviour. Masking is
    // done here, at the data/batch layer, so the loss never inspects token text.
    std::vector<std::vector<float>> loss_mask;
};

struct StepReport {
    double loss = 0.0;             // microbatch loss for this accumulate() call
    double accumulated_loss = 0.0; // running mean over the pending microbatches
    double gradient_norm = 0.0;    // pre-clip norm at the optimizer step
    double learning_rate = 0.0;    // scheduled learning rate of the optimizer step that ran
    bool updated = false;          // an optimizer step ran
    bool skipped_nonfinite = false;
};

// Deterministic CPU FP32 training driver: forward, backward, gradient accumulation,
// global-norm clipping, AdamW, non-finite detection, and checkpoint save/resume.
class Trainer {
public:
    Trainer(TrainableChimera& model, TrainingConfig config);

    [[nodiscard]] StepReport accumulate(const Batch& batch);

    [[nodiscard]] const TrainingConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TrainableChimera& model() const noexcept { return *model_; }
    [[nodiscard]] TrainableChimera& model() noexcept { return *model_; }
    [[nodiscard]] const training::AdamW& optimizer() const noexcept { return optimizer_; }
    [[nodiscard]] std::uint64_t steps() const noexcept { return steps_; }
    [[nodiscard]] std::uint64_t microbatches() const noexcept { return microbatches_; }
    [[nodiscard]] std::uint64_t tokens_seen() const noexcept { return tokens_seen_; }
    [[nodiscard]] std::size_t pending_microbatches() const noexcept { return pending_; }
    [[nodiscard]] std::uint64_t skipped_steps() const noexcept { return skipped_steps_; }

    // Tokenizer blob stored in (and restored from) the checkpoint, so a resumed run or
    // later generation uses the exact vocabulary the weights were trained with.
    [[nodiscard]] const std::string& tokenizer() const noexcept { return tokenizer_; }
    void set_tokenizer(std::string tokenizer) { tokenizer_ = std::move(tokenizer); }

    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    void apply_optimizer_step();
    void clear_gradients();

    TrainableChimera* model_ = nullptr;
    TrainingConfig config_;
    training::AdamW optimizer_;
    LearningRateSchedule schedule_;
    std::vector<tensor::Tensor> accumulated_gradients_;
    std::vector<training::ParameterGradient> pairs_;
    double pending_loss_sum_ = 0.0;
    std::size_t pending_ = 0;
    std::uint64_t steps_ = 0;
    std::uint64_t microbatches_ = 0;
    std::uint64_t tokens_seen_ = 0;
    std::uint64_t skipped_steps_ = 0;
    std::string tokenizer_;
};

} // namespace chimera::train
