#pragma once

#include <cstdint>

namespace chimera::train {

enum class ScheduleType { Constant, Linear, Cosine };

struct ScheduleConfig {
    ScheduleType type = ScheduleType::Constant;
    double peak_learning_rate = 3.0e-4;
    double minimum_learning_rate = 0.0;
    std::uint64_t warmup_steps = 0;
    // Length of the schedule in updates; 0 means "no decay" (constant after warmup).
    // The schedule covers local steps [0, total_steps) measured from `origin_step`.
    std::uint64_t total_steps = 0;
    // Global optimizer step at which the schedule's local step 0 sits. Warmup and
    // decay count from here, so a fine-tune resumed at step N with origin N starts at
    // the peak instead of at the floor of a schedule anchored to step 0. Steps before
    // the origin hold the schedule's first value. Default 0 preserves the original
    // "schedule starts at step 0" behaviour.
    std::uint64_t origin_step = 0;

    void validate() const;
};

// Step-based schedule evaluated after each optimizer update. `at(0)` is the first update.
class LearningRateSchedule {
public:
    explicit LearningRateSchedule(ScheduleConfig config);

    [[nodiscard]] double at(std::uint64_t step) const;
    [[nodiscard]] const ScheduleConfig& config() const noexcept { return config_; }

private:
    ScheduleConfig config_;
};

} // namespace chimera::train
