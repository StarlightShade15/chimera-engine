#pragma once

#include <cstdint>

namespace chimera::train {

enum class ScheduleType { Constant, Linear, Cosine };

struct ScheduleConfig {
    ScheduleType type = ScheduleType::Constant;
    double peak_learning_rate = 3.0e-4;
    double minimum_learning_rate = 0.0;
    std::uint64_t warmup_steps = 0;
    // Total steps of the decay; 0 means "no decay" (constant after warmup).
    std::uint64_t total_steps = 0;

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
