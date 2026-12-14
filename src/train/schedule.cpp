#include "chimera/train/schedule.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace chimera::train {
namespace {
constexpr double kPi = 3.14159265358979323846;
}

void ScheduleConfig::validate() const {
    if (!std::isfinite(peak_learning_rate) || peak_learning_rate < 0.0) {
        throw std::invalid_argument("peak learning rate must be finite and non-negative");
    }
    if (!std::isfinite(minimum_learning_rate) || minimum_learning_rate < 0.0) {
        throw std::invalid_argument("minimum learning rate must be finite and non-negative");
    }
    if (minimum_learning_rate > peak_learning_rate) {
        throw std::invalid_argument("minimum learning rate exceeds the peak");
    }
    if (total_steps > 0 && warmup_steps >= total_steps) {
        throw std::invalid_argument("warmup must be shorter than the total schedule");
    }
}

LearningRateSchedule::LearningRateSchedule(ScheduleConfig config) : config_(config) {
    config_.validate();
}

double LearningRateSchedule::at(std::uint64_t step) const {
    // Local step 0 is the origin. A step before it clamps to 0 so a mis-specified
    // origin cannot underflow the unsigned arithmetic or wrap to the floor.
    const auto local = step >= config_.origin_step ? step - config_.origin_step : 0;
    if (config_.warmup_steps > 0 && local < config_.warmup_steps) {
        const auto progress =
            static_cast<double>(local + 1) / static_cast<double>(config_.warmup_steps);
        return config_.peak_learning_rate * progress;
    }
    if (config_.type == ScheduleType::Constant || config_.total_steps == 0) {
        return config_.peak_learning_rate;
    }
    const auto decay_steps = config_.total_steps - config_.warmup_steps;
    if (decay_steps == 0) return config_.peak_learning_rate;
    const auto elapsed = local >= config_.warmup_steps ? local - config_.warmup_steps : 0;
    // `total_steps` counts updates at indices [0, total_steps). Interpolate over
    // both endpoints so the last scheduled update reaches the minimum exactly.
    // A one-update decay has no interval to interpolate, so keep that update at peak.
    const auto intervals = decay_steps > 1 ? decay_steps - 1 : 1;
    const auto progress = decay_steps == 1 && elapsed == 0
        ? 0.0
        : std::min(1.0, static_cast<double>(elapsed) / static_cast<double>(intervals));
    const auto span = config_.peak_learning_rate - config_.minimum_learning_rate;
    if (config_.type == ScheduleType::Linear) {
        return config_.minimum_learning_rate + span * (1.0 - progress);
    }
    return config_.minimum_learning_rate + span * 0.5 * (1.0 + std::cos(kPi * progress));
}

} // namespace chimera::train
