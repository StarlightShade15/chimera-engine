#include "chimera/inference/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace chimera::inference {
namespace {

std::uint64_t next_random(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t value = state;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

double uniform_unit(std::uint64_t& state) {
    return static_cast<double>(next_random(state) >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace

void SamplingConfig::validate() const {
    if (!std::isfinite(temperature)) {
        throw std::invalid_argument("temperature must be finite");
    }
    if (!(top_p > 0.0 && top_p <= 1.0)) {
        throw std::invalid_argument("top_p must be in (0, 1]");
    }
    if (!(repetition_penalty > 0.0) || !std::isfinite(repetition_penalty)) {
        throw std::invalid_argument("repetition_penalty must be finite and positive");
    }
    if (!std::isfinite(frequency_penalty) || !std::isfinite(presence_penalty)) {
        throw std::invalid_argument("frequency and presence penalties must be finite");
    }
}

Sampler::Sampler(SamplingConfig config)
    : config_(config),
      rng_(config.seed * 0x9e3779b97f4a7c15ULL + 0xD1B54A32D192ED03ULL) {
    config_.validate();
}

void Sampler::apply_penalties(std::vector<float>& logits,
                              std::span<const std::uint32_t> history) const {
    if (history.empty()) return;
    const auto window = config_.penalty_window == 0
                            ? history.size()
                            : std::min(history.size(), config_.penalty_window);
    std::unordered_map<std::uint32_t, int> counts;
    for (auto i = history.size() - window; i < history.size(); ++i) {
        ++counts[history[i]];
    }
    for (const auto& [id, count] : counts) {
        if (id >= logits.size()) continue;
        float value = logits[id];
        if (config_.repetition_penalty != 1.0) {
            const auto penalty = static_cast<float>(config_.repetition_penalty);
            // Divide positive logits and multiply negative ones: both moves lower the
            // token's probability, which is what a repetition penalty must do.
            value = value > 0.0F ? value / penalty : value * penalty;
        }
        value -= static_cast<float>(config_.frequency_penalty) * static_cast<float>(count);
        value -= static_cast<float>(config_.presence_penalty);
        logits[id] = value;
    }
}

std::uint32_t Sampler::select(std::span<const float> logits,
                              std::span<const std::uint32_t> history) {
    if (logits.empty()) throw std::invalid_argument("cannot sample from empty logits");
    std::vector<float> adjusted(logits.begin(), logits.end());
    apply_penalties(adjusted, history);

    if (!(config_.temperature > 0.0)) {
        return static_cast<std::uint32_t>(
            std::max_element(adjusted.begin(), adjusted.end()) - adjusted.begin());
    }

    const auto vocabulary = adjusted.size();
    std::vector<std::size_t> order(vocabulary);
    std::iota(order.begin(), order.end(), 0);
    const auto kept_by_top_k =
        config_.top_k == 0 ? vocabulary : std::min(config_.top_k, vocabulary);
    std::partial_sort(order.begin(),
                      order.begin() + static_cast<std::ptrdiff_t>(kept_by_top_k),
                      order.end(), [&](std::size_t a, std::size_t b) {
                          return adjusted[a] > adjusted[b];
                      });

    const float maximum = adjusted[order[0]];
    std::vector<double> probability(kept_by_top_k, 0.0);
    double total = 0.0;
    for (std::size_t i = 0; i < kept_by_top_k; ++i) {
        probability[i] = std::exp((static_cast<double>(adjusted[order[i]]) -
                                   static_cast<double>(maximum)) /
                                  config_.temperature);
        total += probability[i];
    }

    std::size_t kept = kept_by_top_k;
    if (config_.top_p < 1.0) {
        double cumulative = 0.0;
        kept = 0;
        while (kept < kept_by_top_k && cumulative < config_.top_p) {
            cumulative += probability[kept] / total;
            ++kept;
        }
        if (kept == 0) kept = 1;
    }

    double kept_total = 0.0;
    for (std::size_t i = 0; i < kept; ++i) kept_total += probability[i];
    double target = uniform_unit(rng_) * kept_total;
    for (std::size_t i = 0; i < kept; ++i) {
        target -= probability[i];
        if (target <= 0.0) return static_cast<std::uint32_t>(order[i]);
    }
    return static_cast<std::uint32_t>(order[kept - 1]);
}

std::string truncate_at_stop(const std::string& text, const std::vector<std::string>& stops,
                             bool& stopped) {
    stopped = false;
    std::size_t earliest = std::string::npos;
    for (const auto& stop : stops) {
        if (stop.empty()) continue;
        const auto position = text.find(stop);
        if (position != std::string::npos && position < earliest) earliest = position;
    }
    if (earliest == std::string::npos) return text;
    stopped = true;
    return text.substr(0, earliest);
}

} // namespace chimera::inference
