#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace chimera::inference {

struct SamplingConfig {
    double temperature = 0.8;        // <= 0 means greedy
    std::size_t top_k = 40;          // 0 disables the top-k cut
    double top_p = 1.0;              // 1.0 disables nucleus filtering
    double repetition_penalty = 1.0; // 1.0 disables; > 1 discourages repeats
    double frequency_penalty = 0.0;  // subtracted per occurrence in the window
    double presence_penalty = 0.0;   // subtracted once when present in the window
    // 0 means the penalty window is the whole history; otherwise only the last N tokens
    // of the prompt plus generation are considered.
    std::size_t penalty_window = 64;
    std::uint64_t seed = 1;

    void validate() const;
};

// Stateless-per-call sampler: `select` reads the logits and the token history and returns
// one id. State is limited to the RNG stream, so a sequence can be replayed exactly from
// the same seed and logits.
class Sampler {
public:
    explicit Sampler(SamplingConfig config);

    [[nodiscard]] std::uint32_t select(std::span<const float> logits,
                                       std::span<const std::uint32_t> history);
    [[nodiscard]] const SamplingConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::uint64_t rng_state() const noexcept { return rng_; }

private:
    [[nodiscard]] float penalised_logit(float logit, std::uint32_t id,
                                        const std::vector<int>& counts) const;
    void apply_penalties(std::vector<float>& logits,
                         std::span<const std::uint32_t> history) const;

    SamplingConfig config_;
    std::uint64_t rng_;
};

// Returns the prefix of `text` before the earliest stop sequence and reports whether one
// was found. Empty stops are ignored so a caller cannot trip on a zero-length match.
[[nodiscard]] std::string truncate_at_stop(const std::string& text,
                                           const std::vector<std::string>& stops,
                                           bool& stopped);

} // namespace chimera::inference
