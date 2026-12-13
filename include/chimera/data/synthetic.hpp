#pragma once

#include "chimera/train/trainer.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace chimera::data {

struct SyntheticConfig {
    std::size_t vocabulary = 1024;
    std::size_t alphabet = 32;
    std::uint64_t seed = 0x5EEDC0DEULL;
};

// Deterministic, learnable token stream for training smoke tests and checkpoint
// validation. The rule is x_(t+1) = (5*x_t + 3) mod alphabet with a per-example start
// drawn from the seed, which gives a reproducible next-token signal. This is NOT a
// substitute for a real corpus or tokenizer; it only exercises the training mechanics.
class SyntheticCorpus {
public:
    explicit SyntheticCorpus(SyntheticConfig config);

    [[nodiscard]] const SyntheticConfig& config() const noexcept { return config_; }

    // Returns length + 1 tokens; the extra token supplies the final target.
    [[nodiscard]] std::vector<std::uint32_t> tokens(std::size_t example,
                                                    std::size_t length) const;

private:
    SyntheticConfig config_;
};

// Resumable batch cursor: the example index is the whole data-loader position, so a
// restarted run continues where it stopped.
struct BatchCursor {
    std::size_t example = 0;
};

[[nodiscard]] train::Batch next_batch(const SyntheticCorpus& corpus, BatchCursor& cursor,
                                      std::size_t batch_size, std::size_t length);

} // namespace chimera::data
