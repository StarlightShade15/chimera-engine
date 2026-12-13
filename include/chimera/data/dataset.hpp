#pragma once

#include "chimera/train/trainer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace chimera::data {

// On-disk token shard: 32-byte little-endian header followed by `count` int32 token ids.
//   offset 0  char  magic[4] = "CTOK"
//   offset 4  u32   version  = 1
//   offset 8  u32   encoding = 1 (int32 little-endian)
//   offset 12 u64   token count
//   offset 20 u32   vocabulary size
//   offset 24 u32   reserved (0)
//   offset 28 u32   header checksum (FNV-1a of bytes 0..27)
// The file is opened read-only and memory-mapped; tokens are not copied into RAM.
class TokenShard {
public:
    static constexpr std::size_t header_size = 32;

    [[nodiscard]] static TokenShard open(const std::string& path);
    // Writes a shard atomically (path.tmp then rename). Every id must be below
    // `vocabulary`.
    static void write(const std::string& path, std::span<const std::uint32_t> tokens,
                      std::uint32_t vocabulary);

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::uint32_t at(std::size_t index) const;
    [[nodiscard]] std::uint32_t vocabulary() const noexcept;
    [[nodiscard]] const std::string& path() const noexcept;

    struct State;
private:
    explicit TokenShard(std::shared_ptr<State> state);
    std::shared_ptr<State> state_;
};

// Fixed-length windows over one or more shards. Every window is a contiguous run of
// `sequence_length` tokens plus one target token, so sequences are inherently packed:
// the shard format stores a flat token stream with no document boundaries. Windows never
// span shards, which keeps a sample attributable to one source.
//
// Mixture weights are oversampling multipliers: weight 1.0 contributes each shard's
// natural example count, 2.0 oversamples it (cycling within the shard), 0.0 excludes it.
class TokenDataset {
public:
    struct Source {
        std::string path;
        double weight = 1.0;
    };
    struct Config {
        std::vector<Source> sources;
        std::size_t sequence_length = 512;
        std::size_t batch_size = 1;
        double validation_fraction = 0.0;
        bool shuffle = true;
        std::uint64_t seed = 1;
    };

    explicit TokenDataset(Config config);
    ~TokenDataset();
    TokenDataset(TokenDataset&&) noexcept;
    TokenDataset& operator=(TokenDataset&&) noexcept;

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] std::size_t token_count() const noexcept;
    [[nodiscard]] std::size_t examples() const noexcept;
    [[nodiscard]] std::size_t train_examples() const noexcept;
    [[nodiscard]] std::size_t validation_examples() const noexcept;
    [[nodiscard]] std::uint32_t vocabulary() const noexcept;
    [[nodiscard]] const std::vector<TokenShard>& shards() const noexcept;

    // Builds one batch of `config.batch_size` sequences and advances `position`, which is
    // the absolute example counter and therefore the resumable data-loader position.
    // `training == false` reads the held-out tail of the example space instead.
    [[nodiscard]] train::Batch next_batch(std::uint64_t& position, bool training = true) const;

    struct State;
private:
    std::unique_ptr<State> state_;
};

} // namespace chimera::data
