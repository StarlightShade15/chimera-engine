#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace chimera::data {

// Byte-pair-encoding tokenizer. Ids 0..255 are raw byte values, and every learned merge
// introduces the next id (256 + merge index). Encoding repeatedly applies the
// lowest-ranked merge available, which makes the tokenizer deterministic and guarantees
// decode(encode(text)) == text for arbitrary bytes, including invalid UTF-8.
//
// Unlike ByteTokenizer this needs trained merges, but it is able to use a larger
// vocabulary instead of leaving most softmax rows unreachable.
class BpeTokenizer {
public:
    static constexpr std::size_t byte_size = 256;
    static constexpr std::size_t max_vocabulary_size = 65536;

    BpeTokenizer() = default;

    // Greedy BPE training: repeatedly merge the most frequent adjacent pair (ties go to
    // the numerically smallest pair, so the result is reproducible) until the
    // vocabulary reaches `target_vocabulary`. Stops early if no pair repeats.
    [[nodiscard]] static BpeTokenizer train(std::string_view text,
                                            std::size_t target_vocabulary);

    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return byte_size + merges_.size(); }
    [[nodiscard]] std::size_t merge_count() const noexcept { return merges_.size(); }

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids) const;
    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids) const;

    // Compact text form carried inside checkpoints so a resumed or generated run does
    // not depend on a sidecar tokenizer file.
    [[nodiscard]] std::string to_blob() const;
    [[nodiscard]] static BpeTokenizer from_blob(std::string_view blob);

private:
    struct Merge {
        std::uint32_t left = 0;
        std::uint32_t right = 0;
    };

    static constexpr std::uint32_t kNoRank = 0xffffffffU;

    [[nodiscard]] std::uint32_t rank_of(std::uint32_t left, std::uint32_t right) const;
    void rebuild();

    std::vector<Merge> merges_;
    std::unordered_map<std::uint64_t, std::uint32_t> ranks_;
    std::vector<std::string> pieces_;
};

} // namespace chimera::data
