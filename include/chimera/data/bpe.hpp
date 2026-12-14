#pragma once

#include "chimera/data/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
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
class BpeTokenizer : public LearnedTokenizer {
public:
    static constexpr std::size_t byte_size = 256;
    static constexpr std::size_t max_vocabulary_size = 65536;

    // One unique word and how often it occurs in the training text.
    struct WordFrequency {
        std::string_view word;
        std::uint32_t count = 0;
    };

    // Split `text` into words: an optional leading space plus the following run of
    // non-whitespace bytes; any other whitespace byte is its own word. Returns one
    // entry per unique word in first-seen order. Shared by the CPU and GPU
    // word-frequency trainers so both count exactly the same pairs.
    [[nodiscard]] static std::vector<WordFrequency> pretokenize_words(std::string_view text);

    BpeTokenizer() = default;

    // Greedy BPE training: repeatedly merge the most frequent adjacent pair (ties go to
    // the numerically smallest pair, so the result is reproducible) until the
    // vocabulary reaches `target_vocabulary`. Stops early if no pair repeats.
    //
    // This is the whole-corpus reference: one full scan of the symbol sequence per
    // merge, O(text x vocabulary). Use train_words() unless you need this exact merge
    // sequence; the GPU trainer in bpe_cuda.cu reproduces it bit for bit.
    [[nodiscard]] static BpeTokenizer train(std::string_view text,
                                            std::size_t target_vocabulary);

    // Word-frequency training, the algorithm real tokenizers use. The corpus is
    // pre-tokenized into words (an optional leading space plus the following run of
    // non-whitespace bytes; any other whitespace byte stands alone) and each unique
    // word is kept once with its frequency. Every merge then counts pairs over the
    // unique words weighted by frequency, which is O(unique words x length x merges)
    // instead of O(text x merges): seconds on a 200 MB corpus instead of hours.
    //
    // Merges never cross a word boundary, so the learned table differs from train()
    // on corpora that contain spaces. Both are valid BPE tables and both round-trip
    // arbitrary bytes exactly. `progress`, if set, is called with (merges_done,
    // merges_target) every 256 merges.
    [[nodiscard]] static BpeTokenizer train_words(
        std::string_view text, std::size_t target_vocabulary,
        const std::function<void(std::size_t, std::size_t)>& progress = {});

    [[nodiscard]] std::string_view name() const noexcept override { return "BPE"; }
    [[nodiscard]] std::size_t vocabulary_size() const noexcept override { return byte_size + merges_.size(); }
    [[nodiscard]] std::size_t merge_count() const noexcept { return merges_.size(); }

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const override;
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids) const override;
    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids) const;

    // True when no learned token contains `byte`. Encoding can then be cut at every
    // occurrence of that byte without changing the output, which is what makes
    // parallel corpus encoding exact rather than approximate.
    [[nodiscard]] bool tokens_avoid(char byte) const override;

    // Compact text form carried inside checkpoints so a resumed or generated run does
    // not depend on a sidecar tokenizer file.
    [[nodiscard]] std::string to_blob() const override;
    [[nodiscard]] static BpeTokenizer from_blob(std::string_view blob);

private:
    struct Merge {
        std::uint32_t left = 0;
        std::uint32_t right = 0;
    };

    static constexpr std::uint32_t kNoRank = 0xffffffffU;

    [[nodiscard]] std::uint32_t rank_of(std::uint32_t left, std::uint32_t right) const;
    void rebuild();

    // Open-addressed rank table. Encoding probes this once per symbol and the trainer
    // once per symbol per merge, so the node-based map it replaces was a cache miss on
    // every token; a flat table of the same size stays in L2.
    struct RankTable {
        std::vector<std::uint64_t> keys;    // pair_key + 1; 0 marks an empty slot
        std::vector<std::uint32_t> values;
        std::size_t mask = 0;

        void reset(std::size_t entries);
        void insert(std::uint64_t key, std::uint32_t rank);
        [[nodiscard]] std::uint32_t find(std::uint64_t key) const;
    };

    std::vector<Merge> merges_;
    RankTable ranks_;
    std::vector<std::string> pieces_;
};

} // namespace chimera::data
