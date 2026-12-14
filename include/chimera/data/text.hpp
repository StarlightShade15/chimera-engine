#pragma once

#include "chimera/data/bpe.hpp"
#include "chimera/data/synthetic.hpp"
#include "chimera/train/trainer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace chimera::data {

// Byte-level tokenizer: the token id is the byte value (0..255), so no trained
// vocabulary is needed and arbitrary UTF-8 input round trips exactly. This is what the
// engine trains on when no BPE blob is supplied; BpeTokenizer is the learned
// alternative and is what the recorded text runs used.
class ByteTokenizer {
public:
    static constexpr std::size_t vocabulary_size = 256;

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> tokens) const;
    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& tokens) const;
};

// Fixed-length windows over a tokenized text file. Example e starts at e*stride
// (stride defaults to the window length, giving non-overlapping chunks). The corpus is
// tokenizer-agnostic: it only validates that every id lies below the vocabulary it was
// built with.
class TextCorpus {
public:
    explicit TextCorpus(std::vector<std::uint32_t> tokens, std::size_t stride = 0,
                        std::size_t vocabulary = ByteTokenizer::vocabulary_size);
    // Byte-tokenized loading (no trained vocabulary required).
    [[nodiscard]] static TextCorpus from_file(const std::string& path, std::size_t stride = 0);
    // BPE-tokenized loading.
    [[nodiscard]] static TextCorpus from_file(const std::string& path,
                                              const BpeTokenizer& tokenizer,
                                              std::size_t stride = 0);
    [[nodiscard]] static TextCorpus from_text(std::string_view text,
                                              const BpeTokenizer& tokenizer,
                                              std::size_t stride = 0);

    // Same tokenization as from_file(path, tokenizer, stride), but the ids are cached
    // next to the corpus. A restart with the same tokenizer and the same file size
    // loads in milliseconds instead of re-encoding hundreds of megabytes; any
    // mismatch in the header re-encodes and rewrites the cache.
    [[nodiscard]] static TextCorpus from_file_cached(const std::string& path,
                                                     const BpeTokenizer& tokenizer,
                                                     std::size_t stride,
                                                     const std::string& cache_path);

    [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }
    [[nodiscard]] std::size_t stride() const noexcept { return stride_; }
    [[nodiscard]] std::size_t vocabulary() const noexcept { return vocabulary_; }
    [[nodiscard]] std::size_t examples(std::size_t length) const noexcept;
    // Returns up to length+1 ids (inputs plus the next-token target); the window is
    // truncated at end of file and the caller treats the shorter row as a short example.
    [[nodiscard]] std::vector<std::uint32_t> window(std::size_t example, std::size_t length) const;

private:
    std::vector<std::uint32_t> tokens_;
    std::size_t stride_ = 0;
    std::size_t vocabulary_ = ByteTokenizer::vocabulary_size;
};

// Cursor-compatible batch loader: `cursor.example` is the data-loader position, so a
// resumed run continues from the chunk it stopped on.
[[nodiscard]] train::Batch next_batch(const TextCorpus& corpus, BatchCursor& cursor,
                                      std::size_t batch_size, std::size_t length);

// Concatenates several files (for example a source tree plus its documentation) into
// one corpus. Files are read in the given order and separated by a newline.
[[nodiscard]] TextCorpus concatenate_files(const std::vector<std::string>& paths,
                                           std::size_t stride = 0);
[[nodiscard]] TextCorpus concatenate_files(const std::vector<std::string>& paths,
                                           const BpeTokenizer& tokenizer,
                                           std::size_t stride = 0);
// Reads every file into one string in the given order, separated by newlines.
[[nodiscard]] std::string concatenate_text(const std::vector<std::string>& paths);

} // namespace chimera::data
