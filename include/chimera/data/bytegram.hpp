#pragma once

#include "chimera/data/tokenizer.hpp"

#include <unordered_map>

namespace chimera::data {

// StarlightShade15/ByteLevelTokenizer with a second pass for vocabulary selection.
// IDs 0..255 always represent individual bytes, including NUL and non-UTF-8 data.
class ByteGramTokenizer final : public LearnedTokenizer {
public:
    [[nodiscard]] static ByteGramTokenizer train(std::string_view text, std::size_t vocabulary);
    // Reserve half the learned IDs for frequent words. Fill the rest with
    // fragments ranked by how many current tokens they can replace.
    [[nodiscard]] static ByteGramTokenizer train_words(std::string_view text, std::size_t vocabulary);
    [[nodiscard]] static ByteGramTokenizer from_blob(std::string_view blob);
    [[nodiscard]] std::string_view name() const noexcept override {
        return word_mode_ ? "ByteGram Word" : "ByteGram";
    }
    [[nodiscard]] std::size_t vocabulary_size() const noexcept override { return 256 + pieces_.size(); }
    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const override;
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids) const override;
    [[nodiscard]] bool tokens_avoid(char byte) const override;
    [[nodiscard]] std::string to_blob() const override;

private:
    void add(std::string_view piece);
    [[nodiscard]] std::uint32_t next(std::string_view& text) const;
    // Sparse byte trie. A zero terminal ID means this prefix is not a token.
    bool word_mode_ = false;
    std::unordered_map<std::uint64_t, std::uint32_t> edges_;
    std::vector<std::uint32_t> terminals_{0};
    std::vector<std::string> pieces_;
};

} // namespace chimera::data
