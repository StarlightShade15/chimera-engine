#include "chimera/data/text.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace chimera::data {
namespace {

std::string read_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open text source: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

} // namespace

std::vector<std::uint32_t> ByteTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> tokens;
    tokens.reserve(text.size());
    for (const char raw : text) {
        tokens.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(raw)));
    }
    return tokens;
}

std::string ByteTokenizer::decode(std::span<const std::uint32_t> tokens) const {
    std::string text;
    text.reserve(tokens.size());
    for (const auto token : tokens) {
        if (token >= vocabulary_size) {
            throw std::out_of_range("byte tokenizer cannot decode a token above 255");
        }
        text.push_back(static_cast<char>(static_cast<unsigned char>(token)));
    }
    return text;
}

std::string ByteTokenizer::decode(const std::vector<std::uint32_t>& tokens) const {
    return decode(std::span<const std::uint32_t>(tokens.data(), tokens.size()));
}

TextCorpus::TextCorpus(std::vector<std::uint32_t> tokens, std::size_t stride,
                       std::size_t vocabulary)
    : tokens_(std::move(tokens)), stride_(stride), vocabulary_(vocabulary) {
    if (tokens_.empty()) throw std::invalid_argument("text corpus must not be empty");
    if (vocabulary_ == 0) throw std::invalid_argument("text corpus vocabulary must be positive");
    for (const auto token : tokens_) {
        if (token >= vocabulary_) {
            throw std::out_of_range("text corpus token exceeds the tokenizer vocabulary");
        }
    }
}

TextCorpus TextCorpus::from_file(const std::string& path, std::size_t stride) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("text corpus is empty: " + path);
    return TextCorpus(ByteTokenizer{}.encode(text), stride);
}

TextCorpus TextCorpus::from_file(const std::string& path, const BpeTokenizer& tokenizer,
                                std::size_t stride) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("text corpus is empty: " + path);
    return from_text(text, tokenizer, stride);
}

TextCorpus TextCorpus::from_text(std::string_view text, const BpeTokenizer& tokenizer,
                                std::size_t stride) {
    if (text.empty()) throw std::invalid_argument("text corpus must not be empty");
    return TextCorpus(tokenizer.encode(text), stride, tokenizer.vocabulary_size());
}

std::size_t TextCorpus::examples(std::size_t length) const noexcept {
    if (length == 0 || tokens_.size() < 2) return 0;
    const auto step = stride_ == 0 ? length : stride_;
    if (step == 0) return 0;
    return (tokens_.size() - 1 + step - 1) / step;
}

std::vector<std::uint32_t> TextCorpus::window(std::size_t example, std::size_t length) const {
    if (length == 0) throw std::invalid_argument("text corpus window length must be positive");
    const auto step = stride_ == 0 ? length : stride_;
    if (example > (std::numeric_limits<std::size_t>::max() / step)) {
        throw std::out_of_range("text corpus example index overflows");
    }
    const auto start = example * step;
    if (start + 1 >= tokens_.size()) {
        throw std::out_of_range("text corpus example index exceeds the corpus");
    }
    const auto count = std::min(length + 1, tokens_.size() - start);
    return std::vector<std::uint32_t>(tokens_.begin() + static_cast<std::ptrdiff_t>(start),
                                      tokens_.begin() + static_cast<std::ptrdiff_t>(start + count));
}

train::Batch next_batch(const TextCorpus& corpus, BatchCursor& cursor,
                        std::size_t batch_size, std::size_t length) {
    if (batch_size == 0 || length == 0) {
        throw std::invalid_argument("text batch size and sequence length must be positive");
    }
    const auto available = corpus.examples(length);
    if (available == 0) {
        throw std::invalid_argument("text corpus is too short for the requested window");
    }
    train::Batch batch;
    batch.inputs.reserve(batch_size);
    batch.targets.reserve(batch_size);
    for (std::size_t row = 0; row < batch_size; ++row) {
        const auto example = cursor.example % available;
        const auto ids = corpus.window(example, length);
        ++cursor.example;
        std::vector<std::uint32_t> inputs(ids.begin(), ids.end() - 1);
        std::vector<std::int64_t> targets;
        targets.reserve(inputs.size());
        for (std::size_t i = 1; i < ids.size(); ++i) targets.push_back(static_cast<std::int64_t>(ids[i]));
        batch.inputs.push_back(std::move(inputs));
        batch.targets.push_back(std::move(targets));
    }
    return batch;
}

std::string concatenate_text(const std::vector<std::string>& paths) {
    std::string combined;
    for (const auto& path : paths) {
        combined += read_file(path);
        combined.push_back('\n');
    }
    if (combined.empty()) throw std::runtime_error("no text was read from the given files");
    return combined;
}

TextCorpus concatenate_files(const std::vector<std::string>& paths, std::size_t stride) {
    return TextCorpus(ByteTokenizer{}.encode(concatenate_text(paths)), stride);
}

TextCorpus concatenate_files(const std::vector<std::string>& paths,
                             const BpeTokenizer& tokenizer, std::size_t stride) {
    return TextCorpus::from_text(concatenate_text(paths), tokenizer, stride);
}

} // namespace chimera::data
