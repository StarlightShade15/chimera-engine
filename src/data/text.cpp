#include "chimera/data/text.hpp"

#include "chimera/data/chat.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace chimera::data {
namespace {

std::string read_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open text source: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// Encoding is the slowest part of loading a BPE corpus: one merge-heap pass over
// every byte, single threaded. A merge can only join two symbols that are adjacent
// *in the merge table*, so when no learned token contains a newline, cutting the
// text at newlines cannot change a single id, and the chunks encode in parallel.
std::vector<std::uint32_t> encode_corpus(std::string_view text,
                                        const LearnedTokenizer& tokenizer) {
    constexpr std::size_t kMinChunk = 4U << 20;
    const unsigned hardware = std::thread::hardware_concurrency();
    const std::size_t workers = hardware == 0 ? 1 : hardware;
    if (workers <= 1 || text.size() < 2 * kMinChunk || !tokenizer.tokens_avoid('\n')) {
        return tokenizer.encode(text);
    }

    const std::size_t target = text.size() / workers;
    std::vector<std::size_t> bounds{0};
    std::size_t cursor = target;
    while (bounds.size() < workers && cursor < text.size()) {
        const std::size_t newline = text.find('\n', cursor);
        if (newline == std::string_view::npos) break;
        bounds.push_back(newline + 1);
        cursor = newline + 1 + target;
    }
    bounds.push_back(text.size());

    std::vector<std::vector<std::uint32_t>> parts(bounds.size() - 1);
    std::exception_ptr failure;
    std::vector<std::thread> pool;
    pool.reserve(parts.size());
    for (std::size_t chunk = 0; chunk < parts.size(); ++chunk) {
        pool.emplace_back([&, chunk] {
            try {
                parts[chunk] = tokenizer.encode(
                    text.substr(bounds[chunk], bounds[chunk + 1] - bounds[chunk]));
            } catch (...) {
                failure = std::current_exception();
            }
        });
    }
    for (auto& thread : pool) thread.join();
    if (failure) std::rethrow_exception(failure);

    std::size_t total = 0;
    for (const auto& part : parts) total += part.size();
    std::vector<std::uint32_t> ids;
    ids.reserve(total);
    for (const auto& part : parts) ids.insert(ids.end(), part.begin(), part.end());
    return ids;
}

std::uint64_t fnv1a(std::string_view data) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const char byte : data) {
        hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(byte));
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

constexpr std::uint64_t kTokenCacheMagic = 0x314b4f545f4d4843ULL;  // "CHM_TOK1"

// Splits the text at newlines, tokenizes each line and gives every token the role of
// its own line. `line_tokens` must encode a chunk independently; callers guarantee that
// no learned piece spans a newline, so the concatenation equals a whole-file encode.
template <class EncodeLine>
MaskedTokens encode_chat_lines(std::string_view text, EncodeLine&& line_tokens) {
    MaskedTokens out;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto newline = text.find('\n', start);
        const auto stop = newline == std::string_view::npos ? text.size() : newline;
        const bool prompt = text.substr(start, stop - start).starts_with(kChatUserPrefix);
        auto part = line_tokens(text.substr(start, stop - start));
        out.tokens.insert(out.tokens.end(), part.begin(), part.end());
        out.loss_mask.insert(out.loss_mask.end(), part.size(), prompt ? std::uint8_t{0}
                                                                     : std::uint8_t{1});
        if (stop < text.size()) {
            // The newline belongs to the line it terminates: a user turn's newline is
            // prompt (0), an assistant turn's newline is supervised (1).
            auto newline_ids = line_tokens("\n");
            out.tokens.insert(out.tokens.end(), newline_ids.begin(), newline_ids.end());
            out.loss_mask.insert(out.loss_mask.end(), newline_ids.size(),
                                 prompt ? std::uint8_t{0} : std::uint8_t{1});
        }
        start = stop + 1;
    }
    return out;
}

} // namespace

MaskedTokens encode_chat(std::string_view text) {
    return encode_chat_lines(text, [](std::string_view line) {
        std::vector<std::uint32_t> ids;
        ids.reserve(line.size());
        for (const char byte : line) {
            ids.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(byte)));
        }
        return ids;
    });
}

MaskedTokens encode_chat(std::string_view text, const LearnedTokenizer& tokenizer) {
    if (!tokenizer.tokens_avoid('\n')) {
        throw std::invalid_argument(
            "chat masking needs a tokenizer whose pieces never contain a newline, "
            "otherwise per-line encoding would not match the corpus tokenization");
    }
    return encode_chat_lines(text, [&](std::string_view line) { return tokenizer.encode(line); });
}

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
                       std::size_t vocabulary, std::vector<std::uint8_t> loss_mask)
    : tokens_(std::move(tokens)), stride_(stride), vocabulary_(vocabulary),
      loss_mask_(std::move(loss_mask)) {
    if (tokens_.empty()) throw std::invalid_argument("text corpus must not be empty");
    if (vocabulary_ == 0) throw std::invalid_argument("text corpus vocabulary must be positive");
    for (const auto token : tokens_) {
        if (token >= vocabulary_) {
            throw std::out_of_range("text corpus token exceeds the tokenizer vocabulary");
        }
    }
    if (!loss_mask_.empty()) {
        if (loss_mask_.size() != tokens_.size()) {
            throw std::invalid_argument("text corpus loss mask is not aligned with its tokens");
        }
        for (const auto value : loss_mask_) {
            if (value > 1) {
                throw std::invalid_argument("text corpus loss mask values must be 0 or 1");
            }
        }
    }
}

TextCorpus TextCorpus::from_file(const std::string& path, std::size_t stride) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("text corpus is empty: " + path);
    return TextCorpus(ByteTokenizer{}.encode(text), stride);
}

TextCorpus TextCorpus::from_file(const std::string& path, const LearnedTokenizer& tokenizer,
                                std::size_t stride) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("text corpus is empty: " + path);
    return from_text(text, tokenizer, stride);
}

TextCorpus TextCorpus::from_text(std::string_view text, const LearnedTokenizer& tokenizer,
                                std::size_t stride) {
    if (text.empty()) throw std::invalid_argument("text corpus must not be empty");
    return TextCorpus(encode_corpus(text, tokenizer), stride, tokenizer.vocabulary_size());
}

TextCorpus TextCorpus::from_chat_text(std::string_view text, const LearnedTokenizer& tokenizer,
                                     std::size_t stride) {
    if (text.empty()) throw std::invalid_argument("chat corpus must not be empty");
    auto masked = encode_chat(text, tokenizer);
    return TextCorpus(std::move(masked.tokens), stride, tokenizer.vocabulary_size(),
                      std::move(masked.loss_mask));
}

TextCorpus TextCorpus::from_chat_file(const std::string& path,
                                     const LearnedTokenizer& tokenizer, std::size_t stride) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("chat corpus is empty: " + path);
    return from_chat_text(text, tokenizer, stride);
}

TextCorpus TextCorpus::from_chat_file(const std::string& path, std::size_t stride) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("chat corpus is empty: " + path);
    auto masked = encode_chat(text);
    return TextCorpus(std::move(masked.tokens), stride, ByteTokenizer::vocabulary_size,
                      std::move(masked.loss_mask));
}

TextCorpus TextCorpus::from_file_cached(const std::string& path,
                                       const LearnedTokenizer& tokenizer, std::size_t stride,
                                       const std::string& cache_path) {
    const auto text = read_file(path);
    if (text.empty()) throw std::runtime_error("text corpus is empty: " + path);
    const std::uint64_t tokenizer_hash = fnv1a(tokenizer.to_blob());
    const auto bytes = static_cast<std::uint64_t>(text.size());

    if (!cache_path.empty()) {
        std::ifstream cache(cache_path, std::ios::binary);
        if (cache) {
            std::uint64_t magic = 0;
            std::uint64_t cached_hash = 0;
            std::uint64_t cached_bytes = 0;
            std::uint64_t count = 0;
            if (cache.read(reinterpret_cast<char*>(&magic), sizeof(magic)) &&
                cache.read(reinterpret_cast<char*>(&cached_hash), sizeof(cached_hash)) &&
                cache.read(reinterpret_cast<char*>(&cached_bytes), sizeof(cached_bytes)) &&
                cache.read(reinterpret_cast<char*>(&count), sizeof(count)) &&
                magic == kTokenCacheMagic && cached_hash == tokenizer_hash &&
                cached_bytes == bytes && count > 0) {
                std::vector<std::uint32_t> ids(static_cast<std::size_t>(count));
                if (cache.read(reinterpret_cast<char*>(ids.data()),
                               static_cast<std::streamsize>(count * sizeof(std::uint32_t)))) {
                    return TextCorpus(std::move(ids), stride, tokenizer.vocabulary_size());
                }
            }
        }
    }

    auto ids = encode_corpus(text, tokenizer);

    if (!cache_path.empty()) {
        const std::string temporary = cache_path + ".part";
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (out) {
            const std::uint64_t count = ids.size();
            out.write(reinterpret_cast<const char*>(&kTokenCacheMagic), sizeof(std::uint64_t));
            out.write(reinterpret_cast<const char*>(&tokenizer_hash), sizeof(tokenizer_hash));
            out.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
            out.write(reinterpret_cast<const char*>(&count), sizeof(count));
            out.write(reinterpret_cast<const char*>(ids.data()),
                      static_cast<std::streamsize>(ids.size() * sizeof(std::uint32_t)));
            out.close();
            if (out) {
                std::rename(temporary.c_str(), cache_path.c_str());
            } else {
                std::remove(temporary.c_str());
            }
        }
    }
    return TextCorpus(std::move(ids), stride, tokenizer.vocabulary_size());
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
    const auto mask = corpus.loss_mask();
    const auto step = corpus.stride() == 0 ? length : corpus.stride();
    train::Batch batch;
    batch.inputs.reserve(batch_size);
    batch.targets.reserve(batch_size);
    if (!mask.empty()) batch.loss_mask.reserve(batch_size);
    for (std::size_t row = 0; row < batch_size; ++row) {
        const auto example = cursor.example % available;
        const auto ids = corpus.window(example, length);
        ++cursor.example;
        std::vector<std::uint32_t> inputs(ids.begin(), ids.end() - 1);
        std::vector<std::int64_t> targets;
        targets.reserve(inputs.size());
        for (std::size_t i = 1; i < ids.size(); ++i) targets.push_back(static_cast<std::int64_t>(ids[i]));
        if (!mask.empty()) {
            // The mask travels with the targets: target i is the token at window
            // position i + 1, so a masked question token contributes nothing to the
            // loss or to any gradient.
            const auto start = example * step;  // window() already rejected overflow
            std::vector<float> row_mask;
            row_mask.reserve(ids.size() - 1);
            for (std::size_t i = 1; i < ids.size(); ++i) {
                row_mask.push_back(static_cast<float>(mask[start + i]));
            }
            batch.loss_mask.push_back(std::move(row_mask));
        }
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
                             const LearnedTokenizer& tokenizer, std::size_t stride) {
    return TextCorpus::from_text(concatenate_text(paths), tokenizer, stride);
}

} // namespace chimera::data
