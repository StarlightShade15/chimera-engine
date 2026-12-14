#include "chimera/data/bytegram.hpp"
#include "chimera/data/bpe.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace chimera::data {
namespace {

constexpr std::size_t max_length = 6;
constexpr std::size_t word_max_length = 16;

std::uint64_t edge(std::uint32_t node, unsigned char byte) {
    return (static_cast<std::uint64_t>(node) << 8) | byte;
}

// Leading sentinel preserves length even for strings starting with zero bytes.
std::uint64_t pack(std::string_view piece) {
    std::uint64_t key = 1;
    for (unsigned char byte : piece) key = (key << 8) | byte;
    return key;
}

} // namespace

std::unique_ptr<LearnedTokenizer> LearnedTokenizer::from_blob(std::string_view blob) {
    if (blob.starts_with("chimera-bytegram")) {
        return std::make_unique<ByteGramTokenizer>(ByteGramTokenizer::from_blob(blob));
    }
    return std::make_unique<BpeTokenizer>(BpeTokenizer::from_blob(blob));
}

void ByteGramTokenizer::add(std::string_view piece) {
    if (piece.size() < 2 || piece.size() > (word_mode_ ? word_max_length : max_length)) {
        throw std::invalid_argument("invalid ByteGram piece length");
    }
    std::uint32_t node = 0;
    for (unsigned char byte : piece) {
        const auto [it, inserted] = edges_.try_emplace(edge(node, byte),
                                                      static_cast<std::uint32_t>(terminals_.size()));
        if (inserted) terminals_.push_back(0);
        node = it->second;
    }
    if (terminals_[node]) throw std::invalid_argument("duplicate ByteGram piece");
    terminals_[node] = static_cast<std::uint32_t>(vocabulary_size());
    pieces_.emplace_back(piece);
}

std::uint32_t ByteGramTokenizer::next(std::string_view& text) const {
    std::uint32_t id = static_cast<unsigned char>(text.front());
    std::size_t length = 1;
    std::uint32_t node = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto it = edges_.find(edge(node, static_cast<unsigned char>(text[i])));
        if (it == edges_.end()) break;
        node = it->second;
        if (terminals_[node]) {
            id = terminals_[node];
            length = i + 1;
        }
    }
    text.remove_prefix(length);
    return id;
}

ByteGramTokenizer ByteGramTokenizer::train(std::string_view text, std::size_t vocabulary) {
    if (text.empty() || vocabulary <= 256 || vocabulary > 65536) {
        throw std::invalid_argument("ByteGram requires nonempty input and 257..65536 total IDs");
    }
    const auto wanted = vocabulary - 256;
    struct Candidate {
        std::string_view piece;
        double score;
        std::size_t first;
        std::size_t hits = 0;
    };
    const auto higher = [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        // Longer pieces cost the same one ID, so prefer them on an equal score;
        // an earlier occurrence then keeps the result independent of hash order.
        if (a.piece.size() != b.piece.size()) return a.piece.size() > b.piece.size();
        return a.first < b.first;
    };

    // Score every n-gram by how many bytes a perfect longest-match pass would save:
    // count * log(n). Keep only the best `pool` in a min-heap (top is the worst), so
    // memory stays bounded on a large corpus instead of holding every candidate.
    const auto pool = std::max<std::size_t>(wanted, (wanted * 8 + 4) / 5);
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(higher)> heap(higher);
    for (std::size_t n = 2; n <= max_length && n <= text.size(); ++n) {
        struct Frequency { std::size_t offset, count; };
        std::unordered_map<std::uint64_t, Frequency> counts;
        for (std::size_t i = 0; i <= text.size() - n; ++i) {
            const auto key = pack(text.substr(i, n));
            ++counts.try_emplace(key, Frequency{i, 0}).first->second.count;
        }
        const auto weight = std::log(static_cast<double>(n));
        for (const auto& entry : counts) {
            const auto& f = entry.second;
            Candidate candidate{text.substr(f.offset, n), f.count * weight, f.offset};
            if (heap.size() == pool) {
                if (!higher(candidate, heap.top())) continue;
                heap.pop();
            }
            heap.push(candidate);
        }
    }
    std::vector<Candidate> best;
    best.reserve(heap.size());
    while (!heap.empty()) {
        best.push_back(heap.top());
        heap.pop();
    }
    std::sort(best.begin(), best.end(), higher);

    // Score is an upper bound. Overlapping patterns are frequent but lose every
    // longest match to a longer neighbour, so re-segment and keep what actually wins.
    // Selecting a piece can only remove matches, never add them.
    ByteGramTokenizer candidates;
    for (const auto& c : best) candidates.add(c.piece);
    while (!text.empty()) {
        const auto id = candidates.next(text);
        if (id >= 256) ++best[id - 256].hits;
    }
    const auto savings = [](const Candidate& c) { return c.hits * (c.piece.size() - 1); };
    std::stable_sort(best.begin(), best.end(), [&](const Candidate& a, const Candidate& b) {
        const auto sa = savings(a), sb = savings(b);
        if (sa != sb) return sa > sb;
        return higher(a, b);
    });
    ByteGramTokenizer result;
    for (std::size_t i = 0; i < std::min(wanted, best.size()); ++i) result.add(best[i].piece);
    return result;
}

ByteGramTokenizer ByteGramTokenizer::train_words(std::string_view text, std::size_t vocabulary) {
    if (text.empty() || vocabulary <= 256 || vocabulary > 65536) {
        throw std::invalid_argument("ByteGram requires nonempty input and 257..65536 total IDs");
    }
    ByteGramTokenizer result;
    result.word_mode_ = true;
    const auto words = BpeTokenizer::pretokenize_words(text);
    using Scores = std::unordered_map<std::string_view, std::uint64_t>;
    Scores scores;
    const auto select = [&](std::size_t limit) {
        std::vector<std::pair<std::string_view, std::uint64_t>> ranked(scores.begin(), scores.end());
        const auto keep = std::min(limit, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end(),
                          [](const auto& a, const auto& b) {
                              if (a.second != b.second) return a.second > b.second;
                              return a.first < b.first;
                          });
        for (std::size_t i = 0; i < keep; ++i) result.add(ranked[i].first);
        scores.clear();
    };

    // Pool counts across punctuation variants only for selection. Encoding
    // still consumes the original bytes including every punctuation mark.
    for (const auto& [word, frequency] : words) {
        auto stem = word;
        while (!stem.empty() && std::string_view(".,?!:;'\"").find(stem.back()) != std::string_view::npos)
            stem.remove_suffix(1);
        if (stem.size() >= 2 && stem.size() <= word_max_length) scores[stem] += frequency;
    }
    select((vocabulary - 256) / 2);

    // Re-segment after each group of additions, so that a frequent pattern
    // already represented by one ID can no longer collect savings.
    std::vector<std::size_t> offsets;
    while (result.vocabulary_size() < vocabulary) {
        for (const auto& [word, frequency] : words) {
            auto remaining = word;
            offsets.clear();
            offsets.push_back(0);
            while (!remaining.empty()) {
                (void)result.next(remaining);
                offsets.push_back(word.size() - remaining.size());
            }
            for (std::size_t i = 0; i + 2 < offsets.size(); ++i) {
                for (std::size_t j = i + 2; j < offsets.size(); ++j) {
                    const auto length = offsets[j] - offsets[i];
                    if (length > word_max_length) break;
                    scores[word.substr(offsets[i], length)] += (j - i - 1) * frequency;
                }
            }
        }
        if (scores.empty()) break;
        select(std::min<std::size_t>(128, vocabulary - result.vocabulary_size()));
    }
    return result;
}

std::vector<std::uint32_t> ByteGramTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> ids;
    while (!text.empty()) ids.push_back(next(text));
    return ids;
}

std::string ByteGramTokenizer::decode(std::span<const std::uint32_t> ids) const {
    std::string text;
    for (auto id : ids) {
        if (id < 256) text.push_back(static_cast<char>(id));
        else text += pieces_.at(id - 256);
    }
    return text;
}

bool ByteGramTokenizer::tokens_avoid(char byte) const {
    return std::none_of(pieces_.begin(), pieces_.end(), [byte](const auto& piece) {
        return piece.find(byte) != std::string::npos;
    });
}

std::string ByteGramTokenizer::to_blob() const {
    std::ostringstream out;
    out << "chimera-bytegram " << (word_mode_ ? 2 : 1) << '\n' << pieces_.size() << '\n';
    constexpr char hex[] = "0123456789abcdef";
    for (const auto& piece : pieces_) {
        if (word_mode_) {
            for (unsigned char byte : piece) out << hex[byte >> 4] << hex[byte & 15];
        } else {
            out << pack(piece);
        }
        out << '\n';
    }
    return out.str();
}

ByteGramTokenizer ByteGramTokenizer::from_blob(std::string_view blob) {
    std::istringstream input{std::string(blob)};
    std::string magic;
    unsigned version;
    std::size_t count;
    if (!(input >> magic >> version >> count) || magic != "chimera-bytegram" ||
        (version != 1 && version != 2) || count > 65536 - 256) {
        throw std::invalid_argument("invalid ByteGram header");
    }
    ByteGramTokenizer tokenizer;
    tokenizer.word_mode_ = version == 2;
    for (std::size_t i = 0; i < count; ++i) {
        if (tokenizer.word_mode_) {
            std::string hex;
            if (!(input >> hex) || hex.size() % 2 || hex.size() > 2 * word_max_length)
                throw std::invalid_argument("invalid ByteGram hex piece");
            std::string piece;
            for (std::size_t j = 0; j < hex.size(); j += 2) {
                unsigned byte = 0;
                const auto* start = hex.data() + j;
                const auto parsed = std::from_chars(start, start + 2, byte, 16);
                if (parsed.ec != std::errc{} || parsed.ptr != start + 2)
                    throw std::invalid_argument("invalid ByteGram hex byte");
                piece.push_back(static_cast<char>(byte));
            }
            tokenizer.add(piece);
            continue;
        }
        std::uint64_t key;
        if (!(input >> key)) throw std::invalid_argument("incomplete ByteGram vocabulary");
        std::string piece;
        while (key > 1) {
            piece.push_back(static_cast<char>(key & 255));
            key >>= 8;
        }
        if (key != 1) throw std::invalid_argument("invalid ByteGram piece length");
        std::reverse(piece.begin(), piece.end());
        tokenizer.add(piece);
    }
    if (input >> magic) throw std::invalid_argument("trailing ByteGram data");
    return tokenizer;
}

} // namespace chimera::data
