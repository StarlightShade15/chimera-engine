#include "chimera/data/bpe.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace chimera::data {
namespace {

std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint64_t>(right);
}

} // namespace

BpeTokenizer BpeTokenizer::train(std::string_view text, std::size_t target_vocabulary) {
    if (text.empty()) throw std::invalid_argument("BPE training text must not be empty");
    if (target_vocabulary <= byte_size) {
        throw std::invalid_argument("BPE target vocabulary must exceed the 256 byte ids");
    }
    if (target_vocabulary > max_vocabulary_size) {
        throw std::invalid_argument("BPE target vocabulary exceeds the supported maximum");
    }

    std::vector<std::uint32_t> symbols;
    symbols.reserve(text.size());
    for (const char raw : text) {
        symbols.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(raw)));
    }

    BpeTokenizer tokenizer;
    tokenizer.merges_.reserve(target_vocabulary - byte_size);
    std::unordered_map<std::uint64_t, std::uint32_t> counts;
    while (symbols.size() > 1 && byte_size + tokenizer.merges_.size() < target_vocabulary) {
        counts.clear();
        counts.reserve(symbols.size());
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            ++counts[pair_key(symbols[i], symbols[i + 1])];
        }
        std::uint64_t best_key = 0;
        std::uint32_t best_count = 0;
        bool found = false;
        for (const auto& entry : counts) {
            if (!found || entry.second > best_count ||
                (entry.second == best_count && entry.first < best_key)) {
                best_key = entry.first;
                best_count = entry.second;
                found = true;
            }
        }
        // A pair seen once cannot compress anything, so stop instead of padding the
        // vocabulary with merges that can never fire.
        if (!found || best_count < 2) break;

        const auto left = static_cast<std::uint32_t>(best_key >> 32);
        const auto right = static_cast<std::uint32_t>(best_key & 0xffffffffULL);
        const auto merged = static_cast<std::uint32_t>(byte_size + tokenizer.merges_.size());
        tokenizer.merges_.push_back(Merge{left, right});

        std::size_t write = 0;
        for (std::size_t read = 0; read < symbols.size();) {
            if (read + 1 < symbols.size() && symbols[read] == left &&
                symbols[read + 1] == right) {
                symbols[write++] = merged;
                read += 2;
            } else {
                symbols[write++] = symbols[read++];
            }
        }
        symbols.resize(write);
    }
    tokenizer.rebuild();
    return tokenizer;
}

void BpeTokenizer::rebuild() {
    ranks_.clear();
    ranks_.reserve(merges_.size());
    for (std::size_t index = 0; index < merges_.size(); ++index) {
        const auto& merge = merges_[index];
        if (merge.left >= byte_size + index || merge.right >= byte_size + index) {
            throw std::invalid_argument("BPE merge refers to a token that does not exist yet");
        }
        ranks_.emplace(pair_key(merge.left, merge.right), static_cast<std::uint32_t>(index));
    }
    pieces_.assign(byte_size, std::string());
    for (std::size_t byte = 0; byte < byte_size; ++byte) {
        pieces_[byte] = std::string(1, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    for (const auto& merge : merges_) {
        pieces_.push_back(pieces_[merge.left] + pieces_[merge.right]);
    }
}

std::uint32_t BpeTokenizer::rank_of(std::uint32_t left, std::uint32_t right) const {
    const auto it = ranks_.find(pair_key(left, right));
    return it == ranks_.end() ? kNoRank : it->second;
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> ids;
    ids.reserve(text.size());
    for (const char raw : text) {
        ids.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(raw)));
    }
    const std::size_t count = ids.size();
    if (count < 2 || merges_.empty()) return ids;

    // Doubly linked list over symbol positions plus a min-heap of merge candidates.
    // Stale heap entries are recognised by re-checking the pair rank at pop time.
    const std::size_t none = count;
    std::vector<std::size_t> previous(count);
    std::vector<std::size_t> next(count);
    std::vector<char> alive(count, 1);
    for (std::size_t i = 0; i < count; ++i) {
        previous[i] = i == 0 ? none : i - 1;
        next[i] = i + 1;
    }
    using Candidate = std::pair<std::uint32_t, std::size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pending;
    for (std::size_t i = 0; i + 1 < count; ++i) {
        const auto rank = rank_of(ids[i], ids[i + 1]);
        if (rank != kNoRank) pending.emplace(rank, i);
    }
    while (!pending.empty()) {
        const auto [rank, position] = pending.top();
        pending.pop();
        if (alive[position] == 0 || next[position] >= count) continue;
        const auto right = next[position];
        if (rank_of(ids[position], ids[right]) != rank) continue; // stale candidate
        ids[position] = static_cast<std::uint32_t>(byte_size + rank);
        alive[right] = 0;
        next[position] = next[right];
        if (next[right] < count) previous[next[right]] = position;
        if (previous[position] < count) {
            const auto left_rank = rank_of(ids[previous[position]], ids[position]);
            if (left_rank != kNoRank) pending.emplace(left_rank, previous[position]);
        }
        if (next[position] < count) {
            const auto right_rank = rank_of(ids[position], ids[next[position]]);
            if (right_rank != kNoRank) pending.emplace(right_rank, position);
        }
    }

    std::vector<std::uint32_t> merged;
    merged.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (alive[i] != 0) merged.push_back(ids[i]);
    }
    return merged;
}

std::string BpeTokenizer::decode(std::span<const std::uint32_t> ids) const {
    std::string text;
    for (const auto id : ids) {
        if (id >= vocabulary_size()) {
            throw std::out_of_range("BPE tokenizer cannot decode an id above its vocabulary");
        }
        if (pieces_.size() != vocabulary_size()) {
            throw std::logic_error("BPE tokenizer pieces are not initialised");
        }
        text += pieces_[id];
    }
    return text;
}

std::string BpeTokenizer::decode(const std::vector<std::uint32_t>& ids) const {
    return decode(std::span<const std::uint32_t>(ids.data(), ids.size()));
}

std::string BpeTokenizer::to_blob() const {
    std::ostringstream output;
    output << "chimera-bpe 1\n" << vocabulary_size() << ' ' << merges_.size() << '\n';
    for (const auto& merge : merges_) {
        output << merge.left << ' ' << merge.right << '\n';
    }
    return output.str();
}

BpeTokenizer BpeTokenizer::from_blob(std::string_view blob) {
    std::istringstream input{std::string(blob)};
    std::string magic;
    int version = 0;
    if (!(input >> magic >> version) || magic != "chimera-bpe") {
        throw std::invalid_argument("not a Chimera BPE tokenizer blob");
    }
    if (version != 1) {
        throw std::invalid_argument("unsupported BPE tokenizer version: " +
                                    std::to_string(version));
    }
    std::size_t vocabulary = 0;
    std::size_t merge_count = 0;
    if (!(input >> vocabulary >> merge_count)) {
        throw std::invalid_argument("BPE tokenizer header is incomplete");
    }
    if (vocabulary <= byte_size || vocabulary > max_vocabulary_size) {
        throw std::invalid_argument("BPE tokenizer vocabulary size is invalid");
    }
    if (merge_count != vocabulary - byte_size) {
        throw std::invalid_argument("BPE tokenizer merge count does not match its vocabulary");
    }
    BpeTokenizer tokenizer;
    tokenizer.merges_.reserve(merge_count);
    for (std::size_t index = 0; index < merge_count; ++index) {
        std::uint64_t left = 0;
        std::uint64_t right = 0;
        if (!(input >> left >> right)) {
            throw std::invalid_argument("BPE tokenizer merge list is truncated");
        }
        if (left >= byte_size + index || right >= byte_size + index) {
            throw std::invalid_argument("BPE tokenizer merge refers to an unknown token");
        }
        tokenizer.merges_.push_back(Merge{static_cast<std::uint32_t>(left),
                                          static_cast<std::uint32_t>(right)});
    }
    std::string trailing;
    if (input >> trailing) throw std::invalid_argument("BPE tokenizer blob has trailing data");
    tokenizer.rebuild();
    return tokenizer;
}

} // namespace chimera::data
