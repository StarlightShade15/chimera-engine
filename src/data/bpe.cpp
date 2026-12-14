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

// Open-addressing counter for (left,right) pairs. std::unordered_map is several
// times slower here because clear() frees every node and the next merge
// reallocates them; this keeps one flat table and resets only touched slots.
class PairCounts {
public:
    void reserve(std::size_t expected) {
        std::size_t size = 64;
        while (size < expected * 2) size <<= 1;
        keys_.assign(size, 0);
        values_.assign(size, 0);
        touched_.reserve(expected < 64 ? 64 : expected);
        mask_ = size - 1;
    }

    void clear() noexcept {
        for (const std::uint32_t slot : touched_) keys_[slot] = 0;
        touched_.clear();
    }

    void add(std::uint64_t key, std::uint32_t weight) {
        const std::uint64_t stored = key + 1;  // 0 marks an empty slot
        std::size_t slot = static_cast<std::size_t>(key * 0x9E3779B97F4A7C15ULL) & mask_;
        while (true) {
            const std::uint64_t current = keys_[slot];
            if (current == 0) {
                keys_[slot] = stored;
                values_[slot] = weight;
                touched_.push_back(static_cast<std::uint32_t>(slot));
                return;
            }
            if (current == stored) {
                values_[slot] += weight;
                return;
            }
            slot = (slot + 1) & mask_;
        }
    }

    template <typename Function>
    void for_each(Function&& function) const {
        for (const std::uint32_t slot : touched_) {
            function(keys_[slot] - 1, values_[slot]);
        }
    }

private:
    std::vector<std::uint64_t> keys_;
    std::vector<std::uint32_t> values_;
    std::vector<std::uint32_t> touched_;
    std::size_t mask_ = 0;
};

} // namespace

std::vector<BpeTokenizer::WordFrequency> BpeTokenizer::pretokenize_words(
    std::string_view text) {
    std::vector<WordFrequency> words;
    words.reserve(1U << 16);
    std::unordered_map<std::string_view, std::size_t> index;
    index.reserve(1U << 16);

    const auto is_space = [](char raw) {
        return raw == ' ' || raw == '\n' || raw == '\r' || raw == '\t' || raw == '\v' ||
               raw == '\f';
    };

    for (std::size_t i = 0; i < text.size();) {
        const std::size_t start = i;
        if (text[i] == ' ') ++i;
        if (i < text.size() && !is_space(text[i])) {
            while (i < text.size() && !is_space(text[i])) ++i;
        } else {
            i = start + 1;
        }
        const std::string_view word = text.substr(start, i - start);
        const auto [entry, inserted] = index.emplace(word, words.size());
        if (inserted) words.push_back(WordFrequency{word, 1});
        else ++words[entry->second].count;
    }
    return words;
}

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

BpeTokenizer BpeTokenizer::train_words(
    std::string_view text, std::size_t target_vocabulary,
    const std::function<void(std::size_t, std::size_t)>& progress) {
    if (text.empty()) throw std::invalid_argument("BPE training text must not be empty");
    if (target_vocabulary <= byte_size) {
        throw std::invalid_argument("BPE target vocabulary must exceed the 256 byte ids");
    }
    if (target_vocabulary > max_vocabulary_size) {
        throw std::invalid_argument("BPE target vocabulary exceeds the supported maximum");
    }

    const auto frequencies = pretokenize_words(text);

    struct Word {
        std::vector<std::uint32_t> symbols;
        std::uint32_t frequency = 0;
    };

    std::vector<Word> words;
    words.reserve(frequencies.size());
    std::size_t symbol_count = 0;
    for (const auto& entry : frequencies) {
        Word word;
        word.frequency = entry.count;
        word.symbols.reserve(entry.word.size());
        for (const char raw : entry.word) {
            word.symbols.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(raw)));
        }
        symbol_count += word.symbols.size();
        words.push_back(std::move(word));
    }

    BpeTokenizer tokenizer;
    tokenizer.merges_.reserve(target_vocabulary - byte_size);
    const std::size_t merge_target = target_vocabulary - byte_size;
    PairCounts counts;
    counts.reserve(symbol_count);

    while (tokenizer.merges_.size() < merge_target) {
        counts.clear();
        for (const auto& word : words) {
            for (std::size_t i = 0; i + 1 < word.symbols.size(); ++i) {
                counts.add(pair_key(word.symbols[i], word.symbols[i + 1]), word.frequency);
            }
        }

        std::uint64_t best_key = 0;
        std::uint64_t best_count = 0;
        bool found = false;
        counts.for_each([&](std::uint64_t key, std::uint32_t count) {
            if (!found || count > best_count || (count == best_count && key < best_key)) {
                best_key = key;
                best_count = count;
                found = true;
            }
        });
        // Same stopping rule as the stream trainer: a pair seen once compresses
        // nothing, so stop instead of padding the vocabulary with dead merges.
        if (!found || best_count < 2) break;

        const auto left = static_cast<std::uint32_t>(best_key >> 32);
        const auto right = static_cast<std::uint32_t>(best_key & 0xffffffffULL);
        const auto merged = static_cast<std::uint32_t>(byte_size + tokenizer.merges_.size());
        tokenizer.merges_.push_back(Merge{left, right});

        for (auto& word : words) {
            std::size_t write = 0;
            for (std::size_t read = 0; read < word.symbols.size();) {
                if (read + 1 < word.symbols.size() && word.symbols[read] == left &&
                    word.symbols[read + 1] == right) {
                    word.symbols[write++] = merged;
                    read += 2;
                } else {
                    word.symbols[write++] = word.symbols[read++];
                }
            }
            word.symbols.resize(write);
        }

        if (progress && tokenizer.merges_.size() % 256 == 0) {
            progress(tokenizer.merges_.size(), merge_target);
        }
    }

    tokenizer.rebuild();
    return tokenizer;
}

void BpeTokenizer::rebuild() {
    ranks_.reset(merges_.size());
    for (std::size_t index = 0; index < merges_.size(); ++index) {
        const auto& merge = merges_[index];
        if (merge.left >= byte_size + index || merge.right >= byte_size + index) {
            throw std::invalid_argument("BPE merge refers to a token that does not exist yet");
        }
        ranks_.insert(pair_key(merge.left, merge.right), static_cast<std::uint32_t>(index));
    }
    pieces_.assign(byte_size, std::string());
    for (std::size_t byte = 0; byte < byte_size; ++byte) {
        pieces_[byte] = std::string(1, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    for (const auto& merge : merges_) {
        pieces_.push_back(pieces_[merge.left] + pieces_[merge.right]);
    }
}

void BpeTokenizer::RankTable::reset(std::size_t entries) {
    std::size_t size = 64;
    while (size < entries * 2 + 1) size <<= 1;
    keys.assign(size, 0);
    values.assign(size, kNoRank);
    mask = size - 1;
}

void BpeTokenizer::RankTable::insert(std::uint64_t key, std::uint32_t rank) {
    const std::uint64_t stored = key + 1;
    std::size_t slot = static_cast<std::size_t>(key * 0x9E3779B97F4A7C15ULL) & mask;
    while (keys[slot] != 0 && keys[slot] != stored) slot = (slot + 1) & mask;
    keys[slot] = stored;
    values[slot] = rank;
}

std::uint32_t BpeTokenizer::RankTable::find(std::uint64_t key) const {
    if (keys.empty()) return kNoRank;
    const std::uint64_t stored = key + 1;
    std::size_t slot = static_cast<std::size_t>(key * 0x9E3779B97F4A7C15ULL) & mask;
    while (true) {
        const std::uint64_t current = keys[slot];
        if (current == stored) return values[slot];
        if (current == 0) return kNoRank;
        slot = (slot + 1) & mask;
    }
}

std::uint32_t BpeTokenizer::rank_of(std::uint32_t left, std::uint32_t right) const {
    return ranks_.find(pair_key(left, right));
}

bool BpeTokenizer::tokens_avoid(char byte) const {
    if (pieces_.size() != vocabulary_size()) return false;
    for (std::size_t id = byte_size; id < pieces_.size(); ++id) {
        if (pieces_[id].find(byte) != std::string::npos) return false;
    }
    return true;
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const {
    // Link indices are 32-bit so a 200 MB corpus costs 13 bytes per symbol instead
    // of 21; that is the difference between fitting in RAM and swapping.
    if (text.size() >= 0xfffffffeULL) {
        throw std::invalid_argument(
            "BPE encoding input exceeds 4 GiB; encode it in pieces");
    }
    const auto count = static_cast<std::uint32_t>(text.size());
    std::vector<std::uint32_t> ids(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        ids[i] = static_cast<std::uint32_t>(static_cast<unsigned char>(text[i]));
    }
    if (count < 2 || merges_.empty()) return ids;

    // Doubly linked list over symbol positions plus a min-heap of merge candidates.
    // Stale heap entries are recognised by re-checking the pair rank at pop time.
    constexpr std::uint32_t none = 0xffffffffU;
    std::vector<std::uint32_t> previous(count);
    std::vector<std::uint32_t> next(count);
    std::vector<char> alive(count, 1);
    for (std::uint32_t i = 0; i < count; ++i) {
        previous[i] = i == 0 ? none : i - 1;
        next[i] = i + 1;
    }
    using Candidate = std::pair<std::uint32_t, std::uint32_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pending;
    for (std::uint32_t i = 0; i + 1 < count; ++i) {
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
    for (std::uint32_t i = 0; i < count; ++i) {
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
