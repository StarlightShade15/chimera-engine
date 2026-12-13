#include "chimera/data/dataset.hpp"

#include "chimera/data/mmap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace chimera::data {
namespace {

constexpr std::array<std::uint8_t, 4> kMagic = {'C', 'T', 'O', 'K'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kEncodingInt32 = 1;
// Header token validation is a linear scan; above this many tokens only the first and
// last kilotokens are checked so opening a multi-gigabyte shard stays instant.
constexpr std::size_t kFullValidationLimit = 16U * 1024U * 1024U;

void put_u32(std::uint8_t* destination, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        destination[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
    }
}

void put_u64(std::uint8_t* destination, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        destination[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
    }
}

std::uint32_t get_u32(const std::uint8_t* source) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(source[i]) << (8 * i);
    }
    return value;
}

std::uint64_t get_u64(const std::uint8_t* source) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(source[i]) << (8 * i);
    }
    return value;
}

std::uint64_t fnv1a(const std::uint8_t* bytes, std::size_t count) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < count; ++i) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// Multiplicative stride coprime with `count` gives a bijection on [0, count), which is
// the per-shard shuffle. Deterministic in `seed`, so a resumed run reproduces the order.
std::size_t choose_stride(std::size_t count, std::uint64_t seed) {
    if (count <= 2) return 1;
    auto stride = count / 2 + static_cast<std::size_t>(splitmix64(seed ^ count) % (count / 3 + 1));
    stride %= count;
    if (stride == 0) stride = 1;
    while (std::gcd(stride, count) != 1) {
        if (++stride >= count) stride = 1;
    }
    return stride;
}

} // namespace

struct TokenShard::State {
    std::string path;
    std::unique_ptr<MemoryMappedFile> file;
    std::size_t count = 0;
    std::uint32_t vocabulary = 0;
    const std::uint8_t* payload = nullptr;
};

TokenShard::TokenShard(std::shared_ptr<State> state) : state_(std::move(state)) {}

TokenShard TokenShard::open(const std::string& path) {
    auto file = std::make_unique<MemoryMappedFile>(path);
    if (file->size() < header_size) {
        throw std::runtime_error("shard is shorter than its header: " + path);
    }
    const auto* header = file->data();
    for (std::size_t i = 0; i < kMagic.size(); ++i) {
        if (header[i] != kMagic[i]) throw std::runtime_error("not a Chimera token shard: " + path);
    }
    if (get_u32(header + 4) != kVersion) {
        throw std::runtime_error("unsupported shard version: " + path);
    }
    if (get_u32(header + 8) != kEncodingInt32) {
        throw std::runtime_error("unsupported shard encoding: " + path);
    }
    if (static_cast<std::uint32_t>(fnv1a(header, 28)) != get_u32(header + 28)) {
        throw std::runtime_error("shard header checksum mismatch: " + path);
    }
    const auto count = static_cast<std::size_t>(get_u64(header + 12));
    const auto vocabulary = get_u32(header + 20);
    if (vocabulary == 0) throw std::runtime_error("shard vocabulary must be positive: " + path);
    if (count > (file->size() - header_size) / 4) {
        throw std::runtime_error("shard token count exceeds its payload: " + path);
    }
    if (file->size() - header_size != count * 4) {
        throw std::runtime_error("shard has trailing bytes: " + path);
    }

    auto state = std::make_shared<State>();
    state->path = path;
    state->payload = file->data() + header_size;
    state->count = count;
    state->vocabulary = vocabulary;

    const auto validate_range = [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i) {
            if (get_u32(state->payload + i * 4) >= vocabulary) {
                throw std::runtime_error("shard token " + std::to_string(i) +
                                         " exceeds the declared vocabulary: " + path);
            }
        }
    };
    if (count <= kFullValidationLimit) {
        validate_range(0, count);
    } else {
        validate_range(0, std::min<std::size_t>(count, 1024));
        validate_range(count - std::min<std::size_t>(count, 1024), count);
    }

    state->file = std::move(file);
    return TokenShard(std::move(state));
}

void TokenShard::write(const std::string& path, std::span<const std::uint32_t> tokens,
                       std::uint32_t vocabulary) {
    if (vocabulary == 0) throw std::invalid_argument("shard vocabulary must be positive");
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= vocabulary) {
            throw std::invalid_argument("token " + std::to_string(i) +
                                        " exceeds the shard vocabulary");
        }
    }
    std::array<std::uint8_t, header_size> header{};
    std::copy(kMagic.begin(), kMagic.end(), header.begin());
    put_u32(header.data() + 4, kVersion);
    put_u32(header.data() + 8, kEncodingInt32);
    put_u64(header.data() + 12, tokens.size());
    put_u32(header.data() + 20, vocabulary);
    put_u32(header.data() + 24, 0);
    put_u32(header.data() + 28, static_cast<std::uint32_t>(fnv1a(header.data(), 28)));

    const auto temporary = path + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write shard: " + temporary);
        out.write(reinterpret_cast<const char*>(header.data()),
                  static_cast<std::streamsize>(header.size()));
        // Token ids are little-endian; every supported host is little-endian, matching
        // the on-disk layout the reader assumes.
        out.write(reinterpret_cast<const char*>(tokens.data()),
                  static_cast<std::streamsize>(tokens.size() * sizeof(std::uint32_t)));
        out.flush();
        if (!out) throw std::runtime_error("failed writing shard: " + temporary);
    }
    const auto backup = path + ".bak";
    std::error_code ignored;
    std::filesystem::remove(backup, ignored);
    if (std::filesystem::exists(path)) std::filesystem::rename(path, backup);
    std::filesystem::rename(temporary, path);
    std::filesystem::remove(backup, ignored);
}

std::size_t TokenShard::size() const noexcept { return state_->count; }

std::uint32_t TokenShard::at(std::size_t index) const {
    if (index >= state_->count) throw std::out_of_range("shard token index out of range");
    return get_u32(state_->payload + index * 4);
}

std::uint32_t TokenShard::vocabulary() const noexcept { return state_->vocabulary; }

const std::string& TokenShard::path() const noexcept { return state_->path; }

struct TokenDataset::State {
    Config config;
    std::vector<TokenShard> shards;
    std::vector<std::size_t> capacity;      // natural examples per shard
    std::vector<std::size_t> example_base;  // prefix sums, size shards + 1
    std::vector<std::size_t> strides;       // per-shard shuffle stride
    std::size_t total_tokens = 0;
    std::size_t total_examples = 0;
    std::size_t train_examples = 0;
    std::uint32_t vocabulary = 0;
};

TokenDataset::TokenDataset(Config config) {
    if (config.sequence_length == 0) throw std::invalid_argument("sequence_length must be positive");
    if (config.batch_size == 0) throw std::invalid_argument("batch_size must be positive");
    if (!(config.validation_fraction >= 0.0 && config.validation_fraction < 1.0)) {
        throw std::invalid_argument("validation_fraction must be in [0, 1)");
    }
    if (config.sources.empty()) throw std::invalid_argument("dataset needs at least one source");

    auto state = std::make_unique<State>();
    state->config = config;
    state->example_base.push_back(0);

    double total_weight = 0.0;
    for (const auto& source : config.sources) {
        if (!(source.weight >= 0.0) || !std::isfinite(source.weight)) {
            throw std::invalid_argument("source weight must be finite and non-negative");
        }
        total_weight += source.weight;
        state->shards.push_back(TokenShard::open(source.path));
    }
    if (total_weight <= 0.0) throw std::invalid_argument("at least one source needs a positive weight");

    const auto length = config.sequence_length;
    for (std::size_t i = 0; i < state->shards.size(); ++i) {
        const auto& shard = state->shards[i];
        state->total_tokens += shard.size();
        state->vocabulary = std::max(state->vocabulary, shard.vocabulary());
        const auto capacity = shard.size() > length ? (shard.size() - 1) / length : 0;
        state->capacity.push_back(capacity);
        const auto weight = config.sources[i].weight;
        const auto share = weight > 0.0
                               ? static_cast<std::size_t>(
                                     std::llround(weight * static_cast<double>(capacity)))
                               : 0;
        state->total_examples += share;
        state->example_base.push_back(state->total_examples);
        state->strides.push_back(choose_stride(std::max<std::size_t>(capacity, 1), config.seed));
    }
    if (state->total_examples == 0) {
        throw std::invalid_argument("dataset has no full sequences for the configured length");
    }
    const auto validation = static_cast<std::size_t>(
        std::llround(config.validation_fraction * static_cast<double>(state->total_examples)));
    state->train_examples = state->total_examples - validation;
    if (state->train_examples == 0) throw std::invalid_argument("validation split consumes every example");

    state_ = std::move(state);
}

TokenDataset::~TokenDataset() = default;
TokenDataset::TokenDataset(TokenDataset&&) noexcept = default;
TokenDataset& TokenDataset::operator=(TokenDataset&&) noexcept = default;

const TokenDataset::Config& TokenDataset::config() const noexcept { return state_->config; }
std::size_t TokenDataset::token_count() const noexcept { return state_->total_tokens; }
std::size_t TokenDataset::examples() const noexcept { return state_->total_examples; }
std::size_t TokenDataset::train_examples() const noexcept { return state_->train_examples; }
std::size_t TokenDataset::validation_examples() const noexcept {
    return state_->total_examples - state_->train_examples;
}
std::uint32_t TokenDataset::vocabulary() const noexcept { return state_->vocabulary; }
const std::vector<TokenShard>& TokenDataset::shards() const noexcept { return state_->shards; }

train::Batch TokenDataset::next_batch(std::uint64_t& position, bool training) const {
    const auto& state = *state_;
    const auto available = training ? state.train_examples : validation_examples();
    if (available == 0) throw std::runtime_error("this dataset split has no examples");

    const auto length = state.config.sequence_length;
    train::Batch batch;
    batch.inputs.resize(state.config.batch_size);
    batch.targets.resize(state.config.batch_size);

    for (std::size_t row = 0; row < state.config.batch_size; ++row) {
        const auto slot = static_cast<std::size_t>(position % available);
        const auto example = training ? slot : state.train_examples + slot;
        const auto upper = std::upper_bound(state.example_base.begin(),
                                            state.example_base.end(), example);
        auto shard_index = static_cast<std::size_t>(upper - state.example_base.begin() - 1);
        if (shard_index >= state.shards.size()) shard_index = state.shards.size() - 1;

        std::size_t local = example - state.example_base[shard_index];
        const auto capacity = state.capacity[shard_index];
        local %= capacity;
        if (state.config.shuffle) local = (local * state.strides[shard_index]) % capacity;

        const auto start = local * length;
        const auto& shard = state.shards[shard_index];
        auto& input = batch.inputs[row];
        auto& target = batch.targets[row];
        input.resize(length);
        target.resize(length);
        for (std::size_t i = 0; i < length; ++i) {
            input[i] = shard.at(start + i);
            target[i] = static_cast<std::int64_t>(shard.at(start + i + 1));
        }
        ++position;
    }
    return batch;
}

} // namespace chimera::data
