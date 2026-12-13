#include "chimera/model/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace chimera::model {
namespace {

constexpr std::uint64_t kMagic = 0x4348494D4B564331ULL; // "CHIMKVC1"
constexpr std::uint32_t kVersion = 1;
constexpr std::int64_t kEmptySlot = -1;

std::size_t checked_product(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(what) + " overflows size_t");
    }
    return a * b;
}

} // namespace

KvCache::KvCache(std::size_t batch, std::size_t kv_heads, std::size_t head_dim,
                 std::size_t capacity)
    : batch_(batch), kv_heads_(kv_heads), head_dim_(head_dim), capacity_(capacity),
      width_(checked_product(kv_heads, head_dim, "KV cache width")) {
    if (batch == 0 || kv_heads == 0 || head_dim == 0 || capacity == 0) {
        throw std::invalid_argument("KV cache dimensions must be positive");
    }
    if (capacity > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::length_error("KV cache capacity exceeds the position index range");
    }
    slot_positions_.assign(checked_product(batch, capacity, "KV cache slots"), kEmptySlot);
    // Each slot stores one key vector followed by one value vector.
    keys_.assign(checked_product(slot_positions_.size(),
                                 checked_product(2, width_, "KV cache slot"),
                                 "KV cache storage"),
                 0.0F);
}

void KvCache::reset() {
    std::fill(slot_positions_.begin(), slot_positions_.end(), kEmptySlot);
    std::fill(keys_.begin(), keys_.end(), 0.0F);
    evictions_ = 0;
}

void KvCache::append(std::size_t row, std::size_t position, std::span<const float> key,
                     std::span<const float> value) {
    if (row >= batch_) throw std::out_of_range("KV cache row out of range");
    if (key.size() != width_ || value.size() != width_) {
        throw std::invalid_argument("KV cache append requires width-sized key and value");
    }
    if (position > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::out_of_range("KV cache position exceeds the index range");
    }
    const auto slot = slot_index(row, position);
    const auto stored = slot_positions_[slot];
    if (stored == static_cast<std::int64_t>(position)) {
        throw std::invalid_argument("KV cache position has already been stored");
    }
    if (stored != kEmptySlot) ++evictions_;
    slot_positions_[slot] = static_cast<std::int64_t>(position);
    const auto offset = slot * 2 * width_;
    std::copy(key.begin(), key.end(), keys_.begin() + static_cast<std::ptrdiff_t>(offset));
    std::copy(value.begin(), value.end(),
              keys_.begin() + static_cast<std::ptrdiff_t>(offset + width_));
}

bool KvCache::contains(std::size_t row, std::size_t position) const noexcept {
    if (row >= batch_) return false;
    if (position > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) return false;
    return slot_positions_[slot_index(row, position)] == static_cast<std::int64_t>(position);
}

std::span<const float> KvCache::key(std::size_t row, std::size_t position) const {
    if (!contains(row, position)) {
        throw std::out_of_range("KV cache key position is not retained");
    }
    const auto offset = slot_index(row, position) * 2 * width_;
    return std::span<const float>(keys_.data() + offset, width_);
}

std::span<const float> KvCache::value(std::size_t row, std::size_t position) const {
    if (!contains(row, position)) {
        throw std::out_of_range("KV cache value position is not retained");
    }
    const auto offset = slot_index(row, position) * 2 * width_ + width_;
    return std::span<const float>(keys_.data() + offset, width_);
}

std::size_t KvCache::retained(std::size_t row) const noexcept {
    if (row >= batch_) return 0;
    std::size_t count = 0;
    for (std::size_t slot = 0; slot < capacity_; ++slot) {
        if (slot_positions_[row * capacity_ + slot] != kEmptySlot) ++count;
    }
    return count;
}

std::vector<std::byte> KvCache::serialize() const {
    std::vector<std::byte> bytes;
    bytes.reserve(sizeof(kMagic) + sizeof(kVersion) + sizeof(std::uint64_t) * 5 +
                  slot_positions_.size() * sizeof(std::int64_t) +
                  keys_.size() * sizeof(float));
    const auto append = [&](const void* data, std::size_t size) {
        const auto* begin = static_cast<const std::byte*>(data);
        bytes.insert(bytes.end(), begin, begin + size);
    };
    append(&kMagic, sizeof(kMagic));
    append(&kVersion, sizeof(kVersion));
    const std::uint64_t dims[] = {batch_, kv_heads_, head_dim_, capacity_, evictions_};
    append(dims, sizeof(dims));
    append(slot_positions_.data(), slot_positions_.size() * sizeof(std::int64_t));
    append(keys_.data(), keys_.size() * sizeof(float));
    return bytes;
}

KvCache KvCache::deserialize(std::span<const std::byte> bytes) {
    std::size_t offset = 0;
    const auto read = [&](void* destination, std::size_t size, const char* what) {
        if (size > bytes.size() - offset) throw std::invalid_argument(std::string("truncated ") + what);
        std::memcpy(destination, bytes.data() + offset, size);
        offset += size;
    };
    std::uint64_t magic = 0;
    std::uint32_t version = 0;
    read(&magic, sizeof(magic), "KV cache header");
    read(&version, sizeof(version), "KV cache header");
    if (magic != kMagic || version != kVersion) {
        throw std::invalid_argument("unsupported KV cache format");
    }
    std::uint64_t dims[5]{};
    read(dims, sizeof(dims), "KV cache header");
    for (std::size_t i = 0; i < 4; ++i) {
        if (dims[i] > std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("KV cache dimensions overflow");
        }
    }
    KvCache cache(static_cast<std::size_t>(dims[0]), static_cast<std::size_t>(dims[1]),
                  static_cast<std::size_t>(dims[2]), static_cast<std::size_t>(dims[3]));
    cache.evictions_ = dims[4];
    read(cache.slot_positions_.data(), cache.slot_positions_.size() * sizeof(std::int64_t),
         "KV cache positions");
    for (const auto position : cache.slot_positions_) {
        if (position != kEmptySlot && position < 0) {
            throw std::invalid_argument("KV cache contains a negative position");
        }
    }
    read(cache.keys_.data(), cache.keys_.size() * sizeof(float), "KV cache storage");
    if (offset != bytes.size()) throw std::invalid_argument("trailing bytes in KV cache state");
    return cache;
}

} // namespace chimera::model
