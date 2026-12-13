#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chimera::model {

// Ring-buffer KV cache for causal GQA decode: one row per batch element, `capacity`
// slots per row rotating over the context. Every slot records the absolute position it
// holds, so a lookup by absolute position is exact while the position is retained and
// reports a miss once it has been evicted. Quantized and paged storage are not
// implemented in this version; only FP32 storage exists.
class KvCache {
public:
    KvCache(std::size_t batch, std::size_t kv_heads, std::size_t head_dim,
            std::size_t capacity);

    void reset();

    [[nodiscard]] std::size_t batch() const noexcept { return batch_; }
    [[nodiscard]] std::size_t kv_heads() const noexcept { return kv_heads_; }
    [[nodiscard]] std::size_t head_dim() const noexcept { return head_dim_; }
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return evictions_; }

    // Stores the key/value pair for absolute `position`. Re-appending a retained
    // position is an error; overwriting an older position counts as one eviction.
    void append(std::size_t row, std::size_t position, std::span<const float> key,
                std::span<const float> value);
    [[nodiscard]] bool contains(std::size_t row, std::size_t position) const noexcept;
    [[nodiscard]] std::span<const float> key(std::size_t row, std::size_t position) const;
    [[nodiscard]] std::span<const float> value(std::size_t row, std::size_t position) const;
    // Number of slots currently holding a position (evicted slots are not counted).
    [[nodiscard]] std::size_t retained(std::size_t row) const noexcept;

    [[nodiscard]] std::vector<std::byte> serialize() const;
    [[nodiscard]] static KvCache deserialize(std::span<const std::byte> bytes);

private:
    [[nodiscard]] std::size_t slot_index(std::size_t row, std::size_t position) const noexcept {
        return row * capacity_ + (position % capacity_);
    }

    std::size_t batch_;
    std::size_t kv_heads_;
    std::size_t head_dim_;
    std::size_t capacity_;
    std::size_t width_;
    std::uint64_t evictions_ = 0;
    std::vector<std::int64_t> slot_positions_;
    std::vector<float> keys_;
};

} // namespace chimera::model
