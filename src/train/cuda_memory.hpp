#pragma once

#include "chimera/train/cuda_trainer.hpp"
#include "chimera/train/trainable_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace chimera::train::detail {

constexpr std::size_t MiB = 1ull << 20;
constexpr std::size_t block_size = 256;
constexpr std::size_t chunk = 1ull << 18;

inline std::size_t aligned(std::size_t bytes) {
    return (bytes + 255) & ~std::size_t{255};
}

// Compressed state stays in RAM. The update kernel receives FP32 chunks and
// checkpoint files always carry decoded FP32 moments in registry order.
struct Moment {
    std::vector<float> values, scales;
    std::vector<std::int8_t> codes;

    void resize(std::size_t n, bool compressed) {
        if (compressed) {
            codes.resize(n);
            scales.resize((n + block_size - 1) / block_size);
        } else values.resize(n);
    }
    void read(std::size_t offset, std::size_t n, float* dst) const {
        if (codes.empty()) {
            std::copy_n(values.data() + offset, n, dst);
            return;
        }
        for (std::size_t i = 0; i < n; ++i)
            dst[i] = codes[offset + i] * scales[(offset + i) / block_size];
    }
    void write(std::size_t offset, std::size_t n, const float* src) {
        if (codes.empty()) {
            std::copy_n(src, n, values.data() + offset);
            return;
        }
        for (std::size_t i = 0; i < n; i += block_size) {
            const auto end = std::min(n, i + block_size);
            float peak = 0;
            for (auto j = i; j < end; ++j) {
                if (!std::isfinite(src[j])) throw std::runtime_error("nonfinite AdamW moment");
                peak = std::max(peak, std::abs(src[j]));
            }
            const float scale = peak / 127.0f;
            scales[(offset + i) / block_size] = scale;
            for (auto j = i; j < end; ++j)
                codes[offset + j] = scale ? static_cast<std::int8_t>(
                    std::clamp(std::round(src[j] / scale), -127.f, 127.f)) : 0;
        }
    }
};

struct Placement {
    std::size_t owner, layer, offset;
};

struct Budget {
    std::size_t weights = 0, gradients = 0, optimizer = 0, staging = 0;
    std::size_t arena = 0, io = 0, host = 0;
    std::size_t bytes() const { return weights + gradients + optimizer + staging + arena + io; }
};

struct BudgetExceeded : std::runtime_error { using std::runtime_error::runtime_error; };

struct Plan {
    std::vector<Placement> tensors;
    std::vector<Budget> budgets;
    std::vector<std::size_t> layer_bytes;
    std::size_t micro = 0, scratch = 0;
    ActivationPolicy policy = ActivationPolicy::Keep;

    Plan(const CudaTrainConfig& cfg, const TrainableChimera& model,
         const std::vector<std::size_t>& limits) {
        const auto& m = cfg.model;
        const auto layers = m.layer_pattern.size();
        const auto ranks = limits.size();
        budgets.resize(ranks);
        std::vector<std::size_t> sizes(layers), loads(ranks);
        const auto& params = model.parameters();
        // Keep shared tables and controller resident on all devices. Distribute
        // their optimizer states and the transformer tensors largest first.
        std::vector<std::size_t> order(params.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
            return params[a]->value.numel() > params[b]->value.numel();
        });
        tensors.resize(order.size());
        for (auto i : order) {
            const auto& p = *params[i];
            const auto n = p.value.numel();
            const auto bytes = n * sizeof(float);
            auto& t = tensors[i];
            if (cfg.replicate) {
                // One optimizer owner keeps the update order identical to one GPU.
                t.owner = 0;
            } else {
                t.owner = std::min_element(loads.begin(), loads.end()) - loads.begin();
            }
            t.layer = p.name.find("layers.") == 0 ? std::stoull(p.name.substr(7)) : layers;
            // `shared` means the weight copy is resident on every device. Data-parallel
            // replication is exactly that for every tensor: full weights per device,
            // optimizer state still owned by one rank, reduced gradients, published
            // weights.
            const bool shared = cfg.replicate || t.layer == layers;
            if (!shared) {
                t.offset = sizes.at(t.layer);
                sizes[t.layer] += aligned(bytes);
            }
            const auto copies = (cfg.offload_optimizer ? 0 : 2) +
                                (shared || cfg.offload_weights ? 0 : 1);
            // Prefer balanced VRAM usage. If everything is streamed, balance
            // the GPU update work instead.
            loads[t.owner] += bytes * (cfg.offload_optimizer && cfg.offload_weights ? 1 : copies);
            for (std::size_t r = 0; r < ranks; ++r) {
                auto& b = budgets[r];
                b.gradients += bytes;
                if (shared || (r == t.owner && !cfg.offload_weights)) b.weights += bytes;
                if (r != t.owner) continue;
                if (!shared && cfg.offload_weights) b.host += bytes;
                if (!cfg.offload_optimizer) b.optimizer += bytes * 2;
                else b.host += cfg.compress_moments ?
                    2 * (n + sizeof(float) * ((n + block_size - 1) / block_size)) : 2 * bytes;
            }
        }
        for (auto& b : budgets) {
            if ((ranks > 1 || cfg.offload_weights) && !cfg.replicate)
                b.staging = 2 * *std::max_element(sizes.begin(), sizes.end());
            if (cfg.offload_optimizer) b.host += 2 * chunk * sizeof(float);
        }
        const auto seq = cfg.sequence;
        const auto h = m.hidden_size;
        const auto k = m.kv_heads * m.head_dim;
        const auto heads = m.attention_heads;
        const auto cap = std::min(seq, m.local_attention_window +
            m.historical_attention_blocks.size() * m.historical_block_size);
        const bool attention = std::find(m.layer_pattern.begin(), m.layer_pattern.end(),
            model::LayerType::GqaSparseAttention) != m.layer_pattern.end();
        const auto fits = [&](std::size_t batch, ActivationPolicy mode) {
            const auto rows = batch * seq;
            // Keep the 32-bit element and launch indices in the kernels representable.
            if (rows > std::numeric_limits<int>::max() /
                std::max({h, m.ffn_intermediate_size, m.vocab_size, m.engram_factor_size,
                          attention ? heads * seq : heads})) return false;
            // Each term below is a separate 256-byte-aligned arena allocation.
            const auto buf = [rows](std::size_t width) { return aligned(4 * rows * width); };
            const auto common = 6 * buf(h) + 4 * buf(1) + 2 * buf(3) +
                                4 * buf(m.ffn_intermediate_size);
            const auto delta = 8 * buf(h) + 2 * buf(heads);
            const auto attn = 3 * buf(h) + 3 * buf(k);
            const auto backward = common - 4 * buf(1) + std::max(delta, attn);
            std::size_t saved = 0, largest = 0;
            layer_bytes.clear();
            for (auto type : m.layer_pattern) {
                auto size = common + (type == model::LayerType::DeltaNet ?
                    delta + buf(h * m.head_dim) : attn + buf(heads * cap));
                layer_bytes.push_back(size);
                saved += size;
                largest = std::max(largest, size);
            }
            const auto checkpoints = layers * (cfg.checkpoint_storage == Storage::Float32 ?
                buf(h) : aligned(2 * rows * h));
            const auto persistent = 2 * buf(m.engram_factor_size) + 6 * buf(h) +
                                    buf(1) + buf(m.vocab_size);
            const auto arena = std::max<std::size_t>(4 * chunk * sizeof(float),
                persistent + backward + (mode == ActivationPolicy::Keep ? saved :
                largest + (mode == ActivationPolicy::Host ? layers * buf(h) : checkpoints)));
            if (cfg.arena_bytes && arena > cfg.arena_bytes) return false;
            const auto io = 20 * rows + 4 * batch + 16 + 4 * m.historical_attention_blocks.size()
                          + (attention ? 8 * rows * heads * (cap + seq) : 0);
            std::size_t ram = 0;
            for (std::size_t r = 0; r < ranks; ++r) {
                auto& b = budgets[r];
                b.arena = arena;
                b.io = io;
                if (b.bytes() > limits[r]) return false;
                ram += b.host + (mode == ActivationPolicy::Host ? saved : 0);
            }
            if (cfg.host_budget && ram > cfg.host_budget) return false;
            scratch = largest;
            policy = mode;
            micro = batch;
            return true;
        };
        auto max_batch = 1 + (cfg.batch - 1) / ranks;
        if (cfg.micro_batch) max_batch = std::min(max_batch, cfg.micro_batch);
        const auto choose = [&](std::size_t n) {
            if (cfg.activations != ActivationPolicy::Auto) return fits(n, cfg.activations);
            if (cfg.checkpoint_storage == Storage::Float32 && fits(n, ActivationPolicy::Keep))
                return true;
            return fits(n, ActivationPolicy::Recompute);
        };
        std::size_t lo = 0, hi = max_batch;
        while (lo < hi) {
            const auto mid = lo + (hi - lo + 1) / 2;
            if (choose(mid)) lo = mid;
            else hi = mid - 1;
        }
        if (!lo || !choose(lo))
            throw BudgetExceeded("One row per GPU exceeds budget. Try --offload-optimizer, "
                "--offload-weights, a shorter sequence or a larger memory budget.");
        if (policy == ActivationPolicy::Host)
            for (auto& b : budgets)
                b.host += std::accumulate(layer_bytes.begin(), layer_bytes.end(), std::size_t{});
    }
};

} // namespace chimera::train::detail
