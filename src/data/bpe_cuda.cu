#include "chimera/data/bpe_cuda.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// GPU BPE training.
//
// The CPU trainer rescans the whole symbol sequence once per merge, which is
// O(text * vocabulary). This keeps the sequence resident on the device and runs
// three kernels per merge:
//
//   1. count_pairs  - one atomicAdd per adjacent pair into a dense
//                     vocab*vocab histogram (67 MB at vocab 4096)
//   2. argmax_pairs - packs (count, ~index) so an unsigned max resolves ties to
//                     the lowest pair key, matching the CPU rule exactly
//   3. rewrite      - replaces every non-overlapping (left, right) with the new
//                     id, resolving overlapping matches left-to-right
//
// Every scan is Hillis-Steele with ping-pong buffers: a step reads one array and
// writes the other, so no thread ever observes a half-updated value.

namespace chimera::data {
namespace {

constexpr int kChunk = 1024;   // symbols per rewrite window
constexpr int kThreads = 1024; // one thread per element, no strided loops

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

__global__ void count_pairs_kernel(const std::uint32_t* __restrict__ symbols,
                                   std::size_t count,
                                   std::uint32_t vocabulary,
                                   std::uint32_t* __restrict__ histogram) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i + 1 < count; i += stride) {
        atomicAdd(&histogram[static_cast<std::size_t>(symbols[i]) * vocabulary +
                             symbols[i + 1]],
                  1U);
    }
}

// Packs (count, ~index): a single unsigned max prefers the higher count and,
// among equal counts, the lower histogram index (== lower pair key).
__global__ void argmax_kernel(const std::uint32_t* __restrict__ histogram,
                              std::size_t total,
                              unsigned long long* __restrict__ best) {
    unsigned long long local = 0;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const std::uint32_t count = histogram[i];
        if (count >= 2U) {
            const unsigned long long packed =
                (static_cast<unsigned long long>(count) << 32) |
                static_cast<unsigned long long>(~static_cast<std::uint32_t>(i));
            local = local > packed ? local : packed;
        }
    }

    __shared__ unsigned long long scratch[kThreads];
    scratch[threadIdx.x] = local;
    __syncthreads();
    for (int stride2 = kThreads / 2; stride2 > 0; stride2 >>= 1) {
        if (threadIdx.x < stride2) {
            const unsigned long long other = scratch[threadIdx.x + stride2];
            if (other > scratch[threadIdx.x]) scratch[threadIdx.x] = other;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && scratch[0] > 0ULL) {
        atomicMax(best, scratch[0]);
    }
}

__global__ void rewrite_kernel(std::uint32_t* __restrict__ symbols,
                               std::size_t count,
                               std::uint32_t left,
                               std::uint32_t right,
                               std::uint32_t merged,
                               std::size_t* __restrict__ out_count) {
    __shared__ std::uint32_t values[kChunk];
    __shared__ std::uint8_t matched[kChunk];
    __shared__ std::uint8_t selected[kChunk];
    __shared__ std::uint8_t emit[kChunk];
    __shared__ std::int16_t scan_a[kChunk];
    __shared__ std::int16_t scan_b[kChunk];
    __shared__ std::uint16_t sum_a[kChunk];
    __shared__ std::uint16_t sum_b[kChunk];
    __shared__ std::uint32_t carry;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) carry = 0U;
    __syncthreads();

    std::size_t written = 0;

    for (std::size_t base = 0; base < count; base += kChunk) {
        const std::size_t remaining = count - base;
        const int limit =
            remaining < static_cast<std::size_t>(kChunk)
                ? static_cast<int>(remaining)
                : kChunk;

        // 1. Stage the window and mark pair starts. Reads touch symbols[] for
        //    position t+1, which may sit in the next window; that is safe
        //    because nothing has been written past `base + kChunk` yet.
        values[tid] = (tid < limit) ? symbols[base + tid] : 0U;
        matched[tid] = 0U;
        if (tid < limit && base + tid + 1 < count &&
            values[tid] == left && symbols[base + tid + 1] == right) {
            matched[tid] = 1U;
        }
        __syncthreads();

        // 2. Inclusive max-scan of (matched ? -1 : index) gives the nearest
        //    non-matching index at or before each position. -1 means the run
        //    of matches started before this window.
        scan_a[tid] = matched[tid] ? static_cast<std::int16_t>(-1)
                                   : static_cast<std::int16_t>(tid);
        __syncthreads();
        for (int step = 1; step < kChunk; step <<= 1) {
            const int source = tid - step;
            const std::int16_t mine = scan_a[tid];
            const std::int16_t other = (source >= 0) ? scan_a[source]
                                                     : static_cast<std::int16_t>(-1);
            scan_b[tid] = (other > mine) ? other : mine;
            __syncthreads();
            scan_a[tid] = scan_b[tid];
            __syncthreads();
        }

        // 3. Resolve overlap: within a run of matches, take every other one.
        if (tid < limit) {
            const std::int16_t zero = scan_a[tid];
            const int start = (zero < 0) ? 0 : static_cast<int>(zero) + 1;
            const int shift = (zero < 0 && carry != 0U) ? 1 : 0;
            const int position = tid - start;
            selected[tid] = (matched[tid] != 0U && (((position + shift) & 1) == 0))
                                ? 1U
                                : 0U;
        } else {
            selected[tid] = 0U;
        }
        __syncthreads();

        // 4. A symbol survives unless the position before it started a pair.
        emit[tid] = (tid == 0) ? static_cast<std::uint8_t>(1U - carry)
                               : static_cast<std::uint8_t>(1U - selected[tid - 1]);
        __syncthreads();

        // 5. Inclusive prefix sum of emit -> output slot for each survivor.
        sum_a[tid] = static_cast<std::uint16_t>(emit[tid]);
        __syncthreads();
        for (int step = 1; step < kChunk; step <<= 1) {
            const int source = tid - step;
            const std::uint16_t mine = sum_a[tid];
            const std::uint16_t other =
                (source >= 0) ? sum_a[source] : static_cast<std::uint16_t>(0);
            sum_b[tid] = static_cast<std::uint16_t>(mine + other);
            __syncthreads();
            sum_a[tid] = sum_b[tid];
            __syncthreads();
        }

        // 6. Compact. Writes land in [written, written + limit), and
        //    written + limit <= base + limit, so they never reach the next
        //    window that still has to be read.
        if (tid < limit && emit[tid] != 0U) {
            const std::uint32_t slot = static_cast<std::uint32_t>(sum_a[tid]) - emit[tid];
            symbols[written + slot] = (selected[tid] != 0U) ? merged : values[tid];
        }
        __syncthreads();

        const std::uint16_t total = (limit > 0) ? sum_a[limit - 1] : 0U;
        written += total;
        if (limit > 0) carry = selected[limit - 1];
        __syncthreads();
    }

    if (tid == 0) *out_count = written;
}

}  // namespace

bool gpu_training_available() noexcept {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

const char* gpu_training_device_name() noexcept {
    static char name[256] = {0};
    if (name[0] != '\0') return name;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "unknown";
    char architecture[16] = {0};
    std::snprintf(architecture, sizeof(architecture), "sm_%d%d", prop.major,
                  prop.minor);
    char short_name[160] = {0};
    std::snprintf(short_name, sizeof(short_name), "%s", prop.name);
    std::snprintf(name, sizeof(name), "%s (%s)", short_name, architecture);
    return name;
}

BpeTokenizer train_on_gpu(std::string_view text, std::size_t target_vocabulary) {
    if (text.empty()) {
        throw std::invalid_argument("BPE training text must not be empty");
    }
    if (target_vocabulary <= BpeTokenizer::byte_size ||
        target_vocabulary > BpeTokenizer::max_vocabulary_size) {
        throw std::invalid_argument("BPE target vocabulary is out of range");
    }
    if (!gpu_training_available()) {
        throw std::runtime_error("no CUDA device available for GPU BPE training");
    }
    // Dense histogram is vocab^2 counters; beyond 4096 that exceeds 1 GB.
    if (target_vocabulary > 4096) {
        return BpeTokenizer::train(text, target_vocabulary);
    }

    const std::uint32_t vocabulary = static_cast<std::uint32_t>(target_vocabulary);
    const std::size_t total_pairs = static_cast<std::size_t>(vocabulary) * vocabulary;

    std::vector<std::uint32_t> host(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        host[i] = static_cast<std::uint32_t>(static_cast<unsigned char>(text[i]));
    }

    std::uint32_t* symbols = nullptr;
    std::uint32_t* histogram = nullptr;
    unsigned long long* best = nullptr;
    std::size_t* device_count = nullptr;
    check(cudaMalloc(&symbols, host.size() * sizeof(std::uint32_t)), "malloc symbols");
    check(cudaMalloc(&histogram, total_pairs * sizeof(std::uint32_t)), "malloc histogram");
    check(cudaMalloc(&best, sizeof(unsigned long long)), "malloc best");
    check(cudaMalloc(&device_count, sizeof(std::size_t)), "malloc count");
    check(cudaMemcpy(symbols, host.data(), host.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice),
          "copy symbols");

    std::size_t length = host.size();
    std::vector<std::pair<std::uint32_t, std::uint32_t>> merges;
    merges.reserve(target_vocabulary - BpeTokenizer::byte_size);

    while (length > 1 &&
           BpeTokenizer::byte_size + merges.size() < target_vocabulary) {
        check(cudaMemsetAsync(histogram, 0, total_pairs * sizeof(std::uint32_t)),
              "clear histogram");
        count_pairs_kernel<<<512, 256>>>(symbols, length, vocabulary, histogram);
        check(cudaGetLastError(), "count_pairs");

        check(cudaMemsetAsync(best, 0, sizeof(unsigned long long)), "clear best");
        argmax_kernel<<<256, kThreads>>>(histogram, total_pairs, best);
        check(cudaGetLastError(), "argmax");

        unsigned long long packed = 0;
        check(cudaMemcpy(&packed, best, sizeof(packed), cudaMemcpyDeviceToHost),
              "read best");
        if (packed == 0ULL) break;
        if (static_cast<std::uint32_t>(packed >> 32) < 2U) break;

        const std::uint32_t index =
            ~static_cast<std::uint32_t>(packed & 0xffffffffULL);
        const std::uint32_t left = index / vocabulary;
        const std::uint32_t right = index % vocabulary;
        const std::uint32_t merged =
            static_cast<std::uint32_t>(BpeTokenizer::byte_size + merges.size());
        merges.emplace_back(left, right);

        rewrite_kernel<<<1, kThreads>>>(symbols, length, left, right, merged,
                                        device_count);
        check(cudaGetLastError(), "rewrite");
        check(cudaMemcpy(&length, device_count, sizeof(length), cudaMemcpyDeviceToHost),
              "read length");
    }

    check(cudaFree(device_count), "free count");
    check(cudaFree(best), "free best");
    check(cudaFree(histogram), "free histogram");
    check(cudaFree(symbols), "free symbols");

    // Rebuild through the same text blob the CPU path emits so ranking, pieces
    // and round-trip behaviour are identical by construction.
    std::ostringstream blob;
    blob << "chimera-bpe 1\n"
         << (BpeTokenizer::byte_size + merges.size()) << ' ' << merges.size() << '\n';
    for (const auto& merge : merges) {
        blob << merge.first << ' ' << merge.second << '\n';
    }
    return BpeTokenizer::from_blob(blob.str());
}

}  // namespace chimera::data
