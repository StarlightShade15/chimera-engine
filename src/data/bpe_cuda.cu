#include "chimera/data/bpe_cuda.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// GPU BPE training.
//
// The CPU trainer rescans the whole symbol sequence once per merge, which is
// O(text * vocabulary). This keeps the sequence resident on the device and runs
// four kernels per merge:
//
//   1. count_pairs  - one atomicAdd per adjacent pair into a dense
//                     vocab*vocab histogram (67 MB at vocab 4096)
//   2. argmax_pairs - packs (count, ~index) so an unsigned max resolves ties to
//                     the lowest pair key, matching the CPU rule exactly
//   3. anchor       - marks pair starts and records, per 1024-symbol window, the
//                     absolute index of the last non-matching position
//   4. select       - decides which starts merge, in absolute coordinates
//   5. compact      - copies survivors into the other buffer
//
// Steps 3-5 are one block per window, so every SM participates. The only
// cross-window dependencies are one 64-bit anchor and one 64-bit offset per
// window; both are resolved on the host, which is a few thousand integers per
// merge and negligible next to the sequence scan.
//
// The parity rule is ((index - anchor - 1) & 1) == 0 where anchor is the nearest
// non-matching position at or before `index`. Working in absolute coordinates is
// what lets windows run independently: a window never needs its neighbour's
// selection, only where the current run of matches began. The earlier
// single-block version needed a carry flag at every window boundary precisely
// because it worked in window-relative coordinates.
//
// Every shared-memory scan is Hillis-Steele with ping-pong buffers, so no thread
// ever reads a value another thread is writing in the same step.

namespace chimera::data {
namespace {

constexpr int kChunk = 1024;    // symbols per rewrite window
constexpr int kThreads = 1024;  // one thread per element, no strided loops
constexpr int kCountBlocks = 512;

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
        if (static_cast<int>(threadIdx.x) < stride2) {
            const unsigned long long other = scratch[threadIdx.x + stride2];
            if (other > scratch[threadIdx.x]) scratch[threadIdx.x] = other;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && scratch[0] > 0ULL) {
        atomicMax(best, scratch[0]);
    }
}

// Marks pair starts and reports, per window, the absolute index of the last
// non-matching position, or -1 when the whole window is a run of matches.
__global__ void anchor_kernel(const std::uint32_t* __restrict__ symbols,
                              std::size_t count,
                              std::uint32_t left,
                              std::uint32_t right,
                              std::uint8_t* __restrict__ matched,
                              long long* __restrict__ last_anchor) {
    __shared__ std::int32_t scan_a[kChunk];
    __shared__ std::int32_t scan_b[kChunk];

    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kChunk;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t index = base + static_cast<std::size_t>(tid);
    const bool inside = index < count;
    const std::size_t limit =
        (count - base) < static_cast<std::size_t>(kChunk)
            ? (count - base)
            : static_cast<std::size_t>(kChunk);

    std::uint8_t hit = 0U;
    if (inside) {
        hit = (index + 1 < count && symbols[index] == left &&
               symbols[index + 1] == right)
                  ? 1U
                  : 0U;
        matched[index] = hit;
    }
    __syncthreads();

    scan_a[tid] = hit ? -1 : tid;
    __syncthreads();
    for (int step = 1; step < kChunk; step <<= 1) {
        const int source = tid - step;
        const std::int32_t mine = scan_a[tid];
        const std::int32_t other =
            (source >= 0) ? scan_a[source] : static_cast<std::int32_t>(-1);
        scan_b[tid] = (other > mine) ? other : mine;
        __syncthreads();
        scan_a[tid] = scan_b[tid];
        __syncthreads();
    }

    if (tid == 0) {
        const std::int32_t anchor = scan_a[limit - 1];
        last_anchor[blockIdx.x] =
            (anchor >= 0)
                ? static_cast<long long>(base + static_cast<std::size_t>(anchor))
                : -1LL;
    }
}

// Marks which positions start a merge, in absolute coordinates.
__global__ void select_kernel(const std::uint8_t* __restrict__ matched,
                              std::size_t count,
                              const long long* __restrict__ carry_anchor,
                              std::uint8_t* __restrict__ selected,
                              std::uint32_t* __restrict__ selected_per_window,
                              std::uint32_t* __restrict__ last_selected) {
    __shared__ std::int32_t scan_a[kChunk];
    __shared__ std::int32_t scan_b[kChunk];
    __shared__ std::uint32_t local_count;

    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kChunk;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t index = base + static_cast<std::size_t>(tid);
    const bool inside = index < count;
    const std::size_t limit =
        (count - base) < static_cast<std::size_t>(kChunk)
            ? (count - base)
            : static_cast<std::size_t>(kChunk);

    if (tid == 0) local_count = 0U;
    __syncthreads();

    scan_a[tid] = (inside && matched[index] != 0U) ? -1 : tid;
    __syncthreads();
    for (int step = 1; step < kChunk; step <<= 1) {
        const int source = tid - step;
        const std::int32_t mine = scan_a[tid];
        const std::int32_t other =
            (source >= 0) ? scan_a[source] : static_cast<std::int32_t>(-1);
        scan_b[tid] = (other > mine) ? other : mine;
        __syncthreads();
        scan_a[tid] = scan_b[tid];
        __syncthreads();
    }

    std::uint8_t chosen = 0U;
    if (inside && matched[index] != 0U) {
        const std::int32_t local = scan_a[tid];
        const long long anchor =
            (local >= 0)
                ? static_cast<long long>(base + static_cast<std::size_t>(local))
                : carry_anchor[blockIdx.x];
        const long long position = static_cast<long long>(index) - anchor - 1;
        chosen = ((position & 1LL) == 0LL) ? 1U : 0U;
    }
    selected[index] = chosen;
    __syncthreads();

    if (chosen != 0U) atomicAdd(&local_count, 1U);
    __syncthreads();
    if (tid == 0) {
        selected_per_window[blockIdx.x] = local_count;
        last_selected[blockIdx.x] = selected[base + limit - 1];
    }
}

// Compacts into a separate buffer, so windows cannot clobber each other.
__global__ void compact_kernel(const std::uint32_t* __restrict__ source,
                               std::size_t count,
                               const std::uint8_t* __restrict__ selected,
                               const std::size_t* __restrict__ window_offset,
                               std::uint32_t merged,
                               std::uint32_t* __restrict__ destination) {
    __shared__ std::uint32_t values[kChunk];
    __shared__ std::uint8_t emit[kChunk];
    __shared__ std::uint16_t sum_a[kChunk];
    __shared__ std::uint16_t sum_b[kChunk];

    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kChunk;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t index = base + static_cast<std::size_t>(tid);
    const bool inside = index < count;

    values[tid] = inside ? source[index] : 0U;
    const std::uint8_t previous =
        (index > 0) ? selected[index - 1] : static_cast<std::uint8_t>(0U);
    emit[tid] = 1U - previous;
    __syncthreads();

    sum_a[tid] = static_cast<std::uint16_t>(emit[tid]);
    __syncthreads();
    for (int step = 1; step < kChunk; step <<= 1) {
        const int source_index = tid - step;
        const std::uint16_t mine = sum_a[tid];
        const std::uint16_t other =
            (source_index >= 0) ? sum_a[source_index] : static_cast<std::uint16_t>(0U);
        sum_b[tid] = static_cast<std::uint16_t>(mine + other);
        __syncthreads();
        sum_a[tid] = sum_b[tid];
        __syncthreads();
    }

    if (inside && emit[tid] != 0U) {
        const std::size_t slot = window_offset[blockIdx.x] +
                                 static_cast<std::size_t>(sum_a[tid] - 1U);
        destination[slot] = (selected[index] != 0U) ? merged : values[tid];
    }
}

int multiprocessor_count() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    return prop.multiProcessorCount;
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
    // Bounded precision: cudaDeviceProp::name is 256 bytes, short_name is not.
    char short_name[160] = {0};
    std::snprintf(short_name, sizeof(short_name), "%.120s", prop.name);
    std::snprintf(name, sizeof(name), "%s (%s)", short_name, architecture);
    return name;
}

BpeTokenizer train_on_gpu(std::string_view text, std::size_t target_vocabulary,
                          GpuBpePhases* phases) {
    const auto started = std::chrono::steady_clock::now();
    if (phases != nullptr) *phases = GpuBpePhases{};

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
    // Dense histogram is vocab^2 counters; beyond 4096 that exceeds 1 GB, so the
    // CPU trainer keeps correctness instead of thrashing VRAM.
    if (target_vocabulary > 4096) {
        BpeTokenizer tokenizer = BpeTokenizer::train(text, target_vocabulary);
        if (phases != nullptr) {
            phases->total = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - started)
                                .count();
            phases->merges = static_cast<int>(tokenizer.merge_count());
            phases->used_gpu = false;
        }
        return tokenizer;
    }

    const std::uint32_t vocabulary = static_cast<std::uint32_t>(target_vocabulary);
    const std::size_t total_pairs = static_cast<std::size_t>(vocabulary) * vocabulary;

    std::vector<std::uint32_t> host(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        host[i] = static_cast<std::uint32_t>(static_cast<unsigned char>(text[i]));
    }

    const std::size_t initial_length = host.size();
    const int initial_blocks =
        static_cast<int>((initial_length + kChunk - 1) / kChunk);
    // Kernel blocks cover whole 1024-symbol windows, so the last block can touch
    // up to kChunk-1 elements past `length`. These two arrays are indexed by
    // absolute position without a bounds check (that is what keeps the scans
    // branch-free), so they are sized to the padded window count instead.
    const std::size_t padded = static_cast<std::size_t>(initial_blocks) * kChunk;
    const int sms = multiprocessor_count();

    std::uint32_t* buffer_a = nullptr;
    std::uint32_t* buffer_b = nullptr;
    std::uint32_t* histogram = nullptr;
    std::uint8_t* matched = nullptr;
    std::uint8_t* selected = nullptr;
    unsigned long long* best = nullptr;
    long long* last_anchor = nullptr;
    long long* carry_anchor = nullptr;
    std::uint32_t* selected_per_window = nullptr;
    std::uint32_t* last_selected = nullptr;
    std::size_t* window_offset = nullptr;

    check(cudaMalloc(&buffer_a, initial_length * sizeof(std::uint32_t)), "malloc a");
    check(cudaMalloc(&buffer_b, initial_length * sizeof(std::uint32_t)), "malloc b");
    check(cudaMalloc(&histogram, total_pairs * sizeof(std::uint32_t)), "malloc histogram");
    check(cudaMalloc(&matched, padded), "malloc matched");
    check(cudaMalloc(&selected, padded), "malloc selected");
    check(cudaMalloc(&best, sizeof(unsigned long long)), "malloc best");
    check(cudaMalloc(&last_anchor, initial_blocks * sizeof(long long)), "malloc anchors");
    check(cudaMalloc(&carry_anchor, initial_blocks * sizeof(long long)), "malloc carry");
    check(cudaMalloc(&selected_per_window, initial_blocks * sizeof(std::uint32_t)),
          "malloc counts");
    check(cudaMalloc(&last_selected, initial_blocks * sizeof(std::uint32_t)),
          "malloc last");
    check(cudaMalloc(&window_offset, initial_blocks * sizeof(std::size_t)),
          "malloc offsets");
    check(cudaMemcpy(buffer_a, host.data(), host.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice),
          "copy symbols");

    // e0..e7 bracket each phase on the default stream. cudaEventElapsedTime
    // needs both events recorded, so the last one is synced before reading.
    cudaEvent_t mark[7];
    for (auto& event : mark) check(cudaEventCreate(&event), "event");

    double counting = 0.0;
    double anchoring = 0.0;
    double selecting = 0.0;
    double compacting = 0.0;
    double bookkeeping = 0.0;

    std::size_t length = initial_length;
    int current = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> merges;
    merges.reserve(target_vocabulary - BpeTokenizer::byte_size);

    std::vector<long long> host_anchor(initial_blocks);
    std::vector<long long> host_carry(initial_blocks);
    std::vector<std::uint32_t> host_counts(initial_blocks);
    std::vector<std::uint32_t> host_last(initial_blocks);
    std::vector<std::size_t> host_offset(initial_blocks);

    auto elapsed = [&](int from, int to) {
        float milliseconds = 0.0f;
        check(cudaEventSynchronize(mark[to]), "sync");
        check(cudaEventElapsedTime(&milliseconds, mark[from], mark[to]), "elapsed");
        return static_cast<double>(milliseconds) / 1000.0;
    };

    while (length > 1 &&
           BpeTokenizer::byte_size + merges.size() < target_vocabulary) {
        const int blocks = static_cast<int>((length + kChunk - 1) / kChunk);

        check(cudaEventRecord(mark[0]), "record");
        check(cudaMemsetAsync(histogram, 0, total_pairs * sizeof(std::uint32_t)),
              "clear histogram");
        count_pairs_kernel<<<kCountBlocks, 256>>>(current == 0 ? buffer_a : buffer_b,
                                                  length, vocabulary, histogram);
        check(cudaGetLastError(), "count_pairs");
        check(cudaMemsetAsync(best, 0, sizeof(unsigned long long)), "clear best");
        argmax_kernel<<<256, kThreads>>>(histogram, total_pairs, best);
        check(cudaGetLastError(), "argmax");
        unsigned long long packed = 0;
        check(cudaMemcpy(&packed, best, sizeof(packed), cudaMemcpyDeviceToHost),
              "read best");
        check(cudaEventRecord(mark[1]), "record");

        if (packed == 0ULL) break;
        if (static_cast<std::uint32_t>(packed >> 32) < 2U) break;

        const std::uint32_t index = ~static_cast<std::uint32_t>(packed & 0xffffffffULL);
        const std::uint32_t left = index / vocabulary;
        const std::uint32_t right = index % vocabulary;
        const std::uint32_t merged =
            static_cast<std::uint32_t>(BpeTokenizer::byte_size + merges.size());
        merges.emplace_back(left, right);

        std::uint32_t* source = (current == 0) ? buffer_a : buffer_b;
        std::uint32_t* destination = (current == 0) ? buffer_b : buffer_a;

        anchor_kernel<<<blocks, kThreads>>>(source, length, left, right, matched,
                                            last_anchor);
        check(cudaGetLastError(), "anchor");
        check(cudaEventRecord(mark[2]), "record");

        check(cudaMemcpy(host_anchor.data(), last_anchor,
                         static_cast<std::size_t>(blocks) * sizeof(long long),
                         cudaMemcpyDeviceToHost),
              "read anchors");
        long long running = -1;
        for (int w = 0; w < blocks; ++w) {
            host_carry[w] = running;
            if (host_anchor[w] >= 0) running = host_anchor[w];
        }
        check(cudaMemcpy(carry_anchor, host_carry.data(),
                         static_cast<std::size_t>(blocks) * sizeof(long long),
                         cudaMemcpyHostToDevice),
              "write carry");
        check(cudaEventRecord(mark[3]), "record");

        select_kernel<<<blocks, kThreads>>>(matched, length, carry_anchor, selected,
                                            selected_per_window, last_selected);
        check(cudaGetLastError(), "select");
        check(cudaEventRecord(mark[4]), "record");

        check(cudaMemcpy(host_counts.data(), selected_per_window,
                         static_cast<std::size_t>(blocks) * sizeof(std::uint32_t),
                         cudaMemcpyDeviceToHost),
              "read counts");
        check(cudaMemcpy(host_last.data(), last_selected,
                         static_cast<std::size_t>(blocks) * sizeof(std::uint32_t),
                         cudaMemcpyDeviceToHost),
              "read last");

        std::size_t offset = 0;
        std::uint32_t previous_selected = 0U;
        for (int w = 0; w < blocks; ++w) {
            const std::size_t base = static_cast<std::size_t>(w) * kChunk;
            const std::size_t limit =
                (length - base) < static_cast<std::size_t>(kChunk)
                    ? (length - base)
                    : static_cast<std::size_t>(kChunk);
            const std::size_t emitted = limit -
                                        static_cast<std::size_t>(previous_selected) -
                                        static_cast<std::size_t>(host_counts[w]) +
                                        static_cast<std::size_t>(host_last[w]);
            host_offset[w] = offset;
            offset += emitted;
            previous_selected = host_last[w];
        }
        check(cudaMemcpy(window_offset, host_offset.data(),
                         static_cast<std::size_t>(blocks) * sizeof(std::size_t),
                         cudaMemcpyHostToDevice),
              "write offsets");
        check(cudaEventRecord(mark[5]), "record");

        compact_kernel<<<blocks, kThreads>>>(source, length, selected, window_offset,
                                             merged, destination);
        check(cudaGetLastError(), "compact");
        check(cudaEventRecord(mark[6]), "record");

        counting += elapsed(0, 1);
        anchoring += elapsed(1, 2);
        selecting += elapsed(3, 4);
        compacting += elapsed(5, 6);
        bookkeeping += elapsed(2, 3) + elapsed(4, 5);

        length = offset;
        current = 1 - current;
    }

    for (auto& event : mark) cudaEventDestroy(event);

    check(cudaFree(window_offset), "free");
    check(cudaFree(last_selected), "free");
    check(cudaFree(selected_per_window), "free");
    check(cudaFree(carry_anchor), "free");
    check(cudaFree(last_anchor), "free");
    check(cudaFree(best), "free");
    check(cudaFree(selected), "free");
    check(cudaFree(matched), "free");
    check(cudaFree(histogram), "free");
    check(cudaFree(buffer_b), "free");
    check(cudaFree(buffer_a), "free");

    if (phases != nullptr) {
        phases->counting = counting;
        phases->anchoring = anchoring;
        phases->selecting = selecting;
        phases->compacting = compacting;
        phases->bookkeeping = bookkeeping;
        phases->total = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                      started)
                            .count();
        phases->merges = static_cast<int>(merges.size());
        phases->windows = initial_blocks;
        phases->multiprocessors = sms;
        phases->used_gpu = true;
    }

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

namespace {

// Word-frequency method on the device. The host pre-tokenizes the corpus into unique
// words with frequencies, so a merge counts over roughly a million symbol positions
// instead of the whole corpus. One thread per symbol position; each pair is weighted
// by its word's frequency, which is exactly what the CPU trainer accumulates.
__global__ void count_word_pairs_kernel(const std::uint32_t* __restrict__ symbols,
                                        const std::uint32_t* __restrict__ word_of,
                                        const std::uint32_t* __restrict__ starts,
                                        const std::uint32_t* __restrict__ lengths,
                                        const std::uint32_t* __restrict__ frequencies,
                                        std::uint32_t total,
                                        std::uint32_t vocabulary,
                                        std::uint32_t* __restrict__ histogram) {
    const std::uint32_t stride = gridDim.x * blockDim.x;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const std::uint32_t word = word_of[i];
        const std::uint32_t position = i - starts[word];
        if (position + 1U < lengths[word]) {
            const std::uint32_t key = symbols[i] * vocabulary + symbols[i + 1U];
            atomicAdd(&histogram[key], frequencies[word]);
        }
    }
}

// One thread per word, sequential inside the word. Words never share storage, so
// the in-place compaction is safe without synchronization.
__global__ void apply_word_merge_kernel(std::uint32_t* __restrict__ symbols,
                                        std::uint32_t* __restrict__ lengths,
                                        const std::uint32_t* __restrict__ starts,
                                        std::uint32_t words,
                                        std::uint32_t left,
                                        std::uint32_t right,
                                        std::uint32_t merged) {
    const std::uint32_t stride = gridDim.x * blockDim.x;
    for (std::uint32_t word = blockIdx.x * blockDim.x + threadIdx.x; word < words;
         word += stride) {
        const std::uint32_t base = starts[word];
        const std::uint32_t length = lengths[word];
        std::uint32_t write = 0;
        for (std::uint32_t read = 0; read < length;) {
            if (read + 1U < length && symbols[base + read] == left &&
                symbols[base + read + 1U] == right) {
                symbols[base + write++] = merged;
                read += 2U;
            } else {
                symbols[base + write++] = symbols[base + read++];
            }
        }
        lengths[word] = write;
    }
}

}  // namespace

// True when this binary actually contains code for the installed GPU. A fat binary
// built by a newer toolkit than the card supports (CUDA 13 targeting Pascal, for
// example) still answers device queries but every launch fails with
// cudaErrorNoKernelImageForDevice; probing a kernel catches that up front.
bool gpu_kernels_available() noexcept {
    if (!gpu_training_available()) return false;
    cudaFuncAttributes attributes{};
    const cudaError_t status =
        cudaFuncGetAttributes(&attributes, count_word_pairs_kernel);
    if (status != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

BpeTokenizer train_words_on_gpu(std::string_view text, std::size_t target_vocabulary,
                                GpuBpePhases* phases) {
    const auto started = std::chrono::steady_clock::now();
    if (phases != nullptr) *phases = GpuBpePhases{};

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
    // Dense histogram is vocab^2 counters; beyond 4096 that exceeds 1 GB, so the
    // CPU trainer keeps correctness instead of thrashing VRAM.
    if (target_vocabulary > 4096) {
        BpeTokenizer tokenizer = BpeTokenizer::train_words(text, target_vocabulary);
        if (phases != nullptr) {
            phases->total = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - started)
                                .count();
            phases->merges = static_cast<int>(tokenizer.merge_count());
            phases->used_gpu = false;
        }
        return tokenizer;
    }

    const auto unique = BpeTokenizer::pretokenize_words(text);
    if (unique.empty()) {
        throw std::invalid_argument("BPE training text must not be empty");
    }
    std::size_t total_symbols = 0;
    for (const auto& entry : unique) total_symbols += entry.word.size();
    if (total_symbols >= 0xffffffffULL) {
        throw std::runtime_error("corpus is too large for 32-bit symbol indexing");
    }

    std::vector<std::uint32_t> symbols;
    std::vector<std::uint32_t> word_of;
    symbols.reserve(total_symbols);
    word_of.reserve(total_symbols);
    std::vector<std::uint32_t> starts(unique.size());
    std::vector<std::uint32_t> lengths(unique.size());
    std::vector<std::uint32_t> frequencies(unique.size());
    for (std::size_t word = 0; word < unique.size(); ++word) {
        starts[word] = static_cast<std::uint32_t>(symbols.size());
        lengths[word] = static_cast<std::uint32_t>(unique[word].word.size());
        frequencies[word] = unique[word].count;
        for (const char raw : unique[word].word) {
            symbols.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(raw)));
            word_of.push_back(static_cast<std::uint32_t>(word));
        }
    }

    const auto vocabulary = static_cast<std::uint32_t>(target_vocabulary);
    const std::size_t total_pairs = static_cast<std::size_t>(vocabulary) * vocabulary;
    const std::uint32_t words = static_cast<std::uint32_t>(unique.size());
    const int sms = multiprocessor_count();
    const int apply_blocks = static_cast<int>((words + 255U) / 256U);

    std::uint32_t* device_symbols = nullptr;
    std::uint32_t* device_word_of = nullptr;
    std::uint32_t* device_starts = nullptr;
    std::uint32_t* device_lengths = nullptr;
    std::uint32_t* device_frequencies = nullptr;
    std::uint32_t* histogram = nullptr;
    unsigned long long* best = nullptr;

    check(cudaMalloc(&device_symbols, symbols.size() * sizeof(std::uint32_t)), "malloc symbols");
    check(cudaMalloc(&device_word_of, word_of.size() * sizeof(std::uint32_t)), "malloc words");
    check(cudaMalloc(&device_starts, starts.size() * sizeof(std::uint32_t)), "malloc starts");
    check(cudaMalloc(&device_lengths, lengths.size() * sizeof(std::uint32_t)), "malloc lengths");
    check(cudaMalloc(&device_frequencies, frequencies.size() * sizeof(std::uint32_t)),
          "malloc frequencies");
    check(cudaMalloc(&histogram, total_pairs * sizeof(std::uint32_t)), "malloc histogram");
    check(cudaMalloc(&best, sizeof(unsigned long long)), "malloc best");

    check(cudaMemcpy(device_symbols, symbols.data(), symbols.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice), "copy symbols");
    check(cudaMemcpy(device_word_of, word_of.data(), word_of.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice), "copy words");
    check(cudaMemcpy(device_starts, starts.data(), starts.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice), "copy starts");
    check(cudaMemcpy(device_lengths, lengths.data(), lengths.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice), "copy lengths");
    check(cudaMemcpy(device_frequencies, frequencies.data(),
                     frequencies.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
          "copy frequencies");

    cudaEvent_t mark[3];
    for (auto& event : mark) check(cudaEventCreate(&event), "event");

    auto elapsed = [&](int from, int to) {
        float milliseconds = 0.0f;
        check(cudaEventSynchronize(mark[to]), "sync");
        check(cudaEventElapsedTime(&milliseconds, mark[from], mark[to]), "elapsed");
        return static_cast<double>(milliseconds) / 1000.0;
    };

    double counting = 0.0;
    double compacting = 0.0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> merges;
    merges.reserve(target_vocabulary - BpeTokenizer::byte_size);

    while (BpeTokenizer::byte_size + merges.size() < target_vocabulary) {
        check(cudaEventRecord(mark[0]), "record");
        check(cudaMemsetAsync(histogram, 0, total_pairs * sizeof(std::uint32_t)),
              "clear histogram");
        count_word_pairs_kernel<<<kCountBlocks, 256>>>(
            device_symbols, device_word_of, device_starts, device_lengths,
            device_frequencies, static_cast<std::uint32_t>(symbols.size()),
            vocabulary, histogram);
        check(cudaGetLastError(), "count_word_pairs");
        check(cudaMemsetAsync(best, 0, sizeof(unsigned long long)), "clear best");
        argmax_kernel<<<256, kThreads>>>(histogram, total_pairs, best);
        check(cudaGetLastError(), "argmax");
        unsigned long long packed = 0;
        check(cudaMemcpy(&packed, best, sizeof(packed), cudaMemcpyDeviceToHost), "read best");
        check(cudaEventRecord(mark[1]), "record");

        if (packed == 0ULL) break;
        if (static_cast<std::uint32_t>(packed >> 32) < 2U) break;

        const std::uint32_t index = ~static_cast<std::uint32_t>(packed & 0xffffffffULL);
        const std::uint32_t left = index / vocabulary;
        const std::uint32_t right = index % vocabulary;
        const std::uint32_t merged =
            static_cast<std::uint32_t>(BpeTokenizer::byte_size + merges.size());
        merges.emplace_back(left, right);

        apply_word_merge_kernel<<<apply_blocks, 256>>>(device_symbols, device_lengths,
                                                       device_starts, words, left, right,
                                                       merged);
        check(cudaGetLastError(), "apply_word_merge");
        check(cudaEventRecord(mark[2]), "record");

        counting += elapsed(0, 1);
        compacting += elapsed(1, 2);
    }

    for (auto& event : mark) cudaEventDestroy(event);

    check(cudaFree(best), "free");
    check(cudaFree(histogram), "free");
    check(cudaFree(device_frequencies), "free");
    check(cudaFree(device_lengths), "free");
    check(cudaFree(device_starts), "free");
    check(cudaFree(device_word_of), "free");
    check(cudaFree(device_symbols), "free");

    if (phases != nullptr) {
        phases->counting = counting;
        phases->compacting = compacting;
        phases->total = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                      started)
                            .count();
        phases->merges = static_cast<int>(merges.size());
        phases->windows = apply_blocks;
        phases->multiprocessors = sms;
        phases->used_gpu = true;
    }

    std::ostringstream blob;
    blob << "chimera-bpe 1\n"
         << (BpeTokenizer::byte_size + merges.size()) << ' ' << merges.size() << '\n';
    for (const auto& merge : merges) {
        blob << merge.first << ' ' << merge.second << '\n';
    }
    return BpeTokenizer::from_blob(blob.str());
}

}  // namespace chimera::data
