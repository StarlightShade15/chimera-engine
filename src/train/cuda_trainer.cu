#include "chimera/train/cuda_trainer.hpp"

#include "chimera/model/model.hpp"
#include "chimera/train/trainable_model.hpp"

#include "cuda_memory.hpp"

#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <sstream>
#include <set>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// GPU training path for Chimera.
//
// This is a second implementation of the same maths as src/train/train_ops.cpp and
// src/train/trainable_model.cpp, not a device backend for the CPU autograd tape. The
// tape is a closure graph over host tensors; making it device-aware would mean
// rewriting all of its raw host accesses. A duplicated path that can be diffed against
// the tape is the smaller risk, and `chimera_gpu_train --check` performs that diff.
//
// Computation uses FP32. Reduced storage precision is opt-in. Replicas share
// one host initialization and synchronize at the global optimizer boundary.

namespace chimera::train {
namespace {
using namespace detail;

constexpr float kDeltaEpsilon = 1.0e-6F;
constexpr int kThreads = 256;
constexpr int kMaxAttentionPositions = 4096;
constexpr std::uint32_t kBos = 0xffffffffU;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

void check_blas(int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string("cuBLAS ") + what + " failed: " +
                                 std::to_string(status));
    }
}

// The GEMM wrappers run on the calling thread with the active replica's handle.
thread_local cublasHandle_t active_blas = nullptr;
cublasHandle_t blas() { return active_blas; }

struct DeviceScope {
    int previous = 0;
    cublasHandle_t old = active_blas;
    explicit DeviceScope(int id) {
        check(cudaGetDevice(&previous), "get device");
        check(cudaSetDevice(id), "select device");
    }
    ~DeviceScope() { cudaSetDevice(previous); active_blas = old; }
};

struct Resources {
    int id;
    cublasHandle_t handle = nullptr;
    cudaStream_t copies = nullptr;
    cudaEvent_t ready[2]{}, consumed[2]{};
    std::vector<void*> allocations, pinned;
    explicit Resources(int device) : id(device) {}
    void select() const {
        check(cudaSetDevice(id), "select replica");
        active_blas = handle;
    }
    void init() {
        select();
        check_blas(cublasCreate(&handle), "create");
        check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking), "transfer stream");
        for (int i = 0; i < 2; ++i) {
            check(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "ready event");
            check(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming), "reuse event");
        }
    }
    cudaError_t allocate(void** ptr, std::size_t n) {
        allocations.push_back(nullptr);
        auto status = cudaMalloc(&allocations.back(), n);
        *ptr = allocations.back();
        return status;
    }
    float* pin(std::size_t bytes) {
        pinned.push_back(nullptr);
        check(cudaHostAlloc(&pinned.back(), bytes, cudaHostAllocPortable), "pin offload buffer");
        return static_cast<float*>(pinned.back());
    }
    ~Resources() {
        int prior = 0;
        cudaGetDevice(&prior);
        cudaSetDevice(id);
        if (copies) cudaStreamSynchronize(copies);
        for (auto ptr : allocations) if (ptr) cudaFree(ptr);
        for (auto ptr : pinned) if (ptr) cudaFreeHost(ptr);
        for (auto e : ready) if (e) cudaEventDestroy(e);
        for (auto e : consumed) if (e) cudaEventDestroy(e);
        if (copies) cudaStreamDestroy(copies);
        if (handle) cublasDestroy(handle);
        cudaSetDevice(prior);
    }
};

__global__ void sum_chunk(float* dst, const float* src, std::size_t n) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) dst[i] += src[i];
}

__global__ void checkpoint_convert(float* data, unsigned short* packed, std::size_t n,
                                   bool save, bool bf16) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        if (save) {
            unsigned bits = __float_as_uint(data[i]);
            packed[i] = bf16 ? static_cast<unsigned short>(
                (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16) :
                __half_as_ushort(__float2half_rn(data[i]));
        } else {
            data[i] = bf16 ? __uint_as_float(static_cast<unsigned>(packed[i]) << 16)
                           : __half2float(__ushort_as_half(packed[i]));
        }
    }
}

// Row-major C[m,n] = A[m,k] * B[k,n] + beta * C, through the column-major
// transpose identity C^T = B^T A^T.
void gemm_nn(const float* a, const float* b, float* c, int m, int n, int k,
             float beta = 0.0F) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const float alpha = 1.0F;
    check_blas(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, n, a,
                           k, &beta, c, n),
               "gemm_nn");
}

// Row-major C[m,n] = A[m,k] * B[n,k]^T + beta * C.
void gemm_nt(const float* a, const float* b, float* c, int m, int n, int k,
             float beta = 0.0F) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const float alpha = 1.0F;
    check_blas(cublasSgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b, k, a,
                           k, &beta, c, n),
               "gemm_nt");
}

// Row-major C[m,n] = A[k,m]^T * B[k,n] + beta * C.
//
// C^T = B^T A, so in cuBLAS terms the first operand is B viewed column-major
// (n x k, lda = n) and the second is A^T, which is A's row-major storage seen
// column-major (m x k, ldb = m). ldb is m, not k: a k*m array read as column-major
// with leading dimension k would be the wrong transpose of A whenever k != m.
void gemm_tn(const float* a, const float* b, float* c, int m, int n, int k,
             float beta = 0.0F) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const float alpha = 1.0F;
    check_blas(cublasSgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &alpha, b, n, a,
                           m, &beta, c, n),
               "gemm_tn");
}

int blocks_for(std::size_t count) {
    const auto blocks = (count + kThreads - 1) / kThreads;
    return blocks > 0 ? static_cast<int>(blocks) : 1;
}

__device__ float dsigmoid(float value) { return 1.0F / (1.0F + expf(-value)); }

__device__ float dsilu(float value) { return value * dsigmoid(value); }

__global__ void zero_kernel(float* data, std::size_t count) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        data[i] = 0.0F;
    }
}

__global__ void scale_kernel(float* data, std::size_t count, float factor) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        data[i] *= factor;
    }
}

__global__ void embed_gather_kernel(float* out, const float* table,
                                    const std::uint32_t* ids, int rows, int width) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += stride) {
        const int row = index / width;
        out[index] = table[static_cast<std::size_t>(ids[row]) * width + (index - row * width)];
    }
}

__global__ void embed_scatter_kernel(float* table_grad, const float* grad,
                                     const std::uint32_t* ids, int rows, int width) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += stride) {
        const int row = index / width;
        atomicAdd(&table_grad[static_cast<std::size_t>(ids[row]) * width +
                              (index - row * width)],
                  grad[index]);
    }
}

__global__ void feature_gather_kernel(float* out, const float* bigram,
                                      const float* trigram, const int* bigram_rows,
                                      const int* trigram_rows, int rows, int factor) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * factor;
         index += stride) {
        const int row = index / factor;
        const int d = index - row * factor;
        out[index] = bigram[static_cast<std::size_t>(bigram_rows[row]) * factor + d] +
                     trigram[static_cast<std::size_t>(trigram_rows[row]) * factor + d];
    }
}

__global__ void feature_scatter_kernel(float* bigram_grad, float* trigram_grad,
                                       const float* grad, const int* bigram_rows,
                                       const int* trigram_rows, int rows, int factor) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * factor;
         index += stride) {
        const int row = index / factor;
        const int d = index - row * factor;
        const float value = grad[index];
        atomicAdd(&bigram_grad[static_cast<std::size_t>(bigram_rows[row]) * factor + d],
                  value);
        atomicAdd(&trigram_grad[static_cast<std::size_t>(trigram_rows[row]) * factor + d],
                  value);
    }
}

// One block per row. Saves the reciprocal RMS, which is all the backward needs.
__global__ void rmsnorm_forward_kernel(float* out, float* rstd, const float* input,
                                       const float* weight, int rows, int width,
                                       float epsilon) {
    __shared__ float scratch[kThreads];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* source = input + static_cast<std::size_t>(row) * width;
    float* target = out + static_cast<std::size_t>(row) * width;
    const int threads = static_cast<int>(blockDim.x);

    float local = 0.0F;
    for (int d = threadIdx.x; d < width; d += threads) local += source[d] * source[d];
    scratch[threadIdx.x] = local;
    __syncthreads();
    for (int step = threads / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float inverse = 1.0F / sqrtf(scratch[0] / static_cast<float>(width) + epsilon);
    if (threadIdx.x == 0) rstd[row] = inverse;
    for (int d = threadIdx.x; d < width; d += threads) {
        target[d] = source[d] * inverse * weight[d];
    }
}

// Matches the tape: d_x = inv * (g * w - normalized * sum(g * w * x * inv) / width).
__global__ void rmsnorm_backward_kernel(float* d_input, float* d_weight,
                                        const float* grad, const float* input,
                                        const float* weight, const float* rstd,
                                        int rows, int width) {
    __shared__ float scratch[kThreads];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* source = input + static_cast<std::size_t>(row) * width;
    const float* upstream = grad + static_cast<std::size_t>(row) * width;
    float* target = d_input + static_cast<std::size_t>(row) * width;
    const float inverse = rstd[row];
    const int threads = static_cast<int>(blockDim.x);

    float local = 0.0F;
    for (int d = threadIdx.x; d < width; d += threads) {
        local += upstream[d] * weight[d] * source[d];
    }
    scratch[threadIdx.x] = local;
    __syncthreads();
    for (int step = threads / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float projection = scratch[0] * inverse / static_cast<float>(width);
    for (int d = threadIdx.x; d < width; d += threads) {
        const float scaled = upstream[d] * weight[d];
        target[d] += inverse * (scaled - source[d] * inverse * projection);
        atomicAdd(&d_weight[d], upstream[d] * source[d] * inverse);
    }
}

__global__ void silu_forward_kernel(float* out, const float* input, std::size_t count) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        out[i] = dsilu(input[i]);
    }
}

__global__ void silu_backward_kernel(float* d_input, const float* grad,
                                     const float* input, std::size_t count) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const float x = input[i];
        const float s = dsigmoid(x);
        d_input[i] += grad[i] * s * (1.0F + x * (1.0F - s));
    }
}

__global__ void multiply_forward_kernel(float* out, const float* a, const float* b,
                                        std::size_t count) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        out[i] = a[i] * b[i];
    }
}

__global__ void multiply_backward_kernel(float* d_a, float* d_b, const float* grad,
                                         const float* a, const float* b,
                                         std::size_t count) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        d_a[i] += grad[i] * b[i];
        d_b[i] += grad[i] * a[i];
    }
}

// Cross entropy over the last axis, mean over valid targets. A row whose target is
// out of range writes a zero gradient row.
__global__ void xent_forward_kernel(float* loss, float* d_logits, const float* logits,
                                    const long long* targets, int rows, int columns,
                                    long long ignore, float inv_count) {
    __shared__ float scratch[kThreads];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const long long target = targets[row];
    const float* source = logits + static_cast<std::size_t>(row) * columns;
    float* gradient = d_logits + static_cast<std::size_t>(row) * columns;
    const int threads = static_cast<int>(blockDim.x);
    const bool valid = target >= 0 && target < static_cast<long long>(columns) &&
                       target != ignore;

    float local = -FLT_MAX;
    for (int c = threadIdx.x; c < columns; c += threads) local = fmaxf(local, source[c]);
    scratch[threadIdx.x] = local;
    __syncthreads();
    for (int step = threads / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        }
        __syncthreads();
    }
    const float maximum = scratch[0];
    __syncthreads();

    float total = 0.0F;
    for (int c = threadIdx.x; c < columns; c += threads) {
        total += expf(source[c] - maximum);
    }
    scratch[threadIdx.x] = total;
    __syncthreads();
    for (int step = threads / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float sum = scratch[0];
    const float log_sum = logf(sum) + maximum;
    // The gradient overwrites logits. Read the label before any lane writes.
    const float label = (threadIdx.x == 0 && valid) ? source[target] : 0.f;
    __syncthreads();

    for (int c = threadIdx.x; c < columns; c += threads) {
        float probability = expf(source[c] - maximum) / sum;
        if (valid && c == static_cast<int>(target)) probability -= 1.0F;
        gradient[c] = valid ? probability * inv_count : 0.0F;
    }
    if (threadIdx.x == 0 && valid) {
        atomicAdd(loss, (log_sum - label) * inv_count);
    }
}

__global__ void conv_forward_kernel(float* out, const float* input,
                                    const float* weights, int batch, int sequence,
                                    int width, int kernel, const int* lengths) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < batch * sequence * width;
         index += stride) {
        const int row = index / width;
        const int channel = index - row * width;
        const int b = row / sequence;
        const int pos = row - b * sequence;
        if (pos >= lengths[b]) {
            out[index] = 0.0F;
            continue;
        }
        float total = 0.0F;
        for (int tap = 0; tap < kernel && tap <= pos; ++tap) {
            total += weights[channel * kernel + tap] * input[(row - tap) * width + channel];
        }
        out[index] = total;
    }
}

constexpr int kMaxConvTaps = 8;

// Deterministic convolution backward, split in two. The previous single kernel made
// two atomicAdds per element per tap (~4M atomics for one DeltaNet layer at 6M), which
// made the conv pair the largest kernel in the step. d_input is a pure gather, so each
// element is written exactly once with no atomics; d_weights reduces all rows for one
// channel in a block and then adds the tap totals once per channel.
__global__ void conv_input_backward_kernel(float* d_input, const float* d_output,
                                           const float* weights, int batch, int sequence,
                                           int width, int kernel, const int* lengths) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < batch * sequence * width;
         index += stride) {
        const int row = index / width;
        const int channel = index - row * width;
        const int b = row / sequence;
        const int pos = row - b * sequence;
        if (pos >= lengths[b]) {
            d_input[index] = 0.0F;
            continue;
        }
        float total = 0.0F;
        const int limit = min(kernel, lengths[b] - pos);
        for (int tap = 0; tap < limit; ++tap) {
            total += d_output[(row + tap) * width + channel] * weights[channel * kernel + tap];
        }
        d_input[index] = total;
    }
}

__global__ void conv_weight_backward_kernel(float* d_weights, const float* d_output,
                                            const float* input, int batch, int sequence,
                                            int width, int kernel, const int* lengths) {
    const int channel = blockIdx.x;
    extern __shared__ float partial[];
    float local[kMaxConvTaps];
    for (int tap = 0; tap < kernel; ++tap) local[tap] = 0.0F;
    for (int row = threadIdx.x; row < batch * sequence; row += blockDim.x) {
        const int b = row / sequence;
        const int pos = row - b * sequence;
        if (pos >= lengths[b]) continue;
        const float upstream = d_output[row * width + channel];
        const int limit = min(kernel, pos + 1);
        for (int tap = 0; tap < limit; ++tap)
            local[tap] += upstream * input[(row - tap) * width + channel];
    }
    for (int tap = 0; tap < kernel; ++tap) partial[tap * blockDim.x + threadIdx.x] = local[tap];
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int tap = 0; tap < kernel; ++tap) {
            float total = 0.0F;
            for (int t = 0; t < static_cast<int>(blockDim.x); ++t)
                total += partial[tap * blockDim.x + t];
            d_weights[channel * kernel + tap] += total;
        }
    }
}

// cos/sin for every (position, pair). GP104 executes double transcendentals at 1/64 of
// fp32 rate, so evaluating pow/cos/sin per element inside rope_forward/rope_backward was
// most of the attention layer's forward and backward time; the table is built once per
// replica and read as float2. Values are rounded to float exactly like the per-element
// version, so the arithmetic is bit-identical.
__global__ void rope_table_kernel(float2* table, int positions, int head_dim, double theta) {
    const int pairs = head_dim / 2;
    const int total = positions * pairs;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += gridDim.x * blockDim.x) {
        const int pos = index / pairs;
        const int pair = index - pos * pairs;
        const double angle = static_cast<double>(pos) /
                             pow(theta, static_cast<double>(2 * pair) /
                                            static_cast<double>(head_dim));
        table[index] = make_float2(static_cast<float>(cos(angle)),
                                   static_cast<float>(sin(angle)));
    }
}

// Every thread owns one rotation pair, so the interleaved layout is written exactly
// once. Indexing by pair instead of by element is what makes that true.
__global__ void rope_forward_kernel(float* out, const float* input, const float2* table,
                                    int rows, int sequence, int heads, int head_dim) {
    const int pairs = head_dim / 2;
    const int width = heads * head_dim;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * pairs;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const int pair = static_cast<int>(index) % pairs;
        const int rest = static_cast<int>(index) / pairs;
        const int head = rest % heads;
        const int row = rest / heads;
        const int pos = row % sequence;
        const int base = row * width + head * head_dim + 2 * pair;
        const float2 rotation = table[pos * pairs + pair];
        const float even = input[base];
        const float odd = input[base + 1];
        out[base] = even * rotation.x - odd * rotation.y;
        out[base + 1] = even * rotation.y + odd * rotation.x;
    }
}

__global__ void rope_backward_kernel(float* d_input, const float* grad, const float2* table,
                                     int rows, int sequence, int heads, int head_dim) {
    const int pairs = head_dim / 2;
    const int width = heads * head_dim;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * pairs;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const int pair = static_cast<int>(index) % pairs;
        const int rest = static_cast<int>(index) / pairs;
        const int head = rest % heads;
        const int row = rest / heads;
        const int pos = row % sequence;
        const int base = row * width + head * head_dim + 2 * pair;
        const float2 rotation = table[pos * pairs + pair];
        const float even = grad[base];
        const float odd = grad[base + 1];
        d_input[base] = even * rotation.x + odd * rotation.y;
        d_input[base + 1] = -even * rotation.y + odd * rotation.x;
    }
}

// The window/historical position set for one query position, sorted and de-duplicated
// exactly as model::attention_key_positions does it.
__device__ int gather_positions(int pos, int local_window, const int* historical_blocks,
                                int historical_count, int historical_size, int* out,
                                int capacity) {
    int count = 0;
    const int start = pos + 1 > local_window ? pos + 1 - local_window : 0;
    for (int p = start; p <= pos && count < capacity; ++p) out[count++] = p;
    for (int block = 0; block < historical_count; ++block) {
        const int block_start = historical_blocks[block] * historical_size;
        const int limit = block_start + historical_size < pos + 1 ? block_start + historical_size
                                                                 : pos + 1;
        for (int p = block_start; p < limit && count < capacity; ++p) {
            if (pos - p < local_window) continue;
            out[count++] = p;
        }
    }
    for (int i = 1; i < count; ++i) {
        const int value = out[i];
        int j = i - 1;
        while (j >= 0 && out[j] > value) {
            out[j + 1] = out[j];
            --j;
        }
        out[j + 1] = value;
    }
    int unique = 0;
    for (int i = 0; i < count; ++i) {
        if (i == 0 || out[i] != out[i - 1]) out[unique++] = out[i];
    }
    return unique > capacity ? capacity : unique;
}

// One thread per (row, head); the key and value reads are gathers over the window.
//
// `kVec` is head_dim/4 and selects the vector path: 4, 8 or 16 float4 per vector, or 0
// for the scalar fallback. The first version loaded one float at a time and re-read the
// query row for every key, so each 4-byte gather pulled a 32-byte sector: the single
// attention layer cost 9.8 ms of a 65 ms step at 6M, 0.1% of the card's throughput. With
// float4 the same work issues a quarter of the instructions over half the sectors, and
// the query and context rows stay in registers because the pointers are __restrict__.
template <int kVec>
__global__ void attention_forward_kernel(float* __restrict__ context,
                                         float* __restrict__ probabilities,
                                         int* __restrict__ positions_scratch,
                                         float* __restrict__ score_scratch,
                                         const float* __restrict__ queries,
                                         const float* __restrict__ keys,
                                         const float* __restrict__ values, int batch,
                                         int sequence, int heads, int kv_heads,
                                         int head_dim, int local_window,
                                         const int* __restrict__ historical_blocks,
                                         int historical_count, int historical_size,
                                         int capacity, const int* __restrict__ lengths) {
    const int total = batch * sequence * heads;
    const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_index >= total) return;
    const int row = query_index / heads;
    const int head = query_index - row * heads;
    const int b = row / sequence;
    const int pos = row - b * sequence;
    if (pos >= lengths[b]) return;

    const int query_width = heads * head_dim;
    const int key_width = kv_heads * head_dim;
    const int kv_head = head / (heads / kv_heads);
    const std::size_t scratch_base = static_cast<std::size_t>(query_index) * capacity;
    int* positions = positions_scratch + scratch_base;
    float* scores = score_scratch + scratch_base;
    const int count = gather_positions(pos, local_window, historical_blocks,
                                       historical_count, historical_size, positions,
                                       capacity);

    const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
    const int query_base = row * query_width + head * head_dim;
    float* probability_row = probabilities + scratch_base;

    float maximum = -FLT_MAX;
    if constexpr (kVec > 0) {
        const float4* query4 = reinterpret_cast<const float4*>(queries + query_base);
        float4 query_register[kVec];
#pragma unroll
        for (int v = 0; v < kVec; ++v) query_register[v] = query4[v];
        for (int i = 0; i < count; ++i) {
            const int key_base =
                (b * sequence + positions[i]) * key_width + kv_head * head_dim;
            const float4* key4 = reinterpret_cast<const float4*>(keys + key_base);
            float4 partial = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                const float4 k = key4[v];
                const float4 q = query_register[v];
                partial.x += q.x * k.x;
                partial.y += q.y * k.y;
                partial.z += q.z * k.z;
                partial.w += q.w * k.w;
            }
            const float score =
                ((partial.x + partial.y) + (partial.z + partial.w)) * scale;
            scores[i] = score;
            maximum = fmaxf(maximum, score);
        }
    } else {
        for (int i = 0; i < count; ++i) {
            const int key_base =
                (b * sequence + positions[i]) * key_width + kv_head * head_dim;
            float score = 0.0F;
            for (int d = 0; d < head_dim; ++d)
                score += queries[query_base + d] * keys[key_base + d];
            scores[i] = score * scale;
            maximum = fmaxf(maximum, scores[i]);
        }
    }
    float denominator = 0.0F;
    for (int i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - maximum);
        denominator += scores[i];
    }
    const float inverse = denominator > 0.0F ? 1.0F / denominator : 0.0F;
    if constexpr (kVec > 0) {
        float4 accumulated[kVec];
#pragma unroll
        for (int v = 0; v < kVec; ++v) accumulated[v] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int i = 0; i < count; ++i) {
            const float probability = scores[i] * inverse;
            probability_row[i] = probability;
            const int value_base =
                (b * sequence + positions[i]) * key_width + kv_head * head_dim;
            const float4* value4 = reinterpret_cast<const float4*>(values + value_base);
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                const float4 x = value4[v];
                accumulated[v].x += probability * x.x;
                accumulated[v].y += probability * x.y;
                accumulated[v].z += probability * x.z;
                accumulated[v].w += probability * x.w;
            }
        }
        float4* destination = reinterpret_cast<float4*>(context + query_base);
#pragma unroll
        for (int v = 0; v < kVec; ++v) destination[v] = accumulated[v];
    } else {
        for (int d = 0; d < head_dim; ++d) context[query_base + d] = 0.0F;
        for (int i = 0; i < count; ++i) {
            const float probability = scores[i] * inverse;
            probability_row[i] = probability;
            const int value_base =
                (b * sequence + positions[i]) * key_width + kv_head * head_dim;
            for (int d = 0; d < head_dim; ++d)
                context[query_base + d] += probability * values[value_base + d];
        }
    }
    for (int i = count; i < capacity; ++i) probability_row[i] = 0.0F;
}

// Attention backward, in three passes with no atomics.
//
// The single-pass version did three atomicAdds per key and per key dimension -- 48M
// contended float atomics per attention layer per step at 6M -- and because one thread owned
// a whole head vector, every 32-float read was issued as 32 separate 4-byte transactions.
// Both costs disappear when the chain is expressed as gathers:
//
//   W[i,j]   = P[i,j] * (dP[i,j] - sum_j P[i,j] dP[i,j]) / sqrt(head_dim)
//   dq[i,d]  = sum_j W[i,j] * k[j,d]
//   dk[j,d]  = sum_i W[i,j] * q[i,d]
//   dv[j,d]  = sum_i P[i,j] * dOut[i,d]
//
// Pass 1 computes W for one (row, head) and writes P and W densely as [b][head][i][j];
// pairs that are masked out stay zero, so the gathers can read them without re-deriving the
// mask. Consecutive threads in the gathers differ in d, so each vector read is one coalesced
// transaction, and no two threads write the same element.
template <int kVec>
__global__ void attention_score_backward_kernel(
    const float* __restrict__ d_context, const float* __restrict__ probabilities,
    int* __restrict__ positions_scratch, float* __restrict__ d_probability_scratch,
    const float* __restrict__ values, float* __restrict__ dense_p,
    float* __restrict__ dense_w, int batch, int sequence, int heads, int kv_heads,
    int head_dim, int local_window, const int* __restrict__ historical_blocks,
    int historical_count, int historical_size, int capacity,
    const int* __restrict__ lengths) {
    const int total = batch * sequence * heads;
    const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_index >= total) return;
    const int row = query_index / heads;
    const int head = query_index - row * heads;
    const int b = row / sequence;
    const int pos = row - b * sequence;
    if (pos >= lengths[b]) return;

    const int query_width = heads * head_dim;
    const int key_width = kv_heads * head_dim;
    const int kv_head = head / (heads / kv_heads);
    const std::size_t scratch_base = static_cast<std::size_t>(query_index) * capacity;
    int* positions = positions_scratch + scratch_base;
    float* d_probability = d_probability_scratch + scratch_base;
    const int count = gather_positions(pos, local_window, historical_blocks,
                                       historical_count, historical_size, positions,
                                       capacity);
    if (count == 0) return;

    const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
    const int query_base = row * query_width + head * head_dim;
    const float* probability_row = probabilities + scratch_base;
    const float* upstream = d_context + query_base;
    const std::size_t dense_row =
        (static_cast<std::size_t>(b) * heads + head) * sequence + pos;

    float dot = 0.0F;
    if constexpr (kVec > 0) {
        const float4* upstream4 = reinterpret_cast<const float4*>(upstream);
        float4 upstream_register[kVec];
#pragma unroll
        for (int v = 0; v < kVec; ++v) upstream_register[v] = upstream4[v];
        for (int i = 0; i < count; ++i) {
            const int value_base =
                (b * sequence + positions[i]) * key_width + kv_head * head_dim;
            const float4* value4 = reinterpret_cast<const float4*>(values + value_base);
            float4 partial = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                const float4 x = value4[v];
                const float4 u = upstream_register[v];
                partial.x += u.x * x.x;
                partial.y += u.y * x.y;
                partial.z += u.z * x.z;
                partial.w += u.w * x.w;
            }
            const float total_probability =
                (partial.x + partial.y) + (partial.z + partial.w);
            d_probability[i] = total_probability;
            dot += probability_row[i] * total_probability;
        }
    } else {
        for (int i = 0; i < count; ++i) {
            const int value_base =
                (b * sequence + positions[i]) * key_width + kv_head * head_dim;
            float total_probability = 0.0F;
            for (int d = 0; d < head_dim; ++d)
                total_probability += upstream[d] * values[value_base + d];
            d_probability[i] = total_probability;
            dot += probability_row[i] * total_probability;
        }
    }
    for (int i = 0; i < count; ++i) {
        const float probability = probability_row[i];
        const float weight = probability * (d_probability[i] - dot) * scale;
        const std::size_t slot = dense_row * sequence + positions[i];
        dense_p[slot] = probability;
        dense_w[slot] = weight;
    }
}

__global__ void attention_query_grad_kernel(
    float* d_queries, const float* keys, const float* dense_w, int* positions_scratch,
    int batch, int sequence, int heads, int kv_heads, int head_dim, int local_window,
    const int* historical_blocks, int historical_count, int historical_size, int capacity,
    const int* lengths) {
    const int total = batch * sequence * heads * head_dim;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int d = index % head_dim;
    const int rest = index / head_dim;  // row * heads + head
    const int head = rest % heads;
    const int row = rest / heads;
    const int b = row / sequence;
    const int pos = row - b * sequence;
    if (pos >= lengths[b]) return;

    const int query_width = heads * head_dim;
    const int key_width = kv_heads * head_dim;
    const int kv_head = head / (heads / kv_heads);
    const std::size_t scratch_base = static_cast<std::size_t>(rest) * capacity;
    int* positions = positions_scratch + scratch_base;
    const int count = gather_positions(pos, local_window, historical_blocks,
                                       historical_count, historical_size, positions,
                                       capacity);
    const std::size_t dense_row =
        (static_cast<std::size_t>(b) * heads + head) * sequence + pos;

    float sum = 0.0F;
    for (int i = 0; i < count; ++i) {
        const int key_base = (b * sequence + positions[i]) * key_width + kv_head * head_dim;
        sum += dense_w[dense_row * sequence + positions[i]] * keys[key_base + d];
    }
    d_queries[row * query_width + head * head_dim + d] += sum;
}

__global__ void attention_key_value_grad_kernel(
    float* d_keys, float* d_values, const float* queries, const float* d_context,
    const float* dense_p, const float* dense_w, int batch, int sequence, int heads,
    int kv_heads, int head_dim, const int* lengths) {
    const int total = batch * sequence * kv_heads * head_dim;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int d = index % head_dim;
    const int rest = index / head_dim;
    const int kv_head = rest % kv_heads;
    const int key_pos = (rest / kv_heads) % sequence;
    const int b = rest / kv_heads / sequence;
    const int length = lengths[b];
    if (key_pos >= length) return;

    const int query_width = heads * head_dim;
    const int key_width = kv_heads * head_dim;
    const int group = heads / kv_heads;
    float d_key = 0.0F;
    float d_value = 0.0F;
    // Causal, so queries before this key cannot attend it; every pair outside the mask is
    // zero in the dense buffers and contributes nothing.
    for (int i = key_pos; i < length; ++i) {
        const int row = b * sequence + i;
        for (int g = 0; g < group; ++g) {
            const int head = kv_head * group + g;
            const std::size_t slot =
                (static_cast<std::size_t>(b) * heads + head) * sequence + i;
            const std::size_t dense = slot * sequence + key_pos;
            const int element = row * query_width + head * head_dim + d;
            d_key += dense_w[dense] * queries[element];
            d_value += dense_p[dense] * d_context[element];
        }
    }
    const std::size_t target =
        (static_cast<std::size_t>(b) * sequence + key_pos) * key_width + kv_head * head_dim;
    d_keys[target + d] += d_key;
    d_values[target + d] += d_value;
}

// DeltaNet. One block per (batch, head) and one thread per state column.
//
// The state columns are independent: every per-position matvec is S^T x, whose output
// element for column dv touches only column dv of the state. So the recurrence needs no
// cross-thread exchange. A single thread per block made every one of those state loads a
// separate memory round trip with no other warps to hide it, which is why this kernel was
// 95% of the step; with one lane per column the same loads coalesce into 128-byte
// transactions.
//
// The head-wide normalisation is recomputed by every lane rather than reduced: all lanes
// read the same address, so each term is one broadcast transaction for the whole warp and
// a reduction tree would cost a barrier per element to save nothing.
template <int kHeadDim>
__global__ void deltanet_forward_kernel(float* out, float* history,
                                        const float* queries, const float* keys,
                                        const float* values, const float* gates,
                                        const float* beta_raw, const float* decay_raw,
                                        int batch, int sequence, int heads,
                                        const int* lengths, bool store_history) {
    constexpr int head_dim = kHeadDim;
    const int b = blockIdx.x / heads;
    const int head = blockIdx.x - b * heads;
    const int length = lengths[b];
    if (length == 0) return;
    const int dv = threadIdx.x;
    constexpr int state_size = head_dim * head_dim;

    extern __shared__ float shared[];
    float* state = shared;
    float* normalized_q = state + state_size;
    float* normalized_k = normalized_q + head_dim;

    for (int i = dv; i < state_size; i += head_dim) state[i] = 0.0F;
    __syncthreads();

    const int width = heads * head_dim;
    for (int pos = 0; pos < length; ++pos) {
        const int row = b * sequence + pos;
        const int base = row * width + head * head_dim;
        const int gate_row = row * heads + head;

        // Head-wide norm, recomputed by every lane. The reads are broadcasts: one
        // transaction per term for the whole warp. Float, not double: the sum is 32 terms
        // and the result only sets a scale.
        float squares_q = 0.0F;
        float squares_k = 0.0F;
        for (int d = 0; d < head_dim; ++d) {
            const float q = queries[base + d];
            const float k = keys[base + d];
            squares_q += q * q;
            squares_k += k * k;
        }
        const float norm_q = sqrtf(squares_q);
        const float norm_k = sqrtf(squares_k);
        const float scale_q = norm_q <= kDeltaEpsilon ? 1.0F / kDeltaEpsilon : 1.0F / norm_q;
        const float scale_k = norm_k <= kDeltaEpsilon ? 1.0F / kDeltaEpsilon : 1.0F / norm_k;
        normalized_q[dv] = queries[base + dv] * scale_q;
        normalized_k[dv] = keys[base + dv] * scale_k;
        __syncthreads();

        const float beta_gate = dsigmoid(beta_raw[gate_row]);
        const float decay_gate = dsigmoid(decay_raw[gate_row]);

        float prediction = 0.0F;
#pragma unroll
        for (int di = 0; di < head_dim; ++di) {
            prediction += normalized_k[di] * state[di * head_dim + dv];
        }
        const float correction = beta_gate * (values[base + dv] - prediction);
        float result = 0.0F;
        // Update and output projection in one pass over the column: the third traversal
        // the obvious version does costs another 32 shared loads per position.
#pragma unroll
        for (int di = 0; di < head_dim; ++di) {
            float& recurrent = state[di * head_dim + dv];
            recurrent = decay_gate * recurrent + normalized_k[di] * correction;
            result += normalized_q[di] * recurrent;
        }
        out[base + dv] = dsilu(gates[base + dv]) * result;
        if (store_history) {
            float* slot = history +
                ((static_cast<std::size_t>(b) * heads + head) * sequence + pos) * state_size;
            // Coalesced copy out of the shared state. The forward keeps the state
            // unpitched (pitch == head_dim), so the element index is the same.
            for (int i = dv; i < state_size; i += blockDim.x) {
                slot[i] = state[i];
            }
        }
        // The next position overwrites the normalised pair; nobody may still be reading it.
        __syncthreads();
    }
}

// Sum across one or two warps without shared memory or __syncthreads. `width` is the
// block size (16 or 32 for the shipped geometries); every lane returns the total.
// This is a portable warp primitive, not a lockstep assumption: it works under
// independent thread scheduling because the mask names the participants.
__device__ float warp_sum(float value, int width) {
    const unsigned mask = width >= 32 ? 0xffffffffu : (1u << width) - 1u;
    for (int offset = width / 2; offset > 0; offset >>= 1)
        value += __shfl_down_sync(mask, value, offset, width);
    return __shfl_sync(mask, value, 0, width);
}

// `kStage` selects whether S_pos is copied into shared memory. Staging needs
// 3 * head_dim * (head_dim + 1) floats of dynamic shared memory, which is 3.8 KiB at
// head_dim 16 and 13.8 KiB at 32 but 52 KiB at 64 -- over Pascal's 48 KiB per-block
// limit, so the 600M geometry reads it from global memory instead.
template <bool kStage, int kHeadDim>
__global__ void deltanet_backward_kernel(
    float* d_queries, float* d_keys, float* d_values, float* d_gates, float* d_beta,
    float* d_decay, const float* d_out, const float* history, const float* queries,
    const float* keys, const float* values, const float* gates, const float* beta_raw,
    const float* decay_raw, int batch, int sequence, int heads, const int* lengths) {
    // head_dim is a template argument, not a parameter: every loop below then has a
    // compile-time trip count, so nvcc fully unrolls it and folds the address arithmetic.
    // With it as a runtime int the same loops ran as a dependent chain of indexed shared
    // loads with loop overhead between them, which is why 6.4 warps per SM were not
    // hiding the latency.
    constexpr int head_dim = kHeadDim;
    const int b = blockIdx.x / heads;
    const int head = blockIdx.x - b * heads;
    const int length = lengths[b];
    if (length == 0) return;
    const int dv = threadIdx.x;
    constexpr int state_size = head_dim * head_dim;
    // Padded row pitch. The state is read two ways: lane dv walks a column, and lane dv
    // reads row dv. With pitch == head_dim the second pattern puts every lane on one bank
    // when head_dim is a multiple of 32, serialising it; the +1 offset makes both
    // conflict free.
    const int pitch = head_dim + 1;

    extern __shared__ float shared[];
    // dS is read two ways at every position: each lane walks its own *column* (the update,
    // the dk projection, the gamma dot) and reads its own *row* (the residual dot). A
    // register array can serve only one orientation, so the column is kept in registers and
    // the matrix is written out once per position for the row read. That costs one shared
    // store per element per position where the fully shared version issued a read and a
    // write for the column and another read for each row.
    float adjoint[kHeadDim];
    float* adjoint_row = shared;                    // the same column, written out
    // Read S_pos directly from history. Only S_prev and dS need shared
    // storage, including on devices with a 48 KiB per-block limit.
    float* previous = adjoint_row + head_dim * pitch;
    // S_pos, staged coalesced. The two products below need it column-wise and row-wise;
    // reading it from global memory row-wise costs one 128-byte line per lane per element
    // -- 2,048 sectors per position per block, 1.0 GiB of traffic per DeltaNet layer at
    // 6M. Staged through shared it is 67 MiB per layer, and the pitched layout keeps both
    // access patterns bank-conflict free.
    float* current_state = previous + head_dim * pitch;
    // When S_pos is not staged, `current_state` is unused and the other scratch vectors
    // start where it would have: the launch reserves only two pitches in that case.
    float* normalized_q = kStage ? current_state + head_dim * pitch : current_state;
    float* normalized_k = normalized_q + head_dim;
    float* residual = normalized_k + head_dim;
    float* dy = residual + head_dim;
    float* dr = dy + head_dim;
    float* d_normalized_q = dr + head_dim;
    float* d_normalized_k = d_normalized_q + head_dim;
    // Per-lane partials of the two gate scalars, reduced in place by the tree below.
    float* gate_beta = d_normalized_k + head_dim;
    float* gate_gamma = gate_beta + head_dim;

    for (int di = 0; di < head_dim; ++di) adjoint[di] = 0.0F;
    __syncthreads();

    const int width = heads * head_dim;
    for (int pos = length - 1; pos >= 0; --pos) {
        const int row = b * sequence + pos;
        const int base = row * width + head * head_dim;
        const int gate_row = row * heads + head;
        const float beta_gate = dsigmoid(beta_raw[gate_row]);
        const float decay_gate = dsigmoid(decay_raw[gate_row]);

        const std::size_t block_base =
            (static_cast<std::size_t>(b) * heads + head) * sequence;
        const bool has_previous = pos > 0;
        const float* current = history + (block_base + pos) * state_size;

        float squares_q = 0.0F;
        float squares_k = 0.0F;
        for (int d = 0; d < head_dim; ++d) {
            const float q = queries[base + d];
            const float k = keys[base + d];
            squares_q += q * q;
            squares_k += k * k;
        }
        const float norm_q = sqrtf(squares_q);
        const float norm_k = sqrtf(squares_k);
        const float scale_q = norm_q <= kDeltaEpsilon ? 1.0F / kDeltaEpsilon : 1.0F / norm_q;
        const float scale_k = norm_k <= kDeltaEpsilon ? 1.0F / kDeltaEpsilon : 1.0F / norm_k;
        normalized_q[dv] = queries[base + dv] * scale_q;
        normalized_k[dv] = keys[base + dv] * scale_k;

        // Stage S_{pos-1} for both column and row products.
        if (has_previous) {
            const float* previous_global = history + (block_base + pos - 1) * state_size;
#pragma unroll
            for (int di = 0; di < head_dim; ++di) {
                previous[di * pitch + dv] = previous_global[di * head_dim + dv];
            }
        }
        // Same for S_pos, as a linear copy: consecutive lanes take consecutive words, so a
        // warp fetches one full 128-byte line per instruction instead of one sector per
        // line.
        if constexpr (kStage) {
#pragma unroll
            for (int i = dv; i < state_size; i += static_cast<int>(blockDim.x)) {
                const int di = i / head_dim;
                current_state[di * pitch + (i - di * head_dim)] = current[i];
            }
        }
        __syncthreads();

        float prediction = 0.0F;
        if (has_previous) {
#pragma unroll
            for (int di = 0; di < head_dim; ++di) {
                prediction += normalized_k[di] * previous[di * pitch + dv];
            }
        }
        residual[dv] = values[base + dv] - prediction;

        float result = 0.0F;
#pragma unroll
        for (int di = 0; di < head_dim; ++di) {
            result += normalized_q[di] *
                      (kStage ? current_state[di * pitch + dv] : current[di * head_dim + dv]);
        }
        const float upstream = d_out[base + dv];
        const float gate_value = gates[base + dv];
        const float gate_probability = dsigmoid(gate_value);
        dy[dv] = upstream * dsilu(gate_value);
        d_gates[base + dv] += upstream * result *
                              (gate_probability +
                               gate_value * gate_probability * (1.0F - gate_probability));

        float total = 0.0F;
        // Adjoint update and the dk projection share one traversal of the column.
#pragma unroll
        for (int di = 0; di < head_dim; ++di) {
            adjoint[di] += normalized_q[di] * dy[dv];
            total += adjoint[di] * normalized_k[di];
        }
        dr[dv] = beta_gate * total;
        // The row read below is the one use that needs the matrix across lanes.
#pragma unroll
        for (int di = 0; di < head_dim; ++di) adjoint_row[di * pitch + dv] = adjoint[di];
        __syncthreads();

        // Row-wise gradients. Lane dv owns row dv for the two vector products, and holds
        // exactly one column of each matrix, so the two scalars that used to be a
        // head_dim^2 serial loop on lane 0 are one lane-local partial and a block
        // reduction:
        //
        //   d_beta  = sum_{di,d} dS[di,d] k[di] r[d] = sum_d r[d] (sum_di dS[di,d] k[di])
        //           = sum_d r[d] * total[d], and `total` is that inner sum, already
        //             computed for dr.
        //   d_gamma = sum_{di,d} dS[di,d] S_prev[di,d] = sum_d (column d dot product).
        //
        // The old shape issued 2 * head_dim^2 double FMAs predicated off in every lane
        // but one, per position. At head_dim 32 that is 2048 serial iterations against
        // 33 parallel ones.
        const float beta_partial = residual[dv] * total;
        float gamma_partial = 0.0F;
        if (has_previous) {
            for (int di = 0; di < head_dim; ++di) {
                gamma_partial += adjoint[di] * previous[di * pitch + dv];
            }
        }
        {
            float sum_q = 0.0F;
            float sum_residual = 0.0F;
            for (int d = 0; d < head_dim; ++d) {
                sum_q += (kStage ? current_state[dv * pitch + d] : current[dv * head_dim + d]) *
                         dy[d];
                sum_residual += adjoint_row[dv * pitch + d] * residual[d];
            }
            float sum_k = sum_residual * beta_gate;
            if (has_previous) {
                for (int d = 0; d < head_dim; ++d) {
                    sum_k -= previous[dv * pitch + d] * dr[d];
                }
            }
            d_normalized_q[dv] = sum_q;
            d_normalized_k[dv] = sum_k;
        }

        // Reduce both partials. A single warp (head_dim 16 or 32) uses shuffles: five
        // shared-memory round trips and five barriers per position disappear. head_dim 64
        // spans two warps, so it keeps the doubling tree.
        float gate_beta_total = beta_partial;
        float gate_gamma_total = gamma_partial;
        if (blockDim.x <= 32) {
            const unsigned mask = 0xffffffffu;
            __syncwarp(mask);
            gate_beta_total = warp_sum(beta_partial, static_cast<int>(blockDim.x));
            gate_gamma_total = warp_sum(gamma_partial, static_cast<int>(blockDim.x));
        } else {
            gate_beta[dv] = beta_partial;
            gate_gamma[dv] = gamma_partial;
            for (int stride = 1; stride < head_dim; stride <<= 1) {
                __syncthreads();
                if ((dv & (2 * stride - 1)) == 0 && dv + stride < head_dim) {
                    gate_beta[dv] += gate_beta[dv + stride];
                    gate_gamma[dv] += gate_gamma[dv + stride];
                }
            }
            // Publishes the two scalars and d_normalized_q/k with one barrier.
            __syncthreads();
            gate_beta_total = gate_beta[0];
            gate_gamma_total = gate_gamma[0];
        }

        if (dv == 0) {
            d_beta[gate_row] += gate_beta_total * beta_gate * (1.0F - beta_gate);
            if (has_previous) {
                d_decay[gate_row] +=
                    gate_gamma_total * decay_gate * (1.0F - decay_gate);
            }
        }

        // These two dots are the same value in every lane, so the accumulation is float:
        // a double accumulator on Pascal runs at 1/32 rate and this chain is on the
        // critical path of every position.
        float dot_q = 0.0F;
        float dot_k = 0.0F;
        for (int d = 0; d < head_dim; ++d) {
            dot_q += d_normalized_q[d] * queries[base + d];
            dot_k += d_normalized_k[d] * keys[base + d];
        }
        if (norm_q <= kDeltaEpsilon) {
            d_queries[base + dv] += d_normalized_q[dv] * (1.0F / kDeltaEpsilon);
        } else {
            const float projection = dot_q / (norm_q * norm_q);
            d_queries[base + dv] +=
                (d_normalized_q[dv] - queries[base + dv] * projection) * (1.0F / norm_q);
        }
        if (norm_k <= kDeltaEpsilon) {
            d_keys[base + dv] += d_normalized_k[dv] * (1.0F / kDeltaEpsilon);
        } else {
            const float projection = dot_k / (norm_k * norm_k);
            d_keys[base + dv] +=
                (d_normalized_k[dv] - keys[base + dv] * projection) * (1.0F / norm_k);
        }
        d_values[base + dv] += dr[dv];

#pragma unroll
        for (int di = 0; di < head_dim; ++di) {
            adjoint[di] = decay_gate * adjoint[di] - normalized_k[di] * dr[dv];
        }
        __syncthreads();
    }
}
__global__ void controller_forward_kernel(float* out, float* scores,
                                          const float* normalized, const float* scorer,
                                          const float* slopes, const float* base,
                                          int layer, int rows, int hidden) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float scale = 1.0F / sqrtf(static_cast<float>(hidden));
    float score = 0.0F;
    for (int d = 0; d < hidden; ++d) score += normalized[row * hidden + d] * scorer[d];
    score *= scale;
    scores[row] = score;
    for (int component = 0; component < 3; ++component) {
        out[row * 3 + component] =
            dsigmoid(slopes[component] * score + base[layer * 3 + component]);
    }
}

__global__ void controller_backward_kernel(float* d_normalized, float* d_scorer,
                                           float* d_slopes, float* d_base,
                                           const float* grad, const float* scores,
                                           const float* slopes, const float* base,
                                           const float* scorer, const float* normalized,
                                           int layer, int rows, int hidden) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float scale = 1.0F / sqrtf(static_cast<float>(hidden));
    const float score = scores[row];
    float d_score = 0.0F;
    for (int component = 0; component < 3; ++component) {
        const float gate = dsigmoid(slopes[component] * score + base[layer * 3 + component]);
        const float d_pre = grad[row * 3 + component] * gate * (1.0F - gate);
        d_score += d_pre * slopes[component];
        atomicAdd(&d_slopes[component], d_pre * score);
        atomicAdd(&d_base[layer * 3 + component], d_pre);
    }
    const float weighted = d_score * scale;
    for (int d = 0; d < hidden; ++d) {
        atomicAdd(&d_normalized[row * hidden + d], weighted * scorer[d]);
        atomicAdd(&d_scorer[d], weighted * normalized[row * hidden + d]);
    }
}

__global__ void residual_mix_forward_kernel(float* out, const float* base,
                                            const float* a, const float* b,
                                            const float* gates, int rows, int width,
                                            int component_a, int component_b) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += stride) {
        const int row = index / width;
        out[index] = base[index] + gates[row * 3 + component_a] * a[index] +
                     gates[row * 3 + component_b] * b[index];
    }
}

__global__ void residual_mix_single_forward_kernel(float* out, const float* base,
                                                   const float* a, const float* gates,
                                                   int rows, int width, int component) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += stride) {
        const int row = index / width;
        out[index] = base[index] + gates[row * 3 + component] * a[index];
    }
}

__global__ void residual_mix_backward_kernel(float* d_base, float* d_a, float* d_b,
                                             float* d_gates, const float* grad,
                                             const float* a, const float* b,
                                             const float* gates, int rows, int width,
                                             int component_a, int component_b) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += stride) {
        const int row = index / width;
        const float upstream = grad[index];
        d_base[index] += upstream;
        d_a[index] += gates[row * 3 + component_a] * upstream;
        d_b[index] += gates[row * 3 + component_b] * upstream;
        atomicAdd(&d_gates[row * 3 + component_a], upstream * a[index]);
        atomicAdd(&d_gates[row * 3 + component_b], upstream * b[index]);
    }
}

__global__ void residual_mix_single_backward_kernel(float* d_base, float* d_a,
                                                    float* d_gates, const float* grad,
                                                    const float* a, const float* gates,
                                                    int rows, int width, int component) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < rows * width;
         index += stride) {
        const int row = index / width;
        const float upstream = grad[index];
        d_base[index] += upstream;
        d_a[index] += gates[row * 3 + component] * upstream;
        atomicAdd(&d_gates[row * 3 + component], upstream * a[index]);
    }
}

// float4 body plus a scalar tail. The double-precision divide and sqrt in the obvious
// version cost 32 FP32-issue slots each on GP104, which is most of the 1.7 ms this took
// for 6M parameters; AdamW in fp32 with precomputed 1/bias is the same optimizer and a
// memory-bound kernel.
__global__ void adamw_kernel(float* value, float* first, float* second, const float* grad,
                             std::size_t count, float learning_rate, float beta1,
                             float beta2, float epsilon, float weight_decay,
                             float inverse_bias1, float inverse_bias2) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto update = [&](std::size_t i) {
        const float g = grad[i];
        const float m = beta1 * first[i] + (1.0F - beta1) * g;
        const float v = beta2 * second[i] + (1.0F - beta2) * g * g;
        first[i] = m;
        second[i] = v;
        const float step = m * inverse_bias1 / (sqrtf(v * inverse_bias2) + epsilon);
        value[i] -= learning_rate * (step + weight_decay * value[i]);
    };
    const std::size_t vectors = count / 4;
    const float4* grad4 = reinterpret_cast<const float4*>(grad);
    float4* value4 = reinterpret_cast<float4*>(value);
    float4* first4 = reinterpret_cast<float4*>(first);
    float4* second4 = reinterpret_cast<float4*>(second);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vectors; i += stride) {
        const float4 g = grad4[i];
        float4 m = first4[i];
        float4 v = second4[i];
        float4 w = value4[i];
        const auto one = [&](float gi, float& mi, float& vi, float& wi) {
            const float nm = beta1 * mi + (1.0F - beta1) * gi;
            const float nv = beta2 * vi + (1.0F - beta2) * gi * gi;
            wi -= learning_rate *
                  (nm * inverse_bias1 / (sqrtf(nv * inverse_bias2) + epsilon) +
                   weight_decay * wi);
            mi = nm;
            vi = nv;
        };
        one(g.x, m.x, v.x, w.x);
        one(g.y, m.y, v.y, w.y);
        one(g.z, m.z, v.z, w.z);
        one(g.w, m.w, v.w, w.w);
        first4[i] = m;
        second4[i] = v;
        value4[i] = w;
    }
    for (std::size_t i = vectors * 4 + static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
         i < count; i += stride) {
        update(i);
    }
}

struct GradDesc {
    const float* data;
    std::size_t count;
};

// One launch for every gradient. The earlier shape issued a kernel per tensor and
// each *thread* atomicAdd'ed its partial into one double, so the atomics serialised:
// 3.0 ms of a 76 ms step at 6M. Blocks now reduce in shared memory and add once, and
// grid.y names the tensor.
__global__ void grad_stats_all_kernel(const GradDesc* entries, double* sum, int* nonfinite) {
    const GradDesc entry = entries[blockIdx.y];
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::size_t start =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    // Accumulate in float per thread: the double version ran at 1/32 issue rate on GP104.
    // The block total is widened to double before the atomic.
    float local = 0.0F;
    int bad = 0;
    const std::size_t vectors = entry.count / 4;
    const float4* data4 = reinterpret_cast<const float4*>(entry.data);
    for (std::size_t i = start; i < vectors; i += stride) {
        const float4 v = data4[i];
        const bool finite_value = v.x >= -FLT_MAX && v.x <= FLT_MAX &&
                                  v.y >= -FLT_MAX && v.y <= FLT_MAX &&
                                  v.z >= -FLT_MAX && v.z <= FLT_MAX &&
                                  v.w >= -FLT_MAX && v.w <= FLT_MAX;
        if (!finite_value) {
            bad = 1;
        } else {
            local += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    for (std::size_t i = vectors * 4 + start; i < entry.count; i += stride) {
        const float value = entry.data[i];
        if (!(value >= -FLT_MAX && value <= FLT_MAX)) bad = 1;
        else local += value * value;
    }
    const int any_bad = __syncthreads_or(bad);
    __shared__ float block_total[kThreads];
    block_total[threadIdx.x] = local;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step)
            block_total[threadIdx.x] += block_total[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (block_total[0] != 0.0F) atomicAdd(sum, static_cast<double>(block_total[0]));
        if (any_bad != 0) atomicExch(nonfinite, 1);
    }
}

struct TrainParam {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t count = 0;
    float* value = nullptr;
    float* grad = nullptr;
    float* first = nullptr;
    float* second = nullptr;
    float* host_weight = nullptr;
    Moment moments[2];
    bool owned = false;
};

struct Saved {
    float* hidden = nullptr;
    float* normed = nullptr;
    float* rstd1 = nullptr;
    float* gates = nullptr;
    float* scores = nullptr;
    float* qp = nullptr;
    float* kp = nullptr;
    float* vp = nullptr;
    float* zp = nullptr;
    float* betap = nullptr;
    float* decayp = nullptr;
    float* cq = nullptr;
    float* ck = nullptr;
    float* cv = nullptr;
    float* history = nullptr;
    float* rq = nullptr;
    float* rk = nullptr;
    float* probabilities = nullptr;
    float* mixed_input = nullptr;
    float* mixed = nullptr;
    float* updated = nullptr;
    float* ffn_input = nullptr;
    float* rstd2 = nullptr;
    float* fgate = nullptr;
    float* fup = nullptr;
    float* activated = nullptr;
    float* product = nullptr;
    float* ffn_out = nullptr;
    float* gates2 = nullptr;
    float* scores2 = nullptr;
};

struct Backward {
    float* d_updated = nullptr;
    float* d_mixed = nullptr;
    float* d_ffn_input = nullptr;
    float* d_fgate = nullptr;
    float* d_fup = nullptr;
    float* d_product = nullptr;
    float* d_activated = nullptr;
    float* d_ffnout = nullptr;
    float* d_gates = nullptr;
    float* d_gates2 = nullptr;
    float* d_normed = nullptr;
    float* d_qp = nullptr;
    float* d_kp = nullptr;
    float* d_vp = nullptr;
    float* d_zp = nullptr;
    float* d_betap = nullptr;
    float* d_decayp = nullptr;
    float* d_cq = nullptr;
    float* d_ck = nullptr;
    float* d_cv = nullptr;
    float* d_rq = nullptr;
    float* d_rk = nullptr;
    float* d_mixed_input = nullptr;
    float* d_next = nullptr;
};

}  // namespace

namespace {
struct Replica {
    Resources device;
    const Plan& plan;
    std::size_t rank;
    std::vector<Replica*> team;
    std::vector<std::vector<std::size_t>> layer_indices;
    std::vector<float*> checkpoints;
    std::vector<float*> host_saved;
    char* staging = nullptr;
    float* moment_stage = nullptr;
    std::size_t layer_base = 0, peak = 0;
    void prefetch(std::size_t layer);
    void activate(std::size_t layer, bool reverse);
    void finish(std::size_t layer);
    float* layer_forward(std::size_t layer, float* dh, bool save_history);
    void checkpoint(std::size_t layer, float* dh, bool save);
    float inv_count = 0;
    CudaTrainConfig cfg;
    model::ChimeraConfig mc;
    std::size_t batch = 0;
    std::size_t sequence = 0;
    std::size_t rows = 0;
    std::size_t layers = 0;
    std::size_t width = 0;
    std::size_t hidden = 0;
    std::size_t vocab = 0;
    std::size_t ffn = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t delta_heads = 0;
    std::size_t factor = 0;
    std::size_t attn_capacity = 0;
    std::size_t total_parameters = 0;

    std::vector<TrainParam> params;
    std::unordered_map<std::string, std::size_t> index;

    char* arena = nullptr;
    std::size_t arena_bytes = 0;
    std::size_t arena_used = 0;

    std::uint32_t* ids = nullptr;
    long long* targets = nullptr;
    int* lengths = nullptr;
    int* bigram_rows = nullptr;
    int* trigram_rows = nullptr;
    int* historical_blocks = nullptr;
    int historical_count = 0;
    int* attn_positions = nullptr;
    float* attn_scratch = nullptr;
    float* attn_dense_p = nullptr;
    float* attn_dense_w = nullptr;

    float* loss = nullptr;
    double* norm_sum = nullptr;
    int* nonfinite = nullptr;

    std::vector<Saved> saved;
    float* d_logits = nullptr;
    float* logits = nullptr;
    float* final_hidden = nullptr;
    float* final_norm = nullptr;
    float* rstd_final = nullptr;
    float* hidden_last = nullptr;
    float* features = nullptr;
    float* memory = nullptr;

    std::vector<Backward> work;

    // Backward scratch lives past every activation and is allocated exactly once, so
    // the arena layout is identical on every step. Allocating it lazily inside
    // backward() would place it over the previous step's region as soon as a step
    // allocates a different number of activations.
    bool buffers_ready = false;
    float* d_tail_hidden = nullptr;
    float* d_tail_final = nullptr;
    float* d_tail_memory = nullptr;
    float* d_features = nullptr;
    float2* rope_table = nullptr;
    GradDesc* grad_descs = nullptr;
    int grad_desc_count = 0;
    float* flat_grad = nullptr;   // replicate: all gradients, contiguous
    float* flat_value = nullptr;  // replicate: all weights, contiguous

    // Section timing. start_marks() stamps the clock; mark(slot) synchronises and adds
    // the elapsed interval to `slot`. All no-ops unless profile_sections is set.
    CudaProfile section;
    std::chrono::steady_clock::time_point last_mark{};
    void start_marks();
    void mark(double& slot);
    double lap(std::chrono::steady_clock::time_point& since);

    Replica(const CudaTrainConfig& config, std::size_t r, const Plan& layout,
            const TrainableChimera& host);

    float* alloc(std::size_t count);
    float* alloc0(std::size_t count);
    void zero(float* data, std::size_t count);
    void upload(const void* source, void* destination, std::size_t bytes);
    void download(void* destination, const void* source, std::size_t bytes);
    TrainParam& param(const std::string& name);
    const TrainParam& param(const std::string& name) const;

    void ensure_backward_buffers();
    void forward(const std::vector<std::uint32_t>& flat_ids,
                 const std::vector<std::int64_t>& flat_targets, std::int64_t ignore,
                 const std::vector<int>& host_lengths);
    void backward();

    double gradient_norm(bool* finite);
    void update(float learning_rate, double bias1, double bias2);
    void clear_gradients();

};

namespace {

std::string shape_string(const std::vector<std::size_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) text += ", ";
        text += std::to_string(shape[i]);
    }
    text += "]";
    return text;
}

}  // namespace

Replica::Replica(const CudaTrainConfig& config, std::size_t r, const Plan& layout,
                 const TrainableChimera& host)
    : device(config.devices[r]), plan(layout), rank(r), cfg(config), mc(config.model) {
    device.init();
    cfg.batch = layout.micro;
    cfg.arena_bytes = plan.budgets[rank].arena;

    if (cfg.batch == 0 || cfg.sequence == 0) {
        throw std::invalid_argument("CUDA training batch and sequence must be positive");
    }
    if (mc.hidden_size == 0 || mc.vocab_size == 0 || mc.ffn_intermediate_size == 0 ||
        mc.layer_pattern.empty()) {
        throw std::invalid_argument("CUDA training needs a populated model configuration");
    }
    if (mc.kv_heads == 0 || mc.attention_heads % mc.kv_heads != 0 ||
        mc.attention_heads < mc.kv_heads) {
        throw std::invalid_argument("attention_heads must be a positive multiple of kv_heads");
    }
    if (mc.delta_heads * mc.head_dim != mc.hidden_size ||
        mc.attention_heads * mc.head_dim != mc.hidden_size) {
        throw std::invalid_argument(
            "CUDA training needs delta_heads * head_dim == attention_heads * head_dim == "
            "hidden_size");
    }
    if (mc.head_dim > 64) {
        throw std::invalid_argument(
            "CUDA DeltaNet keeps per-row vectors in fixed 64-wide arrays; head_dim above 64 "
            "is not supported");
    }
    // The DeltaNet kernels are compiled once per head width so their inner loops unroll.
    // The shipped geometries are 16 (1M), 32 (6M) and 64 (600M).
    if (mc.head_dim != 16 && mc.head_dim != 32 && mc.head_dim != 64) {
        throw std::invalid_argument("CUDA DeltaNet supports head_dim 16, 32 or 64, got " +
                                    std::to_string(mc.head_dim));
    }
    if (mc.delta_kernel_size < 1 || mc.delta_kernel_size > kMaxConvTaps) {
        throw std::invalid_argument("CUDA convolution backward supports 1.." +
                                    std::to_string(kMaxConvTaps) + " taps");
    }
    batch = cfg.batch;
    sequence = cfg.sequence;
    rows = batch * sequence;
    layers = mc.layer_pattern.size();
    width = mc.hidden_size;
    hidden = mc.hidden_size;
    vocab = mc.vocab_size;
    ffn = mc.ffn_intermediate_size;
    heads = mc.attention_heads;
    kv_heads = mc.kv_heads;
    head_dim = mc.head_dim;
    delta_heads = mc.delta_heads;
    factor = mc.engram_factor_size;
    historical_count = static_cast<int>(mc.historical_attention_blocks.size());

    const std::size_t per_position = mc.local_attention_window +
                                     mc.historical_attention_blocks.size() *
                                         mc.historical_block_size;
    attn_capacity = std::min<std::size_t>(sequence, per_position);
    if (attn_capacity == 0) attn_capacity = 1;
    if (attn_capacity > static_cast<std::size_t>(kMaxAttentionPositions)) {
        throw std::invalid_argument("CUDA training supports at most " +
                                    std::to_string(kMaxAttentionPositions) +
                                    " attention positions per query");
    }

    // Same initialisation as the CPU model, so --check starts from identical weights.
    {
        layer_indices.resize(layers);
        if (plan.budgets[rank].staging)
            check(device.allocate(reinterpret_cast<void**>(&staging), plan.budgets[rank].staging),
                  "prefetch slots");
        if (cfg.offload_optimizer) moment_stage = device.pin(2 * chunk * sizeof(float));
        params.reserve(host.parameters().size());
        for (const auto& parameter : host.parameters()) {
            TrainParam entry;
            entry.name = parameter->name;
            entry.shape = parameter->value.shape();
            entry.count = 1;
            for (const auto dim : entry.shape) entry.count *= dim;
            if (entry.count == 0) {
                throw std::runtime_error("parameter " + entry.name + " has no elements");
            }
            const auto& t = plan.tensors[params.size()];
            entry.owned = t.owner == rank;
            const auto bytes = entry.count * sizeof(float);
            const auto allocate = [&](float*& pointer) {
                check(device.allocate(reinterpret_cast<void**>(&pointer), bytes), "parameter buffer");
                check(cudaMemset(pointer, 0, bytes), "initialize buffer");
            };
            if (t.layer < layers) layer_indices[t.layer].push_back(params.size());
            // Shared tensors are resident everywhere. In replicate mode so is every
            // layer tensor; otherwise only the owner keeps a device copy.
            if (t.layer == layers || cfg.replicate || (entry.owned && !cfg.offload_weights)) {
                allocate(entry.value);
                upload(parameter->value.data().data(), entry.value, bytes);
            } else if (entry.owned) {
                entry.host_weight = device.pin(bytes);
                std::memcpy(entry.host_weight, parameter->value.data().data(), bytes);
            }
            allocate(entry.grad);
            if (entry.owned) {
                if (cfg.offload_optimizer) {
                    for (auto& m : entry.moments) m.resize(entry.count, cfg.compress_moments);
                } else {
                    allocate(entry.first);
                    allocate(entry.second);
                }
            }
            index.emplace(entry.name, params.size());
            total_parameters += entry.count;
            params.push_back(std::move(entry));
        }
    }

    checkpoints.resize(layers);
    host_saved.resize(layers);
    {
        std::vector<GradDesc> descriptors;
        descriptors.reserve(params.size());
        for (const auto& entry : params)
            if (entry.owned) descriptors.push_back({entry.grad, entry.count});
        grad_desc_count = static_cast<int>(descriptors.size());
        if (grad_desc_count > 0) {
            const auto bytes = descriptors.size() * sizeof(GradDesc);
            check(device.allocate(reinterpret_cast<void**>(&grad_descs), bytes),
                  "malloc gradient descriptors");
            upload(descriptors.data(), grad_descs, bytes);
        }
    }
    if (cfg.replicate) {
        const auto flat_bytes = total_parameters * sizeof(float);
        check(device.allocate(reinterpret_cast<void**>(&flat_grad), flat_bytes),
              "malloc flat gradients");
        check(device.allocate(reinterpret_cast<void**>(&flat_value), flat_bytes),
              "malloc flat values");
    }
    if (plan.policy == ActivationPolicy::Host)
        for (std::size_t i = 0; i < layers; ++i)
            host_saved[i] = device.pin(plan.layer_bytes[i]);
    check(device.allocate(reinterpret_cast<void**>(&arena), cfg.arena_bytes), "malloc arena");
    arena_bytes = cfg.arena_bytes;

    const std::size_t id_bytes = rows * sizeof(std::uint32_t);
    const std::size_t target_bytes = rows * sizeof(long long);
    const std::size_t length_bytes = batch * sizeof(int);
    check(device.allocate(reinterpret_cast<void**>(&ids), id_bytes), "malloc ids");
    check(device.allocate(reinterpret_cast<void**>(&targets), target_bytes), "malloc targets");
    check(device.allocate(reinterpret_cast<void**>(&lengths), length_bytes), "malloc lengths");
    check(device.allocate(reinterpret_cast<void**>(&bigram_rows), rows * sizeof(int)),
          "malloc bigram rows");
    check(device.allocate(reinterpret_cast<void**>(&trigram_rows), rows * sizeof(int)),
          "malloc trigram rows");
    check(device.allocate(reinterpret_cast<void**>(&loss), sizeof(float)), "malloc loss");
    check(device.allocate(reinterpret_cast<void**>(&norm_sum), sizeof(double)), "malloc norm");
    check(device.allocate(reinterpret_cast<void**>(&nonfinite), sizeof(int)), "malloc flag");
    {
        const int pairs = head_dim / 2;
        const std::size_t entries = static_cast<std::size_t>(sequence) * pairs;
        check(device.allocate(reinterpret_cast<void**>(&rope_table), entries * sizeof(float2)),
              "malloc rope table");
        rope_table_kernel<<<blocks_for(entries), kThreads>>>(rope_table, static_cast<int>(sequence),
                                                             static_cast<int>(head_dim),
                                                             mc.rope_theta);
        check(cudaGetLastError(), "rope table launch");
    }
    if (historical_count > 0) {
        std::vector<int> host_blocks;
        for (auto block : mc.historical_attention_blocks) {
            if (block > std::numeric_limits<int>::max() / mc.historical_block_size)
                throw std::invalid_argument("attention block exceeds CUDA index range");
            host_blocks.push_back(static_cast<int>(block));
        }
        check(device.allocate(reinterpret_cast<void**>(&historical_blocks),
                         host_blocks.size() * sizeof(int)),
              "malloc historical blocks");
        upload(host_blocks.data(), historical_blocks, host_blocks.size() * sizeof(int));
    }

    bool has_attention = false;
    for (const auto layer : mc.layer_pattern) {
        if (layer == model::LayerType::GqaSparseAttention) has_attention = true;
    }
    if (has_attention) {
        const std::size_t slots = rows * heads * attn_capacity;
        check(device.allocate(reinterpret_cast<void**>(&attn_positions), slots * sizeof(int)),
              "malloc attention positions");
        check(device.allocate(reinterpret_cast<void**>(&attn_scratch), slots * sizeof(float)),
              "malloc attention scratch");
        // Dense [b][head][i][j] pairs. These are what let the query and key/value gradient
        // passes be gathers instead of atomics.
        const std::size_t dense = rows * heads * sequence;
        check(device.allocate(reinterpret_cast<void**>(&attn_dense_p), dense * sizeof(float)),
              "malloc attention probabilities");
        check(device.allocate(reinterpret_cast<void**>(&attn_dense_w), dense * sizeof(float)),
              "malloc attention weights");
    }

    saved.resize(layers);
    work.resize(layers);
}


float* Replica::alloc(std::size_t count) {
    if (count == 0) return reinterpret_cast<float*>(arena + arena_used);
    std::size_t bytes = count * sizeof(float);
    bytes = (bytes + 255) & ~static_cast<std::size_t>(255);
    if (arena_used + bytes > arena_bytes) {
        // Report the size that would actually fit, rounded up to whole MiB: the next
        // question is always "how much do I pass to --arena-mb".
        const std::size_t needed = arena_used + bytes;
        const std::size_t suggested = ((needed + (1u << 20) - 1) >> 20) << 20;
        throw std::runtime_error(
            "CUDA training arena exhausted: this shape needs " +
            std::to_string(needed >> 20) + " MiB, the arena is " +
            std::to_string(arena_bytes >> 20) + " MiB; rerun with --arena-mb " +
            std::to_string(suggested >> 20));
    }
    auto* pointer = reinterpret_cast<float*>(arena + arena_used);
    arena_used += bytes;
    peak = std::max(peak, arena_used);
    return pointer;
}

float* Replica::alloc0(std::size_t count) {
    float* pointer = alloc(count);
    zero(pointer, count);
    return pointer;
}

void Replica::zero(float* data, std::size_t count) {
    if (count == 0) return;
    zero_kernel<<<blocks_for(count), kThreads>>>(data, count);
}

void Replica::upload(const void* source, void* destination, std::size_t bytes) {
    check(cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice), "upload");
}

void Replica::download(void* destination, const void* source, std::size_t bytes) {
    check(cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost), "download");
}

TrainParam& Replica::param(const std::string& name) {
    const auto entry = index.find(name);
    if (entry == index.end()) throw std::out_of_range("no CUDA parameter named " + name);
    return params[entry->second];
}

const TrainParam& Replica::param(const std::string& name) const {
    const auto entry = index.find(name);
    if (entry == index.end()) throw std::out_of_range("no CUDA parameter named " + name);
    return params[entry->second];
}

void Replica::start_marks() {
    if (!cfg.profile_sections) return;
    check(cudaDeviceSynchronize(), "profile sync");
    last_mark = std::chrono::steady_clock::now();
}

void Replica::mark(double& slot) {
    if (!cfg.profile_sections) return;
    check(cudaDeviceSynchronize(), "profile sync");
    const auto now = std::chrono::steady_clock::now();
    slot += std::chrono::duration<double>(now - last_mark).count();
    last_mark = now;
}

// Like mark(), but advances only the caller's own timestamp. Used for nested
// layer sections so the enclosing full-layer slot still measures the whole layer.
double Replica::lap(std::chrono::steady_clock::time_point& since) {
    if (!cfg.profile_sections) return 0.0;
    check(cudaDeviceSynchronize(), "profile sync");
    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - since).count();
    since = now;
    return elapsed;
}

void Replica::ensure_backward_buffers() {
    if (buffers_ready) return;
    d_tail_hidden = alloc(rows * hidden);
    d_tail_final = alloc(rows * hidden);
    d_tail_memory = alloc(rows * hidden);
    d_features = alloc(rows * factor);
    // Layer gradients die before the next layer starts. d_next is the
    // exception and alternates with d_tail_hidden in backward().
    const auto base = arena_used;
    for (std::size_t layer_index = 0; layer_index < layers; ++layer_index) {
        arena_used = base;
        Backward& g = work[layer_index];
        const bool deltanet = mc.layer_pattern[layer_index] == model::LayerType::DeltaNet;
        g.d_updated = alloc(rows * hidden);
        g.d_mixed = alloc(rows * hidden);
        g.d_ffn_input = alloc(rows * hidden);
        g.d_ffnout = alloc(rows * hidden);
        g.d_normed = alloc(rows * hidden);
        g.d_next = alloc(rows * hidden);
        g.d_fgate = alloc(rows * ffn);
        g.d_fup = alloc(rows * ffn);
        g.d_product = alloc(rows * ffn);
        g.d_activated = alloc(rows * ffn);
        g.d_gates = alloc(rows * 3);
        g.d_gates2 = alloc(rows * 3);
        if (deltanet) {
            const std::size_t dwidth = delta_heads * head_dim;
            g.d_qp = alloc(rows * dwidth);
            g.d_kp = alloc(rows * dwidth);
            g.d_vp = alloc(rows * dwidth);
            g.d_zp = alloc(rows * dwidth);
            g.d_betap = alloc(rows * delta_heads);
            g.d_decayp = alloc(rows * delta_heads);
            g.d_cq = alloc(rows * dwidth);
            g.d_ck = alloc(rows * dwidth);
            g.d_cv = alloc(rows * dwidth);
            g.d_mixed_input = alloc(rows * dwidth);
        } else {
            const std::size_t qwidth = heads * head_dim;
            const std::size_t kwidth = kv_heads * head_dim;
            g.d_qp = alloc(rows * qwidth);
            g.d_kp = alloc(rows * kwidth);
            g.d_vp = alloc(rows * kwidth);
            g.d_rq = alloc(rows * qwidth);
            g.d_rk = alloc(rows * kwidth);
            g.d_mixed_input = alloc(rows * qwidth);
        }
    }
    buffers_ready = true;
}

// Two slots are enough because layers execute in order. The copy stream
// waits until the compute stream has consumed the previous occupant.
void Replica::prefetch(std::size_t layer) {
    if (!staging || cfg.replicate) return;
    auto slot = layer % 2;
    check(cudaStreamWaitEvent(device.copies, device.consumed[slot], 0), "reuse weights");
    for (auto i : layer_indices[layer]) {
        auto& dst = params[i];
        if (dst.owned && !cfg.offload_weights) continue;
        const auto& t = plan.tensors[i];
        auto& owner = *team[t.owner];
        auto& src = owner.params[i];
        dst.value = reinterpret_cast<float*>(staging + slot * (plan.budgets[rank].staging / 2)
                                             + t.offset);
        const auto bytes = dst.count * sizeof(float);
        if (src.host_weight) {
            check(cudaMemcpyAsync(dst.value, src.host_weight, bytes, cudaMemcpyHostToDevice,
                                  device.copies), "prefetch host weights");
        } else {
            check(cudaMemcpyPeerAsync(dst.value, device.id, src.value, owner.device.id,
                                      bytes, device.copies), "prefetch peer weights");
        }
        section.transferred_bytes += bytes;
    }
    check(cudaEventRecord(device.ready[slot], device.copies), "record weights ready");
}

void Replica::activate(std::size_t layer, bool reverse) {
    if (!staging) return;
    check(cudaStreamWaitEvent(nullptr, device.ready[layer % 2], 0), "wait for layer weights");
    if (reverse && layer) prefetch(layer - 1);
    if (!reverse && layer + 1 < layers) prefetch(layer + 1);
}

void Replica::finish(std::size_t layer) {
    if (staging) check(cudaEventRecord(device.consumed[layer % 2]), "release layer weights");
}

void Replica::checkpoint(std::size_t layer, float* dh, bool save) {
    auto cp = checkpoints[layer];
    if (cfg.checkpoint_storage == Storage::Float32) {
        check(cudaMemcpyAsync(save ? cp : dh, save ? dh : cp, rows * hidden * sizeof(float),
                             cudaMemcpyDeviceToDevice), "copy checkpoint");
    } else {
        checkpoint_convert<<<blocks_for(rows * hidden), kThreads>>>(
            dh, reinterpret_cast<unsigned short*>(cp), rows * hidden, save,
            cfg.checkpoint_storage == Storage::BFloat16);
    }
}

float* Replica::layer_forward(std::size_t layer, float* dh, bool save_history) {
    Saved& s = saved[layer];
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    s.hidden = dh;
    s.normed = alloc(rows * hidden);
    s.rstd1 = alloc(rows);
    rmsnorm_forward_kernel<<<static_cast<int>(rows), kThreads>>>(
        s.normed, s.rstd1, dh, param(prefix + "norm1").value,
        static_cast<int>(rows), static_cast<int>(hidden), mc.rms_epsilon);
    s.gates = alloc(rows * 3);
    s.scores = alloc(rows);
    controller_forward_kernel<<<blocks_for(rows), kThreads>>>(
        s.gates, s.scores, s.normed, param("controller.scorer").value,
        param("controller.slopes").value, param("controller.layer_logits").value,
        static_cast<int>(layer), static_cast<int>(rows), static_cast<int>(hidden));

    if (mc.layer_pattern[layer] == model::LayerType::DeltaNet) {
        const std::size_t dwidth = delta_heads * head_dim;
        s.qp = alloc(rows * dwidth);
        s.kp = alloc(rows * dwidth);
        s.vp = alloc(rows * dwidth);
        s.zp = alloc(rows * dwidth);
        s.betap = alloc(rows * delta_heads);
        s.decayp = alloc(rows * delta_heads);
        gemm_nn(s.normed, param(prefix + "deltanet.q").value, s.qp,
                static_cast<int>(rows), static_cast<int>(dwidth),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "deltanet.k").value, s.kp,
                static_cast<int>(rows), static_cast<int>(dwidth),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "deltanet.v").value, s.vp,
                static_cast<int>(rows), static_cast<int>(dwidth),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "deltanet.z").value, s.zp,
                static_cast<int>(rows), static_cast<int>(dwidth),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "deltanet.beta").value, s.betap,
                static_cast<int>(rows), static_cast<int>(delta_heads),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "deltanet.decay").value, s.decayp,
                static_cast<int>(rows), static_cast<int>(delta_heads),
                static_cast<int>(hidden));

        s.cq = alloc(rows * dwidth);
        s.ck = alloc(rows * dwidth);
        s.cv = alloc(rows * dwidth);
        conv_forward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
            s.cq, s.qp, param(prefix + "deltanet.q_conv").value,
            static_cast<int>(batch), static_cast<int>(sequence),
            static_cast<int>(dwidth), static_cast<int>(mc.delta_kernel_size), lengths);
        conv_forward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
            s.ck, s.kp, param(prefix + "deltanet.k_conv").value,
            static_cast<int>(batch), static_cast<int>(sequence),
            static_cast<int>(dwidth), static_cast<int>(mc.delta_kernel_size), lengths);
        conv_forward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
            s.cv, s.vp, param(prefix + "deltanet.v_conv").value,
            static_cast<int>(batch), static_cast<int>(sequence),
            static_cast<int>(dwidth), static_cast<int>(mc.delta_kernel_size), lengths);

        const std::size_t state_size = head_dim * head_dim;
        const std::size_t history_floats = batch * delta_heads * sequence * state_size;
        s.history = save_history ? alloc(history_floats) : nullptr;
        s.mixed_input = alloc0(rows * dwidth);
        const int shared_bytes =
            static_cast<int>((state_size + 2 * head_dim) * sizeof(float));
        if (head_dim == 16)
            deltanet_forward_kernel<16><<<static_cast<int>(batch * delta_heads), 16,
                                          shared_bytes>>>(
                s.mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(delta_heads), lengths, save_history);
        else if (head_dim == 32)
            deltanet_forward_kernel<32><<<static_cast<int>(batch * delta_heads), 32,
                                          shared_bytes>>>(
                s.mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(delta_heads), lengths, save_history);
        else
            deltanet_forward_kernel<64><<<static_cast<int>(batch * delta_heads), 64,
                                          shared_bytes>>>(
                s.mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(delta_heads), lengths, save_history);
        s.mixed = alloc(rows * hidden);
        gemm_nn(s.mixed_input, param(prefix + "deltanet.o").value, s.mixed,
                static_cast<int>(rows), static_cast<int>(hidden),
                static_cast<int>(dwidth));
    } else {
        const std::size_t qwidth = heads * head_dim;
        const std::size_t kwidth = kv_heads * head_dim;
        s.qp = alloc(rows * qwidth);
        s.kp = alloc(rows * kwidth);
        s.vp = alloc(rows * kwidth);
        gemm_nn(s.normed, param(prefix + "attention.q").value, s.qp,
                static_cast<int>(rows), static_cast<int>(qwidth),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "attention.k").value, s.kp,
                static_cast<int>(rows), static_cast<int>(kwidth),
                static_cast<int>(hidden));
        gemm_nn(s.normed, param(prefix + "attention.v").value, s.vp,
                static_cast<int>(rows), static_cast<int>(kwidth),
                static_cast<int>(hidden));
        s.rq = alloc(rows * qwidth);
        s.rk = alloc(rows * kwidth);
        rope_forward_kernel<<<blocks_for(rows * qwidth / 2), kThreads>>>(
            s.rq, s.qp, rope_table, static_cast<int>(rows), static_cast<int>(sequence),
            static_cast<int>(heads), static_cast<int>(head_dim));
        rope_forward_kernel<<<blocks_for(rows * kwidth / 2), kThreads>>>(
            s.rk, s.kp, rope_table, static_cast<int>(rows), static_cast<int>(sequence),
            static_cast<int>(kv_heads), static_cast<int>(head_dim));
        s.probabilities = alloc(rows * heads * attn_capacity);
        s.mixed_input = alloc0(rows * qwidth);
        const dim3 attention_grid(static_cast<unsigned>(blocks_for(rows * heads)));
        if (head_dim == 16)
            attention_forward_kernel<4><<<attention_grid, kThreads>>>(
                s.mixed_input, s.probabilities, attn_positions, attn_scratch, s.rq, s.rk,
                s.vp, static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(kv_heads),
                static_cast<int>(head_dim), static_cast<int>(mc.local_attention_window),
                historical_blocks, historical_count,
                static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
        else if (head_dim == 32)
            attention_forward_kernel<8><<<attention_grid, kThreads>>>(
                s.mixed_input, s.probabilities, attn_positions, attn_scratch, s.rq, s.rk,
                s.vp, static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(kv_heads),
                static_cast<int>(head_dim), static_cast<int>(mc.local_attention_window),
                historical_blocks, historical_count,
                static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
        else if (head_dim == 64)
            attention_forward_kernel<16><<<attention_grid, kThreads>>>(
                s.mixed_input, s.probabilities, attn_positions, attn_scratch, s.rq, s.rk,
                s.vp, static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(kv_heads),
                static_cast<int>(head_dim), static_cast<int>(mc.local_attention_window),
                historical_blocks, historical_count,
                static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
        else
            attention_forward_kernel<0><<<attention_grid, kThreads>>>(
                s.mixed_input, s.probabilities, attn_positions, attn_scratch, s.rq, s.rk,
                s.vp, static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(kv_heads),
                static_cast<int>(head_dim), static_cast<int>(mc.local_attention_window),
                historical_blocks, historical_count,
                static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
        s.mixed = alloc(rows * hidden);
        gemm_nn(s.mixed_input, param(prefix + "attention.o").value, s.mixed,
                static_cast<int>(rows), static_cast<int>(hidden),
                static_cast<int>(qwidth));
    }

    s.updated = alloc(rows * hidden);
    residual_mix_forward_kernel<<<blocks_for(rows * hidden), kThreads>>>(
        s.updated, dh, memory, s.mixed, s.gates, static_cast<int>(rows),
        static_cast<int>(hidden), 0, 1);
    s.ffn_input = alloc(rows * hidden);
    s.rstd2 = alloc(rows);
    rmsnorm_forward_kernel<<<static_cast<int>(rows), kThreads>>>(
        s.ffn_input, s.rstd2, s.updated, param(prefix + "norm2").value,
        static_cast<int>(rows), static_cast<int>(hidden), mc.rms_epsilon);
    s.fgate = alloc(rows * ffn);
    s.fup = alloc(rows * ffn);
    gemm_nn(s.ffn_input, param(prefix + "ffn.gate").value, s.fgate,
            static_cast<int>(rows), static_cast<int>(ffn), static_cast<int>(hidden));
    gemm_nn(s.ffn_input, param(prefix + "ffn.up").value, s.fup,
            static_cast<int>(rows), static_cast<int>(ffn), static_cast<int>(hidden));
    s.activated = alloc(rows * ffn);
    s.product = alloc(rows * ffn);
    silu_forward_kernel<<<blocks_for(rows * ffn), kThreads>>>(
        s.activated, s.fgate, rows * ffn);
    multiply_forward_kernel<<<blocks_for(rows * ffn), kThreads>>>(
        s.product, s.activated, s.fup, rows * ffn);
    s.ffn_out = alloc(rows * hidden);
    gemm_nn(s.product, param(prefix + "ffn.down").value, s.ffn_out,
            static_cast<int>(rows), static_cast<int>(hidden), static_cast<int>(ffn));
    s.gates2 = alloc(rows * 3);
    s.scores2 = alloc(rows);
    controller_forward_kernel<<<blocks_for(rows), kThreads>>>(
        s.gates2, s.scores2, s.ffn_input, param("controller.scorer").value,
        param("controller.slopes").value, param("controller.layer_logits").value,
        static_cast<int>(layer), static_cast<int>(rows), static_cast<int>(hidden));

    float* next = alloc(rows * hidden);
    residual_mix_single_forward_kernel<<<blocks_for(rows * hidden), kThreads>>>(
        next, s.updated, s.ffn_out, s.gates2, static_cast<int>(rows),
        static_cast<int>(hidden), 2);
    return next;
}

void Replica::forward(const std::vector<std::uint32_t>& flat_ids,
                                const std::vector<std::int64_t>& flat_targets,
                                std::int64_t ignore, const std::vector<int>& host_lengths) {
    start_marks();
    arena_used = 0;
    upload(flat_ids.data(), ids, rows * sizeof(std::uint32_t));
    upload(flat_targets.data(), targets, rows * sizeof(long long));
    upload(host_lengths.data(), lengths, batch * sizeof(int));

    std::vector<int> host_bigram(rows, 0);
    std::vector<int> host_trigram(rows, 0);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t pos = 0; pos < sequence; ++pos) {
            const auto row = b * sequence + pos;
            const std::uint32_t previous1 = pos >= 1 ? flat_ids[row - 1] : kBos;
            const std::uint32_t previous2 = pos >= 2 ? flat_ids[row - 2] : kBos;
            const std::uint32_t previous3 = pos >= 3 ? flat_ids[row - 3] : kBos;
            const std::uint32_t bigram_key[2] = {previous2, previous1};
            const std::uint32_t trigram_key[3] = {previous3, previous2, previous1};
            host_bigram[row] = static_cast<int>(
                model::EngramMemory::hash_ngram(bigram_key, mc.engram_bigram_seed) %
                mc.engram_bigram_rows);
            host_trigram[row] = static_cast<int>(
                model::EngramMemory::hash_ngram(trigram_key, mc.engram_trigram_seed) %
                mc.engram_trigram_rows);
        }
    }
    upload(host_bigram.data(), bigram_rows, rows * sizeof(int));
    upload(host_trigram.data(), trigram_rows, rows * sizeof(int));

    check(cudaMemset(loss, 0, sizeof(float)), "clear loss");

    features = alloc(rows * factor);
    feature_gather_kernel<<<blocks_for(rows * factor), kThreads>>>(
        features, param("engram.bigram_table").value, param("engram.trigram_table").value,
        bigram_rows, trigram_rows, static_cast<int>(rows), static_cast<int>(factor));
    memory = alloc(rows * hidden);
    gemm_nn(features, param("engram.projection").value, memory, static_cast<int>(rows),
            static_cast<int>(hidden), static_cast<int>(factor));

    float* dh = alloc(rows * hidden);
    embed_gather_kernel<<<blocks_for(rows * hidden), kThreads>>>(
        dh, param("token_embedding").value, ids, static_cast<int>(rows),
        static_cast<int>(hidden));
    mark(section.engram_and_embedding);

    if (plan.policy != ActivationPolicy::Keep) {
        const auto count = rows * hidden;
        for (auto& cp : checkpoints)
            cp = alloc(cfg.checkpoint_storage == Storage::Float32 ? count : (count + 1) / 2);
        layer_base = arena_used;
        alloc(plan.scratch / sizeof(float));
    }
    const auto after_scratch = arena_used;
    prefetch(0);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        activate(layer, false);
        if (plan.policy == ActivationPolicy::Keep) {
            dh = layer_forward(layer, dh, true);
        } else {
            checkpoint(layer, dh, true);
            arena_used = layer_base;
            auto next = layer_forward(layer, dh, plan.policy == ActivationPolicy::Host);
            if (plan.policy == ActivationPolicy::Host) {
                const auto bytes = arena_used - layer_base;
                if (bytes != plan.layer_bytes[layer]) throw std::logic_error("layer layout mismatch");
                download(host_saved[layer], arena + layer_base, bytes);
                section.transferred_bytes += bytes;
                saved[layer].hidden = checkpoints[layer];
            }
            check(cudaMemcpyAsync(dh, next, rows * hidden * sizeof(float),
                                  cudaMemcpyDeviceToDevice), "advance hidden state");
            arena_used = after_scratch;
        }
        finish(layer);
        mark(mc.layer_pattern[layer] == model::LayerType::DeltaNet
                 ? section.deltanet_forward : section.attention_forward);
    }
    hidden_last = dh;

    final_hidden = alloc(rows * hidden);
    rstd_final = alloc(rows);
    rmsnorm_forward_kernel<<<static_cast<int>(rows), kThreads>>>(
        final_hidden, rstd_final, hidden_last, param("final_norm").value,
        static_cast<int>(rows), static_cast<int>(hidden), mc.rms_epsilon);
    logits = alloc(rows * vocab);
    gemm_nt(final_hidden, param("token_embedding").value, logits, static_cast<int>(rows),
            static_cast<int>(vocab), static_cast<int>(hidden));

    d_logits = logits;
    xent_forward_kernel<<<static_cast<int>(rows), kThreads>>>(
        loss, d_logits, logits, targets, static_cast<int>(rows), static_cast<int>(vocab),
        static_cast<long long>(ignore), inv_count);
    check(cudaGetLastError(), "forward launch");
    mark(section.head);
    // Reserve the backward scratch now, so every later step's activation layout is
    // identical and cannot overlap it.
    ensure_backward_buffers();
}

void Replica::backward() {
    ensure_backward_buffers();
    start_marks();
    // Tail: logits = final_norm * E^T, loss = xent(logits).
    float* dh = d_tail_hidden;
    float* d_final = d_tail_final;
    zero(dh, rows * hidden);
    gemm_nn(d_logits, param("token_embedding").value, d_final, static_cast<int>(rows),
            static_cast<int>(hidden), static_cast<int>(vocab));
    gemm_tn(d_logits, final_hidden, param("token_embedding").grad, static_cast<int>(vocab),
            static_cast<int>(hidden), static_cast<int>(rows), 1.0F);
    rmsnorm_backward_kernel<<<static_cast<int>(rows), kThreads>>>(
        dh, param("final_norm").grad, d_final, hidden_last,
        param("final_norm").value, rstd_final, static_cast<int>(rows),
        static_cast<int>(hidden));
    mark(section.tail_backward);

    float* d_memory = d_tail_memory;
    zero(d_memory, rows * hidden);

    prefetch(layers - 1);
    const auto spare = work.front().d_next;
    for (std::size_t layer_index = layers; layer_index-- > 0;) {
        auto layer_clock = std::chrono::steady_clock::now();
        activate(layer_index, true);
        if (plan.policy == ActivationPolicy::Recompute) {
            // The final norm has already consumed hidden_last.
            checkpoint(layer_index, hidden_last, false);
            arena_used = layer_base;
            layer_forward(layer_index, hidden_last, true);
            if (arena_used - layer_base > plan.scratch) throw std::logic_error("replay overflow");
        } else if (plan.policy == ActivationPolicy::Host) {
            const auto bytes = plan.layer_bytes[layer_index];
            upload(host_saved[layer_index], arena + layer_base, bytes);
            section.transferred_bytes += bytes;
        }
        section.layer_setup += lap(layer_clock);
        Saved& s = saved[layer_index];
        Backward& g = work[layer_index];
        g.d_next = dh == d_tail_hidden ? spare : d_tail_hidden;
        const std::string prefix = "layers." + std::to_string(layer_index) + ".";
        const bool deltanet = mc.layer_pattern[layer_index] == model::LayerType::DeltaNet;

        zero(g.d_updated, rows * hidden);
        zero(g.d_ffn_input, rows * hidden);
        zero(g.d_ffnout, rows * hidden);
        zero(g.d_fgate, rows * ffn);
        zero(g.d_fup, rows * ffn);
        // d_product is written by the transposed down-projection below, not accumulated.
        zero(g.d_activated, rows * ffn);
        zero(g.d_gates, rows * 3);
        zero(g.d_gates2, rows * 3);
        zero(g.d_normed, rows * hidden);
        zero(g.d_next, rows * hidden);

        // ffn_out = updated + gates2[2] * ffn_out; gradient goes to updated and ffn_out.
        residual_mix_single_backward_kernel<<<blocks_for(rows * hidden), kThreads>>>(
            g.d_updated, g.d_ffnout, g.d_gates2, dh, s.ffn_out, s.gates2,
            static_cast<int>(rows), static_cast<int>(hidden), 2);
        gemm_nt(g.d_ffnout, param(prefix + "ffn.down").value, g.d_product,
                static_cast<int>(rows), static_cast<int>(ffn), static_cast<int>(hidden));
        gemm_tn(s.product, g.d_ffnout, param(prefix + "ffn.down").grad,
                static_cast<int>(ffn), static_cast<int>(hidden), static_cast<int>(rows),
                1.0F);
        multiply_backward_kernel<<<blocks_for(rows * ffn), kThreads>>>(
            g.d_activated, g.d_fup, g.d_product, s.activated, s.fup, rows * ffn);
        silu_backward_kernel<<<blocks_for(rows * ffn), kThreads>>>(
            g.d_fgate, g.d_activated, s.fgate, rows * ffn);
        gemm_nt(g.d_fgate, param(prefix + "ffn.gate").value, g.d_ffn_input,
                static_cast<int>(rows), static_cast<int>(hidden), static_cast<int>(ffn));
        gemm_nt(g.d_fup, param(prefix + "ffn.up").value, g.d_ffn_input,
                static_cast<int>(rows), static_cast<int>(hidden), static_cast<int>(ffn),
                1.0F);
        gemm_tn(s.ffn_input, g.d_fgate, param(prefix + "ffn.gate").grad,
                static_cast<int>(hidden), static_cast<int>(ffn), static_cast<int>(rows),
                1.0F);
        gemm_tn(s.ffn_input, g.d_fup, param(prefix + "ffn.up").grad,
                static_cast<int>(hidden), static_cast<int>(ffn), static_cast<int>(rows),
                1.0F);
        controller_backward_kernel<<<blocks_for(rows), kThreads>>>(
            g.d_ffn_input, param("controller.scorer").grad,
            param("controller.slopes").grad, param("controller.layer_logits").grad,
            g.d_gates2, s.scores2, param("controller.slopes").value,
            param("controller.layer_logits").value, param("controller.scorer").value,
            s.ffn_input, static_cast<int>(layer_index), static_cast<int>(rows),
            static_cast<int>(hidden));
        rmsnorm_backward_kernel<<<static_cast<int>(rows), kThreads>>>(
            g.d_updated, param(prefix + "norm2").grad, g.d_ffn_input, s.updated,
            param(prefix + "norm2").value, s.rstd2, static_cast<int>(rows),
            static_cast<int>(hidden));
        zero(g.d_mixed, rows * hidden);
        residual_mix_backward_kernel<<<blocks_for(rows * hidden), kThreads>>>(
            g.d_next, d_memory, g.d_mixed, g.d_gates, g.d_updated, memory, s.mixed,
            s.gates, static_cast<int>(rows), static_cast<int>(hidden), 0, 1);
        section.layer_ffn_backward += lap(layer_clock);

        if (deltanet) {
            const std::size_t dwidth = delta_heads * head_dim;
            zero(g.d_cq, rows * dwidth);
            zero(g.d_ck, rows * dwidth);
            zero(g.d_cv, rows * dwidth);
            // The DeltaNet backward accumulates into these, so they start clear.
            zero(g.d_zp, rows * dwidth);
            zero(g.d_betap, rows * delta_heads);
            zero(g.d_decayp, rows * delta_heads);
            gemm_nt(g.d_mixed, param(prefix + "deltanet.o").value, g.d_mixed_input,
                    static_cast<int>(rows), static_cast<int>(dwidth),
                    static_cast<int>(hidden));
            gemm_tn(s.mixed_input, g.d_mixed, param(prefix + "deltanet.o").grad,
                    static_cast<int>(dwidth), static_cast<int>(hidden),
                    static_cast<int>(rows), 1.0F);
            // head_dim 64 would need 52 KiB of shared memory for S_prev, dS and S_pos;
            // Pascal allows 48 KiB per block, so that geometry reads S_pos from global.
            const bool stage_history = head_dim <= 32;
            const int shared_bytes =
                static_cast<int>(((stage_history ? 3 : 2) * head_dim * (head_dim + 1) +
                                  9 * head_dim) * sizeof(float));
            const dim3 backward_grid(static_cast<unsigned>(batch * delta_heads));
            if (head_dim == 16)
                deltanet_backward_kernel<true, 16><<<backward_grid, 16, shared_bytes>>>(
                    g.d_cq, g.d_ck, g.d_cv, g.d_zp, g.d_betap, g.d_decayp,
                    g.d_mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                    static_cast<int>(batch), static_cast<int>(sequence),
                    static_cast<int>(delta_heads), lengths);
            else if (head_dim == 32)
                deltanet_backward_kernel<true, 32><<<backward_grid, 32, shared_bytes>>>(
                    g.d_cq, g.d_ck, g.d_cv, g.d_zp, g.d_betap, g.d_decayp,
                    g.d_mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                    static_cast<int>(batch), static_cast<int>(sequence),
                    static_cast<int>(delta_heads), lengths);
            else
                deltanet_backward_kernel<false, 64><<<backward_grid, 64, shared_bytes>>>(
                    g.d_cq, g.d_ck, g.d_cv, g.d_zp, g.d_betap, g.d_decayp,
                    g.d_mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                    static_cast<int>(batch), static_cast<int>(sequence),
                    static_cast<int>(delta_heads), lengths);
            const int conv_shared = static_cast<int>(mc.delta_kernel_size * kThreads *
                                                     sizeof(float));
            conv_input_backward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
                g.d_qp, g.d_cq, param(prefix + "deltanet.q_conv").value,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_weight_backward_kernel<<<static_cast<int>(dwidth), kThreads, conv_shared>>>(
                param(prefix + "deltanet.q_conv").grad, g.d_cq, s.qp,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_input_backward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
                g.d_kp, g.d_ck, param(prefix + "deltanet.k_conv").value,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_weight_backward_kernel<<<static_cast<int>(dwidth), kThreads, conv_shared>>>(
                param(prefix + "deltanet.k_conv").grad, g.d_ck, s.kp,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_input_backward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
                g.d_vp, g.d_cv, param(prefix + "deltanet.v_conv").value,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_weight_backward_kernel<<<static_cast<int>(dwidth), kThreads, conv_shared>>>(
                param(prefix + "deltanet.v_conv").grad, g.d_cv, s.vp,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
        } else {
            const std::size_t qwidth = heads * head_dim;
            const std::size_t kwidth = kv_heads * head_dim;
            // All three accumulate in the attention backward kernels (rope_backward
            // overwrites d_qp/d_kp afterwards, but the raw gradients are summed into).
            zero(g.d_rq, rows * qwidth);
            zero(g.d_rk, rows * kwidth);
            zero(g.d_vp, rows * kwidth);
            gemm_nt(g.d_mixed, param(prefix + "attention.o").value, g.d_mixed_input,
                    static_cast<int>(rows), static_cast<int>(qwidth),
                    static_cast<int>(hidden));
            gemm_tn(s.mixed_input, g.d_mixed, param(prefix + "attention.o").grad,
                    static_cast<int>(qwidth), static_cast<int>(hidden),
                    static_cast<int>(rows), 1.0F);
            const std::size_t dense_slots = rows * heads * sequence;
            // attention_key_value_grad scans every i >= key_pos, including pairs outside
            // the window, so masked slots must be zero rather than stale.
            zero(attn_dense_p, dense_slots);
            zero(attn_dense_w, dense_slots);
            const dim3 score_grid(static_cast<unsigned>(blocks_for(rows * heads)));
            auto attention_clock = std::chrono::steady_clock::now();
            if (head_dim == 16)
                attention_score_backward_kernel<4><<<score_grid, kThreads>>>(
                    g.d_mixed_input, s.probabilities, attn_positions, attn_scratch, s.vp,
                    attn_dense_p, attn_dense_w, static_cast<int>(batch),
                    static_cast<int>(sequence), static_cast<int>(heads),
                    static_cast<int>(kv_heads), static_cast<int>(head_dim),
                    static_cast<int>(mc.local_attention_window), historical_blocks,
                    historical_count, static_cast<int>(mc.historical_block_size),
                    static_cast<int>(attn_capacity), lengths);
            else if (head_dim == 32)
                attention_score_backward_kernel<8><<<score_grid, kThreads>>>(
                    g.d_mixed_input, s.probabilities, attn_positions, attn_scratch, s.vp,
                    attn_dense_p, attn_dense_w, static_cast<int>(batch),
                    static_cast<int>(sequence), static_cast<int>(heads),
                    static_cast<int>(kv_heads), static_cast<int>(head_dim),
                    static_cast<int>(mc.local_attention_window), historical_blocks,
                    historical_count, static_cast<int>(mc.historical_block_size),
                    static_cast<int>(attn_capacity), lengths);
            else if (head_dim == 64)
                attention_score_backward_kernel<16><<<score_grid, kThreads>>>(
                    g.d_mixed_input, s.probabilities, attn_positions, attn_scratch, s.vp,
                    attn_dense_p, attn_dense_w, static_cast<int>(batch),
                    static_cast<int>(sequence), static_cast<int>(heads),
                    static_cast<int>(kv_heads), static_cast<int>(head_dim),
                    static_cast<int>(mc.local_attention_window), historical_blocks,
                    historical_count, static_cast<int>(mc.historical_block_size),
                    static_cast<int>(attn_capacity), lengths);
            else
                attention_score_backward_kernel<0><<<score_grid, kThreads>>>(
                    g.d_mixed_input, s.probabilities, attn_positions, attn_scratch, s.vp,
                    attn_dense_p, attn_dense_w, static_cast<int>(batch),
                    static_cast<int>(sequence), static_cast<int>(heads),
                    static_cast<int>(kv_heads), static_cast<int>(head_dim),
                    static_cast<int>(mc.local_attention_window), historical_blocks,
                    historical_count, static_cast<int>(mc.historical_block_size),
                    static_cast<int>(attn_capacity), lengths);
            section.attention_score_backward += lap(attention_clock);
            attention_query_grad_kernel<<<blocks_for(rows * qwidth), kThreads>>>(
                g.d_rq, s.rk, attn_dense_w, attn_positions, static_cast<int>(batch),
                static_cast<int>(sequence), static_cast<int>(heads),
                static_cast<int>(kv_heads), static_cast<int>(head_dim),
                static_cast<int>(mc.local_attention_window), historical_blocks,
                historical_count, static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
            section.attention_query_backward += lap(attention_clock);
            attention_key_value_grad_kernel<<<blocks_for(rows * kwidth), kThreads>>>(
                g.d_rk, g.d_vp, s.rq, g.d_mixed_input, attn_dense_p, attn_dense_w,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(heads),
                static_cast<int>(kv_heads), static_cast<int>(head_dim), lengths);
            section.attention_kv_backward += lap(attention_clock);
            // rope_backward overwrites d_qp/d_kp element by element, so only the
            // accumulated d_vp needs clearing.
            rope_backward_kernel<<<blocks_for(rows * qwidth / 2), kThreads>>>(
                g.d_qp, g.d_rq, rope_table, static_cast<int>(rows), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(head_dim));
            rope_backward_kernel<<<blocks_for(rows * kwidth / 2), kThreads>>>(
                g.d_kp, g.d_rk, rope_table, static_cast<int>(rows), static_cast<int>(sequence),
                static_cast<int>(kv_heads), static_cast<int>(head_dim));
        }
        section.layer_kernel_backward += lap(layer_clock);

        const std::size_t dwidth = delta_heads * head_dim;
        const auto project = [&](const char* suffix, float* d_input, std::size_t input_width) {
            gemm_nt(d_input, param(prefix + suffix).value, g.d_normed,
                    static_cast<int>(rows), static_cast<int>(hidden),
                    static_cast<int>(input_width), 1.0F);
            gemm_tn(s.normed, d_input, param(prefix + suffix).grad,
                    static_cast<int>(hidden), static_cast<int>(input_width),
                    static_cast<int>(rows), 1.0F);
        };
        if (deltanet) {
            project("deltanet.q", g.d_qp, dwidth);
            project("deltanet.k", g.d_kp, dwidth);
            project("deltanet.v", g.d_vp, dwidth);
            project("deltanet.z", g.d_zp, dwidth);
            project("deltanet.beta", g.d_betap, delta_heads);
            project("deltanet.decay", g.d_decayp, delta_heads);
        } else {
            project("attention.q", g.d_qp, heads * head_dim);
            project("attention.k", g.d_kp, kv_heads * head_dim);
            project("attention.v", g.d_vp, kv_heads * head_dim);
        }
        controller_backward_kernel<<<blocks_for(rows), kThreads>>>(
            g.d_normed, param("controller.scorer").grad, param("controller.slopes").grad,
            param("controller.layer_logits").grad, g.d_gates, s.scores,
            param("controller.slopes").value, param("controller.layer_logits").value,
            param("controller.scorer").value, s.normed, static_cast<int>(layer_index),
            static_cast<int>(rows), static_cast<int>(hidden));
        rmsnorm_backward_kernel<<<static_cast<int>(rows), kThreads>>>(
            g.d_next, param(prefix + "norm1").grad, g.d_normed, s.hidden,
            param(prefix + "norm1").value, s.rstd1, static_cast<int>(rows),
            static_cast<int>(hidden));
        dh = g.d_next;
        finish(layer_index);
        check(cudaGetLastError(), "backward launch");
        section.layer_project_backward += lap(layer_clock);
        mark(deltanet ? section.deltanet_backward : section.attention_backward);
    }

    work.front().d_next = spare;
    // memory = features * projection.
    float* d_features = this->d_features;
    zero(d_features, rows * factor);
    gemm_nt(d_memory, param("engram.projection").value, d_features,
            static_cast<int>(rows), static_cast<int>(factor), static_cast<int>(hidden));
    gemm_tn(features, d_memory, param("engram.projection").grad, static_cast<int>(factor),
            static_cast<int>(hidden), static_cast<int>(rows), 1.0F);
    feature_scatter_kernel<<<blocks_for(rows * factor), kThreads>>>(
        param("engram.bigram_table").grad, param("engram.trigram_table").grad, d_features,
        bigram_rows, trigram_rows, static_cast<int>(rows), static_cast<int>(factor));
    embed_scatter_kernel<<<blocks_for(rows * hidden), kThreads>>>(
        param("token_embedding").grad, dh, ids, static_cast<int>(rows),
        static_cast<int>(hidden));
    check(cudaGetLastError(), "backward tail launch");
    mark(section.embedding_backward);
}

double Replica::gradient_norm(bool* finite) {
    check(cudaMemset(norm_sum, 0, sizeof(double)), "clear norm");
    check(cudaMemset(nonfinite, 0, sizeof(int)), "clear flag");
    if (grad_desc_count > 0) {
        // 16 columns of blocks per tensor: enough to fill 20 SMs from the 1.18M-element
        // embedding, and small tensors simply retire a block in a few loads.
        const int columns = std::min(16, blocks_for(1024));
        grad_stats_all_kernel<<<dim3(columns, grad_desc_count), kThreads>>>(
            grad_descs, norm_sum, nonfinite);
        check(cudaGetLastError(), "gradient stats launch");
    }
    double sum = 0.0;
    int bad = 0;
    download(&sum, norm_sum, sizeof(double));
    download(&bad, nonfinite, sizeof(int));
    const bool usable = bad == 0 && std::isfinite(sum);
    if (finite != nullptr) *finite = usable;
    return usable ? std::sqrt(sum) : std::numeric_limits<double>::quiet_NaN();
}

void Replica::update(float learning_rate, double bias1, double bias2) {
    const float inverse_bias1 = static_cast<float>(1.0 / bias1);
    const float inverse_bias2 = static_cast<float>(1.0 / bias2);
    // The activation arena is dead now. Use its first three chunks to
    // stream any weights and moments placed in system RAM.
    auto scratch = reinterpret_cast<float*>(arena);
    for (auto& p : params) {
        if (!p.owned) continue;
        const auto stride = (p.host_weight || cfg.offload_optimizer) ? chunk : p.count;
        for (std::size_t offset = 0; offset < p.count; offset += stride) {
            const auto n = std::min(p.count - offset, stride);
            const auto bytes = n * sizeof(float);
            auto weight = p.host_weight ? scratch : p.value + offset;
            auto first = cfg.offload_optimizer ? scratch + chunk : p.first + offset;
            auto second = cfg.offload_optimizer ? scratch + 2 * chunk : p.second + offset;
            if (p.host_weight) upload(p.host_weight + offset, weight, bytes);
            if (cfg.offload_optimizer) {
                for (int j = 0; j < 2; ++j) {
                    auto buffer = moment_stage + j * chunk;
                    p.moments[j].read(offset, n, buffer);
                    upload(buffer, j ? second : first, bytes);
                }
            }
            adamw_kernel<<<blocks_for(n), kThreads>>>(
                weight, first, second, p.grad + offset, n, learning_rate,
                cfg.beta1, cfg.beta2, cfg.epsilon, cfg.weight_decay, inverse_bias1, inverse_bias2);
            if (p.host_weight) {
                download(p.host_weight + offset, weight, bytes);
                section.transferred_bytes += 2 * bytes;
            }
            if (cfg.offload_optimizer) {
                for (int j = 0; j < 2; ++j) {
                    auto buffer = moment_stage + j * chunk;
                    download(buffer, j ? second : first, bytes);
                    p.moments[j].write(offset, n, buffer);
                }
                section.transferred_bytes += 4 * bytes;
            }
        }
    }
    check(cudaGetLastError(), "adamw launch");
}

void Replica::clear_gradients() {
    for (auto& entry : params) zero(entry.grad, entry.count);
}

} // namespace

struct CudaTrainer::Impl {
    CudaTrainConfig cfg;
    std::uint64_t step = 0;
    std::unique_ptr<Plan> plan;
    std::vector<std::unique_ptr<Replica>> replicas;
    // Replicate mode: (offset, count) of every tensor inside the flat buffers.
    std::vector<std::pair<std::size_t, std::size_t>> slices;
    std::size_t flat_count = 0;

    explicit Impl(CudaTrainConfig config) : cfg(std::move(config)) {
        cfg.model.validate();
        if (cfg.devices.empty() || !cfg.batch ||
            std::set<int>(cfg.devices.begin(), cfg.devices.end()).size() != cfg.devices.size())
            throw std::invalid_argument("select distinct GPUs and a positive global batch");
        if (!cfg.sequence || cfg.sequence > cfg.model.target_context_length ||
            cfg.batch > std::numeric_limits<int>::max() / cfg.sequence)
            throw std::invalid_argument("invalid batch or sequence beyond target context");
        if (cfg.model.head_dim > 64 || cfg.model.delta_heads * cfg.model.head_dim != cfg.model.hidden_size ||
            cfg.model.attention_heads * cfg.model.head_dim != cfg.model.hidden_size)
            throw std::invalid_argument("unsupported CUDA head geometry");
        if (cfg.replicate && cfg.offload_weights)
            throw std::invalid_argument(
                "data-parallel replication keeps the full model on every GPU and cannot "
                "be combined with weight offload");
        if (!(cfg.clip_grad_norm > 0) || !std::isfinite(cfg.clip_grad_norm) ||
            !(cfg.learning_rate >= 0) || !std::isfinite(cfg.learning_rate) ||
            !(cfg.weight_decay >= 0) || !std::isfinite(cfg.weight_decay) ||
            !(cfg.beta1 >= 0 && cfg.beta1 < 1 && cfg.beta2 >= 0 && cfg.beta2 < 1) ||
            !(cfg.epsilon > 0) || !std::isfinite(cfg.epsilon))
            throw std::invalid_argument("invalid CUDA optimizer configuration");
        if (cfg.compress_moments) cfg.offload_optimizer = true;
        if (cfg.checkpoint_storage != Storage::Float32 &&
            cfg.activations != ActivationPolicy::Auto && cfg.activations != ActivationPolicy::Recompute)
            throw std::invalid_argument("packed checkpoints require recompute or auto");
        std::vector<std::size_t> limits;
        for (int id : cfg.devices) {
            DeviceScope guard(id);
            std::size_t free = 0, total = 0;
            check(cudaMemGetInfo(&free, &total), "query device memory");
            auto usable = free > 256 * MiB ? free - 256 * MiB : 0;
            limits.push_back(cfg.device_budget ? std::min(cfg.device_budget, usable) : usable);
        }
        TrainableChimera host(cfg.model, cfg.seed, 8ull << 30);
        // Try the requested placement first. Extra CPU traffic is a fallback
        // only when even the smallest local batch cannot fit.
        for (int mode : {0, 1, 2, 3}) {
            if (mode && !cfg.auto_offload) break;
            auto candidate = cfg;
            candidate.offload_optimizer |= (mode & 1) != 0;
            candidate.offload_weights |= (mode & 2) != 0;
            try {
                plan = std::make_unique<Plan>(candidate, host, limits);
                cfg = std::move(candidate);
                break;
            } catch (const BudgetExceeded&) {
                if (!cfg.auto_offload || mode == 3) throw;
            }
        }
        DeviceScope guard(cfg.devices.front());
        for (std::size_t r = 0; r < cfg.devices.size(); ++r)
            replicas.push_back(std::make_unique<Replica>(cfg, r, *plan, host));
        for (auto& dst : replicas)
            for (auto& src : replicas) dst->team.push_back(src.get());
        if (cfg.replicate) {
            for (const auto& p : replicas.front()->params) {
                slices.emplace_back(flat_count, p.count);
                flat_count += p.count;
            }
            if (flat_count != replicas.front()->total_parameters)
                throw std::logic_error("flat gradient layout mismatch");
        }
        sync();
    }

    Replica& owner(std::size_t i) const { return *replicas[plan->tensors[i].owner]; }

    void sync() {
        for (auto& r : replicas) {
            r->device.select();
            check(cudaDeviceSynchronize(), "replica barrier");
        }
    }

    // Data-parallel all-reduce and weight publication over one contiguous buffer.
    // Without GPUDirect (consumer Pascal has no peer access), each small peer copy is a
    // driver-staged round trip; 92 of them per direction cost ~190 ms per step and made
    // two-GPU 6M slower than one card. One 23 MB copy per direction is bandwidth-bound
    // instead: ~4 ms on PCIe 3.0 x16.
    void reduce_replicated() {
        auto& root = *replicas.front();
        // Every replica packs its own gradients: the peer copy reads the peer's buffer.
        for (auto& replica : replicas) {
            replica->device.select();
            for (std::size_t i = 0; i < slices.size(); ++i) {
                auto& p = replica->params[i];
                check(cudaMemcpyAsync(replica->flat_grad + slices[i].first, p.grad,
                                      slices[i].second * sizeof(float),
                                      cudaMemcpyDeviceToDevice, replica->device.copies),
                      "pack gradients");
            }
        }
        sync();
        for (std::size_t k = 1; k < replicas.size(); ++k) {
            auto& peer = *replicas[k];
            root.device.select();
            check(cudaMemcpyPeerAsync(root.flat_value, root.device.id, peer.flat_grad,
                                      peer.device.id, flat_count * sizeof(float),
                                      root.device.copies),
                  "peer gradients");
            sum_chunk<<<blocks_for(flat_count), kThreads, 0, root.device.copies>>>(
                root.flat_grad, root.flat_value, flat_count);
            root.section.transferred_bytes += flat_count * sizeof(float);
        }
        sync();
        for (std::size_t i = 0; i < slices.size(); ++i) {
            auto& p = root.params[i];
            check(cudaMemcpyAsync(p.grad, root.flat_grad + slices[i].first,
                                  slices[i].second * sizeof(float), cudaMemcpyDeviceToDevice,
                                  root.device.copies),
                  "unpack gradients");
        }
        sync();
    }

    void broadcast_replicated() {
        auto& root = *replicas.front();
        root.device.select();
        for (std::size_t i = 0; i < slices.size(); ++i)
            check(cudaMemcpyAsync(root.flat_value + slices[i].first, root.params[i].value,
                                  slices[i].second * sizeof(float), cudaMemcpyDeviceToDevice,
                                  root.device.copies),
                  "pack weights");
        sync();
        for (std::size_t k = 1; k < replicas.size(); ++k) {
            auto& peer = *replicas[k];
            root.device.select();
            check(cudaMemcpyPeerAsync(peer.flat_value, peer.device.id, root.flat_value,
                                      root.device.id, flat_count * sizeof(float),
                                      root.device.copies),
                  "publish weights");
            peer.section.transferred_bytes += flat_count * sizeof(float);
        }
        sync();
        for (std::size_t k = 1; k < replicas.size(); ++k) {
            auto& peer = *replicas[k];
            peer.device.select();
            for (std::size_t i = 0; i < slices.size(); ++i)
                check(cudaMemcpyAsync(peer.params[i].value, peer.flat_value + slices[i].first,
                                      slices[i].second * sizeof(float),
                                      cudaMemcpyDeviceToDevice, peer.device.copies),
                      "unpack weights");
        }
        sync();
    }

    // Reduce each gradient once, to the only device that updates that tensor.
    // The peer copies are asynchronous on the destination's copy stream and each sum
    // kernel is enqueued behind its copy, so the step pays one synchronisation instead
    // of one per tensor and chunk. With synchronous cudaMemcpyPeer this loop cost
    // ~190 ms per step on two GTX 1080s -- more than the backward pass.
    void reduce() {
        if (replicas.size() == 1) return;
        if (cfg.replicate) {
            reduce_replicated();
            return;
        }
        for (std::size_t i = 0; i < plan->tensors.size(); ++i) {
            auto& dst = owner(i);
            dst.device.select();
            auto& p = dst.params[i];
            auto scratch = reinterpret_cast<float*>(dst.arena);
            auto stream = dst.device.copies;
            for (auto& src : replicas) {
                if (&dst == src.get()) continue;
                for (std::size_t offset = 0; offset < p.count; offset += chunk) {
                    auto n = std::min(chunk, p.count - offset);
                    check(cudaMemcpyPeerAsync(scratch, dst.device.id,
                                              src->params[i].grad + offset, src->device.id,
                                              n * sizeof(float), stream),
                          "reduce gradients");
                    sum_chunk<<<blocks_for(n), kThreads, 0, stream>>>(p.grad + offset, scratch,
                                                                      n);
                    dst.section.transferred_bytes += n * sizeof(float);
                }
            }
        }
        sync();
    }

    void broadcast() {
        if (replicas.size() == 1) return;
        if (cfg.replicate) {
            broadcast_replicated();
            return;
        }
        for (std::size_t i = 0; i < plan->tensors.size(); ++i) {
            if (!cfg.replicate && plan->tensors[i].layer != cfg.model.layer_pattern.size()) continue;
            auto& src = owner(i);
            auto& p = src.params[i];
            for (auto& dst : replicas) {
                if (dst.get() == &src) continue;
                dst->device.select();
                check(cudaMemcpyPeerAsync(dst->params[i].value, dst->device.id, p.value,
                                          src.device.id, p.count * sizeof(float),
                                          dst->device.copies),
                      "publish weights");
                dst->section.transferred_bytes += p.count * sizeof(float);
            }
        }
        sync();
    }

    CudaStepStats run_step(const std::vector<std::uint32_t>& ids,
                           const std::vector<std::int64_t>& targets, std::int64_t ignore,
                           bool apply, const std::vector<int>& lengths) {
        DeviceScope guard(cfg.devices.front());
        const auto seq = cfg.sequence;
        if (ids.size() != cfg.batch * seq || targets.size() != ids.size() ||
            (!lengths.empty() && lengths.size() != cfg.batch))
            throw std::invalid_argument("expected one global batch of ids, targets and row lengths");
        std::vector<int> valid_lengths = lengths;
        if (lengths.empty()) valid_lengths.assign(cfg.batch, static_cast<int>(seq));
        std::size_t valid = 0;
        for (std::size_t row = 0; row < cfg.batch; ++row) {
            auto len = static_cast<std::size_t>(valid_lengths[row]);
            if (len > seq) throw std::invalid_argument("invalid row length");
            for (std::size_t j = 0; j < len; ++j) {
                auto i = row * seq + j;
                if (ids[i] >= cfg.model.vocab_size) throw std::out_of_range("invalid token");
                if (targets[i] == ignore) continue;
                if (targets[i] < 0 || static_cast<std::size_t>(targets[i]) >= cfg.model.vocab_size)
                    throw std::out_of_range("invalid target");
                ++valid;
            }
        }
        if (!valid) throw std::invalid_argument("batch has no valid targets");
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        auto elapsed = [&]() {
            auto now = Clock::now();
            double dt = std::chrono::duration<double>(now - start).count();
            start = now;
            return dt;
        };
        CudaStepStats stats;
        for (auto& r : replicas) {
            r->device.select();
            r->section = {};
            r->start_marks();
            r->clear_gradients();
            r->mark(r->section.clear_gradients);
            r->inv_count = 1.f / static_cast<float>(valid);
        }
        const auto micro = plan->micro;
        const auto stride = micro * replicas.size();
        std::vector<std::uint32_t> x(micro * seq);
        std::vector<std::int64_t> y(micro * seq);
        std::vector<int> lens(micro);
        for (std::size_t base = 0; base < cfg.batch; base += stride) {
            // Ranks without rows still own shards and take part in the update.
            const auto count = std::min(stride, cfg.batch - base);
            const auto active = std::min(count, replicas.size());
            for (std::size_t rank = 0; rank < active; ++rank) {
                auto& r = *replicas[rank];
                r.device.select();
                std::fill(x.begin(), x.end(), 0);
                std::fill(y.begin(), y.end(), ignore);
                std::fill(lens.begin(), lens.end(), 0);
                for (std::size_t j = rank; j < count; j += active) {
                    const auto row = base + j, local = j / active;
                    lens[local] = valid_lengths[row];
                    std::copy_n(ids.data() + row * seq, lens[local], x.data() + local * seq);
                    std::copy_n(targets.data() + row * seq, lens[local], y.data() + local * seq);
                }
                r.forward(x, y, ignore, lens);
            }
            sync();
            stats.forward_seconds += elapsed();
            for (std::size_t i = 0; i < active; ++i) {
                replicas[i]->device.select();
                replicas[i]->backward();
            }
            sync();
            for (std::size_t i = 0; i < active; ++i) {
                auto& r = *replicas[i];
                r.device.select();
                float loss;
                r.download(&loss, r.loss, sizeof(float));
                stats.loss += loss;
            }
            stats.backward_seconds += elapsed();
        }
        reduce();
        const auto reduction = elapsed();
        stats.backward_seconds += reduction;
        bool finite = std::isfinite(stats.loss);
        for (auto& r : replicas) {
            r->device.select();
            bool usable = false;
            stats.gradient_norm = std::hypot(stats.gradient_norm, r->gradient_norm(&usable));
            finite &= usable;
        }
        const auto norm_time = elapsed();
        stats.backward_seconds += norm_time;
        if (finite && apply) {
            const auto scale = stats.gradient_norm > cfg.clip_grad_norm ?
                static_cast<float>(cfg.clip_grad_norm / stats.gradient_norm) : 1.f;
            const auto b1 = 1.0 - std::pow(double(cfg.beta1), double(step + 1));
            const auto b2 = 1.0 - std::pow(double(cfg.beta2), double(step + 1));
            for (auto& r : replicas) {
                r->device.select();
                if (scale != 1.f) for (auto& p : r->params) if (p.owned)
                    scale_kernel<<<blocks_for(p.count), kThreads>>>(p.grad, p.count, scale);
                r->update(cfg.learning_rate, b1, b2);
            }
            sync();
            broadcast();
            ++step;
            stats.updated = true;
            stats.update_seconds = elapsed();
        }
        stats.skipped_nonfinite = !finite;
        if (!finite) for (auto& r : replicas) {
            r->device.select();
            r->clear_gradients();
        }
        stats.profile = replicas.front()->section;
        stats.profile.transferred_bytes = 0;
        for (auto& r : replicas) stats.profile.transferred_bytes += r->section.transferred_bytes;
        stats.profile.reduction = reduction;
        stats.profile.gradient_norm = norm_time;
        stats.profile.optimizer = stats.update_seconds;
        return stats;
    }

    void load_parameter(std::size_t i, const checkpoint::TensorRecord& record) {
        auto& r = owner(i);
        r.device.select();
        auto& p = r.params[i];
        if (p.name != record.name || record.tensor.shape() != p.shape)
            throw std::invalid_argument("expected " + p.name + " " + shape_string(p.shape) +
                                        ", got " + record.name + " " + shape_string(record.tensor.shape()));
        auto src = record.tensor.data().data();
        if (p.host_weight) std::memcpy(p.host_weight, src, p.count * sizeof(float));
        else r.upload(src, p.value, p.count * sizeof(float));
    }

    void load_moment(std::size_t i, bool second, const std::vector<float>& values) {
        auto& r = owner(i);
        r.device.select();
        auto& p = r.params[i];
        if (values.size() != p.count) throw std::invalid_argument("moment size mismatch");
        if (cfg.offload_optimizer) p.moments[second].write(0, p.count, values.data());
        else r.upload(values.data(), second ? p.second : p.first, p.count * sizeof(float));
    }

    checkpoint::TensorRecord parameter(std::size_t i) const {
        auto& r = owner(i);
        r.device.select();
        const auto& p = r.params[i];
        auto tensor = tensor::Tensor::zeros(p.shape);
        auto dst = tensor.mutable_data().data();
        if (p.host_weight) std::memcpy(dst, p.host_weight, p.count * sizeof(float));
        else r.download(dst, p.value, p.count * sizeof(float));
        return {p.name, std::move(tensor)};
    }

    std::vector<float> moment(std::size_t i, bool second) const {
        auto& r = owner(i);
        r.device.select();
        auto& p = r.params[i];
        std::vector<float> v(p.count);
        if (cfg.offload_optimizer) p.moments[second].read(0, p.count, v.data());
        else r.download(v.data(), second ? p.second : p.first, p.count * sizeof(float));
        return v;
    }

    std::vector<std::vector<float>> moments(bool second) const {
        DeviceScope guard(cfg.devices.front());
        std::vector<std::vector<float>> result;
        for (std::size_t i = 0; i < plan->tensors.size(); ++i)
            result.push_back(moment(i, second));
        return result;
    }
};

bool CudaTrainer::available() noexcept {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
    return count > 0;
}

std::string CudaTrainer::device_name(int device) {
    if (!available()) return "none";
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) return "unknown";
    return std::string(properties.name) + " (sm_" + std::to_string(properties.major) +
           std::to_string(properties.minor) + ", " +
           std::to_string(properties.totalGlobalMem / (1024ull * 1024ull * 1024ull)) +
           " GiB, " + std::to_string(properties.multiProcessorCount) + " SMs)";
}

std::string CudaTrainer::memory_summary(int device) {
    if (!available()) return "none";
    DeviceScope guard(device);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return "unknown";
    return std::to_string(free_bytes >> 20) + " MiB free of " +
           std::to_string(total_bytes >> 20) + " MiB";
}

CudaTrainer::CudaTrainer(const CudaTrainConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

CudaTrainer::CudaTrainer(const CudaTrainConfig& config, const std::string& path,
                         checkpoint::Checkpoint& metadata) : CudaTrainer(config) {
    DeviceScope guard(impl_->cfg.devices.front());
    auto restored = checkpoint::load_streamed(path, {
        impl_->plan->tensors.size(),
        [this](std::size_t i, const checkpoint::TensorRecord& record) {
            impl_->load_parameter(i, record);
        },
        [this](std::size_t i, bool second, const std::vector<float>& values) {
            impl_->load_moment(i, second, values);
        }
    });
    if (restored.model_json != config.model.to_json() || restored.step != restored.optimizer_step)
        throw std::invalid_argument("checkpoint configuration or optimizer step mismatch");
    impl_->sync();
    impl_->broadcast();
    impl_->step = restored.optimizer_step;
    metadata = std::move(restored);
}

CudaTrainer::~CudaTrainer() = default;

CudaTrainer::CudaTrainer(CudaTrainer&&) noexcept = default;

CudaTrainer& CudaTrainer::operator=(CudaTrainer&&) noexcept = default;

const model::ChimeraConfig& CudaTrainer::config() const noexcept { return impl_->cfg.model; }

std::uint64_t CudaTrainer::parameter_count() const noexcept {
    return impl_->replicas.front()->total_parameters;
}

std::uint64_t CudaTrainer::optimizer_step() const noexcept { return impl_->step; }

std::vector<std::string> CudaTrainer::parameter_names() const {
    std::vector<std::string> names;
    for (const auto& entry : impl_->replicas.front()->params) names.push_back(entry.name);
    return names;
}

void CudaTrainer::load_parameters(const std::vector<checkpoint::TensorRecord>& records) {
    DeviceScope guard(impl_->cfg.devices.front());
    for (const auto& record : records) {
        impl_->load_parameter(impl_->replicas.front()->index.at(record.name), record);
    }
    impl_->sync();
    impl_->broadcast();
}

std::vector<checkpoint::TensorRecord> CudaTrainer::parameters() const {
    DeviceScope guard(impl_->cfg.devices.front());
    std::vector<checkpoint::TensorRecord> records;
    for (std::size_t i = 0; i < impl_->plan->tensors.size(); ++i)
        records.push_back(impl_->parameter(i));
    return records;
}

void CudaTrainer::save_checkpoint(const std::string& path,
                                  const checkpoint::Checkpoint& metadata) const {
    DeviceScope guard(impl_->cfg.devices.front());
    if (metadata.optimizer_step != impl_->step || metadata.step != impl_->step ||
        metadata.model_json != impl_->cfg.model.to_json())
        throw std::invalid_argument("checkpoint metadata differs from trainer state");
    checkpoint::save_streamed(path, metadata, {
        impl_->plan->tensors.size(),
        [this](std::size_t i) { return impl_->parameter(i); },
        [this](std::size_t i, bool second) { return impl_->moment(i, second); }
    });
}

std::vector<std::vector<float>> CudaTrainer::first_moments() const { return impl_->moments(0); }
std::vector<std::vector<float>> CudaTrainer::second_moments() const { return impl_->moments(1); }

void CudaTrainer::restore_optimizer(std::uint64_t optimizer_step,
                                    const std::vector<std::vector<float>>& first,
                                    const std::vector<std::vector<float>>& second) {
    DeviceScope guard(impl_->cfg.devices.front());
    const auto& params = impl_->replicas.front()->params;
    if (first.size() != params.size() || second.size() != params.size())
        throw std::invalid_argument("optimizer parameter count mismatch");
    for (std::size_t i = 0; i < params.size(); ++i)
        if (first[i].size() != params[i].count || second[i].size() != params[i].count)
            throw std::invalid_argument("optimizer moment size mismatch for " + params[i].name);
    for (std::size_t i = 0; i < params.size(); ++i) {
        impl_->load_moment(i, false, first[i]);
        impl_->load_moment(i, true, second[i]);
    }
    impl_->step = optimizer_step;
}

CudaStepStats CudaTrainer::step(const std::vector<std::uint32_t>& ids,
                                const std::vector<std::int64_t>& targets,
                                std::int64_t ignore_index,
                                const std::vector<int>& lengths) {
    return impl_->run_step(ids, targets, ignore_index, true, lengths);
}

std::vector<std::vector<float>> CudaTrainer::gradients_for(
    const std::vector<std::uint32_t>& ids, const std::vector<std::int64_t>& targets,
    std::int64_t ignore_index, double* loss, const std::vector<int>& lengths) {
    const auto stats = impl_->run_step(ids, targets, ignore_index, false, lengths);
    if (loss != nullptr) *loss = stats.loss;
    std::vector<std::vector<float>> gradients;
    if (stats.skipped_nonfinite) throw std::domain_error("nonfinite GPU gradients or loss");
    DeviceScope guard(impl_->cfg.devices.front());
    for (std::size_t i = 0; i < impl_->plan->tensors.size(); ++i) {
        auto& r = impl_->owner(i);
        r.device.select();
        const auto& p = r.params[i];
        r.download(gradients.emplace_back(p.count).data(), p.grad, p.count * sizeof(float));
    }
    return gradients;
}

void CudaTrainer::zero_gradients() {
    DeviceScope guard(impl_->cfg.devices.front());
    for (auto& r : impl_->replicas) {
        r->device.select();
        r->clear_gradients();
    }
}

void CudaTrainer::set_learning_rate(float rate) {
    if (!std::isfinite(rate) || rate < 0) throw std::invalid_argument("invalid learning rate");
    impl_->cfg.learning_rate = rate;
}

std::string CudaTrainer::memory_report(bool detailed) const {
    std::ostringstream out;
    const auto& plan = *impl_->plan;
    out << "  microbatch per GPU  " << plan.micro << ", activations "
        << (plan.policy == ActivationPolicy::Keep ? "keep" :
            plan.policy == ActivationPolicy::Host ? "host" : "recompute") << '\n';
    out << "  transformer weights " << (impl_->cfg.offload_weights ? "RAM" : "GPU")
        << ", AdamW " << (impl_->cfg.compress_moments ? "RAM int8" :
                         impl_->cfg.offload_optimizer ? "RAM" : "GPU") << '\n';
    for (auto& r : impl_->replicas) {
        const auto& b = plan.budgets[r->rank];
        out << "  GPU " << r->device.id << " MiB  total " << double(b.bytes()) / MiB
            << "  weights " << double(b.weights) / MiB << "  gradients " << double(b.gradients) / MiB
            << "  AdamW " << double(b.optimizer) / MiB << "  staging " << double(b.staging) / MiB
            << "  attention+io " << double(b.io) / MiB << "  arena " << double(b.arena) / MiB
            << "  peak arena used " << double(r->peak) / MiB << "  RAM offload "
            << double(b.host) / MiB << '\n';
    }
    if (detailed) {
        for (std::size_t i = 0; i < plan.layer_bytes.size(); ++i)
            out << "  layer " << i << " full activation bytes " << plan.layer_bytes[i] << '\n';
        for (std::size_t i = 0; i < plan.tensors.size(); ++i) {
            auto& r = impl_->owner(i);
            const auto& p = r.params[i];
            out << "  " << p.name << " bytes " << p.count * sizeof(float)
                << " owner GPU " << r.device.id << " weights "
                << (p.host_weight ? "RAM" : plan.tensors[i].layer == plan.layer_bytes.size() ?
                    "replicated" : "local") << '\n';
        }
    }
    return out.str();
}

}  // namespace chimera::train
