#include "chimera/train/cuda_trainer.hpp"

#include "chimera/model/model.hpp"
#include "chimera/train/trainable_model.hpp"

#include <cublas_v2.h>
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
// Fidelity notes, so nothing here is a silent approximation:
//   * FP32 throughout, including the double-precision accumulators the CPU path uses
//     for norms and the DeltaNet gate reductions
//   * the DeltaNet state keeps the CPU [di * head_dim + dv] layout and the same
//     reverse adjoint, including recomputing the previous state from the saved history
//   * the windowed GQA uses the same sorted, de-duplicated position set, so padded
//     rows and the local/historical overlap are identical
//   * the Engram gather uses model::EngramMemory::hash_ngram directly, so the row
//     mapping cannot drift
//
// Documented limits:
//   * the DeltaNet forward and backward run one thread per (batch, head). That is the
//     mapping that is provably identical to the CPU recursion, not the fastest one;
//     the 64-wide state recurrence has no cross-position parallelism to exploit
//   * the DeltaNet adjoint needs every intermediate state, so history is
//     batch * heads * sequence * head_dim^2 floats per layer
//   * no BF16 and no tensor cores; Pascal has neither

namespace chimera::train {
namespace {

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

cublasHandle_t& blas() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) check_blas(cublasCreate(&handle), "create");
    return handle;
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

    for (int c = threadIdx.x; c < columns; c += threads) {
        float probability = expf(source[c] - maximum) / sum;
        if (valid && c == static_cast<int>(target)) probability -= 1.0F;
        gradient[c] = valid ? probability * inv_count : 0.0F;
    }
    if (threadIdx.x == 0 && valid) {
        atomicAdd(loss, (log_sum - source[target]) * inv_count);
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

__global__ void conv_backward_kernel(float* d_input, float* d_weights,
                                     const float* d_output, const float* input,
                                     const float* weights, int batch, int sequence,
                                     int width, int kernel, const int* lengths) {
    const int stride = gridDim.x * blockDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < batch * sequence * width;
         index += stride) {
        const int row = index / width;
        const int channel = index - row * width;
        const int b = row / sequence;
        const int pos = row - b * sequence;
        if (pos >= lengths[b]) continue;
        const float upstream = d_output[index];
        for (int tap = 0; tap < kernel && tap <= pos; ++tap) {
            atomicAdd(&d_weights[channel * kernel + tap],
                      upstream * input[(row - tap) * width + channel]);
            atomicAdd(&d_input[(row - tap) * width + channel],
                      upstream * weights[channel * kernel + tap]);
        }
    }
}

__device__ void rope_angle(int pos, int pair, int head_dim, double theta, float& cosine,
                           float& sine) {
    const double angle = static_cast<double>(pos) /
                         pow(theta, static_cast<double>(2 * pair) /
                                        static_cast<double>(head_dim));
    cosine = static_cast<float>(cos(angle));
    sine = static_cast<float>(sin(angle));
}

// Every thread owns one rotation pair, so the interleaved layout is written exactly
// once. Indexing by pair instead of by element is what makes that true.
__global__ void rope_forward_kernel(float* out, const float* input, int rows,
                                    int sequence, int heads, int head_dim, double theta) {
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
        float cosine = 0.0F;
        float sine = 0.0F;
        rope_angle(pos, pair, head_dim, theta, cosine, sine);
        const float even = input[base];
        const float odd = input[base + 1];
        out[base] = even * cosine - odd * sine;
        out[base + 1] = even * sine + odd * cosine;
    }
}

__global__ void rope_backward_kernel(float* d_input, const float* grad, int rows,
                                     int sequence, int heads, int head_dim, double theta) {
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
        float cosine = 0.0F;
        float sine = 0.0F;
        rope_angle(pos, pair, head_dim, theta, cosine, sine);
        const float even = grad[base];
        const float odd = grad[base + 1];
        d_input[base] = even * cosine + odd * sine;
        d_input[base + 1] = -even * sine + odd * cosine;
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

__global__ void attention_forward_kernel(float* context, float* probabilities,
                                         int* positions_scratch, float* score_scratch,
                                         const float* queries, const float* keys,
                                         const float* values, int batch, int sequence,
                                         int heads, int kv_heads, int head_dim,
                                         int local_window, const int* historical_blocks,
                                         int historical_count, int historical_size,
                                         int capacity, const int* lengths) {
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
    for (int i = 0; i < count; ++i) {
        const int key_base = (b * sequence + positions[i]) * key_width + kv_head * head_dim;
        float score = 0.0F;
        for (int d = 0; d < head_dim; ++d) score += queries[query_base + d] * keys[key_base + d];
        scores[i] = score * scale;
        maximum = fmaxf(maximum, scores[i]);
    }
    float denominator = 0.0F;
    for (int i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - maximum);
        denominator += scores[i];
    }
    const float inverse = denominator > 0.0F ? 1.0F / denominator : 0.0F;
    for (int d = 0; d < head_dim; ++d) context[query_base + d] = 0.0F;
    for (int i = 0; i < count; ++i) {
        const float probability = scores[i] * inverse;
        probability_row[i] = probability;
        const int value_base = (b * sequence + positions[i]) * key_width + kv_head * head_dim;
        for (int d = 0; d < head_dim; ++d) {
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
__global__ void attention_score_backward_kernel(
    const float* d_context, const float* probabilities, int* positions_scratch,
    float* d_probability_scratch, const float* values, float* dense_p, float* dense_w,
    int batch, int sequence, int heads, int kv_heads, int head_dim, int local_window,
    const int* historical_blocks, int historical_count, int historical_size, int capacity,
    const int* lengths) {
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
    for (int i = 0; i < count; ++i) {
        const int value_base = (b * sequence + positions[i]) * key_width + kv_head * head_dim;
        float total_probability = 0.0F;
        for (int d = 0; d < head_dim; ++d) {
            total_probability += upstream[d] * values[value_base + d];
        }
        d_probability[i] = total_probability;
        dot += probability_row[i] * total_probability;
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
__global__ void deltanet_forward_kernel(float* out, float* history,
                                        const float* queries, const float* keys,
                                        const float* values, const float* gates,
                                        const float* beta_raw, const float* decay_raw,
                                        int batch, int sequence, int heads, int head_dim,
                                        const int* lengths, bool store_history) {
    const int b = blockIdx.x / heads;
    const int head = blockIdx.x - b * heads;
    const int length = lengths[b];
    if (length == 0) return;
    const int dv = threadIdx.x;
    const int state_size = head_dim * head_dim;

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
        // Eight independent loads in flight: this loop is a dependent chain of shared
        // reads, and with one warp per block there is no other warp to hide the latency.
#pragma unroll 8
        for (int di = 0; di < head_dim; ++di) {
            prediction += normalized_k[di] * state[di * head_dim + dv];
        }
        const float correction = beta_gate * (values[base + dv] - prediction);
        float result = 0.0F;
        // Update and output projection in one pass over the column: the third traversal
        // the obvious version does costs another 32 shared loads per position.
#pragma unroll 8
        for (int di = 0; di < head_dim; ++di) {
            float& recurrent = state[di * head_dim + dv];
            recurrent = decay_gate * recurrent + normalized_k[di] * correction;
            result += normalized_q[di] * recurrent;
        }
        out[base + dv] = dsilu(gates[base + dv]) * result;
        if (store_history) {
            float* slot = history +
                ((static_cast<std::size_t>(b) * heads + head) * sequence + pos) * state_size;
            for (int di = 0; di < head_dim; ++di) {
                slot[di * head_dim + dv] = state[di * head_dim + dv];
            }
        }
        // The next position overwrites the normalised pair; nobody may still be reading it.
        __syncthreads();
    }
}

__global__ void deltanet_backward_kernel(
    float* d_queries, float* d_keys, float* d_values, float* d_gates, float* d_beta,
    float* d_decay, const float* d_out, const float* history, const float* queries,
    const float* keys, const float* values, const float* gates, const float* beta_raw,
    const float* decay_raw, int batch, int sequence, int heads, int head_dim,
    const int* lengths) {
    const int b = blockIdx.x / heads;
    const int head = blockIdx.x - b * heads;
    const int length = lengths[b];
    if (length == 0) return;
    const int dv = threadIdx.x;
    const int state_size = head_dim * head_dim;
    // Padded row pitch. The state is read two ways: lane dv walks a column, and lane dv
    // reads row dv. With pitch == head_dim the second pattern puts every lane on one bank
    // when head_dim is a multiple of 32, serialising it; the +1 offset makes both
    // conflict free.
    const int pitch = head_dim + 1;

    extern __shared__ float shared[];
    float* adjoint = shared;                        // this lane's column of dS
    float* state_a = adjoint + head_dim * pitch;
    float* state_b = state_a + head_dim * pitch;
    float* buffers[2] = {state_a, state_b};
    int current_slot = 0;
    float* normalized_q = state_b + head_dim * pitch;
    float* normalized_k = normalized_q + head_dim;
    float* residual = normalized_k + head_dim;
    float* dy = residual + head_dim;
    float* dr = dy + head_dim;
    float* d_normalized_q = dr + head_dim;
    float* d_normalized_k = d_normalized_q + head_dim;
    // Per-lane partials of the two gate scalars, reduced in place by the tree below.
    float* gate_beta = d_normalized_k + head_dim;
    float* gate_gamma = gate_beta + head_dim;

    for (int di = 0; di < head_dim; ++di) adjoint[di * pitch + dv] = 0.0F;
    // S_{length-1} is the first state the backward needs, and it becomes S_pos for the
    // next iteration, so stage it once before the loop.
    {
        const std::size_t block_base =
            (static_cast<std::size_t>(b) * heads + head) * sequence;
        const float* last_global = history + (block_base + length - 1) * state_size;
#pragma unroll 8
        for (int di = 0; di < head_dim; ++di) {
            state_a[di * pitch + dv] = last_global[di * head_dim + dv];
        }
    }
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
        // S_pos is already in the buffer the previous iteration left behind, so only
        // S_{pos-1} is read: the backward touches each state once instead of twice, which
        // is 67 MB per layer per step at batch 8.
        float* current = buffers[current_slot];
        float* previous = buffers[1 - current_slot];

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

        // Stage S_{pos-1} into the other buffer while this iteration reads S_pos.
        if (has_previous) {
            const float* previous_global = history + (block_base + pos - 1) * state_size;
#pragma unroll 8
            for (int di = 0; di < head_dim; ++di) {
                previous[di * pitch + dv] = previous_global[di * head_dim + dv];
            }
        }
        __syncthreads();

        float prediction = 0.0F;
        if (has_previous) {
#pragma unroll 8
            for (int di = 0; di < head_dim; ++di) {
                prediction += normalized_k[di] * previous[di * pitch + dv];
            }
        }
        residual[dv] = values[base + dv] - prediction;

        float result = 0.0F;
#pragma unroll 8
        for (int di = 0; di < head_dim; ++di) {
            result += normalized_q[di] * current[di * pitch + dv];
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
#pragma unroll 8
        for (int di = 0; di < head_dim; ++di) {
            float& adjoint_value = adjoint[di * pitch + dv];
            adjoint_value += normalized_q[di] * dy[dv];
            total += adjoint_value * normalized_k[di];
        }
        dr[dv] = beta_gate * total;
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
                gamma_partial += adjoint[di * pitch + dv] * previous[di * pitch + dv];
            }
        }
        {
            float sum_q = 0.0F;
            float sum_residual = 0.0F;
            for (int d = 0; d < head_dim; ++d) {
                sum_q += current[dv * pitch + d] * dy[d];
                sum_residual += adjoint[dv * pitch + d] * residual[d];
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

        // Reduce both partials with a doubling tree in shared memory: exact for any
        // head_dim, and one barrier per level. A warp shuffle would be cheaper but only
        // defined for a full warp, and the 1M geometry uses head_dim 16.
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

        if (dv == 0) {
            d_beta[gate_row] += gate_beta[0] * beta_gate * (1.0F - beta_gate);
            if (has_previous) {
                d_decay[gate_row] +=
                    gate_gamma[0] * decay_gate * (1.0F - decay_gate);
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

#pragma unroll 8
        for (int di = 0; di < head_dim; ++di) {
            adjoint[di * pitch + dv] =
                decay_gate * adjoint[di * pitch + dv] - normalized_k[di] * dr[dv];
        }
        current_slot ^= 1;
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

__global__ void grad_stats_kernel(const float* data, std::size_t count, double* sum,
                                  int* nonfinite) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    // Accumulate in float per thread: the double version ran at 1/32 issue rate on GP104
    // and, worse, every block then contended on one atomicAdd. The block total is still
    // widened to double before the atomic.
    float local = 0.0F;
    int bad = 0;
    const std::size_t vectors = count / 4;
    const float4* data4 = reinterpret_cast<const float4*>(data);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vectors; i += stride) {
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
    for (std::size_t i = vectors * 4 + static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
         i < count; i += stride) {
        const float value = data[i];
        if (!(value >= -FLT_MAX && value <= FLT_MAX)) bad = 1;
        else local += value * value;
    }
    if (local != 0.0F) atomicAdd(sum, static_cast<double>(local));
    if (bad != 0) atomicExch(nonfinite, 1);
}

struct TrainParam {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t count = 0;
    float* value = nullptr;
    float* grad = nullptr;
    float* first = nullptr;
    float* second = nullptr;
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

struct CudaTrainer::Impl {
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
    std::uint64_t step = 0;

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

    // Section timing. start_marks() stamps the clock; mark(slot) synchronises and adds
    // the elapsed interval to `slot`. All no-ops unless profile_sections is set.
    CudaProfile section;
    std::chrono::steady_clock::time_point last_mark{};
    void start_marks();
    void mark(double& slot);

    explicit Impl(const CudaTrainConfig& config);
    ~Impl();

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
    CudaStepStats run_step(const std::vector<std::uint32_t>& flat_ids,
                           const std::vector<std::int64_t>& flat_targets,
                           std::int64_t ignore, bool apply_update,
                           const std::vector<int>& host_lengths);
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

CudaTrainer::Impl::Impl(const CudaTrainConfig& config) : cfg(config), mc(config.model) {
    if (!available()) throw std::runtime_error("no CUDA device is available");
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
    if (cfg.arena_bytes < (16ull << 20)) {
        throw std::invalid_argument("CUDA training arena must be at least 16 MiB");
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

    check(cudaSetDevice(0), "set device");
    // The DeltaNet backward keeps the adjoint and both staged states in dynamic shared
    // memory: 3 * head_dim * (head_dim + 1) + 9 * head_dim floats. At head_dim 64 that is
    // 51 KiB, above the 48 KiB default, so the kernel needs the larger carve-out. Pascal
    // allows 96 KiB.
    {
        const std::size_t backward_shared =
            3 * head_dim * (head_dim + 1) + 9 * head_dim;
        if (backward_shared * sizeof(float) > 48ull * 1024ull) {
            check(cudaFuncSetAttribute(deltanet_backward_kernel,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(backward_shared * sizeof(float))),
                  "reserve DeltaNet backward shared memory");
        }
    }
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
        TrainableChimera host(mc, cfg.seed, 8ull * 1024ull * 1024ull * 1024ull);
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
            check(cudaMalloc(reinterpret_cast<void**>(&entry.value),
                             entry.count * sizeof(float)),
                  "malloc parameter");
            check(cudaMalloc(reinterpret_cast<void**>(&entry.grad),
                             entry.count * sizeof(float)),
                  "malloc gradient");
            check(cudaMalloc(reinterpret_cast<void**>(&entry.first),
                             entry.count * sizeof(float)),
                  "malloc first moment");
            check(cudaMalloc(reinterpret_cast<void**>(&entry.second),
                             entry.count * sizeof(float)),
                  "malloc second moment");
            check(cudaMemset(entry.grad, 0, entry.count * sizeof(float)), "clear gradient");
            check(cudaMemset(entry.first, 0, entry.count * sizeof(float)), "clear moment");
            check(cudaMemset(entry.second, 0, entry.count * sizeof(float)), "clear moment");
            upload(parameter->value.data().data(), entry.value,
                   entry.count * sizeof(float));
            index.emplace(entry.name, params.size());
            total_parameters += entry.count;
            params.push_back(std::move(entry));
        }
    }

    // A rented card is often not empty. A previous run can leave an orphaned context, or
    // another tenant can hold the memory, and a bare cudaMalloc failure says nothing about
    // which. Report what is actually free.
    {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "query device memory");
        if (cfg.arena_bytes > free_bytes) {
            throw std::runtime_error(
                "arena needs " + std::to_string(cfg.arena_bytes >> 20) + " MiB but only " +
                std::to_string(free_bytes >> 20) + " MiB of " +
                std::to_string(total_bytes >> 20) +
                " MiB is free; lower --arena-mb, or if nvidia-smi shows no process for that "
                "memory the context is orphaned and `sudo fuser -k /dev/nvidia*` (or a reboot) "
                "is needed to reclaim it");
        }
    }
    check(cudaMalloc(reinterpret_cast<void**>(&arena), cfg.arena_bytes), "malloc arena");
    arena_bytes = cfg.arena_bytes;

    const std::size_t id_bytes = rows * sizeof(std::uint32_t);
    const std::size_t target_bytes = rows * sizeof(long long);
    const std::size_t length_bytes = batch * sizeof(int);
    check(cudaMalloc(reinterpret_cast<void**>(&ids), id_bytes), "malloc ids");
    check(cudaMalloc(reinterpret_cast<void**>(&targets), target_bytes), "malloc targets");
    check(cudaMalloc(reinterpret_cast<void**>(&lengths), length_bytes), "malloc lengths");
    check(cudaMalloc(reinterpret_cast<void**>(&bigram_rows), rows * sizeof(int)),
          "malloc bigram rows");
    check(cudaMalloc(reinterpret_cast<void**>(&trigram_rows), rows * sizeof(int)),
          "malloc trigram rows");
    check(cudaMalloc(reinterpret_cast<void**>(&loss), sizeof(float)), "malloc loss");
    check(cudaMalloc(reinterpret_cast<void**>(&norm_sum), sizeof(double)), "malloc norm");
    check(cudaMalloc(reinterpret_cast<void**>(&nonfinite), sizeof(int)), "malloc flag");
    if (historical_count > 0) {
        std::vector<int> host_blocks(mc.historical_attention_blocks.begin(),
                                     mc.historical_attention_blocks.end());
        check(cudaMalloc(reinterpret_cast<void**>(&historical_blocks),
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
        check(cudaMalloc(reinterpret_cast<void**>(&attn_positions), slots * sizeof(int)),
              "malloc attention positions");
        check(cudaMalloc(reinterpret_cast<void**>(&attn_scratch), slots * sizeof(float)),
              "malloc attention scratch");
        // Dense [b][head][i][j] pairs. These are what let the query and key/value gradient
        // passes be gathers instead of atomics.
        const std::size_t dense = rows * heads * sequence;
        check(cudaMalloc(reinterpret_cast<void**>(&attn_dense_p), dense * sizeof(float)),
              "malloc attention probabilities");
        check(cudaMalloc(reinterpret_cast<void**>(&attn_dense_w), dense * sizeof(float)),
              "malloc attention weights");
    }

    saved.resize(layers);
    work.resize(layers);
}

CudaTrainer::Impl::~Impl() {
    for (auto& entry : params) {
        if (entry.value != nullptr) cudaFree(entry.value);
        if (entry.grad != nullptr) cudaFree(entry.grad);
        if (entry.first != nullptr) cudaFree(entry.first);
        if (entry.second != nullptr) cudaFree(entry.second);
    }
    if (arena != nullptr) cudaFree(arena);
    if (ids != nullptr) cudaFree(ids);
    if (targets != nullptr) cudaFree(targets);
    if (lengths != nullptr) cudaFree(lengths);
    if (bigram_rows != nullptr) cudaFree(bigram_rows);
    if (trigram_rows != nullptr) cudaFree(trigram_rows);
    if (historical_blocks != nullptr) cudaFree(historical_blocks);
    if (attn_positions != nullptr) cudaFree(attn_positions);
    if (attn_scratch != nullptr) cudaFree(attn_scratch);
    if (attn_dense_p != nullptr) cudaFree(attn_dense_p);
    if (attn_dense_w != nullptr) cudaFree(attn_dense_w);
    if (loss != nullptr) cudaFree(loss);
    if (norm_sum != nullptr) cudaFree(norm_sum);
    if (nonfinite != nullptr) cudaFree(nonfinite);
}

float* CudaTrainer::Impl::alloc(std::size_t count) {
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
    return pointer;
}

float* CudaTrainer::Impl::alloc0(std::size_t count) {
    float* pointer = alloc(count);
    zero(pointer, count);
    return pointer;
}

void CudaTrainer::Impl::zero(float* data, std::size_t count) {
    if (count == 0) return;
    zero_kernel<<<blocks_for(count), kThreads>>>(data, count);
}

void CudaTrainer::Impl::upload(const void* source, void* destination, std::size_t bytes) {
    check(cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice), "upload");
}

void CudaTrainer::Impl::download(void* destination, const void* source, std::size_t bytes) {
    check(cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost), "download");
}

TrainParam& CudaTrainer::Impl::param(const std::string& name) {
    const auto entry = index.find(name);
    if (entry == index.end()) throw std::out_of_range("no CUDA parameter named " + name);
    return params[entry->second];
}

const TrainParam& CudaTrainer::Impl::param(const std::string& name) const {
    const auto entry = index.find(name);
    if (entry == index.end()) throw std::out_of_range("no CUDA parameter named " + name);
    return params[entry->second];
}

void CudaTrainer::Impl::start_marks() {
    if (!cfg.profile_sections) return;
    check(cudaDeviceSynchronize(), "profile sync");
    last_mark = std::chrono::steady_clock::now();
}

void CudaTrainer::Impl::mark(double& slot) {
    if (!cfg.profile_sections) return;
    check(cudaDeviceSynchronize(), "profile sync");
    const auto now = std::chrono::steady_clock::now();
    slot += std::chrono::duration<double>(now - last_mark).count();
    last_mark = now;
}

void CudaTrainer::Impl::ensure_backward_buffers() {
    if (buffers_ready) return;
    d_tail_hidden = alloc(rows * hidden);
    d_tail_final = alloc(rows * hidden);
    d_tail_memory = alloc(rows * hidden);
    d_features = alloc(rows * factor);
    for (std::size_t layer_index = 0; layer_index < layers; ++layer_index) {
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

void CudaTrainer::Impl::forward(const std::vector<std::uint32_t>& flat_ids,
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

    for (std::size_t layer = 0; layer < layers; ++layer) {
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
            s.history = alloc(history_floats);
            s.mixed_input = alloc0(rows * dwidth);
            const int shared_bytes =
                static_cast<int>((state_size + 2 * head_dim) * sizeof(float));
            deltanet_forward_kernel<<<static_cast<int>(batch * delta_heads),
                                      static_cast<int>(head_dim), shared_bytes>>>(
                s.mixed_input, s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(delta_heads), static_cast<int>(head_dim),
                lengths, true);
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
                s.rq, s.qp, static_cast<int>(rows), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(head_dim), mc.rope_theta);
            rope_forward_kernel<<<blocks_for(rows * kwidth / 2), kThreads>>>(
                s.rk, s.kp, static_cast<int>(rows), static_cast<int>(sequence),
                static_cast<int>(kv_heads), static_cast<int>(head_dim), mc.rope_theta);
            s.probabilities = alloc(rows * heads * attn_capacity);
            s.mixed_input = alloc0(rows * qwidth);
            attention_forward_kernel<<<blocks_for(rows * heads), kThreads>>>(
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
        dh = next;
        mark(mc.layer_pattern[layer] == model::LayerType::DeltaNet
                 ? section.deltanet_forward
                 : section.attention_forward);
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

    std::size_t valid_rows = 0;
    for (const auto target : flat_targets) {
        if (target != ignore && target >= 0 && static_cast<std::size_t>(target) < vocab) {
            ++valid_rows;
        }
    }
    if (valid_rows == 0) throw std::invalid_argument("CUDA training batch has no valid targets");
    d_logits = alloc(rows * vocab);
    const float inv_count = 1.0F / static_cast<float>(valid_rows);
    xent_forward_kernel<<<static_cast<int>(rows), kThreads>>>(
        loss, d_logits, logits, targets, static_cast<int>(rows), static_cast<int>(vocab),
        static_cast<long long>(ignore), inv_count);
    check(cudaGetLastError(), "forward launch");
    mark(section.head);
    // Reserve the backward scratch now, so every later step's activation layout is
    // identical and cannot overlap it.
    ensure_backward_buffers();
}

void CudaTrainer::Impl::backward() {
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

    for (std::size_t layer_index = layers; layer_index-- > 0;) {
        Saved& s = saved[layer_index];
        Backward& g = work[layer_index];
        const std::string prefix = "layers." + std::to_string(layer_index) + ".";
        const bool deltanet = mc.layer_pattern[layer_index] == model::LayerType::DeltaNet;

        zero(g.d_updated, rows * hidden);
        zero(g.d_ffn_input, rows * hidden);
        zero(g.d_ffnout, rows * hidden);
        zero(g.d_fgate, rows * ffn);
        zero(g.d_fup, rows * ffn);
        zero(g.d_product, rows * ffn);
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
            const int shared_bytes =
                static_cast<int>((3 * head_dim * (head_dim + 1) + 9 * head_dim) *
                                 sizeof(float));
            deltanet_backward_kernel<<<static_cast<int>(batch * delta_heads),
                                       static_cast<int>(head_dim), shared_bytes>>>(
                g.d_cq, g.d_ck, g.d_cv, g.d_zp, g.d_betap, g.d_decayp, g.d_mixed_input,
                s.history, s.cq, s.ck, s.cv, s.zp, s.betap, s.decayp,
                static_cast<int>(batch), static_cast<int>(sequence),
                static_cast<int>(delta_heads), static_cast<int>(head_dim),
                lengths);
            zero(g.d_qp, rows * dwidth);
            zero(g.d_kp, rows * dwidth);
            zero(g.d_vp, rows * dwidth);
            conv_backward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
                g.d_qp, param(prefix + "deltanet.q_conv").grad, g.d_cq, s.qp,
                param(prefix + "deltanet.q_conv").value, static_cast<int>(batch),
                static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_backward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
                g.d_kp, param(prefix + "deltanet.k_conv").grad, g.d_ck, s.kp,
                param(prefix + "deltanet.k_conv").value, static_cast<int>(batch),
                static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
            conv_backward_kernel<<<blocks_for(rows * dwidth), kThreads>>>(
                g.d_vp, param(prefix + "deltanet.v_conv").grad, g.d_cv, s.vp,
                param(prefix + "deltanet.v_conv").value, static_cast<int>(batch),
                static_cast<int>(sequence), static_cast<int>(dwidth),
                static_cast<int>(mc.delta_kernel_size), lengths);
        } else {
            const std::size_t qwidth = heads * head_dim;
            const std::size_t kwidth = kv_heads * head_dim;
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
            zero(attn_dense_p, dense_slots);
            zero(attn_dense_w, dense_slots);
            attention_score_backward_kernel<<<blocks_for(rows * heads), kThreads>>>(
                g.d_mixed_input, s.probabilities, attn_positions, attn_scratch, s.vp,
                attn_dense_p, attn_dense_w, static_cast<int>(batch),
                static_cast<int>(sequence), static_cast<int>(heads),
                static_cast<int>(kv_heads), static_cast<int>(head_dim),
                static_cast<int>(mc.local_attention_window), historical_blocks,
                historical_count, static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
            attention_query_grad_kernel<<<blocks_for(rows * qwidth), kThreads>>>(
                g.d_rq, s.rk, attn_dense_w, attn_positions, static_cast<int>(batch),
                static_cast<int>(sequence), static_cast<int>(heads),
                static_cast<int>(kv_heads), static_cast<int>(head_dim),
                static_cast<int>(mc.local_attention_window), historical_blocks,
                historical_count, static_cast<int>(mc.historical_block_size),
                static_cast<int>(attn_capacity), lengths);
            attention_key_value_grad_kernel<<<blocks_for(rows * kwidth), kThreads>>>(
                g.d_rk, g.d_vp, s.rq, g.d_mixed_input, attn_dense_p, attn_dense_w,
                static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(heads),
                static_cast<int>(kv_heads), static_cast<int>(head_dim), lengths);
            zero(g.d_qp, rows * qwidth);
            zero(g.d_kp, rows * kwidth);
            rope_backward_kernel<<<blocks_for(rows * qwidth / 2), kThreads>>>(
                g.d_qp, g.d_rq, static_cast<int>(rows), static_cast<int>(sequence),
                static_cast<int>(heads), static_cast<int>(head_dim), mc.rope_theta);
            rope_backward_kernel<<<blocks_for(rows * kwidth / 2), kThreads>>>(
                g.d_kp, g.d_rk, static_cast<int>(rows), static_cast<int>(sequence),
                static_cast<int>(kv_heads), static_cast<int>(head_dim), mc.rope_theta);
        }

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
        std::swap(dh, g.d_next);
        check(cudaGetLastError(), "backward launch");
        mark(deltanet ? section.deltanet_backward : section.attention_backward);
    }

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

double CudaTrainer::Impl::gradient_norm(bool* finite) {
    check(cudaMemset(norm_sum, 0, sizeof(double)), "clear norm");
    check(cudaMemset(nonfinite, 0, sizeof(int)), "clear flag");
    for (const auto& entry : params) {
        grad_stats_kernel<<<blocks_for(entry.count), kThreads>>>(entry.grad, entry.count,
                                                                 norm_sum, nonfinite);
    }
    check(cudaGetLastError(), "gradient stats launch");
    double sum = 0.0;
    int bad = 0;
    download(&sum, norm_sum, sizeof(double));
    download(&bad, nonfinite, sizeof(int));
    const bool usable = bad == 0 && std::isfinite(sum);
    if (finite != nullptr) *finite = usable;
    return usable ? std::sqrt(sum) : std::numeric_limits<double>::quiet_NaN();
}

void CudaTrainer::Impl::update(float learning_rate, double bias1, double bias2) {
    const float inverse_bias1 = static_cast<float>(1.0 / bias1);
    const float inverse_bias2 = static_cast<float>(1.0 / bias2);
    for (auto& entry : params) {
        adamw_kernel<<<blocks_for(entry.count), kThreads>>>(
            entry.value, entry.first, entry.second, entry.grad, entry.count, learning_rate,
            cfg.beta1, cfg.beta2, cfg.epsilon, cfg.weight_decay, inverse_bias1,
            inverse_bias2);
    }
    check(cudaGetLastError(), "adamw launch");
    check(cudaDeviceSynchronize(), "adamw");
}

void CudaTrainer::Impl::clear_gradients() {
    for (auto& entry : params) zero(entry.grad, entry.count);
}

CudaStepStats CudaTrainer::Impl::run_step(const std::vector<std::uint32_t>& flat_ids,
                                          const std::vector<std::int64_t>& flat_targets,
                                          std::int64_t ignore, bool apply_update,
                                          const std::vector<int>& host_lengths) {
    if (flat_ids.size() != rows || flat_targets.size() != rows) {
        throw std::invalid_argument("CUDA training step expects batch * sequence ids and targets");
    }
    if (!host_lengths.empty()) {
        if (host_lengths.size() != batch) {
            throw std::invalid_argument("CUDA training lengths must have one entry per batch row");
        }
        for (const int length : host_lengths) {
            if (length < 0 || static_cast<std::size_t>(length) > sequence) {
                throw std::invalid_argument(
                    "CUDA training row length must be between 0 and sequence");
            }
        }
    }
    std::vector<int> lengths_arg;
    if (host_lengths.empty()) {
        lengths_arg.assign(batch, static_cast<int>(sequence));
    } else {
        lengths_arg = host_lengths;
    }
    for (const auto id : flat_ids) {
        if (id >= vocab) throw std::out_of_range("input token id exceeds the vocabulary");
    }
    for (const auto target : flat_targets) {
        if (target != ignore && (target < 0 || static_cast<std::size_t>(target) >= vocab)) {
            throw std::out_of_range("target token id exceeds the vocabulary");
        }
    }

    CudaStepStats stats;
    section = CudaProfile{};
    start_marks();
    clear_gradients();
    mark(section.clear_gradients);

    const auto started = std::chrono::steady_clock::now();
    forward(flat_ids, flat_targets, ignore, lengths_arg);
    check(cudaDeviceSynchronize(), "forward");
    const auto after_forward = std::chrono::steady_clock::now();
    backward();
    check(cudaDeviceSynchronize(), "backward");
    const auto after_backward = std::chrono::steady_clock::now();

    stats.forward_seconds =
        std::chrono::duration<double>(after_forward - started).count();
    stats.backward_seconds =
        std::chrono::duration<double>(after_backward - after_forward).count();

    float host_loss = 0.0F;
    download(&host_loss, loss, sizeof(float));
    stats.loss = host_loss;

    bool finite = false;
    stats.gradient_norm = gradient_norm(&finite);
    mark(section.gradient_norm);
    if (!finite || !std::isfinite(host_loss)) {
        stats.skipped_nonfinite = true;
        clear_gradients();
        stats.profile = section;
        return stats;
    }

    if (apply_update) {
        const auto before_update = std::chrono::steady_clock::now();
        const double scale =
            stats.gradient_norm > cfg.clip_grad_norm && stats.gradient_norm > 0.0
                ? cfg.clip_grad_norm / stats.gradient_norm
                : 1.0;
        const std::uint64_t next = step + 1;
        const double bias1 = 1.0 - std::pow(static_cast<double>(cfg.beta1),
                                            static_cast<double>(next));
        const double bias2 = 1.0 - std::pow(static_cast<double>(cfg.beta2),
                                            static_cast<double>(next));
        if (scale != 1.0) {
            for (auto& entry : params) {
                scale_kernel<<<blocks_for(entry.count), kThreads>>>(entry.grad, entry.count,
                                                                    static_cast<float>(scale));
            }
        }
        update(cfg.learning_rate, bias1, bias2);
        mark(section.optimizer);
        step = next;
        stats.updated = true;
        stats.update_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - before_update)
                .count();
        clear_gradients();
    }
    stats.profile = section;
    return stats;
}

bool CudaTrainer::available() noexcept {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
    return count > 0;
}

std::string CudaTrainer::device_name() {
    if (!available()) return "none";
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) return "unknown";
    return std::string(properties.name) + " (sm_" + std::to_string(properties.major) +
           std::to_string(properties.minor) + ", " +
           std::to_string(properties.totalGlobalMem / (1024ull * 1024ull * 1024ull)) +
           " GiB, " + std::to_string(properties.multiProcessorCount) + " SMs)";
}

std::string CudaTrainer::memory_summary() {
    if (!available()) return "none";
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return "unknown";
    return std::to_string(free_bytes >> 20) + " MiB free of " +
           std::to_string(total_bytes >> 20) + " MiB";
}

CudaTrainer::CudaTrainer(const CudaTrainConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

CudaTrainer::~CudaTrainer() = default;

CudaTrainer::CudaTrainer(CudaTrainer&&) noexcept = default;

CudaTrainer& CudaTrainer::operator=(CudaTrainer&&) noexcept = default;

const model::ChimeraConfig& CudaTrainer::config() const noexcept { return impl_->mc; }

std::uint64_t CudaTrainer::parameter_count() const noexcept {
    return impl_->total_parameters;
}

std::uint64_t CudaTrainer::optimizer_step() const noexcept { return impl_->step; }

std::vector<std::string> CudaTrainer::parameter_names() const {
    std::vector<std::string> names;
    names.reserve(impl_->params.size());
    for (const auto& entry : impl_->params) names.push_back(entry.name);
    return names;
}

void CudaTrainer::load_parameters(const std::vector<checkpoint::TensorRecord>& records) {
    for (const auto& record : records) {
        auto& entry = impl_->param(record.name);
        if (record.tensor.shape() != entry.shape) {
            throw std::invalid_argument("checkpoint parameter " + record.name +
                                        " has shape " + shape_string(record.tensor.shape()) +
                                        ", expected " + shape_string(entry.shape));
        }
        impl_->upload(record.tensor.data().data(), entry.value, entry.count * sizeof(float));
    }
}

std::vector<checkpoint::TensorRecord> CudaTrainer::parameters() const {
    std::vector<checkpoint::TensorRecord> records;
    records.reserve(impl_->params.size());
    for (const auto& entry : impl_->params) {
        auto tensor = tensor::Tensor::zeros(entry.shape);
        impl_->download(tensor.mutable_data().data(), entry.value,
                        entry.count * sizeof(float));
        records.push_back({entry.name, std::move(tensor)});
    }
    return records;
}

std::vector<std::vector<float>> CudaTrainer::first_moments() const {
    std::vector<std::vector<float>> moments;
    moments.reserve(impl_->params.size());
    for (const auto& entry : impl_->params) {
        std::vector<float> values(entry.count);
        impl_->download(values.data(), entry.first, entry.count * sizeof(float));
        moments.push_back(std::move(values));
    }
    return moments;
}

std::vector<std::vector<float>> CudaTrainer::second_moments() const {
    std::vector<std::vector<float>> moments;
    moments.reserve(impl_->params.size());
    for (const auto& entry : impl_->params) {
        std::vector<float> values(entry.count);
        impl_->download(values.data(), entry.second, entry.count * sizeof(float));
        moments.push_back(std::move(values));
    }
    return moments;
}

void CudaTrainer::restore_optimizer(std::uint64_t optimizer_step,
                                    const std::vector<std::vector<float>>& first,
                                    const std::vector<std::vector<float>>& second) {
    if (first.size() != impl_->params.size() || second.size() != impl_->params.size()) {
        throw std::invalid_argument("optimizer state does not match the parameter count");
    }
    for (std::size_t i = 0; i < impl_->params.size(); ++i) {
        auto& entry = impl_->params[i];
        if (first[i].size() != entry.count || second[i].size() != entry.count) {
            throw std::invalid_argument("optimizer moment for " + entry.name +
                                        " has an unexpected size");
        }
        impl_->upload(first[i].data(), entry.first, entry.count * sizeof(float));
        impl_->upload(second[i].data(), entry.second, entry.count * sizeof(float));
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
    gradients.reserve(impl_->params.size());
    for (const auto& entry : impl_->params) {
        std::vector<float> values(entry.count);
        impl_->download(values.data(), entry.grad, entry.count * sizeof(float));
        gradients.push_back(std::move(values));
    }
    return gradients;
}

void CudaTrainer::zero_gradients() { impl_->clear_gradients(); }

}  // namespace chimera::train
