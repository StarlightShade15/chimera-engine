#include "cuda_common.cuh"
#include "chimera/backend/cuda_backend.hpp"

#include <cmath>

// All reductions use __shared__ plus __syncthreads(), never warp-synchronous
// primitives, so the same kernels run on Pascal (sm_60/61) and newer.
namespace chimera::cuda {
namespace {

constexpr int kBlock = 256;

__global__ void add_kernel(const float* a, const float* b, float* out, std::size_t n) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        out[i] = a[i] + b[i];
    }
}

__global__ void scale_kernel(const float* a, float factor, float* out, std::size_t n) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        out[i] = a[i] * factor;
    }
}

__global__ void silu_kernel(const float* a, float* out, std::size_t n) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const float x = a[i];
        out[i] = x / (1.0f + expf(-x));
    }
}

__global__ void gelu_kernel(const float* a, float* out, std::size_t n) {
    // Tanh approximation, matching the CPU reference formula.
    constexpr float kAlpha = 0.7978845608028654f;
    constexpr float kBeta = 0.044715f;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const float x = a[i];
        const float inner = kAlpha * (x + kBeta * x * x * x);
        out[i] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

__global__ void sum_partial_kernel(const float* a, float* partial, std::size_t n) {
    __shared__ float scratch[kBlock];
    float acc = 0.0f;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        acc += a[i];
    }
    scratch[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = scratch[0];
}

__global__ void sum_final_kernel(const float* partial, float* out, int count) {
    __shared__ float scratch[kBlock];
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < count; i += static_cast<int>(blockDim.x)) {
        acc += partial[i];
    }
    scratch[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = scratch[0];
}

__global__ void softmax_kernel(const float* a, float* out, int rows, int columns) {
    __shared__ float scratch[kBlock];
    const int row = static_cast<int>(blockIdx.x);
    const float* source = a + static_cast<std::size_t>(row) * static_cast<std::size_t>(columns);
    float* target = out + static_cast<std::size_t>(row) * static_cast<std::size_t>(columns);
    const int threads = static_cast<int>(blockDim.x);

    float local_max = -INFINITY;
    for (int column = static_cast<int>(threadIdx.x); column < columns; column += threads) {
        local_max = fmaxf(local_max, source[column]);
    }
    scratch[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] =
                fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float row_max = scratch[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int column = static_cast<int>(threadIdx.x); column < columns; column += threads) {
        const float value = expf(source[column] - row_max);
        target[column] = value;
        local_sum += value;
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float row_sum = scratch[0];
    const float inverse = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    for (int column = static_cast<int>(threadIdx.x); column < columns; column += threads) {
        target[column] *= inverse;
    }
}

__global__ void rmsnorm_kernel(const float* input, const float* weight, float* out,
                               int rows, int columns, float epsilon) {
    __shared__ float scratch[kBlock];
    const int row = static_cast<int>(blockIdx.x);
    const float* source = input + static_cast<std::size_t>(row) * static_cast<std::size_t>(columns);
    float* target = out + static_cast<std::size_t>(row) * static_cast<std::size_t>(columns);
    const int threads = static_cast<int>(blockDim.x);

    float local = 0.0f;
    for (int column = static_cast<int>(threadIdx.x); column < columns; column += threads) {
        const float value = source[column];
        local += value * value;
    }
    scratch[threadIdx.x] = local;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float mean_square = scratch[0] / static_cast<float>(columns);
    const float inverse = rsqrtf(mean_square + epsilon);
    for (int column = static_cast<int>(threadIdx.x); column < columns; column += threads) {
        target[column] = source[column] * inverse * weight[column];
    }
}

int grid_for(std::size_t n) {
    const std::size_t blocks = (n + kBlock - 1) / kBlock;
    if (blocks == 0) return 1;
    if (blocks > 65535) return 65535;
    return static_cast<int>(blocks);
}

}  // namespace

void add_f32(const float* a, const float* b, float* out, std::size_t n) {
    if (n == 0) return;
    add_kernel<<<grid_for(n), kBlock>>>(a, b, out, n);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
}

void scale_f32(const float* a, float factor, float* out, std::size_t n) {
    if (n == 0) return;
    scale_kernel<<<grid_for(n), kBlock>>>(a, factor, out, n);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
}

void silu_f32(const float* a, float* out, std::size_t n) {
    if (n == 0) return;
    silu_kernel<<<grid_for(n), kBlock>>>(a, out, n);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
}

void gelu_f32(const float* a, float* out, std::size_t n) {
    if (n == 0) return;
    gelu_kernel<<<grid_for(n), kBlock>>>(a, out, n);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
}

float sum_f32(const float* a, std::size_t n) {
    if (n == 0) return 0.0f;
    const int blocks = grid_for(n);
    float* partial = static_cast<float*>(
        allocate(sizeof(float) * static_cast<std::size_t>(blocks)));
    float* result = static_cast<float*>(allocate(sizeof(float)));
    sum_partial_kernel<<<blocks, kBlock>>>(a, partial, n);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
    sum_final_kernel<<<1, kBlock>>>(partial, result, blocks);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
    float value = 0.0f;
    copy_to_host(&value, result, sizeof(float));
    release(result);
    release(partial);
    return value;
}

void softmax_rows_f32(const float* a, float* out, int rows, int columns) {
    if (rows <= 0 || columns <= 0) return;
    softmax_kernel<<<rows, kBlock>>>(a, out, rows, columns);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rows_f32(const float* input, const float* weight, float* out,
                      int rows, int columns, float epsilon) {
    if (rows <= 0 || columns <= 0) return;
    rmsnorm_kernel<<<rows, kBlock>>>(input, weight, out, rows, columns, epsilon);
    CHIMERA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace chimera::cuda
