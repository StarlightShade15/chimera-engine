#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

// Native CUDA backend. Phase 1: device query, caching allocator, pinned host
// memory, cuBLAS FP32 matmul and the elementwise/reduction kernels needed by
// the model. Built only when -DCHIMERA_ENABLE_CUDA=ON.
namespace chimera::cuda {

struct DeviceInfo {
    int index = 0;
    std::string name;
    int major = 0;
    int minor = 0;
    std::size_t total_memory = 0;
    std::size_t free_memory = 0;
    int multiprocessors = 0;
    int clock_mhz = 0;
    bool supports_bf16 = false;
    bool supports_tensor_cores = false;
};

bool available() noexcept;
int device_count() noexcept;
DeviceInfo describe(int index = 0);

void* allocate(std::size_t bytes);
void release(void* pointer) noexcept;
void trim() noexcept;
std::size_t bytes_live() noexcept;
std::size_t bytes_reserved() noexcept;

void* host_allocate(std::size_t bytes);
void host_release(void* pointer) noexcept;

void copy_to_device(void* destination, const void* source, std::size_t bytes);
void copy_to_host(void* destination, const void* source, std::size_t bytes);

// Row-major C[m x n] = scale * A[m x k] * B[k x n], float32.
void matmul_f32(const float* a, const float* b, float* c,
                int m, int n, int k, float scale = 1.0f);

void add_f32(const float* a, const float* b, float* out, std::size_t n);
void scale_f32(const float* a, float factor, float* out, std::size_t n);
void silu_f32(const float* a, float* out, std::size_t n);
void gelu_f32(const float* a, float* out, std::size_t n);
float sum_f32(const float* a, std::size_t n);
void softmax_rows_f32(const float* a, float* out, int rows, int columns);
void rmsnorm_rows_f32(const float* input, const float* weight, float* out,
                      int rows, int columns, float epsilon);

}  // namespace chimera::cuda
