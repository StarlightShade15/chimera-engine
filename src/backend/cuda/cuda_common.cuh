#pragma once
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace chimera::cuda::detail {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

inline void check_blas(int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string("cuBLAS ") + what +
                                 " failed with status " + std::to_string(status));
    }
}

}  // namespace chimera::cuda::detail

#define CHIMERA_CUDA_CHECK(expr) ::chimera::cuda::detail::check((expr), #expr)
#define CHIMERA_BLAS_CHECK(expr) ::chimera::cuda::detail::check_blas((expr), #expr)
