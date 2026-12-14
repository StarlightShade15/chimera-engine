#include "cuda_common.cuh"
#include "chimera/backend/cuda_backend.hpp"

#include <cublas_v2.h>

#include <map>

namespace chimera::cuda {
namespace {

cublasHandle_t handle() {
    struct Handles {
        std::map<int, cublasHandle_t> handles;
        ~Handles() {
            int prior = 0;
            if (cudaGetDevice(&prior) != cudaSuccess) return;
            for (auto [id, h] : handles)
                if (h && cudaSetDevice(id) == cudaSuccess) cublasDestroy(h);
            cudaSetDevice(prior);
        }
    };
    thread_local Handles local;
    int id = 0;
    CHIMERA_CUDA_CHECK(cudaGetDevice(&id));
    auto& instance = local.handles[id];
    if (!instance) CHIMERA_BLAS_CHECK(cublasCreate(&instance));
    return instance;
}

}  // namespace

void matmul_f32(const float* a, const float* b, float* c, int m, int n, int k,
                float scale) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    // Row-major C[m x n] = A[m x k] * B[k x n] is computed through the
    // column-major transpose identity C^T[n x m] = B^T[n x k] * A^T[k x m].
    const float alpha = scale;
    const float beta = 0.0f;
    CHIMERA_BLAS_CHECK(cublasSgemm(
        handle(), CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        b, n,   // B^T is n x k, leading dimension n
        a, k,   // A^T is k x m, leading dimension k
        &beta,
        c, n));  // C^T is n x m, leading dimension n
}

}  // namespace chimera::cuda
