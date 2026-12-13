#pragma once

#include "chimera/core/thread_pool.hpp"
#include "chimera/tensor/tensor.hpp"

#include <cstddef>

namespace chimera::backend::cpu {

[[nodiscard]] tensor::Tensor matmul(const tensor::Tensor& left,
                                    const tensor::Tensor& right,
                                    core::ThreadPool* thread_pool = nullptr);

class CpuBackend {
public:
    explicit CpuBackend(std::size_t thread_count = 0) : thread_pool_(thread_count) {}

    [[nodiscard]] tensor::Tensor matmul(const tensor::Tensor& left,
                                        const tensor::Tensor& right) {
        return cpu::matmul(left, right, &thread_pool_);
    }
    [[nodiscard]] std::size_t thread_count() const noexcept { return thread_pool_.size(); }

private:
    core::ThreadPool thread_pool_;
};

} // namespace chimera::backend::cpu
