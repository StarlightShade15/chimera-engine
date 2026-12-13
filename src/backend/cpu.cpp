#include "chimera/backend/cpu.hpp"

#include <algorithm>
#include <stdexcept>

namespace chimera::backend::cpu {
namespace {

void multiply_rows(const tensor::Tensor& left, const tensor::Tensor& right,
                   tensor::Tensor& output, std::size_t row_begin,
                   std::size_t row_end) {
    constexpr std::size_t block = 32;
    const auto reduction = left.shape()[1];
    const auto columns = right.shape()[1];
    for (std::size_t i = row_begin; i < row_end; ++i) {
        for (std::size_t kk = 0; kk < reduction; kk += block) {
            const auto k_end = std::min(reduction, kk + block);
            for (std::size_t jj = 0; jj < columns; jj += block) {
                const auto j_end = std::min(columns, jj + block);
                for (std::size_t k = kk; k < k_end; ++k) {
                    const float a_value = left.at2(i, k);
                    for (std::size_t j = jj; j < j_end; ++j) {
                        output.set2(i, j, output.at2(i, j) + a_value * right.at2(k, j));
                    }
                }
            }
        }
    }
}

} // namespace

// A cache-blocked FP32 baseline. All inputs may be non-contiguous views; output is contiguous.
tensor::Tensor matmul(const tensor::Tensor& left, const tensor::Tensor& right,
                      core::ThreadPool* thread_pool) {
    if (left.rank() != 2 || right.rank() != 2) {
        throw std::invalid_argument("CPU matmul currently supports rank-2 tensors only");
    }
    if (left.shape()[1] != right.shape()[0]) {
        throw std::invalid_argument("matrix multiplication inner dimensions do not match");
    }
    tensor::Tensor output = tensor::Tensor::zeros({left.shape()[0], right.shape()[1]});
    if (left.is_contiguous() && right.is_contiguous()) {
        const auto a = left.data();
        const auto b = right.data();
        auto c = output.mutable_data();
        const auto rows = left.shape()[0];
        const auto reduction = left.shape()[1];
        const auto columns = right.shape()[1];
        const auto fast_rows = [&](std::size_t row_begin, std::size_t row_end) {
            constexpr std::size_t block = 64;
            for (std::size_t i = row_begin; i < row_end; ++i) {
                const auto output_row = i * columns;
                for (std::size_t kk = 0; kk < reduction; kk += block) {
                    const auto k_end = std::min(reduction, kk + block);
                    for (std::size_t jj = 0; jj < columns; jj += block) {
                        const auto j_end = std::min(columns, jj + block);
                        for (std::size_t k = kk; k < k_end; ++k) {
                            const float a_value = a[i * reduction + k];
                            const auto right_row = k * columns;
                            for (std::size_t j = jj; j < j_end; ++j) {
                                c[output_row + j] += a_value * b[right_row + j];
                            }
                        }
                    }
                }
            }
        };
        if (thread_pool == nullptr) {
            fast_rows(0, rows);
        } else {
            thread_pool->parallel_for(0, rows, 1, fast_rows);
        }
    } else if (thread_pool == nullptr) {
        multiply_rows(left, right, output, 0, left.shape()[0]);
    } else {
        thread_pool->parallel_for(0, left.shape()[0], 1,
            [&](std::size_t begin, std::size_t end) {
                multiply_rows(left, right, output, begin, end);
            });
    }
    return output;
}

} // namespace chimera::backend::cpu
