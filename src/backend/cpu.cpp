#include "chimera/backend/cpu.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace chimera::backend::cpu {
namespace {

#if defined(_MSC_VER)
#define CHIMERA_RESTRICT __restrict
#else
#define CHIMERA_RESTRICT __restrict__
#endif

// One row against a matrix, which is every projection during decode. The weight row is
// walked strictly in order and the output row stays hot in L1 (at most a few KB), so the
// matrix is streamed once with no re-reads and no strided access. `stride` is the distance
// between matrix rows, so a thread can own a contiguous slice of columns and still walk
// the full matrix without copying it.
void matvec(const float* CHIMERA_RESTRICT a, const float* CHIMERA_RESTRICT b,
            float* CHIMERA_RESTRICT c, std::size_t reduction, std::size_t stride,
            std::size_t columns) {
    for (std::size_t j = 0; j < columns; ++j) c[j] = 0.0F;
    for (std::size_t k = 0; k < reduction; ++k) {
        const float scale = a[k];
        const float* CHIMERA_RESTRICT row = b + k * stride;
        std::size_t j = 0;
        for (; j + 8 <= columns; j += 8) {
            c[j + 0] += scale * row[j + 0];
            c[j + 1] += scale * row[j + 1];
            c[j + 2] += scale * row[j + 2];
            c[j + 3] += scale * row[j + 3];
            c[j + 4] += scale * row[j + 4];
            c[j + 5] += scale * row[j + 5];
            c[j + 6] += scale * row[j + 6];
            c[j + 7] += scale * row[j + 7];
        }
        for (; j < columns; ++j) c[j] += scale * row[j];
    }
}

// Decode never passes a pool, and a 24 MB weight sweep on one core is the whole cost of
// generating a token. The shared ThreadPool hands every chunk a packaged_task and a
// condition-variable wake, which measured at ~30 us per dispatch here: parallelising a
// 256x256 projection through it made generation twice as slow. This team is the same
// idea with a generation counter and a spin-then-park loop instead, so a dispatch costs
// a few hundred nanoseconds and workers idle without burning a core.
class SliceTeam {
public:
    SliceTeam() {
        const unsigned hardware = std::thread::hardware_concurrency();
        const std::size_t workers = hardware == 0 ? 0 : std::min<std::size_t>(hardware - 1, 7);
        threads_.reserve(workers);
        for (std::size_t index = 0; index < workers; ++index) {
            threads_.emplace_back([this, index] { worker(index); });
        }
    }

    ~SliceTeam() {
        stop_.store(true);
        generation_.fetch_add(1);
        parked_.notify_all();
        for (auto& thread : threads_) thread.join();
    }

    SliceTeam(const SliceTeam&) = delete;
    SliceTeam& operator=(const SliceTeam&) = delete;

    [[nodiscard]] std::size_t participants() const { return threads_.size() + 1; }

    void run(const std::function<void(std::size_t, std::size_t)>& job, std::size_t begin,
             std::size_t end) {
        const std::size_t total = threads_.size() + 1;
        if (total <= 1 || end <= begin + 8) {
            job(begin, end);
            return;
        }
        {
            std::lock_guard lock(mutex_);
            job_ = &job;
            begin_ = begin;
            end_ = end;
            total_ = total;
            finished_.store(0);
        }
        generation_.fetch_add(1);
        // Workers park on this after their spin budget; a wake is only a futex call when
        // one is actually asleep, so it is unconditional rather than tracked.
        parked_.notify_all();
        invoke(0);
        while (finished_.load(std::memory_order_acquire) != total - 1) {
            std::this_thread::yield();
        }
    }

private:
    void invoke(std::size_t index) {
        const std::size_t span = end_ - begin_;
        const std::size_t chunk = (span + total_ - 1) / total_;
        const std::size_t first = begin_ + index * chunk;
        const std::size_t last = std::min(end_, first + chunk);
        if (first < last) (*job_)(first, last);
    }

    void worker(std::size_t index) {
        std::uint64_t seen = 0;
        while (true) {
            std::uint64_t current = generation_.load(std::memory_order_acquire);
            for (int spin = 0; current == seen && !stop_.load(std::memory_order_relaxed);
                 ++spin) {
                if (spin < 200000) {
                    std::this_thread::yield();
                } else {
                    std::unique_lock lock(mutex_);
                    parked_.wait(lock, [&] {
                        return stop_.load(std::memory_order_relaxed) ||
                               generation_.load(std::memory_order_acquire) != seen;
                    });
                }
                current = generation_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_relaxed)) return;
            seen = current;
            invoke(index + 1);
            finished_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable parked_;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<std::size_t> finished_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(std::size_t, std::size_t)>* job_ = nullptr;
    std::size_t begin_ = 0;
    std::size_t end_ = 0;
    std::size_t total_ = 0;
};

SliceTeam& slice_team() {
    static SliceTeam team;
    return team;
}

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
        const float* CHIMERA_RESTRICT a = left.data().data();
        const float* CHIMERA_RESTRICT b = right.data().data();
        float* CHIMERA_RESTRICT c = output.mutable_data().data();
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
                        float* CHIMERA_RESTRICT out_row = c + output_row;
                        for (std::size_t k = kk; k < k_end; ++k) {
                            const float a_value = a[i * reduction + k];
                            const float* CHIMERA_RESTRICT right_row = b + k * columns;
                            std::size_t j = jj;
                            for (; j + 4 <= j_end; j += 4) {
                                out_row[j + 0] += a_value * right_row[j + 0];
                                out_row[j + 1] += a_value * right_row[j + 1];
                                out_row[j + 2] += a_value * right_row[j + 2];
                                out_row[j + 3] += a_value * right_row[j + 3];
                            }
                            for (; j < j_end; ++j) {
                                out_row[j] += a_value * right_row[j];
                            }
                        }
                    }
                }
            }
        };
        if (rows == 1) {
            // Decode and single-row probes: matvec reads the weights once. A column is a
            // fixed output feature, so slicing columns across threads changes no sums.
            if (reduction * columns * sizeof(float) < (512U << 10)) {
                matvec(a, b, c, reduction, columns, columns);
            } else {
                SliceTeam& team = slice_team();
                team.run([&](std::size_t first, std::size_t last) {
                             matvec(a, b + first, c + first, reduction, columns,
                                    last - first);
                         },
                         0, columns);
            }
            return output;
        }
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
