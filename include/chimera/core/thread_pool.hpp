#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace chimera::core {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t thread_count = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return workers_.size(); }

    template <class Function>
    auto submit(Function&& function) -> std::future<std::invoke_result_t<Function>> {
        using Result = std::invoke_result_t<Function>;
        auto task = std::make_shared<std::packaged_task<Result()>>(
            std::forward<Function>(function));
        auto result = task->get_future();
        {
            std::lock_guard lock(mutex_);
            if (stopping_) {
                throw std::runtime_error("cannot submit work to a stopped thread pool");
            }
            jobs_.emplace([task] { (*task)(); });
        }
        condition_.notify_one();
        return result;
    }

    template <class Function>
    void parallel_for(std::size_t begin, std::size_t end, std::size_t grain,
                      Function&& function) {
        if (end <= begin) return;
        if (grain == 0) throw std::invalid_argument("parallel_for grain must be positive");

        const std::size_t chunks = (end - begin - 1) / grain + 1;
        const std::size_t task_count = std::min(chunks, workers_.size());
        if (task_count <= 1) {
            function(begin, end);
            return;
        }

        const std::size_t chunk_size = (end - begin + task_count - 1) / task_count;
        std::vector<std::future<void>> futures;
        futures.reserve(task_count);
        for (std::size_t task = 0; task < task_count; ++task) {
            const std::size_t first = begin + task * chunk_size;
            const std::size_t last = std::min(end, first + chunk_size);
            if (first >= last) break;
            futures.emplace_back(submit([first, last, &function] { function(first, last); }));
        }

        std::exception_ptr first_error;
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        if (first_error) std::rethrow_exception(first_error);
    }

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> jobs_;
    std::mutex mutex_;
    std::condition_variable condition_;
    bool stopping_ = false;
};

} // namespace chimera::core
