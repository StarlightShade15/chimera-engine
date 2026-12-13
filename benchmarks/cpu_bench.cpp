#include "chimera/backend/cpu.hpp"
#include "chimera/tensor/tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Summary {
    double mean_ms;
    double median_ms;
    double stddev_ms;
    double min_ms;
    double max_ms;
};

Summary summarize(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) /
                        static_cast<double>(values.size());
    double sum_squared = 0.0;
    for (const auto value : values) sum_squared += (value - mean) * (value - mean);
    const double median = values.size() % 2 == 0
        ? (values[values.size() / 2 - 1] + values[values.size() / 2]) * 0.5
        : values[values.size() / 2];
    return {mean, median, std::sqrt(sum_squared / static_cast<double>(values.size())),
            values.front(), values.back()};
}

template <class Function>
Summary measure(Function&& function, std::size_t iterations) {
    for (int warmup = 0; warmup < 2; ++warmup) (void)function();
    std::vector<double> samples;
    samples.reserve(iterations);
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        const auto begin = Clock::now();
        const auto output = function();
        const auto end = Clock::now();
        if (output.empty()) throw std::runtime_error("benchmark produced an empty output");
        samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
    return summarize(std::move(samples));
}

void print_summary(const std::string& label, const Summary& summary, std::size_t size) {
    const double operations = 2.0 * static_cast<double>(size) *
                              static_cast<double>(size) * static_cast<double>(size);
    const double gflops = operations / (summary.median_ms * 1.0e6);
    std::cout << label << ": median=" << summary.median_ms << " ms, mean=" << summary.mean_ms
              << " ms, stddev=" << summary.stddev_ms << " ms, min=" << summary.min_ms
              << " ms, max=" << summary.max_ms << " ms, median rate=" << gflops << " GFLOP/s\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::size_t size = 384;
        std::size_t iterations = 7;
        std::size_t threads = 0;  // 0 = std::thread::hardware_concurrency()
        if (argc > 1) {
            const auto parsed = std::strtoull(argv[1], nullptr, 10);
            if (parsed == 0) throw std::invalid_argument("matrix size must be positive");
            size = static_cast<std::size_t>(parsed);
        }
        if (argc > 2) {
            const auto parsed = std::strtoull(argv[2], nullptr, 10);
            if (parsed == 0) throw std::invalid_argument("sample count must be positive");
            iterations = static_cast<std::size_t>(parsed);
        }
        if (argc > 3) {
            const auto parsed = std::strtoull(argv[3], nullptr, 10);
            if (parsed == 0) throw std::invalid_argument("thread count must be positive");
            threads = static_cast<std::size_t>(parsed);
        }
        if (size > 4096) throw std::invalid_argument("matrix size exceeds safe benchmark limit of 4096");

        std::vector<float> a_values(size * size);
        std::vector<float> b_values(size * size);
        for (std::size_t i = 0; i < a_values.size(); ++i) {
            a_values[i] = static_cast<float>((i * 17 + 13) % 101) / 101.0F - 0.5F;
            b_values[i] = static_cast<float>((i * 29 + 7) % 97) / 97.0F - 0.5F;
        }
        const auto a = chimera::tensor::Tensor::from_vector({size, size}, std::move(a_values));
        const auto b = chimera::tensor::Tensor::from_vector({size, size}, std::move(b_values));

        const auto start = Clock::now();
        std::cout << std::fixed << std::setprecision(3)
                  << "CPU FP32 GEMM, matrix=" << size << "x" << size
                  << ", warmup=2, samples=" << iterations << '\n';
        const auto scalar =
            measure([&] { return chimera::backend::cpu::matmul(a, b); }, iterations);
        print_summary("single-thread", scalar, size);

        chimera::backend::cpu::CpuBackend backend(threads);
        std::cout << "thread-pool workers=" << backend.thread_count() << '\n';
        const auto parallel = measure([&] { return backend.matmul(a, b); }, iterations);
        print_summary("parallel", parallel, size);
        std::cout << "total wall time: "
                  << std::chrono::duration<double>(Clock::now() - start).count() << " s\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 1;
    }
}
