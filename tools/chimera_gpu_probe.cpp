#include "chimera/backend/cuda_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

double elapsed_seconds(std::chrono::steady_clock::time_point start,
                       std::chrono::steady_clock::time_point stop) {
    return std::chrono::duration<double>(stop - start).count();
}

void check_matmul(int m, int n, int k) {
    std::mt19937 generator(1234);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> a(static_cast<std::size_t>(m) * k);
    std::vector<float> b(static_cast<std::size_t>(k) * n);
    std::vector<float> c(static_cast<std::size_t>(m) * n);
    std::vector<float> reference(static_cast<std::size_t>(m) * n, 0.0f);
    for (auto& value : a) value = distribution(generator);
    for (auto& value : b) value = distribution(generator);

    for (int row = 0; row < m; ++row) {
        for (int column = 0; column < n; ++column) {
            double acc = 0.0;
            for (int inner = 0; inner < k; ++inner) {
                acc += static_cast<double>(
                           a[static_cast<std::size_t>(row) * k + inner]) *
                       static_cast<double>(
                           b[static_cast<std::size_t>(inner) * n + column]);
            }
            reference[static_cast<std::size_t>(row) * n + column] =
                static_cast<float>(acc);
        }
    }

    float* device_a = static_cast<float*>(
        chimera::cuda::allocate(a.size() * sizeof(float)));
    float* device_b = static_cast<float*>(
        chimera::cuda::allocate(b.size() * sizeof(float)));
    float* device_c = static_cast<float*>(
        chimera::cuda::allocate(c.size() * sizeof(float)));
    chimera::cuda::copy_to_device(device_a, a.data(), a.size() * sizeof(float));
    chimera::cuda::copy_to_device(device_b, b.data(), b.size() * sizeof(float));

    chimera::cuda::matmul_f32(device_a, device_b, device_c, m, n, k);
    chimera::cuda::copy_to_host(c.data(), device_c, c.size() * sizeof(float));

    double max_error = 0.0;
    double max_magnitude = 0.0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        max_error = std::max(
            max_error, std::fabs(static_cast<double>(c[i]) - reference[i]));
        max_magnitude =
            std::max(max_magnitude, std::fabs(static_cast<double>(reference[i])));
    }
    const bool pass = max_error <= 1e-3 * std::max(1.0, max_magnitude);
    std::printf("  matmul %4dx%4dx%4d : max abs error %.3e  %s\n", m, n, k,
                max_error, pass ? "PASS" : "FAIL");

    constexpr int kSamples = 21;
    std::vector<double> samples;
    samples.reserve(kSamples);
    for (int warmup = 0; warmup < 3; ++warmup) {
        chimera::cuda::matmul_f32(device_a, device_b, device_c, m, n, k);
    }
    chimera::cuda::copy_to_host(c.data(), device_c, sizeof(float));
    for (int sample = 0; sample < kSamples; ++sample) {
        const auto start = std::chrono::steady_clock::now();
        chimera::cuda::matmul_f32(device_a, device_b, device_c, m, n, k);
        chimera::cuda::copy_to_host(c.data(), device_c, sizeof(float));
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(elapsed_seconds(start, stop));
    }
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double flops = 2.0 * m * n * k;
    std::printf("                     median %.3f ms -> %.1f GFLOP/s\n",
                median * 1000.0, flops / median / 1e9);

    chimera::cuda::release(device_a);
    chimera::cuda::release(device_b);
    chimera::cuda::release(device_c);
}

void check_softmax_and_rmsnorm() {
    constexpr int kRows = 64;
    constexpr int kColumns = 128;
    std::mt19937 generator(99);
    std::uniform_real_distribution<float> distribution(-2.0f, 2.0f);
    std::vector<float> input(static_cast<std::size_t>(kRows) * kColumns);
    std::vector<float> weight(static_cast<std::size_t>(kColumns));
    for (auto& value : input) value = distribution(generator);
    for (auto& value : weight) value = distribution(generator);

    float* device_input = static_cast<float*>(
        chimera::cuda::allocate(input.size() * sizeof(float)));
    float* device_weight = static_cast<float*>(
        chimera::cuda::allocate(weight.size() * sizeof(float)));
    float* device_output = static_cast<float*>(
        chimera::cuda::allocate(input.size() * sizeof(float)));
    chimera::cuda::copy_to_device(device_input, input.data(),
                                  input.size() * sizeof(float));
    chimera::cuda::copy_to_device(device_weight, weight.data(),
                                  weight.size() * sizeof(float));

    std::vector<float> output(input.size());

    chimera::cuda::softmax_rows_f32(device_input, device_output, kRows, kColumns);
    chimera::cuda::copy_to_host(output.data(), device_output,
                                output.size() * sizeof(float));
    double softmax_error = 0.0;
    for (int row = 0; row < kRows; ++row) {
        const float* source =
            input.data() + static_cast<std::size_t>(row) * kColumns;
        const float maximum = *std::max_element(source, source + kColumns);
        double sum = 0.0;
        for (int column = 0; column < kColumns; ++column) {
            sum += std::exp(static_cast<double>(source[column] - maximum));
        }
        for (int column = 0; column < kColumns; ++column) {
            const double expected =
                std::exp(static_cast<double>(source[column] - maximum)) / sum;
            softmax_error = std::max(
                softmax_error,
                std::fabs(static_cast<double>(
                              output[static_cast<std::size_t>(row) * kColumns +
                                     column]) -
                          expected));
        }
    }
    std::printf("  softmax              : max abs error %.3e  %s\n", softmax_error,
                softmax_error < 1e-5 ? "PASS" : "FAIL");

    chimera::cuda::rmsnorm_rows_f32(device_input, device_weight, device_output,
                                    kRows, kColumns, 1e-5f);
    chimera::cuda::copy_to_host(output.data(), device_output,
                                output.size() * sizeof(float));
    double norm_error = 0.0;
    for (int row = 0; row < kRows; ++row) {
        const float* source =
            input.data() + static_cast<std::size_t>(row) * kColumns;
        double square_sum = 0.0;
        for (int column = 0; column < kColumns; ++column) {
            square_sum +=
                static_cast<double>(source[column]) * source[column];
        }
        const double inverse = 1.0 / std::sqrt(square_sum / kColumns + 1e-5);
        for (int column = 0; column < kColumns; ++column) {
            const double expected = static_cast<double>(source[column]) *
                                    inverse * static_cast<double>(weight[column]);
            norm_error = std::max(
                norm_error,
                std::fabs(static_cast<double>(
                              output[static_cast<std::size_t>(row) * kColumns +
                                     column]) -
                          expected));
        }
    }
    std::printf("  rmsnorm              : max abs error %.3e  %s\n", norm_error,
                norm_error < 1e-5 ? "PASS" : "FAIL");

    chimera::cuda::silu_f32(device_input, device_output, input.size());
    chimera::cuda::copy_to_host(output.data(), device_output,
                                output.size() * sizeof(float));
    double silu_error = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double expected =
            input[i] / (1.0 + std::exp(-static_cast<double>(input[i])));
        silu_error = std::max(
            silu_error, std::fabs(static_cast<double>(output[i]) - expected));
    }
    std::printf("  silu                 : max abs error %.3e  %s\n", silu_error,
                silu_error < 1e-5 ? "PASS" : "FAIL");

    const float total = chimera::cuda::sum_f32(device_input, input.size());
    double expected_total = 0.0;
    for (const float value : input) expected_total += value;
    std::printf("  sum                  : device %.5f vs host %.5f  %s\n", total,
                expected_total,
                std::fabs(total - expected_total) < 1e-2 ? "PASS" : "FAIL");

    chimera::cuda::release(device_output);
    chimera::cuda::release(device_weight);
    chimera::cuda::release(device_input);
}

}  // namespace

int main() {
    if (!chimera::cuda::available()) {
        std::printf("no CUDA device found\n");
        return 1;
    }
    const chimera::cuda::DeviceInfo info = chimera::cuda::describe(0);
    std::printf("device            : %s\n", info.name.c_str());
    std::printf("compute capability: %d.%d\n", info.major, info.minor);
    std::printf("multiprocessors   : %d at %d MHz\n", info.multiprocessors,
                info.clock_mhz);
    std::printf("memory            : %.1f GiB total, %.1f GiB free\n",
                info.total_memory / 1073741824.0,
                info.free_memory / 1073741824.0);
    std::printf("bf16 native       : %s\n",
                info.supports_bf16 ? "yes" : "no (fp32 path)");
    std::printf("tensor cores      : %s\n",
                info.supports_tensor_cores ? "yes" : "no");

    std::printf("\ncorrectness\n");
    check_matmul(256, 256, 256);
    check_matmul(1280, 3712, 1280);  // SwiGLU up/gate projection shape
    check_matmul(1280, 1280, 1280);  // DeltaNet Q/K/V/O projection shape
    check_softmax_and_rmsnorm();

    std::printf("\nallocator: %.1f MiB live, %.1f MiB reserved\n",
                chimera::cuda::bytes_live() / 1048576.0,
                chimera::cuda::bytes_reserved() / 1048576.0);
    return 0;
}
