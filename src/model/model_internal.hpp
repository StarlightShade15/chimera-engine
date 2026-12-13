#pragma once

#include "chimera/backend/cpu.hpp"
#include "chimera/model/model.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace chimera::model::detail {

inline ChimeraConfig validated_config(const ChimeraConfig& config) {
    config.validate();
    return config;
}

inline std::size_t checked_multiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(what) + " overflows size_t");
    }
    return a * b;
}

inline std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error(std::string(what) + " overflows uint64_t");
    }
    return a + b;
}

inline std::uint64_t checked_multiply_u64(std::uint64_t a, std::uint64_t b,
                                          const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error(std::string(what) + " overflows uint64_t");
    }
    return a * b;
}

inline std::size_t product(const std::vector<std::size_t>& values) {
    std::size_t result = 1;
    for (const auto value : values) result = checked_multiply(result, value, "tensor shape");
    return result;
}

inline float sigmoid(float value) {
    if (value >= 0.0F) {
        const float e = std::exp(-value);
        return 1.0F / (1.0F + e);
    }
    const float e = std::exp(value);
    return e / (1.0F + e);
}

inline float silu(float value) {
    return value * sigmoid(value);
}

inline std::vector<std::size_t> sequence_lengths(
    const std::vector<std::vector<std::uint32_t>>& tokens, std::size_t max_length) {
    std::vector<std::size_t> result;
    result.reserve(tokens.size());
    for (const auto& sequence : tokens) {
        if (sequence.size() > max_length) throw std::invalid_argument("sequence exceeds input width");
        result.push_back(sequence.size());
    }
    return result;
}

inline std::size_t matrix_row(std::size_t batch, std::size_t position,
                              std::size_t width, std::size_t length) {
    return (batch * length + position) * width;
}

} // namespace chimera::model::detail
