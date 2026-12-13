#include "chimera/quantization/quantize.hpp"

#include "chimera/backend/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace chimera::quantization {
namespace {

int quantum_levels(tensor::DType storage) {
    switch (storage) {
        case tensor::DType::Int8: return 256;
        case tensor::DType::Int4: return 16;
        case tensor::DType::Int2: return 4;
        default: throw std::invalid_argument("quantization supports int8, int4 and int2 storage");
    }
}

void store_code(std::vector<std::uint8_t>& buffer, tensor::DType storage,
                std::size_t index, std::uint8_t code) {
    switch (storage) {
        case tensor::DType::Int8:
            buffer[index] = code;
            break;
        case tensor::DType::Int4:
            if ((index & 1U) == 0) buffer[index / 2] = static_cast<std::uint8_t>(code & 0x0FU);
            else buffer[index / 2] = static_cast<std::uint8_t>(buffer[index / 2] |
                                                              static_cast<std::uint8_t>((code & 0x0FU) << 4));
            break;
        case tensor::DType::Int2:
            buffer[index / 4] = static_cast<std::uint8_t>(
                buffer[index / 4] | static_cast<std::uint8_t>((code & 0x03U) << (2 * (index % 4))));
            break;
        default:
            throw std::invalid_argument("unsupported packed storage");
    }
}

std::uint8_t load_code(const QuantizedMatrix& matrix, std::size_t index) {
    switch (matrix.storage) {
        case tensor::DType::Int8:
            return matrix.packed[index];
        case tensor::DType::Int4: {
            const auto byte = matrix.packed[index / 2];
            return static_cast<std::uint8_t>((index & 1U) == 0 ? (byte & 0x0FU) : (byte >> 4));
        }
        case tensor::DType::Int2:
            return static_cast<std::uint8_t>((matrix.packed[index / 4] >> (2 * (index % 4))) & 0x03U);
        default:
            throw std::invalid_argument("unsupported packed storage");
    }
}

std::size_t group_of(const QuantizedMatrix& matrix, std::size_t row, std::size_t column) {
    switch (matrix.grouping) {
        case Grouping::PerTensor: return 0;
        case Grouping::PerChannel: return row;
        case Grouping::PerGroup: return row * matrix.groups_per_row + column / matrix.group_size;
    }
    return 0;
}

float decode_code(const QuantizedMatrix& matrix, std::uint8_t code, std::size_t group) {
    const auto offset = static_cast<int>(matrix.quantum_levels() / 2);
    const float scale = matrix.scales[group];
    if (matrix.scheme == Scheme::Symmetric) {
        return static_cast<float>(static_cast<int>(code) - offset) * scale;
    }
    return (static_cast<float>(code) - matrix.zero_points[group]) * scale;
}

} // namespace

int QuantizedMatrix::quantum_levels() const { return quantization::quantum_levels(storage); }

int QuantizedMatrix::quant_max() const { return quantum_levels() / 2 - 1; }

const char* to_string(Scheme scheme) {
    return scheme == Scheme::Symmetric ? "symmetric" : "asymmetric";
}

const char* to_string(Grouping grouping) {
    switch (grouping) {
        case Grouping::PerTensor: return "per-tensor";
        case Grouping::PerChannel: return "per-channel";
        case Grouping::PerGroup: return "per-group";
    }
    return "unknown";
}

QuantizedMatrix quantize(const tensor::Tensor& weight, tensor::DType storage,
                         Grouping grouping, std::size_t group_size, Scheme scheme) {
    if (weight.rank() != 2) throw std::invalid_argument("quantize expects a 2-D weight matrix");
    if (grouping == Grouping::PerGroup && group_size == 0) {
        throw std::invalid_argument("per-group quantization requires a positive group size");
    }
    const auto rows = weight.shape()[0];
    const auto columns = weight.shape()[1];
    if (rows == 0 || columns == 0) throw std::invalid_argument("cannot quantize an empty matrix");

    QuantizedMatrix matrix;
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.storage = storage;
    matrix.scheme = scheme;
    matrix.grouping = grouping;
    matrix.group_size = grouping == Grouping::PerGroup ? group_size : 0;
    matrix.groups_per_row = (grouping == Grouping::PerGroup)
                                ? (columns + group_size - 1) / group_size
                                : 1;
    const auto levels = quantum_levels(storage);
    const auto qmax = levels / 2 - 1;

    const std::size_t group_count =
        grouping == Grouping::PerTensor ? 1 : rows * matrix.groups_per_row;
    matrix.scales.assign(group_count, 1.0F);
    if (scheme == Scheme::Asymmetric) matrix.zero_points.assign(group_count, 0.0F);

    const auto dense = weight.contiguous();
    const auto values = dense.data();

    const auto assign_group = [&](std::size_t index, float low, float high) {
        if (scheme == Scheme::Symmetric) {
            const float magnitude = std::max(std::abs(low), std::abs(high));
            matrix.scales[index] = magnitude > 0.0F ? magnitude / static_cast<float>(qmax) : 1.0F;
        } else {
            const float span = high - low;
            const float scale = span > 0.0F ? span / static_cast<float>(levels - 1) : 1.0F;
            matrix.scales[index] = scale;
            matrix.zero_points[index] = -low / scale;
        }
    };

    if (grouping == Grouping::PerTensor) {
        float low = std::numeric_limits<float>::infinity();
        float high = -std::numeric_limits<float>::infinity();
        for (float value : values) {
            low = std::min(low, value);
            high = std::max(high, value);
        }
        assign_group(0, low, high);
    } else {
        // Per-channel means one group spanning the whole row; only per-group uses the
        // configured group size (which is zero otherwise).
        const auto group_span = matrix.group_size == 0 ? columns : matrix.group_size;
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t group = 0; group < matrix.groups_per_row; ++group) {
                const auto begin = group * group_span;
                const auto end = std::min(begin + group_span, columns);
                float low = std::numeric_limits<float>::infinity();
                float high = -std::numeric_limits<float>::infinity();
                for (auto column = begin; column < end; ++column) {
                    const float value = values[row * columns + column];
                    low = std::min(low, value);
                    high = std::max(high, value);
                }
                assign_group(row * matrix.groups_per_row + group, low, high);
            }
        }
    }

    matrix.packed.assign(tensor::dtype_storage_bytes(storage, rows * columns), 0);
    const auto offset = static_cast<float>(levels / 2);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const auto index = row * columns + column;
            const auto group = group_of(matrix, row, column);
            const float scale = matrix.scales[group];
            std::uint8_t code = 0;
            if (scheme == Scheme::Symmetric) {
                const float quantized = std::round(values[index] / scale);
                const float clamped = std::clamp(quantized, -static_cast<float>(qmax),
                                                 static_cast<float>(qmax));
                code = static_cast<std::uint8_t>(
                    static_cast<int>(clamped) + static_cast<int>(offset));
            } else {
                const float quantized =
                    std::round(values[index] / scale + matrix.zero_points[group]);
                code = static_cast<std::uint8_t>(
                    std::clamp(quantized, 0.0F, static_cast<float>(levels - 1)));
            }
            store_code(matrix.packed, storage, index, code);
        }
    }
    return matrix;
}

tensor::Tensor dequantize(const QuantizedMatrix& matrix) {
    std::vector<float> values(matrix.element_count(), 0.0F);
    const auto columns = matrix.columns;
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const auto index = row * columns + column;
            values[index] = decode_code(matrix, load_code(matrix, index),
                                        group_of(matrix, row, column));
        }
    }
    return tensor::Tensor::from_vector({matrix.rows, matrix.columns}, std::move(values));
}

double relative_error(const tensor::Tensor& reference, const tensor::Tensor& reconstructed) {
    if (reference.numel() != reconstructed.numel()) {
        throw std::invalid_argument("relative_error needs equal element counts");
    }
    const auto expected = reference.contiguous().data();
    const auto actual = reconstructed.contiguous().data();
    double difference = 0.0;
    double magnitude = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double delta = static_cast<double>(expected[i]) - static_cast<double>(actual[i]);
        difference += delta * delta;
        magnitude += static_cast<double>(expected[i]) * static_cast<double>(expected[i]);
    }
    if (magnitude == 0.0) return std::sqrt(difference);
    return std::sqrt(difference / magnitude);
}

tensor::Tensor matmul(const tensor::Tensor& activations, const QuantizedMatrix& weights) {
    if (activations.rank() != 2 || activations.shape()[1] != weights.rows) {
        throw std::invalid_argument(
            "quantized matmul expects activations [batch, input_features]");
    }
    const auto dense = dequantize(weights);
    return backend::cpu::matmul(activations, dense);
}

tensor::Tensor matmul_fused(const tensor::Tensor& activations, const QuantizedMatrix& weights) {
    if (activations.rank() != 2 || activations.shape()[1] != weights.rows) {
        throw std::invalid_argument(
            "quantized matmul expects activations [batch, input_features]");
    }
    const auto batch = activations.shape()[0];
    const auto rows = weights.rows;
    const auto columns = weights.columns;
    const auto input = activations.contiguous();
    const auto source = input.data();
    std::vector<float> output(batch * columns, 0.0F);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t column = 0; column < columns; ++column) {
            double accumulator = 0.0;
            for (std::size_t row = 0; row < rows; ++row) {
                const auto index = row * columns + column;
                const float weight = decode_code(weights, load_code(weights, index),
                                                 group_of(weights, row, column));
                accumulator += static_cast<double>(source[b * rows + row]) *
                               static_cast<double>(weight);
            }
            output[b * columns + column] = static_cast<float>(accumulator);
        }
    }
    return tensor::Tensor::from_vector({batch, columns}, std::move(output));
}

QuantizedVector quantize_vector(std::span<const float> values, tensor::DType storage) {
    const auto levels = quantum_levels(storage);
    const auto qmax = levels / 2 - 1;
    QuantizedVector vector;
    vector.storage = storage;
    vector.count = values.size();
    float magnitude = 0.0F;
    for (float value : values) magnitude = std::max(magnitude, std::abs(value));
    vector.scale = magnitude > 0.0F ? magnitude / static_cast<float>(qmax) : 1.0F;
    vector.packed.assign(tensor::dtype_storage_bytes(storage, values.size()), 0);
    const auto offset = static_cast<float>(levels / 2);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const float quantized = std::round(values[i] / vector.scale);
        const float clamped = std::clamp(quantized, -static_cast<float>(qmax),
                                         static_cast<float>(qmax));
        const auto code = static_cast<std::uint8_t>(
            static_cast<int>(clamped) + static_cast<int>(offset));
        store_code(vector.packed, storage, i, code);
    }
    return vector;
}

std::vector<float> dequantize_vector(const QuantizedVector& vector) {
    const auto offset = static_cast<int>(quantum_levels(vector.storage) / 2);
    std::vector<float> values(vector.count, 0.0F);
    for (std::size_t i = 0; i < vector.count; ++i) {
        std::uint8_t code = 0;
        switch (vector.storage) {
            case tensor::DType::Int8: code = vector.packed[i]; break;
            case tensor::DType::Int4: {
                const auto byte = vector.packed[i / 2];
                code = static_cast<std::uint8_t>((i & 1U) == 0 ? (byte & 0x0FU) : (byte >> 4));
                break;
            }
            case tensor::DType::Int2:
                code = static_cast<std::uint8_t>(
                    (vector.packed[i / 4] >> (2 * (i % 4))) & 0x03U);
                break;
            default: throw std::invalid_argument("unsupported vector storage");
        }
        values[i] = static_cast<float>(static_cast<int>(code) - offset) * vector.scale;
    }
    return values;
}

} // namespace chimera::quantization
