#pragma once

#include "chimera/tensor/dtype.hpp"
#include "chimera/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chimera::quantization {

// Symmetric uses one scale per group around zero; asymmetric adds a zero point so the
// representable range can be shifted to cover skewed distributions.
enum class Scheme { Symmetric, Asymmetric };
// Grouping is applied along each row of the stored weight matrix. `PerGroup` needs a
// positive group size; the final group of a row may be shorter than the others.
enum class Grouping { PerTensor, PerChannel, PerGroup };

// Quantized weight matrix in the engine's Linear layout: `rows` input features by
// `columns` output features, so `matmul(activations [batch, rows], weights)` yields
// [batch, columns] exactly like the FP32 `Linear::forward`.
struct QuantizedMatrix {
    std::size_t rows = 0;
    std::size_t columns = 0;
    tensor::DType storage = tensor::DType::Int8;
    Scheme scheme = Scheme::Symmetric;
    Grouping grouping = Grouping::PerChannel;
    std::size_t group_size = 0;    // 0 unless Grouping::PerGroup
    std::size_t groups_per_row = 0;
    std::vector<float> scales;
    std::vector<float> zero_points; // empty when symmetric
    std::vector<std::uint8_t> packed;

    [[nodiscard]] int quantum_levels() const;
    [[nodiscard]] int quant_max() const;
    [[nodiscard]] std::size_t element_count() const { return rows * columns; }
    [[nodiscard]] std::size_t storage_bytes() const { return packed.size(); }
};

[[nodiscard]] const char* to_string(Scheme scheme);
[[nodiscard]] const char* to_string(Grouping grouping);

// Quantizes a 2-D weight matrix. `storage` must be Int8, Int4 or Int2.
[[nodiscard]] QuantizedMatrix quantize(const tensor::Tensor& weight,
                                       tensor::DType storage,
                                       Grouping grouping,
                                       std::size_t group_size = 0,
                                       Scheme scheme = Scheme::Symmetric);

// Reconstructs the dense FP32 matrix.
[[nodiscard]] tensor::Tensor dequantize(const QuantizedMatrix& matrix);

// Relative Frobenius error ||reference - reconstructed|| / ||reference||.
[[nodiscard]] double relative_error(const tensor::Tensor& reference,
                                    const tensor::Tensor& reconstructed);

// Dequantize once, then run the dense FP32 kernel. This is the fast path.
[[nodiscard]] tensor::Tensor matmul(const tensor::Tensor& activations,
                                    const QuantizedMatrix& weights);

// Reference kernel that decodes each weight on the fly without materialising the dense
// matrix. Used to cross-check `matmul`; both must agree to within FP rounding.
[[nodiscard]] tensor::Tensor matmul_fused(const tensor::Tensor& activations,
                                          const QuantizedMatrix& weights);

// Single symmetric int8/int4 block used for KV-cache and recurrent-state storage. One
// scale covers the whole vector (one token, one head).
struct QuantizedVector {
    float scale = 0.0F;
    tensor::DType storage = tensor::DType::Int8;
    std::size_t count = 0;
    std::vector<std::uint8_t> packed;
};

[[nodiscard]] QuantizedVector quantize_vector(std::span<const float> values,
                                              tensor::DType storage);
[[nodiscard]] std::vector<float> dequantize_vector(const QuantizedVector& vector);

} // namespace chimera::quantization
