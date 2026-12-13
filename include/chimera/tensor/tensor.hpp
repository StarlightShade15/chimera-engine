#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>

namespace chimera::tensor {

using Shape = std::vector<std::size_t>;

// Storage encodings the engine understands. `Tensor` itself is always FP32 compute
// storage on the CPU; the low-precision and packed encodings are used by
// `quantization::QuantizedMatrix`, the KV/state cache and the checkpoint formats.
// Conversion and packing helpers live in `chimera/tensor/dtype.hpp`.
enum class DType { Float32, Float16, BFloat16, Int8, Int4, Int2 };
enum class Device { CPU };

class Tensor {
public:
    Tensor() = default;

    static Tensor zeros(Shape shape);
    static Tensor full(Shape shape, float value);
    static Tensor from_vector(Shape shape, std::vector<float> values);
    static Tensor scalar(float value);

    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] const Shape& strides() const noexcept { return strides_; }
    [[nodiscard]] std::size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] std::size_t numel() const;
    [[nodiscard]] bool empty() const { return numel() == 0; }
    [[nodiscard]] bool is_contiguous() const;
    [[nodiscard]] bool writable() const noexcept { return writable_; }
    [[nodiscard]] std::size_t storage_offset() const noexcept { return offset_; }
    [[nodiscard]] DType dtype() const noexcept { return DType::Float32; }
    [[nodiscard]] Device device() const noexcept { return Device::CPU; }

    [[nodiscard]] float value_at(std::span<const std::size_t> indices) const;
    [[nodiscard]] float value_at(std::initializer_list<std::size_t> indices) const;
    float& at(std::span<const std::size_t> indices);
    float& at(std::initializer_list<std::size_t> indices);
    [[nodiscard]] float at2(std::size_t row, std::size_t column) const;
    void set2(std::size_t row, std::size_t column, float value);

    [[nodiscard]] float value_linear(std::size_t logical_index) const;
    void set_linear(std::size_t logical_index, float value);
    [[nodiscard]] std::vector<float> to_vector() const;
    [[nodiscard]] std::span<const float> data() const;
    [[nodiscard]] std::span<float> mutable_data();
    void fill(float value);

    [[nodiscard]] Tensor transpose(std::size_t axis_a, std::size_t axis_b) const;
    [[nodiscard]] Tensor permute(const Shape& axes) const;
    [[nodiscard]] Tensor slice(std::size_t axis, std::int64_t start,
                               std::int64_t stop, std::int64_t step = 1) const;
    [[nodiscard]] Tensor broadcast_to(Shape target_shape) const;
    [[nodiscard]] Tensor reshape(Shape new_shape) const;
    [[nodiscard]] Tensor contiguous() const;

private:
    Tensor(std::shared_ptr<std::vector<float>> storage, Shape shape, Shape strides,
           std::size_t offset, bool writable);

    [[nodiscard]] std::size_t offset_for(std::span<const std::size_t> indices) const;
    [[nodiscard]] std::size_t offset_for_linear(std::size_t logical_index) const;
    void ensure_initialized() const;

    std::shared_ptr<std::vector<float>> storage_;
    Shape shape_;
    Shape strides_;
    std::size_t offset_ = 0;
    bool writable_ = true;
};

[[nodiscard]] Shape broadcast_shape(const Shape& a, const Shape& b);
[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor multiply(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor sum(const Tensor& input, std::size_t axis, bool keep_dimensions = false);
[[nodiscard]] Tensor softmax(const Tensor& input, std::size_t axis);
[[nodiscard]] Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon = 1.0e-5F);

} // namespace chimera::tensor
