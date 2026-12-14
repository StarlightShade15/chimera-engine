#include "chimera/tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace chimera::tensor {
namespace {

std::size_t checked_product(const Shape& shape) {
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
    std::size_t result = 1;
    for (const auto dimension : shape) {
        if (dimension > std::numeric_limits<std::size_t>::max() / result) {
            throw std::overflow_error("tensor shape element count overflows size_t");
        }
        result *= dimension;
    }
    return result;
}

Shape make_contiguous_strides(const Shape& shape) {
    Shape result(shape.size(), 1);
    std::size_t stride = 1;
    for (std::size_t axis = shape.size(); axis-- > 0;) {
        result[axis] = stride;
        if (shape[axis] != 0 && stride > std::numeric_limits<std::size_t>::max() / shape[axis]) {
            throw std::overflow_error("tensor stride overflows size_t");
        }
        stride *= shape[axis];
    }
    return result;
}

Shape coordinates_from_linear(std::size_t linear, const Shape& shape) {
    Shape indices(shape.size(), 0);
    for (std::size_t axis = shape.size(); axis-- > 0;) {
        if (shape[axis] == 0) throw std::out_of_range("cannot index an empty tensor");
        indices[axis] = linear % shape[axis];
        linear /= shape[axis];
    }
    return indices;
}

std::size_t contiguous_offset(const Shape& indices, const Shape& shape) {
    std::size_t result = 0;
    std::size_t stride = 1;
    for (std::size_t axis = shape.size(); axis-- > 0;) {
        result += indices[axis] * stride;
        stride *= shape[axis];
    }
    return result;
}

std::size_t product_range(const Shape& shape, std::size_t begin, std::size_t end) {
    std::size_t result = 1;
    for (std::size_t i = begin; i < end; ++i) {
        if (shape[i] == 0) return 0;
        if (shape[i] > std::numeric_limits<std::size_t>::max() / result) {
            throw std::overflow_error("tensor dimension product overflows size_t");
        }
        result *= shape[i];
    }
    return result;
}

} // namespace

Tensor::Tensor(std::shared_ptr<std::vector<float>> storage, Shape shape, Shape strides,
               std::size_t offset, bool writable)
    : storage_(std::move(storage)), shape_(std::move(shape)), strides_(std::move(strides)),
      offset_(offset), writable_(writable) {}

void Tensor::ensure_initialized() const {
    if (!storage_) throw std::logic_error("tensor is uninitialized");
}

Tensor Tensor::zeros(Shape shape) {
    const auto count = checked_product(shape);
    auto storage = std::make_shared<std::vector<float>>(count, 0.0F);
    auto strides = make_contiguous_strides(shape);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, true);
}

Tensor Tensor::full(Shape shape, float value) {
    const auto count = checked_product(shape);
    auto storage = std::make_shared<std::vector<float>>(count, value);
    auto strides = make_contiguous_strides(shape);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, true);
}

Tensor Tensor::from_vector(Shape shape, std::vector<float> values) {
    const auto count = checked_product(shape);
    if (values.size() != count) {
        throw std::invalid_argument("tensor data size does not match shape");
    }
    auto storage = std::make_shared<std::vector<float>>(std::move(values));
    auto strides = make_contiguous_strides(shape);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, true);
}

Tensor Tensor::scalar(float value) {
    return from_vector({}, {value});
}

std::size_t Tensor::numel() const {
    ensure_initialized();
    return checked_product(shape_);
}

bool Tensor::is_contiguous() const {
    ensure_initialized();
    if (numel() == 0) return true;
    std::size_t expected = 1;
    for (std::size_t axis = shape_.size(); axis-- > 0;) {
        if (shape_[axis] != 1 && strides_[axis] != expected) return false;
        if (shape_[axis] != 0 && expected > std::numeric_limits<std::size_t>::max() / shape_[axis]) {
            return false;
        }
        expected *= shape_[axis];
    }
    return true;
}

std::size_t Tensor::offset_for(std::span<const std::size_t> indices) const {
    ensure_initialized();
    if (indices.size() != rank()) throw std::invalid_argument("index rank does not match tensor rank");
    std::size_t result = offset_;
    for (std::size_t axis = 0; axis < rank(); ++axis) {
        if (indices[axis] >= shape_[axis]) throw std::out_of_range("tensor index out of range");
        result += indices[axis] * strides_[axis];
    }
    if (result >= storage_->size()) throw std::out_of_range("tensor view points outside its storage");
    return result;
}

float Tensor::value_at(std::span<const std::size_t> indices) const {
    ensure_initialized();
    return storage_->at(offset_for(indices));
}

float Tensor::value_at(std::initializer_list<std::size_t> indices) const {
    return value_at(std::span<const std::size_t>(indices.begin(), indices.size()));
}

float& Tensor::at(std::span<const std::size_t> indices) {
    ensure_initialized();
    if (!writable_) throw std::logic_error("cannot write through a broadcast view");
    return storage_->at(offset_for(indices));
}

float& Tensor::at(std::initializer_list<std::size_t> indices) {
    return at(std::span<const std::size_t>(indices.begin(), indices.size()));
}

float Tensor::at2(std::size_t row, std::size_t column) const {
    if (rank() != 2) throw std::invalid_argument("at2 requires a rank-2 tensor");
    const std::size_t indices[] = {row, column};
    return value_at(indices);
}

void Tensor::set2(std::size_t row, std::size_t column, float value) {
    if (rank() != 2) throw std::invalid_argument("set2 requires a rank-2 tensor");
    const std::size_t indices[] = {row, column};
    at(indices) = value;
}

std::size_t Tensor::offset_for_linear(std::size_t logical_index) const {
    ensure_initialized();
    if (logical_index >= numel()) throw std::out_of_range("linear tensor index out of range");
    std::size_t result = offset_;
    for (std::size_t axis = rank(); axis-- > 0;) {
        const auto coordinate = logical_index % shape_[axis];
        logical_index /= shape_[axis];
        result += coordinate * strides_[axis];
    }
    if (result >= storage_->size()) throw std::out_of_range("tensor view points outside its storage");
    return result;
}

float Tensor::value_linear(std::size_t logical_index) const {
    ensure_initialized();
    return storage_->at(offset_for_linear(logical_index));
}

void Tensor::set_linear(std::size_t logical_index, float value) {
    ensure_initialized();
    if (!writable_) throw std::logic_error("cannot write through a broadcast view");
    storage_->at(offset_for_linear(logical_index)) = value;
}

std::vector<float> Tensor::to_vector() const {
    const auto count = numel();
    std::vector<float> result(count);
    if (is_contiguous()) {
        if (count != 0) {
            std::copy_n(storage_->begin() + static_cast<std::ptrdiff_t>(offset_), count, result.begin());
        }
        return result;
    }
    for (std::size_t i = 0; i < count; ++i) result[i] = value_linear(i);
    return result;
}

std::span<const float> Tensor::data() const {
    ensure_initialized();
    if (!is_contiguous()) throw std::logic_error("raw data span requires a contiguous tensor");
    if (numel() == 0) return std::span<const float>(storage_->data(), std::size_t{0});
    return std::span<const float>(storage_->data() + offset_, numel());
}

std::span<float> Tensor::mutable_data() {
    ensure_initialized();
    if (!writable_) throw std::logic_error("cannot access a broadcast view for writing");
    if (!is_contiguous()) throw std::logic_error("mutable data span requires a contiguous tensor");
    if (numel() == 0) return std::span<float>(storage_->data(), std::size_t{0});
    return std::span<float>(storage_->data() + offset_, numel());
}

void Tensor::fill(float value) {
    ensure_initialized();
    if (!writable_) throw std::logic_error("cannot write through a broadcast view");
    const auto count = numel();
    if (is_contiguous()) {
        std::fill_n(storage_->begin() + static_cast<std::ptrdiff_t>(offset_), count, value);
    } else {
        for (std::size_t i = 0; i < count; ++i) set_linear(i, value);
    }
}

Tensor Tensor::transpose(std::size_t axis_a, std::size_t axis_b) const {
    if (axis_a >= rank() || axis_b >= rank()) throw std::out_of_range("transpose axis out of range");
    Shape axes(rank());
    std::iota(axes.begin(), axes.end(), 0);
    std::swap(axes[axis_a], axes[axis_b]);
    return permute(axes);
}

Tensor Tensor::permute(const Shape& axes) const {
    ensure_initialized();
    if (axes.size() != rank()) throw std::invalid_argument("permutation rank does not match tensor rank");
    Shape new_shape(rank());
    Shape new_strides(rank());
    std::vector<bool> seen(rank(), false);
    for (std::size_t i = 0; i < rank(); ++i) {
        if (axes[i] >= rank() || seen[axes[i]]) throw std::invalid_argument("axes must be a permutation");
        seen[axes[i]] = true;
        new_shape[i] = shape_[axes[i]];
        new_strides[i] = strides_[axes[i]];
    }
    return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, writable_);
}

Tensor Tensor::slice(std::size_t axis, std::int64_t start, std::int64_t stop,
                     std::int64_t step) const {
    ensure_initialized();
    if (axis >= rank()) throw std::out_of_range("slice axis out of range");
    if (step <= 0) throw std::invalid_argument("slice step must be positive");
    const auto dimension = static_cast<std::int64_t>(shape_[axis]);
    if (start < 0 || stop < start || stop > dimension) {
        throw std::out_of_range("slice bounds are invalid");
    }
    const auto length = static_cast<std::size_t>((stop - start + step - 1) / step);
    Shape new_shape = shape_;
    Shape new_strides = strides_;
    new_shape[axis] = length;
    if (new_strides[axis] != 0 && static_cast<std::uint64_t>(new_strides[axis]) >
            std::numeric_limits<std::size_t>::max() / static_cast<std::uint64_t>(step)) {
        throw std::overflow_error("slice stride overflows size_t");
    }
    new_strides[axis] *= static_cast<std::size_t>(step);
    const auto offset = offset_ + static_cast<std::size_t>(start) * strides_[axis];
    return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset, writable_);
}

Tensor Tensor::broadcast_to(Shape target_shape) const {
    ensure_initialized();
    if (target_shape.size() < rank()) throw std::invalid_argument("cannot broadcast to a lower rank");
    Shape target_strides(target_shape.size(), 0);
    const std::size_t leading = target_shape.size() - rank();
    bool can_write = writable_;
    for (std::size_t i = 0; i < target_shape.size(); ++i) {
        if (i < leading) {
            can_write = false;
            continue;
        }
        const auto source_axis = i - leading;
        const auto source_dimension = shape_[source_axis];
        const auto target_dimension = target_shape[i];
        if (source_dimension == target_dimension) {
            target_strides[i] = strides_[source_axis];
        } else if (source_dimension == 1) {
            target_strides[i] = 0;
            if (target_dimension > 1) can_write = false;
        } else {
            throw std::invalid_argument("incompatible broadcast dimensions");
        }
    }
    return Tensor(storage_, std::move(target_shape), std::move(target_strides), offset_, can_write);
}

Tensor Tensor::reshape(Shape new_shape) const {
    ensure_initialized();
    if (!is_contiguous()) throw std::invalid_argument("reshape requires a contiguous tensor; call contiguous() first");
    if (checked_product(new_shape) != numel()) throw std::invalid_argument("reshape changes the element count");
    auto new_strides = make_contiguous_strides(new_shape);
    return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, writable_);
}

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    return from_vector(shape_, to_vector());
}

Shape broadcast_shape(const Shape& a, const Shape& b) {
    const auto rank = std::max(a.size(), b.size());
    Shape result(rank, 1);
    for (std::size_t i = 0; i < rank; ++i) {
        const auto a_axis = i < rank - a.size() ? std::size_t{1} : a[i - (rank - a.size())];
        const auto b_axis = i < rank - b.size() ? std::size_t{1} : b[i - (rank - b.size())];
        if (a_axis == b_axis) result[i] = a_axis;
        else if (a_axis == 1) result[i] = b_axis;
        else if (b_axis == 1) result[i] = a_axis;
        else throw std::invalid_argument("tensor shapes are not broadcast-compatible");
    }
    return result;
}

namespace {

template <class Operation>
Tensor binary_elementwise(const Tensor& a, const Tensor& b, Operation operation) {
    const auto output_shape = broadcast_shape(a.shape(), b.shape());
    Tensor output = Tensor::zeros(output_shape);
    const std::size_t a_leading = output_shape.size() - a.rank();
    const std::size_t b_leading = output_shape.size() - b.rank();
    Shape a_indices(a.rank());
    Shape b_indices(b.rank());
    for (std::size_t linear = 0; linear < output.numel(); ++linear) {
        const auto output_indices = coordinates_from_linear(linear, output_shape);
        for (std::size_t axis = 0; axis < a.rank(); ++axis) {
            a_indices[axis] = a.shape()[axis] == 1 ? 0 : output_indices[a_leading + axis];
        }
        for (std::size_t axis = 0; axis < b.rank(); ++axis) {
            b_indices[axis] = b.shape()[axis] == 1 ? 0 : output_indices[b_leading + axis];
        }
        output.set_linear(linear, operation(a.value_at(a_indices), b.value_at(b_indices)));
    }
    return output;
}

} // namespace

Tensor add(const Tensor& a, const Tensor& b) {
    return binary_elementwise(a, b, [](float x, float y) { return x + y; });
}

Tensor multiply(const Tensor& a, const Tensor& b) {
    return binary_elementwise(a, b, [](float x, float y) { return x * y; });
}

Tensor sum(const Tensor& input, std::size_t axis, bool keep_dimensions) {
    if (input.rank() == 0 || axis >= input.rank()) throw std::out_of_range("sum axis out of range");
    Shape output_shape = input.shape();
    if (keep_dimensions) output_shape[axis] = 1;
    else output_shape.erase(output_shape.begin() + static_cast<std::ptrdiff_t>(axis));
    Tensor output = Tensor::zeros(output_shape);
    for (std::size_t linear = 0; linear < input.numel(); ++linear) {
        const auto input_indices = coordinates_from_linear(linear, input.shape());
        Shape output_indices;
        output_indices.reserve(output_shape.size());
        for (std::size_t i = 0; i < input.rank(); ++i) {
            if (i == axis) {
                if (keep_dimensions) output_indices.push_back(0);
            } else {
                output_indices.push_back(input_indices[i]);
            }
        }
        const auto output_linear = contiguous_offset(output_indices, output_shape);
        output.set_linear(output_linear, output.value_linear(output_linear) + input.value_linear(linear));
    }
    return output;
}

Tensor softmax(const Tensor& input, std::size_t axis) {
    if (input.rank() == 0 || axis >= input.rank()) throw std::out_of_range("softmax axis out of range");
    Tensor output = Tensor::zeros(input.shape());
    const auto axis_size = input.shape()[axis];
    if (axis_size == 0) return output;
    const auto outer = product_range(input.shape(), 0, axis);
    const auto inner = product_range(input.shape(), axis + 1, input.rank());
    for (std::size_t outer_index = 0; outer_index < outer; ++outer_index) {
        for (std::size_t inner_index = 0; inner_index < inner; ++inner_index) {
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t j = 0; j < axis_size; ++j) {
                const auto logical = (outer_index * axis_size + j) * inner + inner_index;
                const float value = input.value_linear(logical);
                if (std::isnan(value)) {
                    maximum = value;
                    break;
                }
                maximum = std::max(maximum, value);
            }
            if (std::isnan(maximum)) {
                for (std::size_t j = 0; j < axis_size; ++j) {
                    output.set_linear((outer_index * axis_size + j) * inner + inner_index,
                                      std::numeric_limits<float>::quiet_NaN());
                }
                continue;
            }
            if (std::isinf(maximum)) {
                if (maximum < 0.0F) {
                    for (std::size_t j = 0; j < axis_size; ++j) {
                        output.set_linear((outer_index * axis_size + j) * inner + inner_index, 0.0F);
                    }
                    continue;
                }
                std::size_t positive_infinities = 0;
                for (std::size_t j = 0; j < axis_size; ++j) {
                    const auto logical = (outer_index * axis_size + j) * inner + inner_index;
                    if (input.value_linear(logical) == maximum) ++positive_infinities;
                }
                const float probability = 1.0F / static_cast<float>(positive_infinities);
                for (std::size_t j = 0; j < axis_size; ++j) {
                    const auto logical = (outer_index * axis_size + j) * inner + inner_index;
                    output.set_linear(logical, input.value_linear(logical) == maximum ? probability : 0.0F);
                }
                continue;
            }
            float denominator = 0.0F;
            for (std::size_t j = 0; j < axis_size; ++j) {
                const auto logical = (outer_index * axis_size + j) * inner + inner_index;
                const float value = std::exp(input.value_linear(logical) - maximum);
                output.set_linear(logical, value);
                denominator += value;
            }
            for (std::size_t j = 0; j < axis_size; ++j) {
                const auto logical = (outer_index * axis_size + j) * inner + inner_index;
                output.set_linear(logical, output.value_linear(logical) / denominator);
            }
        }
    }
    return output;
}

Tensor rms_norm(const Tensor& input, const Tensor& weight, float epsilon) {
    if (input.rank() == 0) throw std::invalid_argument("RMSNorm input must have rank at least one");
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    const auto width = input.shape().back();
    if (weight.rank() != 1 || weight.shape()[0] != width) {
        throw std::invalid_argument("RMSNorm weight must be a vector matching the last input dimension");
    }
    Tensor output = Tensor::zeros(input.shape());
    if (width == 0) return output;
    const auto rows = input.numel() / width;
    if (input.is_contiguous() && weight.is_contiguous()) {
        // Decode calls this twice per layer on one row, so the per-element accessor was
        // most of the layer's non-matmul time; the contiguous form is two linear passes.
        const auto source = input.data();
        const auto scale_weight = weight.data();
        auto destination = output.mutable_data();
        for (std::size_t row = 0; row < rows; ++row) {
            const auto base = row * width;
            float mean_square = 0.0F;
            for (std::size_t column = 0; column < width; ++column) {
                const float value = source[base + column];
                mean_square += value * value;
            }
            mean_square /= static_cast<float>(width);
            const float scale = 1.0F / std::sqrt(mean_square + epsilon);
            for (std::size_t column = 0; column < width; ++column) {
                destination[base + column] =
                    source[base + column] * scale * scale_weight[column];
            }
        }
        return output;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        float mean_square = 0.0F;
        for (std::size_t column = 0; column < width; ++column) {
            const float value = input.value_linear(row * width + column);
            mean_square += value * value;
        }
        mean_square /= static_cast<float>(width);
        const float scale = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t column = 0; column < width; ++column) {
            output.set_linear(row * width + column,
                              input.value_linear(row * width + column) * scale * weight.value_linear(column));
        }
    }
    return output;
}

} // namespace chimera::tensor
