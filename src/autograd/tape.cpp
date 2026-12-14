#include "chimera/autograd/tape.hpp"

#include "chimera/backend/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace chimera::autograd {
namespace {

void require_same_shape(const tensor::Tensor& left, const tensor::Tensor& right,
                        const char* operation) {
    if (left.shape() != right.shape()) {
        throw std::invalid_argument(std::string(operation) + " requires equal operand shapes");
    }
}

void accumulate(tensor::Tensor& destination, const tensor::Tensor& source) {
    require_same_shape(destination, source, "gradient accumulation");
    auto dst = destination.mutable_data();
    const auto src = source.data();
    for (std::size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
}

float stable_sigmoid(float value) {
    if (value >= 0.0F) {
        const float e = std::exp(-value);
        return 1.0F / (1.0F + e);
    }
    const float e = std::exp(value);
    return e / (1.0F + e);
}

} // namespace

const tensor::Tensor& Value::data() const {
    if (tape_ == nullptr) throw std::logic_error("uninitialized autograd value");
    return tape_->node(*this).value;
}

tensor::Tensor& Value::grad() {
    if (tape_ == nullptr) throw std::logic_error("uninitialized autograd value");
    return tape_->node(*this).gradient;
}

const tensor::Tensor& Value::grad() const {
    if (tape_ == nullptr) throw std::logic_error("uninitialized autograd value");
    return tape_->node(*this).gradient;
}

bool Value::requires_grad() const {
    if (tape_ == nullptr) throw std::logic_error("uninitialized autograd value");
    return tape_->node(*this).requires_gradient;
}

Tape::Node& Tape::node(Value value) {
    if (value.tape_ != this || value.node_ >= nodes_.size()) {
        throw std::invalid_argument("autograd value does not belong to this tape");
    }
    return nodes_[value.node_];
}

const Tape::Node& Tape::node(Value value) const {
    if (value.tape_ != this || value.node_ >= nodes_.size()) {
        throw std::invalid_argument("autograd value does not belong to this tape");
    }
    return nodes_[value.node_];
}

Value Tape::append(tensor::Tensor value, bool requires_gradient,
                   std::function<void(const tensor::Tensor&)> backward_function) {
    if (!value.is_contiguous()) value = value.contiguous();
    const auto gradient = tensor::Tensor::zeros(value.shape());
    nodes_.push_back(Node{std::move(value), gradient, requires_gradient,
                          std::move(backward_function)});
    return Value(this, nodes_.size() - 1);
}

Value Tape::variable(const tensor::Tensor& value) { return append(value, true); }
Value Tape::constant(const tensor::Tensor& value) { return append(value, false); }

Value Tape::add(Value left, Value right) {
    if (left.tape_ != this || right.tape_ != this) throw std::invalid_argument("autograd operands must belong to the same tape");
    const auto left_id = left.node_;
    const auto right_id = right.node_;
    const auto left_value = node(left).value;
    const auto right_value = node(right).value;
    require_same_shape(left_value, right_value, "autograd addition");
    auto output = tensor::add(left_value, right_value);
    const bool requires_gradient = node(left).requires_gradient || node(right).requires_gradient;
    return append(std::move(output), requires_gradient,
        [this, left_id, right_id](const tensor::Tensor& gradient) {
            if (nodes_[left_id].requires_gradient) accumulate(nodes_[left_id].gradient, gradient);
            if (nodes_[right_id].requires_gradient) accumulate(nodes_[right_id].gradient, gradient);
        });
}

Value Tape::multiply(Value left, Value right) {
    if (left.tape_ != this || right.tape_ != this) throw std::invalid_argument("autograd operands must belong to the same tape");
    const auto left_id = left.node_;
    const auto right_id = right.node_;
    const auto left_value = node(left).value;
    const auto right_value = node(right).value;
    require_same_shape(left_value, right_value, "autograd multiplication");
    auto output = tensor::multiply(left_value, right_value);
    const bool requires_gradient = node(left).requires_gradient || node(right).requires_gradient;
    return append(std::move(output), requires_gradient,
        [this, left_id, right_id, left_value, right_value](const tensor::Tensor& gradient) {
            if (nodes_[left_id].requires_gradient) {
                auto result = tensor::Tensor::zeros(left_value.shape());
                auto dst = result.mutable_data();
                const auto grad = gradient.data();
                const auto rhs = right_value.data();
                for (std::size_t i = 0; i < dst.size(); ++i) dst[i] = grad[i] * rhs[i];
                accumulate(nodes_[left_id].gradient, result);
            }
            if (nodes_[right_id].requires_gradient) {
                auto result = tensor::Tensor::zeros(right_value.shape());
                auto dst = result.mutable_data();
                const auto grad = gradient.data();
                const auto lhs = left_value.data();
                for (std::size_t i = 0; i < dst.size(); ++i) dst[i] = grad[i] * lhs[i];
                accumulate(nodes_[right_id].gradient, result);
            }
        });
}

Value Tape::matmul(Value left, Value right) {
    if (left.tape_ != this || right.tape_ != this) throw std::invalid_argument("autograd operands must belong to the same tape");
    const auto left_id = left.node_;
    const auto right_id = right.node_;
    const auto left_value = node(left).value;
    const auto right_value = node(right).value;
    if (left_value.rank() != 2 || right_value.rank() != 2 || left_value.shape()[1] != right_value.shape()[0]) {
        throw std::invalid_argument("autograd matmul requires compatible rank-2 operands");
    }
    auto output = backend::cpu::matmul(left_value, right_value);
    const bool requires_gradient = node(left).requires_gradient || node(right).requires_gradient;
    return append(std::move(output), requires_gradient,
        [this, left_id, right_id, left_value, right_value](const tensor::Tensor& gradient) {
            const auto rows = left_value.shape()[0];
            const auto inner = left_value.shape()[1];
            const auto columns = right_value.shape()[1];
            const auto grad = gradient.data();
            if (nodes_[left_id].requires_gradient) {
                auto result = tensor::Tensor::zeros(left_value.shape());
                auto dst = result.mutable_data();
                const auto rhs = right_value.data();
                for (std::size_t row = 0; row < rows; ++row)
                    for (std::size_t k = 0; k < inner; ++k)
                        for (std::size_t col = 0; col < columns; ++col)
                            dst[row * inner + k] += grad[row * columns + col] * rhs[k * columns + col];
                accumulate(nodes_[left_id].gradient, result);
            }
            if (nodes_[right_id].requires_gradient) {
                auto result = tensor::Tensor::zeros(right_value.shape());
                auto dst = result.mutable_data();
                const auto lhs = left_value.data();
                for (std::size_t k = 0; k < inner; ++k)
                    for (std::size_t col = 0; col < columns; ++col)
                        for (std::size_t row = 0; row < rows; ++row)
                            dst[k * columns + col] += lhs[row * inner + k] * grad[row * columns + col];
                accumulate(nodes_[right_id].gradient, result);
            }
        });
}

Value Tape::silu(Value input) {
    if (input.tape_ != this) throw std::invalid_argument("autograd value does not belong to this tape");
    const auto input_id = input.node_;
    const auto input_value = node(input).value;
    auto output = tensor::Tensor::zeros(input_value.shape());
    auto out = output.mutable_data();
    const auto values = input_value.data();
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = values[i] * stable_sigmoid(values[i]);
    return append(std::move(output), node(input).requires_gradient,
        [this, input_id, input_value](const tensor::Tensor& gradient) {
            if (!nodes_[input_id].requires_gradient) return;
            auto result = tensor::Tensor::zeros(input_value.shape());
            auto dst = result.mutable_data();
            const auto x = input_value.data();
            const auto grad = gradient.data();
            for (std::size_t i = 0; i < dst.size(); ++i) {
                const float sigmoid = stable_sigmoid(x[i]);
                dst[i] = grad[i] * sigmoid * (1.0F + x[i] * (1.0F - sigmoid));
            }
            accumulate(nodes_[input_id].gradient, result);
        });
}

Value Tape::rms_norm(Value input, Value weight, float epsilon) {
    if (input.tape_ != this || weight.tape_ != this) throw std::invalid_argument("autograd operands must belong to the same tape");
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) throw std::invalid_argument("RMSNorm epsilon must be positive and finite");
    const auto input_id = input.node_;
    const auto weight_id = weight.node_;
    const auto input_value = node(input).value;
    const auto weight_value = node(weight).value;
    if (input_value.rank() == 0 || weight_value.rank() != 1 || input_value.shape().back() != weight_value.shape()[0]) {
        throw std::invalid_argument("autograd RMSNorm expects [..., width] input and [width] weight");
    }
    const auto width = input_value.shape().back();
    const auto rows = input_value.numel() / width;
    auto output = tensor::rms_norm(input_value, weight_value, epsilon);
    const bool requires_gradient = node(input).requires_gradient || node(weight).requires_gradient;
    return append(std::move(output), requires_gradient,
        [this, input_id, weight_id, input_value, weight_value, width, rows, epsilon](const tensor::Tensor& gradient) {
            const auto x = input_value.data();
            const auto w = weight_value.data();
            const auto g = gradient.data();
            if (nodes_[input_id].requires_gradient) {
                auto result = tensor::Tensor::zeros(input_value.shape());
                auto dx = result.mutable_data();
                for (std::size_t row = 0; row < rows; ++row) {
                    double mean_square = 0.0;
                    for (std::size_t col = 0; col < width; ++col) {
                        const auto index = row * width + col;
                        mean_square += static_cast<double>(x[index]) * x[index];
                    }
                    const float inverse_rms = 1.0F / std::sqrt(static_cast<float>(mean_square / width) + epsilon);
                    double projection = 0.0;
                    for (std::size_t col = 0; col < width; ++col) {
                        const auto index = row * width + col;
                        projection += static_cast<double>(g[index] * w[col] * x[index] * inverse_rms);
                    }
                    projection /= width;
                    for (std::size_t col = 0; col < width; ++col) {
                        const auto index = row * width + col;
                        const float normalized = x[index] * inverse_rms;
                        dx[index] = inverse_rms * (g[index] * w[col] - normalized * static_cast<float>(projection));
                    }
                }
                accumulate(nodes_[input_id].gradient, result);
            }
            if (nodes_[weight_id].requires_gradient) {
                auto result = tensor::Tensor::zeros(weight_value.shape());
                auto dw = result.mutable_data();
                for (std::size_t row = 0; row < rows; ++row) {
                    double mean_square = 0.0;
                    for (std::size_t col = 0; col < width; ++col) {
                        const auto index = row * width + col;
                        mean_square += static_cast<double>(x[index]) * x[index];
                    }
                    const float inverse_rms = 1.0F / std::sqrt(static_cast<float>(mean_square / width) + epsilon);
                    for (std::size_t col = 0; col < width; ++col) {
                        const auto index = row * width + col;
                        dw[col] += g[index] * x[index] * inverse_rms;
                    }
                }
                accumulate(nodes_[weight_id].gradient, result);
            }
        });
}

Value Tape::softmax(Value input) {
    if (input.tape_ != this) throw std::invalid_argument("autograd value does not belong to this tape");
    const auto input_id = input.node_;
    const auto input_value = node(input).value;
    if (input_value.rank() != 2) throw std::invalid_argument("autograd softmax currently requires rank-2 input");
    auto output = tensor::softmax(input_value, 1);
    const auto output_value = output;
    const auto rows = input_value.shape()[0];
    const auto cols = input_value.shape()[1];
    return append(std::move(output), node(input).requires_gradient,
        [this, input_id, output_value, rows, cols](const tensor::Tensor& gradient) {
            if (!nodes_[input_id].requires_gradient) return;
            const auto y = output_value.data();
            const auto g = gradient.data();
            auto result = tensor::Tensor::zeros({rows, cols});
            auto dx = result.mutable_data();
            for (std::size_t row = 0; row < rows; ++row) {
                double dot = 0.0;
                for (std::size_t col = 0; col < cols; ++col) dot += static_cast<double>(y[row * cols + col]) * g[row * cols + col];
                for (std::size_t col = 0; col < cols; ++col) dx[row * cols + col] = y[row * cols + col] * (g[row * cols + col] - static_cast<float>(dot));
            }
            accumulate(nodes_[input_id].gradient, result);
        });
}

Value Tape::sum(Value input) {
    if (input.tape_ != this) throw std::invalid_argument("autograd value does not belong to this tape");
    const auto input_id = input.node_;
    const auto input_value = node(input).value;
    double total = 0.0;
    for (const auto value : input_value.data()) total += value;
    return append(tensor::Tensor::scalar(static_cast<float>(total)), node(input).requires_gradient,
        [this, input_id](const tensor::Tensor& gradient) {
            if (!nodes_[input_id].requires_gradient) return;
            auto result = tensor::Tensor::full(nodes_[input_id].value.shape(), gradient.value_linear(0));
            accumulate(nodes_[input_id].gradient, result);
        });
}

Value Tape::cross_entropy(Value logits, std::span<const std::int64_t> targets,
                          std::int64_t ignore_index, std::span<const float> weights) {
    if (logits.tape_ != this) throw std::invalid_argument("autograd value does not belong to this tape");
    const auto logits_id = logits.node_;
    const auto input = node(logits).value;
    if (input.rank() != 2 || input.shape()[1] == 0 || input.shape()[0] != targets.size()) {
        throw std::invalid_argument("cross entropy expects [rows, classes] logits and one target per row");
    }
    const auto rows = input.shape()[0];
    const auto classes = input.shape()[1];
    const auto x = input.data();
    const bool weighted = !weights.empty();
    if (weighted && weights.size() != rows) {
        throw std::invalid_argument("cross entropy weights must contain one value per row");
    }
    if (weighted) {
        for (const auto weight : weights) {
            if (!std::isfinite(weight) || weight < 0.0F) {
                throw std::invalid_argument("cross entropy weights must be finite and non-negative");
            }
        }
    }
    std::size_t valid_rows = 0;
    double loss_sum = 0.0;
    double weight_sum = 0.0;
    std::vector<float> probabilities(rows * classes, 0.0F);
    std::vector<float> row_weight(rows, weighted ? 0.0F : 1.0F);
    for (std::size_t row = 0; row < rows; ++row) {
        if (targets[row] == ignore_index) continue;
        if (targets[row] < 0 || static_cast<std::uint64_t>(targets[row]) >= classes) throw std::out_of_range("cross entropy target is outside class range");
        const float weight = weighted ? weights[row] : 1.0F;
        row_weight[row] = weight;
        if (weight == 0.0F) continue;
        const auto start = row * classes;
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::size_t col = 0; col < classes; ++col) {
            if (!std::isfinite(x[start + col])) throw std::domain_error("cross entropy logits must be finite");
            maximum = std::max(maximum, x[start + col]);
        }
        double denominator = 0.0;
        for (std::size_t col = 0; col < classes; ++col) {
            probabilities[start + col] = std::exp(x[start + col] - maximum);
            denominator += probabilities[start + col];
        }
        for (std::size_t col = 0; col < classes; ++col) probabilities[start + col] /= static_cast<float>(denominator);
        loss_sum += static_cast<double>(weight) *
                    (static_cast<double>(maximum) + std::log(denominator) -
                     x[start + static_cast<std::size_t>(targets[row])]);
        weight_sum += weight;
        ++valid_rows;
    }
    if (!weighted && valid_rows == 0) {
        throw std::invalid_argument("cross entropy batch contains no non-ignored targets");
    }
    // A mask can legitimately select nothing in a window. The loss is then zero with a
    // zero gradient, not a NaN and not an error: the caller's accumulation group keeps
    // its slot and contributes nothing.
    const float loss = weight_sum > 0.0
        ? static_cast<float>(loss_sum / weight_sum)
        : 0.0F;
    return append(tensor::Tensor::scalar(loss), node(logits).requires_gradient,
        [this, logits_id, targets = std::vector<std::int64_t>(targets.begin(), targets.end()),
         probabilities = std::move(probabilities), row_weight = std::move(row_weight),
         rows, classes, weight_sum, ignore_index](const tensor::Tensor& gradient) {
            if (!nodes_[logits_id].requires_gradient || weight_sum <= 0.0) return;
            const float upstream = gradient.value_linear(0) / static_cast<float>(weight_sum);
            auto result = tensor::Tensor::zeros({rows, classes});
            auto dx = result.mutable_data();
            for (std::size_t row = 0; row < rows; ++row) {
                if (targets[row] == ignore_index) continue;
                const float weight = row_weight[row];
                if (weight == 0.0F) continue;
                for (std::size_t col = 0; col < classes; ++col) {
                    dx[row * classes + col] = weight * probabilities[row * classes + col];
                }
                dx[row * classes + static_cast<std::size_t>(targets[row])] -= weight;
            }
            for (auto& value : dx) value *= upstream;
            accumulate(nodes_[logits_id].gradient, result);
        });
}

Value Tape::apply(std::span<const Value> inputs, tensor::Tensor output,
                  BackwardFunction backward_function) {
    std::vector<std::size_t> identifiers;
    identifiers.reserve(inputs.size());
    bool requires_gradient = false;
    for (const auto input : inputs) {
        (void)node(input);
        identifiers.push_back(input.node_);
        requires_gradient = requires_gradient || nodes_[input.node_].requires_gradient;
    }
    if (!backward_function && requires_gradient) {
        throw std::invalid_argument("differentiable custom op requires a backward function");
    }
    return append(std::move(output), requires_gradient,
        [this, identifiers, capture = std::move(backward_function)](const tensor::Tensor& gradient) {
            if (!capture) return;
            std::vector<tensor::Tensor> input_gradients;
            input_gradients.reserve(identifiers.size());
            for (const auto identifier : identifiers) {
                input_gradients.push_back(tensor::Tensor::zeros(nodes_[identifier].value.shape()));
            }
            capture(gradient, input_gradients);
            for (std::size_t i = 0; i < identifiers.size(); ++i) {
                if (!nodes_[identifiers[i]].requires_gradient) continue;
                if (!input_gradients[i].is_contiguous() ||
                    input_gradients[i].numel() != nodes_[identifiers[i]].value.numel()) {
                    throw std::logic_error("custom op produced a gradient with the wrong element count");
                }
                accumulate(nodes_[identifiers[i]].gradient, input_gradients[i]);
            }
        });
}

Value Tape::checkpoint(std::span<const Value> inputs, Segment segment) {
    std::vector<std::size_t> ids;
    bool requires_gradient = false;
    for (auto v : inputs) {
        requires_gradient |= node(v).requires_gradient;
        ids.push_back(v.node_);
    }
    auto replay = [this, ids, segment = std::move(segment)](const tensor::Tensor* seed) {
        Tape local;
        std::vector<Value> leaves;
        for (auto i : ids) leaves.push_back(local.variable(nodes_[i].value));
        auto result = segment(local, leaves);
        auto output = local.node(result).value;
        if (seed) {
            local.propagate(result, *seed, true);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                auto& dest = nodes_[ids[i]];
                if (dest.requires_gradient) accumulate(dest.gradient, leaves[i].grad());
            }
        }
        return output;
    };
    auto output = replay(nullptr);
    return append(std::move(output), requires_gradient,
        [replay = std::move(replay)](const tensor::Tensor& grad) { replay(&grad); });
}

void Tape::backward(Value loss) {
    if (node(loss).value.numel() != 1) throw std::invalid_argument("backward requires a scalar loss");
    propagate(loss, tensor::Tensor::full(loss.data().shape(), 1.f), false);
}

void Tape::backward_and_release(Value loss) {
    if (node(loss).value.numel() != 1) throw std::invalid_argument("backward requires a scalar loss");
    propagate(loss, tensor::Tensor::full(loss.data().shape(), 1.f), true);
}

void Tape::propagate(Value output, const tensor::Tensor& upstream, bool release) {
    require_same_shape(node(output).value, upstream, "backward");
    for (auto& current : nodes_) current.gradient.fill(0.f);
    accumulate(node(output).gradient, upstream);
    for (std::size_t index = output.node_ + 1; index-- > 0;) {
        auto& current = nodes_[index];
        if (!current.backward) continue;
        current.backward(current.gradient);
        if (release) current = Node{};
    }
}

} // namespace chimera::autograd
