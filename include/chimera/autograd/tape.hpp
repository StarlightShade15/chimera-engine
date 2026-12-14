#pragma once

#include "chimera/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace chimera::autograd {

class Tape;

class Value {
public:
    Value() = default;
    [[nodiscard]] const tensor::Tensor& data() const;
    [[nodiscard]] tensor::Tensor& grad();
    [[nodiscard]] const tensor::Tensor& grad() const;
    [[nodiscard]] bool requires_grad() const;

private:
    friend class Tape;
    Value(Tape* tape, std::size_t node) : tape_(tape), node_(node) {}
    Tape* tape_ = nullptr;
    std::size_t node_ = 0;
};

// Small CPU FP32 reverse-mode engine. Operations intentionally have explicit,
// tested contracts instead of silently broadcasting during backpropagation.
class Tape {
public:
    [[nodiscard]] Value variable(const tensor::Tensor& value);
    [[nodiscard]] Value constant(const tensor::Tensor& value);

    [[nodiscard]] Value add(Value left, Value right);
    [[nodiscard]] Value multiply(Value left, Value right);
    [[nodiscard]] Value matmul(Value left, Value right);
    [[nodiscard]] Value silu(Value input);
    [[nodiscard]] Value rms_norm(Value input, Value weight, float epsilon = 1.0e-5F);
    [[nodiscard]] Value softmax(Value input);
    [[nodiscard]] Value sum(Value input);
    // Mean cross entropy over the rows whose target is not ignored. `weights`, when
    // non-empty, is one non-negative value per row and turns the mean into a weighted
    // mean (denominator = sum of weights). A zero weight removes the row from the loss
    // and from every gradient; all-zero weights produce a zero loss with zero gradient
    // instead of a division by zero. Passing no weights preserves the plain mean.
    [[nodiscard]] Value cross_entropy(Value logits,
                                     std::span<const std::int64_t> targets,
                                     std::int64_t ignore_index = -1,
                                     std::span<const float> weights = {});

    // General extension point for composite differentiable operations.
    // The backward function receives the upstream gradient and one zero-initialised
    // gradient buffer per input (in input order) to fill. The tape then accumulates
    // those buffers into the autograd graph, so custom ops never need direct node
    // access. Every input must belong to this tape and the buffers must match the
    // input element counts.
    using BackwardFunction = std::function<void(const tensor::Tensor& gradient,
                                                std::span<tensor::Tensor> input_gradients)>;
    [[nodiscard]] Value apply(std::span<const Value> inputs, tensor::Tensor output,
                              BackwardFunction backward);
    [[nodiscard]] Value apply(std::initializer_list<Value> inputs, tensor::Tensor output,
                              BackwardFunction backward) {
        return apply(std::span<const Value>(inputs.begin(), inputs.size()),
                     std::move(output), std::move(backward));
    }

    // Replay a pure subgraph during backward, retaining only its inputs and output.
    using Segment = std::function<Value(Tape&, std::span<const Value>)>;
    [[nodiscard]] Value checkpoint(std::span<const Value> inputs, Segment segment);

    void backward(Value scalar_loss);
    // Single-use training path. Only leaf values and gradients survive this call.
    void backward_and_release(Value scalar_loss);
    [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }

private:
    friend class Value;
    void propagate(Value output, const tensor::Tensor& upstream, bool release);
    struct Node {
        tensor::Tensor value;
        tensor::Tensor gradient;
        bool requires_gradient = false;
        std::function<void(const tensor::Tensor&)> backward;
    };

    [[nodiscard]] Node& node(Value value);
    [[nodiscard]] const Node& node(Value value) const;
    [[nodiscard]] Value append(tensor::Tensor value, bool requires_gradient,
                               std::function<void(const tensor::Tensor&)> backward = {});
    std::vector<Node> nodes_;
};

} // namespace chimera::autograd
