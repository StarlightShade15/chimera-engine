#pragma once

#include "chimera/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace chimera::training {

struct ParameterGradient {
    tensor::Tensor* parameter = nullptr;
    tensor::Tensor* gradient = nullptr;
};

// Serialisable AdamW state for checkpointing. The per-parameter moments are stored
// in parameter order and validated against the parameter shapes on restore.
struct AdamWSnapshot {
    std::uint64_t step = 0;
    std::vector<std::vector<float>> first_moment;
    std::vector<std::vector<float>> second_moment;
};

[[nodiscard]] double global_gradient_norm(const std::vector<ParameterGradient>& parameters);
[[nodiscard]] double clip_grad_norm(const std::vector<ParameterGradient>& parameters,
                                    double maximum_norm);

class AdamW {
public:
    AdamW(float learning_rate = 1.0e-3F, float beta1 = 0.9F,
          float beta2 = 0.999F, float epsilon = 1.0e-8F,
          float weight_decay = 0.0F);

    void step(const std::vector<ParameterGradient>& parameters);
    [[nodiscard]] std::uint64_t steps() const noexcept { return step_; }

    // The learning-rate schedule drives the optimizer through this setter: the value
    // applies to the next step() and is not part of the checkpoint (the schedule is a
    // function of the restored absolute step, so it recomputes identically on resume).
    void set_learning_rate(float learning_rate);
    [[nodiscard]] float learning_rate() const noexcept { return learning_rate_; }

    [[nodiscard]] AdamWSnapshot snapshot(
        const std::vector<ParameterGradient>& parameters) const;
    void restore(const std::vector<ParameterGradient>& parameters,
                 const AdamWSnapshot& snapshot);

private:
    struct State {
        tensor::Tensor* parameter = nullptr;
        tensor::Shape shape;
        std::vector<float> first_moment;
        std::vector<float> second_moment;
    };

    float learning_rate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weight_decay_;
    std::uint64_t step_ = 0;
    std::vector<State> states_;
};

} // namespace chimera::training
