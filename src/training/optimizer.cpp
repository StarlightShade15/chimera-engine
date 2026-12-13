#include "chimera/training/optimizer.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace chimera::training {
namespace {

void validate_pair(const ParameterGradient& pair) {
    if (pair.parameter == nullptr || pair.gradient == nullptr) {
        throw std::invalid_argument("optimizer parameter and gradient must not be null");
    }
    if (pair.parameter->shape() != pair.gradient->shape()) {
        throw std::invalid_argument("optimizer parameter and gradient shapes differ");
    }
    if (!pair.parameter->is_contiguous() || !pair.gradient->is_contiguous()) {
        throw std::invalid_argument("optimizer currently requires contiguous tensors");
    }
}

} // namespace

double global_gradient_norm(const std::vector<ParameterGradient>& parameters) {
    double sum_squares = 0.0;
    std::unordered_set<tensor::Tensor*> seen;
    for (const auto& pair : parameters) {
        validate_pair(pair);
        if (!seen.insert(pair.parameter).second) throw std::invalid_argument("optimizer parameter list contains duplicates");
        for (const float value : pair.gradient->data()) {
            if (!std::isfinite(value)) throw std::domain_error("gradient norm is non-finite");
            sum_squares += static_cast<double>(value) * value;
        }
    }
    return std::sqrt(sum_squares);
}

double clip_grad_norm(const std::vector<ParameterGradient>& parameters, double maximum_norm) {
    if (!std::isfinite(maximum_norm) || maximum_norm <= 0.0) {
        throw std::invalid_argument("maximum gradient norm must be finite and positive");
    }
    const double norm = global_gradient_norm(parameters);
    if (norm > maximum_norm) {
        const float scale = static_cast<float>(maximum_norm / (norm + 1.0e-12));
        for (const auto& pair : parameters) {
            auto gradient = pair.gradient->mutable_data();
            for (auto& value : gradient) value *= scale;
        }
    }
    return norm;
}

AdamW::AdamW(float learning_rate, float beta1, float beta2,
             float epsilon, float weight_decay)
    : learning_rate_(learning_rate), beta1_(beta1), beta2_(beta2),
      epsilon_(epsilon), weight_decay_(weight_decay) {
    if (!std::isfinite(learning_rate_) || learning_rate_ <= 0.0F ||
        !std::isfinite(beta1_) || beta1_ < 0.0F || beta1_ >= 1.0F ||
        !std::isfinite(beta2_) || beta2_ < 0.0F || beta2_ >= 1.0F ||
        !std::isfinite(epsilon_) || epsilon_ <= 0.0F ||
        !std::isfinite(weight_decay_) || weight_decay_ < 0.0F) {
        throw std::invalid_argument("invalid AdamW hyperparameters");
    }
}

void AdamW::set_learning_rate(float learning_rate) {
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0F) {
        throw std::invalid_argument("AdamW learning rate must be finite and positive");
    }
    learning_rate_ = learning_rate;
}

AdamWSnapshot AdamW::snapshot(const std::vector<ParameterGradient>& parameters) const {
    AdamWSnapshot result;
    result.step = step_;
    if (states_.empty()) {
        return result;
    }
    if (states_.size() != parameters.size()) {
        throw std::invalid_argument("AdamW snapshot parameter set does not match its state");
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (states_[i].parameter != parameters[i].parameter) {
            throw std::invalid_argument("AdamW snapshot parameter order changed");
        }
    }
    result.first_moment.reserve(states_.size());
    result.second_moment.reserve(states_.size());
    for (const auto& state : states_) {
        result.first_moment.push_back(state.first_moment);
        result.second_moment.push_back(state.second_moment);
    }
    return result;
}

void AdamW::restore(const std::vector<ParameterGradient>& parameters,
                    const AdamWSnapshot& snapshot) {
    if (parameters.empty()) throw std::invalid_argument("AdamW restore requires at least one parameter");
    if (snapshot.first_moment.size() != parameters.size() ||
        snapshot.second_moment.size() != parameters.size()) {
        throw std::invalid_argument("AdamW snapshot does not cover the parameter set");
    }
    std::vector<State> restored;
    restored.reserve(parameters.size());
    std::unordered_set<tensor::Tensor*> seen;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        validate_pair(parameters[i]);
        if (!seen.insert(parameters[i].parameter).second) {
            throw std::invalid_argument("AdamW restore parameter list contains duplicates");
        }
        const auto count = parameters[i].parameter->numel();
        if (snapshot.first_moment[i].size() != count ||
            snapshot.second_moment[i].size() != count) {
            throw std::invalid_argument("AdamW snapshot moment size does not match the parameter");
        }
        restored.push_back(State{parameters[i].parameter, parameters[i].parameter->shape(),
                                 snapshot.first_moment[i], snapshot.second_moment[i]});
    }
    states_ = std::move(restored);
    step_ = snapshot.step;
}

void AdamW::step(const std::vector<ParameterGradient>& parameters) {
    if (parameters.empty()) throw std::invalid_argument("AdamW requires at least one parameter");
    if (step_ == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("AdamW step counter overflow");
    std::unordered_set<tensor::Tensor*> seen;
    for (const auto& pair : parameters) {
        validate_pair(pair);
        if (!seen.insert(pair.parameter).second) throw std::invalid_argument("AdamW parameter list contains duplicates");
        for (const float value : pair.gradient->data()) {
            if (!std::isfinite(value)) throw std::domain_error("AdamW gradient contains non-finite values");
        }
        for (const float value : pair.parameter->data()) {
            if (!std::isfinite(value)) throw std::domain_error("AdamW parameter contains non-finite values");
        }
    }

    if (states_.empty()) {
        states_.reserve(parameters.size());
        for (const auto& pair : parameters) {
            const auto count = pair.parameter->numel();
            states_.push_back(State{pair.parameter, pair.parameter->shape(),
                                    std::vector<float>(count, 0.0F),
                                    std::vector<float>(count, 0.0F)});
        }
    } else {
        if (states_.size() != parameters.size()) throw std::invalid_argument("AdamW parameter set changed after first step");
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            if (states_[i].parameter != parameters[i].parameter ||
                states_[i].shape != parameters[i].parameter->shape()) {
                throw std::invalid_argument("AdamW parameter order/set changed after first step");
            }
        }
    }

    const auto next_step = step_ + 1;
    const double correction1 = 1.0 - std::pow(static_cast<double>(beta1_), static_cast<double>(next_step));
    const double correction2 = 1.0 - std::pow(static_cast<double>(beta2_), static_cast<double>(next_step));
    for (std::size_t p = 0; p < parameters.size(); ++p) {
        auto value = parameters[p].parameter->mutable_data();
        const auto gradient = parameters[p].gradient->data();
        auto& state = states_[p];
        for (std::size_t i = 0; i < value.size(); ++i) {
            state.first_moment[i] = beta1_ * state.first_moment[i] + (1.0F - beta1_) * gradient[i];
            state.second_moment[i] = beta2_ * state.second_moment[i] + (1.0F - beta2_) * gradient[i] * gradient[i];
            const double m_hat = state.first_moment[i] / correction1;
            const double v_hat = state.second_moment[i] / correction2;
            const float update = static_cast<float>(m_hat / (std::sqrt(v_hat) + epsilon_));
            value[i] -= learning_rate_ * (update + weight_decay_ * value[i]);
        }
    }
    step_ = next_step;
}

} // namespace chimera::training
