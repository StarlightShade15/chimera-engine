#include "chimera/model/model.hpp"
#include "model_internal.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace chimera::model {

ParameterStore::ParameterStore(std::uint64_t seed) : random_state_(seed) {}

std::uint64_t ParameterStore::next_random() {
    random_state_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t value = random_state_;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

float ParameterStore::uniform(float low, float high) {
    const std::uint32_t top = static_cast<std::uint32_t>(next_random() >> 40);
    const float unit = static_cast<float>(top) / 16777216.0F;
    return low + (high - low) * unit;
}

ParameterPtr ParameterStore::add_uniform(std::string name, tensor::Shape shape, float limit) {
    if (name.empty()) throw std::invalid_argument("parameter name must not be empty");
    if (!std::isfinite(limit) || limit <= 0.0F) throw std::invalid_argument("uniform initializer limit must be positive");
    for (const auto& existing : parameters_) {
        if (existing->name == name) throw std::invalid_argument("duplicate parameter name: " + name);
    }
    const auto count = detail::product(shape);
    std::vector<float> data(count);
    for (auto& value : data) value = uniform(-limit, limit);
    auto parameter = std::make_shared<Parameter>(Parameter{std::move(name),
        tensor::Tensor::from_vector(std::move(shape), std::move(data))});
    parameters_.push_back(parameter);
    return parameter;
}

ParameterPtr ParameterStore::add_constant(std::string name, tensor::Shape shape, float value) {
    if (name.empty()) throw std::invalid_argument("parameter name must not be empty");
    for (const auto& existing : parameters_) {
        if (existing->name == name) throw std::invalid_argument("duplicate parameter name: " + name);
    }
    auto parameter = std::make_shared<Parameter>(Parameter{std::move(name),
        tensor::Tensor::full(std::move(shape), value)});
    parameters_.push_back(parameter);
    return parameter;
}

ParameterPtr ParameterStore::find(const std::string& name) const {
    for (const auto& parameter : parameters_) {
        if (parameter->name == name) return parameter;
    }
    return {};
}

std::uint64_t ParameterStore::count_parameters() const {
    std::uint64_t count = 0;
    for (const auto& parameter : parameters_) {
        const auto n = static_cast<std::uint64_t>(parameter->value.numel());
        count = detail::checked_add_u64(count, n, "parameter count");
    }
    return count;
}

Linear::Linear(ParameterStore& store, std::string name, std::size_t input_size,
               std::size_t output_size)
    : input_size_(input_size), output_size_(output_size) {
    if (input_size == 0 || output_size == 0) throw std::invalid_argument("linear dimensions must be positive");
    if (input_size > std::numeric_limits<std::size_t>::max() - output_size) {
        throw std::overflow_error("linear initialization dimensions overflow");
    }
    const float limit = std::sqrt(6.0F / static_cast<float>(input_size + output_size));
    weight_ = store.add_uniform(std::move(name), {input_size, output_size}, limit);
}

tensor::Tensor Linear::forward(const tensor::Tensor& input) const {
    if (input.rank() != 2 || input.shape()[1] != input_size_) {
        throw std::invalid_argument("linear input must be [rows, in_features]");
    }
    return backend::cpu::matmul(input, weight_->value);
}

RMSNorm::RMSNorm(ParameterStore& store, std::string name, std::size_t width,
                 float epsilon)
    : epsilon_(epsilon) {
    if (width == 0) throw std::invalid_argument("RMSNorm width must be positive");
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) throw std::invalid_argument("RMSNorm epsilon must be positive");
    weight_ = store.add_constant(std::move(name), {width}, 1.0F);
}

tensor::Tensor RMSNorm::forward(const tensor::Tensor& input) const {
    return tensor::rms_norm(input, weight_->value, epsilon_);
}

SwiGLU::SwiGLU(ParameterStore& store, std::string name, std::size_t hidden_size,
               std::size_t intermediate_size)
    : gate_(store, name + ".gate", hidden_size, intermediate_size),
      up_(store, name + ".up", hidden_size, intermediate_size),
      down_(store, name + ".down", intermediate_size, hidden_size) {}

tensor::Tensor SwiGLU::forward(const tensor::Tensor& input) const {
    auto gate = gate_.forward(input);
    auto up = up_.forward(input);
    auto gate_data = gate.mutable_data();
    const auto up_data = up.data();
    for (std::size_t i = 0; i < gate_data.size(); ++i) {
        gate_data[i] = detail::silu(gate_data[i]) * up_data[i];
    }
    return down_.forward(gate);
}

} // namespace chimera::model
