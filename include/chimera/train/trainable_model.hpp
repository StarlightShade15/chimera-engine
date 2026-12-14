#pragma once

#include "chimera/autograd/tape.hpp"
#include "chimera/model/config.hpp"
#include "chimera/model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace chimera::train {

// Padded batch geometry shared by every training kernel. `lengths[b]` is the number
// of valid tokens in row b; rows beyond it are padding. The training path mirrors the
// inference path exactly, including per-sequence resets of the causal convolution and
// of the DeltaNet recurrent state.
struct Layout {
    std::size_t batch = 0;
    std::size_t sequence = 0;
    std::vector<std::size_t> lengths;

    [[nodiscard]] std::size_t rows() const noexcept { return batch * sequence; }
    [[nodiscard]] std::size_t length(std::size_t index) const {
        return lengths.empty() ? sequence : lengths[index];
    }
};

// Reverse-mode (autograd) Chimera forward pass plus a causal language-model loss.
//
// The model wraps a real model::ChimeraModel, so the parameter set, tensor names and
// initialisation order are the same objects used by the inference path. Nothing is
// re-instantiated, which keeps the parameter ledger and checkpoint names in sync.
class TrainableChimera {
public:
    struct Forward {
        autograd::Value loss;
        autograd::Value logits;
        // Values in `parameters()` order. Their gradients are complete after
        // Tape::backward(loss) because each parameter is bound exactly once per pass.
        std::vector<autograd::Value> parameters;
    };

    explicit TrainableChimera(model::ChimeraConfig config, std::uint64_t seed = 1,
                              std::uint64_t maximum_parameter_bytes =
                                  512ULL * 1024ULL * 1024ULL);

    // `inputs[b].size()` must equal `targets[b].size()`; target value -1 means
    // "ignored" (padding or masked label). `loss_mask`, when non-empty, is one
    // non-negative weight per target row: 0 removes the token from the loss and from
    // every gradient, 1 keeps it, and the loss is normalised by the sum of weights.
    // An all-zero mask yields a zero loss and a zero gradient.
    [[nodiscard]] Forward forward(
        autograd::Tape& tape,
        const std::vector<std::vector<std::uint32_t>>& inputs,
        const std::vector<std::vector<std::int64_t>>& targets,
        bool checkpoint_layers = false,
        const std::vector<std::vector<float>>& loss_mask = {}) const;

    [[nodiscard]] Layout layout_for(
        const std::vector<std::vector<std::uint32_t>>& inputs) const;

    [[nodiscard]] const std::vector<model::ParameterPtr>& parameters() const noexcept {
        return parameters_;
    }
    [[nodiscard]] const model::ParameterPtr& parameter(const std::string& name) const;
    [[nodiscard]] const model::ChimeraConfig& config() const noexcept { return model_.config(); }
    [[nodiscard]] std::uint64_t count_parameters() const { return model_.count_parameters(); }
    [[nodiscard]] std::uint64_t parameter_bytes() const {
        return count_parameters() * static_cast<std::uint64_t>(sizeof(float));
    }

private:
    model::ChimeraModel model_;
    std::vector<model::ParameterPtr> parameters_;
    std::unordered_map<std::string, std::size_t> index_;
};

} // namespace chimera::train
