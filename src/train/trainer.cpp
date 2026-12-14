#include "chimera/train/trainer.hpp"

#include "chimera/checkpoint/checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace chimera::train {
namespace {

const TrainingConfig& validated(const TrainingConfig& config) {
    config.validate();
    return config;
}


} // namespace

void TrainingConfig::validate() const {
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0F) {
        throw std::invalid_argument("training learning_rate must be finite and positive");
    }
    if (!std::isfinite(beta1) || beta1 < 0.0F || beta1 >= 1.0F) {
        throw std::invalid_argument("training beta1 must be in [0, 1)");
    }
    if (!std::isfinite(beta2) || beta2 < 0.0F || beta2 >= 1.0F) {
        throw std::invalid_argument("training beta2 must be in [0, 1)");
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) {
        throw std::invalid_argument("training epsilon must be finite and positive");
    }
    if (!std::isfinite(weight_decay) || weight_decay < 0.0F) {
        throw std::invalid_argument("training weight_decay must be finite and non-negative");
    }
    if (!std::isfinite(max_gradient_norm) || max_gradient_norm <= 0.0) {
        throw std::invalid_argument("training max_gradient_norm must be finite and positive");
    }
    if (gradient_accumulation == 0) {
        throw std::invalid_argument("training gradient_accumulation must be at least one");
    }
    if (!std::isfinite(minimum_learning_rate) || minimum_learning_rate < 0.0) {
        throw std::invalid_argument("training minimum_learning_rate must be finite and non-negative");
    }
    if (minimum_learning_rate > static_cast<double>(learning_rate)) {
        throw std::invalid_argument("training minimum_learning_rate exceeds the peak learning rate");
    }
    if (total_steps > 0 && warmup_steps >= total_steps) {
        throw std::invalid_argument("training warmup_steps must be shorter than total_steps");
    }
}

Trainer::Trainer(TrainableChimera& model, TrainingConfig config)
    : model_(&model), config_(validated(config)),
      optimizer_(config_.learning_rate, config_.beta1, config_.beta2, config_.epsilon,
                 config_.weight_decay),
      schedule_(ScheduleConfig{config_.schedule,
                               static_cast<double>(config_.learning_rate),
                               config_.minimum_learning_rate,
                               config_.warmup_steps,
                               config_.total_steps,
                               config_.schedule_origin}) {
    const auto& parameters = model_->parameters();
    accumulated_gradients_.reserve(parameters.size());
    pairs_.reserve(parameters.size());
    for (const auto& parameter : parameters) {
        accumulated_gradients_.push_back(tensor::Tensor::zeros(parameter->value.shape()));
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        pairs_.push_back(training::ParameterGradient{&parameters[i]->value,
                                                     &accumulated_gradients_[i]});
    }
}

void Trainer::clear_gradients() {
    for (auto& gradient : accumulated_gradients_) gradient.fill(0.0F);
}

StepReport Trainer::accumulate(const Batch& batch) {
    StepReport report;
    autograd::Tape tape;
    TrainableChimera::Forward forward;
    try {
        forward = model_->forward(tape, batch.inputs, batch.targets,
                                  config_.checkpoint_layers, batch.loss_mask);
    } catch (const std::domain_error&) {
        // Cross-entropy raises domain_error for non-finite logits. Treat that as a
        // skipped data microbatch, advance the data position, and discard any partial
        // accumulation group; malformed shapes/IDs still surface as hard errors.
        ++microbatches_;
        for (const auto& row : batch.inputs) tokens_seen_ += row.size();
        clear_gradients();
        pending_loss_sum_ = 0.0;
        pending_ = 0;
        ++skipped_steps_;
        report.skipped_nonfinite = true;
        return report;
    }
    const auto loss = static_cast<double>(forward.loss.data().value_linear(0));
    report.loss = loss;
    ++microbatches_;
    for (const auto& row : batch.inputs) tokens_seen_ += row.size();
    if (!std::isfinite(loss)) {
        // Discard the entire accumulation group. Keeping earlier finite microbatch
        // gradients here would mix samples from two nominal optimizer steps after the
        // caller skips this non-finite batch.
        clear_gradients();
        pending_loss_sum_ = 0.0;
        pending_ = 0;
        ++skipped_steps_;
        report.skipped_nonfinite = true;
        return report;
    }
    tape.backward_and_release(forward.loss);

    bool all_finite = true;
    if (forward.parameters.size() != pairs_.size()) {
        throw std::logic_error("trainable model parameter count changed during training");
    }
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
        const auto gradient = forward.parameters[i].grad();
        auto& destination = accumulated_gradients_[i];
        if (gradient.shape() != destination.shape()) {
            throw std::logic_error("parameter gradient shape does not match the parameter");
        }
        auto accumulated = destination.mutable_data();
        const auto incoming = gradient.data();
        for (std::size_t j = 0; j < accumulated.size(); ++j) {
            accumulated[j] += incoming[j];
            if (!std::isfinite(accumulated[j])) all_finite = false;
        }
    }
    if (!all_finite) {
        clear_gradients();
        pending_loss_sum_ = 0.0;
        pending_ = 0;
        ++skipped_steps_;
        report.skipped_nonfinite = true;
        return report;
    }

    pending_loss_sum_ += loss;
    ++pending_;
    report.accumulated_loss = pending_loss_sum_ / static_cast<double>(pending_);
    if (pending_ == config_.gradient_accumulation) {
        const float inverse = 1.0F / static_cast<float>(pending_);
        for (auto& gradient : accumulated_gradients_) {
            auto values = gradient.mutable_data();
            for (auto& value : values) value *= inverse;
        }
        report.gradient_norm = training::clip_grad_norm(pairs_, config_.max_gradient_norm);
        const auto scheduled = static_cast<float>(schedule_.at(steps_));
        optimizer_.set_learning_rate(scheduled);
        report.learning_rate = scheduled;
        optimizer_.step(pairs_);
        clear_gradients();
        pending_loss_sum_ = 0.0;
        pending_ = 0;
        ++steps_;
        report.updated = true;
    }
    return report;
}

void Trainer::save(const std::string& path) const {
    if (pending_ != 0) {
        throw std::logic_error(
            "cannot checkpoint mid-gradient-accumulation; finish or discard the pending group first");
    }
    checkpoint::Checkpoint checkpoint;
    checkpoint.model_json = model_->config().to_json();
    checkpoint.step = steps_;
    checkpoint.data_position = microbatches_;
    checkpoint.seed = config_.seed;
    checkpoint.tokens_seen = tokens_seen_;
    checkpoint.skipped_steps = skipped_steps_;
    checkpoint.tokenizer = tokenizer_;
    const auto& parameters = model_->parameters();
    checkpoint.parameters.reserve(parameters.size());
    for (const auto& parameter : parameters) {
        checkpoint.parameters.push_back(checkpoint::TensorRecord{parameter->name, parameter->value});
    }
    auto snapshot = optimizer_.snapshot(pairs_);
    checkpoint.optimizer_step = snapshot.step;
    if (snapshot.first_moment.empty()) {
        // The checkpoint schema always carries a complete moment set, even before the
        // first optimizer step.
        for (const auto& parameter : parameters) {
            const auto count = parameter->value.numel();
            snapshot.first_moment.emplace_back(count, 0.0F);
            snapshot.second_moment.emplace_back(count, 0.0F);
        }
    }
    checkpoint.optimizer_first_moment = std::move(snapshot.first_moment);
    checkpoint.optimizer_second_moment = std::move(snapshot.second_moment);
    checkpoint::save(path, checkpoint);
}

void Trainer::load(const std::string& path) {
    const auto checkpoint = checkpoint::load(path);
    if (checkpoint.model_json != model_->config().to_json()) {
        throw std::invalid_argument("checkpoint model configuration does not match this model");
    }
    const auto& parameters = model_->parameters();
    if (checkpoint.parameters.size() != parameters.size()) {
        throw std::invalid_argument("checkpoint parameter count does not match this model");
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const auto& record = checkpoint.parameters[i];
        if (record.name != parameters[i]->name) {
            throw std::invalid_argument("checkpoint parameter order does not match this model: " +
                                        record.name);
        }
        if (record.tensor.shape() != parameters[i]->value.shape()) {
            throw std::invalid_argument("checkpoint parameter shape mismatch: " + record.name);
        }
        const auto source = record.tensor.data();
        auto destination = parameters[i]->value.mutable_data();
        std::copy(source.begin(), source.end(), destination.begin());
    }
    training::AdamWSnapshot snapshot;
    snapshot.step = checkpoint.optimizer_step;
    snapshot.first_moment = checkpoint.optimizer_first_moment;
    snapshot.second_moment = checkpoint.optimizer_second_moment;
    optimizer_.restore(pairs_, snapshot);
    steps_ = checkpoint.step;
    microbatches_ = checkpoint.data_position;
    tokens_seen_ = checkpoint.tokens_seen;
    skipped_steps_ = checkpoint.skipped_steps;
    tokenizer_ = checkpoint.tokenizer;
    pending_ = 0;
    pending_loss_sum_ = 0.0;
    clear_gradients();
}

} // namespace chimera::train
