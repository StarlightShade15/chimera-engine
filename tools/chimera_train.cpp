#include "chimera/data/bpe.hpp"
#include "chimera/data/synthetic.hpp"
#include "chimera/data/text.hpp"
#include "chimera/data/dataset.hpp"
#include "chimera/train/schedule.hpp"
#include "chimera/train/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string model_path = "configs/chimera-1m.json";
    std::string checkpoint_path;
    std::string data_path;
    std::vector<chimera::data::TokenDataset::Source> shards;
    bool chat_mask = false;
    bool checkpoint_layers = false;
    std::string tokenizer_path;
    bool resume = false;
    bool save_checkpoint = false;
    std::size_t steps = 200;
    std::size_t batch = 2;
    std::size_t sequence = 32;
    std::size_t accumulation = 4;
    std::size_t log_interval = 10;
    std::size_t alphabet = 32;
    std::size_t checkpoint_every = 0;
    std::size_t parameter_budget_mb = 512;
    bool dry_run = false;
    float learning_rate = 3.0e-3F;
    chimera::train::ScheduleType schedule = chimera::train::ScheduleType::Constant;
    double minimum_learning_rate = 0.0;
    std::size_t warmup_steps = 0;
    std::size_t schedule_origin = 0;
    float weight_decay = 0.01F;
    double max_gradient_norm = 1.0;
    std::uint64_t seed = 1234;
};

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message +
        "\nusage: chimera_train [--model path] [--steps N] [--batch N] [--sequence N]"
        "\n                     [--accum N] [--lr F] [--lr-schedule constant|linear|cosine]"
        "\n                     [--lr-min F] [--warmup N] [--schedule-origin N]"
        "\n                     [--weight-decay F] [--clip F]"
        "\n                     [--alphabet N] [--seed N] [--log-interval N]"
        "\n                     [--data path | --shard path [--shard-weight F] ...] [--checkpoint-layers]"
        "\n                     [--tokenizer path] [--loss-mask chat] [--checkpoint path]"
        "\n                     [--checkpoint-every N] [--parameter-budget-mb N]"
        "\n                     [--dry-run] [--save] [--resume]");
}

chimera::train::ScheduleType parse_schedule(const std::string& text) {
    if (text == "constant") return chimera::train::ScheduleType::Constant;
    if (text == "linear") return chimera::train::ScheduleType::Linear;
    if (text == "cosine") return chimera::train::ScheduleType::Cosine;
    usage_error("--lr-schedule must be constant, linear or cosine");
}

const char* schedule_name(chimera::train::ScheduleType type) {
    switch (type) {
        case chimera::train::ScheduleType::Linear: return "linear";
        case chimera::train::ScheduleType::Cosine: return "cosine";
        default: return "constant";
    }
}

std::size_t parse_size(const std::string& text, const char* flag) {
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0) usage_error(std::string(flag) + " must be a positive integer");
    return static_cast<std::size_t>(value);
}

std::size_t parse_nonnegative(const std::string& text, const char* flag) {
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size()) usage_error(std::string(flag) + " must be a non-negative integer");
    return static_cast<std::size_t>(value);
}

double parse_double(const std::string& text, const char* flag) {
    std::size_t consumed = 0;
    const auto value = std::stod(text, &consumed);
    if (consumed != text.size()) usage_error(std::string(flag) + " must be a number");
    return value;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        const auto next = [&]() -> std::string {
            if (index + 1 >= argc) usage_error("missing value for " + flag);
            return argv[++index];
        };
        if (flag == "--model") options.model_path = next();
        else if (flag == "--steps") options.steps = parse_size(next(), "--steps");
        else if (flag == "--batch") options.batch = parse_size(next(), "--batch");
        else if (flag == "--sequence") options.sequence = parse_size(next(), "--sequence");
        else if (flag == "--accum") options.accumulation = parse_size(next(), "--accum");
        else if (flag == "--log-interval") options.log_interval = parse_size(next(), "--log-interval");
        else if (flag == "--alphabet") options.alphabet = parse_size(next(), "--alphabet");
        else if (flag == "--checkpoint-every") options.checkpoint_every = parse_size(next(), "--checkpoint-every");
        else if (flag == "--parameter-budget-mb") options.parameter_budget_mb = parse_size(next(), "--parameter-budget-mb");
        else if (flag == "--dry-run") options.dry_run = true;
        else if (flag == "--lr") options.learning_rate = static_cast<float>(parse_double(next(), "--lr"));
        else if (flag == "--lr-schedule") options.schedule = parse_schedule(next());
        else if (flag == "--lr-min") options.minimum_learning_rate = parse_double(next(), "--lr-min");
        else if (flag == "--warmup") options.warmup_steps = parse_size(next(), "--warmup");
        else if (flag == "--schedule-origin") options.schedule_origin = parse_nonnegative(next(), "--schedule-origin");
        else if (flag == "--weight-decay") options.weight_decay = static_cast<float>(parse_double(next(), "--weight-decay"));
        else if (flag == "--clip") options.max_gradient_norm = parse_double(next(), "--clip");
        else if (flag == "--seed") options.seed = std::stoull(next());
        else if (flag == "--checkpoint") { options.checkpoint_path = next(); options.save_checkpoint = true; }
        else if (flag == "--shard") options.shards.push_back({next(), 1.0});
        else if (flag == "--shard-weight") {
            if (options.shards.empty()) usage_error("specify --shard first");
            options.shards.back().weight = parse_double(next(), "--shard-weight");
        }
        else if (flag == "--checkpoint-layers") options.checkpoint_layers = true;
        else if (flag == "--data") options.data_path = next();
        else if (flag == "--loss-mask") {
            const auto mode = next();
            if (mode != "chat") usage_error("--loss-mask accepts only 'chat'");
            options.chat_mask = true;
        }
        else if (flag == "--tokenizer") options.tokenizer_path = next();
        else if (flag == "--resume") options.resume = true;
        else if (flag == "--save") options.save_checkpoint = true;
        else usage_error("unknown flag: " + flag);
    }
    if (options.checkpoint_every != 0 && options.checkpoint_path.empty()) {
        usage_error("--checkpoint-every requires --checkpoint");
    }
    if (!options.shards.empty() && !options.data_path.empty()) usage_error("choose --data or --shard");
    if (options.chat_mask && options.data_path.empty()) {
        usage_error("--loss-mask chat requires --data; shards and synthetic data carry no chat turns");
    }
    if (options.schedule_origin > options.steps) {
        usage_error("--schedule-origin must not exceed --steps");
    }
    return options;
}

std::string read_text_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// Prints the exact ledger the model constructor checks against, so a configuration can
// be validated on a machine that cannot hold its FP32 weights.
void print_parameter_ledger(const chimera::model::ChimeraConfig& config) {
    const auto groups = chimera::model::parameter_breakdown(config);
    std::uint64_t total = 0;
    std::size_t deltanet = 0;
    std::size_t attention = 0;
    for (const auto layer : config.layer_pattern) {
        if (layer == chimera::model::LayerType::DeltaNet) ++deltanet;
        else ++attention;
    }
    std::cout << "Chimera parameter ledger (FP32)\n";
    for (const auto& group : groups) {
        total += group.parameters;
        std::cout << "  " << std::left << std::setw(24) << group.name << std::right
                  << std::setw(14) << group.parameters << '\n';
    }
    std::cout << "  " << std::left << std::setw(24) << "total" << std::right
              << std::setw(14) << total << '\n'
              << "  layers                   " << std::setw(14)
              << (std::to_string(deltanet) + " DeltaNet + " + std::to_string(attention) + " GQA") << '\n'
              << "  context / target         " << std::setw(14)
              << (std::to_string(config.context_length) + " / " +
                  std::to_string(config.target_context_length)) << '\n'
              << std::fixed << std::setprecision(2)
              << "  parameter storage        " << std::setw(14)
              << (static_cast<double>(total) * sizeof(float) / (1024.0 * 1024.0 * 1024.0))
              << " GiB\n"
              << "  params+grads+AdamW (4x)  " << std::setw(14)
              << (static_cast<double>(total) * sizeof(float) * 4.0 / (1024.0 * 1024.0 * 1024.0))
              << " GiB (activations excluded)\n";
}

} // namespace

int main(int argc, char** argv) {
    // Redirected stdout is block-buffered, so a run piped to a log file shows nothing
    // until the process exits (or loses everything if it is interrupted). Progress lines
    // are worth far more than the cost of an unbuffered stream here.
    std::cout << std::unitbuf;
    try {
        const auto options = parse(argc, argv);
        const auto config = chimera::model::ChimeraConfig::from_json(
            read_text_file(options.model_path));

        if (options.dry_run) {
            std::cout << "Chimera configuration check (no weights allocated)\n"
                      << "  model configuration : " << options.model_path << '\n';
            print_parameter_ledger(config);
            return 0;
        }

        const auto budget_bytes = static_cast<std::uint64_t>(options.parameter_budget_mb) *
                                  1024ULL * 1024ULL;
        chimera::train::TrainableChimera model(config, options.seed, budget_bytes);
        chimera::train::TrainingConfig training;
        training.learning_rate = options.learning_rate;
        training.schedule = options.schedule;
        training.minimum_learning_rate = options.minimum_learning_rate;
        training.warmup_steps = options.warmup_steps;
        // Decay is anchored to --steps. `--schedule-origin` moves local step 0 to the
        // resume step, so a fine-tune decays over [origin, steps) instead of spending the
        // whole run at the floor of a schedule that started at step 0.
        training.total_steps = options.steps - options.schedule_origin;
        training.schedule_origin = options.schedule_origin;
        training.weight_decay = options.weight_decay;
        training.max_gradient_norm = options.max_gradient_norm;
        training.gradient_accumulation = options.accumulation;
        training.seed = options.seed;
        training.checkpoint_layers = options.checkpoint_layers;
        chimera::train::Trainer trainer(model, training);

        std::cout << "Chimera training (CPU FP32, autograd)\n"
                  << "  model configuration : " << options.model_path << '\n'
                  << "  parameters          : " << model.count_parameters() << '\n'
                  << "  parameter bytes     : " << model.parameter_bytes() << '\n'
                  << "  layers              : " << config.layer_pattern.size() << '\n'
                  << "  batch x sequence    : " << options.batch << " x " << options.sequence << '\n'
                  << "  gradient accum      : " << options.accumulation << '\n'
                  << "  tokens per step     : " << options.batch * options.sequence * options.accumulation << '\n'
                  << "  model vocabulary    : " << config.vocab_size << '\n'
                  << "  learning rate       : " << options.learning_rate << " peak, "
                  << schedule_name(options.schedule)
                  << " over " << (options.steps - options.schedule_origin) << " steps";
        if (options.minimum_learning_rate > 0.0) {
            std::cout << ", floor " << options.minimum_learning_rate;
        }
        if (options.warmup_steps > 0) std::cout << ", warmup " << options.warmup_steps;
        if (options.schedule_origin > 0) {
            std::cout << ", schedule origin " << options.schedule_origin;
        }
        std::cout << '\n';

        bool resumed = false;
        if (options.resume) {
            if (options.checkpoint_path.empty()) usage_error("--resume requires --checkpoint");
            if (std::filesystem::exists(options.checkpoint_path)) {
                trainer.load(options.checkpoint_path);
                resumed = true;
                std::cout << "  resumed from        : " << options.checkpoint_path
                          << " at step " << trainer.steps() << '\n';
            } else {
                std::cout << "  resume skipped      : " << options.checkpoint_path
                          << " does not exist yet\n";
            }
        }

        // The checkpoint is the authority on which tokenizer produced the data: a resumed
        // run adopts it, and an explicit --tokenizer must agree with it exactly.
        std::string tokenizer_blob;
        if (!options.tokenizer_path.empty()) tokenizer_blob = read_text_file(options.tokenizer_path);
        if (resumed) {
            if (!tokenizer_blob.empty() && tokenizer_blob != trainer.tokenizer()) {
                throw std::invalid_argument(
                    "the checkpoint was trained with a different tokenizer than --tokenizer");
            }
            tokenizer_blob = trainer.tokenizer();
        }
        std::unique_ptr<chimera::data::LearnedTokenizer> tokenizer;
        if (!tokenizer_blob.empty()) {
            tokenizer = chimera::data::LearnedTokenizer::from_blob(tokenizer_blob);
            if (tokenizer->vocabulary_size() > config.vocab_size) {
                throw std::invalid_argument(
                    "the tokenizer vocabulary is larger than the model vocabulary");
            }
            trainer.set_tokenizer(tokenizer_blob);
            std::cout << "  tokenizer           : " << tokenizer->name() << ", " << tokenizer->vocabulary_size()
                      << " tokens\n";
        } else if (options.shards.empty()) {
            if (config.vocab_size < chimera::data::ByteTokenizer::vocabulary_size) {
                throw std::invalid_argument(
                    "byte-level training needs a model vocabulary of at least 256");
            }
            std::cout << "  tokenizer           : raw bytes (256 ids, no trained vocabulary)\n";
        }
        if (tokenizer && options.data_path.empty() && options.shards.empty()) {
            throw std::invalid_argument("--tokenizer requires --data: synthetic data is not text");
        }

        if (trainer.steps() >= options.steps) {
            std::cout << "nothing to do: the checkpoint is already at step " << trainer.steps()
                      << " (requested " << options.steps << ")\n";
            return 0;
        }

        chimera::data::SyntheticConfig corpus_config;
        corpus_config.vocabulary = config.vocab_size;
        corpus_config.alphabet = std::min(options.alphabet, config.vocab_size);
        corpus_config.seed = options.seed;
        const chimera::data::SyntheticCorpus corpus(corpus_config);
        std::optional<chimera::data::TokenDataset> dataset;
        if (!options.shards.empty()) {
            dataset.emplace(chimera::data::TokenDataset::Config{
                options.shards, options.sequence, options.batch, 0.0, true, options.seed});
            if (dataset->vocabulary() > config.vocab_size) usage_error("shard vocabulary exceeds model");
        }
        std::optional<chimera::data::TextCorpus> text_corpus;
        if (!options.data_path.empty()) {
            if (options.chat_mask) {
                if (tokenizer) {
                    text_corpus.emplace(chimera::data::TextCorpus::from_chat_file(
                        options.data_path, *tokenizer));
                } else {
                    text_corpus.emplace(chimera::data::TextCorpus::from_chat_file(
                        options.data_path));
                }
            } else if (tokenizer) {
                text_corpus.emplace(
                    chimera::data::TextCorpus::from_file(options.data_path, *tokenizer));
            } else {
                text_corpus.emplace(chimera::data::TextCorpus::from_file(options.data_path));
            }
            std::cout << "  text corpus tokens  : " << text_corpus->size() << '\n';
            if (!text_corpus->loss_mask().empty()) {
                std::size_t supervised = 0;
                for (const auto value : text_corpus->loss_mask()) supervised += value != 0 ? 1 : 0;
                std::cout << "  loss mask           : " << supervised << " of "
                          << text_corpus->loss_mask().size()
                          << " tokens supervised (User turns ignored)\n";
            }
        } else {
            std::cout << "  data                : synthetic modular-arithmetic stream"
                         " (smoke test, not real text)\n";
        }
        chimera::data::BatchCursor cursor;
        cursor.example = static_cast<std::size_t>(trainer.microbatches()) * options.batch;
        const auto next_batch = [&]() {
            if (dataset) {
                std::uint64_t position = cursor.example;
                auto batch = dataset->next_batch(position);
                cursor.example = position;
                return batch;
            }
            if (text_corpus) {
                return chimera::data::next_batch(*text_corpus, cursor, options.batch,
                                                 options.sequence);
            }
            return chimera::data::next_batch(corpus, cursor, options.batch, options.sequence);
        };

        std::cout << std::fixed << std::setprecision(6);
        const auto started = Clock::now();
        const auto first_step = trainer.steps();
        const auto first_tokens = trainer.tokens_seen();
        double latest_loss = 0.0;
        double latest_norm = 0.0;
        std::size_t consecutive_skipped_groups = 0;
        while (trainer.steps() < options.steps) {
            chimera::train::StepReport report;
            bool discarded_group = false;
            for (std::size_t micro = 0; micro < options.accumulation; ++micro) {
                auto batch = next_batch();
                report = trainer.accumulate(batch);
                if (report.skipped_nonfinite) {
                    discarded_group = true;
                    break;
                }
            }
            if (discarded_group) {
                ++consecutive_skipped_groups;
                std::cout << "skipped non-finite microbatch; accumulation group discarded"
                          << " (consecutive skips=" << consecutive_skipped_groups << ")\n";
                if (consecutive_skipped_groups >= 100) {
                    throw std::runtime_error("aborting after 100 consecutive non-finite training groups");
                }
                continue;
            }
            consecutive_skipped_groups = 0;
            if (!report.updated) {
                throw std::logic_error("training accumulation ended without an optimizer update");
            }
            latest_loss = report.accumulated_loss;
            latest_norm = report.gradient_norm;
            const auto completed = trainer.steps();
            if (completed == first_step + 1 || completed % options.log_interval == 0 ||
                completed == options.steps) {
                const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
                const auto processed_tokens = static_cast<double>(trainer.tokens_seen() - first_tokens);
                std::cout << "step " << std::setw(6) << completed
                          << "  loss " << std::setw(12) << report.accumulated_loss
                          << "  grad_norm " << std::setw(10) << report.gradient_norm
                          << "  lr " << std::setw(10) << report.learning_rate
                          << "  tokens/s " << std::setw(10)
                          << (elapsed > 0.0 ? processed_tokens / elapsed : 0.0)
                          << '\n';
            }
            if (options.checkpoint_every != 0 && completed % options.checkpoint_every == 0 &&
                completed != options.steps) {
                trainer.save(options.checkpoint_path);
                std::cout << "checkpoint written: " << options.checkpoint_path
                          << " (step " << completed << ")\n";
            }
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        const auto tokens = static_cast<double>(trainer.tokens_seen() - first_tokens);
        std::cout << "finished: steps=" << trainer.steps()
                  << " microbatches=" << trainer.microbatches()
                  << " tokens=" << trainer.tokens_seen()
                  << " last_loss=" << latest_loss
                  << " last_grad_norm=" << latest_norm
                  << " skipped_nonfinite=" << trainer.skipped_steps()
                  << '\n'
                  << "elapsed=" << elapsed << " s, throughput="
                  << (elapsed > 0.0 ? tokens / elapsed : 0.0) << " tokens/s\n";
        if (resumed) std::cout << "resumed run: parameter and optimizer state were restored\n";

        if (options.save_checkpoint && !options.checkpoint_path.empty()) {
            trainer.save(options.checkpoint_path);
            std::cout << "checkpoint written: " << options.checkpoint_path << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "training error: " << error.what() << '\n';
        return 1;
    }
}
