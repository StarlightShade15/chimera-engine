#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <unistd.h>
#endif

#include "chimera/checkpoint/checkpoint.hpp"
#include "chimera/data/text.hpp"
#include "chimera/model/config.hpp"
#include "chimera/train/cuda_trainer.hpp"
#include "chimera/train/trainable_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
using chimera::train::Batch;

struct Options {
    std::string model_path = "configs/chimera-6m.json";
    std::string data_path;
    std::string tokenizer_path;
    std::string checkpoint_path;
    std::size_t batch = 2;
    std::size_t sequence = 32;
    std::size_t steps = 50;
    std::size_t checkpoint_every = 0;
    std::size_t report_every = 0;
    std::size_t arena_mb = 1024;
    float learning_rate = 3.0e-4F;
    float weight_decay = 0.0F;
    float clip = 1.0F;
    std::uint64_t seed = 1;
    bool resume = false;
    bool save = false;
    bool check = false;
    bool profile = false;
};

bool process_alive(long pid) {
#if defined(_WIN32)
    if (pid <= 0) return false;
    HANDLE handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (handle == nullptr) return false;
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(handle, &code) != 0 && code == STILL_ACTIVE;
    CloseHandle(handle);
    return alive;
#else
    if (pid <= 0) return false;
    return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

long current_pid() {
#if defined(_WIN32)
    return static_cast<long>(GetCurrentProcessId());
#else
    return static_cast<long>(::getpid());
#endif
}

// One trainer per checkpoint file. Two processes writing the same checkpoint is how a run
// silently loses steps: each resumes from whatever the other last wrote, so a lower step
// count can replace a higher one, and the loss curve jumps backwards. The lock turns that
// into a startup error naming the pid to stop.
class CheckpointLock {
public:
    explicit CheckpointLock(const std::string& checkpoint_path) {
        if (checkpoint_path.empty()) return;
        path_ = checkpoint_path + ".lock";
        std::ifstream existing(path_);
        if (existing) {
            long pid = 0;
            existing >> pid;
            existing.close();
            if (pid > 0 && process_alive(pid)) {
                throw std::runtime_error(
                    "another trainer (pid " + std::to_string(pid) + ") already owns " +
                    checkpoint_path + "; stop it with `kill -INT " + std::to_string(pid) +
                    "` before starting a second one");
            }
            // The pid is gone, so the file is a leftover from a killed run.
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
        }
        std::ofstream lock(path_, std::ios::trunc);
        if (!lock) throw std::runtime_error("cannot create lock file: " + path_);
        lock << current_pid() << '\n';
        if (!lock) throw std::runtime_error("cannot write lock file: " + path_);
        held_ = true;
    }

    ~CheckpointLock() {
        if (!held_) return;
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    CheckpointLock(const CheckpointLock&) = delete;
    CheckpointLock& operator=(const CheckpointLock&) = delete;

private:
    std::string path_;
    bool held_ = false;
};

void usage() {
    std::cout
        << "usage: chimera_gpu_train --data path [options]\n"
        << "\n"
        << "  --model path          model configuration JSON (default configs/chimera-6m.json)\n"
        << "  --data path           text corpus to train on (required)\n"
        << "  --tokenizer path      BPE tokenizer blob; omit to train on raw bytes\n"
        << "  --batch N             rows per step (default 2)\n"
        << "  --sequence N          tokens per row (default 32)\n"
        << "  --steps N             stop at this total optimizer step (default 50)\n"
        << "  --lr F                AdamW learning rate (default 3e-4)\n"
        << "  --weight-decay F      AdamW weight decay (default 0)\n"
        << "  --clip F              global gradient norm clip (default 1.0)\n"
        << "  --seed N              model initialisation seed (default 1)\n"
        << "  --checkpoint path     checkpoint file to write and resume from\n"
        << "  --checkpoint-every N  save every N steps\n"
        << "  --report-every N      print a progress line every N steps (default 10)\n"
        << "  --resume              continue from --checkpoint\n"
        << "  --save                write --checkpoint at the end\n"
        << "  --check               diff one step against the CPU autograd tape and exit\n"
        << "  --profile             per-section device timings (synchronises each boundary)\n"
        << "  --arena-mb N          device scratch for activations, MiB (default 1024)\n";
}

std::string read_text_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open " + path);
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

Options parse(int argc, char** argv) {
    Options options;
    bool model_set = false;
    const auto next = [&](int& index) -> std::string {
        if (index + 1 >= argc) throw std::invalid_argument("missing value after " + std::string(argv[index]));
        return argv[++index];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--model") {
            options.model_path = next(i);
            model_set = true;
        } else if (flag == "--data") {
            options.data_path = next(i);
        } else if (flag == "--tokenizer") {
            options.tokenizer_path = next(i);
        } else if (flag == "--checkpoint") {
            options.checkpoint_path = next(i);
        } else if (flag == "--batch") {
            options.batch = std::stoull(next(i));
        } else if (flag == "--sequence") {
            options.sequence = std::stoull(next(i));
        } else if (flag == "--steps") {
            options.steps = std::stoull(next(i));
        } else if (flag == "--checkpoint-every") {
            options.checkpoint_every = std::stoull(next(i));
        } else if (flag == "--report-every") {
            options.report_every = std::stoull(next(i));
        } else if (flag == "--arena-mb") {
            options.arena_mb = std::stoull(next(i));
        } else if (flag == "--lr") {
            options.learning_rate = std::stof(next(i));
        } else if (flag == "--weight-decay") {
            options.weight_decay = std::stof(next(i));
        } else if (flag == "--clip") {
            options.clip = std::stof(next(i));
        } else if (flag == "--seed") {
            options.seed = std::stoull(next(i));
        } else if (flag == "--resume") {
            options.resume = true;
        } else if (flag == "--save") {
            options.save = true;
        } else if (flag == "--check") {
            options.check = true;
        } else if (flag == "--profile") {
            options.profile = true;
        } else if (flag == "--help" || flag == "-h") {
            usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown flag: " + flag);
        }
    }
    if (options.data_path.empty()) throw std::invalid_argument("--data is required");
    if (options.batch == 0 || options.sequence == 0) {
        throw std::invalid_argument("--batch and --sequence must be positive");
    }
    if (options.arena_mb == 0) throw std::invalid_argument("--arena-mb must be positive");
    if (options.resume && options.checkpoint_path.empty()) {
        throw std::invalid_argument("--resume requires --checkpoint");
    }
    (void)model_set;
    return options;
}

// Lays a padded batch out the way the device path expects: row-major
// batch * sequence, padding rows carrying id 0 and target -1. The per-row length is
// carried separately so the device path never reads padding.
void flatten(const Batch& batch, std::size_t sequence, std::vector<std::uint32_t>& ids,
             std::vector<std::int64_t>& targets, std::vector<int>& lengths) {
    ids.assign(batch.inputs.size() * sequence, 0);
    targets.assign(batch.inputs.size() * sequence, -1);
    lengths.assign(batch.inputs.size(), 0);
    for (std::size_t b = 0; b < batch.inputs.size(); ++b) {
        if (batch.inputs[b].size() > sequence) {
            throw std::invalid_argument("a data row is longer than --sequence");
        }
        if (batch.inputs[b].size() != batch.targets[b].size()) {
            throw std::invalid_argument("a data row has mismatched inputs and targets");
        }
        lengths[b] = static_cast<int>(batch.inputs[b].size());
        for (std::size_t pos = 0; pos < batch.inputs[b].size(); ++pos) {
            ids[b * sequence + pos] = batch.inputs[b][pos];
            targets[b * sequence + pos] = batch.targets[b][pos];
        }
    }
}

int run_check(const Options& options, chimera::model::ChimeraConfig config,
              chimera::train::CudaTrainer& gpu) {
    // One batch, identical weights on both sides, one forward and backward each.
    std::string tokenizer_blob;
    if (!options.tokenizer_path.empty()) tokenizer_blob = read_text_file(options.tokenizer_path);
    std::optional<chimera::data::BpeTokenizer> tokenizer;
    if (!tokenizer_blob.empty()) {
        tokenizer.emplace(chimera::data::BpeTokenizer::from_blob(tokenizer_blob));
        if (tokenizer->vocabulary_size() > config.vocab_size) {
            throw std::invalid_argument("the tokenizer vocabulary is larger than the model vocabulary");
        }
    }
    std::optional<chimera::data::TextCorpus> corpus;
    if (tokenizer) {
        corpus.emplace(chimera::data::TextCorpus::from_file_cached(
            options.data_path, *tokenizer, 0, options.data_path + ".tokens"));
    } else {
        corpus.emplace(chimera::data::TextCorpus::from_file(options.data_path));
    }
    chimera::data::BatchCursor cursor;
    const auto batch = chimera::data::next_batch(*corpus, cursor, options.batch, options.sequence);
    std::vector<std::uint32_t> ids;
    std::vector<std::int64_t> targets;
    std::vector<int> lengths;
    flatten(batch, options.sequence, ids, targets, lengths);

    chimera::train::TrainableChimera host(config, options.seed,
                                          8ull * 1024ull * 1024ull * 1024ull);
    std::vector<chimera::checkpoint::TensorRecord> records;
    records.reserve(host.parameters().size());
    for (const auto& parameter : host.parameters()) {
        records.push_back({parameter->name, parameter->value});
    }
    gpu.load_parameters(records);

    chimera::autograd::Tape tape;
    const auto forward = host.forward(tape, batch.inputs, batch.targets);
    tape.backward(forward.loss);
    const double cpu_loss = forward.loss.data().data()[0];

    double gpu_loss = 0.0;
    const auto gpu_gradients = gpu.gradients_for(ids, targets, -1, &gpu_loss, lengths);

    if (forward.parameters.size() != gpu_gradients.size()) {
        std::cerr << "check: parameter count differs (cpu " << forward.parameters.size()
                  << ", gpu " << gpu_gradients.size() << ")\n";
        return 3;
    }

    struct Entry {
        std::string name;
        double max_abs = 0.0;
        double max_rel = 0.0;
        double cpu_scale = 0.0;
    };
    std::vector<Entry> entries;
    entries.reserve(forward.parameters.size());
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    std::string worst_name;
    for (std::size_t i = 0; i < forward.parameters.size(); ++i) {
        const auto gradient = forward.parameters[i].grad();
        const auto cpu = gradient.data();
        const auto& device = gpu_gradients[i];
        if (cpu.size() != device.size()) {
            std::cerr << "check: gradient size differs for " << host.parameters()[i]->name << '\n';
            return 3;
        }
        Entry entry;
        entry.name = host.parameters()[i]->name;
        double scale = 0.0;
        for (std::size_t j = 0; j < cpu.size(); ++j) {
            const double difference = std::abs(static_cast<double>(cpu[j]) - device[j]);
            entry.max_abs = std::max(entry.max_abs, difference);
            scale = std::max(scale, std::abs(static_cast<double>(cpu[j])));
        }
        entry.cpu_scale = scale;
        entry.max_rel = entry.max_abs / std::max(scale, 1.0e-12);
        if (entry.max_abs > worst_abs) {
            worst_abs = entry.max_abs;
            worst_name = entry.name;
        }
        worst_rel = std::max(worst_rel, entry.max_rel);
        entries.push_back(std::move(entry));
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.max_rel > b.max_rel; });

    const double loss_difference = std::abs(cpu_loss - gpu_loss);
    const double loss_relative = loss_difference / std::max(std::abs(cpu_loss), 1.0e-12);

    std::cout << std::fixed << std::setprecision(8);
    std::cout << "CPU vs GPU step comparison\n";
    std::cout << "  device              : " << chimera::train::CudaTrainer::device_name() << '\n';
    std::cout << "  parameters          : " << forward.parameters.size() << '\n';
    std::cout << "  cpu loss            : " << cpu_loss << '\n';
    std::cout << "  gpu loss            : " << gpu_loss << '\n';
    std::cout << "  loss relative error : " << loss_relative << '\n';
    std::cout << "  worst gradient      : " << worst_name << '\n';
    std::cout << "  max abs difference  : " << worst_abs << '\n';
    std::cout << "  max relative error  : " << worst_rel << '\n';
    std::cout << "  worst tensors\n";
    for (std::size_t i = 0; i < std::min<std::size_t>(entries.size(), 12); ++i) {
        std::cout << "    " << std::left << std::setw(34) << entries[i].name << std::right
                  << " rel " << std::setw(12) << entries[i].max_rel << " abs "
                  << std::setw(12) << entries[i].max_abs << " scale "
                  << std::setw(12) << entries[i].cpu_scale << '\n';
    }

    // FP32 on both sides, but different summation orders, so exact equality is not the
    // bar. A one-off algebra error shows up orders of magnitude above this.
    const double relative_limit = 2.0e-3;
    const double absolute_floor = 1.0e-4;
    const bool pass = loss_relative <= relative_limit &&
                      (worst_rel <= relative_limit || worst_abs <= absolute_floor);
    std::cout << "  verdict             : " << (pass ? "PASS" : "FAIL") << '\n';
    return pass ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const auto config =
            chimera::model::ChimeraConfig::from_json(read_text_file(options.model_path));

        chimera::train::CudaTrainConfig device_config;
        device_config.model = config;
        device_config.batch = options.batch;
        device_config.sequence = options.sequence;
        device_config.learning_rate = options.learning_rate;
        device_config.weight_decay = options.weight_decay;
        device_config.clip_grad_norm = options.clip;
        device_config.seed = options.seed;
        device_config.arena_bytes = options.arena_mb * 1024ull * 1024ull;
        device_config.profile_sections = options.profile;

        std::cout << "Chimera GPU trainer\n";
        std::cout << "  device              : " << chimera::train::CudaTrainer::device_name() << '\n';
        std::cout << "  device memory       : " << chimera::train::CudaTrainer::memory_summary()
                  << '\n';
        std::cout << "  model configuration : " << options.model_path << '\n';

        // Before the model is uploaded: a second trainer on the same card halves both runs
        // and they take turns overwriting each other's checkpoint. --check writes nothing,
        // so it is allowed alongside a training run.
        std::optional<CheckpointLock> checkpoint_lock;
        if (!options.check) checkpoint_lock.emplace(options.checkpoint_path);

        chimera::train::CudaTrainer gpu(device_config);
        std::cout << "  parameters          : " << gpu.parameter_count() << " (device resident)\n";
        std::cout << "  batch x sequence    : " << options.batch << " x " << options.sequence
                  << " = " << options.batch * options.sequence << " tokens/step\n";
        std::cout << "  arena               : " << options.arena_mb << " MiB\n";

        if (options.check) return run_check(options, config, gpu);

        // The checkpoint is the authority on the tokenizer and the resume position, so it
        // is read before the corpus is tokenized.
        std::optional<chimera::checkpoint::Checkpoint> resume_state;
        if (options.resume) {
            if (std::filesystem::exists(options.checkpoint_path)) {
                resume_state = chimera::checkpoint::load(options.checkpoint_path);
                if (resume_state->model_json != config.to_json()) {
                    throw std::invalid_argument(
                        "the checkpoint was written with a different model configuration");
                }
            } else {
                std::cout << "  resume skipped      : " << options.checkpoint_path
                          << " does not exist yet\n";
            }
        }

        std::string tokenizer_blob;
        if (!options.tokenizer_path.empty()) tokenizer_blob = read_text_file(options.tokenizer_path);
        if (tokenizer_blob.empty() && resume_state && !resume_state->tokenizer.empty()) {
            tokenizer_blob = resume_state->tokenizer;
            std::cout << "  tokenizer           : adopted from the checkpoint\n";
        }
        std::optional<chimera::data::BpeTokenizer> tokenizer;
        if (!tokenizer_blob.empty()) {
            tokenizer.emplace(chimera::data::BpeTokenizer::from_blob(tokenizer_blob));
            if (tokenizer->vocabulary_size() > config.vocab_size) {
                throw std::invalid_argument(
                    "the tokenizer vocabulary is larger than the model vocabulary");
            }
            std::cout << "  tokenizer           : BPE, " << tokenizer->vocabulary_size()
                      << " tokens (" << tokenizer->merge_count() << " merges)\n";
        } else {
            if (config.vocab_size < chimera::data::ByteTokenizer::vocabulary_size) {
                throw std::invalid_argument(
                    "byte-level training needs a model vocabulary of at least 256");
            }
            std::cout << "  tokenizer           : raw bytes (256 ids)\n";
        }

        std::optional<chimera::data::TextCorpus> corpus;
        if (tokenizer) {
            corpus.emplace(chimera::data::TextCorpus::from_file_cached(
                options.data_path, *tokenizer, 0, options.data_path + ".tokens"));
        } else {
            corpus.emplace(chimera::data::TextCorpus::from_file(options.data_path));
        }
        std::cout << "  corpus tokens       : " << corpus->size() << '\n';
        std::cout << "  examples            : " << corpus->examples(options.sequence) << '\n';

        chimera::data::BatchCursor cursor;
        std::uint64_t tokens_seen = 0;
        if (resume_state) {
            gpu.load_parameters(resume_state->parameters);
            gpu.restore_optimizer(resume_state->optimizer_step,
                                  resume_state->optimizer_first_moment,
                                  resume_state->optimizer_second_moment);
            cursor.example = resume_state->data_position;
            tokens_seen = resume_state->tokens_seen;
            std::cout << "  resumed             : step " << gpu.optimizer_step() << ", position "
                      << cursor.example << '\n';
        }

        bool refused_stale_write = false;
        const auto save = [&](std::uint64_t tokens_seen) {
            if (options.checkpoint_path.empty()) return;
            // A second trainer, or a leftover from one, can leave the file ahead of this run.
            // Replacing it would discard those steps, so refuse and keep training.
            if (std::filesystem::exists(options.checkpoint_path)) {
                std::uint64_t existing = 0;
                bool readable = true;
                try {
                    existing = chimera::checkpoint::stored_step(options.checkpoint_path);
                } catch (const std::exception&) {
                    readable = false;  // unreadable or foreign file: overwrite it
                }
                if (readable && existing > gpu.optimizer_step()) {
                    if (!refused_stale_write) {
                        std::cout << "  checkpoint refused  : " << options.checkpoint_path
                                  << " holds step " << existing
                                  << ", newer than this run's " << gpu.optimizer_step()
                                  << "; is another trainer running?\n";
                        refused_stale_write = true;
                    }
                    return;
                }
            }
            chimera::checkpoint::Checkpoint checkpoint;
            checkpoint.model_json = config.to_json();
            checkpoint.step = gpu.optimizer_step();
            checkpoint.data_position = cursor.example;
            checkpoint.seed = options.seed;
            checkpoint.tokens_seen = tokens_seen;
            checkpoint.skipped_steps = 0;
            checkpoint.tokenizer = tokenizer_blob;
            checkpoint.parameters = gpu.parameters();
            checkpoint.optimizer_step = gpu.optimizer_step();
            checkpoint.optimizer_first_moment = gpu.first_moments();
            checkpoint.optimizer_second_moment = gpu.second_moments();
            chimera::checkpoint::save(options.checkpoint_path, checkpoint);
            std::cout << "  checkpoint          : " << options.checkpoint_path << " at step "
                      << checkpoint.step << '\n';
        };

        std::cout << std::fixed << std::setprecision(6);
        const auto started = Clock::now();
        const auto first_step = gpu.optimizer_step();
        if (tokens_seen == 0) {
            tokens_seen =
                gpu.optimizer_step() * static_cast<std::uint64_t>(options.batch * options.sequence);
        }
        std::size_t skipped = 0;
        const std::size_t report_every =
            options.report_every != 0 ? options.report_every
                                      : (options.steps > 200 ? 10 : 1);

        while (gpu.optimizer_step() < options.steps) {
            const auto batch = chimera::data::next_batch(*corpus, cursor, options.batch,
                                                         options.sequence);
            std::vector<std::uint32_t> ids;
            std::vector<std::int64_t> targets;
            std::vector<int> lengths;
            flatten(batch, options.sequence, ids, targets, lengths);

            const auto stats = gpu.step(ids, targets, -1, lengths);
            std::size_t real_tokens = 0;
            for (const int length : lengths) real_tokens += static_cast<std::size_t>(length);
            tokens_seen += real_tokens;
            if (stats.skipped_nonfinite) {
                ++skipped;
                std::cout << "step " << (gpu.optimizer_step() + 1) << "  skipped (non-finite)"
                          << '\n';
                continue;
            }

            if (gpu.optimizer_step() % report_every == 0 ||
                gpu.optimizer_step() == options.steps) {
                const double total = stats.forward_seconds + stats.backward_seconds +
                                     stats.update_seconds;
                const double rate = total > 0.0 ? static_cast<double>(real_tokens) / total : 0.0;
                std::cout << "step " << std::setw(7) << gpu.optimizer_step() << "  loss "
                          << std::setw(12) << stats.loss << "  grad_norm " << std::setw(10)
                          << stats.gradient_norm << "  fwd " << std::setw(8)
                          << stats.forward_seconds << "s bwd " << std::setw(8)
                          << stats.backward_seconds << "s opt " << std::setw(7)
                          << stats.update_seconds << "s  " << std::setw(9) << rate
                          << " tok/s\n";
                if (options.profile) {
                    const auto& p = stats.profile;
                    std::cout << "          clear " << p.clear_gradients << " engram " << p.engram_and_embedding
                              << " dfwd " << p.deltanet_forward << " afwd " << p.attention_forward
                              << " head " << p.head << " | tail " << p.tail_backward
                              << " dbwd " << p.deltanet_backward << " abwd " << p.attention_backward
                              << " emb " << p.embedding_backward << " gnorm " << p.gradient_norm
                              << " adamw " << p.optimizer << '\n';
                }
            }

            if (options.checkpoint_every != 0 && gpu.optimizer_step() % options.checkpoint_every == 0) {
                save(tokens_seen);
            }
        }

        const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        const auto steps_run = gpu.optimizer_step() - first_step;
        std::cout << "finished " << steps_run << " steps in " << elapsed << "s ("
                  << (elapsed > 0.0 ? static_cast<double>(steps_run) / elapsed : 0.0)
                  << " steps/s), skipped " << skipped << '\n';
        if (options.save || !options.checkpoint_path.empty()) save(tokens_seen);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "chimera_gpu_train: " << error.what() << '\n';
        return 1;
    }
}
