#include "chimera/checkpoint/checkpoint.hpp"
#include "chimera/data/text.hpp"
#include "chimera/model/model.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#include <stdio.h>
#else
#include <unistd.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

bool is_terminal(std::FILE* stream) {
#if defined(_WIN32)
    return _isatty(_fileno(stream)) != 0;
#else
    return isatty(fileno(stream)) != 0;
#endif
}

struct Options {
    std::string model_path;
    std::string checkpoint_path;
    std::string tokenizer_path;
    std::string prompt;
    std::string eval_path;
    std::size_t eval_max = 12;
    std::size_t tokens = 64;
    double temperature = 0.8;
    std::size_t top_k = 20;
    std::uint64_t seed = 1234;
    std::size_t kv_capacity = 0;
    bool profile = false;
};

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message +
        "\nusage: chimera_generate --model path --checkpoint path [--prompt text]"
        "\n                        [--tokens N] [--temperature F] [--top-k N] [--seed N]"
        "\n                        [--kv-capacity N] [--prompt-file path] [--tokenizer path]"
        "\n                        [--eval tsv] [--eval-max N] [--profile]"
        "\n                       --eval scores exact match on 'question<TAB>answer' lines");
}

std::size_t parse_size(const std::string& text, const char* flag) {
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size()) usage_error(std::string(flag) + " must be an integer");
    return static_cast<std::size_t>(value);
}

double parse_double(const std::string& text, const char* flag) {
    std::size_t consumed = 0;
    const auto value = std::stod(text, &consumed);
    if (consumed != text.size()) usage_error(std::string(flag) + " must be a number");
    return value;
}

std::string read_text_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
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
        else if (flag == "--checkpoint") options.checkpoint_path = next();
        else if (flag == "--prompt") options.prompt = next();
        else if (flag == "--prompt-file") options.prompt = read_text_file(next());
        else if (flag == "--tokens") options.tokens = parse_size(next(), "--tokens");
        else if (flag == "--temperature") options.temperature = parse_double(next(), "--temperature");
        else if (flag == "--top-k") options.top_k = parse_size(next(), "--top-k");
        else if (flag == "--seed") options.seed = std::stoull(next());
        else if (flag == "--kv-capacity") options.kv_capacity = parse_size(next(), "--kv-capacity");
        else if (flag == "--tokenizer") options.tokenizer_path = next();
        else if (flag == "--eval") options.eval_path = next();
        else if (flag == "--eval-max") options.eval_max = parse_size(next(), "--eval-max");
        else if (flag == "--profile") options.profile = true;
        else usage_error("unknown flag: " + flag);
    }
    if (options.model_path.empty()) usage_error("--model is required");
    if (options.checkpoint_path.empty()) usage_error("--checkpoint is required");
    return options;
}

std::uint64_t next_random(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t value = state;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

float uniform_unit(std::uint64_t& state) {
    return static_cast<float>(next_random(state) >> 40) / 16777216.0F;
}

// Sampling is restricted to ids the active tokenizer can decode; the remaining rows of a
// larger model vocabulary are unreachable and never sampled. The top-k is a k-element
// min-heap over one pass of the logits: the previous partial_sort indexed the whole
// vocabulary, which allocated and sorted 4,096 entries for every token.
std::uint32_t sample_token(const std::vector<float>& logits, std::size_t vocabulary,
                           const Options& options, std::uint64_t& rng) {
    vocabulary = std::min(vocabulary, logits.size());
    if (vocabulary == 0) throw std::runtime_error("model logits are empty");
    if (!(options.temperature > 0.0)) {
        return static_cast<std::uint32_t>(
            std::max_element(logits.begin(), logits.begin() + static_cast<std::ptrdiff_t>(vocabulary)) -
            logits.begin());
    }
    const auto k = std::min<std::size_t>(std::max<std::size_t>(options.top_k, 1), vocabulary);
    thread_local std::vector<std::size_t> order;
    order.clear();
    order.reserve(k);
    const auto worse = [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; };
    for (std::size_t id = 0; id < vocabulary; ++id) {
        if (order.size() < k) {
            order.push_back(id);
            std::push_heap(order.begin(), order.end(), worse);
        } else if (logits[id] > logits[order.front()]) {
            std::pop_heap(order.begin(), order.end(), worse);
            order.back() = id;
            std::push_heap(order.begin(), order.end(), worse);
        }
    }
    std::sort(order.begin(), order.end(), worse);
    const float maximum = logits[order[0]];
    thread_local std::vector<double> probabilities;
    probabilities.assign(k, 0.0);
    double total = 0.0;
    const double inverse_temperature = 1.0 / options.temperature;
    for (std::size_t i = 0; i < k; ++i) {
        probabilities[i] = std::exp((static_cast<double>(logits[order[i]]) - maximum) *
                                    inverse_temperature);
        total += probabilities[i];
    }
    double target = static_cast<double>(uniform_unit(rng)) * total;
    for (std::size_t i = 0; i < k; ++i) {
        target -= probabilities[i];
        if (target <= 0.0) return static_cast<std::uint32_t>(order[i]);
    }
    return static_cast<std::uint32_t>(order[k - 1]);
}

void load_parameters(chimera::model::ChimeraModel& model,
                     const chimera::checkpoint::Checkpoint& checkpoint) {
    std::size_t loaded = 0;
    for (const auto& record : checkpoint.parameters) {
        const auto parameter = model.find_parameter(record.name);
        if (!parameter) {
            throw std::runtime_error("checkpoint tensor is not a model parameter: " + record.name);
        }
        if (parameter->value.numel() != record.tensor.numel()) {
            throw std::runtime_error("checkpoint tensor size mismatch for " + record.name);
        }
        auto destination = parameter->value.mutable_data();
        const auto source = record.tensor.data();
        std::copy(source.begin(), source.end(), destination.begin());
        ++loaded;
    }
    if (loaded != model.parameters().size()) {
        throw std::runtime_error("checkpoint does not contain every model parameter (loaded " +
                                 std::to_string(loaded) + " of " +
                                 std::to_string(model.parameters().size()) + ")");
    }
    model.invalidate_output_weights();
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const auto config = chimera::model::ChimeraConfig::from_json(
            read_text_file(options.model_path));
        chimera::model::ChimeraModel model(config, 1, 8ULL * 1024ULL * 1024ULL * 1024ULL);
        const auto checkpoint = chimera::checkpoint::load(options.checkpoint_path);
        if (!checkpoint.model_json.empty() &&
            chimera::model::ChimeraConfig::from_json(checkpoint.model_json).to_json() !=
                model.config().to_json()) {
            throw std::runtime_error("checkpoint architecture does not match " + options.model_path);
        }
        load_parameters(model, checkpoint);

        // The checkpoint carries the tokenizer its weights were trained with; an explicit
        // --tokenizer must agree with it rather than silently reinterpreting the ids.
        std::string tokenizer_blob = checkpoint.tokenizer;
        if (!options.tokenizer_path.empty()) {
            const auto requested = read_text_file(options.tokenizer_path);
            if (!tokenizer_blob.empty() && requested != tokenizer_blob) {
                throw std::runtime_error(
                    "--tokenizer does not match the tokenizer stored in the checkpoint");
            }
            tokenizer_blob = requested;
        }
        std::unique_ptr<chimera::data::LearnedTokenizer> tokenizer;
        if (!tokenizer_blob.empty()) tokenizer = chimera::data::LearnedTokenizer::from_blob(tokenizer_blob);
        const auto vocabulary = tokenizer ? tokenizer->vocabulary_size()
                                    : chimera::data::ByteTokenizer::vocabulary_size;
        if (vocabulary > config.vocab_size) {
            throw std::runtime_error("the tokenizer vocabulary exceeds the model vocabulary");
        }
        const auto encode_text = [&](std::string_view text) -> std::vector<std::uint32_t> {
            return tokenizer ? tokenizer->encode(text) : chimera::data::ByteTokenizer{}.encode(text);
        };
        const auto decode_token = [&](std::uint32_t id) -> std::string {
            if (tokenizer) return tokenizer->decode(std::vector<std::uint32_t>{id});
            if (id >= chimera::data::ByteTokenizer::vocabulary_size) {
                throw std::runtime_error("byte tokenizer cannot decode this id");
            }
            return std::string(1, static_cast<char>(static_cast<unsigned char>(id)));
        };
        const auto prompt_tokens = encode_text(options.prompt.empty() ? "\n" : options.prompt);
        const std::size_t capacity =
            options.kv_capacity == 0 ? config.context_length : options.kv_capacity;

        // Greedy exact-match scoring for the SFT experiments: `question<TAB>answer` per
        // line, one fresh decode state per item, stop at the first newline. Deterministic,
        // so a checkpoint before and after fine-tuning are directly comparable.
        if (!options.eval_path.empty()) {
            std::ifstream input(options.eval_path);
            if (!input) throw std::runtime_error("cannot open eval file: " + options.eval_path);
            const auto trim = [](const std::string& text) {
                const auto first = text.find_first_not_of(" \t\r\n");
                if (first == std::string::npos) return std::string{};
                const auto last = text.find_last_not_of(" \t\r\n");
                return text.substr(first, last - first + 1);
            };
            std::string line;
            std::size_t total = 0;
            std::size_t correct = 0;
            std::size_t rough = 0;
            std::vector<std::string> misses;
            while (std::getline(input, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                const auto tab = line.find('\t');
                if (tab == std::string::npos)
                    throw std::runtime_error("eval line has no tab: " + line);
                const std::string question = line.substr(0, tab);
                const std::string expected = trim(line.substr(tab + 1));
                // Must match the training template exactly: records are rendered as
                // "User: <question>\nAssistant: <answer>", so the role prefix is part of
                // the distribution the model was fitted on.
                const auto tokens = encode_text("User: " + question + "\nAssistant:");
                if (tokens.empty()) throw std::runtime_error("eval question encodes empty");
                auto state = model.make_decode_state(1, capacity);
                auto logits = model.project_logits(model.forward_step({tokens[0]}, state));
                for (std::size_t index = 1; index < tokens.size(); ++index)
                    logits = model.project_logits(model.forward_step({tokens[index]}, state));
                std::string answer;
                for (std::size_t step = 0; step < options.eval_max; ++step) {
                    const auto row = logits.to_vector();
                    std::size_t best = 0;
                    for (std::size_t id = 1; id < row.size(); ++id)
                        if (row[id] > row[best]) best = id;
                    const auto piece = decode_token(static_cast<std::uint32_t>(best));
                    const auto newline = piece.find('\n');
                    if (newline != std::string::npos) {
                        answer += piece.substr(0, newline);
                        break;
                    }
                    answer += piece;
                    if (answer.size() > expected.size() + 16) break;
                    logits = model.project_logits(
                        model.forward_step({static_cast<std::uint32_t>(best)}, state));
                }
                const auto got = trim(answer);
                ++total;
                // A fact can be right while the sentence around it is wrong, so score
                // both: `exact` is the whole reply, `contains` is the expected text as a
                // standalone token group, so "84" does not match inside "184".
                bool contains = false;
                for (std::size_t at = got.find(expected); at != std::string::npos;
                     at = got.find(expected, at + 1)) {
                    const bool clean_before =
                        at == 0 || !std::isdigit(static_cast<unsigned char>(got[at - 1]));
                    const auto after = at + expected.size();
                    const bool clean_after =
                        after >= got.size() ||
                        !std::isdigit(static_cast<unsigned char>(got[after]));
                    if (clean_before && clean_after) {
                        contains = true;
                        break;
                    }
                }
                if (contains) ++rough;
                if (got == expected) {
                    ++correct;
                } else if (misses.size() < 12) {
                    misses.push_back("  \"" + question + "\" -> \"" + got + "\" (expected \"" +
                                     expected + "\")");
                }
            }
            // `contains` leads because identity expectations are fragments ("Chimera
            // 141226"), so exact match can never fire there; `exact` still leads the
            // interpretation for the facts splits, where answers are whole strings.
            std::cout << "eval " << options.eval_path << " (step " << checkpoint.step << "): "
                      << rough << "/" << total << " contain the answer"
                      << (total ? " (" + std::to_string(100 * rough / total) + "%)" : "")
                      << ", " << correct << "/" << total << " exact\n";
            for (const auto& miss : misses) std::cout << miss << '\n';
            return 0;
        }

        auto state = model.make_decode_state(1, options.kv_capacity);

        std::cerr << "Chimera streaming generation (CPU FP32, KV cache + recurrent state)\n"
                  << "  model               : " << options.model_path << '\n'
                  << "  checkpoint          : " << options.checkpoint_path
                  << " (step " << checkpoint.step << ")\n"
                  << "  parameters          : " << model.count_parameters() << '\n'
                  << "  tokenizer           : "
                  << (tokenizer ? std::string(tokenizer->name()) + ", " + std::to_string(tokenizer->vocabulary_size()) + " tokens"
                          : std::string("raw bytes, 256 tokens")) << '\n'
                  << "  prompt tokens       : " << prompt_tokens.size() << '\n'
                  << "  kv capacity         : "
                  << (options.kv_capacity == 0 ? config.context_length : options.kv_capacity) << '\n'
                  << "  sampling            : temperature " << options.temperature
                  << ", top-k " << options.top_k << ", seed " << options.seed << '\n';
        const std::size_t trained =
            std::max(config.context_length, config.target_context_length);
        if (capacity > trained) {
            std::cerr << "  note                : trained on " << trained
                      << " positions; text beyond that is extrapolation\n";
        }

        std::cout << options.prompt;
        std::cout.flush();

        model.profile.enabled = options.profile;
        // Flushing every token is what makes generation watchable, but when stdout is a
        // pipe or a file the flush costs milliseconds and turns the reported rate into a
        // measurement of the console. Only a terminal gets a flush per token.
        const bool interactive = is_terminal(stdout);
        const auto started = Clock::now();
        std::uint64_t rng = options.seed * 0x9e3779b97f4a7c15ULL + 0xD1B54A32D192ED03ULL;
        auto logits = model.project_logits(model.forward_step({prompt_tokens[0]}, state));
        for (std::size_t index = 1; index < prompt_tokens.size(); ++index) {
            logits = model.project_logits(model.forward_step({prompt_tokens[index]}, state));
        }
        const auto compute_started = Clock::now();
        for (std::size_t generated = 0; generated < options.tokens; ++generated) {
            const auto logits_row = logits.to_vector();
            const auto token = sample_token(logits_row, vocabulary, options, rng);
            std::cout << decode_token(token);
            if (interactive) std::cout.flush();
            logits = model.project_logits(model.forward_step({token}, state));
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        const double compute =
            std::chrono::duration<double>(Clock::now() - compute_started).count();
        std::cout << '\n';

        std::uint64_t evictions = 0;
        for (const auto& cache : state.caches) evictions += cache.evictions();
        std::cerr << std::fixed << std::setprecision(2)
                  << "generated " << options.tokens << " tokens in " << elapsed << " s ("
                  << (elapsed > 0.0 ? static_cast<double>(options.tokens) / elapsed : 0.0)
                  << " tokens/s), position " << state.position[0]
                  << ", kv evictions " << evictions << '\n'
                  << "  forward + head      : " << compute * 1e3 / static_cast<double>(options.tokens)
                  << " ms/token, "
                  << (compute > 0.0 ? static_cast<double>(options.tokens) / compute : 0.0)
                  << " decode tok/s\n";
        if (options.profile && model.profile.calls > 0) {
            const auto& p = model.profile;
            const double layers = static_cast<double>(p.calls);
            // p.calls counts layers, not tokens: the first three columns are per layer and
            // the total is what one token pays across all of them.
            const auto per_token = [&](double seconds) { return seconds * 1e3; };
            const auto per_layer = [&](double seconds) { return seconds / layers * 1e3; };
            std::cerr << "  layers total (ms)   : " << std::setprecision(3)
                      << per_token(p.norm1 + p.gates1 + p.mixer + p.norm2 + p.ffn + p.gates2 +
                                   p.mix)
                      << " over " << static_cast<int>(layers) << " layers\n"
                      << std::setprecision(3) << "  per layer (ms)      : norm1 "
                      << per_layer(p.norm1) << " gates1 " << per_layer(p.gates1) << " mixer "
                      << per_layer(p.mixer) << " norm2 " << per_layer(p.norm2) << " ffn "
                      << per_layer(p.ffn) << " gates2 " << per_layer(p.gates2) << " mix "
                      << per_layer(p.mix) << '\n';
            std::setprecision(2);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "generation error: " << error.what() << '\n';
        return 1;
    }
}
