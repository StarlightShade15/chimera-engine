#include "chimera/data/bpe.hpp"
#include "chimera/data/text.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::vector<std::string> inputs;
    std::string output;
    std::size_t vocabulary = 1024;
    std::size_t limit_bytes = 0;
    bool word_method = true;
};

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message +
        "\nusage: chimera_bpe --input path [--input path ...] --vocab N --output path"
        "\n                   [--limit-bytes N] [--method word|stream]"
        "\n\n  --method word    word-frequency training, standard and fast (default)"
        "\n  --method stream  whole-corpus scan per merge, the reference the GPU trainer"
        "\n                   reproduces; O(text x vocabulary), minutes to hours on 200 MB");
}

std::size_t parse_size(const std::string& text, const char* flag) {
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0) {
        usage_error(std::string(flag) + " must be a positive integer");
    }
    return static_cast<std::size_t>(value);
}

Options parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        const auto next = [&]() -> std::string {
            if (index + 1 >= argc) usage_error("missing value for " + flag);
            return argv[++index];
        };
        if (flag == "--input") options.inputs.push_back(next());
        else if (flag == "--output") options.output = next();
        else if (flag == "--vocab") options.vocabulary = parse_size(next(), "--vocab");
        else if (flag == "--limit-bytes") options.limit_bytes = parse_size(next(), "--limit-bytes");
        else if (flag == "--method") {
            const std::string method = next();
            if (method == "word") options.word_method = true;
            else if (method == "stream") options.word_method = false;
            else usage_error("--method must be 'word' or 'stream'");
        } else usage_error("unknown flag: " + flag);
    }
    if (options.inputs.empty()) usage_error("--input is required");
    if (options.output.empty()) usage_error("--output is required");
    return options;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        auto text = chimera::data::concatenate_text(options.inputs);
        if (options.limit_bytes != 0 && text.size() > options.limit_bytes) {
            text.resize(options.limit_bytes);
        }

        const auto progress = [](std::size_t done, std::size_t total) {
            std::cout << "  merges              : " << done << " / " << total << '\n';
            std::cout.flush();
        };
        const auto tokenizer =
            options.word_method
                ? chimera::data::BpeTokenizer::train_words(text, options.vocabulary, progress)
                : chimera::data::BpeTokenizer::train(text, options.vocabulary);

        // Encode a bounded sample: the full corpus can be hundreds of MB and the
        // encoder is host-side, so a full pass would dominate the runtime for no
        // extra information. Round-trip correctness is checked on the same sample
        // plus every byte value below.
        const std::size_t sample_bytes = std::min<std::size_t>(text.size(), 1U << 20);
        const std::string_view sample(text.data(), sample_bytes);
        const auto ids = tokenizer.encode(sample);
        const auto round_trip = tokenizer.decode(ids);
        if (round_trip != sample) {
            std::cerr << "tokenizer error: round trip changed the training text\n";
            return 1;
        }

        std::string all_bytes;
        for (std::size_t byte = 0; byte < chimera::data::BpeTokenizer::byte_size; ++byte) {
            all_bytes.push_back(static_cast<char>(byte));
        }
        if (tokenizer.decode(tokenizer.encode(all_bytes)) != all_bytes) {
            std::cerr << "tokenizer error: round trip changed the byte vocabulary\n";
            return 1;
        }

        {
            std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot open tokenizer output: " + options.output);
            const auto blob = tokenizer.to_blob();
            output.write(blob.data(), static_cast<std::streamsize>(blob.size()));
            if (!output) throw std::runtime_error("tokenizer write failed: " + options.output);
        }

        const auto bytes = static_cast<double>(sample_bytes);
        const auto tokens = static_cast<double>(ids.size());
        std::cout << "BPE tokenizer trained\n"
                  << "  method              : " << (options.word_method ? "word-frequency" : "whole-corpus stream") << '\n'
                  << "  input bytes         : " << text.size() << " (from "
                  << options.inputs.size() << " file(s))\n"
                  << "  sample bytes        : " << sample_bytes << '\n'
                  << "  vocabulary          : " << tokenizer.vocabulary_size()
                  << " (requested " << options.vocabulary << ")\n"
                  << "  merges              : " << tokenizer.merge_count() << '\n'
                  << "  tokens for the sample: " << ids.size() << '\n'
                  << "  bytes per token     : " << (tokens > 0.0 ? bytes / tokens : 0.0) << '\n'
                  << "  round trip          : exact\n"
                  << "  written             : " << options.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "tokenizer error: " << error.what() << '\n';
        return 1;
    }
}
