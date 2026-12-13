#include "chimera/data/bpe.hpp"
#include "chimera/data/text.hpp"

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
};

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message +
        "\nusage: chimera_bpe --input path [--input path ...] --vocab N --output path"
        "\n                   [--limit-bytes N]");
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
        else usage_error("unknown flag: " + flag);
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
        const auto tokenizer = chimera::data::BpeTokenizer::train(text, options.vocabulary);

        const auto ids = tokenizer.encode(text);
        const auto round_trip = tokenizer.decode(ids);
        if (round_trip != text) {
            std::cerr << "tokenizer error: round trip changed the training text\n";
            return 1;
        }

        {
            std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot open tokenizer output: " + options.output);
            const auto blob = tokenizer.to_blob();
            output.write(blob.data(), static_cast<std::streamsize>(blob.size()));
            if (!output) throw std::runtime_error("tokenizer write failed: " + options.output);
        }

        const auto bytes = static_cast<double>(text.size());
        const auto tokens = static_cast<double>(ids.size());
        std::cout << "BPE tokenizer trained\n"
                  << "  input bytes         : " << text.size() << " (from "
                  << options.inputs.size() << " file(s))\n"
                  << "  vocabulary          : " << tokenizer.vocabulary_size()
                  << " (requested " << options.vocabulary << ")\n"
                  << "  merges              : " << tokenizer.merge_count() << '\n'
                  << "  tokens for the input: " << ids.size() << '\n'
                  << "  bytes per token     : " << (tokens > 0.0 ? bytes / tokens : 0.0) << '\n'
                  << "  round trip          : exact\n"
                  << "  written             : " << options.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "tokenizer error: " << error.what() << '\n';
        return 1;
    }
}
