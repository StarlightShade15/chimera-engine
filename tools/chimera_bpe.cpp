#include "chimera/data/bpe.hpp"
#include "chimera/data/bytegram.hpp"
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
    std::string method = "word";
};

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message +
        "\nusage: chimera_bpe --input path [--input path ...] --vocab N --output path"
        "\n                   [--limit-bytes N] [--method word|stream|bytegram|bytegram-word]"
        "\n\n  --method word    word-frequency training, standard and fast (default)"
        "\n  --method bytegram  greedy 2-6 byte patterns reranked by realized savings"
        "\n  --method bytegram-word  word-aware greedy patterns up to 16 bytes"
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
            options.method = next();
            if (options.method != "word" && options.method != "stream" &&
                options.method != "bytegram" && options.method != "bytegram-word")
                usage_error("--method must be word, stream, bytegram or bytegram-word");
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
        // concatenate_text appends a newline after every file. For byte patterns
        // keep only separators between inputs, preserving a single file exactly.
        if (options.method.starts_with("bytegram")) text.pop_back();
        if (options.limit_bytes != 0 && text.size() > options.limit_bytes) {
            text.resize(options.limit_bytes);
        }

        const auto progress = [](std::size_t done, std::size_t total) {
            std::cout << "  merges              : " << done << " / " << total << '\n';
            std::cout.flush();
        };
        using namespace chimera::data;
        std::unique_ptr<LearnedTokenizer> tokenizer;
        if (options.method == "bytegram-word") {
            tokenizer = std::make_unique<ByteGramTokenizer>(
                ByteGramTokenizer::train_words(text, options.vocabulary));
        } else if (options.method == "bytegram") {
            tokenizer = std::make_unique<ByteGramTokenizer>(
                ByteGramTokenizer::train(text, options.vocabulary));
        } else {
            tokenizer = std::make_unique<BpeTokenizer>(options.method == "word"
                ? BpeTokenizer::train_words(text, options.vocabulary, progress)
                : BpeTokenizer::train(text, options.vocabulary));
        }

        // Encode a bounded sample: the full corpus can be hundreds of MB and the
        // encoder is host-side, so a full pass would dominate the runtime for no
        // extra information. Round-trip correctness is checked on the same sample
        // plus every byte value below.
        const std::size_t sample_bytes = std::min<std::size_t>(text.size(), 1U << 20);
        const std::string_view sample(text.data(), sample_bytes);
        const auto ids = tokenizer->encode(sample);
        const auto round_trip = tokenizer->decode(ids);
        if (round_trip != sample) {
            std::cerr << "tokenizer error: round trip changed the training text\n";
            return 1;
        }

        std::string all_bytes;
        for (std::size_t byte = 0; byte < chimera::data::BpeTokenizer::byte_size; ++byte) {
            all_bytes.push_back(static_cast<char>(byte));
        }
        if (tokenizer->decode(tokenizer->encode(all_bytes)) != all_bytes) {
            std::cerr << "tokenizer error: round trip changed the byte vocabulary\n";
            return 1;
        }

        {
            std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot open tokenizer output: " + options.output);
            const auto blob = tokenizer->to_blob();
            output.write(blob.data(), static_cast<std::streamsize>(blob.size()));
            if (!output) throw std::runtime_error("tokenizer write failed: " + options.output);
        }

        const auto bytes = static_cast<double>(sample_bytes);
        const auto tokens = static_cast<double>(ids.size());
        std::cout << tokenizer->name() << " tokenizer trained\n"
                  << "  method              : " << options.method << '\n'
                  << "  input bytes         : " << text.size() << " (from "
                  << options.inputs.size() << " file(s))\n"
                  << "  sample bytes        : " << sample_bytes << '\n'
                  << "  vocabulary          : " << tokenizer->vocabulary_size()
                  << " (requested " << options.vocabulary << ")\n"
                  << "  learned tokens      : " << tokenizer->vocabulary_size() - 256 << '\n'
                  << "  tokens for the sample: " << ids.size() << '\n'
                  << "  uint16 payload bytes: " << ids.size() * sizeof(std::uint16_t) << '\n'
                  << "  bytes per token     : " << (tokens > 0.0 ? bytes / tokens : 0.0) << '\n'
                  << "  round trip          : exact\n"
                  << "  written             : " << options.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "tokenizer error: " << error.what() << '\n';
        return 1;
    }
}
