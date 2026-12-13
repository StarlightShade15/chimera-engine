// GPU BPE trainer. Produces the same tokenizer as chimera_bpe, using CUDA.
//
//   chimera_bpe_gpu --input stories.txt --vocab 4096 --output run.tok
//   chimera_bpe_gpu --input stories.txt --vocab 4096 --output run.tok --verify
//
// --verify also trains on the CPU and compares both tokenizer blobs byte for
// byte, which is the only honest way to claim the GPU path is correct.
//
// The phase breakdown exists to answer "is it using the whole card?": it reports
// device time per kernel plus how many rewrite blocks were launched over how
// many SMs.

#include "chimera/data/bpe.hpp"
#include "chimera/data/bpe_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

struct Options {
    std::string input;
    std::string output;
    std::size_t vocabulary = 4096;
    std::size_t limit_bytes = 0;
    bool verify = false;
    bool phases = false;
};

void usage() {
    std::cout
        << "usage: chimera_bpe_gpu --input PATH [--output PATH] [--vocab N]\n"
           "                       [--limit-bytes N] [--verify] [--phases]\n"
           "\n"
           "  --input PATH      corpus to train on\n"
           "  --vocab N         target vocabulary size (default 4096, max 4096 on GPU)\n"
           "  --output PATH     where to write the tokenizer\n"
           "  --limit-bytes N   only read the first N bytes of the corpus\n"
           "  --verify          also train on the CPU and diff both tokenizers\n"
           "  --phases          print per-kernel device time and launch geometry\n";
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(name) + " needs a value");
            return argv[++i];
        };
        if (flag == "--input") {
            options.input = next("--input");
        } else if (flag == "--output") {
            options.output = next("--output");
        } else if (flag == "--vocab") {
            options.vocabulary = static_cast<std::size_t>(std::stoull(next("--vocab")));
        } else if (flag == "--limit-bytes") {
            options.limit_bytes = static_cast<std::size_t>(std::stoull(next("--limit-bytes")));
        } else if (flag == "--verify") {
            options.verify = true;
        } else if (flag == "--phases") {
            options.phases = true;
        } else if (flag == "-h" || flag == "--help") {
            usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown flag: " + flag);
        }
    }
    if (options.input.empty()) throw std::invalid_argument("--input is required");
    return options;
}

std::string read_file(const std::string& path, std::size_t limit_bytes) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    std::string text = buffer.str();
    if (limit_bytes > 0 && text.size() > limit_bytes) text.resize(limit_bytes);
    return text;
}

double seconds(std::chrono::steady_clock::time_point start,
               std::chrono::steady_clock::time_point stop) {
    return std::chrono::duration<double>(stop - start).count();
}

void print_phases(const chimera::data::GpuBpePhases& phases, double elapsed) {
    if (!phases.used_gpu) {
        std::printf("gpu phases          : not applicable (CPU fallback)\n");
        return;
    }
    const double device_total = phases.counting + phases.anchoring +
                                phases.selecting + phases.compacting +
                                phases.bookkeeping;
    const auto share = [&](double value) {
        return device_total > 0.0 ? (100.0 * value / device_total) : 0.0;
    };
    std::printf("  counting          : %7.3f s (%5.1f%%)  histogram clear + atomics + argmax\n",
                phases.counting, share(phases.counting));
    std::printf("  anchoring         : %7.3f s (%5.1f%%)  match flags + window anchors\n",
                phases.anchoring, share(phases.anchoring));
    std::printf("  selecting         : %7.3f s (%5.1f%%)  overlap resolution\n",
                phases.selecting, share(phases.selecting));
    std::printf("  compacting        : %7.3f s (%5.1f%%)  prefix sum + compaction\n",
                phases.compacting, share(phases.compacting));
    std::printf("  bookkeeping       : %7.3f s (%5.1f%%)  per-window carry/offset transfers\n",
                phases.bookkeeping, share(phases.bookkeeping));

    const double rewrite = phases.anchoring + phases.selecting + phases.compacting;
    std::printf("  rewrite blocks    : %d windows over %d SMs (%.1f blocks/SM)\n",
                phases.windows, phases.multiprocessors,
                phases.multiprocessors > 0
                    ? static_cast<double>(phases.windows) / phases.multiprocessors
                    : 0.0);
    std::printf("  rewrite total     : %7.3f s (%5.1f%%)  %s\n", rewrite,
                share(rewrite),
                phases.multiprocessors > 0 && phases.windows >= phases.multiprocessors
                    ? "all SMs engaged"
                    : "under-filled grid");
    if (elapsed > 0.0) {
        std::printf("  host remainder    : %7.3f s  tokenizer build, allocs, frees\n",
                    elapsed - phases.total);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        options = parse(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "argument error: " << error.what() << '\n';
        usage();
        return 2;
    }

    if (!chimera::data::gpu_training_available()) {
        std::cerr << "no CUDA device found\n";
        return 1;
    }
    std::printf("device              : %s\n",
                chimera::data::gpu_training_device_name());

    const std::string text = read_file(options.input, options.limit_bytes);
    std::printf("corpus              : %zu bytes\n", text.size());
    std::printf("target vocabulary   : %zu\n", options.vocabulary);

    try {
        std::string reference_blob;
        if (options.verify) {
            const auto start = std::chrono::steady_clock::now();
            const auto reference =
                chimera::data::BpeTokenizer::train(text, options.vocabulary);
            const auto stop = std::chrono::steady_clock::now();
            reference_blob = reference.to_blob();
            std::printf("cpu train           : %.2f s\n", seconds(start, stop));
        }

        chimera::data::GpuBpePhases phases;
        const auto start = std::chrono::steady_clock::now();
        const auto tokenizer =
            chimera::data::train_on_gpu(text, options.vocabulary, &phases);
        const auto stop = std::chrono::steady_clock::now();
        const double elapsed = seconds(start, stop);

        std::printf("gpu train           : %.2f s (%zu merges)\n", elapsed,
                    tokenizer.merge_count());
        if (options.phases) print_phases(phases, elapsed);

        if (options.verify) {
            const std::string gpu_blob = tokenizer.to_blob();
            const bool identical = gpu_blob == reference_blob;
            std::printf("verify vs cpu       : %s\n",
                        identical ? "IDENTICAL" : "MISMATCH");
            if (!identical) {
                std::printf("  cpu blob %zu bytes, gpu blob %zu bytes\n",
                            reference_blob.size(), gpu_blob.size());
                const std::size_t common =
                    std::min(reference_blob.size(), gpu_blob.size());
                for (std::size_t i = 0; i < common; ++i) {
                    if (reference_blob[i] != gpu_blob[i]) {
                        std::printf("  first difference at byte %zu\n", i);
                        break;
                    }
                }
                std::cerr << "GPU BPE does not match the CPU trainer\n";
                return 3;
            }
        }

        if (!options.output.empty()) {
            std::ofstream out(options.output, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write: " + options.output);
            const std::string blob = tokenizer.to_blob();
            out.write(blob.data(), static_cast<std::streamsize>(blob.size()));
            out.close();
            std::printf("written             : %s (%zu bytes)\n",
                        options.output.c_str(), blob.size());
        }

        // Round-trip check on a sample of the corpus.
        const std::string sample = text.substr(0, std::min<std::size_t>(text.size(), 4096));
        const auto encoded = tokenizer.encode(sample);
        const std::string decoded = tokenizer.decode(encoded);
        std::printf("round trip          : %s\n",
                    decoded == sample ? "exact" : "MISMATCH");
        if (decoded != sample) return 4;
    } catch (const std::exception& error) {
        std::cerr << "training error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
