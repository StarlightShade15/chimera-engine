#pragma once

#include <cstddef>
#include <string_view>

#include "chimera/data/bpe.hpp"

namespace chimera::data {

// Per-phase device time and launch geometry from one GPU BPE training call.
// Filled by train_on_gpu; the CPU fallback (vocabulary > 4096) leaves every
// field at zero except total, so callers can detect that path.
struct GpuBpePhases {
    double counting = 0.0;     // histogram clear + count_pairs + argmax
    double anchoring = 0.0;    // anchor_kernel
    double selecting = 0.0;    // select_kernel
    double compacting = 0.0;   // compact_kernel
    double bookkeeping = 0.0;  // per-window carry and offset transfers
    double total = 0.0;        // wall time of the whole call
    int merges = 0;
    int windows = 0;           // rewrite windows at the first merge
    int multiprocessors = 0;
    bool used_gpu = false;
};

// GPU BPE training. Merge selection is identical to the CPU trainer
// ("highest count, then lowest pair key"), so the produced tokenizer is
// byte-identical. Throws when no CUDA device is present.
//
// A dense vocab*vocab histogram is used, so vocabularies above 4096 fall back
// to the CPU trainer instead of exhausting VRAM.
[[nodiscard]] BpeTokenizer train_on_gpu(std::string_view text,
                                        std::size_t target_vocabulary,
                                        GpuBpePhases* phases = nullptr);

// Word-frequency method on the device. The host pre-tokenizes the corpus once, then
// every merge counts over unique words weighted by frequency. Identical merge order
// to BpeTokenizer::train_words, so the blob matches the CPU word trainer byte for
// byte. Same 4096-vocabulary ceiling as train_on_gpu; above it the CPU word trainer
// runs instead and used_gpu stays false.
[[nodiscard]] BpeTokenizer train_words_on_gpu(std::string_view text,
                                              std::size_t target_vocabulary,
                                              GpuBpePhases* phases = nullptr);

[[nodiscard]] bool gpu_training_available() noexcept;
[[nodiscard]] bool gpu_kernels_available() noexcept;
[[nodiscard]] const char* gpu_training_device_name() noexcept;

}  // namespace chimera::data
