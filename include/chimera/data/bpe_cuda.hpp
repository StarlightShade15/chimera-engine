#pragma once

#include <cstddef>
#include <string_view>

#include "chimera/data/bpe.hpp"

namespace chimera::data {

// GPU BPE training. Merge selection is identical to the CPU trainer
// ("highest count, then lowest pair key"), so the produced tokenizer is
// byte-identical. Throws when no CUDA device is present.
//
// A dense vocab*vocab histogram is used, so vocabularies above 4096 fall back
// to the CPU trainer instead of exhausting VRAM.
[[nodiscard]] BpeTokenizer train_on_gpu(std::string_view text,
                                        std::size_t target_vocabulary);

[[nodiscard]] bool gpu_training_available() noexcept;
[[nodiscard]] const char* gpu_training_device_name() noexcept;

}  // namespace chimera::data
