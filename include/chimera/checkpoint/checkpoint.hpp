#pragma once

#include "chimera/model/config.hpp"
#include "chimera/tensor/tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace chimera::checkpoint {

// Versioned, checksummed checkpoint container. Version 2 stores the model configuration
// JSON, named FP32 parameter tensors, the AdamW moments, the training position, the
// token/step counters and the tokenizer blob (empty when the run used the byte
// tokenizer). Version 1 files, which carry no counters or tokenizer, still load. RNG
// state and quantized payloads are not part of this format and are documented as
// missing rather than silently omitted.
struct TensorRecord {
    std::string name;
    tensor::Tensor tensor;
};

struct Checkpoint {
    std::string model_json;
    std::uint64_t step = 0;
    std::uint64_t data_position = 0;
    std::uint64_t seed = 0;
    std::uint64_t tokens_seen = 0;
    std::uint64_t skipped_steps = 0;
    std::string tokenizer;
    std::vector<TensorRecord> parameters;
    std::uint64_t optimizer_step = 0;
    std::vector<std::vector<float>> optimizer_first_moment;
    std::vector<std::vector<float>> optimizer_second_moment;
};

// Writes `path.tmp`, flushes it, then replaces `path` (keeping the previous file as
// `path.bak` until the replacement succeeds) so an interrupted save cannot destroy
// the last good checkpoint.
void save(const std::string& path, const Checkpoint& checkpoint);
// The step recorded in an existing checkpoint, read from the header without deserialising
// the tensors. Lets a writer refuse to replace a file that is ahead of it.
[[nodiscard]] std::uint64_t stored_step(const std::string& path);
[[nodiscard]] Checkpoint load(const std::string& path);

} // namespace chimera::checkpoint
