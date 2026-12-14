#pragma once

#include "chimera/data/bpe.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace chimera::data {

// The chat template chimera_sft_build renders and chimera_generate --eval feeds:
// one turn per line, "User: <question>\n" followed by "Assistant: <answer>\n".
// The generator, the corpus loader and the mask all read these two strings so a
// change cannot drift between training and evaluation.
inline constexpr std::string_view kChatUserPrefix = "User: ";
inline constexpr std::string_view kChatAssistantPrefix = "Assistant: ";

struct MaskedTokens {
    std::vector<std::uint32_t> tokens;
    // One entry per token: 0 for a user turn (the prompt), 1 for an assistant turn or
    // any plain text line (a rehearsal story, for example). Aligned with `tokens`.
    std::vector<std::uint8_t> loss_mask;
};

// Tokenizes chat text line by line and marks user turns as unsupervised. Encoding each
// line separately is identical to encoding the whole file only when no learned piece
// contains a newline; a tokenizer that has one is rejected rather than silently
// misaligning the mask. A line that starts with `kChatUserPrefix` is a prompt; every
// other line, including the assistant turn and a rehearsal paragraph, is supervised.
[[nodiscard]] MaskedTokens encode_chat(std::string_view text,
                                       const LearnedTokenizer& tokenizer);
// Byte-level equivalent (token id == byte value), for runs without a trained vocabulary.
[[nodiscard]] MaskedTokens encode_chat(std::string_view text);

} // namespace chimera::data
