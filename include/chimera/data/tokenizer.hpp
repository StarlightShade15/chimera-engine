#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace chimera::data {

// The serialized vocabulary identifies the encoding algorithm, including on resume.
class LearnedTokenizer {
public:
    virtual ~LearnedTokenizer() = default;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual std::size_t vocabulary_size() const noexcept = 0;
    [[nodiscard]] virtual std::vector<std::uint32_t> encode(std::string_view text) const = 0;
    [[nodiscard]] virtual std::string decode(std::span<const std::uint32_t> ids) const = 0;
    [[nodiscard]] virtual bool tokens_avoid(char byte) const = 0;
    [[nodiscard]] virtual std::string to_blob() const = 0;
    [[nodiscard]] static std::unique_ptr<LearnedTokenizer> from_blob(std::string_view blob);
};

} // namespace chimera::data
