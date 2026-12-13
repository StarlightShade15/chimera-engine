#pragma once

#include "chimera/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace chimera::tensor {

// Size of one stored element in bits. Packed encodings (Int4, Int2) are sub-byte.
[[nodiscard]] std::size_t dtype_bits(DType dtype);
// Number of bytes needed to store `count` elements of `dtype` (packed types round up).
[[nodiscard]] std::size_t dtype_storage_bytes(DType dtype, std::size_t count);
[[nodiscard]] const char* to_string(DType dtype);
[[nodiscard]] bool is_floating_point(DType dtype);
[[nodiscard]] bool is_packed(DType dtype);

// IEEE-754 binary16 conversions. Round to nearest, ties to even. Overflow saturates to
// infinity, values below the subnormal range go to zero, and NaN payloads stay NaN.
[[nodiscard]] std::uint16_t float_to_half(float value);
[[nodiscard]] float half_to_float(std::uint16_t value);

// bfloat16 conversions (truncated-position IEEE-754 binary32 with round-to-nearest-even).
[[nodiscard]] std::uint16_t float_to_bfloat16(float value);
[[nodiscard]] float bfloat16_to_float(std::uint16_t value);

// Encodes/decodes an element buffer in `dtype`. Floating types are lossy conversions;
// integer types saturate to the encodable range. Output bytes are little-endian.
[[nodiscard]] std::vector<std::uint8_t> encode_storage(DType dtype,
                                                       std::span<const float> values);
[[nodiscard]] std::vector<float> decode_storage(DType dtype,
                                                std::span<const std::uint8_t> bytes,
                                                std::size_t count);

// Signed integer packing. Int4 keeps two values per byte (low nibble first), Int2 keeps
// four. Values outside the encodable range are clamped by the caller; these helpers
// assert the range in debug builds and mask otherwise.
[[nodiscard]] std::vector<std::uint8_t> pack_int4(std::span<const std::int8_t> values);
[[nodiscard]] std::vector<std::int8_t> unpack_int4(std::span<const std::uint8_t> bytes,
                                                   std::size_t count);
[[nodiscard]] std::vector<std::uint8_t> pack_int2(std::span<const std::int8_t> values);
[[nodiscard]] std::vector<std::int8_t> unpack_int2(std::span<const std::uint8_t> bytes,
                                                   std::size_t count);

} // namespace chimera::tensor
