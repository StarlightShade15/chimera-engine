#include "chimera/tensor/dtype.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace chimera::tensor {
namespace {

std::uint32_t float_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::int8_t clamp_to_range(float value, int low, int high) {
    if (!std::isfinite(value)) return 0;
    const auto rounded = static_cast<long long>(std::llround(value));
    if (rounded < static_cast<long long>(low)) return static_cast<std::int8_t>(low);
    if (rounded > static_cast<long long>(high)) return static_cast<std::int8_t>(high);
    return static_cast<std::int8_t>(rounded);
}

} // namespace

std::size_t dtype_bits(DType dtype) {
    switch (dtype) {
        case DType::Float32: return 32;
        case DType::Float16:
        case DType::BFloat16: return 16;
        case DType::Int8: return 8;
        case DType::Int4: return 4;
        case DType::Int2: return 2;
    }
    throw std::invalid_argument("unknown dtype");
}

std::size_t dtype_storage_bytes(DType dtype, std::size_t count) {
    const auto bits = dtype_bits(dtype);
    return (count * bits + 7) / 8;
}

const char* to_string(DType dtype) {
    switch (dtype) {
        case DType::Float32: return "float32";
        case DType::Float16: return "float16";
        case DType::BFloat16: return "bfloat16";
        case DType::Int8: return "int8";
        case DType::Int4: return "int4";
        case DType::Int2: return "int2";
    }
    return "unknown";
}

bool is_floating_point(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16 || dtype == DType::BFloat16;
}

bool is_packed(DType dtype) {
    return dtype == DType::Int4 || dtype == DType::Int2;
}

std::uint16_t float_to_bfloat16(float value) {
    std::uint32_t bits = float_bits(value);
    // Preserve NaN as a quiet NaN rather than rounding it into infinity.
    if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb; // round to nearest, ties to even
    return static_cast<std::uint16_t>(bits >> 16);
}

float bfloat16_to_float(std::uint16_t value) {
    return bits_float(static_cast<std::uint32_t>(value) << 16);
}

std::uint16_t float_to_half(float value) {
    const std::uint32_t f = float_bits(value);
    const std::uint16_t sign = static_cast<std::uint16_t>((f >> 16) & 0x8000U);
    const std::int32_t exponent = static_cast<std::int32_t>((f >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t mantissa = f & 0x007FFFFFU;

    if (((f >> 23) & 0xFFU) == 0xFFU) { // infinity or NaN
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mantissa != 0 ? 0x0200U : 0U));
    }
    if (exponent >= 0x1F) return static_cast<std::uint16_t>(sign | 0x7C00U); // overflow
    if (exponent <= 0) {
        if (exponent < -10) return sign; // underflow to signed zero
        const std::uint32_t shifted_mantissa = mantissa | 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
        std::uint32_t result = shifted_mantissa >> shift;
        const std::uint32_t remainder = shifted_mantissa & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (result & 1U) != 0)) ++result;
        return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(result));
    }
    std::uint32_t result = (static_cast<std::uint32_t>(exponent) << 10) | (mantissa >> 13);
    const std::uint32_t remainder = mantissa & 0x1FFFU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (result & 1U) != 0)) ++result;
    if (result >= 0x7C00U) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(result));
}

float half_to_float(std::uint16_t value) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(value) & 0x8000U) << 16;
    const std::uint32_t exponent = (value >> 10) & 0x1FU;
    const std::uint32_t mantissa = value & 0x3FFU;
    if (exponent == 0) {
        if (mantissa == 0) return bits_float(sign);
        // Subnormal: renormalise into a binary32 normal number.
        std::uint32_t m = mantissa;
        std::int32_t e = -1;
        do {
            m <<= 1;
            ++e;
        } while ((m & 0x400U) == 0);
        return bits_float(sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) |
                          ((m & 0x3FFU) << 13));
    }
    if (exponent == 0x1F) {
        return bits_float(sign | 0x7F800000U | (mantissa << 13));
    }
    return bits_float(sign | ((exponent - 15U + 127U) << 23) | (mantissa << 13));
}

std::vector<std::uint8_t> encode_storage(DType dtype, std::span<const float> values) {
    std::vector<std::uint8_t> bytes(dtype_storage_bytes(dtype, values.size()), 0);
    switch (dtype) {
        case DType::Float32: {
            for (std::size_t i = 0; i < values.size(); ++i) {
                const std::uint32_t bits = float_bits(values[i]);
                for (int b = 0; b < 4; ++b) {
                    bytes[i * 4 + static_cast<std::size_t>(b)] =
                        static_cast<std::uint8_t>((bits >> (8 * b)) & 0xFFU);
                }
            }
            break;
        }
        case DType::Float16: {
            for (std::size_t i = 0; i < values.size(); ++i) {
                const std::uint16_t half = float_to_half(values[i]);
                bytes[i * 2] = static_cast<std::uint8_t>(half & 0xFFU);
                bytes[i * 2 + 1] = static_cast<std::uint8_t>(half >> 8);
            }
            break;
        }
        case DType::BFloat16: {
            for (std::size_t i = 0; i < values.size(); ++i) {
                const std::uint16_t bf = float_to_bfloat16(values[i]);
                bytes[i * 2] = static_cast<std::uint8_t>(bf & 0xFFU);
                bytes[i * 2 + 1] = static_cast<std::uint8_t>(bf >> 8);
            }
            break;
        }
        case DType::Int8: {
            for (std::size_t i = 0; i < values.size(); ++i) {
                bytes[i] = static_cast<std::uint8_t>(clamp_to_range(values[i], -127, 127));
            }
            break;
        }
        case DType::Int4:
        case DType::Int2: {
            const auto low = dtype == DType::Int4 ? -8 : -2;
            const auto high = dtype == DType::Int4 ? 7 : 1;
            std::vector<std::int8_t> quantized(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                quantized[i] = clamp_to_range(values[i], low, high);
            }
            bytes = dtype == DType::Int4 ? pack_int4(quantized) : pack_int2(quantized);
            break;
        }
    }
    return bytes;
}

std::vector<float> decode_storage(DType dtype, std::span<const std::uint8_t> bytes,
                                  std::size_t count) {
    const auto required = dtype_storage_bytes(dtype, count);
    if (bytes.size() < required) throw std::invalid_argument("decode_storage: buffer too small");
    std::vector<float> values(count, 0.0F);
    switch (dtype) {
        case DType::Float32: {
            for (std::size_t i = 0; i < count; ++i) {
                std::uint32_t bits = 0;
                for (int b = 0; b < 4; ++b) {
                    bits |= static_cast<std::uint32_t>(bytes[i * 4 + static_cast<std::size_t>(b)])
                            << (8 * b);
                }
                values[i] = bits_float(bits);
            }
            break;
        }
        case DType::Float16: {
            for (std::size_t i = 0; i < count; ++i) {
                const std::uint16_t half = static_cast<std::uint16_t>(
                    bytes[i * 2] | (static_cast<std::uint16_t>(bytes[i * 2 + 1]) << 8));
                values[i] = half_to_float(half);
            }
            break;
        }
        case DType::BFloat16: {
            for (std::size_t i = 0; i < count; ++i) {
                const std::uint16_t bf = static_cast<std::uint16_t>(
                    bytes[i * 2] | (static_cast<std::uint16_t>(bytes[i * 2 + 1]) << 8));
                values[i] = bfloat16_to_float(bf);
            }
            break;
        }
        case DType::Int8: {
            for (std::size_t i = 0; i < count; ++i) {
                values[i] = static_cast<float>(static_cast<std::int8_t>(bytes[i]));
            }
            break;
        }
        case DType::Int4:
        case DType::Int2: {
            const auto unpacked = dtype == DType::Int4 ? unpack_int4(bytes, count)
                                                       : unpack_int2(bytes, count);
            for (std::size_t i = 0; i < count; ++i) values[i] = static_cast<float>(unpacked[i]);
            break;
        }
    }
    return values;
}

std::vector<std::uint8_t> pack_int4(std::span<const std::int8_t> values) {
    std::vector<std::uint8_t> packed((values.size() + 1) / 2, 0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto nibble = static_cast<std::uint8_t>(values[i] & 0x0F);
        if ((i & 1U) == 0) packed[i / 2] = nibble;
        else packed[i / 2] = static_cast<std::uint8_t>(packed[i / 2] | (nibble << 4));
    }
    return packed;
}

std::vector<std::int8_t> unpack_int4(std::span<const std::uint8_t> bytes, std::size_t count) {
    std::vector<std::int8_t> values(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        const auto byte = bytes[i / 2];
        const auto nibble = static_cast<std::uint8_t>((i & 1U) == 0 ? (byte & 0x0F) : (byte >> 4));
        values[i] = static_cast<std::int8_t>((nibble & 0x08U) != 0
                                                ? static_cast<std::int8_t>(nibble | 0xF0U)
                                                : static_cast<std::int8_t>(nibble));
    }
    return values;
}

std::vector<std::uint8_t> pack_int2(std::span<const std::int8_t> values) {
    std::vector<std::uint8_t> packed((values.size() + 3) / 4, 0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto code = static_cast<std::uint8_t>(values[i] & 0x03);
        packed[i / 4] = static_cast<std::uint8_t>(packed[i / 4] | (code << (2 * (i % 4))));
    }
    return packed;
}

std::vector<std::int8_t> unpack_int2(std::span<const std::uint8_t> bytes, std::size_t count) {
    std::vector<std::int8_t> values(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        const auto code = static_cast<std::uint8_t>((bytes[i / 4] >> (2 * (i % 4))) & 0x03);
        values[i] = static_cast<std::int8_t>((code & 0x02U) != 0
                                                ? static_cast<std::int8_t>(code | 0xFCU)
                                                : static_cast<std::int8_t>(code));
    }
    return values;
}

} // namespace chimera::tensor
