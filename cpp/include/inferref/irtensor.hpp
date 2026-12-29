// InferRef .irtensor v0.1 reader — header-only, dependency-free.
//
// Proves the core interoperability claim: an inference engine can consume
// InferRef reference tensors without PyTorch, without Python, and without a
// JSON library.
//
// Header layout (little-endian, matching inferref/tensor/codec.py and
// Trace IR v0.1 §21):
//
//     offset  size    field
//     0       4       magic "IRTN"
//     4       2       tensor_format_version (u16)
//     6       2       header_size           (u16)
//     8       2       dtype                 (u16)
//     10      4       flags                 (u32)
//     14      2       rank                  (u16)
//     16      2       reserved              (u16)
//     18      8       logical_numel         (u64)
//     26      8       payload_nbytes        (u64)
//     34      8*rank  shape[]               (i64)
//     34+8r   8*rank  stride[]              (i64)
//     34+16r  8       storage_offset        (i64)
//             pad     -> header_size = 48 + 16*rank
//     header_size     payload
//
// `flags` (offset 10) and `logical_numel` (offset 18) are deliberately not
// naturally aligned — the field order follows the spec. Every field is
// therefore read with an explicit byte copy rather than a struct cast, which
// is both portable and free of undefined behaviour.
//
// Usage:
//
//     auto t = inferref::ReadIRTensor("q_embed.irtensor");
//     std::vector<float> values = t.AsFloat32();

#ifndef INFERREF_IRTENSOR_HPP
#define INFERREF_IRTENSOR_HPP

#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace inferref
{

#ifndef INFERREF_ERROR_DEFINED
#define INFERREF_ERROR_DEFINED
// Base exception class for all InferRef C++ SDK errors.
class Error : public std::runtime_error
{
public:
    explicit Error(const std::string &what) : std::runtime_error(what) {}
};
#endif // INFERREF_ERROR_DEFINED

// Exception thrown for invalid .irtensor headers, payloads, dtypes, or I/O.
class IRTensorError : public Error
{
public:
    explicit IRTensorError(const std::string &what) : Error(what) {}
};

// Stable dtype codes, frozen at format version 0.1.
// Mirrors inferref/ir/dtypes.py — never renumber, only append.
enum class DataType : std::uint16_t
{
    kInvalid = 0,
    kBool = 1,
    kInt8 = 2,
    kInt16 = 3,
    kInt32 = 4,
    kInt64 = 5,
    kUInt8 = 6,
    kUInt16 = 7,
    kUInt32 = 8,
    kUInt64 = 9,
    kFloat16 = 10,
    kBFloat16 = 11,
    kFloat32 = 12,
    kFloat64 = 13,
    kComplex64 = 14,
    kComplex128 = 15,
    kFloat8E4M3FN = 16,
    kFloat8E5M2 = 17,
    kInt4 = 18,
    kUInt4 = 19,
    kInt2 = 20,
    kUInt2 = 21,
};

// Return the canonical lowercase name string for `dtype` (or "invalid").
inline const char *DataTypeName(DataType dtype)
{
    switch (dtype)
    {
    case DataType::kBool: return "bool";
    case DataType::kInt8: return "int8";
    case DataType::kInt16: return "int16";
    case DataType::kInt32: return "int32";
    case DataType::kInt64: return "int64";
    case DataType::kUInt8: return "uint8";
    case DataType::kUInt16: return "uint16";
    case DataType::kUInt32: return "uint32";
    case DataType::kUInt64: return "uint64";
    case DataType::kFloat16: return "float16";
    case DataType::kBFloat16: return "bfloat16";
    case DataType::kFloat32: return "float32";
    case DataType::kFloat64: return "float64";
    case DataType::kComplex64: return "complex64";
    case DataType::kComplex128: return "complex128";
    case DataType::kFloat8E4M3FN: return "float8_e4m3fn";
    case DataType::kFloat8E5M2: return "float8_e5m2";
    case DataType::kInt4: return "int4";
    case DataType::kUInt4: return "uint4";
    case DataType::kInt2: return "int2";
    case DataType::kUInt2: return "uint2";
    default: return "invalid";
    }
}

// Return the byte width of one element for byte-addressable dtypes, or 0 for
// sub-byte packed and invalid dtypes.
inline std::size_t DataTypeSize(DataType dtype)
{
    switch (dtype)
    {
    case DataType::kBool:
    case DataType::kInt8:
    case DataType::kUInt8:
    case DataType::kFloat8E4M3FN:
    case DataType::kFloat8E5M2: return 1;
    case DataType::kInt16:
    case DataType::kUInt16:
    case DataType::kFloat16:
    case DataType::kBFloat16: return 2;
    case DataType::kInt32:
    case DataType::kUInt32:
    case DataType::kFloat32: return 4;
    case DataType::kInt64:
    case DataType::kUInt64:
    case DataType::kFloat64:
    case DataType::kComplex64: return 8;
    case DataType::kComplex128: return 16;
    default: return 0;
    }
}

// flags bit 0: payload is in canonical logical contiguous order (IR §20).
inline constexpr std::uint32_t kFlagCanonicalContiguous = 1u << 0;

// Format version for standard byte-aligned .irtensor payloads.
inline constexpr std::uint16_t kTensorFormatVersion = 1;
// Format version for sub-byte packed (int4/uint4/int2/uint2) .irtensor payloads.
inline constexpr std::uint16_t kPackedTensorFormatVersion = 2;

// Return true when `dtype` uses sub-byte packed storage (int4, uint4, int2, uint2).
inline bool IsPacked(DataType dtype)
{
    return dtype == DataType::kInt4 || dtype == DataType::kUInt4 ||
           dtype == DataType::kInt2 || dtype == DataType::kUInt2;
}

// DataTypeSize deliberately returns zero for sub-byte types: no fractional
// byte size or misleading one-byte physical size is exposed.
inline std::size_t DataTypeBits(DataType dtype)
{
    if (dtype == DataType::kInt2 || dtype == DataType::kUInt2) return 2;
    if (dtype == DataType::kInt4 || dtype == DataType::kUInt4) return 4;
    return 8 * DataTypeSize(dtype);
}

// Compute the required payload byte length for `numel` elements of `dtype`.
// Throws IRTensorError on unknown dtype or arithmetic overflow.
inline std::uint64_t PayloadSize(DataType dtype, std::uint64_t numel)
{
    if (IsPacked(dtype))
    {
        const std::size_t bits = DataTypeBits(dtype);
        if (numel > (std::numeric_limits<std::uint64_t>::max() - 7) / bits)
            throw IRTensorError("unknown dtype or payload size overflow");
        return (numel * bits + 7) / 8;
    }
    const auto size = DataTypeSize(dtype);
    if (!size || numel > std::numeric_limits<std::uint64_t>::max() / size)
        throw IRTensorError("unknown dtype or payload size overflow");
    return numel * size;
}

// Mask of unused high bits in the final packed byte (0 for a full byte).
// Mirrors packed_tail_mask in inferref/ir/dtypes.py.
inline std::uint8_t PackedTailMask(DataType dtype, std::uint64_t numel)
{
    if (!IsPacked(dtype)) return 0;
    const std::uint64_t bits = DataTypeBits(dtype);
    const std::uint64_t per_byte = 8 / bits;
    const std::uint64_t remainder = numel % per_byte;
    if (remainder == 0) return 0;
    return static_cast<std::uint8_t>((0xFFu << (bits * remainder)) & 0xFFu);
}

// Return the diagnostic message for non-zero unused tail bits in a packed payload.
inline const char *PackedTailError(DataType dtype)
{
    return DataTypeBits(dtype) == 4 ? "unused high nibble must be zero"
                                    : "unused high tail bits must be zero";
}

// IEEE-754 round-to-nearest-even encoders shared by native engines and tests.
inline std::uint16_t EncodeFloat16(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exponent = (bits >> 23) & 0xffu;
    const std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu)
    {
        if (mantissa == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
        std::uint32_t payload = (mantissa >> 13) | 0x0200u;
        return static_cast<std::uint16_t>(sign | 0x7c00u | (payload & 0x03ffu));
    }

    int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (half_exponent <= 0)
    {
        if (half_exponent < -10) return static_cast<std::uint16_t>(sign);
        const std::uint32_t significand = mantissa | 0x800000u;
        const int shift = 14 - half_exponent;
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder = significand & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t rounded_mantissa = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded_mantissa & 1u)))
    {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x0400u)
        {
            rounded_mantissa = 0;
            ++half_exponent;
            if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10) | rounded_mantissa);
}

// Encode a float32 value to bfloat16 using IEEE-754 round-to-nearest-even.
inline std::uint16_t EncodeBFloat16(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0)
        return 0x7fc0u;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

namespace detail
{

inline float ComputeFloat8Value(std::uint8_t bits, DataType dtype)
{
    const int mantissa_bits = dtype == DataType::kFloat8E4M3FN ? 3 : 2;
    const int bias = dtype == DataType::kFloat8E4M3FN ? 7 : 15;
    const int magnitude = bits & 0x7f;
    const int exponent = magnitude >> mantissa_bits;
    const int mantissa = magnitude & ((1 << mantissa_bits) - 1);
    float value;
    if ((dtype == DataType::kFloat8E4M3FN && magnitude == 0x7f) ||
        (dtype == DataType::kFloat8E5M2 && magnitude > 0x7c))
        value = std::numeric_limits<float>::quiet_NaN();
    else if (dtype == DataType::kFloat8E5M2 && magnitude == 0x7c)
        value = std::numeric_limits<float>::infinity();
    else if (exponent == 0)
        value = std::ldexp(static_cast<float>(mantissa), 1 - bias - mantissa_bits);
    else
        value = std::ldexp(static_cast<float>((1 << mantissa_bits) + mantissa),
                           exponent - bias - mantissa_bits);
    return std::copysign(value, bits & 0x80 ? -1.0f : 1.0f);
}

template <DataType Dtype>
inline const std::array<float, 256> &Float8LookupTable()
{
    static const std::array<float, 256> table = []() {
        std::array<float, 256> entries{};
        for (std::size_t i = 0; i < 256; ++i)
            entries[i] = ComputeFloat8Value(static_cast<std::uint8_t>(i), Dtype);
        return entries;
    }();
    return table;
}

inline const std::array<float, 256> &Float8LookupTable(DataType dtype)
{
    if (dtype == DataType::kFloat8E4M3FN)
        return Float8LookupTable<DataType::kFloat8E4M3FN>();
    if (dtype == DataType::kFloat8E5M2)
        return Float8LookupTable<DataType::kFloat8E5M2>();
    throw IRTensorError("DecodeFloat8 requires a supported FP8 dtype");
}

inline constexpr std::array<float, 16> kInt4LookupTable = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f};

inline constexpr std::array<float, 16> kUInt4LookupTable = {
    0.0f, 1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f};

inline constexpr std::array<float, 4> kInt2LookupTable = {
    0.0f, 1.0f, -2.0f, -1.0f};

inline constexpr std::array<float, 4> kUInt2LookupTable = {
    0.0f, 1.0f, 2.0f, 3.0f};

inline float DecodeBFloat16(std::uint16_t raw)
{
    const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline float DecodeHalf(std::uint16_t half)
{
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
    const std::uint32_t exponent = (half >> 10) & 0x1Fu;
    const std::uint32_t mantissa = half & 0x3FFu;
    std::uint32_t bits = 0;

    if (exponent == 0)
    {
        if (mantissa != 0)
        {
            // Subnormal: renormalise into a float32 normal.
            std::uint32_t shift = 0;
            std::uint32_t value = mantissa;
            while ((value & 0x400u) == 0)
            {
                value <<= 1;
                ++shift;
            }
            value &= 0x3FFu;
            bits = sign | ((127 - 15 - shift) << 23) | (value << 13);
        }
        else
        {
            bits = sign;
        }
    }
    else if (exponent == 0x1Fu)
    {
        bits = sign | 0x7F800000u | (mantissa << 13);
    }
    else
    {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void Unpack4BitToFloat(const std::uint8_t *src, std::size_t count,
                              const std::array<float, 16> &lut, float *out)
{
    const std::size_t full_bytes = count >> 1;
    for (std::size_t b = 0; b < full_bytes; ++b)
    {
        const std::uint8_t byte = src[b];
        const std::size_t base = b << 1;
        out[base] = lut[byte & 0x0Fu];
        out[base + 1] = lut[byte >> 4];
    }
    if ((count & 1u) != 0)
    {
        out[count - 1] = lut[src[full_bytes] & 0x0Fu];
    }
}

inline void Unpack2BitToFloat(const std::uint8_t *src, std::size_t count,
                              const std::array<float, 4> &lut, float *out)
{
    const std::size_t full_bytes = count >> 2;
    for (std::size_t b = 0; b < full_bytes; ++b)
    {
        const std::uint8_t byte = src[b];
        const std::size_t base = b << 2;
        out[base] = lut[byte & 0x03u];
        out[base + 1] = lut[(byte >> 2) & 0x03u];
        out[base + 2] = lut[(byte >> 4) & 0x03u];
        out[base + 3] = lut[byte >> 6];
    }
    const std::size_t rem = count & 3u;
    if (rem != 0)
    {
        const std::uint8_t byte = src[full_bytes];
        const std::size_t base = full_bytes << 2;
        for (std::size_t k = 0; k < rem; ++k)
        {
            out[base + k] = lut[(byte >> (2 * k)) & 0x03u];
        }
    }
}

} // namespace detail

// Native FP8 decoding only: no scale/zero-point or FNUZ reinterpretation.
inline float DecodeFloat8(std::uint8_t bits, DataType dtype)
{
    return detail::Float8LookupTable(dtype)[bits];
}

// One decoded .irtensor. Owns its payload bytes.
class IRTensor
{
public:
    DataType dtype = DataType::kInvalid;
    std::vector<std::int64_t> shape;
    // The *reference* tensor's stride. It describes the original layout for
    // debugging (SPEC §29); it does NOT describe `data`, which is canonical
    // contiguous.
    std::vector<std::int64_t> stride;
    std::int64_t storage_offset = 0;
    std::uint32_t flags = kFlagCanonicalContiguous;
    std::vector<std::byte> data;

    std::size_t Rank() const { return shape.size(); }

    std::int64_t Numel() const
    {
        std::int64_t total = 1;
        for (std::int64_t dim : shape)
        {
            total *= dim;
        }
        return total;
    }

    bool IsCanonicalContiguous() const
    {
        return (flags & kFlagCanonicalContiguous) != 0;
    }

    // Typed view over the payload. Validates both byte width and numeric
    // category compatibility with `dtype`, throwing IRTensorError on mismatch.
    template <typename T>
    const T *TypedData() const
    {
        using U = typename std::remove_cv<T>::type;
        if (sizeof(U) != DataTypeSize(dtype))
        {
            throw IRTensorError(
                std::string("element size mismatch: tensor is ") + DataTypeName(dtype));
        }
        if (!IsCompatibleTypedData<U>(dtype))
        {
            throw IRTensorError(
                std::string("element type mismatch: tensor is ") + DataTypeName(dtype));
        }
        return reinterpret_cast<const T *>(data.data());
    }

    // Widen to float, decoding float16/bfloat16 in software so an engine can
    // compare reduced-precision tensors without a half-float library.
    std::vector<float> AsFloat32() const
    {
        const std::int64_t count = Numel();
        std::vector<float> out(static_cast<std::size_t>(count));
        switch (dtype)
        {
        case DataType::kInt4:
        case DataType::kUInt4:
        case DataType::kInt2:
        case DataType::kUInt2:
        {
            if (data.size() != PayloadSize(dtype, static_cast<std::uint64_t>(count)))
                throw IRTensorError("packed payload size mismatch");
            if (const auto tail_mask = PackedTailMask(
                    dtype, static_cast<std::uint64_t>(count));
                tail_mask != 0 &&
                (static_cast<std::uint8_t>(data.back()) & tail_mask) != 0)
                throw IRTensorError(PackedTailError(dtype));
            const auto *src = reinterpret_cast<const std::uint8_t *>(data.data());
            const auto n = static_cast<std::size_t>(count);
            if (dtype == DataType::kInt4)
                detail::Unpack4BitToFloat(src, n, detail::kInt4LookupTable, out.data());
            else if (dtype == DataType::kUInt4)
                detail::Unpack4BitToFloat(src, n, detail::kUInt4LookupTable, out.data());
            else if (dtype == DataType::kInt2)
                detail::Unpack2BitToFloat(src, n, detail::kInt2LookupTable, out.data());
            else
                detail::Unpack2BitToFloat(src, n, detail::kUInt2LookupTable, out.data());
            break;
        }
        case DataType::kFloat8E4M3FN:
        case DataType::kFloat8E5M2:
        {
            const auto &lut = detail::Float8LookupTable(dtype);
            const auto *src = reinterpret_cast<const std::uint8_t *>(data.data());
            const auto n = static_cast<std::size_t>(count);
            for (std::size_t i = 0; i < n; ++i)
            {
                out[i] = lut[src[i]];
            }
            break;
        }
        case DataType::kFloat32:
        {
            if (!data.empty())
            {
                std::memcpy(out.data(), data.data(), data.size());
            }
            break;
        }
        case DataType::kFloat64:
        {
            const auto *src = reinterpret_cast<const double *>(data.data());
            for (std::int64_t i = 0; i < count; ++i)
            {
                out[static_cast<std::size_t>(i)] = static_cast<float>(src[i]);
            }
            break;
        }
        case DataType::kBFloat16:
        {
            // bfloat16 is the high 16 bits of a float32.
            const auto *src = reinterpret_cast<const std::uint16_t *>(data.data());
            for (std::int64_t i = 0; i < count; ++i)
            {
                out[static_cast<std::size_t>(i)] = detail::DecodeBFloat16(src[i]);
            }
            break;
        }
        case DataType::kFloat16:
        {
            const auto *src = reinterpret_cast<const std::uint16_t *>(data.data());
            for (std::int64_t i = 0; i < count; ++i)
            {
                out[static_cast<std::size_t>(i)] = detail::DecodeHalf(src[i]);
            }
            break;
        }
        case DataType::kInt8:
            ConvertIntegral<std::int8_t>(out, count);
            break;
        case DataType::kInt16:
            ConvertIntegral<std::int16_t>(out, count);
            break;
        case DataType::kInt32:
            ConvertIntegral<std::int32_t>(out, count);
            break;
        case DataType::kInt64:
            ConvertIntegral<std::int64_t>(out, count);
            break;
        case DataType::kUInt8:
        case DataType::kBool:
            ConvertIntegral<std::uint8_t>(out, count);
            break;
        case DataType::kUInt16:
            ConvertIntegral<std::uint16_t>(out, count);
            break;
        case DataType::kUInt32:
            ConvertIntegral<std::uint32_t>(out, count);
            break;
        case DataType::kUInt64:
            ConvertIntegral<std::uint64_t>(out, count);
            break;
        default:
            throw IRTensorError(
                std::string("cannot widen dtype ") + DataTypeName(dtype) + " to float32");
        }
        return out;
    }

    std::string ShapeString() const
    {
        std::string out = "[";
        for (std::size_t i = 0; i < shape.size(); ++i)
        {
            if (i != 0)
            {
                out += ", ";
            }
            out += std::to_string(shape[i]);
        }
        return out + "]";
    }

    std::string StrideString() const
    {
        std::string out = "[";
        for (std::size_t i = 0; i < stride.size(); ++i)
        {
            if (i != 0)
            {
                out += ", ";
            }
            out += std::to_string(stride[i]);
        }
        return out + "]";
    }

private:
    template <typename U>
    static bool IsCompatibleTypedData(DataType dtype)
    {
        constexpr bool is_bool = std::is_same<U, bool>::value;
        constexpr bool is_int = std::is_integral<U>::value && !is_bool;
        constexpr bool is_signed_int = is_int && std::is_signed<U>::value;
        constexpr bool is_unsigned_int = is_int && std::is_unsigned<U>::value;
        constexpr bool is_fp = std::is_floating_point<U>::value;

        switch (dtype)
        {
        case DataType::kBool:
            return is_bool || (is_unsigned_int && sizeof(U) == 1);
        case DataType::kInt8:
            return is_signed_int && sizeof(U) == 1;
        case DataType::kInt16:
            return is_signed_int && sizeof(U) == 2;
        case DataType::kInt32:
            return is_signed_int && sizeof(U) == 4;
        case DataType::kInt64:
            return is_signed_int && sizeof(U) == 8;
        case DataType::kUInt8:
            return is_unsigned_int && sizeof(U) == 1;
        case DataType::kUInt16:
            return is_unsigned_int && sizeof(U) == 2;
        case DataType::kUInt32:
            return is_unsigned_int && sizeof(U) == 4;
        case DataType::kUInt64:
            return is_unsigned_int && sizeof(U) == 8;
        case DataType::kFloat32:
            return is_fp && sizeof(U) == 4;
        case DataType::kFloat64:
            return is_fp && sizeof(U) == 8;
        case DataType::kFloat16:
        case DataType::kBFloat16:
            // C++17 has no standard 16-bit float; allow raw uint16 storage or a
            // 2-byte custom float wrapper, rejecting signed integers.
            return (is_unsigned_int && sizeof(U) == 2) ||
                   (!std::is_integral<U>::value && !is_fp && sizeof(U) == 2);
        case DataType::kFloat8E4M3FN:
        case DataType::kFloat8E5M2:
            // Allow raw uint8 storage or a 1-byte custom float wrapper.
            return (is_unsigned_int && sizeof(U) == 1) ||
                   (!std::is_integral<U>::value && !is_fp && sizeof(U) == 1);
        case DataType::kComplex64:
            return !std::is_integral<U>::value && !is_fp && sizeof(U) == 8;
        case DataType::kComplex128:
            return !std::is_integral<U>::value && !is_fp && sizeof(U) == 16;
        default:
            return false;
        }
    }

    template <typename T>
    void ConvertIntegral(std::vector<float> &out, std::int64_t count) const
    {
        const auto *src = reinterpret_cast<const T *>(data.data());
        for (std::int64_t i = 0; i < count; ++i)
        {
            out[static_cast<std::size_t>(i)] = static_cast<float>(src[i]);
        }
    }

    static float DecodeHalf(std::uint16_t half)
    {
        return detail::DecodeHalf(half);
    }
};

namespace detail
{

// Read a little-endian integer at `offset`. Explicit byte assembly keeps this
// correct on big-endian hosts and free of alignment assumptions.
template <typename T>
inline T ReadLE(const std::byte *buffer, std::size_t offset)
{
    typename std::make_unsigned<T>::type value = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i)
    {
        value |= static_cast<typename std::make_unsigned<T>::type>(
                     static_cast<std::uint8_t>(buffer[offset + i]))
                 << (8 * i);
    }
    T out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

inline constexpr std::size_t kFixedHeaderSize = 34;

inline std::size_t HeaderSizeForRank(std::size_t rank)
{
    const std::size_t fixed = kFixedHeaderSize + 16 * rank + 8;
    return (fixed + 7) / 8 * 8;
}

struct ParsedFixedHeader
{
    std::uint16_t header_size = 0;
    std::uint16_t rank = 0;
    DataType dtype = DataType::kInvalid;
    std::uint32_t flags = 0;
    std::uint64_t numel = 0;
    std::uint64_t payload_nbytes = 0;
};

inline ParsedFixedHeader ParseFixedHeader(const std::byte *buffer, std::uint64_t total_size)
{
    if (total_size < kFixedHeaderSize)
    {
        throw IRTensorError("file too short to be an .irtensor");
    }
    if (std::memcmp(buffer, "IRTN", 4) != 0)
    {
        throw IRTensorError("bad magic: not an .irtensor file");
    }

    const auto version = ReadLE<std::uint16_t>(buffer, 4);
    if (version != kTensorFormatVersion && version != kPackedTensorFormatVersion)
    {
        throw IRTensorError("unsupported .irtensor version " + std::to_string(version));
    }

    ParsedFixedHeader parsed;
    parsed.header_size = ReadLE<std::uint16_t>(buffer, 6);
    const auto dtype_code = ReadLE<std::uint16_t>(buffer, 8);
    parsed.flags = ReadLE<std::uint32_t>(buffer, 10);
    parsed.rank = ReadLE<std::uint16_t>(buffer, 14);
    parsed.numel = ReadLE<std::uint64_t>(buffer, 18);
    parsed.payload_nbytes = ReadLE<std::uint64_t>(buffer, 26);

    if (parsed.header_size != HeaderSizeForRank(parsed.rank))
    {
        throw IRTensorError("header_size does not match rank");
    }
    if (total_size < parsed.header_size || parsed.payload_nbytes > total_size - parsed.header_size)
    {
        throw IRTensorError("truncated .irtensor payload");
    }

    parsed.dtype = static_cast<DataType>(dtype_code);
    if (DataTypeBits(parsed.dtype) == 0)
    {
        throw IRTensorError("unknown dtype code " + std::to_string(dtype_code));
    }
    if (version != (IsPacked(parsed.dtype) ? kPackedTensorFormatVersion : kTensorFormatVersion))
        throw IRTensorError("dtype and tensor format version disagree");
    if (ReadLE<std::uint16_t>(buffer, 16) != 0 || !(parsed.flags & kFlagCanonicalContiguous))
        throw IRTensorError("invalid reserved field or noncanonical payload");
    if (PayloadSize(parsed.dtype, parsed.numel) != parsed.payload_nbytes)
    {
        throw IRTensorError("payload_nbytes inconsistent with numel and dtype");
    }
    return parsed;
}

inline IRTensor ParseVariableHeader(const ParsedFixedHeader &fixed, const std::byte *var_header)
{
    IRTensor tensor;
    tensor.dtype = fixed.dtype;
    tensor.flags = fixed.flags;
    tensor.shape.resize(fixed.rank);
    tensor.stride.resize(fixed.rank);

    std::size_t offset = 0;
    for (std::uint16_t i = 0; i < fixed.rank; ++i, offset += 8)
    {
        tensor.shape[i] = ReadLE<std::int64_t>(var_header, offset);
    }
    for (std::uint16_t i = 0; i < fixed.rank; ++i, offset += 8)
    {
        tensor.stride[i] = ReadLE<std::int64_t>(var_header, offset);
    }
    tensor.storage_offset = ReadLE<std::int64_t>(var_header, offset);

    std::uint64_t shape_numel = 1;
    for (const auto dim : tensor.shape)
    {
        if (dim < 0 || (dim && shape_numel > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / static_cast<std::uint64_t>(dim)))
            throw IRTensorError("negative dimension or shape product overflow");
        shape_numel *= static_cast<std::uint64_t>(dim);
    }
    if (shape_numel != fixed.numel) throw IRTensorError("shape product differs from logical numel");
    return tensor;
}

} // namespace detail

// Decode an .irtensor from a memory buffer.
inline IRTensor DecodeIRTensor(const std::byte *buffer, std::size_t size)
{
    const auto fixed = detail::ParseFixedHeader(buffer, static_cast<std::uint64_t>(size));
    IRTensor tensor = detail::ParseVariableHeader(fixed, buffer + detail::kFixedHeaderSize);
    if (const auto tail_mask = PackedTailMask(tensor.dtype, fixed.numel);
        tail_mask != 0 &&
        (static_cast<std::uint8_t>(buffer[fixed.header_size + fixed.payload_nbytes - 1]) & tail_mask))
        throw IRTensorError(PackedTailError(tensor.dtype));

    tensor.data.resize(static_cast<std::size_t>(fixed.payload_nbytes));
    if (fixed.payload_nbytes != 0)
    {
        std::memcpy(tensor.data.data(), buffer + fixed.header_size,
                    static_cast<std::size_t>(fixed.payload_nbytes));
    }
    return tensor;
}

// Read an .irtensor from disk directly into tensor.data without buffering the
// entire file in a temporary copy.
inline IRTensor ReadIRTensor(const std::string &path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream)
    {
        throw IRTensorError("cannot open " + path);
    }
    const std::streampos end_pos = stream.tellg();
    if (end_pos < 0)
    {
        throw IRTensorError("cannot read " + path);
    }
    const auto file_size = static_cast<std::uint64_t>(end_pos);
    if (file_size < detail::kFixedHeaderSize)
    {
        throw IRTensorError(path + ": file too short to be an .irtensor");
    }
    stream.seekg(0, std::ios::beg);

    std::array<std::byte, detail::kFixedHeaderSize> fixed_header{};
    if (!stream.read(reinterpret_cast<char *>(fixed_header.data()),
                     static_cast<std::streamsize>(detail::kFixedHeaderSize)))
    {
        throw IRTensorError("cannot read " + path);
    }

    detail::ParsedFixedHeader fixed;
    try
    {
        fixed = detail::ParseFixedHeader(fixed_header.data(), file_size);
    }
    catch (const IRTensorError &error)
    {
        throw IRTensorError(path + ": " + error.what());
    }
    const std::size_t var_header_size =
        static_cast<std::size_t>(fixed.header_size) - detail::kFixedHeaderSize;

    std::array<std::byte, 256> small_var_header{};
    std::vector<std::byte> large_var_header;
    std::byte *var_header_ptr = small_var_header.data();
    if (var_header_size > small_var_header.size())
    {
        large_var_header.resize(var_header_size);
        var_header_ptr = large_var_header.data();
    }
    if (!stream.read(reinterpret_cast<char *>(var_header_ptr),
                     static_cast<std::streamsize>(var_header_size)))
    {
        throw IRTensorError("cannot read " + path);
    }

    IRTensor tensor;
    try
    {
        tensor = detail::ParseVariableHeader(fixed, var_header_ptr);
    }
    catch (const IRTensorError &error)
    {
        throw IRTensorError(path + ": " + error.what());
    }
    tensor.data.resize(static_cast<std::size_t>(fixed.payload_nbytes));
    if (fixed.payload_nbytes != 0 &&
        !stream.read(reinterpret_cast<char *>(tensor.data.data()),
                     static_cast<std::streamsize>(fixed.payload_nbytes)))
    {
        throw IRTensorError("cannot read " + path);
    }
    if (const auto tail_mask = PackedTailMask(tensor.dtype, fixed.numel);
        tail_mask != 0 &&
        (static_cast<std::uint8_t>(tensor.data.back()) & tail_mask))
    {
        throw IRTensorError(path + ": " + PackedTailError(tensor.dtype));
    }
    return tensor;
}

// Write an .irtensor, so an engine can emit results in the InferRef output
// protocol (SPEC §22) without linking anything.
inline void WriteIRTensor(const std::string &path, const IRTensor &tensor)
{
    const std::size_t rank = tensor.shape.size();
    if (tensor.stride.size() != rank)
    {
        throw IRTensorError("shape and stride rank differ");
    }
    const std::size_t header_size = detail::HeaderSizeForRank(rank);
    std::vector<std::byte> header(header_size, std::byte{0});

    auto write_le = [&header](std::size_t offset, std::uint64_t value, std::size_t width) {
        for (std::size_t i = 0; i < width; ++i)
        {
            header[offset + i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFu);
        }
    };

    std::memcpy(header.data(), "IRTN", 4);
    write_le(4, IsPacked(tensor.dtype) ? kPackedTensorFormatVersion : kTensorFormatVersion, 2);
    write_le(6, header_size, 2);
    write_le(8, static_cast<std::uint16_t>(tensor.dtype), 2);
    write_le(10, tensor.flags, 4);
    write_le(14, rank, 2);
    write_le(16, 0, 2);

    std::uint64_t numel = 1;
    for (std::int64_t dim : tensor.shape)
    {
        if (dim < 0 || (dim && numel > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / static_cast<std::uint64_t>(dim)))
            throw IRTensorError("negative dimension or shape product overflow");
        numel *= static_cast<std::uint64_t>(dim);
    }
    if (tensor.data.size() != PayloadSize(tensor.dtype, numel))
        throw IRTensorError("payload size differs from shape and dtype");
    if (const auto tail_mask = PackedTailMask(tensor.dtype, numel);
        tail_mask != 0 &&
        (static_cast<std::uint8_t>(tensor.data.back()) & tail_mask))
        throw IRTensorError(PackedTailError(tensor.dtype));
    write_le(18, numel, 8);
    write_le(26, tensor.data.size(), 8);

    std::size_t offset = detail::kFixedHeaderSize;
    for (std::size_t i = 0; i < rank; ++i, offset += 8)
    {
        write_le(offset, static_cast<std::uint64_t>(tensor.shape[i]), 8);
    }
    for (std::size_t i = 0; i < rank; ++i, offset += 8)
    {
        write_le(offset, static_cast<std::uint64_t>(tensor.stride[i]), 8);
    }
    write_le(offset, static_cast<std::uint64_t>(tensor.storage_offset), 8);

    std::ofstream stream(path, std::ios::binary);
    if (!stream)
    {
        throw IRTensorError("cannot open " + path + " for writing");
    }
    stream.write(reinterpret_cast<const char *>(header.data()),
                 static_cast<std::streamsize>(header.size()));
    stream.write(reinterpret_cast<const char *>(tensor.data.data()),
                 static_cast<std::streamsize>(tensor.data.size()));
    if (!stream)
    {
        throw IRTensorError("cannot write " + path);
    }
}

} // namespace inferref

#endif // INFERREF_IRTENSOR_HPP
