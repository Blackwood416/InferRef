// Explicit quantization descriptors and the float32 reference dequantizer.
//
// Testcase format 0.4 attaches a QuantizationSpec to a value and stores the
// referenced scale, zero-point, and codebook tensors as ordinary immutable
// parameters.  This header parses that descriptor strictly (mirroring
// inferref/quantization/spec.py) and reconstructs logical float32 values for
// affine-int8/v1, affine-int4/v1, affine-uint4/v1, mlx-affine-uint2/v1,
// mlx-affine-uint3/v1, mlx-affine-uint4/v1, mlx-affine-uint5/v1,
// mlx-affine-uint6/v1, mlx-affine-uint8/v1, mlx-mxfp4/v1, mlx-mxfp8/v1,
// mlx-nvfp4/v1, nf4/v1, lut-q2/v1, lut-q4/v1, scaled-fp8-e4m3fn/v1, and
// scaled-fp8-e5m2/v1.
//
// The arithmetic order matches inferref/quantization/reference.py,
// inferref/quantization/nf4.py, inferref/quantization/lut.py, and
// inferref/quantization/kv_cache.py exactly: affine is
// ``(float32(code) - zero_point) * scale``, MLX affine is
// ``float32(code) * scale + bias`` with float32/float16/bfloat16 parameters,
// MLX microscaling is ``fp4_or_fp8_code * scale`` (with nvfp4 optional
// ``fp4 * (scale * (global_scale / 2688.0f))``), codebook schemes are
// ``codebook[index] * scale[flat_index / group_size]``, and scaled FP8 is
// ``DecodeFloat8(code) * scale`` with per_tensor/per_axis/per_group/per_block
// scale broadcasting; all in float32. Unrepresentable (infinite) results are
// rejected rather than returned, like the Python reference's
// ``errstate(over="raise")``.
//
// Header-only and dependency-free: only the C++ standard library and the
// InferRef JSON/IRTensor headers are used.

#ifndef INFERREF_QUANTIZATION_HPP
#define INFERREF_QUANTIZATION_HPP

#include <inferref/irtensor.hpp>
#include <inferref/json.hpp>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace inferref
{

// Exception thrown when quantization descriptor validation or dequantization fails.
class QuantizationError : public Error
{
public:
    explicit QuantizationError(const std::string &what)
        : Error(what) {}
};

// Format tag required in quantization descriptor JSON objects.
inline constexpr const char *kQuantizationFormat = "inferref-quantization";
// Supported quantization descriptor schema version.
inline constexpr const char *kQuantizationFormatVersion = "1.0";
// Canonical codebook identity string required for NF4 descriptors.
inline constexpr const char *kNf4CodebookIdentity = "bitsandbytes-nf4/v1";

// The exact bitsandbytes-nf4/v1 table as float32 bit patterns.  The Python
// reference rejects any other codebook, so the native reader validates the
// identity by bits rather than by decimal text.
inline constexpr std::uint32_t kNf4CodebookBits[16] = {
    0xbf800000u, 0xbf3239b1u, 0xbf066b30u, 0xbeca32a0u,
    0xbe91a24du, 0xbe3d353fu, 0xbdba7871u, 0x00000000u,
    0x3da2faffu, 0x3e24cae3u, 0x3e7c04ddu, 0x3ead033au,
    0x3ee1a4b8u, 0x3f1007abu, 0x3f3913b3u, 0x3f800000u,
};

// Complete MLX affine family (0.14.3): all six bit widths share the
// ``q * scale + bias`` semantics, with uint2/uint4 packed storage and uint8
// storage for 3/5/6/8-bit codes.
inline bool IsMlxAffineScheme(const std::string &scheme)
{
    return scheme == "mlx-affine-uint2/v1" ||
           scheme == "mlx-affine-uint3/v1" ||
           scheme == "mlx-affine-uint4/v1" ||
           scheme == "mlx-affine-uint5/v1" ||
           scheme == "mlx-affine-uint6/v1" ||
           scheme == "mlx-affine-uint8/v1";
}

// Largest legal code for an MLX affine scheme: 3, 7, 15, 31, 63, or 255.
inline std::int64_t MlxAffineMaxCode(const std::string &scheme)
{
    if (scheme == "mlx-affine-uint2/v1") return 3;
    if (scheme == "mlx-affine-uint3/v1") return 7;
    if (scheme == "mlx-affine-uint4/v1") return 15;
    if (scheme == "mlx-affine-uint5/v1") return 31;
    if (scheme == "mlx-affine-uint6/v1") return 63;
    if (scheme == "mlx-affine-uint8/v1") return 255;
    throw QuantizationError("scheme '" + scheme + "' is not MLX affine");
}

// MLX microscaling family (0.15): mxfp4/mxfp8 share OCP E8M0 group scales;
// nvfp4 uses FP8 E4M3 group scales and an optional scalar float32 global
// scale.
inline bool IsMlxMicroscalingScheme(const std::string &scheme)
{
    return scheme == "mlx-mxfp4/v1" || scheme == "mlx-mxfp8/v1" ||
           scheme == "mlx-nvfp4/v1";
}

// Exact FP4 E2M1 code table; code 8 is signed zero (``-0.0f``).
inline constexpr float FP4_E2M1_TABLE[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Decode one OCP E8M0 scale byte to its exact float32 value.  ``0xFF`` is
// NaN and throws; ``0`` is the exact subnormal 2**-127 (bits 0x00400000);
// ``1..254`` are ``uint32(byte) << 23``.
inline float DecodeE8M0(std::uint8_t byte)
{
    if (byte == 0xFF)
        throw QuantizationError("E8M0 scale byte 0xFF (NaN) is not allowed");
    const std::uint32_t bits = byte == 0
        ? 0x00400000u
        : static_cast<std::uint32_t>(byte) << 23;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// One validated descriptor.  Presence flags distinguish an explicit null from
// an absent field, matching the Python dataclass's ``None`` semantics.
struct QuantizationSpec
{
    std::string format;
    std::string format_version;
    std::string scheme;
    std::string storage_dtype;
    std::vector<std::int64_t> logical_shape;
    std::int64_t scale_value_id = -1;
    bool has_zero_point = false;
    std::int64_t zero_point_value_id = -1;
    bool has_bias = false;
    std::int64_t bias_value_id = -1;
    bool has_global_scale = false;
    std::int64_t global_scale_value_id = -1;
    bool has_codebook = false;
    std::int64_t codebook_value_id = -1;
    std::string codebook;
    std::string granularity;
    bool has_axis = false;
    std::int64_t axis = 0;
    bool has_group_size = false;
    std::int64_t group_size = 0;
    // Resolved per_block shape for scaled FP8 (empty for other schemes and
    // granularities).  Absent/null per_block wire fields resolve to
    // [1, logical_shape[1]], matching the Python descriptor.
    std::vector<std::int64_t> block_shape;
    std::string compute_dtype;
    std::string rounding;
    std::string saturation;

    bool IsNf4() const { return scheme == "nf4/v1"; }
    bool IsLut() const
    {
        return scheme == "lut-q2/v1" || scheme == "lut-q4/v1";
    }
    bool IsCodebookScheme() const { return IsNf4() || IsLut(); }
    bool IsScaledFp8() const
    {
        return scheme == "scaled-fp8-e4m3fn/v1" ||
               scheme == "scaled-fp8-e5m2/v1";
    }
    bool IsMlxAffine() const
    {
        return IsMlxAffineScheme(scheme);
    }
    bool IsMlxMicroscaling() const
    {
        return IsMlxMicroscalingScheme(scheme);
    }

    // Fixed codebook length for codebook schemes; throws for other schemes.
    std::int64_t CodebookLength() const
    {
        if (scheme == "nf4/v1" || scheme == "lut-q4/v1") return 16;
        if (scheme == "lut-q2/v1") return 4;
        throw QuantizationError("scheme '" + scheme + "' has no codebook");
    }

    // Inclusive range of legal storage codes.
    std::pair<std::int64_t, std::int64_t> CodeRange() const
    {
        if (IsMlxAffine()) return {0, MlxAffineMaxCode(scheme)};
        if (IsMlxMicroscaling())
            return {0, storage_dtype == "uint4" ? 15 : 255};
        if (storage_dtype == "int8") return {-128, 127};
        if (storage_dtype == "int4") return {-8, 7};
        if (storage_dtype == "uint4") return {0, 15};
        if (storage_dtype == "uint8") return {0, 255};
        if (storage_dtype == "int2") return {-2, 1};
        if (storage_dtype == "uint2") return {0, 3};
        if (storage_dtype == "float8_e4m3fn" ||
            storage_dtype == "float8_e5m2")
            return {0, 255};
        throw QuantizationError("unsupported storage_dtype '" + storage_dtype +
                                "'");
    }

    // Dtype of the referenced zero-point tensor (uint8 for unsigned storage).
    std::string ZeroPointDtype() const
    {
        return storage_dtype == "uint4" || storage_dtype == "uint2"
            ? "uint8"
            : "int8";
    }

    // Exact required shape of both scale and (when present) zero point.
    // Codebook schemes use flattened row-major blocks.
    std::vector<std::int64_t> ParameterShape() const
    {
        if (IsCodebookScheme())
        {
            if (!has_group_size || group_size < 1)
                throw QuantizationError("group_size must be an integer >= 1");
            const std::int64_t numel = LogicalNumel();
            return {numel / group_size + (numel % group_size != 0 ? 1 : 0)};
        }
        if (granularity == "per_tensor")
        {
            return {};
        }
        if (granularity == "per_block")
        {
            if (block_shape.size() != 2 || logical_shape.size() != 2)
                throw QuantizationError(
                    "per_block requires rank 2 and a two-element block_shape");
            return {
                (logical_shape[0] + block_shape[0] - 1) / block_shape[0],
                (logical_shape[1] + block_shape[1] - 1) / block_shape[1],
            };
        }
        if (granularity == "per_axis")
        {
            return {logical_shape[static_cast<std::size_t>(axis)]};
        }
        if (IsMlxAffine() || IsMlxMicroscaling())
        {
            if (!has_axis || !has_group_size || group_size < 1 ||
                static_cast<std::size_t>(axis) >= logical_shape.size())
                throw QuantizationError(
                    "MLX affine requires per_group axis and group_size");
            std::vector<std::int64_t> shape = logical_shape;
            shape[static_cast<std::size_t>(axis)] /= group_size;
            return shape;
        }
        std::vector<std::int64_t> shape = logical_shape;
        const std::size_t index = static_cast<std::size_t>(axis);
        shape[index] = (shape[index] + group_size - 1) / group_size;
        return shape;
    }

    // Referenced parameter IDs in canonical order.
    std::vector<std::int64_t> ParameterValueIds() const
    {
        if (IsMlxMicroscaling())
        {
            if (has_global_scale)
                return {scale_value_id, global_scale_value_id};
            return {scale_value_id};
        }
        if (IsMlxAffine())
            return {scale_value_id, bias_value_id};
        if (has_codebook)
            return {scale_value_id, codebook_value_id};
        if (!has_zero_point)
            return {scale_value_id};
        return {scale_value_id, zero_point_value_id};
    }

    std::vector<std::int64_t> Dependencies() const
    {
        return ParameterValueIds();
    }

private:
    std::int64_t LogicalNumel() const
    {
        std::int64_t total = 1;
        for (const std::int64_t dim : logical_shape)
        {
            if (dim != 0 &&
                total > std::numeric_limits<std::int64_t>::max() / dim)
                throw QuantizationError("logical_shape product overflows int64");
            total *= dim;
        }
        return total;
    }
};

// Native storage dtype corresponding to a validated descriptor.
inline DataType StorageDataType(const QuantizationSpec &spec)
{
    if (spec.storage_dtype == "int8") return DataType::kInt8;
    if (spec.storage_dtype == "int4") return DataType::kInt4;
    if (spec.storage_dtype == "uint4") return DataType::kUInt4;
    if (spec.storage_dtype == "uint8") return DataType::kUInt8;
    if (spec.storage_dtype == "int2") return DataType::kInt2;
    if (spec.storage_dtype == "uint2") return DataType::kUInt2;
    if (spec.storage_dtype == "float8_e4m3fn")
        return DataType::kFloat8E4M3FN;
    if (spec.storage_dtype == "float8_e5m2")
        return DataType::kFloat8E5M2;
    throw QuantizationError("unsupported storage_dtype '" + spec.storage_dtype +
                            "'");
}

// Field-wise equality for cross-checking a boundary descriptor against the
// value registry entry it was projected from.
inline bool QuantizationSpecsEqual(const QuantizationSpec &left,
                                   const QuantizationSpec &right)
{
    return left.format == right.format &&
           left.format_version == right.format_version &&
           left.scheme == right.scheme &&
           left.storage_dtype == right.storage_dtype &&
           left.logical_shape == right.logical_shape &&
           left.scale_value_id == right.scale_value_id &&
           left.has_zero_point == right.has_zero_point &&
           left.zero_point_value_id == right.zero_point_value_id &&
           left.has_bias == right.has_bias &&
           left.bias_value_id == right.bias_value_id &&
           left.has_global_scale == right.has_global_scale &&
           left.global_scale_value_id == right.global_scale_value_id &&
           left.has_codebook == right.has_codebook &&
           left.codebook_value_id == right.codebook_value_id &&
           left.codebook == right.codebook &&
           left.granularity == right.granularity &&
           left.has_axis == right.has_axis && left.axis == right.axis &&
           left.has_group_size == right.has_group_size &&
           left.group_size == right.group_size &&
           left.block_shape == right.block_shape &&
           left.compute_dtype == right.compute_dtype &&
           left.rounding == right.rounding &&
           left.saturation == right.saturation;
}

// Equality operator delegating to QuantizationSpecsEqual.
inline bool operator==(const QuantizationSpec &left,
                       const QuantizationSpec &right)
{
    return QuantizationSpecsEqual(left, right);
}

// Inequality operator delegating to !QuantizationSpecsEqual.
inline bool operator!=(const QuantizationSpec &left,
                       const QuantizationSpec &right)
{
    return !QuantizationSpecsEqual(left, right);
}

// Return true if `codebook` is a 16-element float32 tensor bit-identical to
// the canonical bitsandbytes-nf4/v1 lookup table.
inline bool IsNf4Codebook(const IRTensor &codebook){
    if (codebook.dtype != DataType::kFloat32 ||
        codebook.shape != std::vector<std::int64_t>({16}) ||
        codebook.data.size() != 16 * sizeof(float))
        return false;
    const auto *bits = reinterpret_cast<const std::uint32_t *>(codebook.data.data());
    for (std::size_t i = 0; i < 16; ++i)
    {
        if (bits[i] != kNf4CodebookBits[i])
            return false;
    }
    return true;
}

namespace detail
{

inline bool IsIntegerValue(const json::Value &value)
{
    return value.IsNumber() && std::floor(value.number) == value.number &&
           std::fabs(value.number) <= 9007199254740992.0;
}

inline bool IsBlank(const std::string &text)
{
    for (const unsigned char ch : text)
    {
        if (!std::isspace(ch)) return false;
    }
    return true;
}

inline std::int64_t IntegerValue(const json::Value &value, const std::string &what,
                                 std::int64_t minimum)
{
    if (!IsIntegerValue(value) || static_cast<double>(minimum) > value.number)
        throw QuantizationError(what + " must be an integer >= " +
                                std::to_string(minimum));
    return static_cast<std::int64_t>(value.number);
}

inline const json::Value &RequiredField(const json::Value &object,
                                        const std::string &name,
                                        const std::string &context)
{
    if (!object.Has(name))
        throw QuantizationError(context + " is missing field '" + name + "'");
    return object.At(name);
}

inline std::string RequiredString(const json::Value &object, const std::string &name,
                                  const std::string &context)
{
    const json::Value &value = RequiredField(object, name, context);
    if (!value.IsString())
        throw QuantizationError(context + "." + name + " must be a string");
    return value.string;
}

inline bool IsNullField(const json::Value &object, const std::string &name,
                        const std::string &context)
{
    return RequiredField(object, name, context).IsNull();
}

inline std::vector<std::int64_t> IntegerArrayField(const json::Value &value,
                                                  const std::string &what,
                                                  std::int64_t minimum)
{
    if (!value.IsArray())
        throw QuantizationError(what + " must be an array");
    std::vector<std::int64_t> items;
    items.reserve(value.array.size());
    for (const json::Value &item : value.array)
    {
        items.push_back(IntegerValue(item, what + " element", minimum));
    }
    return items;
}

inline std::vector<std::int64_t> ShapeField(const json::Value &value,
                                            const std::string &what)
{
    return IntegerArrayField(value, what, 0);
}

// Rejects descriptors that are missing or carry fields the schema does not
// define.  Extra fields must never be silently ignored.
inline void RequireExactFields(const json::Value &object,
                               const std::vector<std::string> &expected,
                               const std::string &context)
{
    for (const std::string &name : expected)
    {
        if (!object.Has(name))
            throw QuantizationError(context + " is missing field '" + name + "'");
    }
    for (const auto &entry : object.object)
    {
        bool known = false;
        for (const std::string &name : expected)
        {
            if (entry.first == name)
            {
                known = true;
                break;
            }
        }
        if (!known)
            throw QuantizationError(context + " has unknown field '" + entry.first + "'");
    }
}

} // namespace detail

// Parse and validate one quantization descriptor.  Throws QuantizationError.
inline QuantizationSpec ParseQuantizationSpec(const json::Value &value,
                                              const std::string &context = "quantization")
{
    if (!value.IsObject())
        throw QuantizationError(context + " descriptor must be an object");

    const std::string scheme = detail::RequiredString(value, "scheme", context);
    std::vector<std::string> expected = {
        "format", "format_version", "scheme", "storage_dtype", "logical_shape",
        "scale_value_id", "zero_point_value_id", "granularity", "axis",
        "group_size", "compute_dtype", "rounding", "saturation",
    };
    const bool nf4 = scheme == "nf4/v1";
    const bool lut = scheme == "lut-q2/v1" || scheme == "lut-q4/v1";
    const bool fp8 = scheme == "scaled-fp8-e4m3fn/v1" ||
                     scheme == "scaled-fp8-e5m2/v1";
    const bool codebook_scheme = nf4 || lut;
    const bool mlx_affine = IsMlxAffineScheme(scheme);
    const bool mlx_microscaling = IsMlxMicroscalingScheme(scheme);
    if (codebook_scheme)
    {
        expected.push_back("codebook_value_id");
        expected.push_back("codebook");
    }
    if (mlx_affine)
        expected.push_back("bias_value_id");
    if (scheme == "mlx-nvfp4/v1" && value.Has("global_scale_value_id"))
        expected.push_back("global_scale_value_id");
    // block_shape is an optional scaled FP8 wire field: absent and null are
    // both accepted; non-FP8 descriptors still reject it as unknown.
    if (fp8 && value.Has("block_shape"))
        expected.push_back("block_shape");
    detail::RequireExactFields(value, expected, context);

    QuantizationSpec spec;
    spec.format = detail::RequiredString(value, "format", context);
    spec.format_version = detail::RequiredString(value, "format_version", context);
    if (spec.format != kQuantizationFormat ||
        spec.format_version != kQuantizationFormatVersion)
    {
        throw QuantizationError(context +
                                " has an unsupported format or format_version");
    }

    spec.scheme = scheme;
    spec.storage_dtype = detail::RequiredString(value, "storage_dtype", context);
    const std::string expected_dtype = nf4 ? "uint4"
        : scheme == "lut-q2/v1" ? "uint2"
        : scheme == "lut-q4/v1" ? "uint4"
        : scheme == "mlx-affine-uint2/v1" ? "uint2"
        : scheme == "mlx-affine-uint3/v1" ? "uint8"
        : scheme == "mlx-affine-uint4/v1" ? "uint4"
        : scheme == "mlx-affine-uint5/v1" ? "uint8"
        : scheme == "mlx-affine-uint6/v1" ? "uint8"
        : scheme == "mlx-affine-uint8/v1" ? "uint8"
        : scheme == "mlx-mxfp4/v1" ? "uint4"
        : scheme == "mlx-mxfp8/v1" ? "float8_e4m3fn"
        : scheme == "mlx-nvfp4/v1" ? "uint4"
        : scheme == "scaled-fp8-e4m3fn/v1" ? "float8_e4m3fn"
        : scheme == "scaled-fp8-e5m2/v1" ? "float8_e5m2"
        : scheme == "affine-int8/v1" ? "int8"
        : scheme == "affine-int4/v1" ? "int4"
        : scheme == "affine-uint4/v1" ? "uint4"
        : "";
    if (expected_dtype.empty())
        throw QuantizationError("unsupported quantization scheme '" + scheme + "'");
    if (spec.storage_dtype != expected_dtype)
    {
        throw QuantizationError("unsupported storage_dtype '" + spec.storage_dtype +
                                "' for " + scheme);
    }

    spec.compute_dtype = detail::RequiredString(value, "compute_dtype", context);
    spec.rounding = detail::RequiredString(value, "rounding", context);
    spec.saturation = detail::RequiredString(value, "saturation", context);
    const std::string supported_rounding = codebook_scheme ? "none" : "nearest_even";
    const std::string supported_saturation = codebook_scheme ? "none" : "clamp";
    if (spec.compute_dtype != "float32")
    {
        throw QuantizationError(context + " has an unsupported compute_dtype, "
                                "rounding, or saturation policy");
    }
    if (fp8)
    {
        // Scaled FP8 accepts exactly the Wave 1 (nearest_even, clamp) pair
        // and the M3 (none, none) pair.
        if (spec.rounding != "nearest_even" && spec.rounding != "none")
            throw QuantizationError(context + " has an unsupported rounding policy");
        if (spec.saturation != "clamp" && spec.saturation != "none")
            throw QuantizationError(context + " has an unsupported saturation policy");
        if (!((spec.rounding == "nearest_even" && spec.saturation == "clamp") ||
              (spec.rounding == "none" && spec.saturation == "none")))
        {
            throw QuantizationError(
                context + " has an unsupported FP8 rounding/saturation combination");
        }
    }
    else if (spec.rounding != supported_rounding ||
             spec.saturation != supported_saturation)
    {
        throw QuantizationError(context + " has an unsupported compute_dtype, "
                                "rounding, or saturation policy");
    }

    spec.logical_shape = detail::ShapeField(
        detail::RequiredField(value, "logical_shape", context),
        context + ".logical_shape");
    if (fp8)
    {
        for (const std::int64_t dim : spec.logical_shape)
        {
            if (dim < 1)
                throw QuantizationError(
                    "scaled FP8 logical_shape dimensions must be >= 1");
        }
    }
    spec.scale_value_id = detail::IntegerValue(
        detail::RequiredField(value, "scale_value_id", context),
        context + ".scale_value_id", 0);

    spec.has_zero_point =
        !detail::IsNullField(value, "zero_point_value_id", context);
    if (spec.has_zero_point)
    {
        spec.zero_point_value_id = detail::IntegerValue(
            value.At("zero_point_value_id"), context + ".zero_point_value_id", 0);
    }
    spec.has_axis = !detail::IsNullField(value, "axis", context);
    if (spec.has_axis)
        spec.axis = detail::IntegerValue(value.At("axis"), context + ".axis", 0);
    spec.has_group_size = !detail::IsNullField(value, "group_size", context);
    if (spec.has_group_size)
    {
        spec.group_size = detail::IntegerValue(
            value.At("group_size"), context + ".group_size", 1);
    }
    spec.granularity = detail::RequiredString(value, "granularity", context);
    if (fp8 && value.Has("block_shape"))
    {
        const json::Value &block = value.At("block_shape");
        if (!block.IsNull())
        {
            const std::vector<std::int64_t> dims = detail::IntegerArrayField(
                block, context + ".block_shape", 1);
            if (dims.size() != 2)
            {
                throw QuantizationError(
                    context + ".block_shape must be a JSON array of exactly "
                    "two positive integers");
            }
            spec.block_shape = dims;
        }
    }

    if (mlx_affine)
    {
        if (detail::IsNullField(value, "bias_value_id", context))
            throw QuantizationError(context +
                                    ".bias_value_id must be a non-negative integer");
        spec.has_bias = true;
        spec.bias_value_id = detail::IntegerValue(
            value.At("bias_value_id"), context + ".bias_value_id", 0);
        if (spec.has_zero_point)
            throw QuantizationError(
                "MLX affine quantization requires a null zero point");
        if (spec.bias_value_id == spec.scale_value_id)
            throw QuantizationError(
                "scale and bias must have distinct value IDs");
        if (spec.granularity != "per_group")
            throw QuantizationError(
                "MLX affine quantization requires per_group granularity");
        if (!spec.has_axis)
            throw QuantizationError("axis must be an integer >= 0");
        if (static_cast<std::size_t>(spec.axis) >= spec.logical_shape.size())
            throw QuantizationError("axis must be less than the logical rank");
        if (!spec.has_group_size)
            throw QuantizationError("group_size must be an integer >= 1");
        if (spec.group_size != 32 && spec.group_size != 64 &&
            spec.group_size != 128)
            throw QuantizationError(
                "MLX affine group_size must be 32, 64, or 128");
        const std::int64_t axis_length =
            spec.logical_shape[static_cast<std::size_t>(spec.axis)];
        if (axis_length < 1)
            throw QuantizationError(
                "MLX affine logical_shape[axis] must be >= 1");
        if (axis_length % spec.group_size != 0)
            throw QuantizationError(
                "MLX affine logical_shape[axis] must be divisible by group_size");
        return spec;
    }

    if (mlx_microscaling)
    {
        if (spec.has_zero_point)
            throw QuantizationError(
                "MLX microscaling quantization requires a null zero point");
        if (spec.granularity != "per_group")
            throw QuantizationError(
                "MLX microscaling quantization requires per_group granularity");
        if (!spec.has_axis)
            throw QuantizationError("axis must be an integer >= 0");
        if (static_cast<std::size_t>(spec.axis) >= spec.logical_shape.size())
            throw QuantizationError("axis must be less than the logical rank");
        const std::int64_t expected_group =
            scheme == "mlx-nvfp4/v1" ? 16 : 32;
        if (!spec.has_group_size)
            throw QuantizationError("group_size must be an integer >= 1");
        if (spec.group_size != expected_group)
            throw QuantizationError(
                "MLX microscaling " + scheme + " requires group_size " +
                std::to_string(expected_group));
        const std::int64_t axis_length =
            spec.logical_shape[static_cast<std::size_t>(spec.axis)];
        if (axis_length < 1)
            throw QuantizationError(
                "MLX microscaling logical_shape[axis] must be >= 1");
        if (axis_length % spec.group_size != 0)
            throw QuantizationError(
                "MLX microscaling logical_shape[axis] must be divisible by group_size");
        if (scheme == "mlx-nvfp4/v1" && value.Has("global_scale_value_id"))
        {
            const json::Value &global = value.At("global_scale_value_id");
            if (global.IsNull())
                throw QuantizationError(
                    context +
                    ".global_scale_value_id must be a non-negative integer");
            spec.has_global_scale = true;
            spec.global_scale_value_id = detail::IntegerValue(
                global, context + ".global_scale_value_id", 0);
            if (spec.global_scale_value_id == spec.scale_value_id)
                throw QuantizationError(
                    "scale and global_scale must have distinct value IDs");
        }
        return spec;
    }

    if (nf4)
    {
        spec.has_codebook = true;
        spec.codebook_value_id = detail::IntegerValue(
            detail::RequiredField(value, "codebook_value_id", context),
            context + ".codebook_value_id", 0);
        spec.codebook = detail::RequiredString(value, "codebook", context);
        if (spec.codebook_value_id == spec.scale_value_id ||
            spec.codebook != kNf4CodebookIdentity)
        {
            throw QuantizationError(
                "NF4 requires a distinct codebook ID and bitsandbytes-nf4/v1 identity");
        }
        if (spec.has_zero_point || spec.has_axis ||
            spec.granularity != "per_block")
        {
            throw QuantizationError(
                "NF4 requires per_block granularity, null axis and null zero point");
        }
        if (!spec.has_group_size)
            throw QuantizationError("group_size must be an integer >= 1");
        return spec;
    }

    if (lut)
    {
        spec.has_codebook = true;
        spec.codebook_value_id = detail::IntegerValue(
            detail::RequiredField(value, "codebook_value_id", context),
            context + ".codebook_value_id", 0);
        spec.codebook = detail::RequiredString(value, "codebook", context);
        if (spec.codebook_value_id == spec.scale_value_id)
            throw QuantizationError(
                "LUT quantization requires distinct scale and codebook IDs");
        if (detail::IsBlank(spec.codebook))
            throw QuantizationError(
                "LUT quantization requires a non-empty codebook identity");
        if (spec.has_zero_point)
            throw QuantizationError("LUT quantization requires a null zero point");
        if (spec.granularity != "per_block" && spec.granularity != "per_group")
            throw QuantizationError("unsupported granularity '" + spec.granularity + "'");
        if (spec.has_axis)
            throw QuantizationError("LUT quantization requires axis=null");
        if (!spec.has_group_size)
            throw QuantizationError("group_size must be an integer >= 1");
        return spec;
    }

    if (fp8)
    {
        if (spec.has_zero_point)
            throw QuantizationError("scaled FP8 requires a null zero point");
        if (spec.has_codebook)
            throw QuantizationError("scaled FP8 cannot declare a codebook");
        if (spec.granularity != "per_tensor" && spec.granularity != "per_axis" &&
            spec.granularity != "per_group" && spec.granularity != "per_block")
        {
            throw QuantizationError("unsupported granularity '" + spec.granularity + "'");
        }
        if (spec.granularity != "per_block" && !spec.block_shape.empty())
            throw QuantizationError("block_shape requires scaled FP8 per_block");
        if (spec.granularity == "per_tensor" || spec.granularity == "per_block")
        {
            if (spec.has_axis || spec.has_group_size)
                throw QuantizationError(
                    spec.granularity +
                    " requires axis=null and group_size=null");
            if (spec.granularity == "per_block")
            {
                if (spec.logical_shape.size() != 2)
                    throw QuantizationError(
                        "scaled FP8 per_block requires rank 2");
                if (spec.block_shape.empty())
                    spec.block_shape = {1, spec.logical_shape[1]};
            }
            return spec;
        }
        if (!spec.has_axis)
            throw QuantizationError("axis must be an integer >= 0");
        if (static_cast<std::size_t>(spec.axis) >= spec.logical_shape.size())
            throw QuantizationError("axis must be less than the logical rank");
        if (spec.granularity == "per_axis")
        {
            if (spec.has_group_size)
                throw QuantizationError("per_axis requires group_size=null");
            return spec;
        }
        if (!spec.has_group_size)
            throw QuantizationError("group_size must be an integer >= 1");
        return spec;
    }

    if (spec.has_zero_point && spec.zero_point_value_id == spec.scale_value_id)
        throw QuantizationError("scale and zero point must have distinct value IDs");
    if (spec.granularity != "per_tensor" && spec.granularity != "per_axis" &&
        spec.granularity != "per_group")
    {
        throw QuantizationError("unsupported granularity '" + spec.granularity + "'");
    }
    if (spec.granularity == "per_tensor")
    {
        if (spec.has_axis || spec.has_group_size)
            throw QuantizationError(
                "per_tensor requires axis=null and group_size=null");
        return spec;
    }
    if (!spec.has_axis)
        throw QuantizationError("axis must be an integer >= 0");
    if (static_cast<std::size_t>(spec.axis) >= spec.logical_shape.size())
        throw QuantizationError("axis must be less than the logical rank");
    if (spec.granularity == "per_axis")
    {
        if (spec.has_group_size)
            throw QuantizationError("per_axis requires group_size=null");
        return spec;
    }
    if (!spec.has_group_size)
        throw QuantizationError("group_size must be an integer >= 1");
    return spec;
}

namespace detail
{

inline std::string ShapeText(const std::vector<std::int64_t> &shape)
{
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i)
    {
        if (i != 0)
            out += ", ";
        out += std::to_string(shape[i]);
    }
    return out + "]";
}

inline void RequireParameterShape(const IRTensor &tensor, DataType dtype,
                                  const std::vector<std::int64_t> &shape,
                                  const std::string &label)
{
    if (tensor.dtype != dtype || tensor.shape != shape)
    {
        throw QuantizationError(label + " must have dtype " +
                                DataTypeName(dtype) + " and shape " +
                                ShapeText(shape));
    }
}

inline void RequireMlxParameter(const IRTensor &tensor,
                                const std::vector<std::int64_t> &shape,
                                const std::string &label)
{
    if (tensor.dtype != DataType::kFloat32 &&
        tensor.dtype != DataType::kFloat16 &&
        tensor.dtype != DataType::kBFloat16)
    {
        throw QuantizationError(
            label + " must have dtype float32, float16 or bfloat16 and shape " +
            ShapeText(shape));
    }
    if (tensor.shape != shape)
    {
        throw QuantizationError(label + " must have shape " +
                                ShapeText(shape));
    }
}

// Validate signed/unsigned 8-bit or packed 2/4-bit code payload size and tail
// bits without allocating an intermediate decoded buffer.
inline void ValidateCodePayload(const IRTensor &codes)
{
    const std::int64_t count = codes.Numel();
    switch (codes.dtype)
    {
    case DataType::kInt8:
    case DataType::kUInt8:
        if (codes.data.size() != static_cast<std::size_t>(count))
            throw QuantizationError("8-bit code payload size mismatch");
        return;
    case DataType::kInt4:
    case DataType::kUInt4:
    case DataType::kInt2:
    case DataType::kUInt2:
        if (codes.data.size() !=
            PayloadSize(codes.dtype, static_cast<std::uint64_t>(count)))
        {
            throw QuantizationError("packed code payload size mismatch");
        }
        if (const auto tail_mask = PackedTailMask(
                codes.dtype, static_cast<std::uint64_t>(count));
            tail_mask != 0 &&
            (static_cast<std::uint8_t>(codes.data.back()) & tail_mask))
        {
            throw QuantizationError(PackedTailError(codes.dtype));
        }
        return;
    default:
        throw QuantizationError(std::string("codes must use int8, int4, uint4, "
                                            "int2, or uint2 storage, not ") +
                                DataTypeName(codes.dtype));
    }
}

template <DataType Dtype>
struct CodeDtypeTag
{
    static constexpr DataType value = Dtype;
};

template <DataType Dtype>
constexpr std::pair<std::int64_t, std::int64_t> CodeDtypeBounds()
{
    if constexpr (Dtype == DataType::kInt8)
        return {-128, 127};
    else if constexpr (Dtype == DataType::kUInt8)
        return {0, 255};
    else if constexpr (Dtype == DataType::kInt4)
        return {-8, 7};
    else if constexpr (Dtype == DataType::kUInt4)
        return {0, 15};
    else if constexpr (Dtype == DataType::kInt2)
        return {-2, 1};
    else
        return {0, 3};
}

template <typename Fn>
inline void DispatchCodeDtype(DataType dtype, Fn &&fn)
{
    switch (dtype)
    {
    case DataType::kInt8:
        fn(CodeDtypeTag<DataType::kInt8>{});
        return;
    case DataType::kUInt8:
        fn(CodeDtypeTag<DataType::kUInt8>{});
        return;
    case DataType::kInt4:
        fn(CodeDtypeTag<DataType::kInt4>{});
        return;
    case DataType::kUInt4:
        fn(CodeDtypeTag<DataType::kUInt4>{});
        return;
    case DataType::kInt2:
        fn(CodeDtypeTag<DataType::kInt2>{});
        return;
    case DataType::kUInt2:
        fn(CodeDtypeTag<DataType::kUInt2>{});
        return;
    default:
        throw QuantizationError(std::string("codes must use int8, int4, uint4, "
                                            "int2, or uint2 storage, not ") +
                                DataTypeName(dtype));
    }
}

template <bool Signed>
inline std::int32_t DecodeNibble(std::uint8_t nibble)
{
    if constexpr (Signed)
        return static_cast<std::int32_t>(nibble ^ 0x08u) - 8;
    else
        return static_cast<std::int32_t>(nibble);
}

template <bool Signed>
inline std::int32_t DecodeTwoBit(std::uint8_t bits)
{
    if constexpr (Signed)
        return static_cast<std::int32_t>(bits ^ 0x02u) - 2;
    else
        return static_cast<std::int32_t>(bits);
}

// Stream decoded codes over [begin, end) directly from `data` using bit shifts
// and masks, handling arbitrary (including non-byte-aligned) span boundaries.
template <DataType Dtype, typename ElemFn>
inline void ForEachCodeInSpan(const std::byte *data, std::size_t begin,
                              std::size_t end, ElemFn &&elem_fn)
{
    if constexpr (Dtype == DataType::kInt8)
    {
        const auto *src = reinterpret_cast<const std::int8_t *>(data);
        for (std::size_t i = begin; i < end; ++i)
            elem_fn(i, static_cast<std::int32_t>(src[i]));
    }
    else if constexpr (Dtype == DataType::kUInt8)
    {
        const auto *src = reinterpret_cast<const std::uint8_t *>(data);
        for (std::size_t i = begin; i < end; ++i)
            elem_fn(i, static_cast<std::int32_t>(src[i]));
    }
    else if constexpr (Dtype == DataType::kInt4 || Dtype == DataType::kUInt4)
    {
        constexpr bool kSigned = Dtype == DataType::kInt4;
        std::size_t i = begin;
        if (i < end && (i & 1u) != 0u)
        {
            const auto byte = static_cast<std::uint8_t>(data[i >> 1]);
            elem_fn(i, DecodeNibble<kSigned>(static_cast<std::uint8_t>(byte >> 4)));
            ++i;
        }
        while (end - i >= 2u)
        {
            const auto byte = static_cast<std::uint8_t>(data[i >> 1]);
            elem_fn(i, DecodeNibble<kSigned>(static_cast<std::uint8_t>(byte & 0x0Fu)));
            elem_fn(i + 1u, DecodeNibble<kSigned>(static_cast<std::uint8_t>(byte >> 4)));
            i += 2u;
        }
        if (i < end)
        {
            const auto byte = static_cast<std::uint8_t>(data[i >> 1]);
            elem_fn(i, DecodeNibble<kSigned>(static_cast<std::uint8_t>(byte & 0x0Fu)));
        }
    }
    else if constexpr (Dtype == DataType::kInt2 || Dtype == DataType::kUInt2)
    {
        constexpr bool kSigned = Dtype == DataType::kInt2;
        std::size_t i = begin;
        if (i < end && (i & 3u) != 0u)
        {
            const auto byte = static_cast<std::uint8_t>(data[i >> 2]);
            while (i < end && (i & 3u) != 0u)
            {
                const unsigned shift = static_cast<unsigned>((i & 3u) << 1);
                elem_fn(i, DecodeTwoBit<kSigned>(
                               static_cast<std::uint8_t>((byte >> shift) & 0x03u)));
                ++i;
            }
        }
        while (end - i >= 4u)
        {
            const auto byte = static_cast<std::uint8_t>(data[i >> 2]);
            elem_fn(i, DecodeTwoBit<kSigned>(static_cast<std::uint8_t>(byte & 0x03u)));
            elem_fn(i + 1u, DecodeTwoBit<kSigned>(
                                static_cast<std::uint8_t>((byte >> 2) & 0x03u)));
            elem_fn(i + 2u, DecodeTwoBit<kSigned>(
                                static_cast<std::uint8_t>((byte >> 4) & 0x03u)));
            elem_fn(i + 3u, DecodeTwoBit<kSigned>(
                                static_cast<std::uint8_t>((byte >> 6) & 0x03u)));
            i += 4u;
        }
        if (i < end)
        {
            const auto byte = static_cast<std::uint8_t>(data[i >> 2]);
            while (i < end)
            {
                const unsigned shift = static_cast<unsigned>((i & 3u) << 1);
                elem_fn(i, DecodeTwoBit<kSigned>(
                               static_cast<std::uint8_t>((byte >> shift) & 0x03u)));
                ++i;
            }
        }
    }
}

// Non-owning view over float32 parameter data; owns a widened buffer only when
// decoding reduced-precision (float16/bfloat16) MLX parameters.
struct Float32View
{
    const float *borrowed = nullptr;
    std::size_t count = 0;
    std::vector<float> owned;

    const float *data() const
    {
        return owned.empty() ? borrowed : owned.data();
    }

    std::size_t size() const { return count; }
};

inline Float32View BorrowFloat32(const IRTensor &tensor,
                                 const std::string &label)
{
    const std::size_t count = static_cast<std::size_t>(tensor.Numel());
    if (tensor.dtype != DataType::kFloat32 ||
        tensor.data.size() != count * sizeof(float))
    {
        throw QuantizationError(label + " payload size mismatch");
    }
    Float32View view;
    view.borrowed = count == 0 ? nullptr : tensor.TypedData<float>();
    view.count = count;
    return view;
}

inline Float32View BorrowOrWidenFloat32(const IRTensor &tensor,
                                        const std::string &label)
{
    if (tensor.dtype == DataType::kFloat32)
        return BorrowFloat32(tensor, label);
    const std::size_t count = static_cast<std::size_t>(tensor.Numel());
    const std::size_t elem_size = DataTypeSize(tensor.dtype);
    if (elem_size == 0 || tensor.data.size() != count * elem_size)
        throw QuantizationError(label + " payload size mismatch");
    Float32View view;
    view.owned = tensor.AsFloat32();
    view.count = view.owned.size();
    return view;
}

template <typename ParameterMap>
inline const IRTensor &Parameter(const ParameterMap &values,
                                 std::int64_t value_id, std::string_view label)
{
    const auto found = values.find(value_id);
    if (found == values.end())
        throw QuantizationError("missing " + std::string(label) + " value ID " +
                                std::to_string(value_id));
    return found->second;
}

inline void RequireFinitePositiveScale(const float *scale, std::size_t count,
                                       bool allow_zero)
{
    for (std::size_t i = 0; i < count; ++i)
    {
        const float value = scale[i];
        if (!std::isfinite(value) || value < 0.0f || (!allow_zero && value == 0.0f))
        {
            throw QuantizationError(
                allow_zero
                    ? "NF4 block scales must be finite and nonnegative"
                    : "scale values must be finite and strictly positive");
        }
    }
}

inline void RequireAllFinite(const float *values, std::size_t count,
                             const std::string &message)
{
    for (std::size_t i = 0; i < count; ++i)
    {
        if (!std::isfinite(values[i]))
            throw QuantizationError(message);
    }
}

// Dispatch on quantization granularity once per tensor and visit contiguous
// flat spans [flat_begin, flat_end) that share a single parameter index, in
// strictly increasing row-major flat order.
template <typename Fn>
inline void ForEachQuantizedSpan(
    const QuantizationSpec &spec, std::int64_t count,
    const std::vector<std::int64_t> &parameter_shape, Fn &&fn)
{
    if (spec.granularity == "per_block")
    {
        if (spec.block_shape.size() != 2 || spec.logical_shape.size() != 2 ||
            parameter_shape.size() != 2)
        {
            throw QuantizationError(
                "per_block requires rank 2 and a two-element block_shape");
        }
        if (count == 0)
            return;
        const std::int64_t rows = spec.logical_shape[0];
        const std::int64_t cols = spec.logical_shape[1];
        const std::int64_t block_rows = spec.block_shape[0];
        const std::int64_t block_cols = spec.block_shape[1];
        const std::int64_t param_cols = parameter_shape[1];
        for (std::int64_t r0 = 0, pr = 0; r0 < rows; r0 += block_rows, ++pr)
        {
            const std::int64_t r1 = std::min(r0 + block_rows, rows);
            const std::size_t param_row_base =
                static_cast<std::size_t>(pr * param_cols);
            for (std::int64_t r = r0; r < r1; ++r)
            {
                const std::size_t row_flat_base =
                    static_cast<std::size_t>(r * cols);
                for (std::int64_t c0 = 0, pc = 0; c0 < cols;
                     c0 += block_cols, ++pc)
                {
                    const std::int64_t c1 = std::min(c0 + block_cols, cols);
                    const std::size_t param_index =
                        param_row_base + static_cast<std::size_t>(pc);
                    fn(row_flat_base + static_cast<std::size_t>(c0),
                       row_flat_base + static_cast<std::size_t>(c1),
                       param_index);
                }
            }
        }
        return;
    }

    if (spec.granularity == "per_axis")
    {
        if (count == 0)
            return;
        const std::size_t axis = static_cast<std::size_t>(spec.axis);
        std::int64_t outer_size = 1;
        for (std::size_t d = 0; d < axis; ++d)
            outer_size *= spec.logical_shape[d];
        const std::int64_t axis_dim = spec.logical_shape[axis];
        std::int64_t inner_size = 1;
        for (std::size_t d = axis + 1; d < spec.logical_shape.size(); ++d)
            inner_size *= spec.logical_shape[d];

        const std::size_t span = static_cast<std::size_t>(inner_size);
        std::size_t flat = 0;
        for (std::int64_t outer = 0; outer < outer_size; ++outer)
        {
            for (std::int64_t a = 0; a < axis_dim; ++a)
            {
                fn(flat, flat + span, static_cast<std::size_t>(a));
                flat += span;
            }
        }
        return;
    }

    if (spec.granularity == "per_group")
    {
        if (count == 0)
            return;
        const std::size_t axis = static_cast<std::size_t>(spec.axis);
        std::int64_t outer_size = 1;
        for (std::size_t d = 0; d < axis; ++d)
            outer_size *= spec.logical_shape[d];
        const std::int64_t axis_dim = spec.logical_shape[axis];
        const std::int64_t num_groups = parameter_shape[axis];
        const std::int64_t group_size = spec.group_size;
        std::int64_t inner_size = 1;
        for (std::size_t d = axis + 1; d < spec.logical_shape.size(); ++d)
            inner_size *= spec.logical_shape[d];

        if (inner_size == 1)
        {
            std::size_t flat = 0;
            std::size_t param_index = 0;
            for (std::int64_t outer = 0; outer < outer_size; ++outer)
            {
                for (std::int64_t g = 0; g < num_groups; ++g, ++param_index)
                {
                    const std::int64_t group_start = g * group_size;
                    const std::int64_t group_end =
                        std::min(group_start + group_size, axis_dim);
                    const std::size_t span =
                        static_cast<std::size_t>(group_end - group_start);
                    fn(flat, flat + span, param_index);
                    flat += span;
                }
            }
        }
        else
        {
            std::size_t flat = 0;
            for (std::int64_t outer = 0; outer < outer_size; ++outer)
            {
                for (std::int64_t g = 0; g < num_groups; ++g)
                {
                    const std::int64_t group_start = g * group_size;
                    const std::int64_t group_end =
                        std::min(group_start + group_size, axis_dim);
                    const std::size_t param_base = static_cast<std::size_t>(
                        (outer * num_groups + g) * inner_size);
                    for (std::int64_t a = group_start; a < group_end; ++a)
                    {
                        for (std::int64_t inner = 0; inner < inner_size;
                             ++inner, ++flat)
                        {
                            fn(flat, flat + 1,
                               param_base + static_cast<std::size_t>(inner));
                        }
                    }
                }
            }
        }
        return;
    }

    if (count > 0)
    {
        fn(static_cast<std::size_t>(0), static_cast<std::size_t>(count),
           static_cast<std::size_t>(0));
    }
}

inline void RequireFiniteResult(float value)
{
    if (!std::isfinite(value))
        throw QuantizationError("dequantization overflow in float32");
}

} // namespace detail

// Reference dequantization to float32, bit-identical to the Python reference.
// `parameters` maps each referenced value ID to its loaded parameter tensor.
inline std::vector<float> DequantizeQuantizationFloat32(
    const QuantizationSpec &spec, const IRTensor &codes,
    const std::map<std::int64_t, IRTensor> &parameters)
{
    const DataType expected_codes_dtype = StorageDataType(spec);
    if (codes.dtype != expected_codes_dtype ||
        codes.shape != spec.logical_shape)
    {
        throw QuantizationError("codes must have dtype " + spec.storage_dtype +
                                " and shape " + detail::ShapeText(spec.logical_shape) +
                                " matching the descriptor (got dtype " +
                                DataTypeName(codes.dtype) + " and shape " +
                                codes.ShapeString() + ")");
    }
    const std::int64_t count = codes.Numel();

    if (spec.IsMlxAffine())
    {
        if (spec.has_zero_point || spec.has_codebook || !spec.has_bias)
            throw QuantizationError(
                "MLX affine quantization requires a bias and no zero point");
        detail::ValidateCodePayload(codes);
        // CodeRange() is scheme-aware for MLX affine, so uint8 storage for
        // 3/5/6-bit schemes still rejects codes above 2**bits - 1 here.
        const auto code_range = spec.CodeRange();
        const std::int64_t low = code_range.first;
        const std::int64_t high = code_range.second;
        const std::vector<std::int64_t> parameter_shape = spec.ParameterShape();
        const IRTensor &scale_tensor = detail::Parameter(
            parameters, spec.scale_value_id, "scale");
        detail::RequireMlxParameter(scale_tensor, parameter_shape, "scale");
        const detail::Float32View scale =
            detail::BorrowOrWidenFloat32(scale_tensor, "scale");
        detail::RequireAllFinite(scale.data(), scale.size(),
                                 "MLX affine scale values must be finite");
        const IRTensor &bias_tensor = detail::Parameter(
            parameters, spec.bias_value_id, "bias");
        detail::RequireMlxParameter(bias_tensor, parameter_shape, "bias");
        const detail::Float32View bias =
            detail::BorrowOrWidenFloat32(bias_tensor, "bias");
        detail::RequireAllFinite(bias.data(), bias.size(),
                                 "MLX affine bias values must be finite");
        std::vector<float> out(static_cast<std::size_t>(count));
        const std::byte *codes_ptr = codes.data.data();
        const float *scale_ptr = scale.data();
        const float *bias_ptr = bias.data();
        float *out_ptr = out.data();
        detail::DispatchCodeDtype(
            codes.dtype,
            [&](auto tag) {
                constexpr DataType kDtype = decltype(tag)::value;
                constexpr auto kBounds = detail::CodeDtypeBounds<kDtype>();
                const bool needs_range_check =
                    low > kBounds.first || high < kBounds.second;
                if (needs_range_check)
                {
                    detail::ForEachQuantizedSpan(
                        spec, count, parameter_shape,
                        [codes_ptr, scale_ptr, bias_ptr, out_ptr, low, high](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = scale_ptr[parameter_index];
                            const float b = bias_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, b, out_ptr, low, high](std::size_t i,
                                                           std::int32_t code) {
                                    if (code < low || code > high)
                                        throw QuantizationError(
                                            "codes outside storage range");
                                    const float product =
                                        static_cast<float>(code) * s;
                                    const float value = product + b;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                }
                else
                {
                    detail::ForEachQuantizedSpan(
                        spec, count, parameter_shape,
                        [codes_ptr, scale_ptr, bias_ptr, out_ptr](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = scale_ptr[parameter_index];
                            const float b = bias_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, b, out_ptr](std::size_t i,
                                                std::int32_t code) {
                                    const float product =
                                        static_cast<float>(code) * s;
                                    const float value = product + b;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                }
            });
        return out;
    }

    if (spec.IsScaledFp8())
    {
        if (spec.has_zero_point || spec.has_codebook)
            throw QuantizationError(
                "scaled FP8 supports only symmetric scale multiplication");
        if (codes.data.size() != static_cast<std::size_t>(count))
            throw QuantizationError("FP8 codes payload size mismatch");
        const std::vector<std::int64_t> scale_shape = spec.ParameterShape();
        const IRTensor &scale_tensor =
            detail::Parameter(parameters, spec.scale_value_id, "scale");
        detail::RequireParameterShape(scale_tensor, DataType::kFloat32,
                                      scale_shape, "scale");
        const detail::Float32View scale =
            detail::BorrowFloat32(scale_tensor, "scale");
        detail::RequireFinitePositiveScale(scale.data(), scale.size(), false);
        std::vector<float> out(static_cast<std::size_t>(count));
        const float *fp8_lut =
            detail::Float8LookupTable(expected_codes_dtype).data();
        const std::byte *codes_ptr = codes.data.data();
        const float *scale_ptr = scale.data();
        float *out_ptr = out.data();
        detail::ForEachQuantizedSpan(
            spec, count, scale_shape,
            [fp8_lut, codes_ptr, scale_ptr, out_ptr](
                std::size_t begin, std::size_t end,
                std::size_t parameter_index) {
                const float s = scale_ptr[parameter_index];
                for (std::size_t i = begin; i < end; ++i)
                {
                    const auto bits = static_cast<std::uint8_t>(codes_ptr[i]);
                    const float decoded = fp8_lut[bits];
                    if (!std::isfinite(decoded))
                        throw QuantizationError(
                            "FP8 codes must decode to finite values");
                    const float value = decoded * s;
                    if (!std::isfinite(value))
                        throw QuantizationError(
                            "FP8 dequantization overflow in float32");
                    out_ptr[i] = value;
                }
            });
        return out;
    }

    if (spec.IsMlxMicroscaling())
    {
        if (spec.has_zero_point || spec.has_codebook || spec.has_bias)
            throw QuantizationError(
                "MLX microscaling quantization requires no bias, zero point, or codebook");
        const std::vector<std::int64_t> parameter_shape = spec.ParameterShape();
        std::vector<float> scale_values;
        float inv = 1.0f;
        if (spec.scheme == "mlx-nvfp4/v1")
        {
            const IRTensor &scale_tensor = detail::Parameter(
                parameters, spec.scale_value_id, "scale");
            detail::RequireParameterShape(scale_tensor, DataType::kFloat8E4M3FN,
                                          parameter_shape, "scale");
            if (scale_tensor.data.size() !=
                static_cast<std::size_t>(scale_tensor.Numel()))
                throw QuantizationError("FP8 scale payload size mismatch");
            scale_values.resize(static_cast<std::size_t>(scale_tensor.Numel()));
            for (std::size_t i = 0; i < scale_values.size(); ++i)
            {
                const auto bits =
                    static_cast<std::uint8_t>(scale_tensor.data[i]);
                if ((bits & 0x7Fu) == 0x7Fu)
                    throw QuantizationError(
                        "FP8 E4M3 scale bytes must not encode NaN");
                const float decoded =
                    DecodeFloat8(bits, DataType::kFloat8E4M3FN);
                if (!std::isfinite(decoded))
                    throw QuantizationError(
                        "FP8 E4M3 scale values must be finite");
                scale_values[i] = decoded;
            }
            if (spec.has_global_scale)
            {
                const IRTensor &global_tensor = detail::Parameter(
                    parameters, spec.global_scale_value_id, "global scale");
                detail::RequireParameterShape(global_tensor, DataType::kFloat32,
                                              {}, "global scale");
                if (global_tensor.data.size() != sizeof(float))
                    throw QuantizationError(
                        "global scale must be a float32 scalar");
                const float global_value = global_tensor.TypedData<float>()[0];
                if (!std::isfinite(global_value))
                    throw QuantizationError(
                        "global scale must be a finite float32 scalar");
                const float divisor = 448.0f * 6.0f;
                inv = global_value / divisor;
            }
        }
        else
        {
            if (spec.has_global_scale)
                throw QuantizationError(
                    "global scale is only supported for mlx-nvfp4/v1");
            const IRTensor &scale_tensor = detail::Parameter(
                parameters, spec.scale_value_id, "scale");
            detail::RequireParameterShape(scale_tensor, DataType::kUInt8,
                                          parameter_shape, "scale");
            if (scale_tensor.data.size() !=
                static_cast<std::size_t>(scale_tensor.Numel()))
                throw QuantizationError("E8M0 scale payload size mismatch");
            scale_values.resize(static_cast<std::size_t>(scale_tensor.Numel()));
            for (std::size_t i = 0; i < scale_values.size(); ++i)
            {
                scale_values[i] = DecodeE8M0(
                    static_cast<std::uint8_t>(scale_tensor.data[i]));
            }
        }
        std::vector<float> out(static_cast<std::size_t>(count));
        const float *scale_ptr = scale_values.data();
        float *out_ptr = out.data();
        if (spec.scheme == "mlx-mxfp8/v1")
        {
            if (codes.data.size() != static_cast<std::size_t>(count))
                throw QuantizationError("FP8 codes payload size mismatch");
            const float *fp8_lut =
                detail::Float8LookupTable<DataType::kFloat8E4M3FN>().data();
            const std::byte *codes_ptr = codes.data.data();
            detail::ForEachQuantizedSpan(
                spec, count, parameter_shape,
                [fp8_lut, codes_ptr, scale_ptr, out_ptr](
                    std::size_t begin, std::size_t end,
                    std::size_t parameter_index) {
                    const float s = scale_ptr[parameter_index];
                    for (std::size_t i = begin; i < end; ++i)
                    {
                        const auto bits =
                            static_cast<std::uint8_t>(codes_ptr[i]);
                        const float decoded = fp8_lut[bits];
                        if (!std::isfinite(decoded))
                            throw QuantizationError(
                                "FP8 E4M3 codes must decode to finite values");
                        const float value = decoded * s;
                        detail::RequireFiniteResult(value);
                        out_ptr[i] = value;
                    }
                });
        }
        else
        {
            detail::ValidateCodePayload(codes);
            const std::byte *codes_ptr = codes.data.data();
            const bool use_global_scale =
                spec.scheme == "mlx-nvfp4/v1" && spec.has_global_scale;
            detail::DispatchCodeDtype(
                codes.dtype,
                [&](auto tag) {
                    detail::ForEachQuantizedSpan(
                        spec, count, parameter_shape,
                        [codes_ptr, scale_ptr, out_ptr, use_global_scale, inv](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = use_global_scale
                                ? scale_ptr[parameter_index] * inv
                                : scale_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, out_ptr](std::size_t i,
                                             std::int32_t code) {
                                    if (code < 0 || code > 15)
                                        throw QuantizationError(
                                            "FP4 codes outside storage range");
                                    const float fp4 = FP4_E2M1_TABLE
                                        [static_cast<std::size_t>(code)];
                                    const float value = fp4 * s;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                });
        }
        return out;
    }

    detail::ValidateCodePayload(codes);
    const auto code_range = spec.CodeRange();
    const std::int64_t low = code_range.first;
    const std::int64_t high = code_range.second;

    if (spec.IsNf4())
    {
        const IRTensor &scale_tensor = detail::Parameter(
            parameters, spec.scale_value_id, "block scale");
        detail::RequireParameterShape(scale_tensor, DataType::kFloat32,
                                      spec.ParameterShape(), "block scale");
        const detail::Float32View scale =
            detail::BorrowFloat32(scale_tensor, "block scale");
        detail::RequireFinitePositiveScale(scale.data(), scale.size(), true);
        const IRTensor &codebook = detail::Parameter(
            parameters, spec.codebook_value_id, "codebook");
        if (!IsNf4Codebook(codebook))
            throw QuantizationError(
                "codebook values do not match bitsandbytes-nf4/v1");

        const detail::Float32View book =
            detail::BorrowFloat32(codebook, "codebook");
        std::vector<float> out(static_cast<std::size_t>(count));
        const std::byte *codes_ptr = codes.data.data();
        const float *scale_ptr = scale.data();
        const float *book_ptr = book.data();
        float *out_ptr = out.data();
        const std::size_t total = static_cast<std::size_t>(count);
        const std::size_t group_size = static_cast<std::size_t>(spec.group_size);
        detail::DispatchCodeDtype(
            codes.dtype,
            [&](auto tag) {
                constexpr DataType kDtype = decltype(tag)::value;
                for (std::size_t begin = 0, block = 0; begin < total; ++block)
                {
                    const std::size_t end =
                        begin + std::min(group_size, total - begin);
                    const float s = scale_ptr[block];
                    detail::ForEachCodeInSpan<kDtype>(
                        codes_ptr, begin, end,
                        [book_ptr, s, out_ptr](std::size_t i,
                                               std::int32_t index) {
                            if (index < 0 || index > 15)
                                throw QuantizationError(
                                    "NF4 codebook index outside [0, 15]");
                            const float value =
                                book_ptr[static_cast<std::size_t>(index)] * s;
                            detail::RequireFiniteResult(value);
                            out_ptr[i] = value;
                        });
                    begin = end;
                }
            });
        return out;
    }

    if (spec.IsLut())
    {
        if (!spec.has_codebook || spec.has_zero_point)
            throw QuantizationError(
                "LUT quantization requires a codebook and no zero point");
        const IRTensor &scale_tensor = detail::Parameter(
            parameters, spec.scale_value_id, "block scale");
        detail::RequireParameterShape(scale_tensor, DataType::kFloat32,
                                      spec.ParameterShape(), "block scale");
        const detail::Float32View scale =
            detail::BorrowFloat32(scale_tensor, "block scale");
        detail::RequireAllFinite(scale.data(), scale.size(),
                                 "LUT block scales must be finite");
        const IRTensor &codebook = detail::Parameter(
            parameters, spec.codebook_value_id, "codebook");
        detail::RequireParameterShape(
            codebook, DataType::kFloat32, {spec.CodebookLength()}, "codebook");
        const detail::Float32View book =
            detail::BorrowFloat32(codebook, "codebook");
        detail::RequireAllFinite(
            book.data(), book.size(),
            "LUT codebook must contain only finite values");
        if (!spec.has_group_size || spec.group_size < 1)
            throw QuantizationError("group_size must be an integer >= 1");
        std::vector<float> out(static_cast<std::size_t>(count));
        const std::byte *codes_ptr = codes.data.data();
        const float *scale_ptr = scale.data();
        const std::size_t scale_count = scale.size();
        const float *book_ptr = book.data();
        float *out_ptr = out.data();
        const std::size_t total = static_cast<std::size_t>(count);
        const std::size_t group_size = static_cast<std::size_t>(spec.group_size);
        detail::DispatchCodeDtype(
            codes.dtype,
            [&](auto tag) {
                constexpr DataType kDtype = decltype(tag)::value;
                constexpr auto kBounds = detail::CodeDtypeBounds<kDtype>();
                const bool needs_range_check =
                    low > kBounds.first || high < kBounds.second;
                for (std::size_t begin = 0, block = 0; begin < total; ++block)
                {
                    if (block >= scale_count)
                        throw QuantizationError(
                            "LUT block scale index out of range");
                    const std::size_t end =
                        begin + std::min(group_size, total - begin);
                    const float s = scale_ptr[block];
                    if (needs_range_check)
                    {
                        detail::ForEachCodeInSpan<kDtype>(
                            codes_ptr, begin, end,
                            [book_ptr, s, out_ptr, low, high](
                                std::size_t i, std::int32_t code) {
                                if (code < low || code > high)
                                    throw QuantizationError(
                                        "LUT codes outside storage range");
                                const float value =
                                    book_ptr[static_cast<std::size_t>(code)] * s;
                                if (!std::isfinite(value))
                                    throw QuantizationError(
                                        "LUT dequantization overflow in float32");
                                out_ptr[i] = value;
                            });
                    }
                    else
                    {
                        detail::ForEachCodeInSpan<kDtype>(
                            codes_ptr, begin, end,
                            [book_ptr, s, out_ptr](std::size_t i,
                                                   std::int32_t code) {
                                const float value =
                                    book_ptr[static_cast<std::size_t>(code)] * s;
                                if (!std::isfinite(value))
                                    throw QuantizationError(
                                        "LUT dequantization overflow in float32");
                                out_ptr[i] = value;
                            });
                    }
                    begin = end;
                }
            });
        return out;
    }

    const std::vector<std::int64_t> scale_shape = spec.ParameterShape();
    const IRTensor &scale_tensor =
        detail::Parameter(parameters, spec.scale_value_id, "scale");
    detail::RequireParameterShape(scale_tensor, DataType::kFloat32,
                                  scale_shape, "scale");
    const detail::Float32View scale =
        detail::BorrowFloat32(scale_tensor, "scale");
    detail::RequireFinitePositiveScale(scale.data(), scale.size(), false);

    std::vector<float> zero;
    if (spec.has_zero_point)
    {
        const IRTensor &zero_tensor = detail::Parameter(
            parameters, spec.zero_point_value_id, "zero point");
        const DataType zero_dtype = spec.ZeroPointDtype() == "uint8"
            ? DataType::kUInt8
            : DataType::kInt8;
        detail::RequireParameterShape(zero_tensor, zero_dtype,
                                      scale_shape, "zero point");
        if (zero_tensor.data.size() !=
            static_cast<std::size_t>(zero_tensor.Numel()))
        {
            throw QuantizationError("zero point payload size mismatch");
        }
        zero = zero_tensor.AsFloat32();
        for (const float value : zero)
        {
            if (value < static_cast<float>(low) ||
                value > static_cast<float>(high))
                throw QuantizationError("zero point outside storage code range");
        }
    }

    std::vector<float> out(static_cast<std::size_t>(count));
    const std::byte *codes_ptr = codes.data.data();
    const float *scale_ptr = scale.data();
    const float *zero_ptr = spec.has_zero_point ? zero.data() : nullptr;
    float *out_ptr = out.data();
    detail::DispatchCodeDtype(
        codes.dtype,
        [&](auto tag) {
            constexpr DataType kDtype = decltype(tag)::value;
            constexpr auto kBounds = detail::CodeDtypeBounds<kDtype>();
            const bool needs_range_check =
                low > kBounds.first || high < kBounds.second;
            if (zero_ptr != nullptr)
            {
                if (needs_range_check)
                {
                    detail::ForEachQuantizedSpan(
                        spec, count, scale_shape,
                        [codes_ptr, scale_ptr, zero_ptr, out_ptr, low, high](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = scale_ptr[parameter_index];
                            const float z = zero_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, z, out_ptr, low, high](std::size_t i,
                                                           std::int32_t code) {
                                    if (code < low || code > high)
                                        throw QuantizationError(
                                            "codes outside storage range");
                                    const float value =
                                        (static_cast<float>(code) - z) * s;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                }
                else
                {
                    detail::ForEachQuantizedSpan(
                        spec, count, scale_shape,
                        [codes_ptr, scale_ptr, zero_ptr, out_ptr](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = scale_ptr[parameter_index];
                            const float z = zero_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, z, out_ptr](std::size_t i,
                                                std::int32_t code) {
                                    const float value =
                                        (static_cast<float>(code) - z) * s;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                }
            }
            else
            {
                if (needs_range_check)
                {
                    detail::ForEachQuantizedSpan(
                        spec, count, scale_shape,
                        [codes_ptr, scale_ptr, out_ptr, low, high](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = scale_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, out_ptr, low, high](std::size_t i,
                                                        std::int32_t code) {
                                    if (code < low || code > high)
                                        throw QuantizationError(
                                            "codes outside storage range");
                                    const float value =
                                        static_cast<float>(code) * s;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                }
                else
                {
                    detail::ForEachQuantizedSpan(
                        spec, count, scale_shape,
                        [codes_ptr, scale_ptr, out_ptr](
                            std::size_t begin, std::size_t end,
                            std::size_t parameter_index) {
                            const float s = scale_ptr[parameter_index];
                            detail::ForEachCodeInSpan<decltype(tag)::value>(
                                codes_ptr, begin, end,
                                [s, out_ptr](std::size_t i,
                                             std::int32_t code) {
                                    const float value =
                                        static_cast<float>(code) * s;
                                    detail::RequireFiniteResult(value);
                                    out_ptr[i] = value;
                                });
                        });
                }
            }
        });
    return out;
}

namespace detail
{

inline std::int64_t CheckedMultiply(std::int64_t left, std::int64_t right,
                                    const std::string &what)
{
    if (left < 0 || right < 0)
        throw QuantizationError(what + " must be nonnegative");
    if (left != 0 && right > std::numeric_limits<std::int64_t>::max() / left)
        throw QuantizationError(what + " overflows int64");
    return left * right;
}

inline std::size_t CheckedPayloadBytes(std::int64_t count,
                                       std::size_t element_size,
                                       const std::string &label)
{
    if (count < 0)
        throw QuantizationError(label + " element count must be nonnegative");
    if (element_size == 0)
        throw QuantizationError(label + " has an unsupported dtype");
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(count) > maximum / element_size)
        throw QuantizationError(label + " payload size overflows");
    return static_cast<std::size_t>(count) * element_size;
}

inline void RequireParameterPayloadBytes(const IRTensor &tensor,
                                         std::int64_t count,
                                         const std::string &label)
{
    const std::size_t expected =
        CheckedPayloadBytes(count, DataTypeSize(tensor.dtype), label);
    if (tensor.data.size() != expected)
        throw QuantizationError(label + " payload size mismatch");
}

inline std::size_t CheckedSliceOffset(std::int64_t index, std::size_t stride,
                                      std::size_t total_bytes)
{
    if (index < 0)
        throw QuantizationError("slice index must be nonnegative");
    const auto unsigned_index = static_cast<std::size_t>(index);
    if (stride != 0 && unsigned_index > total_bytes / stride)
        throw QuantizationError("slice offset exceeds payload");
    const std::size_t offset = unsigned_index * stride;
    if (offset > total_bytes)
        throw QuantizationError("slice offset exceeds payload");
    return offset;
}

inline std::vector<std::int64_t> CanonicalStride(
    const std::vector<std::int64_t> &shape)
{
    std::vector<std::int64_t> stride(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    return stride;
}

inline IRTensor CanonicalSlice(const IRTensor &source, DataType dtype,
                               const std::vector<std::int64_t> &shape,
                               std::size_t offset_bytes,
                               std::size_t slice_bytes)
{
    if (offset_bytes > source.data.size() ||
        slice_bytes > source.data.size() - offset_bytes)
    {
        throw QuantizationError("expert slice exceeds parameter payload");
    }
    IRTensor slice;
    slice.dtype = dtype;
    slice.shape = shape;
    slice.stride = CanonicalStride(shape);
    slice.storage_offset = 0;
    slice.flags = kFlagCanonicalContiguous;
    slice.data.resize(slice_bytes);
    if (slice_bytes != 0)
    {
        std::memcpy(slice.data.data(), source.data.data() + offset_bytes,
                    slice_bytes);
    }
    return slice;
}

inline IRTensor CanonicalFloat32Tensor(
    const std::vector<std::int64_t> &shape, const std::vector<float> &values)
{
    IRTensor tensor;
    tensor.dtype = DataType::kFloat32;
    tensor.shape = shape;
    tensor.stride = CanonicalStride(shape);
    tensor.storage_offset = 0;
    tensor.flags = kFlagCanonicalContiguous;
    tensor.data.resize(values.size() * sizeof(float));
    if (!values.empty())
    {
        std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    }
    return tensor;
}

template <typename ParameterMap>
inline IRTensor DequantizeExpertSliceToFloat32Impl(
    const IRTensor &weight, const QuantizationSpec &spec,
    std::int64_t expert_idx, const ParameterMap &parameter_tensors)
{
    if (spec.logical_shape.size() != 3)
    {
        throw QuantizationError(
            "expert slice dequantization requires a rank-3 [E, O, I] descriptor");
    }
    const std::int64_t experts = spec.logical_shape[0];
    const std::int64_t out_features = spec.logical_shape[1];
    const std::int64_t in_features = spec.logical_shape[2];
    if (experts < 0 || out_features < 0 || in_features < 0)
        throw QuantizationError(
            "expert slice logical_shape dimensions must be nonnegative");
    if (expert_idx < 0 || expert_idx >= experts)
    {
        throw QuantizationError(
            "expert_idx " + std::to_string(expert_idx) + " is outside [0, " +
            std::to_string(experts) + ")");
    }
    const bool affine = spec.IsMlxAffine();
    const bool microscaling = spec.IsMlxMicroscaling();
    if (!affine && !microscaling)
    {
        throw QuantizationError(
            "expert slice dequantization supports only MLX affine and MLX microscaling schemes");
    }
    if (spec.granularity != "per_group")
        throw QuantizationError(
            "expert slice dequantization requires per_group granularity");
    if (!spec.has_axis || spec.axis != 2)
        throw QuantizationError(
            "expert slice dequantization requires axis == 2");
    if (!spec.has_group_size || spec.group_size < 1)
        throw QuantizationError("group_size must be an integer >= 1");
    if (affine)
    {
        if (spec.group_size != 32 && spec.group_size != 64 &&
            spec.group_size != 128)
            throw QuantizationError(
                "MLX affine group_size must be 32, 64, or 128");
        if (spec.has_zero_point || spec.has_codebook || !spec.has_bias)
            throw QuantizationError(
                "MLX affine quantization requires a bias and no zero point");
        if (spec.has_global_scale)
            throw QuantizationError(
                "global scale is only supported for mlx-nvfp4/v1");
        if (spec.bias_value_id == spec.scale_value_id)
            throw QuantizationError(
                "scale and bias must have distinct value IDs");
    }
    else
    {
        const std::int64_t expected_group =
            spec.scheme == "mlx-nvfp4/v1" ? 16 : 32;
        if (spec.group_size != expected_group)
            throw QuantizationError(
                "MLX microscaling " + spec.scheme + " requires group_size " +
                std::to_string(expected_group));
        if (spec.has_zero_point || spec.has_codebook || spec.has_bias)
            throw QuantizationError(
                "MLX microscaling quantization requires no bias, zero point, or codebook");
        if (spec.has_global_scale && spec.scheme != "mlx-nvfp4/v1")
            throw QuantizationError(
                "global scale is only supported for mlx-nvfp4/v1");
        if (spec.has_global_scale &&
            spec.global_scale_value_id == spec.scale_value_id)
            throw QuantizationError(
                "scale and global_scale must have distinct value IDs");
    }
    if (in_features % spec.group_size != 0)
        throw QuantizationError(
            "logical_shape[2] must be divisible by group_size");

    const DataType expected_dtype = StorageDataType(spec);
    if (weight.dtype != expected_dtype || weight.shape != spec.logical_shape)
    {
        throw QuantizationError(
            "weight must have dtype " + spec.storage_dtype + " and shape " +
            ShapeText(spec.logical_shape) + " matching the descriptor");
    }

    const std::int64_t expert_numel = CheckedMultiply(
        out_features, in_features, "expert element count");
    const std::int64_t total_numel = CheckedMultiply(
        experts, expert_numel, "weight element count");
    std::size_t expert_bytes = 0;
    if (expected_dtype == DataType::kUInt2)
    {
        if (expert_numel % 4 != 0)
            throw QuantizationError(
                "uint2 expert slice requires O * I divisible by 4 for exact byte alignment");
        expert_bytes = static_cast<std::size_t>(expert_numel / 4);
        ValidateCodePayload(weight);
    }
    else if (expected_dtype == DataType::kUInt4)
    {
        if (expert_numel % 2 != 0)
            throw QuantizationError(
                "uint4 expert slice requires O * I divisible by 2 for exact byte alignment");
        expert_bytes = static_cast<std::size_t>(expert_numel / 2);
        ValidateCodePayload(weight);
    }
    else if (expected_dtype == DataType::kUInt8)
    {
        expert_bytes = static_cast<std::size_t>(expert_numel);
        ValidateCodePayload(weight);
    }
    else if (expected_dtype == DataType::kFloat8E4M3FN)
    {
        if (weight.data.size() != static_cast<std::size_t>(total_numel))
            throw QuantizationError("FP8 codes payload size mismatch");
        expert_bytes = static_cast<std::size_t>(expert_numel);
    }
    else
    {
        throw QuantizationError("unsupported MLX expert storage dtype");
    }

    const std::int64_t groups_per_row = in_features / spec.group_size;
    const std::int64_t param_elems_per_expert = CheckedMultiply(
        out_features, groups_per_row, "parameter element count");
    const std::int64_t total_param_elems = CheckedMultiply(
        experts, param_elems_per_expert, "parameter total element count");
    const std::vector<std::int64_t> full_param_shape = {
        experts, out_features, groups_per_row};
    const std::vector<std::int64_t> slice_param_shape = {
        out_features, groups_per_row};

    std::map<std::int64_t, IRTensor> slice_parameters;
    if (affine)
    {
        const IRTensor &scale_tensor = Parameter(
            parameter_tensors, spec.scale_value_id, "scale");
        RequireMlxParameter(scale_tensor, full_param_shape, "scale");
        RequireParameterPayloadBytes(scale_tensor, total_param_elems, "scale");
        const IRTensor &bias_tensor = Parameter(
            parameter_tensors, spec.bias_value_id, "bias");
        RequireMlxParameter(bias_tensor, full_param_shape, "bias");
        RequireParameterPayloadBytes(bias_tensor, total_param_elems, "bias");

        const std::size_t scale_bytes = CheckedPayloadBytes(
            param_elems_per_expert, DataTypeSize(scale_tensor.dtype), "scale");
        const std::size_t scale_offset = CheckedSliceOffset(
            expert_idx, scale_bytes, scale_tensor.data.size());
        slice_parameters.emplace(
            spec.scale_value_id,
            CanonicalSlice(scale_tensor, scale_tensor.dtype, slice_param_shape,
                           scale_offset, scale_bytes));
        const std::size_t bias_bytes = CheckedPayloadBytes(
            param_elems_per_expert, DataTypeSize(bias_tensor.dtype), "bias");
        const std::size_t bias_offset = CheckedSliceOffset(
            expert_idx, bias_bytes, bias_tensor.data.size());
        slice_parameters.emplace(
            spec.bias_value_id,
            CanonicalSlice(bias_tensor, bias_tensor.dtype, slice_param_shape,
                           bias_offset, bias_bytes));
    }
    else
    {
        const DataType scale_dtype = spec.scheme == "mlx-nvfp4/v1"
            ? DataType::kFloat8E4M3FN
            : DataType::kUInt8;
        const IRTensor &scale_tensor = Parameter(
            parameter_tensors, spec.scale_value_id, "scale");
        RequireParameterShape(scale_tensor, scale_dtype, full_param_shape,
                              "scale");
        RequireParameterPayloadBytes(scale_tensor, total_param_elems, "scale");
        const std::size_t scale_bytes = CheckedPayloadBytes(
            param_elems_per_expert, DataTypeSize(scale_tensor.dtype), "scale");
        const std::size_t scale_offset = CheckedSliceOffset(
            expert_idx, scale_bytes, scale_tensor.data.size());
        slice_parameters.emplace(
            spec.scale_value_id,
            CanonicalSlice(scale_tensor, scale_tensor.dtype, slice_param_shape,
                           scale_offset, scale_bytes));
        if (spec.has_global_scale)
        {
            const IRTensor &global_tensor = Parameter(
                parameter_tensors, spec.global_scale_value_id, "global scale");
            RequireParameterShape(global_tensor, DataType::kFloat32, {},
                                  "global scale");
            if (global_tensor.data.size() != sizeof(float))
                throw QuantizationError(
                    "global scale must be a float32 scalar");
            slice_parameters.emplace(spec.global_scale_value_id, global_tensor);
        }
    }

    const std::size_t codes_offset = CheckedSliceOffset(
        expert_idx, expert_bytes, weight.data.size());
    IRTensor codes_slice = CanonicalSlice(
        weight, expected_dtype, {out_features, in_features}, codes_offset,
        expert_bytes);

    QuantizationSpec slice_spec = spec;
    slice_spec.logical_shape = {out_features, in_features};
    slice_spec.axis = 1;

    const std::vector<float> values = DequantizeQuantizationFloat32(
        slice_spec, codes_slice, slice_parameters);
    return CanonicalFloat32Tensor({out_features, in_features}, values);
}

} // namespace detail

// Dequantize one expert slice [expert_idx, :, :] from a rank-3
// [num_experts, out_features, in_features] MLX affine or MLX microscaling
// weight (axis == 2, per_group) into a canonical contiguous [out_features,
// in_features] float32 IRTensor.  Only the selected expert's codes and
// parameter rows are copied; inactive experts are never materialized.
inline IRTensor DequantizeExpertSliceToFloat32(
    const IRTensor &weight, const QuantizationSpec &spec,
    std::int64_t expert_idx,
    const std::unordered_map<std::int64_t, IRTensor> &parameter_tensors)
{
    return detail::DequantizeExpertSliceToFloat32Impl(
        weight, spec, expert_idx, parameter_tensors);
}

// Dequantize one expert slice [expert_idx, :, :] using a std::map parameter table.
inline IRTensor DequantizeExpertSliceToFloat32(
    const IRTensor &weight, const QuantizationSpec &spec,
    std::int64_t expert_idx,
    const std::map<std::int64_t, IRTensor> &parameter_tensors)
{
    return detail::DequantizeExpertSliceToFloat32Impl(
        weight, spec, expert_idx, parameter_tensors);
}

} // namespace inferref

#endif // INFERREF_QUANTIZATION_HPP
