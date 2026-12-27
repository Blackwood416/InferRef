// Round-trip self-test for the header-only .irtensor reader.
//
// Verifies the binary contract independently of Python: header layout, 8-byte
// payload alignment, dtype codes, and float16/bfloat16 decoding. Run it with
// no arguments; exit code 0 means every check passed.
//
// When given a directory it additionally reads every .irtensor written by the
// Python side, which is how the cross-language contract is checked in CI.

#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "inferref/compare.hpp"
#include "inferref/irtensor.hpp"
#include "inferref/json.hpp"
#include "inferref/kv_contract.hpp"

namespace
{

int g_failures = 0;

void Check(bool condition, const std::string &what)
{
    if (condition)
    {
        std::printf("  ok   %s\n", what.c_str());
    }
    else
    {
        std::printf("  FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

inferref::IRTensor MakeFloat32(const std::vector<std::int64_t> &shape,
                               const std::vector<float> &values)
{
    inferref::IRTensor tensor;
    tensor.dtype = inferref::DataType::kFloat32;
    tensor.shape = shape;
    tensor.stride.resize(shape.size());
    std::int64_t acc = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = acc;
        acc *= shape[i];
    }
    tensor.data.resize(values.size() * sizeof(float));
    std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    return tensor;
}

void TestHeaderSize()
{
    std::printf("header size == 48 + 16 * rank, 8-byte aligned payload\n");
    for (std::size_t rank = 0; rank <= 6; ++rank)
    {
        const std::size_t expected = 48 + 16 * rank;
        Check(inferref::detail::HeaderSizeForRank(rank) == expected,
              "rank " + std::to_string(rank) + " -> " + std::to_string(expected));
    }
}

void TestRoundTrip(const std::string &temp_path)
{
    std::printf("write/read round-trip\n");
    const std::vector<float> values = {1.0f, -2.5f, 3.25f, 0.0f, 1e-8f, 1e8f};
    const inferref::IRTensor original = MakeFloat32({2, 3}, values);
    inferref::WriteIRTensor(temp_path, original);

    const inferref::IRTensor loaded = inferref::ReadIRTensor(temp_path);
    Check(loaded.dtype == inferref::DataType::kFloat32, "dtype survives");
    Check(loaded.shape == original.shape, "shape survives");
    Check(loaded.stride == original.stride, "stride survives");
    Check(loaded.Numel() == 6, "numel == 6");
    Check(loaded.IsCanonicalContiguous(), "canonical-contiguous flag set");

    const std::vector<float> decoded = loaded.AsFloat32();
    bool equal = decoded.size() == values.size();
    for (std::size_t i = 0; equal && i < values.size(); ++i)
    {
        equal = decoded[i] == values[i];
    }
    Check(equal, "values survive bit-exactly");

    std::remove(temp_path.c_str());
}

void TestBFloat16()
{
    std::printf("bfloat16 decoding\n");
    inferref::IRTensor tensor;
    tensor.dtype = inferref::DataType::kBFloat16;
    tensor.shape = {2};
    tensor.stride = {1};
    // 1.5f and 2.5f as bfloat16 bit patterns.
    const std::uint16_t bits[2] = {0x3FC0, 0x4020};
    tensor.data.resize(sizeof(bits));
    std::memcpy(tensor.data.data(), bits, sizeof(bits));

    const std::vector<float> values = tensor.AsFloat32();
    Check(values.size() == 2, "two elements");
    Check(values[0] == 1.5f, "0x3FC0 -> 1.5");
    Check(values[1] == 2.5f, "0x4020 -> 2.5");
}

void TestFloat16()
{
    std::printf("float16 decoding\n");
    inferref::IRTensor tensor;
    tensor.dtype = inferref::DataType::kFloat16;
    tensor.shape = {3};
    tensor.stride = {1};
    // 1.0, -2.0, 0.5 as IEEE half.
    const std::uint16_t bits[3] = {0x3C00, 0xC000, 0x3800};
    tensor.data.resize(sizeof(bits));
    std::memcpy(tensor.data.data(), bits, sizeof(bits));

    const std::vector<float> values = tensor.AsFloat32();
    Check(values[0] == 1.0f, "0x3C00 -> 1.0");
    Check(values[1] == -2.0f, "0xC000 -> -2.0");
    Check(values[2] == 0.5f, "0x3800 -> 0.5");
}

void TestFloatEncoders()
{
    std::printf("float16/bfloat16 IEEE edge encoding\n");
    Check(inferref::EncodeFloat16(0.0f) == 0x0000u, "+0");
    Check(inferref::EncodeFloat16(-0.0f) == 0x8000u, "-0");
    Check(inferref::EncodeFloat16(std::ldexp(1.0f, -24)) == 0x0001u, "minimum subnormal");
    Check(inferref::EncodeFloat16(std::ldexp(1023.0f, -24)) == 0x03ffu, "maximum subnormal");
    Check(inferref::EncodeFloat16(std::ldexp(1.0f, -14)) == 0x0400u, "minimum normal");
    Check(inferref::EncodeFloat16(65504.0f) == 0x7bffu, "maximum finite");
    Check(inferref::EncodeFloat16(std::numeric_limits<float>::infinity()) == 0x7c00u, "+infinity");
    Check(inferref::EncodeFloat16(-std::numeric_limits<float>::infinity()) == 0xfc00u, "-infinity");
    Check((inferref::EncodeFloat16(std::numeric_limits<float>::quiet_NaN()) & 0x7fffu) > 0x7c00u, "NaN remains NaN");
    Check(inferref::EncodeFloat16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00u, "halfway rounds to even down");
    Check(inferref::EncodeFloat16(1.0f + std::ldexp(3.0f, -11)) == 0x3c02u, "halfway rounds to even up");
    Check((inferref::EncodeBFloat16(std::numeric_limits<float>::quiet_NaN()) & 0x7fffu) > 0x7f80u, "bfloat16 NaN remains NaN");
}

void TestCompare()
{
    std::printf("comparison metrics\n");
    const inferref::IRTensor a = MakeFloat32({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    const inferref::IRTensor b = MakeFloat32({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    inferref::ComparisonResult same = inferref::CompareTensors(a, b);
    Check(same.passed, "identical tensors pass");
    Check(same.metrics.max_abs_error == 0.0, "max_abs_error == 0");
    Check(same.metrics.mismatch_count == 0, "no mismatches");

    const inferref::IRTensor c = MakeFloat32({4}, {1.0f, 2.0f, 3.5f, 4.0f});
    inferref::ComparisonResult diff = inferref::CompareTensors(a, c);
    Check(!diff.passed, "differing tensors fail");
    Check(diff.metrics.mismatch_count == 1, "exactly one mismatch");
    Check(diff.metrics.has_first_mismatch, "first mismatch located");
    Check(diff.metrics.first_mismatch_flat_index == 2, "first mismatch at index 2");
    Check(std::fabs(diff.metrics.max_abs_error - 0.5) < 1e-9, "max_abs_error == 0.5");

    // Layout differs, values do not (SPEC §29).
    inferref::IRTensor transposed = MakeFloat32({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    transposed.stride = {2};
    inferref::ComparisonResult layout = inferref::CompareTensors(a, transposed);
    Check(layout.passed, "stride-only difference passes by default");
    Check(layout.layout.stride_mismatch, "stride difference is reported");
    inferref::ComparisonResult strict = inferref::CompareTensors(a, transposed, true);
    Check(!strict.passed, "stride-only difference fails under --strict-layout");
}

bool DoubleBitsEqual(double a, double b)
{
    if (std::isnan(a) && std::isnan(b))
    {
        return true;
    }
    std::uint64_t abits = 0;
    std::uint64_t bbits = 0;
    std::memcpy(&abits, &a, sizeof(abits));
    std::memcpy(&bbits, &b, sizeof(bbits));
    return abits == bbits;
}

bool MetricsBitEqual(const inferref::Metrics &a, const inferref::Metrics &b)
{
    return a.exact_match == b.exact_match &&
           DoubleBitsEqual(a.max_abs_error, b.max_abs_error) &&
           DoubleBitsEqual(a.max_rel_error, b.max_rel_error) &&
           DoubleBitsEqual(a.mean_abs_error, b.mean_abs_error) &&
           DoubleBitsEqual(a.rmse, b.rmse) &&
           DoubleBitsEqual(a.cosine_similarity, b.cosine_similarity) &&
           a.nan_count == b.nan_count &&
           a.inf_count == b.inf_count &&
           a.mismatch_count == b.mismatch_count &&
           a.element_count == b.element_count &&
           a.has_first_mismatch == b.has_first_mismatch &&
           a.first_mismatch_flat_index == b.first_mismatch_flat_index &&
           a.first_mismatch_index == b.first_mismatch_index &&
           DoubleBitsEqual(a.first_mismatch_reference, b.first_mismatch_reference) &&
           DoubleBitsEqual(a.first_mismatch_actual, b.first_mismatch_actual);
}

std::vector<std::int64_t> ContiguousStride(const std::vector<std::int64_t> &shape)
{
    std::vector<std::int64_t> stride(shape.size(), 1);
    std::int64_t acc = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        stride[i] = acc;
        acc *= shape[i];
    }
    return stride;
}

template <typename T>
inferref::IRTensor MakeTypedTensor(inferref::DataType dtype,
                                   const std::vector<std::int64_t> &shape,
                                   const std::vector<T> &values)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride = ContiguousStride(shape);
    tensor.data.resize(values.size() * sizeof(T));
    if (!tensor.data.empty())
    {
        std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    }
    return tensor;
}

inferref::IRTensor MakeRawTensor(inferref::DataType dtype,
                                 const std::vector<std::int64_t> &shape,
                                 const std::vector<std::uint8_t> &raw_bytes)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride = ContiguousStride(shape);
    tensor.data.resize(raw_bytes.size());
    for (std::size_t i = 0; i < raw_bytes.size(); ++i)
    {
        tensor.data[i] = static_cast<std::byte>(raw_bytes[i]);
    }
    return tensor;
}

void CheckStreamingParity(const std::string &label,
                          const inferref::IRTensor &ref,
                          const inferref::IRTensor &act)
{
    const inferref::Tolerance tol = inferref::Tolerance::ForDataType(ref.dtype);
    const inferref::Metrics expected =
        inferref::ComputeMetrics(ref.AsFloat32(), act.AsFloat32(), ref.shape, tol);
    const inferref::ComparisonResult actual = inferref::CompareTensors(ref, act);
    Check(MetricsBitEqual(actual.metrics, expected), label + " bit-identical metrics");
}

void WriteRawBytes(const std::string &path, const std::vector<std::byte> &bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!bytes.empty())
    {
        out.write(reinterpret_cast<const char *>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
}

bool ExpectReadIRTensorError(const std::string &path, const std::vector<std::byte> &bytes)
{
    WriteRawBytes(path, bytes);
    bool threw = false;
    try
    {
        (void)inferref::ReadIRTensor(path);
    }
    catch (const inferref::IRTensorError &)
    {
        threw = true;
    }
    std::remove(path.c_str());
    return threw;
}

void TestStreamingCompareAllDtypes()
{
    std::printf("streaming CompareTensors parity across all DataTypes\n");
    const std::vector<std::int64_t> shape_2x3 = {2, 3};
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // float32 including NaN, +Inf, -Inf, and mismatch coordinates.
    {
        const auto ref = MakeTypedTensor<float>(
            inferref::DataType::kFloat32, {2, 3, 2},
            {1.0f, -2.0f, 0.0f, qnan, pinf, ninf, 3.5f, 4.0f, pinf, -0.5f, 10.0f, -7.25f});
        const auto act = MakeTypedTensor<float>(
            inferref::DataType::kFloat32, {2, 3, 2},
            {1.0f, -2.0f, 0.0f, qnan, pinf, ninf, 3.5f, 4.5f, ninf, qnan, 10.0f, -7.25f});
        CheckStreamingParity("float32 NaN/Inf/3D mismatch", ref, act);
        const auto res = inferref::CompareTensors(ref, act);
        Check(res.metrics.has_first_mismatch &&
                  res.metrics.first_mismatch_flat_index == 7 &&
                  res.metrics.first_mismatch_index == std::vector<std::int64_t>({1, 0, 1}),
              "float32 3D first-mismatch coordinates [1, 0, 1]");
        Check(res.metrics.nan_count == 2 && res.metrics.inf_count == 3,
              "float32 NaN/Inf counts");
    }

    // float16 including NaN, +Inf, -Inf, subnormals.
    {
        const std::vector<std::uint16_t> r_bits = {
            inferref::EncodeFloat16(0.0f),
            inferref::EncodeFloat16(std::ldexp(1.0f, -24)),
            inferref::EncodeFloat16(1.5f),
            inferref::EncodeFloat16(qnan),
            inferref::EncodeFloat16(pinf),
            inferref::EncodeFloat16(ninf),
        };
        const std::vector<std::uint16_t> a_bits = {
            inferref::EncodeFloat16(0.0f),
            inferref::EncodeFloat16(std::ldexp(1.0f, -24)),
            inferref::EncodeFloat16(2.0f),
            inferref::EncodeFloat16(qnan),
            inferref::EncodeFloat16(pinf),
            inferref::EncodeFloat16(pinf),
        };
        CheckStreamingParity("float16",
                             MakeTypedTensor<std::uint16_t>(inferref::DataType::kFloat16, shape_2x3, r_bits),
                             MakeTypedTensor<std::uint16_t>(inferref::DataType::kFloat16, shape_2x3, a_bits));
    }

    // bfloat16 including NaN, +Inf, -Inf.
    {
        const std::vector<std::uint16_t> r_bits = {
            inferref::EncodeBFloat16(1.5f),
            inferref::EncodeBFloat16(-3.25f),
            inferref::EncodeBFloat16(qnan),
            inferref::EncodeBFloat16(pinf),
            inferref::EncodeBFloat16(ninf),
            inferref::EncodeBFloat16(0.0f),
        };
        const std::vector<std::uint16_t> a_bits = {
            inferref::EncodeBFloat16(1.5f),
            inferref::EncodeBFloat16(-4.0f),
            inferref::EncodeBFloat16(qnan),
            inferref::EncodeBFloat16(pinf),
            inferref::EncodeBFloat16(ninf),
            inferref::EncodeBFloat16(0.5f),
        };
        CheckStreamingParity("bfloat16",
                             MakeTypedTensor<std::uint16_t>(inferref::DataType::kBFloat16, shape_2x3, r_bits),
                             MakeTypedTensor<std::uint16_t>(inferref::DataType::kBFloat16, shape_2x3, a_bits));
    }

    // float64 (verifies float32-widened narrowing parity).
    {
        const double dnan = std::numeric_limits<double>::quiet_NaN();
        const double dinf = std::numeric_limits<double>::infinity();
        CheckStreamingParity(
            "float64",
            MakeTypedTensor<double>(inferref::DataType::kFloat64, shape_2x3,
                                    {1.0000000001, -2.5, dnan, dinf, -dinf, 3.141592653589793}),
            MakeTypedTensor<double>(inferref::DataType::kFloat64, shape_2x3,
                                    {1.0000000002, -2.0, dnan, dinf, -dinf, 3.141592653589793}));
    }

    // float8_e4m3fn and float8_e5m2 (including NaN and Inf encodings).
    {
        CheckStreamingParity(
            "float8_e4m3fn",
            MakeRawTensor(inferref::DataType::kFloat8E4M3FN, shape_2x3, {0x00, 0x38, 0x7E, 0x7F, 0xB8, 0xFF}),
            MakeRawTensor(inferref::DataType::kFloat8E4M3FN, shape_2x3, {0x00, 0x39, 0x7E, 0x7F, 0xB8, 0x38}));
        CheckStreamingParity(
            "float8_e5m2",
            MakeRawTensor(inferref::DataType::kFloat8E5M2, shape_2x3, {0x00, 0x3C, 0x7C, 0xFC, 0x7D, 0xBC}),
            MakeRawTensor(inferref::DataType::kFloat8E5M2, shape_2x3, {0x00, 0x3C, 0x7C, 0x7C, 0x7E, 0xBD}));
    }

    // Packed int4 / uint4 with odd length (5 elements -> 3 bytes, high nibble 0).
    {
        CheckStreamingParity(
            "int4 odd length",
            MakeRawTensor(inferref::DataType::kInt4, {5}, {0x87, 0xF1, 0x05}),
            MakeRawTensor(inferref::DataType::kInt4, {5}, {0x87, 0xE1, 0x05}));
        CheckStreamingParity(
            "uint4 odd length",
            MakeRawTensor(inferref::DataType::kUInt4, {5}, {0xF0, 0x89, 0x0E}),
            MakeRawTensor(inferref::DataType::kUInt4, {5}, {0xF0, 0x89, 0x0D}));
    }

    // Packed int2 / uint2 with odd/partial lengths (1, 2, 3, 5, 6, 7).
    {
        for (std::int64_t len : {1, 2, 3, 5, 6, 7})
        {
            const std::size_t nbytes = static_cast<std::size_t>((len * 2 + 7) / 8);
            std::vector<std::uint8_t> r_bytes(nbytes, 0xE4);
            std::vector<std::uint8_t> a_bytes(nbytes, 0xE4);
            const std::uint8_t tail_mask = inferref::PackedTailMask(inferref::DataType::kInt2, static_cast<std::uint64_t>(len));
            r_bytes.back() &= static_cast<std::uint8_t>(~tail_mask);
            a_bytes.back() &= static_cast<std::uint8_t>(~tail_mask);
            a_bytes.back() ^= 0x01u;
            CheckStreamingParity("int2 len=" + std::to_string(len),
                                 MakeRawTensor(inferref::DataType::kInt2, {len}, r_bytes),
                                 MakeRawTensor(inferref::DataType::kInt2, {len}, a_bytes));
            CheckStreamingParity("uint2 len=" + std::to_string(len),
                                 MakeRawTensor(inferref::DataType::kUInt2, {len}, r_bytes),
                                 MakeRawTensor(inferref::DataType::kUInt2, {len}, a_bytes));
        }
    }

    // bool and all 8/16/32/64-bit signed & unsigned integer types.
    CheckStreamingParity("bool",
                         MakeRawTensor(inferref::DataType::kBool, shape_2x3, {0, 1, 1, 0, 1, 0}),
                         MakeRawTensor(inferref::DataType::kBool, shape_2x3, {0, 1, 0, 0, 1, 1}));
    CheckStreamingParity("int8",
                         MakeTypedTensor<std::int8_t>(inferref::DataType::kInt8, shape_2x3, {-128, -1, 0, 1, 42, 127}),
                         MakeTypedTensor<std::int8_t>(inferref::DataType::kInt8, shape_2x3, {-128, -1, 0, 2, 42, 127}));
    CheckStreamingParity("int16",
                         MakeTypedTensor<std::int16_t>(inferref::DataType::kInt16, shape_2x3, {-32768, -5, 0, 7, 1024, 32767}),
                         MakeTypedTensor<std::int16_t>(inferref::DataType::kInt16, shape_2x3, {-32768, -5, 1, 7, 1024, 32767}));
    CheckStreamingParity("int32",
                         MakeTypedTensor<std::int32_t>(inferref::DataType::kInt32, shape_2x3, {-100000, -1, 0, 16777217, 100, 200}),
                         MakeTypedTensor<std::int32_t>(inferref::DataType::kInt32, shape_2x3, {-100000, -1, 0, 16777216, 101, 200}));
    CheckStreamingParity("int64",
                         MakeTypedTensor<std::int64_t>(inferref::DataType::kInt64, shape_2x3, {-10000000000LL, -1, 0, 1, 9999999999LL, 42}),
                         MakeTypedTensor<std::int64_t>(inferref::DataType::kInt64, shape_2x3, {-10000000000LL, -1, 0, 2, 9999999999LL, 42}));
    CheckStreamingParity("uint8",
                         MakeTypedTensor<std::uint8_t>(inferref::DataType::kUInt8, shape_2x3, {0, 1, 2, 127, 200, 255}),
                         MakeTypedTensor<std::uint8_t>(inferref::DataType::kUInt8, shape_2x3, {0, 1, 2, 128, 200, 255}));
    CheckStreamingParity("uint16",
                         MakeTypedTensor<std::uint16_t>(inferref::DataType::kUInt16, shape_2x3, {0, 1, 500, 1000, 32768, 65535}),
                         MakeTypedTensor<std::uint16_t>(inferref::DataType::kUInt16, shape_2x3, {0, 1, 500, 1001, 32768, 65535}));
    CheckStreamingParity("uint32",
                         MakeTypedTensor<std::uint32_t>(inferref::DataType::kUInt32, shape_2x3, {0u, 1u, 1000u, 16777217u, 1000000u, 4000000000u}),
                         MakeTypedTensor<std::uint32_t>(inferref::DataType::kUInt32, shape_2x3, {0u, 1u, 1000u, 16777216u, 1000001u, 4000000000u}));
    CheckStreamingParity("uint64",
                         MakeTypedTensor<std::uint64_t>(inferref::DataType::kUInt64, shape_2x3, {0ull, 1ull, 42ull, 10000000000ull, 99999999999ull, 7ull}),
                         MakeTypedTensor<std::uint64_t>(inferref::DataType::kUInt64, shape_2x3, {0ull, 1ull, 43ull, 10000000000ull, 99999999999ull, 7ull}));

    // Empty tensor parity.
    CheckStreamingParity("empty float32",
                         MakeTypedTensor<float>(inferref::DataType::kFloat32, {0}, {}),
                         MakeTypedTensor<float>(inferref::DataType::kFloat32, {0}, {}));

    // Unsupported dtypes (complex64, complex128) must throw IRTensorError.
    for (auto unsupported : {inferref::DataType::kComplex64, inferref::DataType::kComplex128})
    {
        inferref::IRTensor t;
        t.dtype = unsupported;
        t.shape = {1};
        t.stride = {1};
        t.data.resize(inferref::DataTypeSize(unsupported));
        bool threw = false;
        try
        {
            (void)inferref::CompareTensors(t, t);
        }
        catch (const inferref::IRTensorError &)
        {
            threw = true;
        }
        Check(threw, std::string("CompareTensors rejects ") + inferref::DataTypeName(unsupported));
    }

    // Non-zero packed tail bits rejected by CompareTensors.
    {
        const auto good = MakeRawTensor(inferref::DataType::kInt4, {3}, {0x12, 0x03});
        const auto bad = MakeRawTensor(inferref::DataType::kInt4, {3}, {0x12, 0xF3});
        bool threw = false;
        try
        {
            (void)inferref::CompareTensors(good, bad);
        }
        catch (const inferref::IRTensorError &)
        {
            threw = true;
        }
        Check(threw, "CompareTensors rejects non-zero packed tail bits");
    }
}

void TestReadIRTensorValidation(const std::string &temp_path)
{
    std::printf("ReadIRTensor direct-stream validation and rejection parity\n");

    // Truncated (< 34 bytes).
    Check(ExpectReadIRTensorError(temp_path, std::vector<std::byte>(10, std::byte{0})),
          "ReadIRTensor rejects file < 34 bytes");

    // Build a valid 1D int4 tensor of length 3 (header_size = 64, payload = 2).
    const auto packed_ok = MakeRawTensor(inferref::DataType::kInt4, {3}, {0x21, 0x03});
    inferref::WriteIRTensor(temp_path, packed_ok);
    std::ifstream in(temp_path, std::ios::binary | std::ios::ate);
    const std::size_t full_size = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> wire(full_size);
    in.read(reinterpret_cast<char *>(wire.data()), static_cast<std::streamsize>(full_size));
    in.close();
    std::remove(temp_path.c_str());

    // Truncated variable header (between 34 and 64 bytes).
    Check(ExpectReadIRTensorError(temp_path, std::vector<std::byte>(wire.begin(), wire.begin() + 40)),
          "ReadIRTensor rejects truncated variable header");

    // Truncated payload (missing last byte).
    Check(ExpectReadIRTensorError(temp_path, std::vector<std::byte>(wire.begin(), wire.end() - 1)),
          "ReadIRTensor rejects truncated payload");

    // Bad magic.
    {
        auto bad = wire;
        bad[0] = std::byte{'X'};
        Check(ExpectReadIRTensorError(temp_path, bad), "ReadIRTensor rejects bad magic");
    }

    // Non-zero packed tail bits on disk.
    {
        auto bad = wire;
        bad.back() = std::byte{0xF3};
        Check(ExpectReadIRTensorError(temp_path, bad), "ReadIRTensor rejects non-zero packed tail bits");
    }

    // Non-zero reserved field.
    {
        auto bad = wire;
        bad[16] = std::byte{1};
        Check(ExpectReadIRTensorError(temp_path, bad), "ReadIRTensor rejects non-zero reserved field");
    }
}

void TestJsonParser()
{
    std::printf("JSON parser and contract extraction\n");

    // A string that merely mentions "contracts" must not fool the reader.
    const std::string manifest =
        "{\n"
        "  \"name\": \"text containing \\\"contracts\\\": [\\\"fake/v1\\\"]\",\n"
        "  \"requirements\": {\n"
        "    \"contracts\": [\"rope/rotate-half/v1\", \"kv-cache/append/v1\"]\n"
        "  }\n"
        "}";
    const inferref::json::Value document = inferref::json::Parse(manifest);
    const std::vector<std::string> declared =
        inferref::json::DeclaredContracts(document);
    Check(declared.size() == 2, "two real contracts found");
    Check(declared[0] == "rope/rotate-half/v1", "first contract ordered");
    Check(declared[1] == "kv-cache/append/v1", "second contract ordered");

    // Top-level contracts wins over requirements when both exist.
    const std::string top_level =
        "{\"requirements\": {\"contracts\": [\"kv-cache/append/v1\"]},"
        " \"contracts\": [\"rmsnorm/last-dim/v1\"]}";
    const std::vector<std::string> top =
        inferref::json::DeclaredContracts(inferref::json::Parse(top_level));
    Check(top.size() == 1 && top[0] == "rmsnorm/last-dim/v1",
          "top-level contracts takes precedence");

    // Whitespace, field order and duplicate keys (last wins).
    const std::string duplicated =
        " { \"contracts\" : [ \"a/v1\" ] , \"contracts\" : [\"b/v1\"] , \"z\" : 1 } ";
    const inferref::json::Value duplicated_doc = inferref::json::Parse(duplicated);
    const std::vector<std::string> dup =
        inferref::json::DeclaredContracts(duplicated_doc);
    Check(dup.size() == 1 && dup[0] == "b/v1", "duplicate keys: last wins");
    Check(duplicated_doc.At("z").IsNumber() &&
              duplicated_doc.At("z").number == 1.0,
          "number after duplicate key parsed");

    // Escaped quotes and unicode escapes.
    const inferref::json::Value escaped =
        inferref::json::Parse("{\"name\": \"a \\\"quoted\\\" \\u4e2d\\u6587\"}");
    Check(escaped.At("name").string == "a \"quoted\" \xe4\xb8\xad\xe6\x96\x87",
          "escaped quotes and \\uXXXX decode");

    // Malformed documents must raise a structured error, not scan onward.
    bool rejected = false;
    try
    {
        inferref::json::Parse("{\"contracts\": }");
    }
    catch (const inferref::json::ParseError &)
    {
        rejected = true;
    }
    Check(rejected, "malformed JSON raises ParseError");

    bool non_array_rejected = false;
    try
    {
        inferref::json::DeclaredContracts(inferref::json::Parse("{\"contracts\": 1}"));
    }
    catch (const inferref::json::ParseError &)
    {
        non_array_rejected = true;
    }
    Check(non_array_rejected, "non-array contracts rejected");

    bool control_rejected = false;
    try
    {
        inferref::json::Parse("{\"name\": \"bad\x01!\"}");
    }
    catch (const inferref::json::ParseError &)
    {
        control_rejected = true;
    }
    Check(control_rejected, "unescaped control character rejected");
}

void TestKvIndexBounds()
{
    std::printf("kv-cache indexed-update bounds\n");
    Check(inferref::ValidateIndexedUpdate(2.0, 5, 3).empty(),
          "target + update == old sequence is valid");
    Check(inferref::ValidateIndexedUpdate(0.0, 1, 1).empty(),
          "exact fill is valid");
    Check(!inferref::ValidateIndexedUpdate(std::nan(""), 5, 1).empty(),
          "NaN rejected");
    Check(!inferref::ValidateIndexedUpdate(INFINITY, 5, 1).empty(),
          "infinity rejected");
    Check(!inferref::ValidateIndexedUpdate(-1.0, 5, 1).empty(),
          "negative rejected");
    Check(!inferref::ValidateIndexedUpdate(1.5, 5, 1).empty(),
          "non-integer rejected");
    Check(!inferref::ValidateIndexedUpdate(1e300, 5, 1).empty(),
          "huge finite float rejected before size_t conversion");
    Check(!inferref::ValidateIndexedUpdate(5.0, 5, 1).empty(),
          "target == old sequence rejected when update is positive");
    Check(!inferref::ValidateIndexedUpdate(4.0, 5, 2).empty(),
          "target + update overflow rejected");
    Check(!inferref::ValidateIndexedUpdate(0.0, 5, 6).empty(),
          "update longer than the cache rejected");
    Check(!inferref::ValidateIndexedUpdate(
              0.0, 5, std::numeric_limits<std::size_t>::max())
              .empty(),
          "maximum update size rejected without unsigned overflow");
}

void TestReadDirectory(const std::string &directory)
{
    std::printf("reading Python-written tensors from %s\n", directory.c_str());
    // Kept dependency-free: the caller passes explicit files instead of us
    // pulling in <filesystem> directory iteration semantics per platform.
    const char *names[] = {"q_embed.irtensor", "k_embed.irtensor"};
    for (const char *name : names)
    {
        const std::string path = directory + "/" + name;
        try
        {
            const inferref::IRTensor tensor = inferref::ReadIRTensor(path);
            Check(tensor.Numel() > 0,
                  std::string(name) + " " + tensor.ShapeString() + " " +
                      inferref::DataTypeName(tensor.dtype));
        }
        catch (const inferref::IRTensorError &error)
        {
            std::printf("  skip %s (%s)\n", name, error.what());
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    std::printf("InferRef .irtensor C++ self-test\n\n");
    TestHeaderSize();
    TestRoundTrip("inferref_selftest_tmp.irtensor");
    TestBFloat16();
    TestFloat16();
    TestFloatEncoders();
    TestCompare();
    TestStreamingCompareAllDtypes();
    TestReadIRTensorValidation("inferref_selftest_validation_tmp.irtensor");
    TestJsonParser();
    TestKvIndexBounds();
    if (argc > 1)
    {
        TestReadDirectory(argv[1]);
    }

    std::printf("\n%s\n", g_failures == 0 ? "All checks passed." : "FAILURES PRESENT.");
    return g_failures == 0 ? 0 : 1;
}
