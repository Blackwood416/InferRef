// Self-test for the C++ testcase 0.4 quantization ABI (InferRef 0.12 M1).
//
// Covers:
//   - QuantizationSpec parsing and null-aware axis/group_size/zero_point.
//   - Loading 0.1-0.4 testcases, the top-level quantization_parameters
//     collection (value_id key), and every fail-closed validation rule.
//   - DequantizeInputToFloat32 for affine-int8/int4/uint4 (per_tensor,
//     per_axis, per_group), nf4/v1/lut (per_block/per_group), scaled FP8
//     e4m3fn/e5m2 (per_tensor/per_axis/per_group/per_block), MLX affine
//     uint2/3/4/5/6/8 per_group with float32/float16/bfloat16 scale/bias, and
//     MLX microscaling mxfp4/mxfp8/nvfp4 with E8M0/FP8 scales and optional
//     nvfp4 global scale, compared as float32 bits.
//   - Every fail-closed rule with a negative manifest.
//
// With one argument it also loads a Python-generated golden directory
// (goldens.json) and compares the C++ dequantizer with the Python reference
// bit-for-bit.  Run it with no arguments for the self-contained checks.

#include <inferref/testcase.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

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

std::string ShapeJson(const std::vector<std::int64_t> &shape)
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

std::string StrideJson(const std::vector<std::int64_t> &shape)
{
    std::vector<std::int64_t> stride(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    return ShapeJson(stride);
}

inferref::IRTensor MakeFloat32(const std::vector<std::int64_t> &shape,
                               const std::vector<float> &values)
{
    inferref::IRTensor tensor;
    tensor.dtype = inferref::DataType::kFloat32;
    tensor.shape = shape;
    tensor.stride.assign(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    tensor.data.resize(values.size() * sizeof(float));
    if (!values.empty())
        std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    return tensor;
}

inferref::IRTensor MakeInt8(const std::vector<std::int64_t> &shape,
                            const std::vector<int> &values)
{
    inferref::IRTensor tensor;
    tensor.dtype = inferref::DataType::kInt8;
    tensor.shape = shape;
    tensor.stride.assign(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    tensor.data.resize(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        tensor.data[i] = static_cast<std::byte>(static_cast<std::uint8_t>(values[i]));
    return tensor;
}

inferref::IRTensor MakeUInt8(const std::vector<std::int64_t> &shape,
                             const std::vector<int> &values)
{
    inferref::IRTensor tensor = MakeInt8(shape, values);
    tensor.dtype = inferref::DataType::kUInt8;
    return tensor;
}

// Pack signed/unsigned 4-bit codes low nibble first, like the .irtensor v2
// wire format (odd tails leave the high nibble zero).
inferref::IRTensor MakePacked4(inferref::DataType dtype,
                               const std::vector<std::int64_t> &shape,
                               const std::vector<int> &codes)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride.assign(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    tensor.data.assign((codes.size() + 1) / 2, std::byte{0});
    for (std::size_t i = 0; i < codes.size(); ++i)
    {
        const int nibble = codes[i] & 0x0F;
        if (i % 2 == 0)
            tensor.data[i / 2] = static_cast<std::byte>(nibble);
        else
            tensor.data[i / 2] = static_cast<std::byte>(
                static_cast<std::uint8_t>(tensor.data[i / 2]) |
                static_cast<std::uint8_t>(nibble << 4));
    }
    return tensor;
}

// Pack signed/unsigned 2-bit codes LSB-first, four codes per byte, like the
// .irtensor v2 wire format (non-zero tails leave the high bits zero).
inferref::IRTensor MakePacked2(inferref::DataType dtype,
                               const std::vector<std::int64_t> &shape,
                               const std::vector<int> &codes)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride.assign(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    tensor.data.assign((codes.size() + 3) / 4, std::byte{0});
    for (std::size_t i = 0; i < codes.size(); ++i)
    {
        const int code = codes[i] & 0x03;
        const auto current = static_cast<std::uint8_t>(tensor.data[i / 4]);
        tensor.data[i / 4] = static_cast<std::byte>(
            static_cast<std::uint8_t>(current | (code << (2 * (i % 4)))));
    }
    return tensor;
}

inferref::IRTensor MakeFloat8(inferref::DataType dtype,
                               const std::vector<std::int64_t> &shape,
                               const std::vector<int> &bits)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride.assign(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    tensor.data.resize(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
    {
        tensor.data[i] = static_cast<std::byte>(
            static_cast<std::uint8_t>(bits[i] & 0xFF));
    }
    return tensor;
}

inferref::IRTensor MakeFloat8E4M3(const std::vector<std::int64_t> &shape,
                                  const std::vector<int> &bits)
{
    return MakeFloat8(inferref::DataType::kFloat8E4M3FN, shape, bits);
}

inferref::IRTensor MakeFloat8E5M2(const std::vector<std::int64_t> &shape,
                                  const std::vector<int> &bits)
{
    return MakeFloat8(inferref::DataType::kFloat8E5M2, shape, bits);
}

inferref::IRTensor MakeReduced16(inferref::DataType dtype,
                                 const std::vector<std::int64_t> &shape,
                                 const std::vector<std::uint16_t> &bits)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride.assign(shape.size(), 1);
    std::int64_t running = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = running;
        running *= shape[i] == 0 ? 1 : shape[i];
    }
    tensor.data.resize(bits.size() * sizeof(std::uint16_t));
    if (!bits.empty())
        std::memcpy(tensor.data.data(), bits.data(), tensor.data.size());
    return tensor;
}

inferref::IRTensor MakeFloat16Bits(const std::vector<std::int64_t> &shape,
                                   const std::vector<std::uint16_t> &bits)
{
    return MakeReduced16(inferref::DataType::kFloat16, shape, bits);
}

inferref::IRTensor MakeBFloat16Bits(const std::vector<std::int64_t> &shape,
                                    const std::vector<std::uint16_t> &bits)
{
    return MakeReduced16(inferref::DataType::kBFloat16, shape, bits);
}

inferref::IRTensor MakeNf4Codebook()
{
    const float table[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f,
        -0.39491748809814453f, -0.28444138169288635f,
        -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
        0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
        0.7229568362236023f, 1.0f,
    };
    return MakeFloat32({16}, std::vector<float>(table, table + 16));
}

void WriteFile(const std::string &path, const std::string &text)
{
    std::filesystem::path target(path);
    if (target.has_parent_path())
        std::filesystem::create_directories(target.parent_path());
    std::ofstream stream(path, std::ios::binary);
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string ReadFile(const std::string &path)
{
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

void WriteTensor(const std::string &path, const inferref::IRTensor &tensor)
{
    std::filesystem::path target(path);
    if (target.has_parent_path())
        std::filesystem::create_directories(target.parent_path());
    inferref::WriteIRTensor(path, tensor);
}

std::string Metadata(const std::string &dtype,
                     const std::vector<std::int64_t> &shape, std::int64_t value_id)
{
    return "\"dtype\": " + std::string("\"") + dtype + "\", \"shape\": " +
           ShapeJson(shape) + ", \"stride\": " + StrideJson(shape) +
           ", \"storage_offset\": 0, \"contiguous\": true, "
           "\"runtime_object_id\": null, \"storage_id\": " +
           std::to_string(value_id) + ", \"storage_version\": 0";
}

struct DescriptorFields
{
    std::string format_version = "1.0";
    std::string scheme = "affine-int8/v1";
    std::string storage_dtype = "int8";
    std::vector<std::int64_t> logical_shape = {2, 3};
    std::int64_t scale_value_id = 10;
    std::string zero_point_value_id = "11";
    std::string bias_value_id;
    std::string granularity = "per_tensor";
    std::string axis = "null";
    std::string group_size = "null";
    std::int64_t codebook_value_id = 12;
    std::string codebook = "bitsandbytes-nf4/v1";
    std::string compute_dtype = "float32";
    std::string rounding;
    std::string saturation;
    std::string block_shape;
    std::string global_scale_value_id;
    std::string extra_fields;
};

std::string Descriptor(const DescriptorFields &fields)
{
    const bool codebook_scheme =
        fields.scheme == "nf4/v1" || fields.scheme == "lut-q2/v1" ||
        fields.scheme == "lut-q4/v1";
    const std::string rounding = fields.rounding.empty()
        ? (codebook_scheme ? "none" : "nearest_even")
        : fields.rounding;
    const std::string saturation = fields.saturation.empty()
        ? (codebook_scheme ? "none" : "clamp")
        : fields.saturation;
    std::string text =
        "{\"format\": \"inferref-quantization\", \"format_version\": \"" +
        fields.format_version + "\", \"scheme\": \"" + fields.scheme +
        "\", \"storage_dtype\": \"" + fields.storage_dtype +
        "\", \"logical_shape\": " + ShapeJson(fields.logical_shape) +
        ", \"scale_value_id\": " + std::to_string(fields.scale_value_id) +
        ", \"zero_point_value_id\": " + fields.zero_point_value_id +
        (fields.bias_value_id.empty()
             ? std::string()
             : ", \"bias_value_id\": " + fields.bias_value_id) +
        ", \"granularity\": \"" + fields.granularity + "\", \"axis\": " +
        fields.axis + ", \"group_size\": " + fields.group_size +
        ", \"compute_dtype\": \"" + fields.compute_dtype +
        "\", \"rounding\": \"" + rounding + "\", \"saturation\": \"" +
        saturation + "\"";
    if (codebook_scheme)
    {
        text += ", \"codebook_value_id\": " +
                std::to_string(fields.codebook_value_id) + ", \"codebook\": \"" +
                fields.codebook + "\"";
    }
    if (!fields.block_shape.empty())
        text += ", \"block_shape\": " + fields.block_shape;
    if (!fields.global_scale_value_id.empty())
        text += ", \"global_scale_value_id\": " +
                fields.global_scale_value_id;
    if (!fields.extra_fields.empty())
        text += ", " + fields.extra_fields;
    return text + "}";
}

std::string ValueRecord(std::int64_t id, const std::string &dtype,
                        const std::vector<std::int64_t> &shape,
                        const std::string &descriptor = std::string())
{
    std::string text = "{\"id\": " + std::to_string(id) + ", " +
                       Metadata(dtype, shape, id) +
                       ", \"role\": \"parameter\", \"producer\": null";
    if (!descriptor.empty())
        text += ", \"quantization\": " + descriptor;
    return text + "}";
}

std::string InputRole(const std::string &name, std::int64_t value_id,
                      const std::string &payload, const std::string &dtype,
                      const std::vector<std::int64_t> &shape,
                      const std::string &descriptor)
{
    return "{\"name\": \"" + name + "\", \"value_id\": " +
           std::to_string(value_id) + ", \"payload\": \"" + payload + "\", " +
           Metadata(dtype, shape, value_id) + ", \"quantization\": " +
           descriptor + "}";
}

std::string PlainInputRole(const std::string &name, const std::string &payload)
{
    return "{\"name\": \"" + name + "\", \"payload\": \"" + payload + "\"}";
}

std::string ParameterEntry(std::int64_t id, const std::string &payload,
                           const std::string &dtype,
                           const std::vector<std::int64_t> &shape,
                           const std::string &nbytes = std::string(),
                           const std::string &key = "value_id")
{
    std::string text = "{\"" + key + "\": " + std::to_string(id) +
                       ", \"name\": \"v" + std::to_string(id) +
                       "\", \"payload\": \"" + payload + "\", " +
                       Metadata(dtype, shape, id);
    if (!nbytes.empty())
        text += ", \"nbytes\": " + nbytes;
    return text + "}";
}

std::string Manifest(const std::string &input_roles, const std::string &values,
                     const std::string &parameters,
                     const std::string &version = "0.4")
{
    std::string text =
        "{\"format\": \"inferref-testcase\", \"format_version\": \"" + version +
        "\", \"origin\": {\"region\": \"quantization/selftest/v1\"}, "
        "\"inputs\": [" + input_roles + "], "
        "\"outputs\": [{\"name\": \"y\"}], \"nodes\": [], "
        "\"values\": [" + values + "]";
    if (!parameters.empty())
        text += ", \"quantization_parameters\": [" + parameters + "]";
    return text + "}";
}

std::string BeginCase(const std::string &base, const std::string &name)
{
    const std::string dir = base + "/" + name;
    std::filesystem::create_directories(dir);
    return dir;
}

void WriteManifest(const std::string &dir, const std::string &manifest)
{
    WriteFile(dir + "/testcase.json", manifest);
}

std::uint32_t FloatBits(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool BitsEqual(const std::vector<float> &actual,
               const std::vector<std::uint32_t> &expected)
{
    if (actual.size() != expected.size())
        return false;
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        if (FloatBits(actual[i]) != expected[i])
        {
            std::printf("       first mismatch at %zu: got 0x%08x, want 0x%08x\n",
                        i, FloatBits(actual[i]), expected[i]);
            return false;
        }
    }
    return true;
}

void ExpectLoadRejected(const std::string &dir, const std::string &what,
                        const std::string &expected)
{
    bool rejected = false;
    std::string message;
    try
    {
        (void)inferref::Testcase::Load(dir);
    }
    catch (const inferref::TestcaseError &error)
    {
        message = error.what();
        rejected = message.find(expected) != std::string::npos;
    }
    Check(rejected, what);
    if (!rejected)
        std::printf("       expected '%s', got: %s\n", expected.c_str(),
                    message.empty() ? "(no error)" : message.c_str());
}

void ExpectDequantizeRejected(const inferref::Testcase &testcase,
                              const std::string &input, const std::string &what,
                              const std::string &expected)
{
    bool rejected = false;
    std::string message;
    try
    {
        (void)testcase.DequantizeInputToFloat32(input);
    }
    catch (const inferref::TestcaseError &error)
    {
        message = error.what();
        rejected = message.find(expected) != std::string::npos;
    }
    Check(rejected, what);
    if (!rejected)
        std::printf("       expected '%s', got: %s\n", expected.c_str(),
                    message.empty() ? "(no error)" : message.c_str());
}

// ---------------------------------------------------------------------------
// Self-contained positive cases: every scheme, granularity, and odd tail.
// ---------------------------------------------------------------------------

void TestAffineInt8PerTensor(const std::string &base)
{
    std::printf("affine-int8/v1 per_tensor with an asymmetric zero point\n");
    const std::string dir = BeginCase(base, "positive-int8-per-tensor");
    WriteTensor(dir + "/inputs/weight.irtensor",
                MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
    WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                MakeFloat32({}, {0.5f}));
    WriteTensor(dir + "/quantization_parameters/v11.irtensor",
                MakeInt8({}, {3}));

    DescriptorFields fields;
    fields.logical_shape = {2, 3};
    const std::string descriptor = Descriptor(fields);
    WriteManifest(dir, Manifest(
        InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                  descriptor),
        ValueRecord(100, "int8", {2, 3}, descriptor) + ", " +
            ValueRecord(10, "float32", {}) + ", " + ValueRecord(11, "int8", {}),
        ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
            ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                  "int8", {})));

    const inferref::Testcase testcase = inferref::Testcase::Load(dir);
    Check(testcase.FormatVersion() == "0.4", "FormatVersion() is 0.4");
    Check(testcase.HasInputQuantization("weight"), "input weight is quantized");
    Check(testcase.InputQuantization("weight").scheme == "affine-int8/v1",
          "descriptor scheme");
    Check(testcase.QuantizationParameterIds() ==
              std::vector<std::int64_t>({10, 11}),
          "parameter IDs are [10, 11]");
    Check(testcase.QuantizationParameter(10).AsFloat32()[0] == 0.5f,
          "QuantizationParameter(10) returns the scale");
    Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                    {0xc2830000u, 0xc0400000u, 0xbfc00000u, 0xbf800000u,
                     0x3f800000u, 0x42780000u}),
          "float32 bits match (code - 3) * 0.5");
}

void TestNf4PerBlock(const std::string &base)
{
    std::printf("nf4/v1 per_block with a zero scale and negative zero results\n");
    const std::string dir = BeginCase(base, "positive-nf4-per-block");
    WriteTensor(dir + "/inputs/weight.irtensor",
                MakePacked4(inferref::DataType::kUInt4, {2, 3},
                            {0, 1, 2, 3, 4, 5}));
    WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                MakeFloat32({2}, {0.5f, 0.0f}));
    WriteTensor(dir + "/quantization_parameters/v12.irtensor", MakeNf4Codebook());

    DescriptorFields fields;
    fields.scheme = "nf4/v1";
    fields.storage_dtype = "uint4";
    fields.logical_shape = {2, 3};
    fields.zero_point_value_id = "null";
    fields.granularity = "per_block";
    fields.group_size = "4";
    const std::string descriptor = Descriptor(fields);
    WriteManifest(dir, Manifest(
        InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {2, 3},
                  descriptor),
        ValueRecord(100, "uint4", {2, 3}, descriptor) + ", " +
            ValueRecord(10, "float32", {2}) + ", " +
            ValueRecord(12, "float32", {16}),
        ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {2}) +
            ", " + ParameterEntry(12, "quantization_parameters/v12.irtensor",
                                  "float32", {16})));

    const inferref::Testcase testcase = inferref::Testcase::Load(dir);
    Check(testcase.InputQuantization("weight").IsNf4(), "descriptor is NF4");
    Check(!testcase.InputQuantization("weight").has_axis,
          "NF4 axis is explicitly null");
    Check(!testcase.InputQuantization("weight").has_zero_point,
          "NF4 zero point is explicitly null");
    Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                    {0xbf000000u, 0xbeb239b1u, 0xbe866b30u, 0xbe4a32a0u,
                     0x80000000u, 0x80000000u}),
          "float32 bits include negative zero from a zero block scale");
}

void TestAffineInt4PerAxis(const std::string &base)
{
    std::printf("affine-int4/v1 per_axis with an odd packed tail\n");
    const std::string dir = BeginCase(base, "positive-int4-per-axis");
    WriteTensor(dir + "/inputs/weight.irtensor",
                MakePacked4(inferref::DataType::kInt4, {3, 3},
                            {-8, -7, -6, -5, -4, -3, -2, -1, 0}));
    WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                MakeFloat32({3}, {0.5f, 0.25f, 0.125f}));
    WriteTensor(dir + "/quantization_parameters/v11.irtensor",
                MakeInt8({3}, {-1, 3, 7}));

    DescriptorFields fields;
    fields.scheme = "affine-int4/v1";
    fields.storage_dtype = "int4";
    fields.logical_shape = {3, 3};
    fields.granularity = "per_axis";
    fields.axis = "1";
    fields.group_size = "null";
    const std::string descriptor = Descriptor(fields);
    WriteManifest(dir, Manifest(
        InputRole("weight", 100, "inputs/weight.irtensor", "int4", {3, 3},
                  descriptor),
        ValueRecord(100, "int4", {3, 3}, descriptor) + ", " +
            ValueRecord(10, "float32", {3}) + ", " + ValueRecord(11, "int8", {3}),
        ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {3}) +
            ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                  "int8", {3})));

    const inferref::Testcase testcase = inferref::Testcase::Load(dir);
    Check(testcase.InputQuantization("weight").has_axis &&
              testcase.InputQuantization("weight").axis == 1,
          "descriptor axis is 1");
    Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                    {0xc0600000u, 0xc0200000u, 0xbfd00000u, 0xc0000000u,
                     0xbfe00000u, 0xbfa00000u, 0xbf000000u, 0xbf800000u,
                     0xbf600000u}),
          "float32 bits for the 9-element int4 tail");
}

void TestAffineUInt4PerGroup(const std::string &base)
{
    std::printf("affine-uint4/v1 per_group with a short final group\n");
    const std::string dir = BeginCase(base, "positive-uint4-per-group");
    WriteTensor(dir + "/inputs/weight.irtensor",
                MakePacked4(inferref::DataType::kUInt4, {2, 3},
                            {2, 7, 12, 1, 6, 11}));
    WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                MakeFloat32({2, 2}, {0.5f, 0.25f, 0.125f, 0.75f}));
    WriteTensor(dir + "/quantization_parameters/v11.irtensor",
                MakeUInt8({2, 2}, {2, 4, 6, 8}));

    DescriptorFields fields;
    fields.scheme = "affine-uint4/v1";
    fields.storage_dtype = "uint4";
    fields.logical_shape = {2, 3};
    fields.granularity = "per_group";
    fields.axis = "1";
    fields.group_size = "2";
    const std::string descriptor = Descriptor(fields);
    WriteManifest(dir, Manifest(
        InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {2, 3},
                  descriptor),
        ValueRecord(100, "uint4", {2, 3}, descriptor) + ", " +
            ValueRecord(10, "float32", {2, 2}) + ", " +
            ValueRecord(11, "uint8", {2, 2}),
        ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {2, 2}) +
            ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                  "uint8", {2, 2})));

    const inferref::Testcase testcase = inferref::Testcase::Load(dir);
    Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                    {0x00000000u, 0x40200000u, 0x40000000u, 0xbf200000u,
                     0x00000000u, 0x40100000u}),
          "float32 bits for per_group uint4");
}

// ---------------------------------------------------------------------------
// Wave 1: 2-bit wire format, LUT-Q2/Q4, and scaled FP8.
// ---------------------------------------------------------------------------

void TestTwoBitPackedWire(const std::string &base)
{
    std::printf("2-bit wire codes, LSB-first decoding, and tail masks\n");
    using inferref::DataType;
    Check(inferref::DataTypeName(DataType::kInt2) == std::string("int2"),
          "DataTypeName(int2)");
    Check(inferref::DataTypeName(DataType::kUInt2) == std::string("uint2"),
          "DataTypeName(uint2)");
    for (const DataType dtype : {DataType::kInt2, DataType::kUInt2,
                                 DataType::kInt4, DataType::kUInt4})
    {
        Check(inferref::IsPacked(dtype),
              std::string("IsPacked(") + inferref::DataTypeName(dtype) + ")");
        Check(inferref::DataTypeSize(dtype) == 0,
              std::string("DataTypeSize(") + inferref::DataTypeName(dtype) + ") is 0");
    }
    Check(inferref::DataTypeBits(DataType::kInt2) == 2 &&
              inferref::DataTypeBits(DataType::kUInt2) == 2,
          "DataTypeBits(int2/uint2) is 2");
    Check(inferref::DataTypeBits(DataType::kInt4) == 4 &&
              inferref::DataTypeBits(DataType::kUInt4) == 4,
          "DataTypeBits(int4/uint4) is 4");
    for (std::uint64_t numel = 0; numel < 10; ++numel)
    {
        Check(inferref::PayloadSize(DataType::kInt2, numel) == (numel + 3) / 4 &&
                  inferref::PayloadSize(DataType::kUInt2, numel) == (numel + 3) / 4,
              "PayloadSize 2-bit ceil(numel/4) for " + std::to_string(numel));
    }

    for (const DataType dtype : {DataType::kInt2, DataType::kUInt2})
    {
        const bool signed_two = dtype == DataType::kInt2;
        const std::vector<int> pattern = signed_two
            ? std::vector<int>({-2, -1, 0, 1})
            : std::vector<int>({0, 1, 2, 3});
        for (int tail = 0; tail < 4; ++tail)
        {
            const int count = 4 + tail;
            std::vector<int> codes;
            for (int i = 0; i < count; ++i)
                codes.push_back(pattern[static_cast<std::size_t>(i % 4)]);
            const std::string label =
                std::string(inferref::DataTypeName(dtype)) + "-tail" +
                std::to_string(tail);
            const inferref::IRTensor tensor =
                MakePacked2(dtype, {count}, codes);
            const std::string path = base + "/two-bit/" + label + ".irtensor";
            WriteTensor(path, tensor);
            const inferref::IRTensor loaded = inferref::ReadIRTensor(path);
            Check(loaded.dtype == dtype && loaded.shape == std::vector<std::int64_t>({count}) &&
                      loaded.data == tensor.data,
                  label + ": wire round-trip preserves dtype/shape/payload");
            const std::vector<float> actual = loaded.AsFloat32();
            bool values_match = actual.size() == static_cast<std::size_t>(count);
            for (int i = 0; values_match && i < count; ++i)
                values_match = actual[static_cast<std::size_t>(i)] ==
                               static_cast<float>(pattern[static_cast<std::size_t>(i % 4)]);
            Check(values_match, label + ": LSB-first decoding");

            const auto tail_mask = inferref::PackedTailMask(
                dtype, static_cast<std::uint64_t>(count));
            if (tail == 0)
            {
                Check(tail_mask == 0, label + ": full byte has zero tail mask");
                continue;
            }
            Check(tail_mask != 0, label + ": partial byte has a nonzero tail mask");
            inferref::IRTensor bad = tensor;
            bad.data.back() = static_cast<std::byte>(
                static_cast<std::uint8_t>(bad.data.back()) | tail_mask);
            bool as_float_rejected = false;
            try
            {
                (void)bad.AsFloat32();
            }
            catch (const inferref::IRTensorError &error)
            {
                as_float_rejected =
                    std::string(error.what()).find("tail bits") != std::string::npos;
            }
            Check(as_float_rejected, label + ": AsFloat32 rejects non-zero tail bits");
            bool write_rejected = false;
            try
            {
                inferref::WriteIRTensor(base + "/two-bit/bad-" + label + ".irtensor", bad);
            }
            catch (const inferref::IRTensorError &error)
            {
                write_rejected =
                    std::string(error.what()).find("tail bits") != std::string::npos;
            }
            Check(write_rejected, label + ": WriteIRTensor rejects non-zero tail bits");

            const std::string bytes = ReadFile(path);
            std::vector<std::byte> blob(bytes.size());
            std::memcpy(blob.data(), bytes.data(), bytes.size());
            blob.back() = static_cast<std::byte>(
                static_cast<std::uint8_t>(blob.back()) | tail_mask);
            bool decode_rejected = false;
            try
            {
                (void)inferref::DecodeIRTensor(blob.data(), blob.size());
            }
            catch (const inferref::IRTensorError &error)
            {
                decode_rejected =
                    std::string(error.what()).find("tail bits") != std::string::npos;
            }
            Check(decode_rejected, label + ": DecodeIRTensor rejects non-zero tail bits");
        }
    }

    inferref::IRTensor int4 = MakePacked4(DataType::kInt4, {1}, {0});
    int4.data[0] = std::byte{0x10};
    bool int4_rejected = false;
    try
    {
        inferref::WriteIRTensor(base + "/two-bit/bad-int4-tail.irtensor", int4);
    }
    catch (const inferref::IRTensorError &error)
    {
        int4_rejected = std::string(error.what()) ==
                        "unused high nibble must be zero";
    }
    Check(int4_rejected, "int4 odd tail still uses the high-nibble message");
    bool int4_as_float_rejected = false;
    try
    {
        (void)int4.AsFloat32();
    }
    catch (const inferref::IRTensorError &error)
    {
        int4_as_float_rejected = std::string(error.what()) ==
                                 "unused high nibble must be zero";
    }
    Check(int4_as_float_rejected,
          "int4 AsFloat32 rejects a non-zero high nibble");
}

void TestLutQ2PerBlock(const std::string &base)
{
    std::printf("lut-q2/v1 per_block with flattened cross-row blocks\n");
    const std::string dir = BeginCase(base, "positive-lut-q2-per-block");
    WriteTensor(dir + "/inputs/weight.irtensor",
                MakePacked2(inferref::DataType::kUInt2, {2, 3},
                            {0, 1, 2, 3, 2, 1}));
    WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                MakeFloat32({2}, {0.25f, 2.0f}));
    WriteTensor(dir + "/quantization_parameters/v12.irtensor",
                MakeFloat32({4}, {0.5f, -1.25f, 2.0f, 3.5f}));

    DescriptorFields fields;
    fields.scheme = "lut-q2/v1";
    fields.storage_dtype = "uint2";
    fields.logical_shape = {2, 3};
    fields.zero_point_value_id = "null";
    fields.granularity = "per_block";
    fields.axis = "null";
    fields.group_size = "4";
    fields.codebook_value_id = 12;
    fields.codebook = "custom-q2/v1";
    const std::string descriptor = Descriptor(fields);
    WriteManifest(dir, Manifest(
        InputRole("weight", 100, "inputs/weight.irtensor", "uint2", {2, 3},
                  descriptor),
        ValueRecord(100, "uint2", {2, 3}, descriptor) + ", " +
            ValueRecord(10, "float32", {2}) + ", " +
            ValueRecord(12, "float32", {4}),
        ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {2}) +
            ", " + ParameterEntry(12, "quantization_parameters/v12.irtensor",
                                  "float32", {4})));

    const inferref::Testcase testcase = inferref::Testcase::Load(dir);
    const inferref::QuantizationSpec &spec =
        testcase.InputQuantization("weight");
    Check(spec.IsLut() && spec.IsCodebookScheme(), "descriptor is a LUT codebook scheme");
    Check(spec.CodebookLength() == 4, "LUT-Q2 codebook length is 4");
    Check(spec.ParameterShape() == std::vector<std::int64_t>({2}),
          "flattened per_block scale shape is [2]");
    Check(spec.CodeRange() == std::pair<std::int64_t, std::int64_t>({0, 3}),
          "uint2 code range is [0, 3]");
    Check(spec.ZeroPointDtype() == "uint8", "uint2 zero-point dtype is uint8");
    Check(spec.Dependencies() == std::vector<std::int64_t>({10, 12}),
          "LUT dependencies are scale and codebook");
    Check(testcase.QuantizationParameterIds() ==
              std::vector<std::int64_t>({10, 12}),
          "parameter IDs are [10, 12]");
    Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                    {0x3e000000u, 0xbea00000u, 0x3f000000u, 0x3f600000u,
                     0x40800000u, 0xc0200000u}),
          "float32 bits for LUT-Q2 cross-row blocks");
}

void TestLutQ4PerGroup(const std::string &base)
{
    std::printf("lut-q4/v1 per_group with a 16-entry codebook and odd tail\n");
    const std::string dir = BeginCase(base, "positive-lut-q4-per-group");
    WriteTensor(dir + "/inputs/weight.irtensor",
                MakePacked4(inferref::DataType::kUInt4, {3, 3},
                            {0, 1, 2, 3, 4, 5, 6, 7, 8}));
    WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                MakeFloat32({3}, {0.5f, 2.0f, 1.0f}));
    std::vector<float> codebook;
    for (int i = 0; i < 16; ++i)
        codebook.push_back((static_cast<float>(i) - 8.0f) * 0.25f);
    WriteTensor(dir + "/quantization_parameters/v12.irtensor",
                MakeFloat32({16}, codebook));

    DescriptorFields fields;
    fields.scheme = "lut-q4/v1";
    fields.storage_dtype = "uint4";
    fields.logical_shape = {3, 3};
    fields.zero_point_value_id = "null";
    fields.granularity = "per_group";
    fields.axis = "null";
    fields.group_size = "4";
    fields.codebook_value_id = 12;
    fields.codebook = "custom-q4/v1";
    const std::string descriptor = Descriptor(fields);
    WriteManifest(dir, Manifest(
        InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {3, 3},
                  descriptor),
        ValueRecord(100, "uint4", {3, 3}, descriptor) + ", " +
            ValueRecord(10, "float32", {3}) + ", " +
            ValueRecord(12, "float32", {16}),
        ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {3}) +
            ", " + ParameterEntry(12, "quantization_parameters/v12.irtensor",
                                  "float32", {16})));

    const inferref::Testcase testcase = inferref::Testcase::Load(dir);
    const inferref::QuantizationSpec &spec =
        testcase.InputQuantization("weight");
    Check(spec.IsLut() && spec.CodebookLength() == 16,
          "LUT-Q4 codebook length is 16");
    Check(spec.ParameterShape() == std::vector<std::int64_t>({3}),
          "flattened per_group scale shape is [3]");
    Check(spec.CodeRange() == std::pair<std::int64_t, std::int64_t>({0, 15}),
          "uint4 code range is [0, 15]");
    Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                    {0xbf800000u, 0xbf600000u, 0xbf400000u, 0xbf200000u,
                     0xc0000000u, 0xbfc00000u, 0xbf800000u, 0xbf000000u,
                     0x00000000u}),
          "float32 bits for LUT-Q4 flattened blocks");
}

void TestScaledFp8(const std::string &base)
{
    std::printf("scaled FP8 e4m3fn/e5m2 per_tensor, per_axis and per_block\n");
    {
        const std::string dir = BeginCase(base, "positive-fp8-per-tensor");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E4M3({2, 3}, {0x38, 0xB8, 0x30, 0x40, 0x00, 0x80}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));

        DescriptorFields fields;
        fields.scheme = "scaled-fp8-e4m3fn/v1";
        fields.storage_dtype = "float8_e4m3fn";
        fields.logical_shape = {2, 3};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_tensor";
        fields.axis = "null";
        fields.group_size = "null";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e4m3fn",
                      {2, 3}, descriptor),
            ValueRecord(100, "float8_e4m3fn", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsScaledFp8() && !spec.has_zero_point && !spec.has_codebook,
              "FP8 descriptor has no zero point or codebook");
        Check(spec.ParameterShape().empty(), "per_tensor scale shape is []");
        Check(spec.Dependencies() == std::vector<std::int64_t>({10}),
              "FP8 dependencies are the scale only");
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        {0x3f000000u, 0xbf000000u, 0x3e800000u, 0x3f800000u,
                         0x00000000u, 0x80000000u}),
              "float32 bits for FP8 per_tensor including signed zero");
    }
    {
        const std::string dir = BeginCase(base, "positive-fp8-per-axis");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E4M3({1, 2, 2, 4},
                                   {0x38, 0x30, 0x40, 0xB8, 0x38, 0x30, 0x40, 0xB8,
                                    0x38, 0x30, 0x40, 0xB8, 0x38, 0x30, 0x40, 0xB8}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2}, {0.5f, 2.0f}));

        DescriptorFields fields;
        fields.scheme = "scaled-fp8-e4m3fn/v1";
        fields.storage_dtype = "float8_e4m3fn";
        fields.logical_shape = {1, 2, 2, 4};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_axis";
        fields.axis = "1";
        fields.group_size = "null";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e4m3fn",
                      {1, 2, 2, 4}, descriptor),
            ValueRecord(100, "float8_e4m3fn", {1, 2, 2, 4}, descriptor) + ", " +
                ValueRecord(10, "float32", {2}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {2})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        Check(testcase.InputQuantization("weight").ParameterShape() ==
                  std::vector<std::int64_t>({2}),
              "per_axis scale shape is [2]");
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        {0x3f000000u, 0x3e800000u, 0x3f800000u, 0xbf000000u,
                         0x3f000000u, 0x3e800000u, 0x3f800000u, 0xbf000000u,
                         0x40000000u, 0x3f800000u, 0x40800000u, 0xc0000000u,
                         0x40000000u, 0x3f800000u, 0x40800000u, 0xc0000000u}),
              "float32 bits for FP8 per_axis broadcast");
    }
    {
        // E5M2 per_tensor with the M3 (none, none) policy and block_shape null.
        const std::string dir = BeginCase(base, "positive-fp8-e5m2-per-tensor");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E5M2({2, 3},
                                   {0x00, 0x80, 0x3C, 0xBC, 0x7B, 0xFB}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));

        DescriptorFields fields;
        fields.scheme = "scaled-fp8-e5m2/v1";
        fields.storage_dtype = "float8_e5m2";
        fields.logical_shape = {2, 3};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_tensor";
        fields.axis = "null";
        fields.group_size = "null";
        fields.rounding = "none";
        fields.saturation = "none";
        fields.block_shape = "null";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e5m2",
                      {2, 3}, descriptor),
            ValueRecord(100, "float8_e5m2", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.scheme == "scaled-fp8-e5m2/v1" &&
                  spec.storage_dtype == "float8_e5m2" &&
                  spec.IsScaledFp8(),
              "E5M2 descriptor uses the E5M2 scheme and storage dtype");
        Check(spec.block_shape.empty(),
              "non-per_block block_shape=null resolves to no block shape");
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        {0x00000000u, 0x80000000u, 0x3f000000u, 0xbf000000u,
                         0x46e00000u, 0xc6e00000u}),
              "float32 bits for E5M2 per_tensor including signed zero");
    }
    {
        // Explicit per_block [1, 2] with a partial final column block.
        const std::string dir = BeginCase(base, "positive-fp8-e5m2-per-block");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E5M2({2, 3},
                                   {0x3C, 0xBC, 0x40, 0xC0, 0x7B, 0xFB}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2, 2}, {0.5f, 0.25f, 1.0f, 2.0f}));

        DescriptorFields fields;
        fields.scheme = "scaled-fp8-e5m2/v1";
        fields.storage_dtype = "float8_e5m2";
        fields.logical_shape = {2, 3};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[1, 2]";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e5m2",
                      {2, 3}, descriptor),
            ValueRecord(100, "float8_e5m2", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {2, 2}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32",
                           {2, 2})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.block_shape ==
                  std::vector<std::int64_t>({1, 2}),
              "per_block block_shape is [1, 2]");
        Check(spec.ParameterShape() ==
                  std::vector<std::int64_t>({2, 2}),
              "per_block scale shape is ceil(2/1) x ceil(3/2) = [2, 2]");
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        {0x3f000000u, 0xbf000000u, 0x3f000000u, 0xc0000000u,
                         0x47600000u, 0xc7e00000u}),
              "float32 bits for E5M2 per_block partial column block");
    }
    {
        // Omitted per_block block_shape defaults to [1, cols].
        const std::string dir = BeginCase(base, "positive-fp8-per-block-default");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E4M3({2, 3},
                                   {0x38, 0xB8, 0x40, 0xC0, 0x7E, 0xFE}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2, 1}, {0.5f, 2.0f}));

        DescriptorFields fields;
        fields.scheme = "scaled-fp8-e4m3fn/v1";
        fields.storage_dtype = "float8_e4m3fn";
        fields.logical_shape = {2, 3};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e4m3fn",
                      {2, 3}, descriptor),
            ValueRecord(100, "float8_e4m3fn", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {2, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32",
                           {2, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.block_shape == std::vector<std::int64_t>({1, 3}),
              "omitted per_block block_shape defaults to [1, cols]");
        Check(spec.ParameterShape() == std::vector<std::int64_t>({2, 1}),
              "default per_block scale shape is [rows, 1]");
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        {0x3f000000u, 0xbf000000u, 0x3f800000u, 0xc0800000u,
                         0x44600000u, 0xc4600000u}),
              "float32 bits for default per_block block shape");
    }
}

void TestWave1FailClosedRules(const std::string &base)
{
    std::printf("LUT and scaled FP8 fail-closed validation\n");

    auto reject_descriptor = [&](const std::string &name,
                                 const DescriptorFields &fields,
                                 const std::string &expected) {
        const std::string dir = BeginCase(base, name);
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor",
                      fields.storage_dtype, fields.logical_shape, descriptor),
            ValueRecord(100, fields.storage_dtype, fields.logical_shape,
                        descriptor),
            ""));
        ExpectLoadRejected(dir, name + " is rejected", expected);
    };

    DescriptorFields lut;
    lut.scheme = "lut-q2/v1";
    lut.storage_dtype = "uint2";
    lut.logical_shape = {2, 3};
    lut.zero_point_value_id = "null";
    lut.granularity = "per_block";
    lut.axis = "null";
    lut.group_size = "4";
    lut.codebook_value_id = 12;
    lut.codebook = "custom-q2/v1";

    {
        DescriptorFields fields = lut;
        fields.codebook = "   ";
        reject_descriptor("lut-blank-codebook", fields,
                          "non-empty codebook identity");
    }
    {
        DescriptorFields fields = lut;
        fields.zero_point_value_id = "11";
        reject_descriptor("lut-zero-point", fields, "null zero point");
    }
    {
        DescriptorFields fields = lut;
        fields.storage_dtype = "uint4";
        reject_descriptor("lut-wrong-storage", fields, "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = lut;
        fields.rounding = "nearest_even";
        reject_descriptor("lut-wrong-rounding", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = lut;
        fields.granularity = "per_tensor";
        fields.group_size = "null";
        reject_descriptor("lut-wrong-granularity", fields, "unsupported granularity");
    }
    {
        DescriptorFields fields = lut;
        fields.axis = "0";
        reject_descriptor("lut-axis", fields, "axis=null");
    }
    {
        DescriptorFields fields = lut;
        fields.group_size = "null";
        reject_descriptor("lut-missing-group-size", fields,
                          "group_size must be an integer >= 1");
    }
    {
        DescriptorFields fields = lut;
        fields.codebook_value_id = 10;
        reject_descriptor("lut-codebook-id-collision", fields,
                          "distinct scale and codebook IDs");
    }
    {
        DescriptorFields fields = lut;
        fields.extra_fields = "\"block_shape\": [1, 128]";
        reject_descriptor("lut-unknown-field", fields,
                          "has unknown field 'block_shape'");
    }

    auto write_lut_q2 = [&](const std::string &name,
                            const std::vector<float> &scale,
                            const std::vector<float> &codebook,
                            const std::vector<int> &codes) {
        const std::string dir = BeginCase(base, name);
        const std::vector<std::int64_t> shape = {
            static_cast<std::int64_t>(codes.size())};
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked2(inferref::DataType::kUInt2, shape, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({static_cast<std::int64_t>(scale.size())}, scale));
        WriteTensor(dir + "/quantization_parameters/v12.irtensor",
                    MakeFloat32({static_cast<std::int64_t>(codebook.size())}, codebook));
        DescriptorFields fields = lut;
        fields.logical_shape = shape;
        fields.group_size = std::to_string(shape[0]);
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint2", shape,
                      descriptor),
            ValueRecord(100, "uint2", shape, descriptor) + ", " +
                ValueRecord(10, "float32", {static_cast<std::int64_t>(scale.size())}) + ", " +
                ValueRecord(12, "float32", {static_cast<std::int64_t>(codebook.size())}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32",
                           {static_cast<std::int64_t>(scale.size())}) +
                ", " + ParameterEntry(12, "quantization_parameters/v12.irtensor",
                                      "float32",
                                      {static_cast<std::int64_t>(codebook.size())})));
        return dir;
    };

    {
        const std::string dir = write_lut_q2(
            "lut-wrong-codebook-length", {1.0f}, {0.5f, -1.25f, 2.0f},
            {0, 1, 2, 3});
        ExpectLoadRejected(dir, "LUT-Q2 rejects a length-3 codebook", "shape [4]");
    }
    {
        const std::string dir = write_lut_q2(
            "lut-nonfinite-scale", {std::numeric_limits<float>::quiet_NaN()},
            {0.5f, -1.25f, 2.0f, 3.5f}, {0, 1, 2, 3});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "LUT non-finite scale is rejected",
                                 "LUT block scales must be finite");
    }
    {
        const std::string dir = write_lut_q2(
            "lut-nonfinite-codebook", {1.0f},
            {0.5f, std::numeric_limits<float>::infinity(), 2.0f, 3.5f},
            {0, 1, 2, 3});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "LUT non-finite codebook is rejected",
                                 "LUT codebook must contain only finite values");
    }
    {
        const std::string dir = write_lut_q2(
            "lut-overflow", {std::numeric_limits<float>::max()},
            {2.0f, 0.0f, 0.0f, 0.0f}, {0, 0, 0, 0});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "LUT float32 overflow is rejected", "overflow");
    }

    DescriptorFields fp8;
    fp8.scheme = "scaled-fp8-e4m3fn/v1";
    fp8.storage_dtype = "float8_e4m3fn";
    fp8.logical_shape = {1, 2, 4, 8};
    fp8.zero_point_value_id = "null";
    fp8.granularity = "per_tensor";
    fp8.axis = "null";
    fp8.group_size = "null";

    {
        DescriptorFields fields = fp8;
        fields.zero_point_value_id = "11";
        reject_descriptor("fp8-zero-point", fields, "null zero point");
    }
    {
        DescriptorFields fields = fp8;
        fields.extra_fields = "\"codebook_value_id\": 12, \"codebook\": \"custom\"";
        reject_descriptor("fp8-codebook-fields", fields,
                          "has unknown field 'codebook");
    }
    {
        DescriptorFields fields = fp8;
        fields.granularity = "per_axis";
        fields.axis = "4";
        reject_descriptor("fp8-per-axis-out-of-range", fields,
                          "axis must be less than the logical rank");
    }
    {
        DescriptorFields fields = fp8;
        fields.granularity = "per_axis";
        fields.axis = "-1";
        reject_descriptor("fp8-per-axis-negative", fields,
                          "axis must be an integer >= 0");
    }
    {
        DescriptorFields fields = fp8;
        fields.granularity = "per_group";
        fields.axis = "4";
        fields.group_size = "2";
        reject_descriptor("fp8-per-group-out-of-range", fields,
                          "axis must be less than the logical rank");
    }
    {
        DescriptorFields fields = fp8;
        fields.granularity = "per_block";
        fields.axis = "3";
        fields.group_size = "4";
        reject_descriptor("fp8-per-block-axis-group", fields,
                          "per_block requires axis=null and group_size=null");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {1, 2, 4};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        reject_descriptor("fp8-per-block-rank", fields,
                          "scaled FP8 per_block requires rank 2");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {1, 0};
        reject_descriptor("fp8-zero-dimension", fields,
                          "logical_shape dimensions must be >= 1");
    }
    {
        DescriptorFields fields = fp8;
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[1, 128]";
        reject_descriptor("fp8-block-shape-rank", fields,
                          "scaled FP8 per_block requires rank 2");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[]";
        reject_descriptor("fp8-block-shape-empty", fields,
                          "exactly two positive integers");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[1]";
        reject_descriptor("fp8-block-shape-short", fields,
                          "exactly two positive integers");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[1, 2, 3]";
        reject_descriptor("fp8-block-shape-long", fields,
                          "exactly two positive integers");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[0, 2]";
        reject_descriptor("fp8-block-shape-zero", fields,
                          "block_shape element must be an integer >= 1");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[-1, 2]";
        reject_descriptor("fp8-block-shape-negative", fields,
                          "block_shape element must be an integer >= 1");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[1.5, 2]";
        reject_descriptor("fp8-block-shape-float", fields,
                          "block_shape element must be an integer >= 1");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[true, 2]";
        reject_descriptor("fp8-block-shape-bool", fields,
                          "block_shape element must be an integer >= 1");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "\"1,2\"";
        reject_descriptor("fp8-block-shape-string", fields,
                          "block_shape must be an array");
    }
    {
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_tensor";
        fields.block_shape = "[1, 128]";
        reject_descriptor("fp8-block-shape-non-block", fields,
                          "block_shape requires scaled FP8 per_block");
    }
    {
        DescriptorFields fields = fp8;
        fields.rounding = "none";
        fields.saturation = "clamp";
        reject_descriptor("fp8-mixed-rounding-none-clamp", fields,
                          "rounding/saturation combination");
    }
    {
        DescriptorFields fields = fp8;
        fields.rounding = "nearest_even";
        fields.saturation = "none";
        reject_descriptor("fp8-mixed-rounding-nearest-none", fields,
                          "rounding/saturation combination");
    }
    {
        DescriptorFields fields = fp8;
        fields.rounding = "nearest_away";
        reject_descriptor("fp8-unknown-rounding", fields,
                          "unsupported rounding");
    }
    {
        DescriptorFields fields = fp8;
        fields.saturation = "wrap";
        reject_descriptor("fp8-unknown-saturation", fields,
                          "unsupported saturation");
    }
    {
        DescriptorFields fields = fp8;
        fields.granularity = "per_group";
        fields.axis = "3";
        fields.group_size = "null";
        reject_descriptor("fp8-missing-group-size", fields,
                          "group_size must be an integer >= 1");
    }
    {
        DescriptorFields fields = fp8;
        fields.storage_dtype = "int8";
        reject_descriptor("fp8-wrong-storage", fields, "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = fp8;
        fields.scheme = "scaled-fp8-e5m2/v2";
        fields.storage_dtype = "float8_e5m2";
        reject_descriptor("fp8-e5m2-unknown-version", fields,
                          "unsupported quantization scheme");
    }
    {
        DescriptorFields fields = fp8;
        fields.scheme = "scaled-fp8-e4m3/v1";
        fields.storage_dtype = "float8_e4m3fn";
        reject_descriptor("fp8-e4m3-unknown-scheme", fields,
                          "unsupported quantization scheme");
    }

    auto write_fp8 = [&](const std::string &name, const std::vector<int> &bits,
                         const std::vector<float> &scale) {
        const std::string dir = BeginCase(base, name);
        const std::vector<std::int64_t> shape = {
            static_cast<std::int64_t>(bits.size())};
        WriteTensor(dir + "/inputs/weight.irtensor", MakeFloat8E4M3(shape, bits));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, scale));
        DescriptorFields fields = fp8;
        fields.logical_shape = shape;
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e4m3fn",
                      shape, descriptor),
            ValueRecord(100, "float8_e4m3fn", shape, descriptor) + ", " +
                ValueRecord(10, "float32", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {})));
        return dir;
    };

    {
        const std::string dir = write_fp8("fp8-nonfinite-code", {0x38, 0x7F},
                                          {0.5f});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "FP8 NaN code is rejected", "finite");
    }
    {
        const std::string dir = write_fp8("fp8-zero-scale", {0x38}, {0.0f});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "FP8 zero scale is rejected", "strictly positive");
    }
    {
        const std::string dir = write_fp8("fp8-negative-scale", {0x38}, {-1.0f});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "FP8 negative scale is rejected", "strictly positive");
    }
    {
        const std::string dir = write_fp8("fp8-overflow", {0x7E},
                                          {std::numeric_limits<float>::max()});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "FP8 float32 overflow is rejected", "overflow");
    }
    auto write_fp8_e5m2 = [&](const std::string &name,
                              const std::vector<int> &bits,
                              const std::vector<float> &scale) {
        const std::string dir = BeginCase(base, name);
        const std::vector<std::int64_t> shape = {
            static_cast<std::int64_t>(bits.size())};
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E5M2(shape, bits));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, scale));
        DescriptorFields fields = fp8;
        fields.scheme = "scaled-fp8-e5m2/v1";
        fields.storage_dtype = "float8_e5m2";
        fields.logical_shape = shape;
        fields.rounding = "none";
        fields.saturation = "none";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e5m2",
                      shape, descriptor),
            ValueRecord(100, "float8_e5m2", shape, descriptor) + ", " +
                ValueRecord(10, "float32", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {})));
        return dir;
    };
    {
        const std::string dir = write_fp8_e5m2(
            "fp8-e5m2-nonfinite-code", {0x3C, 0x7C}, {0.5f});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "E5M2 Inf code is rejected", "finite");
    }
    {
        const std::string dir = write_fp8_e5m2(
            "fp8-e5m2-nan-code", {0x3C, 0xFD}, {0.5f});
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "E5M2 NaN code is rejected", "finite");
    }
    {
        // Per_block scale shape mismatch: [2,3] with block [1,2] needs [2,2].
        const std::string dir = BeginCase(base, "fp8-per-block-wrong-scale-shape");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E4M3({2, 3}, {0x38, 0x38, 0x38, 0x38, 0x38, 0x38}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2}, {0.5f, 0.25f}));
        DescriptorFields fields = fp8;
        fields.logical_shape = {2, 3};
        fields.granularity = "per_block";
        fields.axis = "null";
        fields.group_size = "null";
        fields.block_shape = "[1, 2]";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "float8_e4m3fn",
                      {2, 3}, descriptor),
            ValueRecord(100, "float8_e4m3fn", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {2}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32",
                           {2})));
        ExpectLoadRejected(dir, "per_block scale shape mismatch is rejected",
                           "shape [2, 2]");
    }
}

void TestMlxAffine(const std::string &base)
{
    std::printf("mlx-affine uint2/3/4/5/6/8 per_group with float16/bfloat16/fp32 parameters\n");
    Check(inferref::MlxAffineMaxCode("mlx-affine-uint2/v1") == 3,
          "MlxAffineMaxCode(uint2) is 3");
    Check(inferref::MlxAffineMaxCode("mlx-affine-uint3/v1") == 7,
          "MlxAffineMaxCode(uint3) is 7");
    Check(inferref::MlxAffineMaxCode("mlx-affine-uint4/v1") == 15,
          "MlxAffineMaxCode(uint4) is 15");
    Check(inferref::MlxAffineMaxCode("mlx-affine-uint5/v1") == 31,
          "MlxAffineMaxCode(uint5) is 31");
    Check(inferref::MlxAffineMaxCode("mlx-affine-uint6/v1") == 63,
          "MlxAffineMaxCode(uint6) is 63");
    Check(inferref::MlxAffineMaxCode("mlx-affine-uint8/v1") == 255,
          "MlxAffineMaxCode(uint8) is 255");
    {
        bool rejected = false;
        try
        {
            (void)inferref::MlxAffineMaxCode("affine-int8/v1");
        }
        catch (const inferref::QuantizationError &)
        {
            rejected = true;
        }
        Check(rejected, "MlxAffineMaxCode rejects a non-MLX scheme");
    }
    {
        const std::string dir = BeginCase(base, "positive-mlx-uint2");
        std::vector<int> codes;
        for (int i = 0; i < 64; ++i)
            codes.push_back((i * 3 + 1) % 4);
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked2(inferref::DataType::kUInt2, {2, 32}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2, 1}, {0.5f, -0.25f}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeFloat32({2, 1}, {-1.0f, 0.75f}));

        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint2/v1";
        fields.storage_dtype = "uint2";
        fields.logical_shape = {2, 32};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "32";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint2",
                      {2, 32}, descriptor),
            ValueRecord(100, "uint2", {2, 32}, descriptor) + ", " +
                ValueRecord(10, "float32", {2, 1}) + ", " +
                ValueRecord(13, "float32", {2, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float32", {2, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "float32", {2, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxAffine() && spec.storage_dtype == "uint2",
              "uint2 descriptor IsMlxAffine() with uint2 storage");
        Check(spec.CodeRange() ==
                  std::pair<std::int64_t, std::int64_t>({0, 3}),
              "MLX uint2 code range is [0, 3]");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 64; ++i)
        {
            const float scale = i < 32 ? 0.5f : -0.25f;
            const float bias = i < 32 ? -1.0f : 0.75f;
            expected.push_back(FloatBits(
                scale * static_cast<float>((i * 3 + 1) % 4) + bias));
        }
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"), expected),
              "uint2 packed fp32 scale/bias bits match q*scale+bias");
    }
    {
        const std::string dir = BeginCase(base, "positive-mlx-uint4");
        std::vector<int> codes;
        for (int i = 0; i < 32; ++i)
            codes.push_back(i % 16);
        for (int i = 0; i < 32; ++i)
            codes.push_back(15 - (i % 16));
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked4(inferref::DataType::kUInt4, {2, 32}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat16Bits({2, 1}, {0x3800u, 0xB400u}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeBFloat16Bits({2, 1}, {0x3F40u, 0x3E00u}));

        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint4/v1";
        fields.storage_dtype = "uint4";
        fields.logical_shape = {2, 32};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "32";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4",
                      {2, 32}, descriptor),
            ValueRecord(100, "uint4", {2, 32}, descriptor) + ", " +
                ValueRecord(10, "float16", {2, 1}) + ", " +
                ValueRecord(13, "bfloat16", {2, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float16", {2, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "bfloat16", {2, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxAffine(), "uint4 descriptor IsMlxAffine()");
        Check(spec.has_bias && spec.bias_value_id == 13,
              "uint4 descriptor carries bias_value_id 13");
        Check(spec.ParameterValueIds() ==
                  std::vector<std::int64_t>({10, 13}),
              "ParameterValueIds returns scale then bias");
        Check(spec.Dependencies() == spec.ParameterValueIds(),
              "Dependencies mirrors ParameterValueIds");
        Check(spec.ParameterShape() == std::vector<std::int64_t>({2, 1}),
              "MLX parameter shape is [2, 1]");
        Check(spec.CodeRange() ==
                  std::pair<std::int64_t, std::int64_t>({0, 15}),
              "MLX uint4 code range is [0, 15]");
        Check(testcase.QuantizationParameterIds() ==
                  std::vector<std::int64_t>({10, 13}),
              "MLX parameter IDs are [10, 13]");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 32; ++i)
            expected.push_back(FloatBits(0.5f * static_cast<float>(i % 16) + 0.75f));
        for (int i = 0; i < 32; ++i)
            expected.push_back(FloatBits(
                -0.25f * static_cast<float>(15 - (i % 16)) + 0.125f));
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"), expected),
              "uint4 fp16 scale / bf16 bias bits match q*scale+bias");
    }
    {
        const std::string dir = BeginCase(base, "positive-mlx-uint8");
        std::vector<int> codes;
        for (int i = 0; i < 64; ++i)
            codes.push_back((i * 4 + 3) % 256);
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({1, 64}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeBFloat16Bits({1, 1}, {0x3F00u}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeFloat16Bits({1, 1}, {0xBC00u}));

        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint8/v1";
        fields.storage_dtype = "uint8";
        fields.logical_shape = {1, 64};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "64";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {1, 64}, descriptor),
            ValueRecord(100, "uint8", {1, 64}, descriptor) + ", " +
                ValueRecord(10, "bfloat16", {1, 1}) + ", " +
                ValueRecord(13, "float16", {1, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "bfloat16", {1, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "float16", {1, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxAffine() && spec.storage_dtype == "uint8",
              "uint8 descriptor IsMlxAffine() with uint8 storage");
        Check(spec.CodeRange() ==
                  std::pair<std::int64_t, std::int64_t>({0, 255}),
              "MLX uint8 code range is [0, 255]");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 64; ++i)
            expected.push_back(FloatBits(
                0.5f * static_cast<float>((i * 4 + 3) % 256) - 1.0f));
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"), expected),
              "uint8 bf16 scale / fp16 bias bits match q*scale+bias");
    }
    {
        const std::string dir = BeginCase(base, "positive-mlx-uint8-g128");
        std::vector<int> codes;
        for (int i = 0; i < 128; ++i)
            codes.push_back((i * 2 + 1) % 256);
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({1, 128}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({1, 1}, {0.25f}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeBFloat16Bits({1, 1}, {0x3F00u}));

        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint8/v1";
        fields.storage_dtype = "uint8";
        fields.logical_shape = {1, 128};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "128";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {1, 128}, descriptor),
            ValueRecord(100, "uint8", {1, 128}, descriptor) + ", " +
                ValueRecord(10, "float32", {1, 1}) + ", " +
                ValueRecord(13, "bfloat16", {1, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float32", {1, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "bfloat16", {1, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 128; ++i)
            expected.push_back(FloatBits(
                0.25f * static_cast<float>((i * 2 + 1) % 256) + 0.5f));
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"), expected),
              "uint8 fp32 scale / bf16 bias bits match q*scale+bias");
    }
    auto check_uint8_storage_scheme = [&](const std::string &case_name,
                                          const std::string &scheme,
                                          int bits) {
        const std::string dir = BeginCase(base, case_name);
        const int max_code = (1 << bits) - 1;
        std::vector<int> codes;
        for (int i = 0; i < 128; ++i)
            codes.push_back((i * 3 + 1) % (max_code + 1));
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({2, 64}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat16Bits({2, 1}, {0x3800u, 0xB400u}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeBFloat16Bits({2, 1}, {0x3F40u, 0x3E00u}));

        DescriptorFields fields;
        fields.scheme = scheme;
        fields.storage_dtype = "uint8";
        fields.logical_shape = {2, 64};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "64";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {2, 64}, descriptor),
            ValueRecord(100, "uint8", {2, 64}, descriptor) + ", " +
                ValueRecord(10, "float16", {2, 1}) + ", " +
                ValueRecord(13, "bfloat16", {2, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float16", {2, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "bfloat16", {2, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxAffine() && spec.storage_dtype == "uint8",
              case_name + " descriptor IsMlxAffine() with uint8 storage");
        Check(spec.CodeRange() ==
                  std::pair<std::int64_t, std::int64_t>({0, max_code}),
              case_name + " scheme-aware code range");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 128; ++i)
        {
            const float scale = i < 64 ? 0.5f : -0.25f;
            const float bias = i < 64 ? 0.75f : 0.125f;
            expected.push_back(FloatBits(
                scale * static_cast<float>((i * 3 + 1) % (max_code + 1)) +
                bias));
        }
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"), expected),
              case_name + " bits match q*scale+bias");
    };
    check_uint8_storage_scheme("positive-mlx-uint3", "mlx-affine-uint3/v1", 3);
    check_uint8_storage_scheme("positive-mlx-uint5", "mlx-affine-uint5/v1", 5);
    check_uint8_storage_scheme("positive-mlx-uint6", "mlx-affine-uint6/v1", 6);
}

void TestMlxAffineFailClosed(const std::string &base)
{
    std::printf("MLX affine descriptor and parameter fail-closed validation\n");

    auto reject_descriptor = [&](const std::string &name,
                                 const DescriptorFields &fields,
                                 const std::string &expected) {
        const std::string dir = BeginCase(base, name);
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor",
                      fields.storage_dtype, fields.logical_shape, descriptor),
            ValueRecord(100, fields.storage_dtype, fields.logical_shape,
                        descriptor),
            ""));
        ExpectLoadRejected(dir, name + " is rejected", expected);
    };

    DescriptorFields mlx;
    mlx.scheme = "mlx-affine-uint4/v1";
    mlx.storage_dtype = "uint4";
    mlx.logical_shape = {2, 32};
    mlx.zero_point_value_id = "null";
    mlx.bias_value_id = "13";
    mlx.granularity = "per_group";
    mlx.axis = "1";
    mlx.group_size = "32";

    {
        DescriptorFields fields = mlx;
        fields.bias_value_id.clear();
        reject_descriptor("mlx-missing-bias", fields,
                          "missing field 'bias_value_id'");
    }
    {
        DescriptorFields fields = mlx;
        fields.bias_value_id = "null";
        reject_descriptor("mlx-null-bias", fields,
                          "bias_value_id must be a non-negative integer");
    }
    {
        DescriptorFields fields = mlx;
        fields.bias_value_id = "-1";
        reject_descriptor("mlx-negative-bias", fields,
                          "bias_value_id must be an integer >= 0");
    }
    {
        DescriptorFields fields = mlx;
        fields.bias_value_id = "10";
        reject_descriptor("mlx-bias-equals-scale", fields,
                          "scale and bias must have distinct value IDs");
    }
    {
        DescriptorFields fields = mlx;
        fields.zero_point_value_id = "11";
        reject_descriptor("mlx-zero-point", fields, "null zero point");
    }
    {
        DescriptorFields fields = mlx;
        fields.granularity = "per_tensor";
        fields.axis = "null";
        fields.group_size = "null";
        reject_descriptor("mlx-per-tensor", fields,
                          "per_group granularity");
    }
    {
        DescriptorFields fields = mlx;
        fields.granularity = "per_axis";
        fields.group_size = "null";
        reject_descriptor("mlx-per-axis", fields,
                          "per_group granularity");
    }
    {
        DescriptorFields fields = mlx;
        fields.axis = "null";
        reject_descriptor("mlx-axis-null", fields,
                          "axis must be an integer >= 0");
    }
    {
        DescriptorFields fields = mlx;
        fields.axis = "-1";
        reject_descriptor("mlx-axis-negative", fields,
                          "axis must be an integer >= 0");
    }
    {
        DescriptorFields fields = mlx;
        fields.axis = "2";
        reject_descriptor("mlx-axis-range", fields,
                          "axis must be less than the logical rank");
    }
    {
        DescriptorFields fields = mlx;
        fields.group_size = "null";
        reject_descriptor("mlx-missing-group-size", fields,
                          "group_size must be an integer >= 1");
    }
    {
        DescriptorFields fields = mlx;
        fields.group_size = "16";
        reject_descriptor("mlx-unsupported-group-size", fields,
                          "group_size must be 32, 64, or 128");
    }
    {
        DescriptorFields fields = mlx;
        fields.logical_shape = {2, 33};
        reject_descriptor("mlx-not-divisible", fields,
                          "divisible by group_size");
    }
    {
        DescriptorFields fields = mlx;
        fields.logical_shape = {0, 32};
        fields.axis = "0";
        reject_descriptor("mlx-zero-axis-dimension", fields,
                          "must be >= 1");
    }
    {
        DescriptorFields fields = mlx;
        fields.storage_dtype = "uint8";
        reject_descriptor("mlx-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mlx;
        fields.scheme = "mlx-affine-uint3/v1";
        fields.storage_dtype = "uint4";
        reject_descriptor("mlx-uint3-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mlx;
        fields.scheme = "mlx-affine-uint2/v1";
        fields.storage_dtype = "uint8";
        reject_descriptor("mlx-uint2-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mlx;
        fields.scheme = "mlx-affine-uint5/v1";
        fields.storage_dtype = "uint4";
        reject_descriptor("mlx-uint5-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mlx;
        fields.scheme = "mlx-affine-uint6/v1";
        fields.storage_dtype = "uint2";
        reject_descriptor("mlx-uint6-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mlx;
        fields.scheme = "mlx-affine-uint4/v2";
        fields.bias_value_id.clear();
        reject_descriptor("mlx-unknown-version", fields,
                          "unsupported quantization scheme");
    }
    {
        DescriptorFields fields = mlx;
        fields.rounding = "none";
        reject_descriptor("mlx-wrong-rounding", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = mlx;
        fields.saturation = "none";
        reject_descriptor("mlx-wrong-saturation", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = mlx;
        fields.compute_dtype = "float16";
        reject_descriptor("mlx-wrong-compute-dtype", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = mlx;
        fields.block_shape = "[1, 128]";
        reject_descriptor("mlx-block-shape", fields,
                          "has unknown field 'block_shape'");
    }
    {
        DescriptorFields fields = mlx;
        fields.extra_fields =
            "\"codebook_value_id\": 12, \"codebook\": \"custom/v1\"";
        reject_descriptor("mlx-codebook", fields,
                          "has unknown field 'codebook");
    }
    {
        DescriptorFields fields;
        fields.extra_fields = "\"bias_value_id\": 13";
        reject_descriptor("affine-bias-value-id", fields,
                          "has unknown field 'bias_value_id'");
    }

    auto write_uint8_case = [&](const std::string &name,
                                const inferref::IRTensor &scale,
                                const std::string &scale_dtype,
                                const inferref::IRTensor &bias,
                                const std::string &bias_dtype,
                                const std::vector<int> &codes) {
        const std::string dir = BeginCase(base, name);
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({1, 64}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor", scale);
        WriteTensor(dir + "/quantization_parameters/v13.irtensor", bias);
        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint8/v1";
        fields.storage_dtype = "uint8";
        fields.logical_shape = {1, 64};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "64";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {1, 64}, descriptor),
            ValueRecord(100, "uint8", {1, 64}, descriptor) + ", " +
                ValueRecord(10, scale_dtype, {1, 1}) + ", " +
                ValueRecord(13, bias_dtype, {1, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           scale_dtype, {1, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               bias_dtype, {1, 1})));
        return dir;
    };

    const std::vector<int> ones(64, 1);
    {
        const std::string dir = write_uint8_case(
            "mlx-nonfinite-scale",
            MakeBFloat16Bits({1, 1}, {0x7FC0u}), "bfloat16",
            MakeFloat16Bits({1, 1}, {0x0000u}), "float16", ones);
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "MLX non-finite scale is rejected",
                                 "scale values must be finite");
    }
    {
        const std::string dir = write_uint8_case(
            "mlx-nonfinite-bias",
            MakeFloat32({1, 1}, {0.5f}), "float32",
            MakeFloat16Bits({1, 1}, {0x7C00u}), "float16", ones);
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "MLX non-finite bias is rejected",
                                 "bias values must be finite");
    }
    {
        const std::string dir = write_uint8_case(
            "mlx-overflow",
            MakeFloat32({1, 1},
                        {std::numeric_limits<float>::max()}), "float32",
            MakeFloat32({1, 1}, {0.0f}), "float32",
            std::vector<int>(64, 2));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "MLX float32 overflow is rejected",
                                 "overflow in float32");
    }
    {
        const std::string dir = BeginCase(base, "mlx-wrong-parameter-dtype");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({1, 64}, ones));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeUInt8({1, 1}, {1}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeFloat32({1, 1}, {0.0f}));
        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint8/v1";
        fields.storage_dtype = "uint8";
        fields.logical_shape = {1, 64};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "64";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {1, 64}, descriptor),
            ValueRecord(100, "uint8", {1, 64}, descriptor) + ", " +
                ValueRecord(10, "uint8", {1, 1}) + ", " +
                ValueRecord(13, "float32", {1, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "uint8", {1, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "float32", {1, 1})));
        ExpectLoadRejected(dir, "MLX uint8 scale dtype is rejected",
                           "float32, float16 or bfloat16");
    }
    {
        const std::string dir = BeginCase(base, "mlx-wrong-parameter-shape");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({1, 64}, ones));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2}, {0.5f, 0.5f}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeFloat32({1, 1}, {0.0f}));
        DescriptorFields fields;
        fields.scheme = "mlx-affine-uint8/v1";
        fields.storage_dtype = "uint8";
        fields.logical_shape = {1, 64};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "64";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {1, 64}, descriptor),
            ValueRecord(100, "uint8", {1, 64}, descriptor) + ", " +
                ValueRecord(10, "float32", {2}) + ", " +
                ValueRecord(13, "float32", {1, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float32", {2}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "float32", {1, 1})));
        ExpectLoadRejected(dir, "MLX parameter shape mismatch is rejected",
                           "shape [1, 1]");
    }
    auto check_out_of_range_code = [&](const std::string &case_name,
                                       const std::string &scheme,
                                       int bad_code) {
        const std::string dir = BeginCase(base, case_name);
        std::vector<int> codes(64, 0);
        codes[0] = bad_code;
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeUInt8({1, 64}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({1, 1}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                    MakeFloat32({1, 1}, {0.0f}));
        DescriptorFields fields;
        fields.scheme = scheme;
        fields.storage_dtype = "uint8";
        fields.logical_shape = {1, 64};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "64";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint8",
                      {1, 64}, descriptor),
            ValueRecord(100, "uint8", {1, 64}, descriptor) + ", " +
                ValueRecord(10, "float32", {1, 1}) + ", " +
                ValueRecord(13, "float32", {1, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float32", {1, 1}) +
                ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "float32", {1, 1})));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 case_name + " rejects a code above max_code",
                                 "outside storage range");
    };
    check_out_of_range_code("mlx-uint3-code-out-of-range",
                            "mlx-affine-uint3/v1", 8);
    check_out_of_range_code("mlx-uint5-code-out-of-range",
                            "mlx-affine-uint5/v1", 32);
    check_out_of_range_code("mlx-uint6-code-out-of-range",
                            "mlx-affine-uint6/v1", 64);
}

void TestMlxMicroscaling(const std::string &base)
{
    std::printf("MLX microscaling mxfp4/mxfp8/nvfp4 per_group\n");
    Check(inferref::IsMlxMicroscalingScheme("mlx-mxfp4/v1"),
          "IsMlxMicroscalingScheme(mxfp4)");
    Check(inferref::IsMlxMicroscalingScheme("mlx-mxfp8/v1"),
          "IsMlxMicroscalingScheme(mxfp8)");
    Check(inferref::IsMlxMicroscalingScheme("mlx-nvfp4/v1"),
          "IsMlxMicroscalingScheme(nvfp4)");
    Check(!inferref::IsMlxMicroscalingScheme("mlx-affine-uint4/v1"),
          "IsMlxMicroscalingScheme rejects MLX affine");

    const std::uint32_t fp4_bits[16] = {
        0x00000000u, 0x3f000000u, 0x3f800000u, 0x3fc00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40c00000u,
        0x80000000u, 0xbf000000u, 0xbf800000u, 0xbfc00000u,
        0xc0000000u, 0xc0400000u, 0xc0800000u, 0xc0c00000u,
    };
    bool fp4_table_ok = true;
    for (int i = 0; i < 16; ++i)
    {
        if (FloatBits(inferref::FP4_E2M1_TABLE[i]) != fp4_bits[i])
            fp4_table_ok = false;
    }
    Check(fp4_table_ok,
          "FP4_E2M1_TABLE bits are exact including -0.0 at code 8");
    Check(FloatBits(inferref::DecodeE8M0(0)) == 0x00400000u,
          "DecodeE8M0(0) is exact 2**-127");
    Check(FloatBits(inferref::DecodeE8M0(1)) == 0x00800000u,
          "DecodeE8M0(1) is 2**-126");
    Check(FloatBits(inferref::DecodeE8M0(127)) == 0x3f800000u,
          "DecodeE8M0(127) is 1.0");
    Check(FloatBits(inferref::DecodeE8M0(128)) == 0x40000000u,
          "DecodeE8M0(128) is 2.0");
    Check(FloatBits(inferref::DecodeE8M0(254)) == 0x7f000000u,
          "DecodeE8M0(254) is 2**127");
    {
        bool rejected = false;
        try
        {
            (void)inferref::DecodeE8M0(0xFF);
        }
        catch (const inferref::QuantizationError &)
        {
            rejected = true;
        }
        Check(rejected, "DecodeE8M0(0xFF) is rejected");
    }

    const std::vector<int> e8m0_scales = {0, 1, 127, 254};
    {
        const std::string dir = BeginCase(base, "positive-mxfp4");
        std::vector<int> codes;
        for (int i = 0; i < 128; ++i)
        {
            const int row = i / 32;
            const int col = i % 32;
            codes.push_back(row < 3 ? col % 16 : col % 2);
        }
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked4(inferref::DataType::kUInt4, {4, 32}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeUInt8({4, 1}, e8m0_scales));

        DescriptorFields fields;
        fields.scheme = "mlx-mxfp4/v1";
        fields.storage_dtype = "uint4";
        fields.logical_shape = {4, 32};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "32";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4",
                      {4, 32}, descriptor),
            ValueRecord(100, "uint4", {4, 32}, descriptor) + ", " +
                ValueRecord(10, "uint8", {4, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "uint8", {4, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxMicroscaling() && !spec.IsMlxAffine(),
              "mxfp4 descriptor IsMlxMicroscaling()");
        Check(!spec.has_global_scale, "mxfp4 has no global_scale");
        Check(spec.ParameterShape() == std::vector<std::int64_t>({4, 1}),
              "mxfp4 parameter shape is [4, 1]");
        Check(spec.ParameterValueIds() == std::vector<std::int64_t>({10}),
              "mxfp4 ParameterValueIds returns scale only");
        Check(spec.CodeRange() ==
                  std::pair<std::int64_t, std::int64_t>({0, 15}),
              "mxfp4 code range is [0, 15]");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 128; ++i)
        {
            const int row = i / 32;
            const int col = i % 32;
            const int code = row < 3 ? col % 16 : col % 2;
            const float scale = inferref::DecodeE8M0(
                static_cast<std::uint8_t>(e8m0_scales[row]));
            expected.push_back(
                FloatBits(inferref::FP4_E2M1_TABLE[code] * scale));
        }
        const std::vector<float> actual =
            testcase.DequantizeInputToFloat32("weight");
        Check(BitsEqual(actual, expected),
              "mxfp4 fp32 bits match fp4 * E8M0 scale");
        Check(actual.size() == 128 && FloatBits(actual[2]) == 0x00400000u,
              "mxfp4 E8M0 e=0 with code 1.0 is exact 2**-127");
        Check(actual.size() == 128 && FloatBits(actual[8]) == 0x80000000u,
              "mxfp4 code 8 preserves -0.0");
        Check(actual.size() == 128 &&
                  FloatBits(actual[2 * 32 + 8]) == 0x80000000u,
              "mxfp4 row with scale 1.0 preserves -0.0");
    }
    {
        const std::string dir = BeginCase(base, "positive-mxfp8");
        const std::vector<int> finite_codes = {
            0x00, 0x38, 0xB8, 0x30, 0x40, 0x7E, 0xFE,
            0x80, 0x01, 0x08, 0xC0, 0x34, 0x7D, 0xFD,
        };
        const std::vector<int> small_codes = {0x00, 0x80, 0x30, 0xB0};
        std::vector<int> codes;
        for (int i = 0; i < 128; ++i)
        {
            const int row = i / 32;
            const int col = i % 32;
            codes.push_back(
                row < 3
                    ? finite_codes[static_cast<std::size_t>(
                          col % static_cast<int>(finite_codes.size()))]
                    : small_codes[col % 4]);
        }
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat8E4M3({4, 32}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeUInt8({4, 1}, e8m0_scales));

        DescriptorFields fields;
        fields.scheme = "mlx-mxfp8/v1";
        fields.storage_dtype = "float8_e4m3fn";
        fields.logical_shape = {4, 32};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "32";
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor",
                      "float8_e4m3fn", {4, 32}, descriptor),
            ValueRecord(100, "float8_e4m3fn", {4, 32}, descriptor) + ", " +
                ValueRecord(10, "uint8", {4, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "uint8", {4, 1})));

        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxMicroscaling(), "mxfp8 descriptor IsMlxMicroscaling()");
        Check(spec.CodeRange() ==
                  std::pair<std::int64_t, std::int64_t>({0, 255}),
              "mxfp8 code range is [0, 255]");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 128; ++i)
        {
            const int row = i / 32;
            const int col = i % 32;
            const int code = row < 3
                ? finite_codes[static_cast<std::size_t>(
                      col % static_cast<int>(finite_codes.size()))]
                : small_codes[col % 4];
            const float decoded = inferref::DecodeFloat8(
                static_cast<std::uint8_t>(code),
                inferref::DataType::kFloat8E4M3FN);
            const float scale = inferref::DecodeE8M0(
                static_cast<std::uint8_t>(e8m0_scales[row]));
            expected.push_back(FloatBits(decoded * scale));
        }
        const std::vector<float> actual =
            testcase.DequantizeInputToFloat32("weight");
        Check(BitsEqual(actual, expected),
              "mxfp8 fp32 bits match fp8 * E8M0 scale");
        Check(actual.size() == 128 && FloatBits(actual[1]) == 0x00400000u,
              "mxfp8 e=0 with fp8 1.0 is exact 2**-127");
        Check(actual.size() == 128 && FloatBits(actual[2 * 32 + 1]) == 0x3f800000u,
              "mxfp8 e=127 with fp8 1.0 is exact 1.0");
        Check(actual.size() == 128 &&
                  FloatBits(actual[3 * 32 + 2]) == 0x7e800000u,
              "mxfp8 e=254 with fp8 0.5 is exact 2**126");
    }
    const std::vector<int> nvfp4_scale_bits = {0x38, 0x40, 0xB8, 0x3C};
    auto write_nvfp4_positive = [&](const std::string &case_name,
                                    bool with_global, float global_value) {
        const std::string dir = BeginCase(base, case_name);
        std::vector<int> codes;
        for (int i = 0; i < 64; ++i)
            codes.push_back((i % 32) % 16);
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked4(inferref::DataType::kUInt4, {2, 32}, codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat8E4M3({2, 2}, nvfp4_scale_bits));
        DescriptorFields fields;
        fields.scheme = "mlx-nvfp4/v1";
        fields.storage_dtype = "uint4";
        fields.logical_shape = {2, 32};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "16";
        if (with_global)
            fields.global_scale_value_id = "13";
        const std::string descriptor = Descriptor(fields);
        std::string values =
            ValueRecord(100, "uint4", {2, 32}, descriptor) + ", " +
            ValueRecord(10, "float8_e4m3fn", {2, 2});
        std::string parameters = ParameterEntry(
            10, "quantization_parameters/v10.irtensor",
            "float8_e4m3fn", {2, 2});
        if (with_global)
        {
            WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                        MakeFloat32(std::vector<std::int64_t>{},
                                    {global_value}));
            values += ", " + ValueRecord(13, "float32", {});
            parameters += ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               "float32", {});
        }
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4",
                      {2, 32}, descriptor),
            values, parameters));
        return dir;
    };
    {
        const std::string dir =
            write_nvfp4_positive("positive-nvfp4", false, 0.0f);
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.IsMlxMicroscaling(), "nvfp4 descriptor IsMlxMicroscaling()");
        Check(!spec.has_global_scale, "nvfp4 without global_scale");
        Check(spec.ParameterValueIds() == std::vector<std::int64_t>({10}),
              "nvfp4 ParameterValueIds returns scale only");
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 64; ++i)
        {
            const int row = i / 32;
            const int col = i % 32;
            const int group = col / 16;
            const int code = col % 16;
            const float scale = inferref::DecodeFloat8(
                static_cast<std::uint8_t>(nvfp4_scale_bits[row * 2 + group]),
                inferref::DataType::kFloat8E4M3FN);
            expected.push_back(
                FloatBits(inferref::FP4_E2M1_TABLE[code] * scale));
        }
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        expected),
              "nvfp4 without global_scale bits match fp4 * fp8 scale");
    }
    auto check_nvfp4_global = [&](const std::string &case_name,
                                  float global_value) {
        const std::string dir =
            write_nvfp4_positive(case_name, true, global_value);
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("weight");
        Check(spec.has_global_scale && spec.global_scale_value_id == 13,
              case_name + " has global_scale_value_id 13");
        Check(spec.ParameterValueIds() ==
                  std::vector<std::int64_t>({10, 13}),
              case_name + " ParameterValueIds returns scale then global_scale");
        Check(testcase.QuantizationParameterIds() ==
                  std::vector<std::int64_t>({10, 13}),
              case_name + " parameter IDs are [10, 13]");
        const float inv = global_value / (448.0f * 6.0f);
        std::vector<std::uint32_t> expected;
        for (int i = 0; i < 64; ++i)
        {
            const int row = i / 32;
            const int col = i % 32;
            const int group = col / 16;
            const int code = col % 16;
            const float scale = inferref::DecodeFloat8(
                static_cast<std::uint8_t>(nvfp4_scale_bits[row * 2 + group]),
                inferref::DataType::kFloat8E4M3FN);
            const float scaled = scale * inv;
            expected.push_back(
                FloatBits(inferref::FP4_E2M1_TABLE[code] * scaled));
        }
        Check(BitsEqual(testcase.DequantizeInputToFloat32("weight"),
                        expected),
              case_name + " bits match fp4 * (scale * inv)");
    };
    check_nvfp4_global("positive-nvfp4-global", 3.0f);
    check_nvfp4_global("positive-nvfp4-global-negative", -2.5f);
    check_nvfp4_global("positive-nvfp4-global-zero", 0.0f);
}

void TestMlxMicroscalingFailClosed(const std::string &base)
{
    std::printf("MLX microscaling descriptor and payload fail-closed validation\n");

    auto reject_descriptor = [&](const std::string &name,
                                 const DescriptorFields &fields,
                                 const std::string &expected) {
        const std::string dir = BeginCase(base, name);
        const std::string descriptor = Descriptor(fields);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor",
                      fields.storage_dtype, fields.logical_shape, descriptor),
            ValueRecord(100, fields.storage_dtype, fields.logical_shape,
                        descriptor),
            ""));
        ExpectLoadRejected(dir, name + " is rejected", expected);
    };

    DescriptorFields mxfp4;
    mxfp4.scheme = "mlx-mxfp4/v1";
    mxfp4.storage_dtype = "uint4";
    mxfp4.logical_shape = {2, 32};
    mxfp4.zero_point_value_id = "null";
    mxfp4.granularity = "per_group";
    mxfp4.axis = "1";
    mxfp4.group_size = "32";
    DescriptorFields mxfp8 = mxfp4;
    mxfp8.scheme = "mlx-mxfp8/v1";
    mxfp8.storage_dtype = "float8_e4m3fn";
    DescriptorFields nvfp4 = mxfp4;
    nvfp4.scheme = "mlx-nvfp4/v1";
    nvfp4.logical_shape = {2, 16};
    nvfp4.group_size = "16";

    {
        DescriptorFields fields = mxfp4;
        fields.storage_dtype = "uint8";
        reject_descriptor("mxfp4-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mxfp8;
        fields.storage_dtype = "uint4";
        reject_descriptor("mxfp8-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.storage_dtype = "float8_e4m3fn";
        reject_descriptor("nvfp4-wrong-storage", fields,
                          "unsupported storage_dtype");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.group_size = "16";
        reject_descriptor("mxfp4-wrong-group-size", fields,
                          "requires group_size 32");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.group_size = "32";
        reject_descriptor("nvfp4-wrong-group-size", fields,
                          "requires group_size 16");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.group_size = "null";
        reject_descriptor("mxfp4-null-group-size", fields,
                          "group_size must be an integer >= 1");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.rounding = "none";
        reject_descriptor("mxfp4-wrong-rounding", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.saturation = "none";
        reject_descriptor("mxfp4-wrong-saturation", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.compute_dtype = "float16";
        reject_descriptor("mxfp4-wrong-compute-dtype", fields,
                          "unsupported compute_dtype, rounding, or saturation policy");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.axis = "null";
        reject_descriptor("mxfp4-axis-null", fields,
                          "axis must be an integer >= 0");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.axis = "2";
        reject_descriptor("mxfp4-axis-range", fields,
                          "axis must be less than the logical rank");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.axis = "-1";
        reject_descriptor("mxfp4-axis-negative", fields,
                          "axis must be an integer >= 0");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.logical_shape = {2, 33};
        reject_descriptor("mxfp4-not-divisible", fields,
                          "divisible by group_size");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.logical_shape = {0, 32};
        fields.axis = "0";
        reject_descriptor("mxfp4-zero-axis-dimension", fields,
                          "must be >= 1");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.granularity = "per_tensor";
        fields.axis = "null";
        fields.group_size = "null";
        reject_descriptor("mxfp4-per-tensor", fields,
                          "per_group granularity");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.zero_point_value_id = "11";
        reject_descriptor("mxfp4-zero-point", fields, "null zero point");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.bias_value_id = "13";
        reject_descriptor("mxfp4-bias", fields,
                          "has unknown field 'bias_value_id'");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.extra_fields =
            "\"codebook_value_id\": 12, \"codebook\": \"custom/v1\"";
        reject_descriptor("mxfp4-codebook", fields,
                          "has unknown field 'codebook");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.block_shape = "[1, 32]";
        reject_descriptor("mxfp4-block-shape", fields,
                          "has unknown field 'block_shape'");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.global_scale_value_id = "13";
        reject_descriptor("mxfp4-global-scale", fields,
                          "has unknown field 'global_scale_value_id'");
    }
    {
        DescriptorFields fields = mxfp8;
        fields.global_scale_value_id = "13";
        reject_descriptor("mxfp8-global-scale", fields,
                          "has unknown field 'global_scale_value_id'");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "null";
        reject_descriptor("nvfp4-null-global-scale", fields,
                          "global_scale_value_id must be a non-negative integer");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "-1";
        reject_descriptor("nvfp4-negative-global-scale", fields,
                          "global_scale_value_id must be an integer >= 0");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "10";
        reject_descriptor("nvfp4-global-scale-collision", fields,
                          "distinct value IDs");
    }
    {
        DescriptorFields fields = mxfp4;
        fields.scheme = "mlx-mxfp4/v2";
        reject_descriptor("mxfp4-unknown-version", fields,
                          "unsupported quantization scheme");
    }

    auto write_payload_case = [&](const std::string &name,
                                  const DescriptorFields &fields,
                                  const inferref::IRTensor &weight,
                                  const inferref::IRTensor &scale,
                                  const std::string &scale_dtype,
                                  const inferref::IRTensor *global = nullptr,
                                  const std::string &global_dtype =
                                      std::string("float32")) {
        const std::string dir = BeginCase(base, name);
        const std::string descriptor = Descriptor(fields);
        WriteTensor(dir + "/inputs/weight.irtensor", weight);
        WriteTensor(dir + "/quantization_parameters/v10.irtensor", scale);
        std::string values =
            ValueRecord(100, fields.storage_dtype, fields.logical_shape,
                        descriptor) +
            ", " + ValueRecord(10, scale_dtype, scale.shape);
        std::string parameters = ParameterEntry(
            10, "quantization_parameters/v10.irtensor", scale_dtype,
            scale.shape);
        if (global != nullptr)
        {
            WriteTensor(dir + "/quantization_parameters/v13.irtensor",
                        *global);
            values += ", " + ValueRecord(13, global_dtype, global->shape);
            parameters += ", " +
                ParameterEntry(13, "quantization_parameters/v13.irtensor",
                               global_dtype, global->shape);
        }
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor",
                      fields.storage_dtype, fields.logical_shape, descriptor),
            values, parameters));
        return dir;
    };

    const std::vector<int> zero_codes(64, 0);
    {
        const std::string dir = write_payload_case(
            "mxfp4-e8m0-ff", mxfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 32}, zero_codes),
            MakeUInt8({2, 1}, {0xFF, 127}), "uint8");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "mxfp4 E8M0 0xFF is rejected", "E8M0");
    }
    {
        DescriptorFields fields = mxfp8;
        const std::string dir = write_payload_case(
            "mxfp8-e8m0-ff", fields,
            MakeFloat8E4M3({2, 32}, zero_codes),
            MakeUInt8({2, 1}, {0xFF, 127}), "uint8");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "mxfp8 E8M0 0xFF is rejected", "E8M0");
    }
    const std::vector<int> nvfp4_zero_codes(32, 0);
    {
        const std::string dir = write_payload_case(
            "nvfp4-fp8-scale-nan-7f", nvfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeFloat8E4M3({2, 1}, {0x7F, 0x38}), "float8_e4m3fn");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "nvfp4 FP8 scale 0x7F is rejected",
                                 "FP8 E4M3 scale");
    }
    {
        const std::string dir = write_payload_case(
            "nvfp4-fp8-scale-nan-ff", nvfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeFloat8E4M3({2, 1}, {0xFF, 0x38}), "float8_e4m3fn");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "nvfp4 FP8 scale 0xFF is rejected",
                                 "FP8 E4M3 scale");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "13";
        const inferref::IRTensor global = MakeFloat32(
            std::vector<std::int64_t>{},
            {std::numeric_limits<float>::quiet_NaN()});
        const std::string dir = write_payload_case(
            "nvfp4-global-nan", fields,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeFloat8E4M3({2, 1}, {0x38, 0x38}), "float8_e4m3fn",
            &global);
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "nvfp4 non-finite global_scale is rejected",
                                 "global scale");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "13";
        const inferref::IRTensor global = MakeFloat32(
            std::vector<std::int64_t>{},
            {std::numeric_limits<float>::infinity()});
        const std::string dir = write_payload_case(
            "nvfp4-global-inf", fields,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeFloat8E4M3({2, 1}, {0x38, 0x38}), "float8_e4m3fn",
            &global);
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "nvfp4 infinite global_scale is rejected",
                                 "global scale");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "13";
        const inferref::IRTensor global =
            MakeFloat16Bits(std::vector<std::int64_t>{}, {0x3C00u});
        const std::string dir = write_payload_case(
            "nvfp4-global-wrong-dtype", fields,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeFloat8E4M3({2, 1}, {0x38, 0x38}), "float8_e4m3fn",
            &global, "float16");
        ExpectLoadRejected(dir, "nvfp4 float16 global_scale is rejected",
                           "must have dtype float32 and shape []");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "13";
        const inferref::IRTensor global = MakeFloat32({1}, {3.0f});
        const std::string dir = write_payload_case(
            "nvfp4-global-wrong-shape", fields,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeFloat8E4M3({2, 1}, {0x38, 0x38}), "float8_e4m3fn",
            &global);
        ExpectLoadRejected(dir, "nvfp4 non-scalar global_scale is rejected",
                           "must have dtype float32 and shape []");
    }
    {
        DescriptorFields fields = nvfp4;
        fields.global_scale_value_id = "13";
        const std::string dir = BeginCase(base, "nvfp4-missing-global-parameter");
        const std::string descriptor = Descriptor(fields);
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked4(inferref::DataType::kUInt4, {2, 16},
                                nvfp4_zero_codes));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat8E4M3({2, 1}, {0x38, 0x38}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4",
                      {2, 16}, descriptor),
            ValueRecord(100, "uint4", {2, 16}, descriptor) + ", " +
                ValueRecord(10, "float8_e4m3fn", {2, 1}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor",
                           "float8_e4m3fn", {2, 1})));
        ExpectLoadRejected(dir,
                           "nvfp4 missing global_scale parameter is rejected",
                           "references missing parameter value ID 13");
    }
    {
        DescriptorFields fields = mxfp8;
        std::vector<int> codes(64, 0x00);
        codes[0] = 0x7F;
        const std::string dir = write_payload_case(
            "mxfp8-code-nan", fields, MakeFloat8E4M3({2, 32}, codes),
            MakeUInt8({2, 1}, {127, 127}), "uint8");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "mxfp8 FP8 NaN code is rejected",
                                 "FP8 E4M3 codes");
    }
    {
        DescriptorFields fields = mxfp8;
        std::vector<int> codes(64, 0x7E);
        const std::string dir = write_payload_case(
            "mxfp8-overflow", fields, MakeFloat8E4M3({2, 32}, codes),
            MakeUInt8({2, 1}, {254, 127}), "uint8");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "mxfp8 float32 overflow is rejected",
                                 "overflow in float32");
    }
    {
        std::vector<int> codes(64, 4);
        const std::string dir = write_payload_case(
            "mxfp4-overflow", mxfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 32}, codes),
            MakeUInt8({2, 1}, {254, 127}), "uint8");
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "mxfp4 float32 overflow is rejected",
                                 "overflow in float32");
    }
    {
        const std::string dir = write_payload_case(
            "mxfp4-wrong-scale-dtype", mxfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 32}, zero_codes),
            MakeFloat32({2, 1}, {1.0f, 1.0f}), "float32");
        ExpectLoadRejected(dir, "mxfp4 float32 scale is rejected",
                           "must have dtype uint8");
    }
    {
        const std::string dir = write_payload_case(
            "mxfp4-wrong-scale-shape", mxfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 32}, zero_codes),
            MakeUInt8({2}, {1, 2}), "uint8");
        ExpectLoadRejected(dir, "mxfp4 wrong scale shape is rejected",
                           "shape [2, 1]");
    }
    {
        const std::string dir = write_payload_case(
            "nvfp4-wrong-scale-dtype", nvfp4,
            MakePacked4(inferref::DataType::kUInt4, {2, 16},
                        nvfp4_zero_codes),
            MakeUInt8({2, 1}, {0x38, 0x38}), "uint8");
        ExpectLoadRejected(dir, "nvfp4 uint8 scale is rejected",
                           "must have dtype float8_e4m3fn");
    }
}

// ---------------------------------------------------------------------------
// Fail-closed validation rules.
// ---------------------------------------------------------------------------

void TestFailClosedRules(const std::string &base)
{
    std::printf("fail-closed quantization metadata rules\n");

    DescriptorFields affine;
    const std::string affine_descriptor = Descriptor(affine);
    const std::string affine_values =
        ValueRecord(100, "int8", {2, 3}, affine_descriptor) + ", " +
        ValueRecord(10, "float32", {}) + ", " + ValueRecord(11, "int8", {});

    // Version gates: formats before 0.4 cannot carry quantization at all.
    {
        const std::string dir = BeginCase(base, "version-quantization-parameters");
        WriteManifest(dir, Manifest(
            PlainInputRole("x", "inputs/x.irtensor"), "",
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}),
            "0.2"));
        ExpectLoadRejected(dir, "0.2 rejects quantization_parameters",
                           "format_version '0.4'");
    }
    {
        const std::string dir = BeginCase(base, "version-input-quantization");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values, "", "0.3"));
        ExpectLoadRejected(dir, "0.3 rejects an input quantization descriptor",
                           "format_version '0.4'");
    }
    {
        const std::string dir = BeginCase(base, "version-unknown");
        WriteManifest(dir, Manifest(PlainInputRole("x", "inputs/x.irtensor"), "",
                                    "", "0.5"));
        ExpectLoadRejected(dir, "0.5 is rejected", "unsupported testcase format_version");
    }

    // Path traversal.
    {
        const std::string dir = BeginCase(base, "path-traversal");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "../escape.irtensor", "float32", {}) + ", " +
                ParameterEntry(11, "quantization_parameters/v11.irtensor",
                               "int8", {})));
        ExpectLoadRejected(dir, "parameter payload traversal is rejected",
                           "safe relative path");
    }

    // Missing scale, zero point, and codebook references.
    {
        DescriptorFields fields = affine;
        fields.scale_value_id = 99;
        const std::string dir = BeginCase(base, "missing-scale-reference");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            ValueRecord(100, "int8", {2, 3}, Descriptor(fields)) + ", " +
                ValueRecord(10, "float32", {}),
            ""));
        ExpectLoadRejected(dir, "missing scale reference is rejected",
                           "missing parameter value ID 99");
    }
    {
        DescriptorFields fields = affine;
        fields.zero_point_value_id = "98";
        const std::string dir = BeginCase(base, "missing-zero-reference");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            ValueRecord(100, "int8", {2, 3}, Descriptor(fields)) + ", " +
                ValueRecord(10, "float32", {}),
            ""));
        ExpectLoadRejected(dir, "missing zero-point reference is rejected",
                           "missing parameter value ID 98");
    }
    {
        DescriptorFields fields;
        fields.scheme = "nf4/v1";
        fields.storage_dtype = "uint4";
        fields.zero_point_value_id = "null";
        fields.granularity = "per_block";
        fields.group_size = "4";
        fields.codebook_value_id = 97;
        const std::string dir = BeginCase(base, "missing-codebook-reference");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {2, 3},
                      Descriptor(fields)),
            ValueRecord(100, "uint4", {2, 3}, Descriptor(fields)) + ", " +
                ValueRecord(10, "float32", {2}),
            ""));
        ExpectLoadRejected(dir, "missing codebook reference is rejected",
                           "missing parameter value ID 97");
    }

    // Duplicate / malformed / incomplete parameter collections.
    {
        const std::string dir = BeginCase(base, "duplicate-parameter-ids");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " +
                ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {})));
        ExpectLoadRejected(dir, "duplicate parameter IDs are rejected",
                           "duplicate quantization parameter value_id");
    }
    {
        const std::string dir = BeginCase(base, "parameter-id-key");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {},
                           "", "id") +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "an 'id' parameter entry is rejected",
                           "must use the 'value_id' key");
    }
    {
        DescriptorFields fields = affine;
        fields.zero_point_value_id = "null";
        const std::string dir = BeginCase(base, "unreferenced-parameter");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            ValueRecord(100, "int8", {2, 3}, Descriptor(fields)) + ", " +
                ValueRecord(10, "float32", {}) + ", " + ValueRecord(11, "int8", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "an unreferenced parameter is rejected",
                           "unreferenced: 11");
    }
    {
        const std::string dir = BeginCase(base, "missing-parameter-entry");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values, ""));
        ExpectLoadRejected(dir, "a missing quantization_parameters collection is rejected",
                           "missing quantization_parameters");
    }
    {
        // A declared parameter whose payload file is absent must surface as a
        // TestcaseError, never as a raw IRTensorError from the payload reader.
        const std::string dir = BeginCase(base, "missing-parameter-payload");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "an absent parameter payload is rejected",
                           "payload 'quantization_parameters/v10.irtensor' is"
                           " unreadable");
    }
    {
        const std::string dir = BeginCase(base, "duplicate-value-ids");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values + ", " + ValueRecord(100, "int8", {2, 3}),
            ""));
        ExpectLoadRejected(dir, "duplicate value IDs are rejected",
                           "duplicate value ID");
    }

    // Header versus manifest dtype/shape/nbytes mismatches.
    {
        const std::string dir = BeginCase(base, "parameter-dtype-mismatch");
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "int8", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "parameter manifest dtype mismatch is rejected",
                           "manifest dtype 'int8' differs from payload header dtype"
                           " 'float32'");
    }
    {
        const std::string dir = BeginCase(base, "parameter-shape-mismatch");
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {2}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "parameter manifest shape mismatch is rejected",
                           "manifest shape [2] differs from payload header shape []");
    }
    {
        const std::string dir = BeginCase(base, "parameter-nbytes-mismatch");
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {},
                           "2") +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "parameter manifest nbytes mismatch is rejected",
                           "manifest nbytes differs from payload header nbytes");
    }
    {
        const std::string dir = BeginCase(base, "input-dtype-mismatch");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeFloat32({2, 3}, {0, 0, 0, 0, 0, 0}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "input manifest dtype mismatch is rejected",
                           "manifest dtype 'int8' differs from payload header dtype"
                           " 'float32'");
    }
    {
        DescriptorFields fields = affine;
        fields.logical_shape = {3, 2};
        const std::string dir = BeginCase(base, "input-shape-mismatch");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {3, 2},
                      Descriptor(fields)),
            ValueRecord(100, "int8", {3, 2}, Descriptor(fields)) + ", " +
                ValueRecord(10, "float32", {}) + ", " + ValueRecord(11, "int8", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "input manifest shape mismatch is rejected",
                           "manifest shape [3, 2] differs from payload header shape"
                           " [2, 3]");
    }
    {
        const std::string dir = BeginCase(base, "input-values-shape-mismatch");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            ValueRecord(100, "int8", {3, 2}, affine_descriptor) + ", " +
                ValueRecord(10, "float32", {}) + ", " + ValueRecord(11, "int8", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        ExpectLoadRejected(dir, "values record shape disagreement is rejected",
                           "values record dtype/shape differs");
    }

    // Descriptor schema rules.
    {
        DescriptorFields fields = affine;
        fields.granularity = "per_axis";
        fields.axis = "null";
        const std::string dir = BeginCase(base, "per-axis-axis-missing");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "per_axis without an axis is rejected",
                           "axis must be an integer >= 0");
    }
    {
        DescriptorFields fields = affine;
        fields.granularity = "per_group";
        fields.axis = "1";
        fields.group_size = "null";
        const std::string dir = BeginCase(base, "per-group-group-missing");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "per_group without a group size is rejected",
                           "group_size must be an integer >= 1");
    }
    {
        DescriptorFields fields = affine;
        fields.axis = "0";
        const std::string dir = BeginCase(base, "per-tensor-axis-present");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "per_tensor with an axis is rejected",
                           "per_tensor requires axis=null");
    }
    {
        DescriptorFields fields = affine;
        fields.granularity = "per_axis";
        fields.axis = "2";
        const std::string dir = BeginCase(base, "axis-out-of-range");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "an out-of-range axis is rejected",
                           "axis must be less than the logical rank");
    }
    {
        DescriptorFields fields = affine;
        fields.granularity = "per_channel";
        fields.axis = "1";
        const std::string dir = BeginCase(base, "unsupported-granularity");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "an unsupported granularity is rejected",
                           "unsupported granularity 'per_channel'");
    }
    {
        DescriptorFields fields = affine;
        fields.scheme = "affine-int2/v1";
        fields.storage_dtype = "int2";
        const std::string dir = BeginCase(base, "unsupported-scheme");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "an unsupported scheme is rejected",
                           "unsupported quantization scheme");
    }
    {
        DescriptorFields fields = affine;
        fields.extra_fields = "\"codebook_value_id\": 12, \"codebook\": "
                              "\"bitsandbytes-nf4/v1\"";
        const std::string dir = BeginCase(base, "affine-codebook");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "an affine descriptor with codebook fields is rejected",
                           "has unknown field 'codebook");
    }
    {
        DescriptorFields fields = affine;
        fields.zero_point_value_id = "10";
        const std::string dir = BeginCase(base, "scale-equals-zero");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "scale and zero point must have distinct IDs",
                           "distinct value IDs");
    }
    {
        DescriptorFields fields;
        fields.scheme = "nf4/v1";
        fields.storage_dtype = "uint4";
        fields.granularity = "per_block";
        fields.group_size = "4";
        const std::string dir = BeginCase(base, "nf4-zero-point");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "NF4 with a zero point is rejected",
                           "NF4 requires per_block granularity");
    }
    {
        DescriptorFields fields;
        fields.scheme = "nf4/v1";
        fields.storage_dtype = "uint4";
        fields.zero_point_value_id = "null";
        fields.granularity = "per_axis";
        fields.axis = "1";
        fields.group_size = "null";
        const std::string dir = BeginCase(base, "nf4-per-axis");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "NF4 per_axis is rejected",
                           "NF4 requires per_block granularity");
    }
    {
        DescriptorFields fields;
        fields.format_version = "1.1";
        const std::string dir = BeginCase(base, "descriptor-version");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      Descriptor(fields)),
            affine_values, ""));
        ExpectLoadRejected(dir, "an unsupported descriptor format_version is rejected",
                           "unsupported format or format_version");
    }
    {
        DescriptorFields nested = affine;
        nested.scale_value_id = 10;
        nested.zero_point_value_id = "null";
        const std::string dir = BeginCase(base, "nested-parameter");
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            ValueRecord(100, "int8", {2, 3}, affine_descriptor) + ", " +
                ValueRecord(10, "int8", {}, Descriptor(nested)) + ", " +
                ValueRecord(11, "int8", {}),
            ""));
        ExpectLoadRejected(dir, "a nested quantized parameter is rejected",
                           "nested quantized parameters");
    }

    std::printf("dequantization fail-closed rules\n");
    // A valid affine testcase whose scale is zero (Python rejects this).
    {
        const std::string dir = BeginCase(base, "zero-affine-scale");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.0f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        Check(true, "a zero affine scale still loads");
        ExpectDequantizeRejected(testcase, "weight",
                                 "a zero affine scale is rejected by dequantization",
                                 "strictly positive");
    }
    // A valid NF4 testcase with a mutated codebook.
    {
        DescriptorFields fields;
        fields.scheme = "nf4/v1";
        fields.storage_dtype = "uint4";
        fields.zero_point_value_id = "null";
        fields.granularity = "per_block";
        fields.group_size = "4";
        const std::string descriptor = Descriptor(fields);
        const std::string dir = BeginCase(base, "codebook-mismatch");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakePacked4(inferref::DataType::kUInt4, {2, 3},
                                {0, 1, 2, 3, 4, 5}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({2}, {0.5f, 0.5f}));
        inferref::IRTensor codebook = MakeNf4Codebook();
        const float wrong = 0.125f;
        std::memcpy(codebook.data.data(), &wrong, sizeof(wrong));
        WriteTensor(dir + "/quantization_parameters/v12.irtensor", codebook);
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "uint4", {2, 3},
                      descriptor),
            ValueRecord(100, "uint4", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {2}) + ", " +
                ValueRecord(12, "float32", {16}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {2}) +
                ", " + ParameterEntry(12, "quantization_parameters/v12.irtensor",
                                      "float32", {16})));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "a noncanonical NF4 codebook is rejected",
                                 "do not match bitsandbytes-nf4/v1");
    }
    // Affine float32 overflow is rejected, matching numpy errstate(over="raise").
    {
        DescriptorFields fields = affine;
        fields.zero_point_value_id = "null";
        const std::string descriptor = Descriptor(fields);
        const std::string dir = BeginCase(base, "overflow");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {127, 127, 127, 127, 127, 127}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {3.4028234663852886e38f}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      descriptor),
            ValueRecord(100, "int8", {2, 3}, descriptor) + ", " +
                ValueRecord(10, "float32", {}),
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {})));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        ExpectDequantizeRejected(testcase, "weight",
                                 "float32 overflow is rejected",
                                 "overflow in float32");
    }
    // API errors for unknown or unquantized roles/parameters.
    {
        const std::string dir = BeginCase(base, "api-errors");
        WriteTensor(dir + "/inputs/weight.irtensor",
                    MakeInt8({2, 3}, {-128, -3, 0, 1, 5, 127}));
        WriteTensor(dir + "/quantization_parameters/v10.irtensor",
                    MakeFloat32({}, {0.5f}));
        WriteTensor(dir + "/quantization_parameters/v11.irtensor", MakeInt8({}, {3}));
        WriteManifest(dir, Manifest(
            InputRole("weight", 100, "inputs/weight.irtensor", "int8", {2, 3},
                      affine_descriptor),
            affine_values,
            ParameterEntry(10, "quantization_parameters/v10.irtensor", "float32", {}) +
                ", " + ParameterEntry(11, "quantization_parameters/v11.irtensor",
                                      "int8", {})));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        bool unknown_role = false;
        try
        {
            (void)testcase.HasInputQuantization("missing");
        }
        catch (const inferref::TestcaseError &)
        {
            unknown_role = true;
        }
        Check(unknown_role, "HasInputQuantization rejects an unknown role");
        bool unknown_parameter = false;
        try
        {
            (void)testcase.QuantizationParameter(999);
        }
        catch (const inferref::TestcaseError &)
        {
            unknown_parameter = true;
        }
        Check(unknown_parameter, "QuantizationParameter rejects an unknown ID");
    }
    {
        // Unquantized 0.2 testcases keep working and expose no quantization.
        const std::string dir = BeginCase(base, "unquantized");
        WriteTensor(dir + "/inputs/x.irtensor", MakeFloat32({1}, {1.0f}));
        WriteManifest(dir, Manifest(PlainInputRole("x", "inputs/x.irtensor"), "",
                                    "", "0.2"));
        const inferref::Testcase testcase = inferref::Testcase::Load(dir);
        Check(!testcase.HasInputQuantization("x"), "0.2 input is not quantized");
        Check(testcase.FormatVersion() == "0.2", "0.2 FormatVersion is preserved");
        bool unquantized = false;
        try
        {
            (void)testcase.DequantizeInputToFloat32("x");
        }
        catch (const inferref::TestcaseError &)
        {
            unquantized = true;
        }
        Check(unquantized, "DequantizeInputToFloat32 rejects an unquantized role");
    }
}

// ---------------------------------------------------------------------------
// Python-generated goldens: float32 bit equality across every case.
// ---------------------------------------------------------------------------

std::uint32_t ParseHexBits(const std::string &text)
{
    return static_cast<std::uint32_t>(
        std::stoul(text, nullptr, 16));
}

void TestGoldenDirectory(const std::string &directory)
{
    std::printf("Python golden agreement from %s\n", directory.c_str());
    const inferref::json::Value root =
        inferref::json::Parse(ReadFile(directory + "/goldens.json"));
    Check(root.IsObject() &&
              root.At("format").string == "inferref-cpp-quantization-goldens",
          "goldens.json format");
    const auto &cases = root.At("cases").array;
    Check(cases.size() >= 44, "goldens.json has at least 44 cases");
    for (const inferref::json::Value &entry : cases)
    {
        const std::string name = entry.At("name").string;
        const std::string case_dir =
            directory + "/" + entry.At("testcase").string;
        const std::string input = entry.At("input").string;
        const inferref::Testcase testcase =
            inferref::Testcase::Load(case_dir);
        Check(testcase.FormatVersion() == "0.4", name + ": format_version 0.4");
        Check(testcase.HasInputQuantization(input), name + ": quantized input");
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization(input);
        Check(spec.scheme == entry.At("scheme").string, name + ": scheme");
        Check(spec.granularity == entry.At("granularity").string,
              name + ": granularity");
        Check(!testcase.QuantizationParameterIds().empty(),
              name + ": parameters were loaded");
        if (spec.IsMlxAffine())
        {
            Check(spec.has_bias && spec.bias_value_id >= 0,
                  name + ": MLX descriptor has bias_value_id");
            Check(!spec.has_zero_point,
                  name + ": MLX descriptor has null zero point");
            Check(spec.ParameterValueIds() ==
                      std::vector<std::int64_t>(
                          {spec.scale_value_id, spec.bias_value_id}),
                  name + ": ParameterValueIds returns scale then bias");
        }
        if (spec.IsMlxMicroscaling())
        {
            Check(!spec.has_bias && !spec.has_zero_point && !spec.has_codebook,
                  name + ": microscaling descriptor has no bias, zero point, or codebook");
            if (spec.scheme == "mlx-nvfp4/v1" && spec.has_global_scale)
            {
                Check(spec.ParameterValueIds() ==
                          std::vector<std::int64_t>(
                              {spec.scale_value_id,
                               spec.global_scale_value_id}),
                      name +
                          ": ParameterValueIds returns scale then global_scale");
            }
            else
            {
                Check(spec.ParameterValueIds() ==
                          std::vector<std::int64_t>({spec.scale_value_id}),
                      name + ": ParameterValueIds returns scale only");
            }
        }

        std::vector<std::uint32_t> expected;
        expected.reserve(entry.At("bits").array.size());
        for (const inferref::json::Value &bits : entry.At("bits").array)
            expected.push_back(ParseHexBits(bits.string));
        const std::vector<float> actual =
            testcase.DequantizeInputToFloat32(input);
        Check(BitsEqual(actual, expected), name + ": C++ float32 bits match Python");

        if (entry.Has("extra_inputs"))
        {
            for (const inferref::json::Value &extra : entry.At("extra_inputs").array)
            {
                const std::string extra_input = extra.At("input").string;
                Check(testcase.HasInputQuantization(extra_input),
                      name + ": quantized extra input " + extra_input);
                std::vector<std::uint32_t> extra_expected;
                extra_expected.reserve(extra.At("bits").array.size());
                for (const inferref::json::Value &bits : extra.At("bits").array)
                    extra_expected.push_back(ParseHexBits(bits.string));
                Check(BitsEqual(
                          testcase.DequantizeInputToFloat32(extra_input),
                          extra_expected),
                      name + ": C++ float32 bits match Python for " +
                          extra_input);
            }
        }

        const inferref::IRTensor reference =
            inferref::ReadIRTensor(case_dir + "/reference/y.irtensor");
        Check(BitsEqual(reference.AsFloat32(), expected),
              name + ": reference payload matches the recorded bits");
    }
}

void TestHoistedGranularityLayouts()
{
    std::printf("TestHoistedGranularityLayouts:\n");

    // 1. per_tensor on a 3D tensor (affine-int8/v1)
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int8/v1";
        spec.storage_dtype = "int8";
        spec.logical_shape = {2, 3, 4};
        spec.scale_value_id = 10;
        spec.has_zero_point = true;
        spec.zero_point_value_id = 11;
        spec.granularity = "per_tensor";

        std::vector<int> code_vals(24);
        for (int i = 0; i < 24; ++i)
            code_vals[static_cast<std::size_t>(i)] = (i * 7 - 80);
        const inferref::IRTensor codes = MakeInt8({2, 3, 4}, code_vals);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({}, {0.125f});
        params[11] = MakeInt8({}, {-3});

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(24);
        for (std::size_t i = 0; i < 24; ++i)
        {
            const float v = (static_cast<float>(code_vals[i]) - (-3.0f)) * 0.125f;
            expected[i] = FloatBits(v);
        }
        Check(BitsEqual(actual, expected),
              "hoisted per_tensor 3D affine-int8/v1 bit parity");
    }

    // 2. per_axis on a non-last axis: shape {2, 3, 4}, axis=1
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int8/v1";
        spec.storage_dtype = "int8";
        spec.logical_shape = {2, 3, 4};
        spec.scale_value_id = 10;
        spec.has_zero_point = true;
        spec.zero_point_value_id = 11;
        spec.granularity = "per_axis";
        spec.has_axis = true;
        spec.axis = 1;

        std::vector<int> code_vals(24);
        for (int i = 0; i < 24; ++i)
            code_vals[static_cast<std::size_t>(i)] = (i * 7 - 80);
        const inferref::IRTensor codes = MakeInt8({2, 3, 4}, code_vals);
        const std::vector<float> scales = {0.25f, 0.5f, 1.5f};
        const std::vector<int> zeros = {-2, 0, 5};
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({3}, scales);
        params[11] = MakeInt8({3}, zeros);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(24);
        for (int o = 0; o < 2; ++o)
        {
            for (int a = 0; a < 3; ++a)
            {
                for (int inn = 0; inn < 4; ++inn)
                {
                    const std::size_t flat = static_cast<std::size_t>((o * 3 + a) * 4 + inn);
                    const float v = (static_cast<float>(code_vals[flat]) -
                                     static_cast<float>(zeros[static_cast<std::size_t>(a)])) *
                                    scales[static_cast<std::size_t>(a)];
                    expected[flat] = FloatBits(v);
                }
            }
        }
        Check(BitsEqual(actual, expected),
              "hoisted per_axis 3D non-last axis bit parity");
    }

    // 3. per_group with non-divisible innermost axis: shape {2, 5}, axis=1, group_size=2
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int4/v1";
        spec.storage_dtype = "int4";
        spec.logical_shape = {2, 5};
        spec.scale_value_id = 10;
        spec.has_zero_point = true;
        spec.zero_point_value_id = 11;
        spec.granularity = "per_group";
        spec.has_axis = true;
        spec.axis = 1;
        spec.has_group_size = true;
        spec.group_size = 2;

        const std::vector<int> code_vals = {-8, -3, 0, 4, 7, -5, -1, 2, 6, -4};
        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kInt4, {2, 5}, code_vals);
        const std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.25f, 1.5f, 2.0f};
        const std::vector<int> zeros = {-1, 0, 2, -2, 1, 3};
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({2, 3}, scales);
        params[11] = MakeInt8({2, 3}, zeros);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(10);
        for (int r = 0; r < 2; ++r)
        {
            for (int c = 0; c < 5; ++c)
            {
                const std::size_t flat = static_cast<std::size_t>(r * 5 + c);
                const std::size_t pidx = static_cast<std::size_t>(r * 3 + (c / 2));
                const float v = (static_cast<float>(code_vals[flat]) -
                                 static_cast<float>(zeros[pidx])) *
                                scales[pidx];
                expected[flat] = FloatBits(v);
            }
        }
        Check(BitsEqual(actual, expected),
              "hoisted per_group non-divisible innermost axis bit parity");
    }

    // 4. per_group with non-innermost axis AND non-divisible dimension:
    //    shape {2, 5, 3}, axis=1, group_size=2 -> parameter_shape {2, 3, 3}
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "scaled-fp8-e5m2/v1";
        spec.storage_dtype = "float8_e5m2";
        spec.logical_shape = {2, 5, 3};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.granularity = "per_group";
        spec.has_axis = true;
        spec.axis = 1;
        spec.has_group_size = true;
        spec.group_size = 2;

        std::vector<int> fp8_bits(30);
        for (int i = 0; i < 30; ++i)
            fp8_bits[static_cast<std::size_t>(i)] = (i * 7 + 4) & 0x73;
        const inferref::IRTensor codes = MakeFloat8E5M2({2, 5, 3}, fp8_bits);
        std::vector<float> scales(18);
        for (int i = 0; i < 18; ++i)
            scales[static_cast<std::size_t>(i)] = 0.25f * static_cast<float>(i + 1);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({2, 3, 3}, scales);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(30);
        for (int o = 0; o < 2; ++o)
        {
            for (int a = 0; a < 5; ++a)
            {
                for (int inn = 0; inn < 3; ++inn)
                {
                    const std::size_t flat = static_cast<std::size_t>((o * 5 + a) * 3 + inn);
                    const std::size_t pidx = static_cast<std::size_t>((o * 3 + (a / 2)) * 3 + inn);
                    const float decoded = inferref::DecodeFloat8(
                        static_cast<std::uint8_t>(fp8_bits[flat]),
                        inferref::DataType::kFloat8E5M2);
                    expected[flat] = FloatBits(decoded * scales[pidx]);
                }
            }
        }
        Check(BitsEqual(actual, expected),
              "hoisted per_group non-innermost non-divisible axis bit parity");
    }

    // 5. per_block with non-divisible 2D tiles: shape {5, 7}, block_shape {2, 3}
    //    -> parameter_shape {3, 3}
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "scaled-fp8-e4m3fn/v1";
        spec.storage_dtype = "float8_e4m3fn";
        spec.logical_shape = {5, 7};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.granularity = "per_block";
        spec.block_shape = {2, 3};

        std::vector<int> fp8_bits(35);
        for (int i = 0; i < 35; ++i)
        {
            int b = (i * 13 + 5) & 0xFF;
            if ((b & 0x7F) == 0x7F)
                b = 0x38;
            fp8_bits[static_cast<std::size_t>(i)] = b;
        }
        const inferref::IRTensor codes = MakeFloat8E4M3({5, 7}, fp8_bits);
        const std::vector<float> scales = {
            0.125f, 0.25f, 0.5f,
            0.75f,  1.0f,  1.25f,
            1.5f,   2.0f,  2.5f,
        };
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({3, 3}, scales);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(35);
        for (int r = 0; r < 5; ++r)
        {
            for (int c = 0; c < 7; ++c)
            {
                const std::size_t flat = static_cast<std::size_t>(r * 7 + c);
                const std::size_t pidx = static_cast<std::size_t>((r / 2) * 3 + (c / 3));
                const float decoded = inferref::DecodeFloat8(
                    static_cast<std::uint8_t>(fp8_bits[flat]),
                    inferref::DataType::kFloat8E4M3FN);
                expected[flat] = FloatBits(decoded * scales[pidx]);
            }
        }
        Check(BitsEqual(actual, expected),
              "hoisted per_block non-divisible 2D tiles bit parity");
    }
}

void TestStreamingDequantizationEdgeCases()
{
    std::printf("streaming dequantizer edge cases: unaligned packed spans, "
                "partial NF4/LUT tails, symmetric affine, empty tensors\n");

    // 1. Unaligned packed 4-bit per_group boundaries (odd group_size=3,
    //    odd row length=5 -> spans [0,3), [3,5), [5,8), [8,10)).
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int4/v1";
        spec.storage_dtype = "int4";
        spec.logical_shape = {2, 5};
        spec.scale_value_id = 10;
        spec.has_zero_point = true;
        spec.zero_point_value_id = 11;
        spec.granularity = "per_group";
        spec.has_axis = true;
        spec.axis = 1;
        spec.has_group_size = true;
        spec.group_size = 3;

        const std::vector<int> code_vals = {-8, -5, -1, 0, 7, 6, -3, 2, -7, 4};
        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kInt4, {2, 5}, code_vals);
        const std::vector<float> scales = {0.5f, 0.25f, 1.5f, 0.125f};
        const std::vector<int> zeros = {-2, 1, 0, -4};
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({2, 2}, scales);
        params[11] = MakeInt8({2, 2}, zeros);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(10);
        for (int r = 0; r < 2; ++r)
        {
            for (int c = 0; c < 5; ++c)
            {
                const std::size_t flat = static_cast<std::size_t>(r * 5 + c);
                const std::size_t pidx = static_cast<std::size_t>(r * 2 + (c / 3));
                expected[flat] = FloatBits(
                    (static_cast<float>(code_vals[flat]) -
                     static_cast<float>(zeros[pidx])) *
                    scales[pidx]);
            }
        }
        Check(BitsEqual(actual, expected),
              "streaming int4 unaligned per_group boundaries bit parity");
    }

    // 2. Unaligned packed 4-bit per_group with non-innermost axis (span=1 at
    //    every odd/even nibble boundary): shape {2, 3, 3}, axis=1, group_size=2.
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-uint4/v1";
        spec.storage_dtype = "uint4";
        spec.logical_shape = {2, 3, 3};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.granularity = "per_group";
        spec.has_axis = true;
        spec.axis = 1;
        spec.has_group_size = true;
        spec.group_size = 2;

        std::vector<int> code_vals(18);
        for (int i = 0; i < 18; ++i)
            code_vals[static_cast<std::size_t>(i)] = (i * 5 + 3) & 0x0F;
        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kUInt4, {2, 3, 3}, code_vals);
        std::vector<float> scales(12);
        for (int i = 0; i < 12; ++i)
            scales[static_cast<std::size_t>(i)] = 0.25f * static_cast<float>(i + 1);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({2, 2, 3}, scales);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(18);
        for (int o = 0; o < 2; ++o)
        {
            for (int a = 0; a < 3; ++a)
            {
                for (int inn = 0; inn < 3; ++inn)
                {
                    const std::size_t flat =
                        static_cast<std::size_t>((o * 3 + a) * 3 + inn);
                    const std::size_t pidx =
                        static_cast<std::size_t>((o * 2 + (a / 2)) * 3 + inn);
                    expected[flat] = FloatBits(
                        static_cast<float>(code_vals[flat]) * scales[pidx]);
                }
            }
        }
        Check(BitsEqual(actual, expected),
              "streaming symmetric uint4 non-innermost per_group bit parity");
    }

    // 3. Partial NF4 tail block with unaligned odd group_size=5 on 13 elements.
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "nf4/v1";
        spec.storage_dtype = "uint4";
        spec.logical_shape = {13};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.has_codebook = true;
        spec.codebook_value_id = 12;
        spec.codebook = "bitsandbytes-nf4/v1";
        spec.granularity = "per_block";
        spec.has_group_size = true;
        spec.group_size = 5;

        const std::vector<int> code_vals = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15};
        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kUInt4, {13}, code_vals);
        const std::vector<float> scales = {0.5f, 1.25f, 0.0f};
        const inferref::IRTensor codebook = MakeNf4Codebook();
        const std::vector<float> book = codebook.AsFloat32();
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({3}, scales);
        params[12] = codebook;

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(13);
        for (std::size_t i = 0; i < 13; ++i)
        {
            expected[i] = FloatBits(
                book[static_cast<std::size_t>(code_vals[i])] * scales[i / 5]);
        }
        Check(BitsEqual(actual, expected),
              "streaming NF4 unaligned partial tail block bit parity");
    }

    // 4. Partial LUT-Q2 tail block with unaligned group_size=3 on 11 elements
    //    (crosses 2-bit byte boundaries at indices 3, 6, 9 with tail of 2).
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "lut-q2/v1";
        spec.storage_dtype = "uint2";
        spec.logical_shape = {11};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.has_codebook = true;
        spec.codebook_value_id = 12;
        spec.codebook = "custom/v1";
        spec.granularity = "per_block";
        spec.has_group_size = true;
        spec.group_size = 3;

        const std::vector<int> code_vals = {0, 1, 2, 3, 2, 1, 0, 3, 1, 2, 0};
        const inferref::IRTensor codes =
            MakePacked2(inferref::DataType::kUInt2, {11}, code_vals);
        const std::vector<float> scales = {0.5f, -1.0f, 2.0f, 0.25f};
        const std::vector<float> book = {-1.5f, -0.25f, 0.75f, 2.5f};
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({4}, scales);
        params[12] = MakeFloat32({4}, book);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(11);
        for (std::size_t i = 0; i < 11; ++i)
        {
            expected[i] = FloatBits(
                book[static_cast<std::size_t>(code_vals[i])] * scales[i / 3]);
        }
        Check(BitsEqual(actual, expected),
              "streaming LUT-Q2 unaligned partial tail block bit parity");
    }

    // 5. Partial LUT-Q4 tail block with unaligned group_size=5 on 9 elements.
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "lut-q4/v1";
        spec.storage_dtype = "uint4";
        spec.logical_shape = {3, 3};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.has_codebook = true;
        spec.codebook_value_id = 12;
        spec.codebook = "custom/v1";
        spec.granularity = "per_group";
        spec.has_group_size = true;
        spec.group_size = 5;

        const std::vector<int> code_vals = {0, 3, 7, 11, 15, 2, 6, 10, 14};
        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kUInt4, {3, 3}, code_vals);
        const std::vector<float> scales = {0.75f, -0.5f};
        std::vector<float> book(16);
        for (int i = 0; i < 16; ++i)
            book[static_cast<std::size_t>(i)] = static_cast<float>(i - 8) * 0.125f;
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({2}, scales);
        params[12] = MakeFloat32({16}, book);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(9);
        for (std::size_t i = 0; i < 9; ++i)
        {
            expected[i] = FloatBits(
                book[static_cast<std::size_t>(code_vals[i])] * scales[i / 5]);
        }
        Check(BitsEqual(actual, expected),
              "streaming LUT-Q4 unaligned partial tail block bit parity");
    }

    // 6. Symmetric affine-int8 per_tensor and per_axis without zero points.
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int8/v1";
        spec.storage_dtype = "int8";
        spec.logical_shape = {2, 3};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.granularity = "per_axis";
        spec.has_axis = true;
        spec.axis = 0;

        const std::vector<int> code_vals = {-128, -1, 0, 1, 42, 127};
        const inferref::IRTensor codes = MakeInt8({2, 3}, code_vals);
        const std::vector<float> scales = {0.5f, 0.25f};
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({2}, scales);

        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        std::vector<std::uint32_t> expected(6);
        for (int r = 0; r < 2; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                const std::size_t flat = static_cast<std::size_t>(r * 3 + c);
                expected[flat] = FloatBits(
                    static_cast<float>(code_vals[flat]) *
                    scales[static_cast<std::size_t>(r)]);
            }
        }
        Check(BitsEqual(actual, expected),
              "streaming symmetric affine-int8 per_axis without zero point");
    }

    // 7. Zero-element tensors for affine, NF4, and LUT.
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int4/v1";
        spec.storage_dtype = "int4";
        spec.logical_shape = {0, 4};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.granularity = "per_tensor";

        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kInt4, {0, 4}, {});
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({}, {0.5f});
        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        Check(actual.empty(), "zero-element symmetric affine-int4 returns empty");
    }
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "nf4/v1";
        spec.storage_dtype = "uint4";
        spec.logical_shape = {0};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.has_codebook = true;
        spec.codebook_value_id = 12;
        spec.codebook = "bitsandbytes-nf4/v1";
        spec.granularity = "per_block";
        spec.has_group_size = true;
        spec.group_size = 4;

        const inferref::IRTensor codes =
            MakePacked4(inferref::DataType::kUInt4, {0}, {});
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({0}, {});
        params[12] = MakeNf4Codebook();
        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        Check(actual.empty(), "zero-element NF4 returns empty");
    }
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "lut-q2/v1";
        spec.storage_dtype = "uint2";
        spec.logical_shape = {0};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.has_codebook = true;
        spec.codebook_value_id = 12;
        spec.codebook = "custom/v1";
        spec.granularity = "per_block";
        spec.has_group_size = true;
        spec.group_size = 4;

        const inferref::IRTensor codes =
            MakePacked2(inferref::DataType::kUInt2, {0}, {});
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({0}, {});
        params[12] = MakeFloat32({4}, {-1.0f, 0.0f, 0.5f, 1.0f});
        const std::vector<float> actual =
            inferref::DequantizeQuantizationFloat32(spec, codes, params);
        Check(actual.empty(), "zero-element LUT-Q2 returns empty");
    }

    // 8. Float32 parameter payload size mismatch is rejected before TypedData.
    {
        inferref::QuantizationSpec spec;
        spec.scheme = "affine-int8/v1";
        spec.storage_dtype = "int8";
        spec.logical_shape = {2, 2};
        spec.scale_value_id = 10;
        spec.has_zero_point = false;
        spec.granularity = "per_tensor";

        const inferref::IRTensor codes = MakeInt8({2, 2}, {1, 2, 3, 4});
        inferref::IRTensor bad_scale = MakeFloat32({}, {0.5f});
        bad_scale.data.resize(2);  // truncated float32 scalar
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = bad_scale;

        bool rejected = false;
        try
        {
            (void)inferref::DequantizeQuantizationFloat32(spec, codes, params);
        }
        catch (const inferref::QuantizationError &error)
        {
            rejected = std::string(error.what()).find("payload size mismatch") !=
                       std::string::npos;
        }
        Check(rejected,
              "truncated float32 scale payload rejected before TypedData");
    }
}

inferref::QuantizationSpec ParseDescriptorSpec(const DescriptorFields &fields)
{
    return inferref::ParseQuantizationSpec(
        inferref::json::Parse(Descriptor(fields)));
}

inferref::IRTensor MakeMlxParam(inferref::DataType dtype,
                                const std::vector<std::int64_t> &shape,
                                const std::vector<float> &values)
{
    if (dtype == inferref::DataType::kFloat32)
        return MakeFloat32(shape, values);
    std::vector<std::uint16_t> bits;
    bits.reserve(values.size());
    for (const float value : values)
    {
        bits.push_back(dtype == inferref::DataType::kFloat16
                           ? inferref::EncodeFloat16(value)
                           : inferref::EncodeBFloat16(value));
    }
    return MakeReduced16(dtype, shape, bits);
}

std::vector<float> TensorFloatValues(const inferref::IRTensor &tensor)
{
    std::vector<float> values(static_cast<std::size_t>(tensor.Numel()));
    if (!values.empty())
    {
        std::memcpy(values.data(), tensor.data.data(),
                    values.size() * sizeof(float));
    }
    return values;
}

bool FloatBitsEqual(const std::vector<float> &left,
                    const std::vector<float> &right)
{
    if (left.size() != right.size())
        return false;
    for (std::size_t i = 0; i < left.size(); ++i)
    {
        if (FloatBits(left[i]) != FloatBits(right[i]))
        {
            std::printf("       first mismatch at %zu: got 0x%08x, want 0x%08x\n",
                        i, FloatBits(left[i]), FloatBits(right[i]));
            return false;
        }
    }
    return true;
}

std::vector<float> SliceRange(const std::vector<float> &values,
                              std::size_t begin, std::size_t count)
{
    return std::vector<float>(
        values.begin() + static_cast<std::ptrdiff_t>(begin),
        values.begin() + static_cast<std::ptrdiff_t>(begin + count));
}

bool CanonicalFloat32Shape(const inferref::IRTensor &tensor,
                           std::int64_t rows, std::int64_t cols)
{
    return tensor.dtype == inferref::DataType::kFloat32 &&
           tensor.shape == std::vector<std::int64_t>({rows, cols}) &&
           tensor.stride == std::vector<std::int64_t>({cols, 1}) &&
           tensor.storage_offset == 0 &&
           tensor.IsCanonicalContiguous() &&
           tensor.data.size() ==
               static_cast<std::size_t>(rows * cols) * sizeof(float);
}

void TestMlxExpertSliceAffine()
{
    std::printf("MLX affine expert slice dequantization parity\n");
    struct WidthCase
    {
        const char *scheme;
        const char *storage;
        int bits;
        inferref::DataType scale_dtype;
        inferref::DataType bias_dtype;
    };
    const WidthCase cases[] = {
        {"mlx-affine-uint2/v1", "uint2", 2,
         inferref::DataType::kFloat32, inferref::DataType::kFloat32},
        {"mlx-affine-uint3/v1", "uint8", 3,
         inferref::DataType::kFloat16, inferref::DataType::kBFloat16},
        {"mlx-affine-uint4/v1", "uint4", 4,
         inferref::DataType::kBFloat16, inferref::DataType::kFloat16},
        {"mlx-affine-uint5/v1", "uint8", 5,
         inferref::DataType::kFloat32, inferref::DataType::kFloat16},
        {"mlx-affine-uint6/v1", "uint8", 6,
         inferref::DataType::kFloat16, inferref::DataType::kFloat32},
        {"mlx-affine-uint8/v1", "uint8", 8,
         inferref::DataType::kBFloat16, inferref::DataType::kBFloat16},
    };
    const std::int64_t experts = 3;
    const std::int64_t out_features = 2;
    const std::int64_t in_features = 64;
    const std::int64_t group_size = 32;
    const std::int64_t groups_per_row = in_features / group_size;
    const std::int64_t expert_numel = out_features * in_features;
    const std::int64_t total_numel = experts * expert_numel;

    for (const WidthCase &width : cases)
    {
        const std::string label = width.scheme;
        const int max_code = (1 << width.bits) - 1;
        std::vector<int> codes;
        codes.reserve(static_cast<std::size_t>(total_numel));
        for (std::int64_t e = 0; e < experts; ++e)
        {
            for (std::int64_t o = 0; o < out_features; ++o)
            {
                for (std::int64_t i = 0; i < in_features; ++i)
                {
                    codes.push_back(static_cast<int>(
                        (e * 7 + o * 3 + i * 5 + 1) % (max_code + 1)));
                }
            }
        }
        inferref::IRTensor weight;
        if (width.bits == 2)
        {
            weight = MakePacked2(inferref::DataType::kUInt2,
                                 {experts, out_features, in_features}, codes);
        }
        else if (width.bits == 4)
        {
            weight = MakePacked4(inferref::DataType::kUInt4,
                                 {experts, out_features, in_features}, codes);
        }
        else
        {
            weight = MakeUInt8({experts, out_features, in_features}, codes);
        }

        std::vector<float> scale_values;
        std::vector<float> bias_values;
        for (std::int64_t e = 0; e < experts; ++e)
        {
            for (std::int64_t o = 0; o < out_features; ++o)
            {
                for (std::int64_t g = 0; g < groups_per_row; ++g)
                {
                    const std::int64_t flat =
                        (e * out_features + o) * groups_per_row + g;
                    scale_values.push_back(
                        0.25f + 0.125f * static_cast<float>((flat * 3 + 1) % 7));
                    bias_values.push_back(
                        -0.5f + 0.25f * static_cast<float>((flat * 5 + 2) % 5));
                }
            }
        }
        inferref::IRTensor scale = MakeMlxParam(
            width.scale_dtype, {experts, out_features, groups_per_row},
            scale_values);
        inferref::IRTensor bias = MakeMlxParam(
            width.bias_dtype, {experts, out_features, groups_per_row},
            bias_values);

        DescriptorFields fields;
        fields.scheme = width.scheme;
        fields.storage_dtype = width.storage;
        fields.logical_shape = {experts, out_features, in_features};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "2";
        fields.group_size = "32";
        const inferref::QuantizationSpec spec = ParseDescriptorSpec(fields);

        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = scale;
        params[13] = bias;
        std::unordered_map<std::int64_t, inferref::IRTensor> unordered_params(
            params.begin(), params.end());

        const std::vector<float> full =
            inferref::DequantizeQuantizationFloat32(spec, weight, params);
        Check(full.size() == static_cast<std::size_t>(total_numel),
              label + " full dequantization produces E*O*I values");
        for (std::int64_t e = 0; e < experts; ++e)
        {
            const std::string expert_label =
                label + " expert " + std::to_string(e);
            const std::vector<float> expected = SliceRange(
                full, static_cast<std::size_t>(e * expert_numel),
                static_cast<std::size_t>(expert_numel));

            const inferref::IRTensor slice =
                inferref::DequantizeExpertSliceToFloat32(weight, spec, e, params);
            Check(CanonicalFloat32Shape(slice, out_features, in_features),
                  expert_label + " is canonical contiguous [O, I] float32");
            Check(FloatBitsEqual(TensorFloatValues(slice), expected),
                  expert_label + " matches full dequantization slice");

            const inferref::IRTensor unordered_slice =
                inferref::DequantizeExpertSliceToFloat32(
                    weight, spec, e, unordered_params);
            Check(FloatBitsEqual(TensorFloatValues(unordered_slice), expected),
                  expert_label + " unordered_map overload matches");
        }
    }

    // Explicit packed byte-boundary checks: O * I = 64 elements means an
    // expert slice is 16 bytes for uint2 and 32 bytes for uint4.
    auto check_packed_boundary = [&](const char *scheme, const char *storage,
                                     int bits, inferref::DataType packed_dtype,
                                     int code_value) {
        const std::int64_t e_count = 3;
        const std::int64_t o_count = 2;
        const std::int64_t i_count = 32;
        std::vector<int> packed_codes;
        for (std::int64_t e = 0; e < e_count; ++e)
        {
            for (std::int64_t i = 0; i < o_count * i_count; ++i)
                packed_codes.push_back(static_cast<int>(e) * code_value);
        }
        inferref::IRTensor weight = bits == 2
            ? MakePacked2(packed_dtype, {e_count, o_count, i_count}, packed_codes)
            : MakePacked4(packed_dtype, {e_count, o_count, i_count}, packed_codes);
        std::vector<float> scales(static_cast<std::size_t>(e_count * o_count), 1.0f);
        std::vector<float> biases(static_cast<std::size_t>(e_count * o_count), 0.0f);
        DescriptorFields fields;
        fields.scheme = scheme;
        fields.storage_dtype = storage;
        fields.logical_shape = {e_count, o_count, i_count};
        fields.zero_point_value_id = "null";
        fields.bias_value_id = "13";
        fields.granularity = "per_group";
        fields.axis = "2";
        fields.group_size = "32";
        const inferref::QuantizationSpec spec = ParseDescriptorSpec(fields);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = MakeFloat32({e_count, o_count, 1}, scales);
        params[13] = MakeFloat32({e_count, o_count, 1}, biases);
        for (std::int64_t e = 0; e < e_count; ++e)
        {
            const inferref::IRTensor slice =
                inferref::DequantizeExpertSliceToFloat32(weight, spec, e, params);
            std::vector<float> expected(
                static_cast<std::size_t>(o_count * i_count),
                static_cast<float>(e) * static_cast<float>(code_value));
            Check(FloatBitsEqual(TensorFloatValues(slice), expected),
                  std::string(scheme) + " expert " + std::to_string(e) +
                      " starts at the exact packed byte boundary");
        }
    };
    check_packed_boundary("mlx-affine-uint2/v1", "uint2", 2,
                          inferref::DataType::kUInt2, 1);
    check_packed_boundary("mlx-affine-uint4/v1", "uint4", 4,
                          inferref::DataType::kUInt4, 5);
}

void TestMlxExpertSliceMicroscaling()
{
    std::printf("MLX microscaling expert slice dequantization parity\n");
    const std::int64_t experts = 3;
    const std::int64_t out_features = 2;
    const std::int64_t in_features = 64;
    const std::int64_t group_size = 32;
    const std::int64_t groups_per_row = in_features / group_size;
    const std::int64_t expert_numel = out_features * in_features;
    const std::int64_t total_numel = experts * expert_numel;

    auto check_micro = [&](const std::string &label,
                           const inferref::QuantizationSpec &spec,
                           const inferref::IRTensor &weight,
                           const std::map<std::int64_t, inferref::IRTensor> &params) {
        std::unordered_map<std::int64_t, inferref::IRTensor> unordered_params(
            params.begin(), params.end());
        const std::vector<float> full =
            inferref::DequantizeQuantizationFloat32(spec, weight, params);
        Check(full.size() == static_cast<std::size_t>(total_numel),
              label + " full dequantization produces E*O*I values");
        for (std::int64_t e = 0; e < experts; ++e)
        {
            const std::string expert_label = label + " expert " + std::to_string(e);
            const std::vector<float> expected = SliceRange(
                full, static_cast<std::size_t>(e * expert_numel),
                static_cast<std::size_t>(expert_numel));
            const inferref::IRTensor slice =
                inferref::DequantizeExpertSliceToFloat32(weight, spec, e, params);
            Check(CanonicalFloat32Shape(slice, out_features, in_features),
                  expert_label + " is canonical contiguous [O, I] float32");
            Check(FloatBitsEqual(TensorFloatValues(slice), expected),
                  expert_label + " matches full dequantization slice");
            const inferref::IRTensor unordered_slice =
                inferref::DequantizeExpertSliceToFloat32(
                    weight, spec, e, unordered_params);
            Check(FloatBitsEqual(TensorFloatValues(unordered_slice), expected),
                  expert_label + " unordered_map overload matches");
        }
    };

    {
        std::vector<int> codes;
        codes.reserve(static_cast<std::size_t>(total_numel));
        for (std::int64_t e = 0; e < experts; ++e)
            for (std::int64_t o = 0; o < out_features; ++o)
                for (std::int64_t i = 0; i < in_features; ++i)
                    codes.push_back(static_cast<int>((e * 5 + o * 3 + i) % 16));
        const inferref::IRTensor weight = MakePacked4(
            inferref::DataType::kUInt4, {experts, out_features, in_features},
            codes);
        std::vector<int> scale_bits;
        for (std::int64_t e = 0; e < experts; ++e)
            for (std::int64_t o = 0; o < out_features; ++o)
                for (std::int64_t g = 0; g < groups_per_row; ++g)
                    scale_bits.push_back(
                        120 + static_cast<int>((e * 3 + o * 5 + g * 7) % 15));
        const inferref::IRTensor scale = MakeUInt8(
            {experts, out_features, groups_per_row}, scale_bits);
        DescriptorFields fields;
        fields.scheme = "mlx-mxfp4/v1";
        fields.storage_dtype = "uint4";
        fields.logical_shape = {experts, out_features, in_features};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_group";
        fields.axis = "2";
        fields.group_size = "32";
        const inferref::QuantizationSpec spec = ParseDescriptorSpec(fields);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = scale;
        check_micro("mxfp4", spec, weight, params);
    }

    {
        const std::vector<int> finite_codes = {
            0x00, 0x38, 0xB8, 0x30, 0x40, 0x7E, 0xFE,
            0x80, 0x01, 0x08, 0xC0, 0x34, 0x7D, 0xFD};
        std::vector<int> codes;
        codes.reserve(static_cast<std::size_t>(total_numel));
        for (std::int64_t e = 0; e < experts; ++e)
            for (std::int64_t o = 0; o < out_features; ++o)
                for (std::int64_t i = 0; i < in_features; ++i)
                    codes.push_back(finite_codes[static_cast<std::size_t>(
                        (e * 7 + o * 3 + i) % static_cast<std::int64_t>(
                            finite_codes.size()))]);
        const inferref::IRTensor weight = MakeFloat8E4M3(
            {experts, out_features, in_features}, codes);
        std::vector<int> scale_bits;
        for (std::int64_t e = 0; e < experts; ++e)
            for (std::int64_t o = 0; o < out_features; ++o)
                for (std::int64_t g = 0; g < groups_per_row; ++g)
                    scale_bits.push_back(
                        120 + static_cast<int>((e * 5 + o * 7 + g * 3) % 15));
        const inferref::IRTensor scale = MakeUInt8(
            {experts, out_features, groups_per_row}, scale_bits);
        DescriptorFields fields;
        fields.scheme = "mlx-mxfp8/v1";
        fields.storage_dtype = "float8_e4m3fn";
        fields.logical_shape = {experts, out_features, in_features};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_group";
        fields.axis = "2";
        fields.group_size = "32";
        const inferref::QuantizationSpec spec = ParseDescriptorSpec(fields);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = scale;
        check_micro("mxfp8", spec, weight, params);
    }

    {
        const std::int64_t nv_in_features = 32;
        const std::int64_t nv_experts = 3;
        const std::int64_t nv_out_features = 2;
        const std::int64_t nv_groups = nv_in_features / 16;
        const std::int64_t nv_expert_numel = nv_out_features * nv_in_features;
        std::vector<int> codes;
        codes.reserve(static_cast<std::size_t>(nv_experts * nv_expert_numel));
        for (std::int64_t e = 0; e < nv_experts; ++e)
            for (std::int64_t o = 0; o < nv_out_features; ++o)
                for (std::int64_t i = 0; i < nv_in_features; ++i)
                    codes.push_back(static_cast<int>((e * 3 + o * 5 + i) % 16));
        const inferref::IRTensor weight = MakePacked4(
            inferref::DataType::kUInt4,
            {nv_experts, nv_out_features, nv_in_features}, codes);
        const std::vector<int> scale_bits = {
            0x38, 0x40, 0xB8, 0x3C, 0x30, 0x34,
            0x7E, 0xFE, 0x80, 0x01, 0x08, 0xC0};
        const inferref::IRTensor scale = MakeFloat8E4M3(
            {nv_experts, nv_out_features, nv_groups}, scale_bits);
        DescriptorFields fields;
        fields.scheme = "mlx-nvfp4/v1";
        fields.storage_dtype = "uint4";
        fields.logical_shape = {nv_experts, nv_out_features, nv_in_features};
        fields.zero_point_value_id = "null";
        fields.granularity = "per_group";
        fields.axis = "2";
        fields.group_size = "16";
        const inferref::QuantizationSpec spec = ParseDescriptorSpec(fields);
        std::map<std::int64_t, inferref::IRTensor> params;
        params[10] = scale;
        const std::int64_t nv_total = nv_experts * nv_expert_numel;
        auto check_nv = [&](const std::string &label,
                            const inferref::QuantizationSpec &nv_spec,
                            const std::map<std::int64_t, inferref::IRTensor> &nv_params) {
            const std::vector<float> full =
                inferref::DequantizeQuantizationFloat32(nv_spec, weight, nv_params);
            Check(full.size() == static_cast<std::size_t>(nv_total),
                  label + " full dequantization produces E*O*I values");
            for (std::int64_t e = 0; e < nv_experts; ++e)
            {
                const std::vector<float> expected = SliceRange(
                    full, static_cast<std::size_t>(e * nv_expert_numel),
                    static_cast<std::size_t>(nv_expert_numel));
                const inferref::IRTensor slice =
                    inferref::DequantizeExpertSliceToFloat32(
                        weight, nv_spec, e, nv_params);
                Check(CanonicalFloat32Shape(slice, nv_out_features, nv_in_features),
                      label + " expert " + std::to_string(e) +
                          " is canonical contiguous [O, I] float32");
                Check(FloatBitsEqual(TensorFloatValues(slice), expected),
                      label + " expert " + std::to_string(e) +
                          " matches full dequantization slice");
            }
        };
        check_nv("nvfp4 without global_scale", spec, params);

        DescriptorFields global_fields = fields;
        global_fields.global_scale_value_id = "13";
        const inferref::QuantizationSpec global_spec =
            ParseDescriptorSpec(global_fields);
        const float global_values[] = {3.0f, -2.5f, 0.0f};
        for (const float global_value : global_values)
        {
            std::map<std::int64_t, inferref::IRTensor> global_params = params;
            global_params[13] = MakeFloat32({}, {global_value});
            check_nv("nvfp4 global_scale " + std::to_string(global_value),
                     global_spec, global_params);
        }
    }
}

void TestMlxExpertSliceFailClosed()
{
    std::printf("MLX expert slice fail-closed validation\n");
    const std::int64_t experts = 3;
    const std::int64_t out_features = 2;
    const std::int64_t in_features = 64;
    const std::int64_t group_size = 32;
    const std::int64_t groups_per_row = in_features / group_size;

    std::vector<int> codes;
    for (std::int64_t e = 0; e < experts; ++e)
        for (std::int64_t i = 0; i < out_features * in_features; ++i)
            codes.push_back(static_cast<int>((e + i) % 16));
    inferref::IRTensor weight = MakePacked4(
        inferref::DataType::kUInt4, {experts, out_features, in_features},
        codes);
    const std::vector<float> scale_values(
        static_cast<std::size_t>(experts * out_features * groups_per_row), 0.5f);
    const std::vector<float> bias_values(
        static_cast<std::size_t>(experts * out_features * groups_per_row), -0.25f);
    inferref::IRTensor scale = MakeFloat32(
        {experts, out_features, groups_per_row}, scale_values);
    inferref::IRTensor bias = MakeFloat32(
        {experts, out_features, groups_per_row}, bias_values);
    DescriptorFields fields;
    fields.scheme = "mlx-affine-uint4/v1";
    fields.storage_dtype = "uint4";
    fields.logical_shape = {experts, out_features, in_features};
    fields.zero_point_value_id = "null";
    fields.bias_value_id = "13";
    fields.granularity = "per_group";
    fields.axis = "2";
    fields.group_size = "32";
    const inferref::QuantizationSpec spec = ParseDescriptorSpec(fields);
    std::map<std::int64_t, inferref::IRTensor> params;
    params[10] = scale;
    params[13] = bias;

    {
        const inferref::IRTensor ok =
            inferref::DequantizeExpertSliceToFloat32(weight, spec, 0, params);
        Check(CanonicalFloat32Shape(ok, out_features, in_features),
              "baseline expert slice succeeds");
    }

    auto expect_out_of_range = [&](const std::string &what, auto &&fn) {
        bool rejected = false;
        try
        {
            (void)fn();
        }
        catch (const std::out_of_range &)
        {
            rejected = true;
        }
        catch (...)
        {
        }
        Check(rejected, what);
    };
    auto expect_quantization_error = [&](const std::string &what, auto &&fn) {
        bool rejected = false;
        try
        {
            (void)fn();
        }
        catch (const inferref::QuantizationError &)
        {
            rejected = true;
        }
        catch (...)
        {
        }
        Check(rejected, what);
    };

    expect_out_of_range("negative expert_idx throws std::out_of_range", [&] {
        return inferref::DequantizeExpertSliceToFloat32(weight, spec, -1, params);
    });
    expect_out_of_range("expert_idx == E throws std::out_of_range", [&] {
        return inferref::DequantizeExpertSliceToFloat32(
            weight, spec, experts, params);
    });
    expect_out_of_range("expert_idx > E throws std::out_of_range", [&] {
        return inferref::DequantizeExpertSliceToFloat32(
            weight, spec, experts + 1, params);
    });

    {
        inferref::QuantizationSpec rank2 = spec;
        rank2.logical_shape = {out_features, in_features};
        expect_quantization_error("non-3D descriptor is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(weight, rank2, 0, params);
        });
    }
    {
        inferref::QuantizationSpec axis1 = spec;
        axis1.axis = 1;
        expect_quantization_error("axis != 2 is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(weight, axis1, 0, params);
        });
    }
    {
        inferref::QuantizationSpec no_axis = spec;
        no_axis.has_axis = false;
        expect_quantization_error("missing axis is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(weight, no_axis, 0, params);
        });
    }
    {
        inferref::QuantizationSpec not_per_group = spec;
        not_per_group.granularity = "per_axis";
        expect_quantization_error("non-per_group granularity is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, not_per_group, 0, params);
        });
    }
    {
        inferref::QuantizationSpec bad_group = spec;
        bad_group.group_size = 0;
        expect_quantization_error("group_size 0 is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, bad_group, 0, params);
        });
        bad_group.group_size = 16;
        expect_quantization_error("affine group_size 16 is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, bad_group, 0, params);
        });
    }
    {
        inferref::QuantizationSpec not_divisible = spec;
        not_divisible.logical_shape[2] = 33;
        expect_quantization_error("I not divisible by group_size is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, not_divisible, 0, params);
        });
    }
    {
        DescriptorFields non_mlx;
        non_mlx.scheme = "affine-int8/v1";
        non_mlx.storage_dtype = "int8";
        non_mlx.logical_shape = {experts, out_features, in_features};
        non_mlx.zero_point_value_id = "null";
        non_mlx.granularity = "per_tensor";
        non_mlx.axis = "null";
        non_mlx.group_size = "null";
        const inferref::QuantizationSpec non_mlx_spec =
            ParseDescriptorSpec(non_mlx);
        expect_quantization_error("non-MLX scheme is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, non_mlx_spec, 0, params);
        });
    }
    {
        inferref::IRTensor bad_weight = weight;
        bad_weight.shape = {experts, out_features, in_features / 2};
        expect_quantization_error("weight shape mismatch is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                bad_weight, spec, 0, params);
        });
        bad_weight = weight;
        bad_weight.dtype = inferref::DataType::kUInt8;
        expect_quantization_error("weight dtype mismatch is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                bad_weight, spec, 0, params);
        });
        bad_weight = weight;
        bad_weight.data.resize(bad_weight.data.size() - 1);
        expect_quantization_error("truncated packed weight payload is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                bad_weight, spec, 0, params);
        });
    }
    {
        std::map<std::int64_t, inferref::IRTensor> bad_params = params;
        bad_params[10] = MakeFloat32(
            {experts, out_features, groups_per_row - 1}, {});
        expect_quantization_error("wrong scale shape is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, spec, 0, bad_params);
        });
        bad_params = params;
        bad_params[13] = MakeFloat32(
            {experts, out_features, groups_per_row + 1}, {});
        expect_quantization_error("wrong bias shape is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, spec, 0, bad_params);
        });
        bad_params = params;
        bad_params[10] = MakeInt8(
            {experts, out_features, groups_per_row}, {});
        expect_quantization_error("wrong scale dtype is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, spec, 0, bad_params);
        });
        bad_params = params;
        bad_params[13] = MakeFloat8E4M3(
            {experts, out_features, groups_per_row}, {});
        expect_quantization_error("wrong bias dtype is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, spec, 0, bad_params);
        });
        bad_params = params;
        bad_params[10] = scale;
        bad_params[10].data.resize(bad_params[10].data.size() - 1);
        expect_quantization_error("truncated scale payload is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, spec, 0, bad_params);
        });
        bad_params = params;
        bad_params.erase(10);
        expect_quantization_error("missing scale parameter is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                weight, spec, 0, bad_params);
        });
    }
    {
        // Out-of-range code in the active expert is rejected.
        std::vector<int> uint3_codes(
            static_cast<std::size_t>(experts * out_features * in_features), 0);
        uint3_codes[static_cast<std::size_t>(out_features * in_features)] = 8;
        const inferref::IRTensor uint3_weight = MakeUInt8(
            {experts, out_features, in_features}, uint3_codes);
        DescriptorFields uint3_fields;
        uint3_fields.scheme = "mlx-affine-uint3/v1";
        uint3_fields.storage_dtype = "uint8";
        uint3_fields.logical_shape = {experts, out_features, in_features};
        uint3_fields.zero_point_value_id = "null";
        uint3_fields.bias_value_id = "13";
        uint3_fields.granularity = "per_group";
        uint3_fields.axis = "2";
        uint3_fields.group_size = "32";
        const inferref::QuantizationSpec uint3_spec =
            ParseDescriptorSpec(uint3_fields);
        expect_quantization_error("out-of-range active expert code is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                uint3_weight, uint3_spec, 1, params);
        });
    }
    {
        // nvfp4 global_scale scalar validation (and it is never sliced).
        const std::int64_t nv_experts = 2;
        const std::int64_t nv_out = 2;
        const std::int64_t nv_in = 32;
        const std::int64_t nv_groups = nv_in / 16;
        std::vector<int> nv_codes(
            static_cast<std::size_t>(nv_experts * nv_out * nv_in), 1);
        const inferref::IRTensor nv_weight = MakePacked4(
            inferref::DataType::kUInt4, {nv_experts, nv_out, nv_in}, nv_codes);
        const inferref::IRTensor nv_scale = MakeFloat8E4M3(
            {nv_experts, nv_out, nv_groups},
            std::vector<int>(static_cast<std::size_t>(nv_experts * nv_out * nv_groups), 0x38));
        DescriptorFields nv_fields;
        nv_fields.scheme = "mlx-nvfp4/v1";
        nv_fields.storage_dtype = "uint4";
        nv_fields.logical_shape = {nv_experts, nv_out, nv_in};
        nv_fields.zero_point_value_id = "null";
        nv_fields.granularity = "per_group";
        nv_fields.axis = "2";
        nv_fields.group_size = "16";
        nv_fields.global_scale_value_id = "13";
        const inferref::QuantizationSpec nv_spec =
            ParseDescriptorSpec(nv_fields);
        std::map<std::int64_t, inferref::IRTensor> nv_params;
        nv_params[10] = nv_scale;
        nv_params[13] = MakeFloat32({}, {3.0f});
        const inferref::IRTensor nv_ok =
            inferref::DequantizeExpertSliceToFloat32(
                nv_weight, nv_spec, 1, nv_params);
        Check(CanonicalFloat32Shape(nv_ok, nv_out, nv_in),
              "nvfp4 scalar global_scale slice succeeds for expert 1");

        nv_params[13] = MakeFloat32({1}, {3.0f});
        expect_quantization_error("global_scale shape [1] is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                nv_weight, nv_spec, 0, nv_params);
        });
        nv_params[13] = MakeFloat32({2}, {3.0f, 4.0f});
        expect_quantization_error("non-scalar global_scale shape [2] is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                nv_weight, nv_spec, 0, nv_params);
        });
        nv_params[13] = MakeFloat16Bits({}, {0x4200u});
        expect_quantization_error("non-float32 global_scale is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                nv_weight, nv_spec, 0, nv_params);
        });
        nv_params[13] = MakeFloat32({}, {std::numeric_limits<float>::quiet_NaN()});
        expect_quantization_error("non-finite global_scale is rejected", [&] {
            return inferref::DequantizeExpertSliceToFloat32(
                nv_weight, nv_spec, 0, nv_params);
        });
    }
}

} // namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("InferRef testcase 0.4 quantization C++ self-test\n\n");

    const std::string base = "inferref_quantization_selftest_tmp";
    std::filesystem::remove_all(base);
    try
    {
        TestAffineInt8PerTensor(base);
        TestNf4PerBlock(base);
        TestAffineInt4PerAxis(base);
        TestAffineUInt4PerGroup(base);
        TestTwoBitPackedWire(base);
        TestLutQ2PerBlock(base);
        TestLutQ4PerGroup(base);
        TestScaledFp8(base);
        TestWave1FailClosedRules(base);
        TestMlxAffine(base);
        TestMlxAffineFailClosed(base);
        TestMlxMicroscaling(base);
        TestMlxMicroscalingFailClosed(base);
        TestMlxExpertSliceAffine();
        TestMlxExpertSliceMicroscaling();
        TestMlxExpertSliceFailClosed();
        TestFailClosedRules(base);
        TestHoistedGranularityLayouts();
        TestStreamingDequantizationEdgeCases();
        if (argc > 1)
            TestGoldenDirectory(argv[1]);
    }
    catch (const std::exception &error)
    {
        std::printf("  FAIL uncaught exception: %s\n", error.what());
        ++g_failures;
    }
    std::filesystem::remove_all(base);

    std::printf("\n%s\n", g_failures == 0 ? "All checks passed." : "FAILURES PRESENT.");
    return g_failures == 0 ? 0 : 1;
}
