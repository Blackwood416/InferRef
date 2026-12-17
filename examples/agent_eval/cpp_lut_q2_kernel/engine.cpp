// Header-only C++ engine harness for the InferRef LUT-Q2 kernel benchmark.
//
// The engine loads a standalone testcase that declares a ``lut-q2/v1``
// quantized input named ``codes`` with block scales and a four-entry codebook,
// dequantizes the packed uint2 codes to float32, and writes the ``weight``
// output through the InferRef testcase helper.

#include <inferref/irtensor.hpp>
#include <inferref/testcase.hpp>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

std::int64_t RequireGroupSize(const inferref::QuantizationSpec &spec)
{
    if (!spec.has_group_size || spec.group_size < 1)
    {
        throw std::runtime_error("LUT-Q2 quantization requires group_size >= 1");
    }
    return spec.group_size;
}

std::vector<float> DequantizeLutQ2(
    const inferref::IRTensor &codes,
    const inferref::IRTensor &scale,
    const inferref::IRTensor &codebook,
    std::int64_t group_size)
{
    if (codes.dtype != inferref::DataType::kUInt2 || codes.Rank() != 2)
    {
        throw std::runtime_error("LUT-Q2 codes must be a rank-2 uint2 tensor");
    }
    if (scale.dtype != inferref::DataType::kFloat32)
    {
        throw std::runtime_error("LUT-Q2 block scales must be float32");
    }
    if (codebook.dtype != inferref::DataType::kFloat32 || codebook.Numel() != 4)
    {
        throw std::runtime_error("LUT-Q2 codebook must be float32[4]");
    }
    const std::int64_t rows = codes.shape[0];
    const std::int64_t columns = codes.shape[1];
    const std::int64_t count = rows * columns;
    const std::int64_t blocks = (count + group_size - 1) / group_size;
    if (scale.Numel() != blocks)
    {
        throw std::runtime_error(
            "LUT-Q2 block scale count does not match flattened blocks");
    }
    const std::vector<float> decoded = codes.AsFloat32();
    const std::vector<float> scale_values = scale.AsFloat32();
    const std::vector<float> book = codebook.AsFloat32();
    const std::int64_t blocks_per_row = columns / group_size;
    std::vector<float> output(static_cast<std::size_t>(count));
    for (std::int64_t row = 0; row < rows; ++row)
    {
        for (std::int64_t column = 0; column < columns; ++column)
        {
            const std::int64_t flat = row * columns + column;
            const std::int64_t code =
                static_cast<std::int64_t>(decoded[static_cast<std::size_t>(flat)]);
            if (code < 0 || code > 3)
            {
                throw std::runtime_error("LUT-Q2 code outside [0, 3]");
            }
            const std::int64_t block = row * blocks_per_row + column / group_size;
            if (block < 0 || block >= scale.Numel())
            {
                throw std::runtime_error("LUT-Q2 block index out of range");
            }
            output[static_cast<std::size_t>(flat)] =
                book[static_cast<std::size_t>(code)] *
                scale_values[static_cast<std::size_t>(block)];
        }
    }
    return output;
}

inferref::IRTensor MakeFloat32Tensor(
    const std::vector<float> &values,
    const std::vector<std::int64_t> &shape)
{
    inferref::IRTensor tensor;
    tensor.dtype = inferref::DataType::kFloat32;
    tensor.shape = shape;
    tensor.stride.resize(shape.size());
    std::int64_t running = 1;
    for (std::size_t index = shape.size(); index-- > 0;)
    {
        tensor.stride[index] = running;
        running *= shape[index];
    }
    tensor.storage_offset = 0;
    tensor.flags = inferref::kFlagCanonicalContiguous;
    tensor.data.resize(values.size() * sizeof(float));
    if (!values.empty())
    {
        std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    }
    return tensor;
}

} // namespace

int main(int argc, char **argv)
{
    std::string testcase_dir;
    std::string output_dir;
    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--testcase" && index + 1 < argc)
        {
            testcase_dir = argv[++index];
        }
        else if (argument == "--output" && index + 1 < argc)
        {
            output_dir = argv[++index];
        }
        else
        {
            std::cerr << "lut_q2_engine: unknown argument " << argument << "\n";
            return 2;
        }
    }
    if (testcase_dir.empty() || output_dir.empty())
    {
        std::cerr << "usage: lut_q2_engine --testcase DIR --output DIR\n";
        return 2;
    }
    try
    {
        inferref::Testcase testcase = inferref::Testcase::Load(testcase_dir);
        if (!testcase.HasInputQuantization("codes"))
        {
            throw std::runtime_error(
                "testcase input 'codes' must declare lut-q2/v1 quantization");
        }
        const inferref::QuantizationSpec &spec =
            testcase.InputQuantization("codes");
        if (spec.scheme != "lut-q2/v1")
        {
            throw std::runtime_error("unsupported quantization scheme: " +
                                     spec.scheme);
        }
        const std::int64_t group_size = RequireGroupSize(spec);
        const inferref::IRTensor codes = testcase.Input("codes");
        const inferref::IRTensor scale =
            testcase.QuantizationParameter(spec.scale_value_id);
        const inferref::IRTensor codebook =
            testcase.QuantizationParameter(spec.codebook_value_id);
        const std::vector<float> values =
            DequantizeLutQ2(codes, scale, codebook, group_size);
        testcase.SetOutputDir(output_dir);
        testcase.WriteOutput(
            "weight", MakeFloat32Tensor(values, codes.shape));
        testcase.Finish();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "lut_q2_engine: " << error.what() << "\n";
        return 1;
    }
}
