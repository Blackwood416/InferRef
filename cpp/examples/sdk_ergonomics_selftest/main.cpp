// Self-test for C++17 SDK ergonomics, unified inferref::Error hierarchy,
// umbrella header <inferref/inferref.hpp>, custom tolerances, enriched failure
// diagnostics, TypedData<T> type safety, path-contextual errors, and Testcase
// reference output accessors.

#include <inferref/inferref.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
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

template <typename T>
inferref::IRTensor MakeTensor(inferref::DataType dtype,
                              const std::vector<std::int64_t> &shape,
                              const std::vector<T> &values)
{
    inferref::IRTensor tensor;
    tensor.dtype = dtype;
    tensor.shape = shape;
    tensor.stride.resize(shape.size());
    std::int64_t acc = 1;
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        tensor.stride[i] = acc;
        acc *= shape[i];
    }
    tensor.data.resize(values.size() * sizeof(T));
    if (!values.empty())
    {
        std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    }
    return tensor;
}

void WriteTextFile(const std::string &path, const std::string &text)
{
    std::ofstream stream(path, std::ios::binary);
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void WriteRawFile(const std::string &path, const std::vector<std::uint8_t> &bytes)
{
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
}

void TestQuickstartSnippet(const std::filesystem::path &temp_dir)
{
    std::printf("C++17 quickstart snippet and umbrella header\n");
    const std::filesystem::path prev_cwd = std::filesystem::current_path();
    std::filesystem::current_path(temp_dir);

    const inferref::IRTensor original =
        MakeTensor<float>(inferref::DataType::kFloat32, {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    inferref::WriteIRTensor("q_embed.irtensor", original);

    // Exact quickstart snippet from cpp/include/inferref/irtensor.hpp:
    auto t = inferref::ReadIRTensor("q_embed.irtensor");
    std::vector<float> values = t.AsFloat32();

    Check(values.size() == 4 && values[0] == 1.0f && values[3] == 4.0f,
          "quickstart snippet compiles and reads values under C++17");

    std::filesystem::current_path(prev_cwd);
}

void TestTypedDataSafety()
{
    std::printf("IRTensor::TypedData<T> numeric category validation\n");
    const inferref::IRTensor f32 =
        MakeTensor<float>(inferref::DataType::kFloat32, {2}, {1.5f, -2.5f});
    Check(f32.TypedData<float>()[0] == 1.5f, "TypedData<float> on kFloat32 succeeds");

    auto expect_irtensor_error = [](const std::string &what, auto &&fn) {
        bool caught = false;
        try
        {
            (void)fn();
        }
        catch (const inferref::IRTensorError &)
        {
            caught = true;
        }
        Check(caught, what);
    };

    expect_irtensor_error("TypedData<int32_t> on kFloat32 throws IRTensorError",
                          [&] { return f32.TypedData<std::int32_t>(); });
    expect_irtensor_error("TypedData<uint32_t> on kFloat32 throws IRTensorError",
                          [&] { return f32.TypedData<std::uint32_t>(); });

    const inferref::IRTensor i32 =
        MakeTensor<std::int32_t>(inferref::DataType::kInt32, {2}, {-7, 42});
    Check(i32.TypedData<std::int32_t>()[1] == 42, "TypedData<int32_t> on kInt32 succeeds");
    expect_irtensor_error("TypedData<float> on kInt32 throws IRTensorError",
                          [&] { return i32.TypedData<float>(); });
    expect_irtensor_error("TypedData<uint32_t> on kInt32 throws IRTensorError",
                          [&] { return i32.TypedData<std::uint32_t>(); });

    const inferref::IRTensor u32 =
        MakeTensor<std::uint32_t>(inferref::DataType::kUInt32, {1}, {99u});
    Check(u32.TypedData<std::uint32_t>()[0] == 99u, "TypedData<uint32_t> on kUInt32 succeeds");
    expect_irtensor_error("TypedData<int32_t> on kUInt32 throws IRTensorError",
                          [&] { return u32.TypedData<std::int32_t>(); });

    const inferref::IRTensor f64 =
        MakeTensor<double>(inferref::DataType::kFloat64, {1}, {3.25});
    Check(f64.TypedData<double>()[0] == 3.25, "TypedData<double> on kFloat64 succeeds");
    expect_irtensor_error("TypedData<int64_t> on kFloat64 throws IRTensorError",
                          [&] { return f64.TypedData<std::int64_t>(); });

    const inferref::IRTensor f16 =
        MakeTensor<std::uint16_t>(inferref::DataType::kFloat16, {1}, {0x3C00u});
    Check(f16.TypedData<std::uint16_t>()[0] == 0x3C00u,
          "TypedData<uint16_t> raw bits on kFloat16 succeeds");
    expect_irtensor_error("TypedData<int16_t> on kFloat16 throws IRTensorError",
                          [&] { return f16.TypedData<std::int16_t>(); });

    const inferref::IRTensor c64 = MakeTensor<std::complex<float>>(
        inferref::DataType::kComplex64, {1}, {{1.0f, -2.0f}});
    Check(c64.TypedData<std::complex<float>>()[0].real() == 1.0f,
          "TypedData<std::complex<float>> on kComplex64 succeeds");
    expect_irtensor_error("TypedData<double> on kComplex64 throws IRTensorError",
                          [&] { return c64.TypedData<double>(); });
    expect_irtensor_error("TypedData<int64_t> on kComplex64 throws IRTensorError",
                          [&] { return c64.TypedData<std::int64_t>(); });
}

void TestCompareAndTolerances()
{
    std::printf("CompareTensors custom tolerance, complex tolerances, and diagnostics\n");

    const inferref::Tolerance c64_tol =
        inferref::Tolerance::ForDataType(inferref::DataType::kComplex64);
    Check(c64_tol.atol == 1e-5 && c64_tol.rtol == 1e-5,
          "Tolerance::ForDataType(kComplex64) == {1e-5, 1e-5}");

    const inferref::Tolerance c128_tol =
        inferref::Tolerance::ForDataType(inferref::DataType::kComplex128);
    Check(c128_tol.atol == 1e-9 && c128_tol.rtol == 1e-9,
          "Tolerance::ForDataType(kComplex128) == {1e-9, 1e-9}");

    const inferref::IRTensor ref =
        MakeTensor<float>(inferref::DataType::kFloat32, {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    const inferref::IRTensor act_near =
        MakeTensor<float>(inferref::DataType::kFloat32, {2, 2}, {1.0f, 2.0f, 3.005f, 4.0f});

    // Fails under default float32 tolerance (1e-5), passes under custom tolerance (1e-2).
    const inferref::ComparisonResult default_res = inferref::CompareTensors(ref, act_near);
    Check(!default_res.passed, "default tolerance rejects 5e-3 float32 diff");
    Check(default_res.message.find("float32") != std::string::npos,
          "value mismatch message includes dtype");
    Check(default_res.message.find("[2, 2]") != std::string::npos,
          "value mismatch message includes shape");
    Check(default_res.message.find("1/4") != std::string::npos,
          "value mismatch message includes mismatch count");
    Check(default_res.message.find("max_abs_error=") != std::string::npos,
          "value mismatch message includes max_abs_error");
    Check(default_res.message.find("[1, 0]") != std::string::npos,
          "value mismatch message includes first mismatch index");
    Check(default_res.message.find("expected=3") != std::string::npos &&
              default_res.message.find("actual=3.005") != std::string::npos,
          "value mismatch message includes expected and actual values");

    const inferref::ComparisonResult custom_res =
        inferref::CompareTensors(ref, act_near, inferref::Tolerance{1e-2, 1e-2});
    Check(custom_res.passed, "custom Tolerance{1e-2, 1e-2} accepts 5e-3 diff");

    // Layout-only difference with custom tolerance.
    inferref::IRTensor strided = act_near;
    strided.stride = {4, 1};
    Check(inferref::CompareTensors(ref, strided, inferref::Tolerance{1e-2, 1e-2}).passed,
          "custom Tolerance passes layout-only diff when strict_layout=false");
    Check(!inferref::CompareTensors(ref, strided, inferref::Tolerance{1e-2, 1e-2}, true).passed,
          "custom Tolerance fails layout-only diff when strict_layout=true");

    // Shape and dtype mismatch diagnostics.
    const inferref::IRTensor wrong_shape =
        MakeTensor<float>(inferref::DataType::kFloat32, {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    const inferref::ComparisonResult shape_res = inferref::CompareTensors(ref, wrong_shape);
    Check(!shape_res.passed, "shape mismatch fails");
    Check(shape_res.message.find("float32") != std::string::npos &&
              shape_res.message.find("[2, 2]") != std::string::npos &&
              shape_res.message.find("[4]") != std::string::npos,
          "shape mismatch message includes expected/actual dtype and shape");

    const inferref::IRTensor wrong_dtype =
        MakeTensor<std::int32_t>(inferref::DataType::kInt32, {2, 2}, {1, 2, 3, 4});
    const inferref::ComparisonResult dtype_res = inferref::CompareTensors(ref, wrong_dtype);
    Check(!dtype_res.passed, "dtype mismatch fails");
    Check(dtype_res.message.find("float32") != std::string::npos &&
              dtype_res.message.find("int32") != std::string::npos,
          "dtype mismatch message includes expected and actual dtype");

    // Vector ComputeMetrics throws IRTensorError on size mismatch.
    bool compute_threw = false;
    try
    {
        (void)inferref::ComputeMetrics({1.0f, 2.0f}, {1.0f}, {2}, inferref::Tolerance{});
    }
    catch (const inferref::IRTensorError &)
    {
        compute_threw = true;
    }
    Check(compute_threw, "vector ComputeMetrics throws IRTensorError on size mismatch");
}

void TestUnifiedErrorHierarchy(const std::filesystem::path &temp_dir)
{
    std::printf("unified inferref::Error hierarchy and backward compatibility\n");

    auto check_caught_as_error = [](const std::string &what, auto &&fn) {
        bool caught_error = false;
        bool caught_runtime = false;
        try
        {
            fn();
        }
        catch (const inferref::Error &)
        {
            caught_error = true;
        }
        try
        {
            fn();
        }
        catch (const std::runtime_error &)
        {
            caught_runtime = true;
        }
        Check(caught_error && caught_runtime, what);
    };

    check_caught_as_error("IRTensorError caught as inferref::Error and std::runtime_error", [] {
        (void)inferref::PayloadSize(inferref::DataType::kInvalid, 4);
    });

    bool payload_is_irtensor_error = false;
    try
    {
        (void)inferref::PayloadSize(inferref::DataType::kFloat32,
                                    std::numeric_limits<std::uint64_t>::max());
    }
    catch (const inferref::IRTensorError &)
    {
        payload_is_irtensor_error = true;
    }
    Check(payload_is_irtensor_error, "PayloadSize overflow throws IRTensorError");

    check_caught_as_error("json::ParseError caught as inferref::Error and std::runtime_error", [] {
        (void)inferref::json::Parse("{not valid json");
    });

    check_caught_as_error("QuantizationError caught as inferref::Error and std::runtime_error", [] {
        (void)inferref::ParseQuantizationSpec(inferref::json::Parse("123"));
    });

    check_caught_as_error("TestcaseError caught as inferref::Error and std::runtime_error", [&] {
        (void)inferref::Testcase::Load((temp_dir / "nonexistent_testcase").string());
    });

    check_caught_as_error("BatchManifestError caught as inferref::Error and std::runtime_error", [&] {
        (void)inferref::LoadBatchManifest((temp_dir / "nonexistent_batch.json").string());
    });
}

void TestReadIRTensorPathContext(const std::filesystem::path &temp_dir)
{
    std::printf("ReadIRTensor includes file path in header validation errors\n");

    const std::string short_path = (temp_dir / "too_short.irtensor").string();
    WriteRawFile(short_path, {'I', 'R', 'T', 'N'});
    bool short_has_path = false;
    try
    {
        (void)inferref::ReadIRTensor(short_path);
    }
    catch (const inferref::IRTensorError &err)
    {
        short_has_path = std::string(err.what()).find(short_path) != std::string::npos;
    }
    Check(short_has_path, "too-short file error includes file path");

    const std::string bad_magic_path = (temp_dir / "bad_magic.irtensor").string();
    WriteRawFile(bad_magic_path, std::vector<std::uint8_t>(64, 0x41u));
    bool magic_has_path = false;
    try
    {
        (void)inferref::ReadIRTensor(bad_magic_path);
    }
    catch (const inferref::IRTensorError &err)
    {
        magic_has_path = std::string(err.what()).find(bad_magic_path) != std::string::npos &&
                         std::string(err.what()).find("bad magic") != std::string::npos;
    }
    Check(magic_has_path, "bad-magic header error includes file path");
}

void TestQuantizationShapeMessage()
{
    std::printf("DequantizeQuantizationFloat32 expected vs actual shape diagnostic\n");
    inferref::QuantizationSpec spec;
    spec.format = inferref::kQuantizationFormat;
    spec.format_version = inferref::kQuantizationFormatVersion;
    spec.scheme = "affine-int8/v1";
    spec.storage_dtype = "int8";
    spec.logical_shape = {2, 4};
    spec.scale_value_id = 1;
    spec.granularity = "per_tensor";
    spec.compute_dtype = "float32";
    spec.rounding = "nearest_even";
    spec.saturation = "clamp";

    const inferref::IRTensor wrong_codes =
        MakeTensor<std::int8_t>(inferref::DataType::kInt8, {3, 5}, std::vector<std::int8_t>(15, 0));
    std::map<std::int64_t, inferref::IRTensor> params;

    bool message_ok = false;
    try
    {
        (void)inferref::DequantizeQuantizationFloat32(spec, wrong_codes, params);
    }
    catch (const inferref::QuantizationError &err)
    {
        const std::string msg = err.what();
        const std::size_t expected_pos = msg.find("[2, 4]");
        const std::size_t actual_pos = msg.find("[3, 5]");
        message_ok = expected_pos != std::string::npos &&
                     actual_pos != std::string::npos &&
                     expected_pos < actual_pos;
    }
    Check(message_ok,
          "DequantizeQuantizationFloat32 prints spec.logical_shape [2, 4] as expected and codes [3, 5] as actual");
}

void TestTestcaseOutputPayloads(const std::filesystem::path &temp_dir)
{
    std::printf("Testcase::OutputPayloads and reference output loaders\n");
    const std::filesystem::path tc_dir = temp_dir / "tc_with_ref";
    std::filesystem::create_directories(tc_dir / "inputs");
    std::filesystem::create_directories(tc_dir / "reference");

    inferref::WriteIRTensor(
        (tc_dir / "inputs" / "x.irtensor").string(),
        MakeTensor<float>(inferref::DataType::kFloat32, {2}, {1.0f, 2.0f}));
    inferref::WriteIRTensor(
        (tc_dir / "reference" / "y.irtensor").string(),
        MakeTensor<float>(inferref::DataType::kFloat32, {2}, {10.0f, 20.0f}));

    WriteTextFile((tc_dir / "testcase.json").string(),
                  "{\n"
                  "  \"format\": \"inferref-testcase\",\n"
                  "  \"format_version\": \"0.2\",\n"
                  "  \"name\": \"ref-outputs-test\",\n"
                  "  \"inputs\": [{\"name\": \"x\", \"payload\": \"inputs/x.irtensor\"}],\n"
                  "  \"outputs\": [\n"
                  "    {\"name\": \"y\", \"payload\": \"reference/y.irtensor\"},\n"
                  "    {\"name\": \"z\"}\n"
                  "  ]\n"
                  "}\n");

    const inferref::Testcase tc = inferref::Testcase::Load(tc_dir.string());
    const auto &payloads = tc.OutputPayloads();
    Check(payloads.size() == 1 && payloads.at("y") == "reference/y.irtensor",
          "OutputPayloads returns parsed output payload map");

    const inferref::IRTensor ref_y = tc.ReferenceOutput("y");
    const std::vector<float> ref_vals = ref_y.AsFloat32();
    Check(ref_vals.size() == 2 && ref_vals[0] == 10.0f && ref_vals[1] == 20.0f,
          "ReferenceOutput(\"y\") loads reference tensor");

    const auto all_refs = tc.ReferenceOutputs();
    Check(all_refs.size() == 1 && all_refs.count("y") == 1 && all_refs.count("z") == 0,
          "ReferenceOutputs loads all outputs with declared payloads");

    bool missing_payload_rejected = false;
    try
    {
        (void)tc.ReferenceOutput("z");
    }
    catch (const inferref::TestcaseError &)
    {
        missing_payload_rejected = true;
    }
    Check(missing_payload_rejected, "ReferenceOutput on output without payload throws TestcaseError");

    // Verify ValidateIndexedUpdate remains backward compatible.
    Check(inferref::ValidateIndexedUpdate(0.0, 4, 2).empty(),
          "ValidateIndexedUpdate returns empty string on valid update");
    Check(!inferref::ValidateIndexedUpdate(-1.0, 4, 2).empty(),
          "ValidateIndexedUpdate returns diagnostic string on invalid update");
}

} // namespace

int main()
{
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / "inferref_sdk_ergonomics_selftest";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    TestQuickstartSnippet(temp_dir);
    TestTypedDataSafety();
    TestCompareAndTolerances();
    TestUnifiedErrorHierarchy(temp_dir);
    TestReadIRTensorPathContext(temp_dir);
    TestQuantizationShapeMessage();
    TestTestcaseOutputPayloads(temp_dir);

    std::filesystem::remove_all(temp_dir);

    if (g_failures != 0)
    {
        std::printf("\n%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nAll SDK ergonomics checks passed.\n");
    return 0;
}
