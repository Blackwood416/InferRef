# InferRef C++17 SDK

Header-only, zero-dependency C++17 SDK for reading and writing `.irtensor` files,
loading standalone InferRef testcases (including format `0.4` explicit quantization),
running numerical comparisons, and integrating native inference engines without
Python or PyTorch.

## Requirements

- A C++17 compiler (GCC, Clang, MSVC, or IntelLLVM)
- CMake >= 3.16 (optional — you can also copy `include/inferref/` directly into your project)

## Headers

Include the umbrella header `<inferref/inferref.hpp>` to access the full SDK, or
include individual headers as needed:

| Header | Purpose |
| --- | --- |
| `inferref/inferref.hpp` | Umbrella header including all public SDK headers |
| `inferref/irtensor.hpp` | `.irtensor` binary reader/writer, `IRTensor`, `DataType`, FP16/BF16/FP8/packed helpers, `inferref::Error`, `IRTensorError` |
| `inferref/compare.hpp` | SPEC §27 numerical metrics, SPEC §29 layout diff, `Tolerance`, `CompareTensors`, `ComputeMetrics` |
| `inferref/testcase.hpp` | High-level `Testcase::Load`, input/reference-output loaders, output writers, `TestcaseError` |
| `inferref/quantization.hpp` | Format `0.4` `QuantizationSpec`, reference float32 dequantizer, sparse MoE expert-slice dequantizer, `QuantizationError` |
| `inferref/bridge.hpp` | Generic single-testcase and batch runtime bridge (`RunBridge`, `RunBridgeBatch`, `BatchManifestError`) |
| `inferref/json.hpp` | Minimal dependency-free JSON parser (`json::Parse`, `json::Value`, `json::ParseError`) |
| `inferref/kv_contract.hpp` | Bounds validation for `kv-cache/indexed-update/v1` (`ValidateIndexedUpdate`) |

## Build and Test

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DINFERREF_CPP_WERROR=ON
cmake --build cpp/build --config Release
ctest --test-dir cpp/build --output-on-failure -C Release
```

## Install and Consume via CMake

### Option 1: Install and `find_package`

```bash
cmake --install cpp/build --prefix /path/to/install
```

In your project's `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_engine LANGUAGES CXX)

find_package(inferref_cpp CONFIG REQUIRED)

add_executable(my_engine main.cpp)
target_link_libraries(my_engine PRIVATE inferref::headers)
```

Configure with `-DCMAKE_PREFIX_PATH=/path/to/install`.

### Option 2: `add_subdirectory`

```cmake
add_subdirectory(path/to/InferRef/cpp inferref_cpp)
target_link_libraries(my_engine PRIVATE inferref::headers)
```

### Option 3: Copy headers directly

Copy `cpp/include/inferref/` into your include path and compile with `-std=c++17`.

## Quickstart (C++17)

### Read an `.irtensor` file

```cpp
#include <inferref/inferref.hpp>
#include <iostream>
#include <vector>

int main()
{
    try
    {
        auto t = inferref::ReadIRTensor("q_embed.irtensor");
        std::vector<float> values = t.AsFloat32();
        std::cout << "Loaded " << values.size() << " elements, shape "
                  << t.ShapeString() << "\n";
    }
    catch (const inferref::Error &err)
    {
        std::cerr << "InferRef error: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
```

### Load a Testcase and Verify Engine Outputs

```cpp
#include <inferref/inferref.hpp>
#include <iostream>

void VerifyCase(const std::string &testcase_dir)
{
    auto testcase = inferref::Testcase::Load(testcase_dir);
    auto inputs = testcase.Inputs();
    auto expected = testcase.ReferenceOutputs();

    // Run your native engine on `inputs` to produce `actual` outputs...
    const inferref::IRTensor &ref_y = expected.at("y");
    const inferref::IRTensor &act_y = inputs.at("x"); // replace with engine output

    // Default per-dtype tolerance:
    auto result = inferref::CompareTensors(ref_y, act_y);

    // Or specify a custom Tolerance:
    inferref::Tolerance custom_tol{/*atol=*/1e-3, /*rtol=*/1e-3};
    auto custom_result = inferref::CompareTensors(ref_y, act_y, custom_tol);

    if (!custom_result.passed)
    {
        std::cerr << "Comparison failed: " << custom_result.message << "\n";
    }
}
```

## Error Handling

All SDK exceptions derive from `inferref::Error` (which derives from `std::runtime_error`):

- `inferref::IRTensorError` — `.irtensor` I/O, header/payload validation, `PayloadSize`, `TypedData<T>()`, and `ComputeMetrics` vector size mismatch
- `inferref::QuantizationError` — quantization descriptor parsing, dequantization, and expert-slice bounds/validation
- `inferref::TestcaseError` — testcase manifest parsing, missing roles, unsafe paths, and output writing
- `inferref::BatchManifestError` — batch manifest parsing and validation
- `inferref::json::ParseError` — JSON syntax and type extraction errors

Callers can catch `const inferref::Error &` uniformly or catch any specific subclass (or `std::runtime_error`).
