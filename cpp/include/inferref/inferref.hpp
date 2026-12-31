// Umbrella header for the InferRef header-only C++17 SDK.
//
// Including <inferref/inferref.hpp> brings in all public InferRef headers:
// tensor I/O, JSON parsing, numerical comparison, KV-cache contract validation,
// explicit quantization descriptors and dequantization, testcase loading, and
// the generic runtime bridge.
//
// Zero external dependencies; requires only C++17.

#ifndef INFERREF_INFERREF_HPP
#define INFERREF_INFERREF_HPP

#include <inferref/irtensor.hpp>
#include <inferref/json.hpp>
#include <inferref/compare.hpp>
#include <inferref/kv_contract.hpp>
#include <inferref/quantization.hpp>
#include <inferref/testcase.hpp>
#include <inferref/bridge.hpp>

#endif // INFERREF_INFERREF_HPP
