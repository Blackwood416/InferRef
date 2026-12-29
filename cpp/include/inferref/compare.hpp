// InferRef numerical comparison — header-only, dependency-free.
//
// Implements the metrics of SPEC §27 and the layout distinction of SPEC §29,
// so an engine's own test harness can produce the same verdict as
// `inferref compare` without shelling out to Python.

#ifndef INFERREF_COMPARE_HPP
#define INFERREF_COMPARE_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "inferref/irtensor.hpp"

namespace inferref
{

// Per-dtype tolerances, matching inferref/compare/tolerance.py.
struct Tolerance
{
    double atol = 1e-5;
    double rtol = 1e-5;

    static Tolerance ForDataType(DataType dtype)
    {
        switch (dtype)
        {
        case DataType::kFloat64: return {1e-9, 1e-9};
        case DataType::kFloat32: return {1e-5, 1e-5};
        case DataType::kFloat16: return {2e-3, 2e-3};
        case DataType::kBFloat16: return {1.6e-2, 1.6e-2};
        case DataType::kComplex64: return {1e-5, 1e-5};
        case DataType::kComplex128: return {1e-9, 1e-9};
        // Native FP8 is exact by default; no implicit quantization-error budget.
        case DataType::kFloat8E4M3FN:
        case DataType::kFloat8E5M2:
        default: return {0.0, 0.0}; // integral types must match exactly
        }
    }
};

// SPEC §29: shape / stride / storage-offset / value mismatches stay distinct.
struct LayoutDiff
{
    bool dtype_mismatch = false;
    bool shape_mismatch = false;
    bool stride_mismatch = false;
    bool storage_offset_mismatch = false;

    bool Comparable() const { return !dtype_mismatch && !shape_mismatch; }
    bool AnyMismatch() const
    {
        return dtype_mismatch || shape_mismatch || stride_mismatch ||
               storage_offset_mismatch;
    }
};

// SPEC §27 metrics.
struct Metrics
{
    bool exact_match = false;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    double mean_abs_error = 0.0;
    double rmse = 0.0;
    double cosine_similarity = 1.0;
    std::int64_t nan_count = 0;
    std::int64_t inf_count = 0;
    std::int64_t mismatch_count = 0;
    std::int64_t element_count = 0;

    bool has_first_mismatch = false;
    std::int64_t first_mismatch_flat_index = -1;
    std::vector<std::int64_t> first_mismatch_index;
    double first_mismatch_reference = 0.0;
    double first_mismatch_actual = 0.0;
};

// Combined layout diff, numerical metrics, pass/fail verdict, and diagnostic text.
struct ComparisonResult
{
    LayoutDiff layout;
    Metrics metrics;
    bool passed = false;
    std::string message;
};

// Compare metadata (dtype, shape, stride, storage_offset) of two tensors.
inline LayoutDiff DiffLayout(const IRTensor &reference, const IRTensor &actual)
{
    LayoutDiff diff;
    diff.dtype_mismatch = reference.dtype != actual.dtype;
    diff.shape_mismatch = reference.shape != actual.shape;
    diff.stride_mismatch = reference.stride != actual.stride;
    diff.storage_offset_mismatch = reference.storage_offset != actual.storage_offset;
    return diff;
}

// Unravel a flat index into multi-dimensional coordinates (row-major).
inline std::vector<std::int64_t> UnravelIndex(std::int64_t flat,
                                              const std::vector<std::int64_t> &shape)
{
    std::vector<std::int64_t> index(shape.size(), 0);
    for (std::size_t i = shape.size(); i-- > 0;)
    {
        if (shape[i] == 0)
        {
            continue;
        }
        index[i] = flat % shape[i];
        flat /= shape[i];
    }
    return index;
}

namespace detail
{

class MetricAccumulator
{
public:
    MetricAccumulator(std::size_t count, const Tolerance &tolerance)
        : tolerance_(tolerance)
    {
        metrics_.element_count = static_cast<std::int64_t>(count);
    }

    inline void Add(std::size_t index, float ref_value, float act_value)
    {
        const double r = static_cast<double>(ref_value);
        const double a = static_cast<double>(act_value);

        if (std::isnan(a))
        {
            ++metrics_.nan_count;
        }
        if (std::isinf(a))
        {
            ++metrics_.inf_count;
        }

        const bool finite = std::isfinite(r) && std::isfinite(a);
        bool within = false;
        if (finite)
        {
            const double diff = std::fabs(a - r);
            within = diff <= tolerance_.atol + tolerance_.rtol * std::fabs(r);

            metrics_.max_abs_error = std::max(metrics_.max_abs_error, diff);
            if (std::fabs(r) > 0.0)
            {
                metrics_.max_rel_error = std::max(metrics_.max_rel_error, diff / std::fabs(r));
            }
            sum_abs_ += diff;
            sum_sq_ += diff * diff;
            dot_ += r * a;
            norm_ref_ += r * r;
            norm_act_ += a * a;
            ++finite_count_;
            if (r != a)
            {
                all_equal_ = false;
            }
        }
        else
        {
            // Non-finite entries agree only if they are the same kind.
            within = (std::isnan(r) && std::isnan(a)) ||
                     (std::isinf(r) && std::isinf(a) && std::signbit(r) == std::signbit(a));
            if (!within)
            {
                all_equal_ = false;
            }
        }

        if (!within)
        {
            ++metrics_.mismatch_count;
            if (!metrics_.has_first_mismatch)
            {
                metrics_.has_first_mismatch = true;
                metrics_.first_mismatch_flat_index = static_cast<std::int64_t>(index);
                metrics_.first_mismatch_reference = r;
                metrics_.first_mismatch_actual = a;
            }
        }
    }

    Metrics Finalize(const std::vector<std::int64_t> &shape)
    {
        if (metrics_.element_count == 0)
        {
            metrics_.exact_match = true;
            return metrics_;
        }
        if (metrics_.has_first_mismatch)
        {
            metrics_.first_mismatch_index =
                UnravelIndex(metrics_.first_mismatch_flat_index, shape);
        }
        metrics_.exact_match = all_equal_;
        if (finite_count_ > 0)
        {
            metrics_.mean_abs_error = sum_abs_ / static_cast<double>(finite_count_);
            metrics_.rmse = std::sqrt(sum_sq_ / static_cast<double>(finite_count_));
        }
        if (norm_ref_ > 0.0 && norm_act_ > 0.0)
        {
            metrics_.cosine_similarity = dot_ / (std::sqrt(norm_ref_) * std::sqrt(norm_act_));
            metrics_.cosine_similarity =
                std::max(-1.0, std::min(1.0, metrics_.cosine_similarity));
        }
        else if (norm_ref_ == 0.0 && norm_act_ == 0.0)
        {
            metrics_.cosine_similarity = 1.0;
        }
        else
        {
            metrics_.cosine_similarity = 0.0;
        }
        return metrics_;
    }

private:
    Tolerance tolerance_;
    Metrics metrics_;
    double sum_abs_ = 0.0;
    double sum_sq_ = 0.0;
    double dot_ = 0.0;
    double norm_ref_ = 0.0;
    double norm_act_ = 0.0;
    std::int64_t finite_count_ = 0;
    bool all_equal_ = true;
};

template <typename T>
inline Metrics ComputeMetricsTyped(const std::byte *ref_bytes,
                                   const std::byte *act_bytes,
                                   std::size_t count,
                                   const std::vector<std::int64_t> &shape,
                                   const Tolerance &tolerance)
{
    const auto *ref = reinterpret_cast<const T *>(ref_bytes);
    const auto *act = reinterpret_cast<const T *>(act_bytes);
    MetricAccumulator acc(count, tolerance);
    for (std::size_t i = 0; i < count; ++i)
    {
        acc.Add(i, static_cast<float>(ref[i]), static_cast<float>(act[i]));
    }
    return acc.Finalize(shape);
}

inline Metrics ComputeMetricsPacked4(const std::uint8_t *ref,
                                     const std::uint8_t *act,
                                     std::size_t count,
                                     const std::array<float, 16> &lut,
                                     const std::vector<std::int64_t> &shape,
                                     const Tolerance &tolerance)
{
    MetricAccumulator acc(count, tolerance);
    const std::size_t full_bytes = count >> 1;
    for (std::size_t b = 0; b < full_bytes; ++b)
    {
        const std::uint8_t rb = ref[b];
        const std::uint8_t ab = act[b];
        const std::size_t base = b << 1;
        acc.Add(base, lut[rb & 0x0Fu], lut[ab & 0x0Fu]);
        acc.Add(base + 1, lut[rb >> 4], lut[ab >> 4]);
    }
    if ((count & 1u) != 0)
    {
        acc.Add(count - 1, lut[ref[full_bytes] & 0x0Fu], lut[act[full_bytes] & 0x0Fu]);
    }
    return acc.Finalize(shape);
}

inline Metrics ComputeMetricsPacked2(const std::uint8_t *ref,
                                     const std::uint8_t *act,
                                     std::size_t count,
                                     const std::array<float, 4> &lut,
                                     const std::vector<std::int64_t> &shape,
                                     const Tolerance &tolerance)
{
    MetricAccumulator acc(count, tolerance);
    const std::size_t full_bytes = count >> 2;
    for (std::size_t b = 0; b < full_bytes; ++b)
    {
        const std::uint8_t rb = ref[b];
        const std::uint8_t ab = act[b];
        const std::size_t base = b << 2;
        acc.Add(base, lut[rb & 0x03u], lut[ab & 0x03u]);
        acc.Add(base + 1, lut[(rb >> 2) & 0x03u], lut[(ab >> 2) & 0x03u]);
        acc.Add(base + 2, lut[(rb >> 4) & 0x03u], lut[(ab >> 4) & 0x03u]);
        acc.Add(base + 3, lut[rb >> 6], lut[ab >> 6]);
    }
    const std::size_t rem = count & 3u;
    if (rem != 0)
    {
        const std::uint8_t rb = ref[full_bytes];
        const std::uint8_t ab = act[full_bytes];
        const std::size_t base = full_bytes << 2;
        for (std::size_t k = 0; k < rem; ++k)
        {
            const unsigned shift = static_cast<unsigned>(2 * k);
            acc.Add(base + k, lut[(rb >> shift) & 0x03u], lut[(ab >> shift) & 0x03u]);
        }
    }
    return acc.Finalize(shape);
}

inline Metrics ComputeMetricsStreaming(const IRTensor &reference,
                                       const IRTensor &actual,
                                       const Tolerance &tolerance)
{
    const DataType dtype = reference.dtype;
    switch (dtype)
    {
    case DataType::kFloat32:
    case DataType::kFloat16:
    case DataType::kBFloat16:
    case DataType::kFloat64:
    case DataType::kFloat8E4M3FN:
    case DataType::kFloat8E5M2:
    case DataType::kInt4:
    case DataType::kUInt4:
    case DataType::kInt2:
    case DataType::kUInt2:
    case DataType::kBool:
    case DataType::kInt8:
    case DataType::kInt16:
    case DataType::kInt32:
    case DataType::kInt64:
    case DataType::kUInt8:
    case DataType::kUInt16:
    case DataType::kUInt32:
    case DataType::kUInt64:
        break;
    default:
        throw IRTensorError(
            std::string("cannot widen dtype ") + DataTypeName(dtype) + " to float32");
    }

    const std::int64_t signed_count = reference.Numel();
    if (signed_count < 0)
    {
        throw IRTensorError("negative tensor element count");
    }
    const auto count = static_cast<std::size_t>(signed_count);
    const std::uint64_t expected_bytes =
        PayloadSize(dtype, static_cast<std::uint64_t>(count));
    if (reference.data.size() != expected_bytes || actual.data.size() != expected_bytes)
    {
        throw IRTensorError(IsPacked(dtype) ? "packed payload size mismatch"
                                            : "payload size mismatch");
    }
    if (const auto tail_mask = PackedTailMask(dtype, static_cast<std::uint64_t>(count));
        tail_mask != 0)
    {
        if ((static_cast<std::uint8_t>(reference.data.back()) & tail_mask) != 0 ||
            (static_cast<std::uint8_t>(actual.data.back()) & tail_mask) != 0)
        {
            throw IRTensorError(PackedTailError(dtype));
        }
    }

    const std::byte *ref_bytes = reference.data.data();
    const std::byte *act_bytes = actual.data.data();
    const auto &shape = reference.shape;

    switch (dtype)
    {
    case DataType::kFloat32:
        return ComputeMetricsTyped<float>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kFloat64:
        return ComputeMetricsTyped<double>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kFloat16:
    {
        const auto *ref = reinterpret_cast<const std::uint16_t *>(ref_bytes);
        const auto *act = reinterpret_cast<const std::uint16_t *>(act_bytes);
        MetricAccumulator acc(count, tolerance);
        for (std::size_t i = 0; i < count; ++i)
        {
            acc.Add(i, DecodeHalf(ref[i]), DecodeHalf(act[i]));
        }
        return acc.Finalize(shape);
    }
    case DataType::kBFloat16:
    {
        const auto *ref = reinterpret_cast<const std::uint16_t *>(ref_bytes);
        const auto *act = reinterpret_cast<const std::uint16_t *>(act_bytes);
        MetricAccumulator acc(count, tolerance);
        for (std::size_t i = 0; i < count; ++i)
        {
            acc.Add(i, DecodeBFloat16(ref[i]), DecodeBFloat16(act[i]));
        }
        return acc.Finalize(shape);
    }
    case DataType::kFloat8E4M3FN:
    case DataType::kFloat8E5M2:
    {
        const auto &lut = Float8LookupTable(dtype);
        const auto *ref = reinterpret_cast<const std::uint8_t *>(ref_bytes);
        const auto *act = reinterpret_cast<const std::uint8_t *>(act_bytes);
        MetricAccumulator acc(count, tolerance);
        for (std::size_t i = 0; i < count; ++i)
        {
            acc.Add(i, lut[ref[i]], lut[act[i]]);
        }
        return acc.Finalize(shape);
    }
    case DataType::kInt4:
        return ComputeMetricsPacked4(reinterpret_cast<const std::uint8_t *>(ref_bytes),
                                     reinterpret_cast<const std::uint8_t *>(act_bytes),
                                     count, kInt4LookupTable, shape, tolerance);
    case DataType::kUInt4:
        return ComputeMetricsPacked4(reinterpret_cast<const std::uint8_t *>(ref_bytes),
                                     reinterpret_cast<const std::uint8_t *>(act_bytes),
                                     count, kUInt4LookupTable, shape, tolerance);
    case DataType::kInt2:
        return ComputeMetricsPacked2(reinterpret_cast<const std::uint8_t *>(ref_bytes),
                                     reinterpret_cast<const std::uint8_t *>(act_bytes),
                                     count, kInt2LookupTable, shape, tolerance);
    case DataType::kUInt2:
        return ComputeMetricsPacked2(reinterpret_cast<const std::uint8_t *>(ref_bytes),
                                     reinterpret_cast<const std::uint8_t *>(act_bytes),
                                     count, kUInt2LookupTable, shape, tolerance);
    case DataType::kInt8:
        return ComputeMetricsTyped<std::int8_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kInt16:
        return ComputeMetricsTyped<std::int16_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kInt32:
        return ComputeMetricsTyped<std::int32_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kInt64:
        return ComputeMetricsTyped<std::int64_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kUInt8:
    case DataType::kBool:
        return ComputeMetricsTyped<std::uint8_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kUInt16:
        return ComputeMetricsTyped<std::uint16_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kUInt32:
        return ComputeMetricsTyped<std::uint32_t>(ref_bytes, act_bytes, count, shape, tolerance);
    case DataType::kUInt64:
        return ComputeMetricsTyped<std::uint64_t>(ref_bytes, act_bytes, count, shape, tolerance);
    default:
        throw IRTensorError(
            std::string("cannot widen dtype ") + DataTypeName(dtype) + " to float32");
    }
}

inline std::string IndexString(const std::vector<std::int64_t> &index)
{
    std::string out = "[";
    for (std::size_t i = 0; i < index.size(); ++i)
    {
        if (i != 0)
        {
            out += ", ";
        }
        out += std::to_string(index[i]);
    }
    return out + "]";
}

} // namespace detail

// Compute SPEC §27 numerical comparison metrics for two float32 value buffers.
// Throws IRTensorError if `reference.size() != actual.size()`.
inline Metrics ComputeMetrics(const std::vector<float> &reference,
                              const std::vector<float> &actual,
                              const std::vector<std::int64_t> &shape,
                              const Tolerance &tolerance)
{
    if (reference.size() != actual.size())
    {
        throw IRTensorError("vector size mismatch: reference has " +
                            std::to_string(reference.size()) +
                            " elements, actual has " +
                            std::to_string(actual.size()));
    }

    detail::MetricAccumulator acc(reference.size(), tolerance);
    for (std::size_t i = 0; i < reference.size(); ++i)
    {
        acc.Add(i, reference[i], actual[i]);
    }
    return acc.Finalize(shape);
}

// Compare two tensors using an explicit `tolerance`. Layout differences are
// reported but, matching the Python comparator's default, do not by themselves
// fail unless `strict_layout` is true (SPEC §20).
inline ComparisonResult CompareTensors(const IRTensor &reference, const IRTensor &actual,
                                       const Tolerance &tolerance,
                                       bool strict_layout = false)
{
    ComparisonResult result;
    result.layout = DiffLayout(reference, actual);

    if (!result.layout.Comparable())
    {
        result.passed = false;
        const char *kind =
            (result.layout.dtype_mismatch && result.layout.shape_mismatch)
                ? "dtype and shape mismatch"
                : (result.layout.dtype_mismatch ? "dtype mismatch" : "shape mismatch");
        std::ostringstream oss;
        oss << kind << ": expected dtype=" << DataTypeName(reference.dtype)
            << " shape=" << reference.ShapeString()
            << ", actual dtype=" << DataTypeName(actual.dtype)
            << " shape=" << actual.ShapeString();
        result.message = oss.str();
        return result;
    }

    result.metrics = detail::ComputeMetricsStreaming(reference, actual, tolerance);

    const bool values_ok = result.metrics.mismatch_count == 0;
    const bool layout_ok = !result.layout.AnyMismatch();
    result.passed = values_ok && (layout_ok || !strict_layout);

    if (values_ok && !layout_ok)
    {
        result.message =
            "values are identical when interpreted logically, but layout differs";
    }
    else if (!values_ok)
    {
        std::ostringstream oss;
        oss << "value mismatch (dtype=" << DataTypeName(reference.dtype)
            << ", shape=" << reference.ShapeString()
            << "): " << result.metrics.mismatch_count << "/"
            << result.metrics.element_count << " elements exceed tolerance"
            << " (max_abs_error=" << result.metrics.max_abs_error << ")";
        if (result.metrics.has_first_mismatch)
        {
            oss << "; first mismatch at index "
                << detail::IndexString(result.metrics.first_mismatch_index)
                << ": expected=" << result.metrics.first_mismatch_reference
                << ", actual=" << result.metrics.first_mismatch_actual;
        }
        result.message = oss.str();
    }
    return result;
}

// Compare two tensors using the default per-dtype tolerance for `reference.dtype`.
// Layout differences are reported but, matching the Python comparator's default,
// do not by themselves fail: a fused engine is not required to reproduce the
// reference layout (SPEC §20).
inline ComparisonResult CompareTensors(const IRTensor &reference, const IRTensor &actual,
                                       bool strict_layout = false)
{
    return CompareTensors(reference, actual, Tolerance::ForDataType(reference.dtype),
                          strict_layout);
}

} // namespace inferref

#endif // INFERREF_COMPARE_HPP
