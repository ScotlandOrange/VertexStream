/**
 * @file bench_span.cpp
 * @brief Benchmark comparing ZF::span vs std::span iteration performance.
 *
 * All benchmarks use the same data (heap-allocated float array) and measure
 * a tight summation loop. The volatile sink prevents the compiler from
 * optimizing away the entire loop.
 *
 * Build with: cmake --build build --config Release
 * Run with:   build\Release\bench_span.exe
 */

#include "span.hpp"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Prevent the compiler from optimizing away a value.
template <typename T>
static void doNotOptimize(const T& val)
{
    benchmark::DoNotOptimize(val);
}

/// Create a vector of floats filled with 1.0f.
static std::vector<float> makeTestData(size_t count)
{
    return std::vector<float>(count, 1.0f);
}

// ---------------------------------------------------------------------------
// Raw pointer loop (baseline)
// ---------------------------------------------------------------------------

static void BM_RawPointerLoop(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    const float* ptr = data.data();

    for (auto _ : state) {
        float sum = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            sum += ptr[i];
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// ZF::Span<float> (dynamic extent) -- range-based for
// ---------------------------------------------------------------------------

static void BM_ZfSpanDynamic_RangeFor(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    ZF::span<float> s{data};

    for (auto _ : state) {
        float sum = 0.0f;
        for (float v : s) {
            sum += v;
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// ZF::Span<float> (dynamic extent) -- iterator pointer arithmetic
// ---------------------------------------------------------------------------

static void BM_ZfSpanDynamic_IteratorLoop(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    ZF::span<float> s{data};

    for (auto _ : state) {
        float sum = 0.0f;
        for (auto it = s.begin(); it != s.end(); ++it) {
            sum += *it;
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// ZF::Span<float> (dynamic extent) -- subscript operator
// ---------------------------------------------------------------------------

static void BM_ZfSpanDynamic_Subscript(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    ZF::span<float> s{data};

    for (auto _ : state) {
        float sum = 0.0f;
        for (size_t i = 0; i < s.size(); ++i) {
            sum += s[i];
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// std::span<float> (dynamic extent) -- range-based for
// ---------------------------------------------------------------------------

static void BM_StdSpanDynamic_RangeFor(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    std::span<float> s{data};

    for (auto _ : state) {
        float sum = 0.0f;
        for (float v : s) {
            sum += v;
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// std::span<float> (dynamic extent) -- iterator loop
// ---------------------------------------------------------------------------

static void BM_StdSpanDynamic_IteratorLoop(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    std::span<float> s{data};

    for (auto _ : state) {
        float sum = 0.0f;
        for (auto it = s.begin(); it != s.end(); ++it) {
            sum += *it;
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// std::span<float> (dynamic extent) -- subscript operator
// ---------------------------------------------------------------------------

static void BM_StdSpanDynamic_Subscript(benchmark::State& state)
{
    const auto n = static_cast<size_t>(state.range(0));
    auto data = makeTestData(n);
    std::span<float> s{data};

    for (auto _ : state) {
        float sum = 0.0f;
        for (size_t i = 0; i < s.size(); ++i) {
            sum += s[i];
        }
        doNotOptimize(sum);
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n) * sizeof(float));
}

// ---------------------------------------------------------------------------
// Registration -- test with L1-resident (4K), L2-resident (256K), and
// memory-bound (16M) sizes.
// ---------------------------------------------------------------------------

static const int kSmall  = 1024;        // 4 KB  (L1 cache)
static const int kMedium = 64 * 1024;   // 256 KB (L2 cache)
static const int kLarge  = 4 * 1024 * 1024; // 16 MB (main memory)

BENCHMARK(BM_RawPointerLoop)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

BENCHMARK(BM_ZfSpanDynamic_RangeFor)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);
BENCHMARK(BM_ZfSpanDynamic_IteratorLoop)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);
BENCHMARK(BM_ZfSpanDynamic_Subscript)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

BENCHMARK(BM_StdSpanDynamic_RangeFor)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);
BENCHMARK(BM_StdSpanDynamic_IteratorLoop)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);
BENCHMARK(BM_StdSpanDynamic_Subscript)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);