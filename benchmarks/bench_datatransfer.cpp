/**
 * @file bench_datatransfer.cpp
 * @brief Benchmark for DataTransfer gather, scatter, stridedCopy, and copy.
 *
 * Tests with an interleaved vertex buffer (32-byte stride, 12-byte Vec3)
 * at L1/L2/RAM-resident sizes.
 *
 * Build with: cmake --build build --config Release
 * Run with:   build\Release\bench_datatransfer.exe
 */

#include "DataTransfer.h"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// Helper types
// ---------------------------------------------------------------------------

struct Vec3 { float x, y, z; };
struct Vec2 { float u, v; };

struct Vertex {
    Vec3 position;
    Vec3 normal;
    Vec2 texcoord;
};

struct SmallVertex {
    Vec3 position;
    Vec3 normal;
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

template <typename T>
static void doNotOptimize(const T& val)
{
    benchmark::DoNotOptimize(val);
}

static std::vector<Vertex> makeVertexData(std::size_t count)
{
    std::vector<Vertex> v(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float fi = static_cast<float>(i);
        v[i] = {{fi, fi + 1, fi + 2}, {0, 1, 0}, {fi * 0.01f, fi * 0.02f}};
    }
    return v;
}

// ---------------------------------------------------------------------------
// Gather: StridedSpan -> Span
// ---------------------------------------------------------------------------

static void BM_Gather(benchmark::State& state)
{
    const auto n = static_cast<std::size_t>(state.range(0));
    auto vertices = makeVertexData(n);
    std::vector<Vec3> dst(n);

    ZF::strided_span<const Vec3> src(
        static_cast<const void*>(vertices.data()), n, sizeof(Vertex));
    ZF::span<Vec3> dstSpan(dst);

    for (auto _ : state) {
        ZF::Container::DataTransfer::gather(src, dstSpan);
        doNotOptimize(dst.back());
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(n) * sizeof(Vec3));
}

// ---------------------------------------------------------------------------
// Scatter: Span -> StridedSpan
// ---------------------------------------------------------------------------

static void BM_Scatter(benchmark::State& state)
{
    const auto n = static_cast<std::size_t>(state.range(0));
    auto vertices = makeVertexData(n);
    std::vector<Vec3> src(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float fi = static_cast<float>(i);
        src[i] = {fi * 10, fi * 20, fi * 30};
    }

    ZF::strided_span<Vec3> dst(
        static_cast<void*>(vertices.data()), n, sizeof(Vertex));
    ZF::span<const Vec3> srcSpan(src.data(), src.size());

    for (auto _ : state) {
        ZF::Container::DataTransfer::scatter(srcSpan, dst);
        doNotOptimize(vertices.back());
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(n) * sizeof(Vec3));
}

// ---------------------------------------------------------------------------
// StridedCopy: StridedSpan -> StridedSpan  (different strides)
// ---------------------------------------------------------------------------

static void BM_StridedCopy(benchmark::State& state)
{
    const auto n = static_cast<std::size_t>(state.range(0));
    auto srcVerts = makeVertexData(n);
    std::vector<SmallVertex> dstVerts(n);

    ZF::strided_span<const Vec3> src(
        static_cast<const void*>(srcVerts.data()), n, sizeof(Vertex));
    ZF::strided_span<Vec3> dst(
        static_cast<void*>(dstVerts.data()), n, sizeof(SmallVertex));

    for (auto _ : state) {
        ZF::Container::DataTransfer::stridedCopy(src, dst);
        doNotOptimize(dstVerts.back());
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(n) * sizeof(Vec3));
}

// ---------------------------------------------------------------------------
// Copy: Span -> Span (contiguous baseline)
// ---------------------------------------------------------------------------

static void BM_Copy(benchmark::State& state)
{
    const auto n = static_cast<std::size_t>(state.range(0));
    std::vector<Vec3> src(n);
    std::vector<Vec3> dst(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float fi = static_cast<float>(i);
        src[i] = {fi, fi + 1, fi + 2};
    }

    ZF::span<const Vec3> srcSpan(src.data(), src.size());
    ZF::span<Vec3> dstSpan(dst);

    for (auto _ : state) {
        ZF::Container::DataTransfer::copy(srcSpan, dstSpan);
        doNotOptimize(dst.back());
    }
    state.SetBytesProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(n) * sizeof(Vec3));
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

static const int kSmall  = 1024;            //   12 KB of Vec3 (L1)
static const int kMedium = 64 * 1024;       //  768 KB of Vec3 (L2)
static const int kLarge  = 1024 * 1024;     //   12 MB of Vec3 (RAM)
static const int kHuge   = 4 * 1024 * 1024; //   48 MB of Vec3 (RAM)

BENCHMARK(BM_Gather)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge)->Arg(kHuge);
BENCHMARK(BM_Scatter)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge)->Arg(kHuge);
BENCHMARK(BM_StridedCopy)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge)->Arg(kHuge);
BENCHMARK(BM_Copy)
    ->Arg(kSmall)->Arg(kMedium)->Arg(kLarge)->Arg(kHuge);