// Microbenchmarks for ZF::Span<T>
// Built with C++20 so that std::span comparisons are available.

#include "span.h"

#include <benchmark/benchmark.h>

#include <array>
#include <numeric>
#include <span>     // std::span (C++20)
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Benchmark data
// ---------------------------------------------------------------------------

static constexpr int kSmall  = 8;
static constexpr int kMedium = 256;
static constexpr int kLarge  = 4096;

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

static void BM_VsSpan_ConstructFromPtrSize(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    for (auto _ : state) {
        ZF::Span<int> s(v.data(), v.size());
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_VsSpan_ConstructFromPtrSize)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_StdSpan_ConstructFromPtrSize(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    for (auto _ : state) {
        std::span<int> s(v.data(), v.size());
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_StdSpan_ConstructFromPtrSize)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_VsSpan_ConstructFromVector(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    for (auto _ : state) {
        ZF::Span<int> s(v);
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_VsSpan_ConstructFromVector)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_StdSpan_ConstructFromVector(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    for (auto _ : state) {
        std::span<int> s(v);
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_StdSpan_ConstructFromVector)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_VsSpan_ConstructMakeSpan(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    for (auto _ : state) {
        auto s = ZF::MakeSpan(v);
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_VsSpan_ConstructMakeSpan)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

// ---------------------------------------------------------------------------
// Iteration 鈥?range-for sum
// ---------------------------------------------------------------------------

static void BM_VsSpan_Iterate(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<const int> s(v);
    for (auto _ : state) {
        int sum = 0;
        for (int x : s) sum += x;
        benchmark::DoNotOptimize(sum);
    }
}
BENCHMARK(BM_VsSpan_Iterate)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_StdSpan_Iterate(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    std::span<const int> s(v);
    for (auto _ : state) {
        int sum = 0;
        for (int x : s) sum += x;
        benchmark::DoNotOptimize(sum);
    }
}
BENCHMARK(BM_StdSpan_Iterate)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_RawPtr_Iterate(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    const int* ptr = v.data();
    const size_t n = v.size();
    for (auto _ : state) {
        int sum = 0;
        for (size_t i = 0; i < n; ++i) sum += ptr[i];
        benchmark::DoNotOptimize(sum);
    }
}
BENCHMARK(BM_RawPtr_Iterate)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

// ---------------------------------------------------------------------------
// Random access (operator[])
// ---------------------------------------------------------------------------

static void BM_VsSpan_RandomAccess(benchmark::State& state) {
    std::vector<int> v(kLarge);
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<const int> s(v);
    size_t idx = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(s[idx % s.size()]);
        ++idx;
    }
}
BENCHMARK(BM_VsSpan_RandomAccess);

static void BM_StdSpan_RandomAccess(benchmark::State& state) {
    std::vector<int> v(kLarge);
    std::iota(v.begin(), v.end(), 0);
    std::span<const int> s(v);
    size_t idx = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(s[idx % s.size()]);
        ++idx;
    }
}
BENCHMARK(BM_StdSpan_RandomAccess);

// ---------------------------------------------------------------------------
// Sub-ranges
// ---------------------------------------------------------------------------

static void BM_VsSpan_Subspan(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<int> s(v);
    const size_t half = v.size() / 2;
    for (auto _ : state) {
        auto sub = s.subspan(half / 2, half);
        benchmark::DoNotOptimize(sub);
    }
}
BENCHMARK(BM_VsSpan_Subspan)->Arg(kMedium)->Arg(kLarge);

static void BM_StdSpan_Subspan(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    std::span<int> s(v);
    const size_t half = v.size() / 2;
    for (auto _ : state) {
        auto sub = s.subspan(half / 2, half);
        benchmark::DoNotOptimize(sub);
    }
}
BENCHMARK(BM_StdSpan_Subspan)->Arg(kMedium)->Arg(kLarge);

static void BM_VsSpan_First(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<int> s(v);
    for (auto _ : state) {
        auto f = s.first(s.size() / 2);
        benchmark::DoNotOptimize(f);
    }
}
BENCHMARK(BM_VsSpan_First)->Arg(kMedium)->Arg(kLarge);

static void BM_VsSpan_Last(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<int> s(v);
    for (auto _ : state) {
        auto l = s.last(s.size() / 2);
        benchmark::DoNotOptimize(l);
    }
}
BENCHMARK(BM_VsSpan_Last)->Arg(kMedium)->Arg(kLarge);

// ---------------------------------------------------------------------------
// remove_prefix / remove_suffix
// ---------------------------------------------------------------------------

static void BM_VsSpan_RemovePrefix(benchmark::State& state) {
    std::vector<int> v(kLarge);
    std::iota(v.begin(), v.end(), 0);
    for (auto _ : state) {
        ZF::Span<int> s(v);
        s.remove_prefix(kLarge / 4);
        s.remove_suffix(kLarge / 4);
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_VsSpan_RemovePrefix);

// ---------------------------------------------------------------------------
// Element-wise comparison
// ---------------------------------------------------------------------------

static void BM_VsSpan_EqualSpans(benchmark::State& state) {
    std::vector<int> a(static_cast<size_t>(state.range(0)));
    std::iota(a.begin(), a.end(), 0);
    std::vector<int> b = a;
    ZF::Span<const int> sa(a), sb(b);
    for (auto _ : state) {
        bool eq = (sa == sb);
        benchmark::DoNotOptimize(eq);
    }
}
BENCHMARK(BM_VsSpan_EqualSpans)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

static void BM_VsSpan_LessSpans(benchmark::State& state) {
    std::vector<int> a(static_cast<size_t>(state.range(0)));
    std::iota(a.begin(), a.end(), 0);
    std::vector<int> b = a;
    if (!b.empty()) b.back() += 1;
    ZF::Span<const int> sa(a), sb(b);
    for (auto _ : state) {
        bool lt = (sa < sb);
        benchmark::DoNotOptimize(lt);
    }
}
BENCHMARK(BM_VsSpan_LessSpans)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

// ---------------------------------------------------------------------------
// std::hash
// ---------------------------------------------------------------------------

static void BM_VsSpan_Hash(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<const int> s(v);
    std::hash<ZF::Span<const int>> hasher;
    for (auto _ : state) {
        benchmark::DoNotOptimize(hasher(s));
    }
}
BENCHMARK(BM_VsSpan_Hash)->Arg(kSmall)->Arg(kMedium)->Arg(kLarge);

// ---------------------------------------------------------------------------
// Conversion: ZF::Span 鈫?std::span
// ---------------------------------------------------------------------------

static void BM_VsSpan_ToStdSpan(benchmark::State& state) {
    std::vector<int> v(static_cast<size_t>(state.range(0)));
    std::iota(v.begin(), v.end(), 0);
    ZF::Span<int> vs_s(v);
    for (auto _ : state) {
        // ZF::Span doesn't implicitly convert to std::span; use its data/size.
        std::span<int> std_s(vs_s.data(), vs_s.size());
        benchmark::DoNotOptimize(std_s);
    }
}
BENCHMARK(BM_VsSpan_ToStdSpan)->Arg(kMedium)->Arg(kLarge);
