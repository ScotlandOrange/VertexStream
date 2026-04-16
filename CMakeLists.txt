cmake_minimum_required(VERSION 3.15)
project(VertexStream LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Library (header-only) ---
add_library(VertexStream INTERFACE)
target_include_directories(VertexStream INTERFACE include)

# --- Tests ---
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    find_package(GTest REQUIRED)
    enable_testing()

    add_executable(test_span tests/test_Span.cpp)
    target_link_libraries(test_span PRIVATE VertexStream GTest::gtest GTest::gtest_main)
    target_include_directories(test_span PRIVATE include)
    add_test(NAME SpanTests COMMAND test_span)

    add_executable(test_stridedspan tests/test_StridedSpan.cpp)
    target_link_libraries(test_stridedspan PRIVATE VertexStream GTest::gtest GTest::gtest_main)
    target_include_directories(test_stridedspan PRIVATE include)
    add_test(NAME StridedSpanTests COMMAND test_stridedspan)

endif()

# --- Benchmarks ---
option(BUILD_BENCHMARKS "Build benchmarks" ON)
if(BUILD_BENCHMARKS)
    find_package(benchmark REQUIRED)

    add_executable(bench_span benchmarks/bench_span.cpp)
    target_link_libraries(bench_span PRIVATE VertexStream benchmark::benchmark benchmark::benchmark_main)
    target_include_directories(bench_span PRIVATE include)
    # Benchmark needs C++17 for std::span comparison
    set_target_properties(bench_span PROPERTIES CXX_STANDARD 20)

endif()
