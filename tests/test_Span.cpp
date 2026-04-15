#include "span.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <numeric>
#include <vector>

using ZF::span;

// ============================================================================
// Helper types
// ============================================================================

template <typename T, std::size_t N>
struct FixedBuffer {
    T mElements[N]{};
    T*          data()       { return mElements; }
    const T*    data() const { return mElements; }
    std::size_t size() const { return N; }
};

template <typename T>
class DynamicBuffer {
public:
    DynamicBuffer() : mData(nullptr), mSize(0) {}
    explicit DynamicBuffer(std::size_t n) : mData(new T[n]()), mSize(n) {}
    ~DynamicBuffer() { delete[] mData; }

    DynamicBuffer(const DynamicBuffer&)            = delete;
    DynamicBuffer& operator=(const DynamicBuffer&) = delete;
    DynamicBuffer(DynamicBuffer&& o) noexcept      : mData(o.mData), mSize(o.mSize)
    { o.mData = nullptr; o.mSize = 0; }
    DynamicBuffer& operator=(DynamicBuffer&& o) noexcept {
        if (this != &o) { delete[] mData; mData = o.mData; mSize = o.mSize;
                          o.mData = nullptr; o.mSize = 0; }
        return *this;
    }

    T*          data()       { return mData; }
    const T*    data() const { return mData; }
    std::size_t size() const { return mSize; }

private:
    T*          mData;
    std::size_t mSize;
};

struct Shape {
    virtual ~Shape() = default;
    virtual float area() const = 0;
};

struct Circle : Shape {
    float radius;
    explicit Circle(float r) : radius(r) {}
    float area() const override { return 3.14159f * radius * radius; }
};

struct Square : Shape {
    float side;
    explicit Square(float s) : side(s) {}
    float area() const override { return side * side; }
};

// ============================================================================
// Construction
// ============================================================================

TEST(span, Construction)
{
    // Default
    span<int> empty{};
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_EQ(empty.data(), nullptr);
    EXPECT_EQ(empty.begin(), empty.end());

    // Pointer + count
    int arr[] = {1, 2, 3, 4, 5};
    span<int> fromPtrCount(arr, 5);
    EXPECT_EQ(fromPtrCount.size(), 5u);
    EXPECT_EQ(fromPtrCount.data(), arr);

    // Pointer pair [first, last)
    span<int> fromPtrPair(arr, arr + 3);
    EXPECT_EQ(fromPtrPair.size(), 3u);
    EXPECT_EQ(fromPtrPair.data(), arr);

    // C-array (mutable and const view)
    span<int> fromCArr{arr};
    EXPECT_EQ(fromCArr.size(), 5u);
    span<const int> constFromCArr{arr};
    EXPECT_EQ(constFromCArr.size(), 5u);

    // std::array (mutable and const view)
    std::array<int, 3> stdArr = {{10, 20, 30}};
    span<int> fromStdArr{stdArr};
    EXPECT_EQ(fromStdArr.size(), 3u);
    EXPECT_EQ(fromStdArr.data(), stdArr.data());
    span<const int> constFromStdArr{stdArr};
    EXPECT_EQ(constFromStdArr.data(), stdArr.data());

    // std::vector (mutable and const)
    std::vector<int> vec = {1, 2, 3};
    span<int> fromVec{vec};
    EXPECT_EQ(fromVec.size(), 3u);
    EXPECT_EQ(fromVec.data(), vec.data());
    const std::vector<int> cvec = {4, 5, 6};
    span<const int> fromConstVec{cvec};
    EXPECT_EQ(fromConstVec.data(), cvec.data());

    // Copy
    span<int> copy{fromCArr};
    EXPECT_EQ(copy.size(), fromCArr.size());
    EXPECT_EQ(copy.data(), fromCArr.data());

    // Converting: span<int> -> span<const int>
    span<const int> converted{fromCArr};
    EXPECT_EQ(converted.size(), 5u);
    EXPECT_EQ(converted.data(), arr);

    // SFINAE: these must not compile
    static_assert(!std::is_constructible<span<int>, const std::vector<int>&>::value,
                  "non-const span from const vector should fail");
    static_assert(!std::is_constructible<span<int>, std::deque<int>&>::value,
                  "span from non-contiguous container should fail");
    static_assert(!std::is_constructible<span<bool>, std::vector<bool>&>::value,
                  "span<bool> from vector<bool> should fail");

    // Traits
    static_assert(std::is_trivially_copyable<span<int>>::value, "");
    static_assert(std::is_trivially_copyable<span<const int>>::value, "");
    static_assert(std::is_trivially_move_constructible<span<int>>::value, "");
}

// ============================================================================
// Element access
// ============================================================================

TEST(span, ElementAccess)
{
    int arr[] = {10, 20, 30};
    span<int> s{arr};

    // operator[]
    EXPECT_EQ(s[0], 10);
    EXPECT_EQ(s[1], 20);
    EXPECT_EQ(s[2], 30);

    // front / back / data
    EXPECT_EQ(s.front(), 10);
    EXPECT_EQ(s.back(), 30);
    EXPECT_EQ(s.data(), arr);

    // at -- valid access
    EXPECT_EQ(s.at(0), 10);
    EXPECT_EQ(s.at(2), 30);

    // at -- mutable write
    s.at(1) = 99;
    EXPECT_EQ(arr[1], 99);

    // at -- out of range
    EXPECT_THROW(s.at(3), std::out_of_range);
    EXPECT_THROW(s.at(100), std::out_of_range);
    span<int> empty;
    EXPECT_THROW(empty.at(0), std::out_of_range);

    // at -- const element
    const int carr[] = {10, 20, 30};
    span<const int> cs{carr};
    EXPECT_EQ(cs.at(0), 10);
    EXPECT_THROW(cs.at(3), std::out_of_range);

    // Write through span modifies original
    s[0] = 77;
    EXPECT_EQ(arr[0], 77);
}

// ============================================================================
// Subviews
// ============================================================================

TEST(span, Subviews)
{
    int arr[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    span<int> s{arr};

    // first(count)
    auto head = s.first(3);
    static_assert(std::is_same<decltype(head), span<int>>::value, "");
    EXPECT_EQ(head.size(), 3u);
    EXPECT_EQ(head[0], 0);
    EXPECT_EQ(head[2], 2);

    // last(count)
    auto tail = s.last(3);
    EXPECT_EQ(tail.size(), 3u);
    EXPECT_EQ(tail[0], 7);
    EXPECT_EQ(tail[2], 9);

    // subspan(offset, count)
    auto mid = s.subspan(2, 3);
    EXPECT_EQ(mid.size(), 3u);
    EXPECT_EQ(mid[0], 2);
    EXPECT_EQ(mid[2], 4);

    // subspan(offset) -- remainder
    auto rest = s.subspan(7);
    EXPECT_EQ(rest.size(), 3u);
    EXPECT_EQ(rest[0], 7);
    EXPECT_EQ(rest[2], 9);
}

// ============================================================================
// Observers
// ============================================================================

TEST(span, Observers)
{
    span<int> empty{};
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(empty.ssize(), 0);

    int arr[] = {1, 2, 3, 4, 5};
    span<int> s{arr};

    auto ss = s.ssize();
    static_assert(std::is_same<decltype(ss), std::ptrdiff_t>::value, "");
    EXPECT_EQ(ss, 5);
}

// ============================================================================
// Iterators
// ============================================================================

TEST(span, Iterators)
{
    // Iterator is raw pointer
    static_assert(std::is_same<span<int>::iterator, int*>::value, "");
    static_assert(std::is_same<span<const float>::iterator, const float*>::value, "");
    static_assert(std::is_same<span<int>::const_iterator, const int*>::value, "");

    // sort via begin/end
    int arr[] = {5, 3, 1, 4, 2};
    span<int> s{arr};
    std::sort(s.begin(), s.end());
    EXPECT_TRUE(std::is_sorted(s.begin(), s.end()));

    // range-based for
    int sum = 0;
    for (int v : s) sum += v;
    EXPECT_EQ(sum, 15);

    // reverse iterators
    const std::vector<int> vec = {1, 2, 3};
    span<const int> cs{vec};
    EXPECT_TRUE(std::equal(cs.rbegin(), cs.rend(), vec.crbegin()));

    // const iterators
    EXPECT_EQ(*cs.cbegin(), 1);
    EXPECT_EQ(cs.cend() - cs.cbegin(), 3);
    EXPECT_EQ(*cs.crbegin(), 3);
    EXPECT_EQ(cs.crend() - cs.crbegin(), 3);

    // std::count with const iterators
    int arr2[] = {3, 1, 4, 1, 5};
    span<int> s2{arr2};

    // empty span
    span<int> empty;
    EXPECT_EQ(empty.cbegin(), empty.cend());
    EXPECT_EQ(empty.crbegin(), empty.crend());
}

// ============================================================================
// Byte views
// ============================================================================

TEST(span, ByteViews)
{
    // as_bytes
    uint32_t values[] = {0xDEADBEEF, 0xCAFEBABE};
    span<uint32_t> s{values};
    auto bytes = s.as_bytes();
    static_assert(std::is_same<decltype(bytes)::element_type, const ZF::byte>::value, "");
    EXPECT_EQ(bytes.size(), 2 * sizeof(uint32_t));
    EXPECT_EQ(bytes.data(), reinterpret_cast<const ZF::byte*>(values));

    // as_writable_bytes
    int arr[] = {1, 2, 3};
    span<int> s2{arr};
    auto wbytes = s2.as_writable_bytes();
    static_assert(std::is_same<decltype(wbytes)::element_type, ZF::byte>::value, "");
    EXPECT_EQ(wbytes.size(), 3 * sizeof(int));
    std::memset(wbytes.data(), 0, wbytes.size());
    EXPECT_EQ(arr[0], 0);
    EXPECT_EQ(arr[1], 0);
    EXPECT_EQ(arr[2], 0);
}

// ============================================================================
// Custom containers
// ============================================================================

TEST(span, CustomContainers)
{
    // --- FixedBuffer ---
    FixedBuffer<int, 4> fbuf;
    fbuf.mElements[0] = 10; fbuf.mElements[1] = 20;
    fbuf.mElements[2] = 30; fbuf.mElements[3] = 40;

    span<int> fs{fbuf};
    EXPECT_EQ(fs.data(), fbuf.data());
    EXPECT_EQ(fs[0], 10);
    EXPECT_EQ(fs[3], 40);

    const auto& cfbuf = fbuf;
    span<const int> cfs{cfbuf};
    EXPECT_EQ(cfs.size(), 4u);
    EXPECT_EQ(cfs[2], 30);

    fs[0] = 99;
    EXPECT_EQ(fbuf.mElements[0], 99);

    // --- DynamicBuffer ---
    DynamicBuffer<float> dbuf(3);
    dbuf.data()[0] = 1.0f; dbuf.data()[1] = 2.0f; dbuf.data()[2] = 3.0f;

    span<float> ds{dbuf};
    EXPECT_FLOAT_EQ(ds[1], 2.0f);

    const auto& cdbuf = dbuf;
    span<const float> cds{cdbuf};
    EXPECT_EQ(cds.size(), 3u);

    ds[0] = 99.0f;
    EXPECT_FLOAT_EQ(dbuf.data()[0], 99.0f);

    // --- Pointer elements ---
    int a = 1, b = 2, c = 3;
    int* ptrs[] = {&a, &b, &c};
    span<int*> ps{ptrs};
    EXPECT_EQ(ps.size(), 3u);
    EXPECT_EQ(*ps[0], 1);
    *ps[0] = 42;
    EXPECT_EQ(a, 42);

    // --- Virtual class pointers ---
    Circle c1(1.0f), c2(2.0f);
    Square sq(3.0f);
    Shape* shapes[] = {&c1, &c2, &sq};

    span<Shape*> ss{shapes};
    EXPECT_EQ(ss.size(), 3u);
    EXPECT_FLOAT_EQ(ss[0]->area(), 3.14159f);
    EXPECT_FLOAT_EQ(ss[2]->area(), 9.0f);

    float totalArea = 0.0f;
    for (Shape* shape : ss) totalArea += shape->area();
    EXPECT_FLOAT_EQ(totalArea, 3.14159f + 3.14159f * 4.0f + 9.0f);

    const Shape* cshapes[] = {&c1, &sq};
    span<const Shape*> css{cshapes};
    EXPECT_FLOAT_EQ(css[0]->area(), 3.14159f);
    EXPECT_FLOAT_EQ(css[1]->area(), 9.0f);
}