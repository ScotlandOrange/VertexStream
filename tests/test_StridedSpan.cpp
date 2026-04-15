#include "strided_span.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

// ============================================================================
// Helper types
// ============================================================================

struct Vec3 {
    float x, y, z;
    bool operator==(const Vec3& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct Vec2 {
    float u, v;
    bool operator==(const Vec2& o) const { return u == o.u && v == o.v; }
};

struct InterleavedVertex {
    Vec3 position;  // offset 0,  size 12
    Vec3 normal;    // offset 12, size 12
    Vec2 texcoord;  // offset 24, size 8
    // total stride = 32
};

// ============================================================================
// Construction
// ============================================================================

TEST(strided_span, Construction)
{
    // Default
    ZF::strided_span<float> empty;
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_TRUE(empty.empty());

    // From pointer + count + stride
    std::vector<InterleavedVertex> verts(4);
    verts[0].position = {1, 2, 3};
    verts[1].position = {4, 5, 6};
    verts[2].position = {7, 8, 9};
    verts[3].position = {10, 11, 12};

    ZF::strided_span<Vec3> positions(&verts[0].position, 4, sizeof(InterleavedVertex));
    EXPECT_EQ(positions.byte_stride(), sizeof(InterleavedVertex));
    EXPECT_FALSE(positions.is_contiguous());

    // From const pointer
    const auto& cverts = verts;
    ZF::strided_span<const Vec3> cpos(&cverts[0].position, 4, sizeof(InterleavedVertex));
    EXPECT_EQ(cpos.size(), 4u);

    // From Span (contiguous degenerate case)
    std::vector<float> data = {1.0f, 2.0f, 3.0f};
    ZF::span<float> span(data);
    ZF::strided_span<float> strided(span);
    EXPECT_EQ(strided.size(), 3u);
    EXPECT_TRUE(strided.is_contiguous());
    EXPECT_EQ(strided.byte_stride(), sizeof(float));
    for (std::size_t i = 0; i < data.size(); ++i)
        EXPECT_FLOAT_EQ(strided[i], span[i]);

    // Copy + assign
    ZF::strided_span<Vec3> copy(positions);
    EXPECT_EQ(copy.size(), 4u);
    EXPECT_FLOAT_EQ(copy[0].x, 1.0f);

    ZF::strided_span<Vec3> assigned;
    assigned = positions;
    EXPECT_EQ(assigned.size(), 4u);
    EXPECT_FLOAT_EQ(assigned[3].x, 10.0f);
}

// ============================================================================
// Element access
// ============================================================================

TEST(strided_span, ElementAccess)
{
    std::vector<InterleavedVertex> verts(3);
    verts[0].position = {1, 0, 0};
    verts[1].position = {0, 1, 0};
    verts[2].position = {0, 0, 1};

    ZF::strided_span<Vec3> positions(&verts[0].position, 3, sizeof(InterleavedVertex));

    // operator[]
    EXPECT_FLOAT_EQ(positions[0].x, 1.0f);
    EXPECT_FLOAT_EQ(positions[1].y, 1.0f);
    EXPECT_FLOAT_EQ(positions[2].z, 1.0f);

    // front / back
    EXPECT_FLOAT_EQ(positions.front().x, 1.0f);
    EXPECT_FLOAT_EQ(positions.back().z, 1.0f);

    // at -- valid and out of range
    std::vector<float> fdata = {10.0f, 20.0f, 30.0f};
    ZF::strided_span<float> s(&fdata[0], 3, sizeof(float));
    EXPECT_FLOAT_EQ(s.at(0), 10.0f);
    EXPECT_FLOAT_EQ(s.at(2), 30.0f);
    EXPECT_THROW(s.at(3), std::out_of_range);

    // Write through
    positions[0] = {100, 200, 300};
    positions[2] = {700, 800, 900};
    EXPECT_FLOAT_EQ(verts[0].position.x, 100.0f);
    EXPECT_FLOAT_EQ(verts[2].position.z, 900.0f);
}

// ============================================================================
// Subviews
// ============================================================================

TEST(strided_span, Subviews)
{
    std::vector<InterleavedVertex> verts(5);
    for (int i = 0; i < 5; ++i)
        verts[i].position = {static_cast<float>(i * 10), 0, 0};

    ZF::strided_span<Vec3> positions(
        &verts[0].position, 5, sizeof(InterleavedVertex));

    // first(count)
    auto head = positions.first(3);
    EXPECT_EQ(head.size(), 3u);
    EXPECT_EQ(head.byte_stride(), sizeof(InterleavedVertex));
    EXPECT_FLOAT_EQ(head[0].x, 0.0f);
    EXPECT_FLOAT_EQ(head[2].x, 20.0f);

    // last(count)
    auto tail = positions.last(2);
    EXPECT_EQ(tail.size(), 2u);
    EXPECT_FLOAT_EQ(tail[0].x, 30.0f);
    EXPECT_FLOAT_EQ(tail[1].x, 40.0f);

    // subspan(offset, count)
    auto sub = positions.subspan(1, 3);
    EXPECT_EQ(sub.size(), 3u);
    EXPECT_FLOAT_EQ(sub[0].x, 10.0f);
    EXPECT_FLOAT_EQ(sub[2].x, 30.0f);

    // subspan(offset) -- remainder
    auto rest = positions.subspan(2);
    EXPECT_EQ(rest.size(), 3u);
    EXPECT_FLOAT_EQ(rest[0].x, 20.0f);
    EXPECT_FLOAT_EQ(rest[2].x, 40.0f);
}

// ============================================================================
// Observers
// ============================================================================

TEST(strided_span, Observers)
{
    // Empty
    ZF::strided_span<float> empty;
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(empty.ssize(), 0);

    // Non-contiguous (interleaved)
    std::vector<InterleavedVertex> verts(3);
    ZF::strided_span<Vec3> positions(&verts[0].position, 3, sizeof(InterleavedVertex));
    EXPECT_EQ(positions.size(), 3u);
    EXPECT_FALSE(positions.empty());
    EXPECT_EQ(positions.byte_stride(), sizeof(InterleavedVertex));
    EXPECT_FALSE(positions.is_contiguous());

    auto ss = positions.ssize();
    static_assert(std::is_signed<decltype(ss)>::value, "ssize() must return signed type");
    EXPECT_EQ(ss, 3);

    // Contiguous (from Span)
    std::vector<float> data = {1, 2, 3, 4};
    ZF::span<float> span(data);
    ZF::strided_span<float> strided(span);
    EXPECT_TRUE(strided.is_contiguous());
    EXPECT_EQ(strided.size_bytes(), 4 * sizeof(float));
}

// ============================================================================
// Iterators
// ============================================================================

TEST(strided_span, Iterators)
{
    std::vector<InterleavedVertex> verts(4);
    verts[0].position = {10, 0, 0};
    verts[1].position = {20, 0, 0};
    verts[2].position = {30, 0, 0};
    verts[3].position = {40, 0, 0};

    ZF::strided_span<Vec3> positions(
        &verts[0].position, 4, sizeof(InterleavedVertex));

    // Range-based for
    float sum = 0;
    for (const auto& p : positions) sum += p.x;
    EXPECT_FLOAT_EQ(sum, 100.0f);

    // Reverse
    std::vector<float> xs;
    for (auto it = positions.rbegin(); it != positions.rend(); ++it)
        xs.push_back(it->x);
    ASSERT_EQ(xs.size(), 4u);
    EXPECT_FLOAT_EQ(xs[0], 40.0f);
    EXPECT_FLOAT_EQ(xs[3], 10.0f);

    // Random access
    auto it = positions.begin();
    EXPECT_FLOAT_EQ((it + 2)->x, 30.0f);
    EXPECT_FLOAT_EQ(it[3].x, 40.0f);
    EXPECT_EQ(positions.end() - positions.begin(), 4);

    auto it2 = positions.begin() + 3;
    it2 -= 2;
    EXPECT_FLOAT_EQ(it2->x, 20.0f);

    // Comparison
    std::vector<float> fdata = {1, 2, 3};
    ZF::strided_span<float> s(&fdata[0], 3, sizeof(float));
    EXPECT_TRUE(s.begin() < s.end());
    EXPECT_TRUE(s.end() > s.begin());
    EXPECT_TRUE(s.begin() <= s.begin());
    EXPECT_TRUE(s.begin() >= s.begin());
    EXPECT_TRUE(s.begin() != s.end());
    EXPECT_TRUE(s.begin() == s.begin());
}

// ============================================================================
// make_strided_span
// ============================================================================

TEST(strided_span, MakeStridedSpan)
{
    std::vector<InterleavedVertex> verts(3);
    verts[0] = {{1, 2, 3}, {0, 1, 0}, {0.5f, 0.5f}};
    verts[1] = {{4, 5, 6}, {0, 0, 1}, {1.0f, 0.0f}};
    verts[2] = {{7, 8, 9}, {1, 0, 0}, {0.0f, 1.0f}};

    // From container + member pointer (multiple fields)
    auto positions = ZF::make_strided_span(verts, &InterleavedVertex::position);
    auto normals   = ZF::make_strided_span(verts, &InterleavedVertex::normal);
    auto texcoords = ZF::make_strided_span(verts, &InterleavedVertex::texcoord);

    static_assert(std::is_same<decltype(positions), ZF::strided_span<Vec3>>::value, "");
    EXPECT_EQ(positions.size(), 3u);
    EXPECT_EQ(positions.byte_stride(), sizeof(InterleavedVertex));
    EXPECT_FLOAT_EQ(positions[0].x, 1.0f);
    EXPECT_FLOAT_EQ(positions[2].z, 9.0f);
    EXPECT_FLOAT_EQ(normals[0].y, 1.0f);
    EXPECT_FLOAT_EQ(texcoords[1].u, 1.0f);

    // From const container
    const auto& cverts = verts;
    auto cpos = ZF::make_strided_span(cverts, &InterleavedVertex::position);
    static_assert(std::is_same<decltype(cpos), ZF::strided_span<const Vec3>>::value, "");
    EXPECT_FLOAT_EQ(cpos[1].x, 4.0f);

    // From pointer + count + member
    auto normals2 = ZF::make_strided_span(verts.data(), verts.size(),
                                        &InterleavedVertex::normal);
    EXPECT_EQ(normals2.size(), 3u);
    EXPECT_FLOAT_EQ(normals2[2].x, 1.0f);

    // Empty container
    std::vector<InterleavedVertex> emptyVerts;
    auto emptyPos = ZF::make_strided_span(emptyVerts, &InterleavedVertex::position);
    EXPECT_TRUE(emptyPos.empty());

    // Write through
    positions[0] = {100, 200, 300};
    EXPECT_FLOAT_EQ(verts[0].position.x, 100.0f);
    EXPECT_FLOAT_EQ(verts[0].position.z, 300.0f);
}