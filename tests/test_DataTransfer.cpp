#include "DataTransfer.h"

#include <gtest/gtest.h>

#include <cstdint>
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
    Vec3 position;
    Vec3 normal;
    Vec2 texcoord;
};

using ZF::span;
using ZF::strided_span;
using ZF::Container::DataTransfer;

// ============================================================================
// Gather: strided_span -> span
// ============================================================================

TEST(DataTransfer, Gather)
{
    // Strided source (interleaved positions)
    std::vector<InterleavedVertex> verts = {
        {{1,2,3}, {0,1,0}, {0.0f, 0.0f}},
        {{4,5,6}, {0,0,1}, {0.5f, 0.5f}},
        {{7,8,9}, {1,0,0}, {1.0f, 1.0f}},
    };
    strided_span<const Vec3> stridedSrc(
        &verts[0].position, 3, sizeof(InterleavedVertex));

    std::vector<Vec3> dst(3);
    DataTransfer::gather(stridedSrc, span<Vec3>(dst));
    EXPECT_EQ(dst[0], (Vec3{1,2,3}));
    EXPECT_EQ(dst[1], (Vec3{4,5,6}));
    EXPECT_EQ(dst[2], (Vec3{7,8,9}));

    // Different field (normals)
    strided_span<const Vec3> normalSrc(
        &verts[0].normal, 3, sizeof(InterleavedVertex));
    std::vector<Vec3> nDst(3);
    DataTransfer::gather(normalSrc, span<Vec3>(nDst));
    EXPECT_EQ(nDst[0], (Vec3{0,1,0}));

    // Contiguous fast path (stride == sizeof)
    std::vector<float> fdata = {1, 2, 3, 4, 5};
    strided_span<const float> contiguousSrc{span<const float>(fdata.data(), fdata.size())};
    std::vector<float> fDst(5, 0);
    DataTransfer::gather(contiguousSrc, span<float>(fDst));
    for (size_t i = 0; i < 5; ++i)
        EXPECT_FLOAT_EQ(fDst[i], fdata[i]);

    // Empty source is a no-op
    strided_span<const float> empty;
    std::vector<float> sentinel(1, 99.0f);
    DataTransfer::gather(empty, span<float>(sentinel));
    EXPECT_FLOAT_EQ(sentinel[0], 99.0f);
}

// ============================================================================
// Scatter: span -> strided_span
// ============================================================================

TEST(DataTransfer, Scatter)
{
    // Scatter positions into interleaved buffer
    std::vector<InterleavedVertex> verts(3);
    std::vector<Vec3> positions = {{10,20,30}, {40,50,60}, {70,80,90}};
    strided_span<Vec3> posDst(&verts[0].position, 3, sizeof(InterleavedVertex));
    DataTransfer::scatter(span<const Vec3>(positions.data(), positions.size()), posDst);
    EXPECT_EQ(verts[0].position, (Vec3{10,20,30}));
    EXPECT_EQ(verts[2].position, (Vec3{70,80,90}));

    // Scatter texcoords into same buffer
    std::vector<Vec2> uvs = {{0.1f, 0.2f}, {0.3f, 0.4f}, {0.5f, 0.6f}};
    strided_span<Vec2> uvDst(&verts[0].texcoord, 3, sizeof(InterleavedVertex));
    DataTransfer::scatter(span<const Vec2>(uvs.data(), uvs.size()), uvDst);
    EXPECT_EQ(verts[0].texcoord, (Vec2{0.1f, 0.2f}));
    EXPECT_EQ(verts[2].texcoord, (Vec2{0.5f, 0.6f}));

    // Empty source is a no-op
    verts[0].position = {99, 99, 99};
    span<const Vec3> emptySrc(static_cast<const Vec3*>(nullptr), std::size_t(0));
    DataTransfer::scatter(emptySrc, posDst);
    EXPECT_EQ(verts[0].position, (Vec3{99, 99, 99}));
}

// ============================================================================
// Copy: span -> span
// ============================================================================

TEST(DataTransfer, Copy)
{
    std::vector<float> src = {1, 2, 3, 4};
    std::vector<float> dst(4, 0);
    DataTransfer::copy(span<const float>(src.data(), src.size()), span<float>(dst));
    for (size_t i = 0; i < 4; ++i)
        EXPECT_FLOAT_EQ(dst[i], src[i]);

    // Empty source is a no-op
    std::vector<float> sentinel(1, 42.0f);
    span<const float> empty(static_cast<const float*>(nullptr), std::size_t(0));
    DataTransfer::copy(empty, span<float>(sentinel));
    EXPECT_FLOAT_EQ(sentinel[0], 42.0f);
}

// ============================================================================
// StridedCopy: strided_span -> strided_span
// ============================================================================

TEST(DataTransfer, StridedCopy)
{
    // Different strides: InterleavedVertex(32) -> SmallVertex(24)
    std::vector<InterleavedVertex> srcVerts = {
        {{1,2,3}, {0,0,0}, {0,0}},
        {{4,5,6}, {0,0,0}, {0,0}},
    };
    struct SmallVertex { Vec3 pos; Vec3 nrm; };
    std::vector<SmallVertex> dstVerts(2);

    strided_span<const Vec3> src(&srcVerts[0].position, 2, sizeof(InterleavedVertex));
    strided_span<Vec3> dst(&dstVerts[0].pos, 2, sizeof(SmallVertex));
    DataTransfer::stridedCopy(src, dst);
    EXPECT_EQ(dstVerts[0].pos, (Vec3{1,2,3}));
    EXPECT_EQ(dstVerts[1].pos, (Vec3{4,5,6}));

    // Both contiguous (fast path)
    std::vector<float> fsrc = {1, 2, 3};
    std::vector<float> fdst(3, 0);
    strided_span<const float> srcS(span<const float>(fsrc.data(), fsrc.size()));
    strided_span<float> dstS{span<float>(fdst)};
    DataTransfer::stridedCopy(srcS, dstS);
    for (size_t i = 0; i < 3; ++i)
        EXPECT_FLOAT_EQ(fdst[i], fsrc[i]);
}

// ============================================================================
// Round-trip: scatter then gather
// ============================================================================

TEST(DataTransfer, RoundTrip)
{
    std::vector<Vec3> original = {{1,2,3}, {4,5,6}, {7,8,9}};
    std::vector<InterleavedVertex> verts(3);

    strided_span<Vec3> dst(&verts[0].position, 3, sizeof(InterleavedVertex));
    DataTransfer::scatter(span<const Vec3>(original.data(), original.size()), dst);

    std::vector<Vec3> recovered(3);
    strided_span<const Vec3> src(&verts[0].position, 3, sizeof(InterleavedVertex));
    DataTransfer::gather(src, span<Vec3>(recovered));

    for (size_t i = 0; i < 3; ++i)
        EXPECT_EQ(recovered[i], original[i]);
}