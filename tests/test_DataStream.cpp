#include "DataStream.h"
#include "VertexStream.h"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

using ZF::Container::DataStream;
using ZF::Container::DataStreamLayout;
using ZF::RHI::VertexStream;
using ZF::RHI::VertexStreamLayout;

// ============================================================================
// Helper types
// ============================================================================

namespace {

struct Vec2 { float x, y; };
struct Vec3 { float x, y, z; };
struct Vec4 { float x, y, z, w; };
struct Color4 { uint8_t r, g, b, a; };

DataStreamLayout makeLayout(uint32_t componentCount, uint32_t componentSize)
{
    return {componentCount * componentSize, componentCount, componentSize};
}

DataStreamLayout vec2Layout()   { return makeLayout(2, sizeof(float)); }
DataStreamLayout vec3Layout()   { return makeLayout(3, sizeof(float)); }
DataStreamLayout vec4Layout()   { return makeLayout(4, sizeof(float)); }
DataStreamLayout color4Layout() { return makeLayout(4, sizeof(uint8_t)); }

} // anonymous namespace

// ============================================================================
// Construction (default, named, move construct, move assign)
// ============================================================================

TEST(DataStream, Construction)
{
    // Default
    DataStream s;
    EXPECT_TRUE(s.isEmpty());
    EXPECT_EQ(s.getByteSize(), 0u);
    EXPECT_EQ(s.getElementCount(), 0u);
    EXPECT_TRUE(s.getName().empty());

    // Named with layout
    DataStream named("POSITION", vec3Layout());
    EXPECT_EQ(named.getName(), "POSITION");
    EXPECT_EQ(named.getLayout().mStride, sizeof(Vec3));
    EXPECT_EQ(named.getLayout().mComponentCount, 3u);
    EXPECT_EQ(named.getLayout().mComponentSize, sizeof(float));
    EXPECT_TRUE(named.isEmpty());

    // setName
    named.setName("RENAMED");
    EXPECT_EQ(named.getName(), "RENAMED");

    // Move construct
    named.setName("POSITION");
    Vec3 v = {1, 2, 3};
    named.assignData(&v, 1);
    DataStream moved(std::move(named));
    EXPECT_EQ(moved.getName(), "POSITION");
    EXPECT_EQ(moved.getElementCount(), 1u);
    EXPECT_FLOAT_EQ(moved.asSpan<Vec3>()[0].x, 1.0f);

    // Move assign
    DataStream target;
    target = std::move(moved);
    EXPECT_EQ(target.getName(), "POSITION");
    EXPECT_EQ(target.getElementCount(), 1u);
    EXPECT_FLOAT_EQ(target.asSpan<Vec3>()[0].x, 1.0f);

    // VertexStream is alias for DataStream
    static_assert(std::is_same<VertexStream, DataStream>::value, "");
}

// ============================================================================
// assignData (pointer+count, replace, empty)
// ============================================================================

TEST(DataStream, AssignData)
{
    DataStream s("POS", vec3Layout());

    // Pointer + count
    Vec3 data[] = {{1,0,0}, {0,1,0}};
    s.assignData(data, 2);
    EXPECT_EQ(s.getElementCount(), 2u);
    EXPECT_EQ(s.getByteSize(), 2 * sizeof(Vec3));
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 1.0f);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[1].y, 1.0f);

    // From container via data()+size()
    std::vector<Vec3> vec = {{10,20,30}, {40,50,60}, {70,80,90}};
    s.assignData(vec.data(), vec.size());
    EXPECT_EQ(s.getElementCount(), 3u);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[2].z, 90.0f);

    // Replace existing data
    Vec3 single = {99, 99, 99};
    s.assignData(&single, 1);
    EXPECT_EQ(s.getElementCount(), 1u);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 99.0f);

    // Assign zero count clears data
    s.assignData(static_cast<const Vec3*>(nullptr), 0);
    EXPECT_TRUE(s.isEmpty());
}

// ============================================================================
// appendData
// ============================================================================

TEST(DataStream, AppendData)
{
    DataStream s("POS", vec3Layout());

    // Append to empty
    Vec3 batch1[] = {{1,0,0}};
    s.appendData(batch1, 1);
    EXPECT_EQ(s.getElementCount(), 1u);

    // Append more
    Vec3 batch2[] = {{0,1,0}, {0,0,1}};
    s.appendData(batch2, 2);
    EXPECT_EQ(s.getElementCount(), 3u);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 1.0f);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[1].y, 1.0f);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[2].z, 1.0f);

    // Append zero count is a no-op
    s.appendData(static_cast<const Vec3*>(nullptr), 0);
    EXPECT_EQ(s.getElementCount(), 3u);

    // Multiple single-element appends
    DataStream s2("IDX", {sizeof(uint32_t), 1, sizeof(uint32_t)});
    for (uint32_t i = 0; i < 5; ++i)
        s2.appendData(&i, 1);
    EXPECT_EQ(s2.getElementCount(), 5u);
    EXPECT_EQ(s2.asSpan<uint32_t>()[4], 4u);
}

// ============================================================================
// updateData
// ============================================================================

TEST(DataStream, UpdateData)
{
    DataStream s("POS", vec3Layout());
    Vec3 data[4] = {{1,0,0}, {0,1,0}, {0,0,1}, {1,1,1}};
    s.assignData(data, 4);

    // Update single element in the middle
    Vec3 updated = {9,9,9};
    s.updateData(1, &updated, 1);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 1.0f);  // unchanged
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[1].x, 9.0f);  // updated
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[2].z, 1.0f);  // unchanged

    // Update multiple contiguous elements
    Vec3 patch[] = {{50,50,50}, {60,60,60}};
    s.updateData(2, patch, 2);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[2].x, 50.0f);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[3].x, 60.0f);

    // Update first and last
    Vec3 first = {100,0,0};
    s.updateData(0, &first, 1);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 100.0f);
    Vec3 last = {200,0,0};
    s.updateData(3, &last, 1);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[3].x, 200.0f);

    // Update with zero count is a no-op
    s.updateData(0, static_cast<const Vec3*>(nullptr), 0);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 100.0f);
}

// ============================================================================
// Data access (asSpan mutable/const, getData, getByteSize, isEmpty)
// ============================================================================

TEST(DataStream, DataAccess)
{
    DataStream s("POS", vec3Layout());
    EXPECT_TRUE(s.isEmpty());

    Vec3 data[] = {{1,2,3}, {4,5,6}};
    s.assignData(data, 2);
    EXPECT_FALSE(s.isEmpty());
    EXPECT_EQ(s.getElementCount(), 2u);
    EXPECT_EQ(s.getByteSize(), 2 * sizeof(Vec3));

    // asSpan mutable — write through modifies the stream
    auto view = s.asSpan<Vec3>();
    static_assert(std::is_same<decltype(view), ZF::span<Vec3>>::value, "");
    view[0].x = 99.0f;
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 99.0f);

    // asSpan const
    const DataStream& cs = s;
    auto cview = cs.asSpan<Vec3>();
    static_assert(std::is_same<decltype(cview), ZF::span<const Vec3>>::value, "");
    EXPECT_FLOAT_EQ(cview[1].y, 5.0f);

    // Iterate
    float sumZ = 0;
    for (const Vec3& v : s.asSpan<Vec3>()) sumZ += v.z;
    EXPECT_FLOAT_EQ(sumZ, 9.0f);  // 3 + 6

    // Type-erased access (for GPU upload)
    const void* rawPtr = s.getData();
    EXPECT_NE(rawPtr, nullptr);
    Vec3 roundTrip;
    std::memcpy(&roundTrip, rawPtr, sizeof(Vec3));
    EXPECT_FLOAT_EQ(roundTrip.x, 99.0f);

    // Mutable getData
    void* mutPtr = s.getData();
    Vec3 newVal = {7,8,9};
    std::memcpy(mutPtr, &newVal, sizeof(Vec3));
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 7.0f);
}

// ============================================================================
// Capacity (clear, reserve)
// ============================================================================

TEST(DataStream, Capacity)
{
    DataStream s("POS", vec3Layout());
    Vec3 v = {1,2,3};
    s.assignData(&v, 1);
    EXPECT_FALSE(s.isEmpty());

    // Clear
    s.clear();
    EXPECT_TRUE(s.isEmpty());
    EXPECT_EQ(s.getElementCount(), 0u);
    EXPECT_EQ(s.getByteSize(), 0u);

    // Reserve does not change element count
    s.reserveElements(100);
    EXPECT_TRUE(s.isEmpty());
    EXPECT_EQ(s.getElementCount(), 0u);

    // But subsequent assigns within capacity work
    s.assignData(&v, 1);
    EXPECT_EQ(s.getElementCount(), 1u);
}

// ============================================================================
// Clone
// ============================================================================

TEST(DataStream, Clone)
{
    DataStream s("POS", vec3Layout());
    Vec3 data[] = {{1,2,3}, {4,5,6}};
    s.assignData(data, 2);

    DataStream c = s.clone();
    EXPECT_EQ(c.getName(), "POS");
    EXPECT_EQ(c.getElementCount(), 2u);
    EXPECT_EQ(c.getLayout().mStride, s.getLayout().mStride);
    EXPECT_NE(c.getData(), s.getData());  // deep copy
    EXPECT_FLOAT_EQ(c.asSpan<Vec3>()[1].y, 5.0f);

    // Modify original — clone is unaffected
    Vec3 newV = {9,9,9};
    s.assignData(&newV, 1);
    EXPECT_FLOAT_EQ(s.asSpan<Vec3>()[0].x, 9.0f);
    EXPECT_FLOAT_EQ(c.asSpan<Vec3>()[0].x, 1.0f);
}

// ============================================================================
// Different element types
// ============================================================================

TEST(DataStream, DifferentElementTypes)
{
    // Vec2
    DataStream uvs("UV", vec2Layout());
    Vec2 uvData[] = {{0,0}, {1,0}, {0.5f, 1}};
    uvs.assignData(uvData, 3);
    EXPECT_EQ(uvs.getElementCount(), 3u);
    EXPECT_FLOAT_EQ(uvs.asSpan<Vec2>()[2].x, 0.5f);

    // Vec4
    DataStream tangents("TANGENT", vec4Layout());
    Vec4 tData[] = {{1,0,0,1}, {0,1,0,-1}};
    tangents.assignData(tData, 2);
    EXPECT_FLOAT_EQ(tangents.asSpan<Vec4>()[1].w, -1.0f);

    // Color4 (uint8_t components)
    DataStream colors("COLOR", color4Layout());
    Color4 cData[] = {{255, 128, 0, 255}, {0, 64, 128, 200}};
    colors.assignData(cData, 2);
    EXPECT_EQ(colors.asSpan<Color4>()[0].r, 255);
    EXPECT_EQ(colors.asSpan<Color4>()[1].a, 200);

    // uint32 index buffer
    DataStreamLayout indexLayout = {sizeof(uint32_t), 1, sizeof(uint32_t)};
    DataStream indices("INDEX", indexLayout);
    uint32_t idx[] = {0, 1, 2, 2, 3, 0};
    indices.assignData(idx, 6);
    EXPECT_EQ(indices.getElementCount(), 6u);
    EXPECT_EQ(indices.asSpan<uint32_t>()[3], 2u);

    // Raw byte blob
    DataStreamLayout byteLayout = {1, 1, 1};
    DataStream blob("RAW", byteLayout);
    uint8_t raw[] = {0xDE, 0xAD, 0xBE, 0xEF};
    blob.assignData(raw, 4);
    EXPECT_EQ(blob.getByteSize(), 4u);
    EXPECT_EQ(blob.asSpan<uint8_t>()[0], 0xDE);
    EXPECT_EQ(blob.asSpan<uint8_t>()[3], 0xEF);
}

// ============================================================================
// Vertex semantics
// ============================================================================

TEST(DataStream, Semantics)
{
    using namespace ZF::RHI;
    EXPECT_STREQ(VertexSemantic::Position, "POSITION");
    EXPECT_STREQ(VertexSemantic::Normal, "NORMAL");
    EXPECT_STREQ(VertexSemantic::Color, "COLOR");
    EXPECT_STREQ(VertexSemantic::TexCoord, "COORD");
    EXPECT_STREQ(VertexSemantic::Index, "INDEX");
}