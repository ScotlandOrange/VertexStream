#pragma once

#include "span.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace ZF 
{
namespace Container 
{

// ============================================================================
// Storage policies
//
// A storage policy models a contiguous byte buffer. Any type that satisfies
// the following interface can be used as a storage backend for BasicDataStream:
//
//   uint8_t*       data()       noexcept;
//   const uint8_t* data() const noexcept;
//   size_t         size() const noexcept;
//   bool           empty() const noexcept;
//   void           resize(size_t newSize);
//   void           reserve(size_t capacity);
//   void           clear() noexcept;
//
// The policy is injected as a compile-time template parameter, so there is
// zero runtime overhead compared to using std::vector directly.
// ============================================================================

// Default storage policy: heap-allocated, growable, backed by std::vector.
struct VectorStorage {
    uint8_t*       data()       noexcept { return mData.data(); }
    const uint8_t* data() const noexcept { return mData.data(); }
    size_t         size() const noexcept { return mData.size(); }
    bool           empty() const noexcept { return mData.empty(); }
    void           resize(size_t n)       { mData.resize(n); }
    void           reserve(size_t n)      { mData.reserve(n); }
    void           clear() noexcept       { mData.clear(); }

private:
    std::vector<uint8_t> mData;
};

// Describes the memory layout of elements within a DataStream.
struct DataStreamLayout {
    uint32_t mStride         = 0; // Bytes per element (e.g., 12 for vec3)
    uint32_t mComponentCount = 0; // Scalar components per element (e.g., 3 for vec3)
    uint32_t mComponentSize  = 0; // Bytes per scalar component (e.g., 4 for float)
};

// A type-erased, contiguous byte buffer for one named attribute stream.
//
// Design:
//   - Generic: works for vertex attributes, index buffers, bone weights,
//     particle data, or any structured trivially-copyable data.
//   - CPU-side only. GPU upload is the caller's responsibility.
//   - Type-erased storage: callers needing raw upload use getData() + getByteSize().
//   - Typed access via asSpan<T>() returning ZF::span<T>, whose iterators are
//     raw T* pointers -- matching bare pointer traversal speed.
//   - Not thread-safe. Callers must synchronize externally when needed.
//   - Storage backend is a compile-time policy (template parameter).
//     Swap in a custom policy to control allocation strategy.
//   - Only trivially-copyable types are supported (enforced at compile time).
//
// Movable, non-copyable. Use clone() for explicit deep copies.
template <typename Storage = VectorStorage>
class BasicDataStream {
public:
    using StorageType = Storage;

    BasicDataStream() = default;
    BasicDataStream(std::string name, DataStreamLayout layout);

    ~BasicDataStream() = default;

    BasicDataStream(BasicDataStream&&) noexcept = default;
    BasicDataStream& operator=(BasicDataStream&&) noexcept = default;

    BasicDataStream(const BasicDataStream&) = delete;
    BasicDataStream& operator=(const BasicDataStream&) = delete;

    // -- Type-erased access (for GPU upload, serialization, etc.) --

    const void* getData() const noexcept;
    void*       getData() noexcept;
    size_t      getByteSize() const noexcept;
    bool        isEmpty() const noexcept;

    // -- Metadata --

    const std::string&       getName() const noexcept;
    const DataStreamLayout&  getLayout() const noexcept;
    size_t                   getElementCount() const noexcept;

    void setName(std::string name);

    // -- Typed data mutation --

    // Replace all data. sizeof(T) must equal layout stride.
    template <typename T>
    void assignData(const T* src, size_t count);

    // Append elements. sizeof(T) must equal layout stride.
    template <typename T>
    void appendData(const T* src, size_t count);

    // Overwrite elements in [elementOffset, elementOffset + count).
    template <typename T>
    void updateData(size_t elementOffset, const T* src, size_t count);

    // -- Typed span access (iterator = T*, raw-pointer speed) --

    template <typename T>
    ZF::span<const T> asSpan() const noexcept;

    template <typename T>
    ZF::span<T> asSpan() noexcept;

    // -- Capacity --

    void   clear() noexcept;
    void   reserveElements(size_t count);

    // -- Deep copy --

    BasicDataStream clone() const;

private:
    std::string      mName;
    DataStreamLayout mLayout{};
    Storage          mStorage;
};

// ===========================================================================
// Inline / template implementation
// ===========================================================================

template <typename Storage>
BasicDataStream<Storage>::BasicDataStream(std::string name, DataStreamLayout layout)
    : mName(std::move(name))
    , mLayout(layout)
{
    assert(mLayout.mStride > 0 && "Layout stride must be positive");
    assert(mLayout.mComponentCount > 0 && "Layout componentCount must be positive");
    assert(mLayout.mComponentSize > 0 && "Layout componentSize must be positive");
    assert(mLayout.mStride == mLayout.mComponentCount * mLayout.mComponentSize &&
           "stride must equal componentCount * componentSize");
}

template <typename Storage>
const void* BasicDataStream<Storage>::getData() const noexcept {
    return mStorage.data();
}

template <typename Storage>
void* BasicDataStream<Storage>::getData() noexcept {
    return mStorage.data();
}

template <typename Storage>
size_t BasicDataStream<Storage>::getByteSize() const noexcept {
    return mStorage.size();
}

template <typename Storage>
bool BasicDataStream<Storage>::isEmpty() const noexcept {
    return mStorage.empty();
}

template <typename Storage>
const std::string& BasicDataStream<Storage>::getName() const noexcept {
    return mName;
}

template <typename Storage>
const DataStreamLayout& BasicDataStream<Storage>::getLayout() const noexcept {
    return mLayout;
}

template <typename Storage>
size_t BasicDataStream<Storage>::getElementCount() const noexcept {
    return mLayout.mStride > 0 ? mStorage.size() / mLayout.mStride : 0;
}

template <typename Storage>
void BasicDataStream<Storage>::setName(std::string name) {
    mName = std::move(name);
}

template <typename Storage>
void BasicDataStream<Storage>::clear() noexcept {
    mStorage.clear();
}

template <typename Storage>
void BasicDataStream<Storage>::reserveElements(size_t count) {
    assert(mLayout.mStride > 0 && "Layout must be set before reserving by element count");
    mStorage.reserve(count * mLayout.mStride);
}

template <typename Storage>
BasicDataStream<Storage> BasicDataStream<Storage>::clone() const {
    BasicDataStream result(mName, mLayout);
    result.mStorage.resize(mStorage.size());
    if (!mStorage.empty()) {
        std::memcpy(result.mStorage.data(), mStorage.data(), mStorage.size());
    }
    return result;
}

// -- Typed data mutation --

template <typename Storage>
template <typename T>
void BasicDataStream<Storage>::assignData(const T* src, size_t count) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DataStream only supports trivially copyable types");
    assert(mLayout.mStride == sizeof(T) && "sizeof(T) must match layout stride");

    const size_t totalBytes = count * sizeof(T);
    mStorage.resize(totalBytes);
    if (count > 0) {
        std::memcpy(mStorage.data(), src, totalBytes);
    }
}

template <typename Storage>
template <typename T>
void BasicDataStream<Storage>::appendData(const T* src, size_t count) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DataStream only supports trivially copyable types");
    assert(mLayout.mStride == sizeof(T) && "sizeof(T) must match layout stride");
    if (count == 0) return;

    const size_t oldSize     = mStorage.size();
    const size_t appendBytes = count * sizeof(T);
    mStorage.resize(oldSize + appendBytes);
    std::memcpy(mStorage.data() + oldSize, src, appendBytes);
}

template <typename Storage>
template <typename T>
void BasicDataStream<Storage>::updateData(size_t elementOffset, const T* src, size_t count) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DataStream only supports trivially copyable types");
    assert(mLayout.mStride == sizeof(T) && "sizeof(T) must match layout stride");
    if (count == 0) return;

    const size_t byteOffset  = elementOffset * sizeof(T);
    const size_t updateBytes = count * sizeof(T);
    assert(byteOffset + updateBytes <= mStorage.size() && "Update range out of bounds");

    std::memcpy(mStorage.data() + byteOffset, src, updateBytes);
}

// -- Typed span access --

template <typename Storage>
template <typename T>
ZF::span<const T> BasicDataStream<Storage>::asSpan() const noexcept {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DataStream only supports trivially copyable types");
    assert(mStorage.size() % sizeof(T) == 0 && "Buffer size is not a multiple of sizeof(T)");
    const size_t count = mStorage.size() / sizeof(T);
    return {reinterpret_cast<const T*>(mStorage.data()), count};
}

template <typename Storage>
template <typename T>
ZF::span<T> BasicDataStream<Storage>::asSpan() noexcept {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DataStream only supports trivially copyable types");
    assert(mStorage.size() % sizeof(T) == 0 && "Buffer size is not a multiple of sizeof(T)");
    const size_t count = mStorage.size() / sizeof(T);
    return {reinterpret_cast<T*>(mStorage.data()), count};
}

// Default instantiation: vector-backed DataStream.
using DataStream = BasicDataStream<>;
}
} // namespace ZF
