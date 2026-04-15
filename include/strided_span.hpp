/**
 * @file strided_span.hpp
 * @brief A C++14-compatible strided (non-contiguous) view over typed elements.
 *
 * Companion to span.hpp.  While span<T> models a contiguous view (iterator is
 * a raw pointer), strided_span<T> models a view where consecutive logical
 * elements are separated by a fixed byte stride.  This is the natural
 * abstraction for AOS (Array of Structures) field extraction -- e.g. reading
 * all positions from an interleaved vertex buffer where each vertex is 48
 * bytes wide but the position field is only 12 bytes.
 *
 * When byte_stride == sizeof(T), strided_span degenerates to a contiguous
 * layout (though its iterator is still a custom type, not a raw pointer).
 *
 * @note Unlike span, strided_span does NOT provide a `data()` method that
 *       returns `T*`, because the elements are not necessarily contiguous.
 *       Use `byte_data()` to obtain the underlying raw byte pointer, or
 *       access elements via operator[], at(), or iterators.
 */

#pragma once

#include "span.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <type_traits>

namespace ZF {

// ============================================================================
// strided_span -- A non-owning, strided view over typed elements
// ============================================================================

/**
 * @brief A non-owning, strided view over elements of type T in a byte buffer.
 *
 * Iterator category: RandomAccessIterator (but NOT contiguous).
 *
 * @tparam ElementType Element type. Must be an object type, complete, and
 *                     non-abstract.
 */
template <typename ElementType>
class strided_span {
    static_assert(std::is_object<ElementType>::value,
                  "ElementType must be an object type (not a reference or void)");
    static_assert(!std::is_abstract<ElementType>::value,
                  "ElementType cannot be an abstract class type");

public:
    // ---- Type aliases ----

    using element_type    = ElementType;                                ///< The element type.
    using value_type      = typename std::remove_cv<ElementType>::type; ///< The element type without cv-qualifiers.
    using size_type       = std::size_t;                                ///< Unsigned integer type for sizes.
    using difference_type = std::ptrdiff_t;                             ///< Signed integer type for pointer differences.
    using pointer         = element_type*;                              ///< Pointer to element.
    using const_pointer   = const element_type*;                        ///< Pointer to const element.
    using reference       = element_type&;                              ///< Reference to element.
    using const_reference = const element_type&;                        ///< Reference to const element.

    // ---- Iterator (custom, stride-aware) ----

    /**
     * @brief Random-access iterator that advances by a fixed byte stride.
     *
     * Unlike span's raw-pointer iterator, this iterator stores both a byte
     * pointer and a stride.  Each increment/decrement moves the byte pointer
     * by @c mStride bytes instead of @c sizeof(ElementType).
     */
    class iterator {
    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type        = typename std::remove_cv<ElementType>::type;
        using difference_type   = std::ptrdiff_t;
        using pointer           = ElementType*;
        using reference         = ElementType&;

        constexpr iterator() noexcept = default;
        constexpr iterator(uint8_t* base, size_type stride) noexcept
            : mPtr(base), mStride(stride) {}

        constexpr reference operator*()  const noexcept { return *reinterpret_cast<ElementType*>(mPtr); }
        constexpr pointer   operator->() const noexcept { return  reinterpret_cast<ElementType*>(mPtr); }

        constexpr reference operator[](difference_type n) const noexcept {
            return *reinterpret_cast<ElementType*>(mPtr + n * static_cast<difference_type>(mStride));
        }

        iterator& operator++()    noexcept { mPtr += mStride; return *this; }
        iterator  operator++(int) noexcept { auto tmp = *this; ++(*this); return tmp; }
        iterator& operator--()    noexcept { mPtr -= mStride; return *this; }
        iterator  operator--(int) noexcept { auto tmp = *this; --(*this); return tmp; }

        iterator& operator+=(difference_type n) noexcept {
            mPtr += n * static_cast<difference_type>(mStride);
            return *this;
        }
        iterator& operator-=(difference_type n) noexcept {
            mPtr -= n * static_cast<difference_type>(mStride);
            return *this;
        }

        friend constexpr iterator operator+(iterator it, difference_type n) noexcept {
            it += n; return it;
        }
        friend constexpr iterator operator+(difference_type n, iterator it) noexcept {
            it += n; return it;
        }
        friend constexpr iterator operator-(iterator it, difference_type n) noexcept {
            it -= n; return it;
        }
        friend constexpr difference_type operator-(const iterator& a, const iterator& b) noexcept {
            return (a.mPtr - b.mPtr) / static_cast<difference_type>(a.mStride);
        }

        friend constexpr bool operator==(const iterator& a, const iterator& b) noexcept { return a.mPtr == b.mPtr; }
        friend constexpr bool operator!=(const iterator& a, const iterator& b) noexcept { return a.mPtr != b.mPtr; }
        friend constexpr bool operator< (const iterator& a, const iterator& b) noexcept { return a.mPtr <  b.mPtr; }
        friend constexpr bool operator<=(const iterator& a, const iterator& b) noexcept { return a.mPtr <= b.mPtr; }
        friend constexpr bool operator> (const iterator& a, const iterator& b) noexcept { return a.mPtr >  b.mPtr; }
        friend constexpr bool operator>=(const iterator& a, const iterator& b) noexcept { return a.mPtr >= b.mPtr; }

    private:
        uint8_t*  mPtr    = nullptr;
        size_type mStride = 0;
    };

    using const_iterator         = iterator;                              ///< Const iterator (same as iterator for const ElementType).
    using reverse_iterator       = std::reverse_iterator<iterator>;       ///< Reverse iterator type.
    using const_reverse_iterator = std::reverse_iterator<const_iterator>; ///< Const reverse iterator type.

    // ---- Constructors ----

    /**
     * @brief Default constructor. Creates an empty view.
     */
    constexpr strided_span() noexcept = default;

    /**
     * @brief Construct from a raw base pointer, element count, and byte stride.
     * @param base        Pointer to the first element.
     * @param count       Number of elements.
     * @param byte_stride Byte distance between consecutive elements.
     */
    strided_span(void* base, size_type count, size_type byte_stride) noexcept
        : mBase(static_cast<uint8_t*>(base))
        , mCount(count)
        , mByteStride(byte_stride)
    {
        validate_args(base, count, byte_stride);
    }

    /**
     * @brief Construct from a const base pointer, element count, and byte stride.
     *
     * Only available when ElementType is const-qualified.
     *
     * @param base        Pointer to the first element.
     * @param count       Number of elements.
     * @param byte_stride Byte distance between consecutive elements.
     */
    strided_span(const void* base, size_type count, size_type byte_stride) noexcept
        : mBase(const_cast<uint8_t*>(static_cast<const uint8_t*>(base)))
        , mCount(count)
        , mByteStride(byte_stride)
    {
        static_assert(std::is_const<ElementType>::value,
                      "strided_span from const pointer requires const element type");
        validate_args(base, count, byte_stride);
    }

    /**
     * @brief Construct from a contiguous span<ElementType>.
     *
     * The resulting strided_span has byte_stride == sizeof(ElementType), i.e.
     * a contiguous layout.  Explicit to prevent accidental implicit conversion.
     *
     * @param contiguous The source contiguous span.
     */
    explicit strided_span(span<ElementType> contiguous) noexcept
        : mBase(const_cast<uint8_t*>(
              reinterpret_cast<const uint8_t*>(contiguous.data())))
        , mCount(contiguous.size())
        , mByteStride(sizeof(ElementType))
    {}

    /// @brief Copy constructor. Shallow copy (non-owning).
    constexpr strided_span(const strided_span& other) noexcept = default;

    ~strided_span() noexcept = default;

    /// @brief Copy assignment. Shallow copy (non-owning).
    strided_span& operator=(const strided_span& other) noexcept = default;

    // ---- Subviews ----

    /**
     * @brief Return a sub-view of the first @p count elements.
     * @param count Number of elements.
     * @return A strided_span over the first count elements.
     */
    strided_span first(size_type count) const noexcept
    {
        assert(count <= mCount && "first(count): count out of range");
        return {mBase, count, mByteStride};
    }

    /**
     * @brief Return a sub-view of the last @p count elements.
     * @param count Number of elements.
     * @return A strided_span over the last count elements.
     */
    strided_span last(size_type count) const noexcept
    {
        assert(count <= mCount && "last(count): count out of range");
        return {mBase + (mCount - count) * mByteStride, count, mByteStride};
    }

    /**
     * @brief Return a sub-view starting at @p offset.
     * @param offset Starting element index.
     * @param count  Number of elements (default: remainder).
     * @return A strided_span over the specified sub-range.
     */
    static constexpr size_type npos = SIZE_MAX;

    strided_span subspan(size_type offset,
                        size_type count = npos) const noexcept
    {
        const size_type actualCount =
            (count == npos) ? mCount - offset : count;
        assert(offset <= mCount &&
               offset + actualCount <= mCount &&
               "subspan(offset, count): out of range");
        return {mBase + offset * mByteStride, actualCount, mByteStride};
    }

    // ---- Observers ----

    /**
     * @brief Return the number of elements in the view.
     * @return Number of elements.
     */
    constexpr size_type size() const noexcept { return mCount; }

    /**
     * @brief Return the total size of the viewed elements in bytes (packed).
     *
     * This returns size() * sizeof(ElementType), i.e. the number of bytes
     * the elements would occupy if laid out contiguously.  It does NOT
     * account for stride gaps between elements.
     *
     * @return size() * sizeof(ElementType).
     */
    constexpr size_type size_bytes() const noexcept
    {
        return mCount * sizeof(element_type);
    }

    /**
     * @brief Return the number of elements as a signed integer.
     * @return static_cast<difference_type>(size()).
     */
    constexpr difference_type ssize() const noexcept
    {
        return static_cast<difference_type>(mCount);
    }

    /**
     * @brief Check whether the view is empty.
     * @return True if size() == 0.
     */
    constexpr bool empty() const noexcept { return mCount == 0; }

    /**
     * @brief Return the byte stride between consecutive elements.
     * @return Byte distance from the start of one element to the next.
     */
    constexpr size_type byte_stride() const noexcept { return mByteStride; }

    /**
     * @brief Check whether the layout is contiguous (byte_stride == sizeof(ElementType)).
     * @return True if elements are tightly packed.
     */
    constexpr bool is_contiguous() const noexcept { return mByteStride == sizeof(ElementType); }

    /**
     * @brief Return a pointer to the underlying raw byte base.
     *
     * Unlike span::data() which returns a typed pointer, strided_span
     * exposes only the byte-level base, because elements are not
     * necessarily contiguous.
     *
     * @return Pointer to the first byte of the first element.
     */
    uint8_t*       byte_data()       noexcept { return mBase; }

    /// @copydoc byte_data()
    const uint8_t* byte_data() const noexcept { return mBase; }

    // ---- Element access ----

    /**
     * @brief Access element at @p idx (unchecked in Release, assert in Debug).
     * @param idx Zero-based element index.
     * @return Reference to the element.
     */
    reference operator[](size_type idx) const noexcept
    {
        assert(idx < mCount && "operator[]: index out of range");
        return *reinterpret_cast<ElementType*>(mBase + idx * mByteStride);
    }

    /**
     * @brief Access element at @p idx with bounds checking.
     * @param idx Zero-based element index.
     * @return Reference to the element.
     * @throws std::out_of_range if idx >= size().
     */
    reference at(size_type idx) const
    {
        if (idx >= mCount) {
            throw std::out_of_range("strided_span::at(): index out of range");
        }
        return *reinterpret_cast<ElementType*>(mBase + idx * mByteStride);
    }

    /**
     * @brief Access the first element.
     * @return Reference to the first element.
     * @pre !empty()
     */
    reference front() const noexcept
    {
        assert(!empty() && "front(): span is empty");
        return *reinterpret_cast<ElementType*>(mBase);
    }

    /**
     * @brief Access the last element.
     * @return Reference to the last element.
     * @pre !empty()
     */
    reference back() const noexcept
    {
        assert(!empty() && "back(): span is empty");
        return *reinterpret_cast<ElementType*>(mBase + (mCount - 1) * mByteStride);
    }

    // ---- Iterators ----

    iterator begin() const noexcept { return {mBase, mByteStride}; }
    iterator end() const noexcept { return {mBase + mCount * mByteStride, mByteStride}; }
    reverse_iterator rbegin() const noexcept { return reverse_iterator(end()); }
    reverse_iterator rend() const noexcept { return reverse_iterator(begin()); }
    constexpr const_iterator cbegin() const noexcept { return begin(); }
    constexpr const_iterator cend() const noexcept { return end(); }
    const_reverse_iterator crbegin() const noexcept { return const_reverse_iterator(cend()); }
    const_reverse_iterator crend() const noexcept { return const_reverse_iterator(cbegin()); }

private:
    static void validate_args(const void* base, size_type count, size_type byte_stride) noexcept
    {
        assert((base != nullptr || count == 0) &&
               "strided_span: null base with non-zero count");
        assert(byte_stride >= sizeof(ElementType) &&
               "strided_span: byte_stride must be >= sizeof(ElementType)");
        assert((count == 0 ||
                reinterpret_cast<std::uintptr_t>(base) % alignof(ElementType) == 0) &&
               "strided_span: base is not properly aligned for ElementType");
    }

    uint8_t*  mBase       = nullptr;
    size_type mCount      = 0;
    size_type mByteStride = 0;
};

// ============================================================================
// make_strided_span -- Factory for AOS field extraction
// ============================================================================

/**
 * @brief Create a strided_span that views a specific field across an array of structures.
 *
 * Automatically deduces element type, byte stride, and base pointer from
 * the container and member pointer, eliminating manual pointer arithmetic.
 * Const-ness is propagated from the container.
 *
 * @tparam Container Contiguous container of structs (e.g. std::vector<Vertex>).
 * @tparam Struct    Struct type (deduced from member pointer).
 * @tparam Field     Field type (deduced from member pointer).
 * @param  container The source contiguous container.
 * @param  member    Pointer-to-member for the field to extract.
 * @return strided_span over the selected field.
 *
 * Example:
 * @code
 *   struct Vertex {
 *       Vec3 position;
 *       Vec3 normal;
 *       Vec2 texcoord;
 *   };
 *
 *   std::vector<Vertex> verts = { ... };
 *   auto pos = make_strided_span(verts, &Vertex::position);  // strided_span<Vec3>
 *   auto nrm = make_strided_span(verts, &Vertex::normal);    // strided_span<Vec3>
 *   auto uv  = make_strided_span(verts, &Vertex::texcoord);  // strided_span<Vec2>
 *
 *   const auto& cverts = verts;
 *   auto cpos = make_strided_span(cverts, &Vertex::position); // strided_span<const Vec3>
 * @endcode
 */
template <typename Struct, typename Field>
strided_span<Field> make_strided_span(Struct* base, std::size_t count,
                                     Field Struct::* member)
{
    if (count == 0) return {};
    return {&(base[0].*member), count, sizeof(Struct)};
}

/// @overload For const data, returns strided_span<const Field>.
template <typename Struct, typename Field>
strided_span<const Field> make_strided_span(const Struct* base, std::size_t count,
                                           Field Struct::* member)
{
    if (count == 0) return {};
    return {&(base[0].*member), count, sizeof(Struct)};
}

/// @overload Accepts any contiguous container with `data()` and `size()`.
template <typename Container, typename Struct, typename Field>
auto make_strided_span(Container& container, Field Struct::* member)
    -> decltype(make_strided_span(container.data(), container.size(), member))
{
    return make_strided_span(container.data(), container.size(), member);
}

} // namespace ZF
