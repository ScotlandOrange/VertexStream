#pragma once

#include "span_detail.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <type_traits>

namespace ZF {

// ============================================================================
// span -- A non-owning view over a contiguous sequence of objects
// ============================================================================

/**
 * @brief A non-owning view over a contiguous sequence of objects.
 *
 * Models a dynamic-extent view similar to C++20 std::span<T>. The iterator
 * type is a raw pointer, so iteration performance is identical to manual
 * pointer arithmetic.
 *
 * @tparam ElementType The type of elements in the span.
 */
template <typename ElementType>
class span {
    static_assert(std::is_object<ElementType>::value,
                  "ElementType must be an object type (not a reference or void)");
    static_assert(detail::is_complete<ElementType>::value,
                  "ElementType must be a complete type (not a forward declaration)");
    static_assert(!std::is_abstract<ElementType>::value,
                  "ElementType cannot be an abstract class type");

    // ---- Constructor constraints (SFINAE) ----

    template <typename C>
    using require_container_ = detail::enable_if_<
        detail::is_container<C>::value &&
        detail::is_container_element_compatible<C, ElementType>::value>;

    template <typename OtherT>
    using require_compatible_element_ = detail::enable_if_<
        !std::is_same<OtherT, ElementType>::value &&
        std::is_convertible<OtherT (*)[], ElementType (*)[]>::value>;

    template <typename E>
    using require_mutable_ = detail::enable_if_<!std::is_const<E>::value>;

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
    using iterator               = pointer;                             ///< Iterator type (raw pointer for zero overhead).
    using const_iterator         = const_pointer;                       ///< Const iterator type (raw pointer for zero overhead).
    using reverse_iterator       = std::reverse_iterator<iterator>;     ///< Reverse iterator type.
    using const_reverse_iterator = std::reverse_iterator<const_iterator>; ///< Const reverse iterator type.

    // ---- Constructors ----

    /**
     * @brief Default constructor. Creates an empty span.
     */
    constexpr span() noexcept = default;

    /**
     * @brief Construct from a pointer and element count.
     * @param ptr   Pointer to the first element.
     * @param count Number of elements.
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3};
     *   span<int> s(arr, 3);
     * @endcode
     */
    constexpr span(pointer ptr, size_type count) noexcept
        : mPtr(ptr), mSize(count) {}

    /**
     * @brief Construct from a [first, last) pointer pair.
     * @param firstElem Pointer to the first element.
     * @param lastElem  Pointer past the last element (one-past-the-end is valid).
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3, 4, 5};
     *   span<int> s(arr + 1, arr + 4);  // {2, 3, 4}
     * @endcode
     */
    constexpr span(pointer firstElem, pointer lastElem) noexcept
        : mPtr(firstElem), mSize(static_cast<size_type>(lastElem - firstElem)) {}

    /**
     * @brief Construct from a C-style array.
     * @tparam N Array size (deduced).
     */
    template <std::size_t N>
    constexpr span(element_type (&arr)[N]) noexcept : mPtr(arr), mSize(N) {}

    /**
     * @brief Construct from a contiguous container.
     *
     * Accepts std::vector, std::array, or any custom container that provides:
     *   - A `data()` member returning a pointer to contiguous elements
     *     convertible to `ElementType*`.
     *   - A `size()` member returning the number of elements.
     *
     * @tparam Container Container type.
     *
     * Example with a custom container:
     * @code
     *   struct FloatBuffer {
     *       float* data() { return storage; }
     *       const float* data() const { return storage; }
     *       std::size_t size() const { return count; }
     *       float storage[64];
     *       std::size_t count = 0;
     *   };
     *
     *   FloatBuffer buf;
     *   buf.count = 3;
     *   span<float> s(buf);
     *   span<const float> cs(buf);
     * @endcode
     */
    template <typename Container, require_container_<Container&> = 0>
    constexpr span(Container& cont)
        : mPtr(detail::container_data(cont)), mSize(detail::container_size(cont)) {}

    /// @copydoc span(Container&)
    template <typename Container, require_container_<const Container&> = 0>
    constexpr span(const Container& cont)
        : mPtr(detail::container_data(cont)), mSize(detail::container_size(cont)) {}

    /// @brief Copy constructor. Shallow copy (non-owning).
    constexpr span(const span& other) noexcept = default;

    /**
     * @brief Converting constructor from a span of a compatible element type.
     * @tparam OtherElementType Element type of the source span.
     *
     * Allows implicit conversion e.g. span<int> -> span<const int>.
     */
    template <typename OtherElementType,
              require_compatible_element_<OtherElementType> = 0>
    constexpr span(const span<OtherElementType>& other) noexcept
        : mPtr(other.data()), mSize(other.size()) {}

    ~span() noexcept = default;

    /// @brief Copy assignment. Shallow copy (non-owning).
    constexpr span& operator=(const span& other) noexcept = default;

    // ---- Subviews ----

    /**
     * @brief Return a sub-span of the first @p count elements.
     * @param count Number of elements.
     * @return A span over the first count elements.
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3, 4, 5};
     *   span<int> s{arr};
     *   auto f = s.first(3);  // {1, 2, 3}
     * @endcode
     */
    constexpr span first(size_type count) const
    {
        assert(count <= size() && "first(count): count out of range");
        return {data(), count};
    }

    /**
     * @brief Return a sub-span of the last @p count elements.
     * @param count Number of elements.
     * @return A span over the last count elements.
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3, 4, 5};
     *   span<int> s{arr};
     *   auto l = s.last(3);  // {3, 4, 5}
     * @endcode
     */
    constexpr span last(size_type count) const
    {
        assert(count <= size() && "last(count): count out of range");
        return {data() + (size() - count), count};
    }

    /**
     * @brief Return a sub-span starting at @p offset.
     * @param offset Starting index.
     * @param count  Number of elements (default: npos = remainder).
     * @return A span over the specified sub-range.
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3, 4, 5};
     *   span<int> s{arr};
     *   auto mid = s.subspan(1, 3);  // {2, 3, 4}
     *   auto tail = s.subspan(2);    // {3, 4, 5} -- remainder
     * @endcode
     */
    static constexpr size_type npos = SIZE_MAX;

    constexpr span subspan(size_type offset, size_type count = npos) const
    {
        assert(offset <= size() &&
               (count == npos || offset + count <= size()) &&
               "subspan(offset, count): out of range");
        return {data() + offset,
                count == npos ? size() - offset : count};
    }

    // ---- Observers ----

    /**
     * @brief Return the number of elements in the span.
     * @return Number of elements.
     */
    constexpr size_type size() const noexcept { return mSize; }

    /**
     * @brief Return the size of the span in bytes.
     * @return size() * sizeof(ElementType).
     */
    constexpr size_type size_bytes() const noexcept
    {
        return size() * sizeof(element_type);
    }

    /**
     * @brief Return the number of elements as a signed integer.
     * @return static_cast<difference_type>(size()).
     */
    constexpr difference_type ssize() const noexcept
    {
        return static_cast<difference_type>(size());
    }

    /**
     * @brief Check whether the span is empty.
     * @return True if size() == 0.
     */
    constexpr bool empty() const noexcept { return size() == 0; }

    // ---- Element access ----

    /**
     * @brief Access element at @p idx (unchecked in Release, assert in Debug).
     * @param idx Zero-based element index.
     * @return Reference to the element.
     */
    constexpr reference operator[](size_type idx) const
    {
        assert(idx < size() && "operator[]: index out of range");
        return *(data() + idx);
    }

    /**
     * @brief Access element at @p idx with bounds checking.
     * @param idx Zero-based element index.
     * @return Reference to the element.
     * @throws std::out_of_range if idx >= size().
     */
    reference at(size_type idx) const
    {
        if (idx >= size()) {
            throw std::out_of_range("span::at(): index out of range");
        }
        return *(data() + idx);
    }

    /**
     * @brief Access the first element.
     * @return Reference to the first element.
     * @pre !empty()
     */
    constexpr reference front() const
    {
        assert(!empty() && "front(): span is empty");
        return *data();
    }

    /**
     * @brief Access the last element.
     * @return Reference to the last element.
     * @pre !empty()
     */
    constexpr reference back() const
    {
        assert(!empty() && "back(): span is empty");
        return *(data() + (size() - 1));
    }

    /**
     * @brief Return a pointer to the beginning of the underlying data.
     * @return Pointer to the first element, or nullptr if empty.
     */
    constexpr pointer data() const noexcept { return mPtr; }

    // ---- Iterators ----

    constexpr iterator begin() const noexcept { return data(); }
    constexpr iterator end() const noexcept { return data() + size(); }
    constexpr reverse_iterator rbegin() const noexcept { return reverse_iterator(end()); }
    constexpr reverse_iterator rend() const noexcept { return reverse_iterator(begin()); }
    constexpr const_iterator cbegin() const noexcept { return data(); }
    constexpr const_iterator cend() const noexcept { return data() + size(); }
    constexpr const_reverse_iterator crbegin() const noexcept { return const_reverse_iterator(cend()); }
    constexpr const_reverse_iterator crend() const noexcept { return const_reverse_iterator(cbegin()); }

    // ---- Byte views ----

    /**
     * @brief Obtain a read-only byte view of this span's elements.
     * @return A span<const byte> over the raw bytes.
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3};
     *   span<int> s{arr};
     *   auto bytes = s.as_bytes();  // span<const byte>, size = 3 * sizeof(int)
     * @endcode
     */
    span<const byte> as_bytes() const noexcept
    {
        return {reinterpret_cast<const byte*>(data()), size_bytes()};
    }

    /**
     * @brief Obtain a writable byte view of this span's elements.
     *
     * Only available when ElementType is non-const.
     *
     * @return A span<byte> over the raw bytes.
     *
     * Example:
     * @code
     *   int arr[] = {1, 2, 3};
     *   span<int> s{arr};
     *   auto bytes = s.as_writable_bytes();  // span<byte>
     *   std::memset(bytes.data(), 0, bytes.size());
     * @endcode
     */
    template <typename E = ElementType,
              require_mutable_<E> = 0>
    span<byte> as_writable_bytes() const noexcept
    {
        return {reinterpret_cast<byte*>(data()), size_bytes()};
    }

private:
    pointer   mPtr  = nullptr;
    size_type mSize = 0;
};

} // namespace ZF
