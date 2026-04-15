#pragma once

#include <cstddef>
#include <initializer_list>
#include <type_traits>

namespace ZF {

/// @brief Unsigned char alias used by as_bytes() / as_writable_bytes().
using byte = unsigned char;

// Forward declaration
template <typename ElementType>
class span;

// ============================================================================
// detail -- SFINAE helpers (not part of the public API)
// ============================================================================
namespace detail {

// --- C++14 polyfills for std::size() / std::data() (standardized in C++17) ---
// These overload sets provide a uniform interface for obtaining the size and
// data pointer from containers, C-arrays, and initializer_lists, enabling
// has_size_and_data to detect "container-like" types via SFINAE.

/// @brief Get element count from any container that provides .size().
template <class C>
constexpr auto container_size(const C& c) -> decltype(c.size()) { return c.size(); }

/// @brief Get element count from a C-style array.
template <class T, std::size_t N>
constexpr std::size_t container_size(const T (&)[N]) noexcept { return N; }

/// @brief Get data pointer from a mutable container that provides .data().
template <class C>
constexpr auto container_data(C& c) -> decltype(c.data()) { return c.data(); }

/// @brief Get data pointer from a const container that provides .data().
template <class C>
constexpr auto container_data(const C& c) -> decltype(c.data()) { return c.data(); }

/// @brief Get data pointer from a C-style array.
template <class T, std::size_t N>
constexpr T* container_data(T (&array)[N]) noexcept { return array; }

/// @brief Get data pointer from std::initializer_list (which has no .data() in C++14).
template <class E>
constexpr const E* container_data(std::initializer_list<E> il) noexcept { return il.begin(); }

/// @brief C++14 polyfill for std::void_t (C++17). Used for SFINAE detection.
template <typename...>
using void_t = void;

// --- Type traits ---
// Three-layer SFINAE chain for container constructor constraints:
//   1. is_container<C>        -- C has size()+data(), and is not span or C-array
//   2. is_container_element_compatible<C, E> -- C::data() returns a pointer convertible to E*
//   3. span's require_container_<C> combines both into a single enable_if

/// @brief Remove cv and reference qualifiers. C++14 polyfill for std::remove_cvref_t (C++20).
template <typename T>
using uncvref_t = typename std::remove_cv<typename std::remove_reference<T>::type>::type;

/// @brief Detect whether T is a span<U> specialization (to exclude it from container overloads).
template <typename>
struct is_span : std::false_type {};
template <typename T>
struct is_span<span<T>> : std::true_type {};

/// @brief Check whether T can be passed to container_size() and container_data() via SFINAE.
template <typename, typename = void>
struct has_size_and_data : std::false_type {};
template <typename T>
struct has_size_and_data<T, void_t<decltype(detail::container_size(std::declval<T>())),
                                   decltype(detail::container_data(std::declval<T>()))>>
    : std::true_type {};

/// @brief A type qualifies as a "container" if it has size()+data() and is not span or C-array.
template <typename C, typename U = uncvref_t<C>>
struct is_container {
    static constexpr bool value =
        !is_span<U>::value &&
        !std::is_array<U>::value && has_size_and_data<C>::value;
};

/// @brief C++14 polyfill for std::remove_pointer_t.
template <typename T>
using remove_pointer_t = typename std::remove_pointer<T>::type;

/// @brief Check whether container C's data pointer is convertible to E*.
/// Uses the array-pointer conversion trick: U(*)[] -> E(*)[] is valid only
/// when U* is implicitly convertible to E* (including cv-qualification).
template <typename, typename, typename = void>
struct is_container_element_compatible : std::false_type {};
template <typename T, typename E>
struct is_container_element_compatible<
    T, E,
    typename std::enable_if<
        !std::is_same<
            typename std::remove_cv<decltype(detail::container_data(std::declval<T>()))>::type,
            void>::value &&
        std::is_convertible<
            remove_pointer_t<decltype(detail::container_data(std::declval<T>()))> (*)[],
            E (*)[]>::value>::type>
    : std::true_type {};

/// @brief Detect whether T is a complete type (sizeof(T) is well-formed).
template <typename, typename = std::size_t>
struct is_complete : std::false_type {};
template <typename T>
struct is_complete<T, decltype(sizeof(T))> : std::true_type {};

/// @brief Shorthand for std::enable_if<Cond, int>::type, used as a NTTP default.
template <bool Cond>
using enable_if_ = typename std::enable_if<Cond, int>::type;

} // namespace detail

} // namespace ZF
