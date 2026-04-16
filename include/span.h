// This header file defines a `Span<T>` type for holding a reference to existing
// array data. The `Span` object, much like the `std::string_view` object,
// does not own such data itself, and the data being referenced by the span must
// outlive the span itself. Unlike `view` type references, a span can hold a
// reference to mutable data (and can mutate it for underlying types of
// non-const T.) A span provides a lightweight way to pass a reference to such
// data.
//
// Additionally, this header file defines `MakeSpan()` and `MakeConstSpan()`
// factory functions, for clearly creating spans of type `Span<T>` or read-only
// `Span<const T>` when such types may be difficult to identify due to issues
// with implicit conversion.
//
// The C++20 standard includes a `std::span` type. As of January 2026, the
// differences between `ZF::Span` and `std::span` are:
//    * `ZF::Span` has `operator==` (which is likely a design bug,
//       per https://abseil.io/blog/20180531-regular-types)
//    * `ZF::Span` has the factory functions `MakeSpan()` and
//      `MakeConstSpan()`
//    * bounds-checked access to `ZF::Span` is accomplished with `at()`
//      however `std::span` now supports the same as of the draft C++26 standard
//    * `ZF::Span` has compiler-provided move and copy constructors and
//      assignment. This is due to them being specified as `constexpr`, but that
//      implies const in C++11.
//    * `ZF::Span` has no static extent template parameter, nor constructors
//      which exist only because of the static extent parameter.
//    * `ZF::Span` has an explicit mutable-reference constructor
//    * `ZF::Span::subspan(pos, len)` always truncates `len` to
//      `size() - pos`, whereas `std::span::subspan()` only truncates when the
//      `len` parameter is defaulted.

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>       // std::hash
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "span_internal.h"

namespace ZF {
//
// A `Span` is an "array reference" type for holding a reference of contiguous
// array data; the `Span` object does not and cannot own such data itself. A
// span provides an easy way to provide overloads for anything operating on
// contiguous sequences without needing to manage pointers and array lengths
// manually.

// A span is conceptually a pointer (ptr) and a length (size) into an already
// existing array of contiguous memory; the array it represents references the
// elements "ptr[0] .. ptr[size-1]". Passing a properly-constructed `Span`
// instead of raw pointers avoids many issues related to index out of bounds
// errors.
//
// Spans may also be constructed from containers holding contiguous sequences.
// Such containers must supply `data()` and `size() const` methods (e.g
// `std::vector<T>`, `std::array<T, N>`). All implicit conversions to
// `ZF::Span` from such containers will create spans of type `const T`;
// spans which can mutate their values (of type `T`) must use explicit
// constructors.
//
// A `Span<T>` is somewhat analogous to an `std::string_view`, but for an array
// of elements of type `T`, and unlike an `std::string_view`, a span can hold a
// reference to mutable data. A user of `Span` must ensure that the data being
// pointed to outlives the `Span` itself.
//
// You can construct a `Span<T>` in several ways:
//
//   * Explicitly from a reference to a container type
//   * Explicitly from a pointer and size
//   * Implicitly from a container type (but only for spans of type `const T`)
//   * Using the `MakeSpan()` or `MakeConstSpan()` factory functions.
//
// Examples:
//   std::vector<int> v = {1, 2, 3, 4, 5};
//
//   ZF::Span<const int> cs = v; // 创建只读 Span
//   ZF::Span<int>       ms = ZF::MakeSpan(v); // 创建可写 Span
//
//   // 访问元素：
//   cs[0];       // 1 (无越界检查)
//   cs.at(0);    // 1  越界抛出 std::out_of_range
//   cs.front();  // 1
//   cs.back();   // 5
//
//   for (int& x : ms) 
//   { 
//       x *= 2; 
//   } 
//
//   for (size_t i = 0; i < cs.size(); ++i) 
//   {
//       cs[i]; 
//   } 
//
//   // 查询大小：
//   cs.size();        // 5 （元素数量）
//   cs.empty();       // false
//   cs.size_bytes();  // 20（5 * sizeof(int)） 
//
//   // 切片，返回新 Span，不拷贝数据：
//   cs.subspan(1, 3);  // {2, 3, 4}
//   cs.first(2);       // {1, 2}
//   cs.last(2);        // {4, 5}
//
//   // 调整视图窗口（仅移动内部指针/长度，不修改容器数据）：
//   ms.remove_prefix(1);  // ms 变为 {2, 3, 4, 5}
//   ms.remove_suffix(1);  // ms 变为 {2, 3, 4}
//
//   // 原始字节视图：
//   Span<const unsigned char> rb = cs.as_bytes();    // Span<const unsigned char>
//   const void* ptr = rb.data(); // 获取原始指针
//   Span<unsigned char> wb = ms.as_writable_bytes(); // Span<unsigned char>（仅可写 Span）
//   void* ptr = wb.data(); // 获取原始指针
//
// Note that `Span` objects, in addition to requiring that the memory they
// point to remains alive, must also ensure that such memory does not get
// reallocated. Therefore, to avoid undefined behavior, containers with
// associated spans should not invoke operations that may reallocate memory
// (such as resizing) or invalidate iterators into the container.
//
// One common use for a `Span` is when passing arguments to a routine that can
// accept a variety of array types (e.g. a `std::vector`, `ZF::InlinedVector`,
// a C-style array, etc.). Instead of creating overloads for each case, you
// can simply specify a `Span` as the argument to such a routine.
//
// Example:
//
//   void MyRoutine(ZF::Span<const int> a) {
//     ...
//   }
//
//   std::vector v = {1,2,3,4,5};
//   MyRoutine(v);
//
//   std::array<int, 4> my_inline_vector;
//   MyRoutine(my_inline_vector);
//
//   // Explicit constructor from pointer,size
//   int* my_array = new int[10];
//   MyRoutine(ZF::Span<const int>(my_array, 10));
template <typename T>
class Span {
private:
    // Used to determine whether a Span can be constructed from a container of
    // type C.
    template <typename C>
    using EnableIfConvertibleFrom = typename std::enable_if_t<
        !std::is_same<Span, typename std::remove_reference_t<C>>::value &&
        span_internal::HasData<T, C>::value &&
        span_internal::HasSize<C>::value
    >;

    // Used to SFINAE-enable a function when the slice elements are const.
    template <typename U>
    using EnableIfValueIsConst   = typename std::enable_if_t< std::is_const<T>::value, U>;

    // Used to SFINAE-enable a function when the slice elements are mutable.
    template <typename U>
    using EnableIfValueIsMutable = typename std::enable_if_t<!std::is_const<T>::value, U>;

public:
    using element_type           = T;
    using value_type             = typename std::remove_cv<T>::type;
    using pointer                = T*;
    using const_pointer          = const T*;
    using reference              = T&;
    using const_reference        = const T&;
    using iterator               = pointer;
    using const_iterator         = const_pointer;
    using reverse_iterator       = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;
    using size_type              = size_t;
    using difference_type        = ptrdiff_t;
    using absl_internal_is_view  = std::true_type;

    // NOLINTNEXTLINE
    static const size_type npos = ~size_type(0);

    constexpr Span() noexcept : ptr_(nullptr), len_(0) {}

    constexpr Span(pointer array, size_type length) noexcept
        : ptr_(array), len_(length) {}

    // Implicit conversion constructors
    template <size_t N>
    constexpr Span(T (&a)[N]) noexcept  // NOLINT(runtime/explicit)
        : Span(a, N) {}

    // Explicit reference constructor for a mutable `Span<T>` type. Can be
    // replaced with MakeSpan() to infer the type parameter.
    template <typename V,
              typename = EnableIfConvertibleFrom<V>,
              typename = EnableIfValueIsMutable<V>,
              typename = span_internal::EnableIfNotIsView<V>>
    explicit Span(V& v) noexcept  // NOLINT(runtime/references)
        : Span(span_internal::GetData(v), v.size()) {}

    // Implicit reference constructor for a read-only `Span<const T>` type
    template <typename V,
              typename = EnableIfConvertibleFrom<V>,
              typename = EnableIfValueIsConst<V>,
              typename = span_internal::EnableIfNotIsView<V>>
    constexpr Span(const V& v) noexcept  // NOLINT(google-explicit-constructor)
        : Span(span_internal::GetData(v), v.size()) {}

    // Overloads of the above two functions that are only enabled for view types.
    // This is so we can drop the ABSL_ATTRIBUTE_LIFETIME_BOUND annotation. These
    // overloads must be made unique by using a different template parameter list
    // (hence the = 0 for the IsView enabler).
    template <typename V,
              typename = EnableIfConvertibleFrom<V>,
              typename = EnableIfValueIsMutable<V>,
              span_internal::EnableIfIsView<V> = 0>
    explicit Span(V& v) noexcept  // NOLINT(runtime/references)
        : Span(span_internal::GetData(v), v.size()) {}

    template <typename V,
              typename = EnableIfConvertibleFrom<V>,
              typename = EnableIfValueIsConst<V>,
              span_internal::EnableIfIsView<V> = 0>
    constexpr Span(const V& v) noexcept  // NOLINT(google-explicit-constructor)
        : Span(span_internal::GetData(v), v.size()) {}

  // Implicit constructor from an initializer list, making it possible to pass a
  // brace-enclosed initializer list to a function expecting a `Span`. Such
  // spans constructed from an initializer list must be of type `Span<const T>`.
  //
  //   void Process(ZF::Span<const int> x);
  //   Process({1, 2, 3});
  //
  // Note that as always the array referenced by the span must outlive the span.
  // Since an initializer list constructor acts as if it is fed a temporary
  // array (cf. C++ standard [dcl.init.list]/5), it's safe to use this
  // constructor only when the `std::initializer_list` itself outlives the span.
  // In order to meet this requirement it's sufficient to ensure that neither
  // the span nor a copy of it is used outside of the expression in which it's
  // created:
  //
  //   // Assume that this function uses the array directly, not retaining any
  //   // copy of the span or pointer to any of its elements.
  //   void Process(ZF::Span<const int> ints);
  //
  //   // Okay: the std::initializer_list<int> will reference a temporary array
  //   // that isn't destroyed until after the call to Process returns.
  //   Process({ 17, 19 });
  //
  //   // Not okay: the storage used by the std::initializer_list<int> is not
  //   // allowed to be referenced after the first line.
  //   ZF::Span<const int> ints = { 17, 19 };
  //   Process(ints);
  //
  //   // Not okay for the same reason as above: even when the elements of the
  //   // initializer list expression are not temporaries the underlying array
  //   // is, so the initializer list must still outlive the span.
  //   const int foo = 17;
  //   ZF::Span<const int> ints = { foo };
  //   Process(ints);
  //
    template <typename LazyT = T, typename = EnableIfValueIsConst<LazyT>>
    Span(std::initializer_list<value_type> v) noexcept  // NOLINT(runtime/explicit)
        : Span(v.begin(), v.size()) {}

    // Accessors

  // Span::data()
  //
  // Returns a pointer to the span's underlying array of data (which is held
  // outside the span).
    constexpr pointer   data()   const noexcept { return ptr_; }
  // Span::size()
  //
  // Returns the size of this span.
    constexpr size_type size()   const noexcept { return len_; }
  // Span::length()
  //
  // Returns the length (size) of this span.
    constexpr size_type length() const noexcept { return size(); }
  // Span::empty()
  //
  // Returns a boolean indicating whether or not this span is considered empty.
    constexpr bool      empty()  const noexcept { return size() == 0; }

  // Span::size_bytes()
  //
  // Returns the total size of the span in bytes.
    constexpr size_type size_bytes() const noexcept { return size() * sizeof(T); }

  // Span::as_bytes()
  //
  // Returns a read-only view of the span's data as a `Span<const unsigned char>`.
    Span<const unsigned char> as_bytes() const noexcept {
        return Span<const unsigned char>(
            reinterpret_cast<const unsigned char*>(data()), size_bytes());
    }

  // Span::as_writable_bytes()
  //
  // Returns a writable view of the span's data as a `Span<unsigned char>`.
  // Only enabled when `T` is non-const.
    template <typename U = T, typename = EnableIfValueIsMutable<U>>
    Span<unsigned char> as_writable_bytes() const noexcept {
        return Span<unsigned char>(
            reinterpret_cast<unsigned char*>(data()), size_bytes());
    }

  // Span::operator[]
  //
  // Returns a reference to the i'th element of this span.
    constexpr reference operator[](size_type i) const noexcept {
        assert(i < size());
        return ptr_[i];
    }

  // Span::at()
  //
  // Returns a reference to the i'th element of this span.
    constexpr reference at(size_type i) const {
        return (i < size())  //
                   ? *(data() + i)
                   : (throw std::out_of_range("Span::at failed bounds check"),
                      *(data() + i));
    }

  // Span::front()
  //
  // Returns a reference to the first element of this span. The span must not
  // be empty.
    constexpr reference front() const noexcept {
        assert(size() > 0);
        return *data();
    }

  // Span::back()
  //
  // Returns a reference to the last element of this span. The span must not
  // be empty.
    constexpr reference back() const noexcept {
        assert(size() > 0);
        return *(data() + size() - 1);
    }

  // Span::begin()
  //
  // Returns an iterator pointing to the first element of this span, or `end()`
  // if the span is empty.
  constexpr iterator begin() const noexcept { return data(); }

  // Span::cbegin()
  //
  // Returns a const iterator pointing to the first element of this span, or
  // `end()` if the span is empty.
  constexpr const_iterator cbegin() const noexcept { return begin(); }

  // Span::end()
  //
  // Returns an iterator pointing just beyond the last element at the
  // end of this span. This iterator acts as a placeholder; attempting to
  // access it results in undefined behavior.
  constexpr iterator end() const noexcept { return data() + size(); }

  // Span::cend()
  //
  // Returns a const iterator pointing just beyond the last element at the
  // end of this span. This iterator acts as a placeholder; attempting to
  // access it results in undefined behavior.
  constexpr const_iterator cend() const noexcept { return end(); }

  // Span::rbegin()
  //
  // Returns a reverse iterator pointing to the last element at the end of this
  // span, or `rend()` if the span is empty.
  constexpr reverse_iterator rbegin() const noexcept {
    return reverse_iterator(end());
  }
  // Span::crbegin()
  //
  // Returns a const reverse iterator pointing to the last element at the end of
  // this span, or `crend()` if the span is empty.
    constexpr const_reverse_iterator crbegin() const noexcept { return rbegin(); }
  // Span::rend()
  //
  // Returns a reverse iterator pointing just before the first element
  // at the beginning of this span. This pointer acts as a placeholder;
  // attempting to access its element results in undefined behavior.
    constexpr reverse_iterator       rend()    const noexcept { return reverse_iterator(begin()); }
  // Span::crend()
  //
  // Returns a reverse const iterator pointing just before the first element
  // at the beginning of this span. This pointer acts as a placeholder;
  // attempting to access its element results in undefined behavior.
    constexpr const_reverse_iterator crend()   const noexcept { return rend(); }

  // Span mutations

  // Span::remove_prefix()
  //
  // Removes the first `n` elements from the span.
    void remove_prefix(size_type n) noexcept {
        assert(size() >= n);
        ptr_ += n;
        len_ -= n;
    }

  // Span::remove_suffix()
  //
  // Removes the last `n` elements from the span.
    void remove_suffix(size_type n) noexcept {
        assert(size() >= n);
        len_ -= n;
    }

  // Span::subspan()
  //
  // Returns a `Span` starting at element `pos` and of length `len`. Both `pos`
  // and `len` are of type `size_type` and thus non-negative. Parameter `pos`
  // must be <= size(). Any `len` value that points past the end of the span
  // will be trimmed to at most size() - `pos`. A default `len` value of `npos`
  // ensures the returned subspan continues until the end of the span.
  //
  // Note that trimming behavior differs from `std::span::subspan()`.
  // `std::span::subspan()` requires `len == npos || pos + len <= size()`.
  // In other words, `std::span::subspan()` only trims `len` when its value is
  // defaulted.
  //
  // Examples:
  //
  //   std::vector<int> vec = {10, 11, 12, 13};
  //   ZF::MakeSpan(vec).subspan(1, 2);  // {11, 12}
  //   ZF::MakeSpan(vec).subspan(2, 8);  // {12, 13}
  //   ZF::MakeSpan(vec).subspan(1);     // {11, 12, 13}
  //   ZF::MakeSpan(vec).subspan(4);     // {}
  //   ZF::MakeSpan(vec).subspan(5);     // throws std::out_of_range
    constexpr Span subspan(size_type pos = 0, size_type len = npos) const {
        return (pos <= size()) ? Span(data() + pos, (std::min)(size() - pos, len))
                               : (throw std::out_of_range("pos > size()"), Span());
    }

  // Span::first()
  //
  // Returns a `Span` containing first `len` elements. Parameter `len` is of
  // type `size_type` and thus non-negative. `len` value must be <= size().
  //
  // Examples:
  //
  //   std::vector<int> vec = {10, 11, 12, 13};
  //   ZF::MakeSpan(vec).first(1);  // {10}
  //   ZF::MakeSpan(vec).first(3);  // {10, 11, 12}
  //   ZF::MakeSpan(vec).first(5);  // throws std::out_of_range
    constexpr Span first(size_type len) const {
        return (len <= size()) ? Span(data(), len)
                               : (throw std::out_of_range("len > size()"), Span());
    }

  // Span::last()
  //
  // Returns a `Span` containing last `len` elements. Parameter `len` is of
  // type `size_type` and thus non-negative. `len` value must be <= size().
  //
  // Examples:
  //
  //   std::vector<int> vec = {10, 11, 12, 13};
  //   ZF::MakeSpan(vec).last(1);  // {13}
  //   ZF::MakeSpan(vec).last(3);  // {11, 12, 13}
  //   ZF::MakeSpan(vec).last(5);  // throws std::out_of_range
    constexpr Span last(size_type len) const {
        return (len <= size()) ? Span(size() - len + data(), len)
                               : (throw std::out_of_range("len > size()"), Span());
    }


private:
    pointer   ptr_;
    size_type len_;
};

template <typename T>
const typename Span<T>::size_type Span<T>::npos;

// Span relationals

// Equality is compared element-by-element, while ordering is lexicographical.
// We provide three overloads for each operator to cover any combination on the
// left or right hand side of mutable Span<T>, read-only Span<const T>, and
// convertible-to-read-only Span<T>.
// TODO(zhangxy): Due to MSVC overload resolution bug with partial ordering
// template functions, 5 overloads per operator is needed as a workaround. We
// should update them to 3 overloads per operator using non-deduced context like
// string_view, i.e.
// - (Span<T>, Span<T>)
// - (Span<T>, non_deduced<Span<const T>>)
// - (non_deduced<Span<const T>>, Span<T>)


// operator==
template <typename T>
/*
    逐个比较两个Span元素是否相等，返回一个bool值，性能开销较大。
*/
inline bool operator==(Span<T> a, Span<T> b) {
    return span_internal::EqualImpl<Span, const T>(a, b);
}
template <typename T>
inline bool operator==(Span<const T> a, Span<T> b) {
    return span_internal::EqualImpl<Span, const T>(a, b);
}
template <typename T>
inline bool operator==(Span<T> a, Span<const T> b) {
    return span_internal::EqualImpl<Span, const T>(a, b);
}
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator==(const U& a, Span<T> b) {
    return span_internal::EqualImpl<Span, const T>(a, b);
}
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator==(Span<T> a, const U& b) {
    return span_internal::EqualImpl<Span, const T>(a, b);
}

// operator!=
template <typename T>
inline bool operator!=(Span<T> a, Span<T> b) { return !(a == b); }
template <typename T>
inline bool operator!=(Span<const T> a, Span<T> b) { return !(a == b); }
template <typename T>
inline bool operator!=(Span<T> a, Span<const T> b) { return !(a == b); }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator!=(const U& a, Span<T> b) { return !(a == b); }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator!=(Span<T> a, const U& b) { return !(a == b); }

// operator<
template <typename T>
inline bool operator<(Span<T> a, Span<T> b) {
    return span_internal::LessThanImpl<Span, const T>(a, b);
}
template <typename T>
inline bool operator<(Span<const T> a, Span<T> b) {
    return span_internal::LessThanImpl<Span, const T>(a, b);
}
template <typename T>
inline bool operator<(Span<T> a, Span<const T> b) {
    return span_internal::LessThanImpl<Span, const T>(a, b);
}
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator<(const U& a, Span<T> b) {
    return span_internal::LessThanImpl<Span, const T>(a, b);
}
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator<(Span<T> a, const U& b) {
    return span_internal::LessThanImpl<Span, const T>(a, b);
}

// operator>
template <typename T>
inline bool operator>(Span<T> a, Span<T> b) { return b < a; }
template <typename T>
inline bool operator>(Span<const T> a, Span<T> b) { return b < a; }
template <typename T>
inline bool operator>(Span<T> a, Span<const T> b) { return b < a; }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator>(const U& a, Span<T> b) { return b < a; }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator>(Span<T> a, const U& b) { return b < a; }

// operator<=
template <typename T>
inline bool operator<=(Span<T> a, Span<T> b) { return !(b < a); }
template <typename T>
inline bool operator<=(Span<const T> a, Span<T> b) { return !(b < a); }
template <typename T>
inline bool operator<=(Span<T> a, Span<const T> b) { return !(b < a); }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator<=(const U& a, Span<T> b) { return !(b < a); }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator<=(Span<T> a, const U& b) { return !(b < a); }

// operator>=
template <typename T>
inline bool operator>=(Span<T> a, Span<T> b) { return !(a < b); }
template <typename T>
inline bool operator>=(Span<const T> a, Span<T> b) { return !(a < b); }
template <typename T>
inline bool operator>=(Span<T> a, Span<const T> b) { return !(a < b); }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator>=(const U& a, Span<T> b) { return !(a < b); }
template <typename T, typename U,
          typename = span_internal::EnableIfConvertibleTo<U, Span<const T>>>
inline bool operator>=(Span<T> a, const U& b) { return !(a < b); }

// MakeSpan()
//
// Constructs a mutable `Span<T>`, deducing `T` automatically from either a
// container or pointer+size.
//
// Because a read-only `Span<const T>` is implicitly constructed from container
// types regardless of whether the container itself is a const container,
// constructing mutable spans of type `Span<T>` from containers requires
// explicit constructors. The container-accepting version of `MakeSpan()`
// deduces the type of `T` by the constness of the pointer received from the
// container's `data()` member. Similarly, the pointer-accepting version returns
// a `Span<const T>` if `T` is `const`, and a `Span<T>` otherwise.
//
// Examples:
//
//   void MyRoutine(ZF::Span<MyComplicatedType> a) {
//     ...
//   };
//   // my_vector is a container of non-const types
//   std::vector<MyComplicatedType> my_vector;
//
//   // Constructing a Span implicitly attempts to create a Span of type
//   // `Span<const T>`
//   MyRoutine(my_vector);                // error, type mismatch
//
//   // Explicitly constructing the Span is verbose
//   MyRoutine(ZF::Span<MyComplicatedType>(my_vector));
//
//   // Use MakeSpan() to make a ZF::Span<T>
//   MyRoutine(ZF::MakeSpan(my_vector));
//
//   // Construct a span from an array ptr+size
//   ZF::Span<T> my_span() {
//     return ZF::MakeSpan(&array[0], num_elements_);
//   }
//
template <int&... ExplicitArgumentBarrier, typename T>
constexpr Span<T> MakeSpan(T* ptr, size_t size) noexcept {
    return Span<T>(ptr, size);
}

template <int&... ExplicitArgumentBarrier, typename T>
Span<T> MakeSpan(T* begin, T* end) noexcept {
    assert(begin <= end);
    return Span<T>(begin, static_cast<size_t>(end - begin));
}

template <int&... ExplicitArgumentBarrier, typename C>
constexpr auto MakeSpan(C& c) noexcept
    -> typename std::enable_if_t<
           span_internal::IsView<C>::value,
           decltype(ZF::MakeSpan(span_internal::GetData(c), c.size()))
       >
{
    return MakeSpan(span_internal::GetData(c), c.size());
}

template <int&... ExplicitArgumentBarrier, typename C>
constexpr auto MakeSpan(C& c) noexcept
    -> typename std::enable_if_t<
           !span_internal::IsView<C>::value,
           decltype(ZF::MakeSpan(span_internal::GetData(c), c.size()))
       >
{
    return MakeSpan(span_internal::GetData(c), c.size());
}

template <int&... ExplicitArgumentBarrier, typename T, size_t N>
constexpr Span<T> MakeSpan(T (&array)[N]) noexcept {
    return Span<T>(array, N);
}

// MakeConstSpan()
//
// Constructs a `Span<const T>` as with `MakeSpan`, deducing `T` automatically,
// but always returning a `Span<const T>`.
//
// Examples:
//
//   void ProcessInts(ZF::Span<const int> some_ints);
//
//   // Call with a pointer and size.
//   int array[3] = { 0, 0, 0 };
//   ProcessInts(ZF::MakeConstSpan(&array[0], 3));
//
//   // Call with a [begin, end) pair.
//   ProcessInts(ZF::MakeConstSpan(&array[0], &array[3]));
//
//   // Call directly with an array.
//   ProcessInts(ZF::MakeConstSpan(array));
//
//   // Call with a contiguous container.
//   std::vector<int> some_ints = ...;
//   ProcessInts(ZF::MakeConstSpan(some_ints));
//   ProcessInts(ZF::MakeConstSpan(std::vector<int>{ 0, 0, 0 }));
//
template <int&... ExplicitArgumentBarrier, typename T>
constexpr Span<const T> MakeConstSpan(T* ptr, size_t size) noexcept {
    return Span<const T>(ptr, size);
}

template <int&... ExplicitArgumentBarrier, typename T>
Span<const T> MakeConstSpan(T* begin, T* end) noexcept {
    assert(begin <= end);
    return Span<const T>(begin, end - begin);
}

template <int&... ExplicitArgumentBarrier, typename C>
constexpr auto MakeConstSpan(const C& c) noexcept
    -> typename std::enable_if_t<
           span_internal::IsView<C>::value,
           decltype(MakeSpan(c))
       >
{
    return MakeSpan(c);
}

template <int&... ExplicitArgumentBarrier, typename C>
constexpr auto MakeConstSpan(const C& c) noexcept
    -> typename std::enable_if_t<
           !span_internal::IsView<C>::value,
           decltype(MakeSpan(c))
       >
{
    return MakeSpan(c);
}

template <int&... ExplicitArgumentBarrier, typename T, size_t N>
constexpr Span<const T> MakeConstSpan(const T (&array)[N]) noexcept {
    return Span<const T>(array, N);
}

} // namespace ZF

// ---------------------------------------------------------------------------
// std::hash specialisation (replaces AbslHashValue from the original)
// ---------------------------------------------------------------------------
namespace std {

template <typename T>
struct hash<ZF::Span<T>> {
    size_t operator()(ZF::Span<T> s) const noexcept {
        // FNV-1a over the raw bytes of each element.
        using value_type = typename ZF::Span<T>::value_type;
        static_assert(std::is_trivially_copyable<value_type>::value,
                      "std::hash<ZF::Span<T>> requires a trivially-copyable element type");
        size_t result = 14695981039346656037ULL;
        const auto* bytes = reinterpret_cast<const unsigned char*>(s.data());
        size_t byte_count  = s.size() * sizeof(value_type);
        for (size_t i = 0; i < byte_count; ++i) {
            result ^= static_cast<size_t>(bytes[i]);
            result *= 1099511628211ULL;
        }
        return result;
    }
};

} // namespace std
