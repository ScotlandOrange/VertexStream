// Unit tests for ZF::Span<T>
// Ported and adapted from abseil-cpp/absl/types/span_test.cc
// Apache License 2.0 鈥?see https://github.com/abseil/abseil-cpp

#include "span.h"

#include <array>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

// ---------------------------------------------------------------------------
// Helper utilities
// ---------------------------------------------------------------------------
namespace {

// Verify basic type properties: Span should be trivially copyable and
// trivially destructible (it is just a (ptr, size) pair).
static_assert(std::is_trivially_destructible<ZF::Span<int>>::value, "");
static_assert(std::is_trivially_copyable<ZF::Span<int>>::value, "");
static_assert(std::is_trivially_copy_constructible<ZF::Span<int>>::value, "");
static_assert(std::is_trivially_move_constructible<ZF::Span<int>>::value, "");
static_assert(std::is_trivially_copy_assignable<ZF::Span<int>>::value, "");
static_assert(std::is_trivially_move_assignable<ZF::Span<int>>::value, "");

// Factory helpers used across tests.

template <typename T>
void CheckType(const T&) {}  // used in conjunction with StaticAssertTypeEq

std::vector<int> MakeRamp(int len, int offset = 0) {
    std::vector<int> v(static_cast<size_t>(len));
    std::iota(v.begin(), v.end(), offset);
    return v;
}

// Matcher-style helpers.
template <typename T>
bool SpanMatchesPtrSize(ZF::Span<T> s, T* ptr, size_t size) {
    return s.data() == ptr && s.size() == size;
}

template <typename Container>
bool SpanMatchesContainer(ZF::Span<typename Container::value_type> s,
                          const Container& c) {
    return s.data() == c.data() && s.size() == c.size();
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

TEST(IntSpan, EmptyCtors) {
    ZF::Span<int> s;
    EXPECT_EQ(s.data(), nullptr);
    EXPECT_EQ(s.size(), 0u);
}

TEST(IntSpan, PtrLenCtor) {
    int a[] = {1, 2, 3};
    ZF::Span<int> s(&a[0], 2);
    EXPECT_EQ(s.data(), a);
    EXPECT_EQ(s.size(), 2u);
}

TEST(IntSpan, ArrayCtor) {
    int a[] = {1, 2, 3};
    ZF::Span<int> s(a);
    EXPECT_EQ(s.data(), a);
    EXPECT_EQ(s.size(), 3u);

    EXPECT_TRUE((std::is_constructible<ZF::Span<const int>, int[3]>::value));
    EXPECT_TRUE((std::is_constructible<ZF::Span<const int>, const int[3]>::value));
    EXPECT_FALSE((std::is_constructible<ZF::Span<int>, const int[3]>::value));
    EXPECT_TRUE((std::is_convertible<int[3], ZF::Span<const int>>::value));
    EXPECT_TRUE((std::is_convertible<const int[3], ZF::Span<const int>>::value));
}

TEST(IntSpan, ContainerCtor) {
    std::vector<int> empty;
    ZF::Span<int> s_empty(empty);
    EXPECT_EQ(s_empty.data(), empty.data());
    EXPECT_EQ(s_empty.size(), 0u);

    std::vector<int> filled{1, 2, 3};
    ZF::Span<int> s_filled(filled);
    EXPECT_EQ(s_filled.data(), filled.data());
    EXPECT_EQ(s_filled.size(), 3u);

    // Span-from-Span (view type 鈥?no explicit required).
    ZF::Span<int> s_from_span(filled);
    EXPECT_EQ(s_from_span.data(), s_filled.data());

    // Implicit conversion to const.
    ZF::Span<const int> const_filled = filled;
    EXPECT_EQ(const_filled.data(), filled.data());

    // Implicit conversion from Span<int> to Span<const int>.
    ZF::Span<const int> const_from_span = s_filled;
    EXPECT_EQ(const_from_span.data(), s_filled.data());

    EXPECT_TRUE((std::is_convertible<std::vector<int>&, ZF::Span<const int>>::value));
    EXPECT_TRUE((std::is_convertible<ZF::Span<int>&, ZF::Span<const int>>::value));
}

// A container whose data() is always non-const (shallow constness).
struct ShallowConstContainer {
    std::vector<int> storage;
    int*  data() const { return const_cast<int*>(storage.data()); }
    int   size() const { return static_cast<int>(storage.size()); }
};

TEST(IntSpan, ShallowConstness) {
    const ShallowConstContainer c{MakeRamp(20)};
    ZF::Span<int> s(c);   // allowed: data() const returns int*
    s[0] = -1;
    EXPECT_EQ(c.storage[0], -1);
}

TEST(CharSpan, StringCtor) {
    std::string empty = "";
    ZF::Span<char> s_empty(empty);
    EXPECT_EQ(s_empty.data(), &empty[0]);
    EXPECT_EQ(s_empty.size(), 0u);

    std::string abc = "abc";
    ZF::Span<char> s(abc);
    EXPECT_EQ(s.data(), &abc[0]);
    EXPECT_EQ(s.size(), 3u);

    ZF::Span<const char> cs = abc;
    EXPECT_EQ(cs.size(), 3u);

    EXPECT_FALSE((std::is_constructible<ZF::Span<int>, std::string>::value));
    EXPECT_FALSE((std::is_constructible<ZF::Span<const int>, std::string>::value));
    EXPECT_TRUE((std::is_convertible<std::string, ZF::Span<const char>>::value));
}

TEST(IntSpan, FromConstPointer) {
    EXPECT_TRUE((std::is_constructible<ZF::Span<const int* const>,
                                       std::vector<int*>>::value));
    EXPECT_TRUE((std::is_constructible<ZF::Span<const int* const>,
                                       std::vector<const int*>>::value));
    EXPECT_FALSE((std::is_constructible<ZF::Span<const int*>,
                                        std::vector<int*>>::value));
    EXPECT_FALSE((std::is_constructible<ZF::Span<int*>,
                                        std::vector<const int*>>::value));
}

// Containers with deliberately "evil" data()/size() signatures.
struct MisleadingData { int& data() { return i; } int size() { return 1; } int i{}; };
struct MisleadingSize { int* data() { return &i; } const char* size() { return "1"; } int i{}; };

TEST(IntSpan, EvilTypes) {
    EXPECT_FALSE((std::is_constructible<ZF::Span<int>, MisleadingData&>::value));
    EXPECT_FALSE((std::is_constructible<ZF::Span<int>, MisleadingSize&>::value));
}

struct Base    { int* data() { return &i; } int size() { return 1; } int i{}; };
struct Derived : Base {};

TEST(IntSpan, SpanOfDerived) {
    EXPECT_TRUE((std::is_constructible<ZF::Span<int>, Base&>::value));
    EXPECT_TRUE((std::is_constructible<ZF::Span<int>, Derived&>::value));
    // vector<Derived> 鈫?Span<Base> must NOT compile (base/derived ptr mismatch).
    EXPECT_FALSE((std::is_constructible<ZF::Span<Base>, std::vector<Derived>>::value));
}

void TestInitializerList(ZF::Span<const int> s, const std::vector<int>& v) {
    EXPECT_TRUE(std::equal(s.begin(), s.end(), v.begin(), v.end()));
}

TEST(ConstIntSpan, InitializerListConversion) {
    TestInitializerList({},       {});
    TestInitializerList({1},      {1});
    TestInitializerList({1,2,3},  {1, 2, 3});

    EXPECT_FALSE((std::is_constructible<ZF::Span<int>,
                                        std::initializer_list<int>>::value));
    EXPECT_FALSE((std::is_convertible<ZF::Span<int>,
                                      std::initializer_list<int>>::value));
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

TEST(IntSpan, Data) {
    int i = 42;
    ZF::Span<int> s(&i, 1);
    EXPECT_EQ(s.data(), &i);
}

TEST(IntSpan, SizeLengthEmpty) {
    ZF::Span<int> empty;
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(empty.size(), empty.length());

    auto v = MakeRamp(10);
    ZF::Span<int> s(v);
    EXPECT_EQ(s.size(), 10u);
    EXPECT_FALSE(s.empty());
    EXPECT_EQ(s.size(), s.length());
}

TEST(IntSpan, ElementAccess) {
    auto v = MakeRamp(10);
    ZF::Span<int> s(v);
    for (size_t i = 0; i < s.size(); ++i) {
        EXPECT_EQ(s[i], s.at(i));
    }
    EXPECT_EQ(s.front(), s[0]);
    EXPECT_EQ(s.back(),  s[9]);
}

TEST(IntSpan, AtThrows) {
    auto v = MakeRamp(10);
    ZF::Span<int> s(v);
    EXPECT_EQ(s.at(9), 9);
    EXPECT_THROW(s.at(10), std::out_of_range);
}

// ---------------------------------------------------------------------------
// Mutations
// ---------------------------------------------------------------------------

TEST(IntSpan, RemovePrefixAndSuffix) {
    auto v = MakeRamp(20, 1);
    ZF::Span<int> s(v);
    EXPECT_EQ(s.size(), 20u);

    s.remove_suffix(0);
    s.remove_prefix(0);
    EXPECT_EQ(s.size(), 20u);

    s.remove_prefix(1);
    EXPECT_EQ(s.size(), 19u);
    EXPECT_EQ(s[0], 2);

    s.remove_suffix(1);
    EXPECT_EQ(s.size(), 18u);
    EXPECT_EQ(s.back(), 19);

    s.remove_prefix(7);
    EXPECT_EQ(s.size(), 11u);
    EXPECT_EQ(s[0], 9);

    s.remove_suffix(11);
    EXPECT_EQ(s.size(), 0u);

    // Original vector unchanged.
    EXPECT_EQ(v, MakeRamp(20, 1));
}

// ---------------------------------------------------------------------------
// Sub-ranges
// ---------------------------------------------------------------------------

TEST(IntSpan, Subspan) {
    std::vector<int> empty;
    EXPECT_EQ(ZF::MakeSpan(empty).subspan().size(), 0u);
    EXPECT_EQ(ZF::MakeSpan(empty).subspan(0, 0).size(), 0u);
    EXPECT_EQ(ZF::MakeSpan(empty).subspan(0, ZF::Span<int>::npos).size(), 0u);

    auto ramp = MakeRamp(10);
    ZF::Span<int> full(ramp);

    EXPECT_EQ(ZF::MakeSpan(ramp).subspan().data(),          ramp.data());
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan().size(),          10u);
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(0, 10).size(),     10u);
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(0, 3).size(),      3u);
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(0, 3).data(),      ramp.data());
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(5, ZF::Span<int>::npos).data(), ramp.data() + 5);
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(5, ZF::Span<int>::npos).size(), 5u);
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(3, 3).data(),      ramp.data() + 3);
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(3, 3).size(),      3u);
    // len clamped to remaining elements.
    EXPECT_EQ(ZF::MakeSpan(ramp).subspan(10, 5).size(),     0u);

    EXPECT_THROW(ZF::MakeSpan(ramp).subspan(11, 5), std::out_of_range);
}

TEST(IntSpan, First) {
    std::vector<int> empty;
    EXPECT_EQ(ZF::MakeSpan(empty).first(0).size(), 0u);

    auto ramp = MakeRamp(10);
    EXPECT_EQ(ZF::MakeSpan(ramp).first(0).size(),  0u);
    EXPECT_EQ(ZF::MakeSpan(ramp).first(10).size(), 10u);
    EXPECT_EQ(ZF::MakeSpan(ramp).first(3).size(),  3u);
    EXPECT_EQ(ZF::MakeSpan(ramp).first(3).data(),  ramp.data());

    EXPECT_THROW(ZF::MakeSpan(ramp).first(11), std::out_of_range);
}

TEST(IntSpan, Last) {
    std::vector<int> empty;
    EXPECT_EQ(ZF::MakeSpan(empty).last(0).size(), 0u);

    auto ramp = MakeRamp(10);
    EXPECT_EQ(ZF::MakeSpan(ramp).last(0).size(),  0u);
    EXPECT_EQ(ZF::MakeSpan(ramp).last(0).data(),  ramp.data() + 10);
    EXPECT_EQ(ZF::MakeSpan(ramp).last(10).size(), 10u);
    EXPECT_EQ(ZF::MakeSpan(ramp).last(3).size(),  3u);
    EXPECT_EQ(ZF::MakeSpan(ramp).last(3).data(),  ramp.data() + 7);

    EXPECT_THROW(ZF::MakeSpan(ramp).last(11), std::out_of_range);
}

// ---------------------------------------------------------------------------
// Factory functions
// ---------------------------------------------------------------------------

TEST(IntSpan, MakeSpanPtrLength) {
    std::vector<int> empty;
    auto s_empty = ZF::MakeSpan(empty.data(), empty.size());
    EXPECT_EQ(s_empty.size(), 0u);

    std::array<int, 3> a{{1, 2, 3}};
    auto s = ZF::MakeSpan(a.data(), a.size());
    EXPECT_EQ(s.data(), a.data());
    EXPECT_EQ(s.size(), 3u);

    auto cs_empty = ZF::MakeConstSpan(empty.data(), empty.size());
    EXPECT_EQ(cs_empty.size(), 0u);
    auto cs = ZF::MakeConstSpan(a.data(), a.size());
    EXPECT_EQ(cs.size(), 3u);
}

TEST(IntSpan, MakeSpanTwoPtrs) {
    std::vector<int> empty;
    auto s_empty = ZF::MakeSpan(empty.data(), empty.data());
    EXPECT_EQ(s_empty.size(), 0u);

    std::vector<int> v{1, 2, 3};
    auto s = ZF::MakeSpan(v.data(), v.data() + 1);
    EXPECT_EQ(s.data(), v.data());
    EXPECT_EQ(s.size(), 1u);

    auto cs = ZF::MakeConstSpan(v.data(), v.data() + 1);
    EXPECT_EQ(cs.size(), 1u);
}

TEST(IntSpan, MakeSpanContainer) {
    std::vector<int> empty;
    auto s_empty = ZF::MakeSpan(empty);
    EXPECT_EQ(s_empty.size(), 0u);

    std::vector<int> v{1, 2, 3};
    auto s = ZF::MakeSpan(v);
    EXPECT_EQ(s.data(), v.data());
    EXPECT_EQ(s.size(), 3u);

    auto cs = ZF::MakeConstSpan(v);
    EXPECT_EQ(cs.data(), v.data());
    EXPECT_EQ(cs.size(), 3u);

    // MakeSpan on a Span (view type).
    auto s2 = ZF::MakeSpan(s);
    EXPECT_EQ(s2.data(), s.data());
    EXPECT_EQ(s2.size(), s.size());
}

TEST(CharSpan, MakeSpanString) {
    std::string str = "abc";
    auto s = ZF::MakeSpan(str);
    EXPECT_EQ(s.data(), &str[0]);
    EXPECT_EQ(s.size(), 3u);

    auto cs = ZF::MakeConstSpan(str);
    EXPECT_EQ(cs.size(), 3u);
}

TEST(IntSpan, MakeSpanArray) {
    int a[] = {1, 2, 3};
    auto s = ZF::MakeSpan(a);
    EXPECT_EQ(s.data(), a);
    EXPECT_EQ(s.size(), 3u);

    const int ca[] = {1, 2, 3};
    auto s_ca = ZF::MakeSpan(ca);
    EXPECT_EQ(s_ca.data(), ca);
    EXPECT_EQ(s_ca.size(), 3u);

    auto cs   = ZF::MakeConstSpan(a);
    auto cs_c = ZF::MakeConstSpan(ca);
    EXPECT_EQ(cs.size(), 3u);
    EXPECT_EQ(cs_c.size(), 3u);
}

TEST(IntSpan, MakeSpanTypes) {
    std::vector<int>       vec;
    const std::vector<int> cvec;
    int    a[1];
    const int ca[] = {1};
    int*  ip = a;
    const int* cip = ca;
    std::string s = "";
    const std::string cs = "";

    testing::StaticAssertTypeEq<ZF::Span<int>,        decltype(ZF::MakeSpan(vec))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>,  decltype(ZF::MakeSpan(cvec))>();
    testing::StaticAssertTypeEq<ZF::Span<int>,        decltype(ZF::MakeSpan(ip, ip+1))>();
    testing::StaticAssertTypeEq<ZF::Span<int>,        decltype(ZF::MakeSpan(ip, 1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>,  decltype(ZF::MakeSpan(cip, cip+1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>,  decltype(ZF::MakeSpan(cip, 1))>();
    testing::StaticAssertTypeEq<ZF::Span<int>,        decltype(ZF::MakeSpan(a))>();
    testing::StaticAssertTypeEq<ZF::Span<int>,        decltype(ZF::MakeSpan(a, a+1))>();
    testing::StaticAssertTypeEq<ZF::Span<int>,        decltype(ZF::MakeSpan(a, 1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>,  decltype(ZF::MakeSpan(ca))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>,  decltype(ZF::MakeSpan(ca, ca+1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>,  decltype(ZF::MakeSpan(ca, 1))>();
    testing::StaticAssertTypeEq<ZF::Span<char>,       decltype(ZF::MakeSpan(s))>();
    testing::StaticAssertTypeEq<ZF::Span<const char>, decltype(ZF::MakeSpan(cs))>();
}

TEST(ConstIntSpan, MakeConstSpanTypes) {
    std::vector<int>       vec;
    const std::vector<int> cvec;
    int  array[1];
    const int carray[] = {0};
    int* ptr = array;
    const int* cptr = carray;
    std::string s = "";
    const std::string cs = "";

    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(vec))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(cvec))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(ptr, ptr+1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(ptr, 1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(cptr, cptr+1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(cptr, 1))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(array))>();
    testing::StaticAssertTypeEq<ZF::Span<const int>, decltype(ZF::MakeConstSpan(carray))>();
    testing::StaticAssertTypeEq<ZF::Span<const char>, decltype(ZF::MakeConstSpan(s))>();
    testing::StaticAssertTypeEq<ZF::Span<const char>, decltype(ZF::MakeConstSpan(cs))>();
}

// ---------------------------------------------------------------------------
// Iterators and references
// ---------------------------------------------------------------------------

TEST(IntSpan, ExposesContainerTypesAndConsts) {
    ZF::Span<int> slice;
    testing::StaticAssertTypeEq<int,       ZF::Span<int>::value_type>();
    testing::StaticAssertTypeEq<int,       ZF::Span<const int>::value_type>();
    testing::StaticAssertTypeEq<int,       ZF::Span<int>::element_type>();
    testing::StaticAssertTypeEq<const int, ZF::Span<const int>::element_type>();
    testing::StaticAssertTypeEq<int*,              ZF::Span<int>::pointer>();
    testing::StaticAssertTypeEq<const int*,        ZF::Span<const int>::pointer>();
    testing::StaticAssertTypeEq<int&,              ZF::Span<int>::reference>();
    testing::StaticAssertTypeEq<const int&,        ZF::Span<const int>::reference>();
    testing::StaticAssertTypeEq<const int&,        ZF::Span<int>::const_reference>();
    testing::StaticAssertTypeEq<const int&,        ZF::Span<const int>::const_reference>();
    // begin() and end() return iterator; both are convertible to const_iterator.
    EXPECT_TRUE((std::is_convertible<decltype(slice.begin()),
                                     ZF::Span<int>::const_iterator>::value));
    EXPECT_TRUE((std::is_convertible<decltype(slice.end()),
                                     ZF::Span<int>::const_iterator>::value));
    EXPECT_TRUE((std::is_convertible<decltype(slice.rend()),
                                     ZF::Span<int>::const_reverse_iterator>::value));
    EXPECT_EQ(static_cast<ZF::Span<int>::size_type>(-1), ZF::Span<int>::npos);
    (void)slice;
}

TEST(IntSpan, IteratorsAndReferences) {
    auto accept_pointer                = [](int*) {};
    auto accept_reference              = [](int&) {};
    auto accept_iterator               = [](ZF::Span<int>::iterator) {};
    auto accept_const_iterator         = [](ZF::Span<int>::const_iterator) {};
    auto accept_reverse_iterator       = [](ZF::Span<int>::reverse_iterator) {};
    auto accept_const_reverse_iterator = [](ZF::Span<int>::const_reverse_iterator) {};

    int a[1];
    ZF::Span<int> s = a;

    accept_pointer(s.data());
    accept_iterator(s.begin());
    accept_const_iterator(s.begin());
    accept_const_iterator(s.cbegin());
    accept_iterator(s.end());
    accept_const_iterator(s.end());
    accept_const_iterator(s.cend());
    accept_reverse_iterator(s.rbegin());
    accept_const_reverse_iterator(s.rbegin());
    accept_const_reverse_iterator(s.crbegin());
    accept_reverse_iterator(s.rend());
    accept_const_reverse_iterator(s.rend());
    accept_const_reverse_iterator(s.crend());

    s[0] = 7;
    accept_reference(s[0]);
    accept_reference(s.at(0));
    accept_reference(s.front());
    accept_reference(s.back());
}

TEST(IntSpan, IteratorsAndReferences_Const) {
    auto accept_pointer                = [](int*) {};
    auto accept_reference              = [](int&) {};
    auto accept_iterator               = [](ZF::Span<int>::iterator) {};
    auto accept_const_iterator         = [](ZF::Span<int>::const_iterator) {};
    auto accept_reverse_iterator       = [](ZF::Span<int>::reverse_iterator) {};
    auto accept_const_reverse_iterator = [](ZF::Span<int>::const_reverse_iterator) {};

    int a[1];
    const ZF::Span<int> s = a;  // const Span<int>, NOT Span<const int>

    accept_pointer(s.data());
    accept_iterator(s.begin());
    accept_const_iterator(s.begin());
    accept_const_iterator(s.cbegin());
    accept_iterator(s.end());
    accept_const_iterator(s.end());
    accept_const_iterator(s.cend());
    accept_reverse_iterator(s.rbegin());
    accept_const_reverse_iterator(s.rbegin());
    accept_const_reverse_iterator(s.crbegin());
    accept_reverse_iterator(s.rend());
    accept_const_reverse_iterator(s.rend());
    accept_const_reverse_iterator(s.crend());

    s[0] = 7;  // const on the Span wrapper, not on T
    accept_reference(s[0]);
    accept_reference(s.at(0));
    accept_reference(s.front());
    accept_reference(s.back());
}

TEST(IntSpan, NoexceptTest) {
    int a[] = {1, 2, 3};
    std::vector<int> v;

    EXPECT_TRUE(noexcept(ZF::Span<const int>()));
    EXPECT_TRUE(noexcept(ZF::Span<const int>(a, 2)));
    EXPECT_TRUE(noexcept(ZF::Span<const int>(a)));
    EXPECT_TRUE(noexcept(ZF::Span<const int>(v)));
    EXPECT_TRUE(noexcept(ZF::Span<int>(v)));
    EXPECT_TRUE(noexcept(ZF::Span<const int>({1, 2, 3})));
    EXPECT_TRUE(noexcept(ZF::MakeSpan(v)));
    EXPECT_TRUE(noexcept(ZF::MakeSpan(a)));
    EXPECT_TRUE(noexcept(ZF::MakeSpan(a, 2)));
    EXPECT_TRUE(noexcept(ZF::MakeSpan(a, a+1)));
    EXPECT_TRUE(noexcept(ZF::MakeConstSpan(v)));
    EXPECT_TRUE(noexcept(ZF::MakeConstSpan(a)));
    EXPECT_TRUE(noexcept(ZF::MakeConstSpan(a, 2)));
    EXPECT_TRUE(noexcept(ZF::MakeConstSpan(a, a+1)));

    ZF::Span<int> s(v);
    EXPECT_TRUE(noexcept(s.data()));
    EXPECT_TRUE(noexcept(s.size()));
    EXPECT_TRUE(noexcept(s.length()));
    EXPECT_TRUE(noexcept(s.empty()));
    EXPECT_TRUE(noexcept(s[0]));
    EXPECT_TRUE(noexcept(s.front()));
    EXPECT_TRUE(noexcept(s.back()));
    EXPECT_TRUE(noexcept(s.begin()));
    EXPECT_TRUE(noexcept(s.cbegin()));
    EXPECT_TRUE(noexcept(s.end()));
    EXPECT_TRUE(noexcept(s.cend()));
    EXPECT_TRUE(noexcept(s.rbegin()));
    EXPECT_TRUE(noexcept(s.crbegin()));
    EXPECT_TRUE(noexcept(s.rend()));
    EXPECT_TRUE(noexcept(s.crend()));
    EXPECT_TRUE(noexcept(s.remove_prefix(0)));
    EXPECT_TRUE(noexcept(s.remove_suffix(0)));
}

// ---------------------------------------------------------------------------
// Constexpr test
// ---------------------------------------------------------------------------

struct ConstexprContainer {
    constexpr int         size() const { return 1; }
    constexpr const int*  data() const { return &i; }
    const int i;
};

// Forces compile-time evaluation via template non-type parameter.
template <int N>
struct ConstexprProbe {};

#define TEST_CONSTEXPR(expr) \
    do { ConstexprProbe<(static_cast<void>(expr), 1)> _probe; (void)_probe; } while(0)

TEST(ConstIntSpan, ConstexprTest) {
    static constexpr int a[] = {1, 2, 3};
    static constexpr int sized_arr[2] = {1, 2};
    static constexpr ConstexprContainer c{1};

    TEST_CONSTEXPR(ZF::Span<const int>());
    TEST_CONSTEXPR(ZF::Span<const int>(a, 2));
    TEST_CONSTEXPR(ZF::Span<const int>(sized_arr));
    TEST_CONSTEXPR(ZF::Span<const int>(c));
    TEST_CONSTEXPR(ZF::MakeSpan(&a[0], 1));
    TEST_CONSTEXPR(ZF::MakeSpan(c));
    TEST_CONSTEXPR(ZF::MakeSpan(a));
    TEST_CONSTEXPR(ZF::MakeConstSpan(&a[0], 1));
    TEST_CONSTEXPR(ZF::MakeConstSpan(c));
    TEST_CONSTEXPR(ZF::MakeConstSpan(a));

    constexpr ZF::Span<const int> span = c;
    TEST_CONSTEXPR(span.data());
    TEST_CONSTEXPR(span.size());
    TEST_CONSTEXPR(span.length());
    TEST_CONSTEXPR(span.empty());
    TEST_CONSTEXPR(span.begin());
    TEST_CONSTEXPR(span.cbegin());
    TEST_CONSTEXPR(span.subspan(0, 0));
    TEST_CONSTEXPR(span.first(1));
    TEST_CONSTEXPR(span.last(1));
    TEST_CONSTEXPR(span[0]);
}

// ---------------------------------------------------------------------------
// Equality
// ---------------------------------------------------------------------------

TEST(IntSpan, Equality) {
    const int arr1[] = {1, 2, 3, 4, 5};
    int       arr2[] = {1, 2, 3, 4, 5};
    std::vector<int> vec1(std::begin(arr1), std::end(arr1));
    std::vector<int> vec2 = vec1;
    std::vector<int> other_vec = {2, 4, 6, 8, 10};

    const ZF::Span<const int> from1 = vec1;
    const ZF::Span<const int> from2 = vec2;

    EXPECT_EQ(from1, from1);
    EXPECT_FALSE(from1 != from1);
    EXPECT_EQ(from1, from2);
    EXPECT_FALSE(from1 != from2);

    const ZF::Span<const int> from_other = other_vec;
    EXPECT_NE(from1, from_other);
    EXPECT_FALSE(from1 == from_other);

    // Implicit conversion on each side.
    EXPECT_EQ(vec1, from1);
    EXPECT_FALSE(vec1 != from1);
    EXPECT_EQ(from1, vec1);
    EXPECT_FALSE(from1 != vec1);

    // Mutable vs. const Span.
    const ZF::Span<int> mutable_from1(vec1);
    const ZF::Span<int> mutable_from2(vec2);
    EXPECT_EQ(from1, mutable_from1);
    EXPECT_EQ(mutable_from1, from1);
    EXPECT_EQ(mutable_from1, mutable_from2);
    EXPECT_EQ(mutable_from2, mutable_from1);

    EXPECT_EQ(vec1, mutable_from1);
    EXPECT_FALSE(vec1 != mutable_from1);
    EXPECT_EQ(mutable_from1, vec1);
    EXPECT_FALSE(mutable_from1 != vec1);

    // Array (const) vs. mutable Span.
    EXPECT_TRUE(arr1 == mutable_from1);
    EXPECT_FALSE(arr1 != mutable_from1);
    EXPECT_TRUE(mutable_from1 == arr1);
    EXPECT_FALSE(mutable_from1 != arr1);

    // Array (mutable) vs. mutable Span.
    EXPECT_TRUE(arr2 == mutable_from1);
    EXPECT_FALSE(arr2 != mutable_from1);

    // Array vs. const Span.
    EXPECT_TRUE(arr2 == from1);
    EXPECT_FALSE(arr2 != from1);
    EXPECT_TRUE(from1 == arr2);
    EXPECT_FALSE(from1 != arr2);

    // Different size 鈫?not equal.
    EXPECT_NE(from1, ZF::Span<const int>(from1).subspan(0, from1.size() - 1));

    // Different content 鈫?not equal.
    ++vec2.back();
    EXPECT_NE(from1, from2);
}

// ---------------------------------------------------------------------------
// Ordering
// ---------------------------------------------------------------------------

class IntSpanOrderTest : public testing::Test {
public:
    IntSpanOrderTest()
        : arr_before_{1, 2, 3}, arr_after_{1, 2, 4}, carr_after_{1, 2, 4},
          vec_before_(std::begin(arr_before_), std::end(arr_before_)),
          vec_after_(std::begin(arr_after_),  std::end(arr_after_)),
          before_(vec_before_), after_(vec_after_),
          cbefore_(vec_before_), cafter_(vec_after_) {}
protected:
    int arr_before_[3], arr_after_[3];
    const int carr_after_[3];
    std::vector<int> vec_before_, vec_after_;
    ZF::Span<int>       before_, after_;
    ZF::Span<const int> cbefore_, cafter_;
};

TEST_F(IntSpanOrderTest, CompareConstSpans) {
    EXPECT_LT(cbefore_, cafter_);
    EXPECT_LE(cbefore_, cafter_);
    EXPECT_GT(cafter_,  cbefore_);
    EXPECT_GE(cafter_,  cbefore_);
    EXPECT_FALSE(cbefore_ > cafter_);
    EXPECT_FALSE(cafter_  < cbefore_);
}

TEST_F(IntSpanOrderTest, CompareMutableSpans) {
    EXPECT_LT(before_, after_);
    EXPECT_GT(after_,  before_);
    EXPECT_LE(before_, after_);
    EXPECT_GE(after_,  before_);
}

TEST_F(IntSpanOrderTest, CompareMixedConstMutable) {
    EXPECT_LT (cbefore_, after_);
    EXPECT_LE (cbefore_, after_);
    EXPECT_GT (after_,  cbefore_);
    EXPECT_GE (after_,  cbefore_);
}

TEST_F(IntSpanOrderTest, CompareSpanWithContainer) {
    EXPECT_LT(cbefore_, vec_after_);
    EXPECT_LE(cbefore_, vec_after_);
    EXPECT_GT(vec_after_, cbefore_);
    EXPECT_GE(vec_after_, cbefore_);

    EXPECT_LT(arr_before_, cafter_);
    EXPECT_LE(arr_before_, cafter_);
    EXPECT_GT(cafter_, arr_before_);
    EXPECT_GE(cafter_, arr_before_);

    EXPECT_LT(vec_before_, after_);
    EXPECT_GT(after_, vec_before_);

    EXPECT_LT(before_, carr_after_);
    EXPECT_GT(carr_after_, before_);
}

TEST_F(IntSpanOrderTest, EqualSpansNotLessGreater) {
    EXPECT_FALSE(before_ < before_);
    EXPECT_TRUE (before_ <= before_);
    EXPECT_FALSE(before_ > before_);
    EXPECT_TRUE (before_ >= before_);
}

TEST_F(IntSpanOrderTest, Subspans) {
    auto sub = before_.subspan(0, 1);
    EXPECT_LT(sub, before_);
    EXPECT_LE(sub, before_);
    EXPECT_GT(before_, sub);
    EXPECT_GE(before_, sub);
    EXPECT_FALSE(sub > before_);
    EXPECT_FALSE(before_ < sub);
}

TEST_F(IntSpanOrderTest, EmptySpan) {
    ZF::Span<int> empty;
    EXPECT_FALSE(empty < empty);
    EXPECT_TRUE (empty <= empty);
    EXPECT_FALSE(empty > empty);
    EXPECT_TRUE (empty >= empty);

    EXPECT_LT(empty, before_);
    EXPECT_LE(empty, before_);
    EXPECT_GT(before_, empty);
    EXPECT_GE(before_, empty);
}

// ---------------------------------------------------------------------------
// Size constraint
// ---------------------------------------------------------------------------

struct BigStruct { char bytes[10000]; };

TEST(Span, SpanSize) {
    EXPECT_LE(sizeof(ZF::Span<int>),       2 * sizeof(void*));
    EXPECT_LE(sizeof(ZF::Span<BigStruct>), 2 * sizeof(void*));
}

// ---------------------------------------------------------------------------
// std::hash
// ---------------------------------------------------------------------------

TEST(Span, Hash) {
    std::hash<ZF::Span<const int>> hasher;

    int arr[] = {1, 2, 3, 4};
    ZF::Span<const int> s1(arr, 3);
    ZF::Span<const int> s2(arr, 3);  // same data, same length
    ZF::Span<const int> s3(arr, 2);  // shorter

    EXPECT_EQ(hasher(s1), hasher(s2));   // identical content 鈫?same hash
    EXPECT_NE(hasher(s1), hasher(s3));   // different length 鈫?(very likely) different
}

TEST(Span, HashEmptySpan) {
    std::hash<ZF::Span<const int>> hasher;
    ZF::Span<const int> empty;
    // Should not crash and should be deterministic.
    EXPECT_EQ(hasher(empty), hasher(empty));
}

} // namespace
