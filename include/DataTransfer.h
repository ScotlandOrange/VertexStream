#pragma once

#include "span.hpp"
#include "strided_span.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ZF {
namespace Container {

// ============================================================================
// DataTransfer
// ============================================================================

/**
 * @brief Data copy utility for trivially copyable elements.
 *
 * Provides a unified interface for copying between contiguous (span) and
 * strided (strided_span) layouts, using std::memcpy for all paths.
 *
 * Transfer patterns:
 *   - gather:      strided_span -> span  (strided to contiguous)
 *   - scatter:     span -> strided_span  (contiguous to strided)
 *   - copy:        span -> span         (contiguous to contiguous)
 *   - stridedCopy: strided_span -> strided_span (strided to strided)
 */
class DataTransfer {
public:
    /**
     * @brief Gather: copy elements from a strided source into a contiguous destination.
     *
     * @tparam T Trivially copyable element type.
     * @param src  Source strided view.
     * @param dst  Destination contiguous span. Must have dst.size() >= src.size().
     *
     * @code
     *   auto positions = make_strided_span(std::as_const(verts), &Vertex::position);
     *   std::vector<Vec3> packed(positions.size());
     *   DataTransfer::gather(positions, span<Vec3>(packed));
     * @endcode
     */
    template <typename T>
    static void gather(strided_span<const T> src, span<T> dst) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "DataTransfer requires trivially copyable types");
        assert(dst.size() >= src.size() &&
               "DataTransfer::gather: destination too small");

        if (src.empty()) return;

        if (src.is_contiguous()) {
            std::memcpy(dst.data(), &src[0], src.size() * sizeof(T));
        } else {
            for (std::size_t i = 0; i < src.size(); ++i) {
                std::memcpy(&dst[i], &src[i], sizeof(T));
            }
        }
    }

    /**
     * @brief Scatter: copy elements from a contiguous source into a strided destination.
     *
     * @tparam T Trivially copyable element type.
     * @param src  Source contiguous span.
     * @param dst  Destination strided view. Must have dst.size() >= src.size().
     *
     * @code
     *   std::vector<Vec3> positions = { ... };
     *   auto dst = make_strided_span(verts, &Vertex::position);
     *   DataTransfer::scatter(span<const Vec3>(positions), dst);
     * @endcode
     */
    template <typename T>
    static void scatter(span<const T> src, strided_span<T> dst) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "DataTransfer requires trivially copyable types");
        assert(dst.size() >= src.size() &&
               "DataTransfer::scatter: destination too small");

        if (src.empty()) return;

        if (dst.is_contiguous()) {
            std::memcpy(&dst[0], src.data(), src.size() * sizeof(T));
        } else {
            for (std::size_t i = 0; i < src.size(); ++i) {
                std::memcpy(&dst[i], &src[i], sizeof(T));
            }
        }
    }

    /**
     * @brief Copy: contiguous source to contiguous destination.
     *
     * @tparam T Trivially copyable element type.
     * @param src  Source contiguous span.
     * @param dst  Destination contiguous span. Must have dst.size() >= src.size().
     *
     * @code
     *   DataTransfer::copy(span<const float>(src), span<float>(dst));
     * @endcode
     */
    template <typename T>
    static void copy(span<const T> src, span<T> dst) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "DataTransfer requires trivially copyable types");
        assert(dst.size() >= src.size() &&
               "DataTransfer::copy: destination too small");

        if (src.empty()) return;
        std::memcpy(dst.data(), src.data(), src.size() * sizeof(T));
    }

    /**
     * @brief StridedCopy: strided source to strided destination.
     *
     * @tparam T Trivially copyable element type.
     * @param src  Source strided view.
     * @param dst  Destination strided view. Must have dst.size() >= src.size().
     *
     * @code
     *   auto srcPos = make_strided_span(std::as_const(bigVerts), &BigVertex::pos);
     *   auto dstPos = make_strided_span(smallVerts, &SmallVertex::pos);
     *   DataTransfer::stridedCopy(srcPos, dstPos);
     * @endcode
     */
    template <typename T>
    static void stridedCopy(strided_span<const T> src, strided_span<T> dst) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "DataTransfer requires trivially copyable types");
        assert(dst.size() >= src.size() &&
               "DataTransfer::stridedCopy: destination too small");

        if (src.empty()) return;

        if (src.is_contiguous() && dst.is_contiguous()) {
            std::memcpy(&dst[0], &src[0], src.size() * sizeof(T));
        } else {
            for (std::size_t i = 0; i < src.size(); ++i) {
                std::memcpy(&dst[i], &src[i], sizeof(T));
            }
        }
    }
};

} // namespace Container
} // namespace ZF
