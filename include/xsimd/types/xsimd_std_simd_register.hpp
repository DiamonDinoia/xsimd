/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 * Copyright (c) Marco Barbone                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#ifndef XSIMD_STD_SIMD_REGISTER_HPP
#define XSIMD_STD_SIMD_REGISTER_HPP

#include "./xsimd_emulated_register.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if __cplusplus > 202302L && __has_include(<simd>)
#include <simd>
#endif
// GCC 16 defines only the second macro.
#if !defined(__cpp_lib_simd) && !defined(__glibcxx_simd) && __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

// The AVX-512 comparisons of libstdc++ do not compile with Clang, nor without AVX512BW and AVX512VL.
#if (defined(__cpp_lib_simd) || defined(__glibcxx_simd) || defined(__cpp_lib_experimental_parallel_simd)) && !(defined(__AVX512F__) && (defined(__clang__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)))
#define XSIMD_WITH_STD_SIMD 1
#else
#define XSIMD_WITH_STD_SIMD 0
#endif

namespace xsimd
{
#if XSIMD_WITH_STD_SIMD
    /**
     * @ingroup architectures
     *
     * N bits in std::simd vectors. The other kernels are the loops of emulated<N>, and
     * std_simd<N> is emulated<N> if the standard library has no std::simd.
     */
    template <size_t N>
    struct std_simd : emulated<N>
    {
        static constexpr char const* name() noexcept { return "std_simd"; }
    };

    namespace types
    {
        template <class T, size_t N>
        struct simd_register<T, std_simd<N>> : simd_register<T, emulated<N>>
        {
            using register_type = typename simd_register<T, emulated<N>>::register_type;
            simd_register() = default;
            XSIMD_INLINE simd_register(register_type const& reg) noexcept
                : simd_register<T, emulated<N>> { reg }
            {
            }
        };

        // Not for long double, nor for std::float16_t and similar types: libstdc++ does not compile their comparisons.
        template <class T, size_t N>
        struct has_simd_register<T, std_simd<N>>
            : std::bool_constant<has_simd_register<T, emulated<N>>::value && (!std::is_floating_point_v<T> || std::is_same_v<T, float> || std::is_same_v<T, double>)>
        {
        };

        // Each lane of a mask is 0 or -1 and as wide as T.
        template <class T>
        using std_simd_lane_t = std::conditional_t<sizeof(T) == 1, int8_t, std::conditional_t<sizeof(T) == 2, int16_t, std::conditional_t<sizeof(T) == 4, int32_t, int64_t>>>;

        // Rounds N down: overload resolution for 3 floats also reads the mask of double.
        template <class T, size_t N>
        struct get_bool_simd_register<T, std_simd<N>>
        {
            using type = simd_register<std_simd_lane_t<T>, std_simd<N - N % (8 * sizeof(T))>>;
        };
    }
#else
    template <size_t N>
    using std_simd = emulated<N>;
#endif
}

#endif
