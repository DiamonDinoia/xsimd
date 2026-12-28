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

#ifndef XSIMD_STD_SIMD_ARCH_HPP
#define XSIMD_STD_SIMD_ARCH_HPP

#include "../types/xsimd_std_simd_register.hpp"
#include "./xsimd_emulated.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <type_traits>

#if XSIMD_WITH_STD_SIMD

namespace xsimd
{
    namespace kernel
    {
        using namespace types;

        namespace detail
        {
#if defined(__cpp_lib_simd) || defined(__glibcxx_simd)
            // The widest std vector that divides N lanes of type T.
            template <class T, size_t N>
            using std_vec_t = std::simd::vec<T, std::gcd(int(N), int(std::simd::vec<T>::size()))>;

            template <class V, class T>
            XSIMD_INLINE V std_load(T const* lanes) noexcept { return std::simd::unchecked_load<V>(lanes, V::size()); }

            template <class T, class Abi>
            XSIMD_INLINE void std_store(std::simd::basic_vec<T, Abi> const& v, T* lanes) noexcept { std::simd::unchecked_store(v, lanes, v.size()); }

            template <size_t Bytes, class Abi>
            XSIMD_INLINE auto std_lanes(std::simd::basic_mask<Bytes, Abi> const& m) noexcept { return -m; }
#else
            template <class T, size_t N>
            using std_vec_t = std::experimental::simd<T, std::experimental::simd_abi::deduce_t<T, std::gcd(N, std::experimental::native_simd<T>::size())>>;

            template <class V, class T>
            XSIMD_INLINE V std_load(T const* lanes) noexcept { return V(lanes, std::experimental::element_aligned); }

            template <class T, class Abi>
            XSIMD_INLINE void std_store(std::experimental::simd<T, Abi> const& v, T* lanes) noexcept { v.copy_to(lanes, std::experimental::element_aligned); }

            template <class T, class Abi>
            XSIMD_INLINE auto std_lanes(std::experimental::simd_mask<T, Abi> const& m) noexcept
            {
                std::experimental::simd<T, Abi> v(T(0));
                where(m, v) = xsimd::bitwise_cast<T>(std_simd_lane_t<T>(-1));
                return v;
            }
#endif
            template <class V>
            XSIMD_INLINE V const& std_lanes(V const& v) noexcept { return v; }

            // The bits of the lanes in a std vector V.
            template <class V, class T>
            XSIMD_INLINE V std_cast(T const* lanes) noexcept
            {
                typename V::value_type buffer[V::size()];
                std::memcpy(buffer, lanes, sizeof(buffer));
                return std_load<V>(buffer);
            }

            // Runs func on std vectors with lanes of type U, which take the bits of the lanes of bs.
            template <class R, class U, class F, class... Bs>
            XSIMD_INLINE R std_apply(F func, Bs const&... bs) noexcept
            {
                using V = std_vec_t<U, R::size>;
                typename R::register_type r;
                for (size_t i = 0; i < R::size; i += V::size())
                {
                    auto const v = std_lanes(func(std_cast<V>(&bs.data[i])...));
                    typename std::decay_t<decltype(v)>::value_type buffer[V::size()];
                    std_store(v, buffer);
                    std::memcpy(&r[i], buffer, sizeof(buffer));
                }
                return r;
            }

            // Folds b into one std vector.
            template <class U, class F, class B>
            XSIMD_INLINE auto std_fold(F func, B const& b) noexcept
            {
                using V = std_vec_t<U, B::size>;
                V r = std_cast<V>(&b.data[0]);
                for (size_t i = V::size(); i < B::size; i += V::size())
                    r = func(r, std_cast<V>(&b.data[i]));
                return r;
            }

            // Signed lanes wrap only as unsigned ones: a std vector does not promote them to int.
            template <class T>
            using std_wrap_t = std::conditional_t<std::is_integral_v<T>, as_unsigned_integer_t<T>, T>;
        }

        // add
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> add(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch<T, A>, detail::std_wrap_t<T>>(std::plus<> {}, self, other);
        }

        // all
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE bool all(batch_bool<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return all_of(detail::std_fold<std_simd_lane_t<T>>(std::bit_and<> {}, self) != std_simd_lane_t<T>(0));
        }

        // any
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE bool any(batch_bool<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return any_of(detail::std_fold<std_simd_lane_t<T>>(std::bit_or<> {}, self) != std_simd_lane_t<T>(0));
        }

        // bitwise_and
        template <class A, class T, template <class, class> class B, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE B<T, A> bitwise_and(B<T, A> const& self, B<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<B<T, A>, std_simd_lane_t<T>>(std::bit_and<> {}, self, other);
        }

        // bitwise_andnot
        template <class A, class T, template <class, class> class B, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE B<T, A> bitwise_andnot(B<T, A> const& self, B<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<B<T, A>, std_simd_lane_t<T>>([](auto const& x, auto const& y)
                                                                  { return x & ~y; }, self, other);
        }

        // bitwise_not
        template <class A, class T, template <class, class> class B, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE B<T, A> bitwise_not(B<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<B<T, A>, std_simd_lane_t<T>>(std::bit_not<> {}, self);
        }

        // bitwise_or
        template <class A, class T, template <class, class> class B, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE B<T, A> bitwise_or(B<T, A> const& self, B<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<B<T, A>, std_simd_lane_t<T>>(std::bit_or<> {}, self, other);
        }

        // bitwise_xor
        template <class A, class T, template <class, class> class B, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE B<T, A> bitwise_xor(B<T, A> const& self, B<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<B<T, A>, std_simd_lane_t<T>>(std::bit_xor<> {}, self, other);
        }

        // decr_if
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> decr_if(batch<T, A> const& self, batch_bool<T, A> const& mask, requires_arch<std_simd<N>>) noexcept
        {
            return self - batch<T, A>(mask);
        }

        // div
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size, class = std::enable_if_t<std::is_floating_point_v<T> || sizeof(T) == sizeof(int)>>
        XSIMD_INLINE batch<T, A> div(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch<T, A>, T>(std::divides<> {}, self, other);
        }

        // eq
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> eq(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch_bool<T, A>, T>(std::equal_to<> {}, self, other);
        }

        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> eq(batch_bool<T, A> const& self, batch_bool<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch_bool<T, A>, std_simd_lane_t<T>>(std::equal_to<> {}, self, other);
        }

        // from_bool
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> from_bool(batch_bool<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return select(self, batch<T, A>(T(1)), batch<T, A>(T(0)));
        }

        // from_mask
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> from_mask(batch_bool<T, A> const&, uint64_t mask, requires_arch<std_simd<N>>) noexcept
        {
            typename batch_bool<T, A>::register_type r;
            for (size_t i = 0; i < batch_bool<T, A>::size; ++i)
                r[i] = -std_simd_lane_t<T>((mask >> i) & 1);
            return r;
        }

        // incr_if
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> incr_if(batch<T, A> const& self, batch_bool<T, A> const& mask, requires_arch<std_simd<N>>) noexcept
        {
            return self + batch<T, A>(mask);
        }

        // isnan
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> isnan(batch<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return self != self;
        }

        // le
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> le(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch_bool<T, A>, T>(std::less_equal<> {}, self, other);
        }

        // lt
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> lt(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch_bool<T, A>, T>(std::less<> {}, self, other);
        }

        // mask
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE uint64_t mask(batch_bool<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            uint64_t r = 0;
            for (size_t i = 0; i < batch_bool<T, A>::size; ++i)
                r |= uint64_t(self.data[i]) & (uint64_t(1) << i);
            return r;
        }

        // mul
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> mul(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch<T, A>, detail::std_wrap_t<T>>(std::multiplies<> {}, self, other);
        }

        // neg
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> neg(batch<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch<T, A>, detail::std_wrap_t<T>>(std::negate<> {}, self);
        }

        // neq
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> neq(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch_bool<T, A>, T>(std::not_equal_to<> {}, self, other);
        }

        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch_bool<T, A> neq(batch_bool<T, A> const& self, batch_bool<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return self ^ other;
        }

        // reduce_add
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE T reduce_add(batch<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            return T(reduce(detail::std_fold<detail::std_wrap_t<T>>(std::plus<> {}, self), std::plus<> {}));
        }

        // select
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> select(batch_bool<T, A> const& cond, batch<T, A> const& true_br, batch<T, A> const& false_br, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch<T, A>, std_simd_lane_t<T>>([](auto const& c, auto const& t, auto const& f)
                                                                      { return (c & t) | (f & ~c); }, cond, true_br, false_br);
        }

        // set
        template <class T, size_t N, class... Values>
        XSIMD_INLINE batch<T, std_simd<N>> set(batch<T, std_simd<N>> const&, requires_arch<std_simd<N>>, Values... values) noexcept
        {
            static_assert(sizeof...(Values) == batch<T, std_simd<N>>::size, "consistent init");
            return typename batch<T, std_simd<N>>::register_type { static_cast<T>(values)... };
        }

        template <class T, size_t N, class... Values>
        XSIMD_INLINE batch_bool<T, std_simd<N>> set(batch_bool<T, std_simd<N>> const&, requires_arch<std_simd<N>>, Values... values) noexcept
        {
            static_assert(sizeof...(Values) == batch<T, std_simd<N>>::size, "consistent init");
            return typename batch_bool<T, std_simd<N>>::register_type { std_simd_lane_t<T>(-static_cast<bool>(values))... };
        }

        // store_aligned
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE void store_aligned(T* mem, batch<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            std::copy(self.data.begin(), self.data.end(), mem);
        }

        // store_unaligned
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE void store_unaligned(T* mem, batch<T, A> const& self, requires_arch<std_simd<N>>) noexcept
        {
            std::copy(self.data.begin(), self.data.end(), mem);
        }

        // sub
        template <class A, class T, size_t N = 8 * sizeof(T) * batch<T, A>::size>
        XSIMD_INLINE batch<T, A> sub(batch<T, A> const& self, batch<T, A> const& other, requires_arch<std_simd<N>>) noexcept
        {
            return detail::std_apply<batch<T, A>, detail::std_wrap_t<T>>(std::minus<> {}, self, other);
        }
    }
}
#endif

#endif
