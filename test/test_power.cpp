/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include "xsimd/xsimd.hpp"
#ifndef XSIMD_NO_SUPPORTED_ARCHITECTURE

#include "test_utils.hpp"

#include <cfenv>

template <class B>
struct power_test
{
    using batch_type = B;
    using value_type = typename B::value_type;
    static constexpr size_t size = B::size;
    using vector_type = std::vector<value_type>;

    size_t nb_input;
    vector_type zero_input;
    vector_type zlhs_input;
    vector_type lhs_input;
    vector_type rhs_input;
    vector_type expected;

    power_test()
    {
        nb_input = size * 10000;
        zero_input.resize(nb_input);
        zlhs_input.resize(nb_input);
        lhs_input.resize(nb_input);
        rhs_input.resize(nb_input);
        for (size_t i = 0; i < nb_input; ++i)
        {
            zero_input[i] = 0;
            lhs_input[i] = value_type(i / 4 + 1.2 * std::sqrt(i + 0.25));
            zlhs_input[i] = lhs_input[i] * (i % 2);
            rhs_input[i] = value_type(10.2 / (i + 2) + 0.25);
        }

        expected.resize(nb_input);
    }

    // pow returns each result that value_type can represent, for example 3^2 = 9.
    void test_pow_exact()
    {
        const auto limit = std::ldexp(value_type(1), std::numeric_limits<value_type>::digits);
        for (int base = 2; base <= 10; ++base)
        {
            value_type expected(1);
            for (int n = 1; expected * base <= limit; ++n)
            {
                expected *= base;
                CAPTURE(base);
                CAPTURE(n);
                CHECK_EQ(pow(batch_type(base), batch_type(n)).get(0), expected);
                CHECK_EQ(pow(batch_type(-base), batch_type(n)).get(0), n % 2 ? -expected : expected);
            }
            CHECK_EQ(pow(batch_type(base * base), batch_type(0.5)).get(0), value_type(base));
        }
        const auto min = (std::numeric_limits<value_type>::min)();
        const auto max = (std::numeric_limits<value_type>::max)();
        CHECK_EQ(pow(batch_type(min), batch_type(1)).get(0), min);
        CHECK_EQ(pow(batch_type(max), batch_type(1)).get(0), max);
    }

    // The sampled error of pow for results over the full exponent range.
    void test_pow_ulp()
    {
        using limits = std::numeric_limits<value_type>;
        // At sampled points, pow and std::pow agree within 2 ulp.
        const value_type max_ulp = 2;
#if defined(__FAST_MATH__) || (XSIMD_WITH_NEON && !XSIMD_WITH_NEON64)
        const double log_min = std::log(double((limits::min)() / limits::epsilon())); // a subnormal result or ulp can be 0
#else
        const double log_min = std::log(double(limits::denorm_min()));
#endif
        const double log_max = std::log(double((limits::max)()));
        // Fast-math turns pow(exp2(a), b) into the less exact exp2(a * b), so a separate loop makes the inputs.
        vector_type base(nb_input), exponent(nb_input);
        for (size_t i = 0; i < nb_input; ++i)
        {
            const double t = (double(i) + 0.5) / double(nb_input);
            const double u = std::fmod(double(i) * 0.6180339887498949, 1.);
            // Odd lanes have a base near 1, which needs a large exponent.
            const double x = i % 2 ? 1 + std::exp2(-1 - 20 * u) : std::exp2(limits::min_exponent * (1 - u) + (limits::max_exponent - 1) * u);
            base[i] = value_type(x);
            exponent[i] = value_type((log_min + (log_max - log_min) * t) / std::log(double(base[i])));
        }
        value_type error(0), error_base(0), error_exponent(0);
        for (size_t i = 0; i < nb_input; i += size)
        {
            std::array<value_type, size> result;
            pow(batch_type::load_unaligned(&base[i]), batch_type::load_unaligned(&exponent[i])).store_unaligned(result.data());
            for (size_t j = 0; j < size; ++j)
            {
                const value_type expected = std::pow(base[i + j], exponent[i + j]);
                const value_type ulp = std::nextafter(expected, (limits::max)()) - expected;
                const value_type lane_error = std::abs(result[j] - expected) / ulp;
                if (error <= max_ulp && !(lane_error <= error))
                {
                    error = lane_error;
                    error_base = base[i + j];
                    error_exponent = exponent[i + j];
                }
            }
        }
        CAPTURE(error_base);
        CAPTURE(error_exponent);
        CHECK_LE(error, max_ulp);
    }

    void test_power_functions()
    {
        // pow
        {
            std::transform(lhs_input.cbegin(), lhs_input.cend(), rhs_input.cbegin(), expected.begin(),
                           [](const value_type& l, const value_type& r)
                           { return std::pow(l, r); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type lhs_in, rhs_in, out, ref;
                detail::load_batch(lhs_in, lhs_input, i);
                detail::load_batch(rhs_in, rhs_input, i);
                out = pow(lhs_in, rhs_in);
                detail::load_batch(ref, expected, i);
                INFO("pow");
                CHECK_BATCH_EQ(ref, out);
            }
        }
        // pow zero
        {
            std::transform(zlhs_input.cbegin(), zlhs_input.cend(), rhs_input.cbegin(), expected.begin(),
                           [](const value_type& l, const value_type& r)
                           { return std::pow(l, r); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type zlhs_in, rhs_in, out, ref;
                detail::load_batch(zlhs_in, zlhs_input, i);
                detail::load_batch(rhs_in, rhs_input, i);
                out = pow(zlhs_in, rhs_in);
                detail::load_batch(ref, expected, i);
                INFO("0 ^ x");
                CHECK_BATCH_EQ(ref, out);
            }

// use of undeclared identifier '_MM_SET_EXCEPTION_MASK for emscripten
#if defined(__SSE__) && !defined(EMSCRIPTEN)
            // Test with FE_INVALID...
            unsigned mask = _MM_GET_EXCEPTION_MASK();
            _MM_SET_EXCEPTION_MASK(mask & ~_MM_MASK_INVALID);
            std::vector<value_type> computed(nb_input);
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type zlhs_in, rhs_in, out;
                detail::load_batch(zlhs_in, zlhs_input, i);
                detail::load_batch(rhs_in, rhs_input, i);
                out = pow(zlhs_in, rhs_in);
                detail::store_batch(out, computed, i);
            }
            _MM_SET_EXCEPTION_MASK(mask);
            // Compare after the restore: the comparison raises FE_INVALID on
            // inf/NaN lanes and would trap with the exception unmasked.
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type ref, out;
                detail::load_batch(ref, expected, i);
                detail::load_batch(out, computed, i);
                INFO("0 ^ x with exception");
                CHECK_BATCH_EQ(ref, out);
            }
#endif
        }
        CHECK(xsimd::all(pow(batch_type(0), batch_type(0)) == batch_type(1)));
#ifndef __FAST_MATH__
        const auto nan = std::numeric_limits<value_type>::quiet_NaN();
        const auto inf = std::numeric_limits<value_type>::infinity();
        CHECK(xsimd::all(pow(batch_type(nan), batch_type(0)) == batch_type(1)));
        CHECK(xsimd::all(pow(batch_type(1), batch_type(nan)) == batch_type(1)));
        CHECK(xsimd::all(pow(batch_type(-1), batch_type(inf)) == batch_type(1)));
        // Subtracting one here rounds to an even integer.
        const auto large_even = std::ldexp(value_type(1), std::numeric_limits<value_type>::digits) + value_type(2);
        CHECK(xsimd::all(pow(batch_type(-1), batch_type(large_even)) == batch_type(1)));
        // A zero or infinite result is exact in each rounding mode.
        // One pow call for all cases, because MSVC gives each inlined call its own part of the stack.
        const struct
        {
            value_type base, exponent, expected;
        } cases[] = {
            { 0, 2, 0 }, { 0, -2, inf }, { inf, 2, inf }, { inf, -2, 0 }, { 2, inf, inf }, { 2, -inf, 0 },
            // The sign with an odd, even and non-integer exponent.
            { value_type(-0.), 3, value_type(-0.) },
            { value_type(-0.), 2, 0 },
            { value_type(-0.), -3, -inf },
            { -inf, 3, -inf },
            { -inf, value_type(0.5), inf },
            { -inf, value_type(-0.5), 0 }
        };
        for (const int mode : {
                 FE_TONEAREST,
#ifdef FE_UPWARD
                 FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO
#endif
             })
        {
            for (const auto& c : cases)
            {
                volatile value_type base = c.base, exponent = c.exponent; // read after the mode change
                std::fesetround(mode);
                const batch_type out = pow(batch_type(base), batch_type(exponent));
                std::fesetround(FE_TONEAREST);
                CAPTURE(mode);
                CAPTURE(c.base);
                CAPTURE(c.exponent);
                CHECK(xsimd::all(out == batch_type(c.expected)));
                CHECK(xsimd::all(value_type(1) / out == batch_type(value_type(1) / c.expected)));
            }
        }

        // pow 0^-x
        {
            std::transform(zero_input.cbegin(), zero_input.cend(), rhs_input.cbegin(), expected.begin(),
                           [](const value_type& z, const value_type& r)
                           { return std::pow(z, -r); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type zero_in, rhs_in, out, ref;
                detail::load_batch(zero_in, zero_input, i);
                detail::load_batch(rhs_in, rhs_input, i);
                out = pow(zero_in, -rhs_in);
                detail::load_batch(ref, expected, i);
                INFO("pow(0, -x)");
                CHECK_BATCH_EQ(ref, out);
            }
        }
#endif
        // ipow
        {
            long k = 0;
            std::transform(lhs_input.cbegin(), lhs_input.cend(), expected.begin(),
                           [&k, this](const value_type& l)
                           { auto arg = k / size / 8000 - nb_input / size / 8000 / 2; ++k; return std::pow(l, arg); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type lhs_in, out, ref;
                detail::load_batch(lhs_in, lhs_input, i);
                out = pow(lhs_in, i / size / 8000 - nb_input / size / 8000 / 2);
                detail::load_batch(ref, expected, i);
                INFO("ipow");
                CHECK_BATCH_EQ(ref, out);
            }
        }
        // hypot
        {
            std::transform(lhs_input.cbegin(), lhs_input.cend(), rhs_input.cbegin(), expected.begin(),
                           [](const value_type& l, const value_type& r)
                           { return std::hypot(l, r); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type lhs_in, rhs_in, out, ref;
                detail::load_batch(lhs_in, lhs_input, i);
                detail::load_batch(rhs_in, rhs_input, i);
                out = hypot(lhs_in, rhs_in);
                detail::load_batch(ref, expected, i);
                INFO("hypot");
                CHECK_BATCH_EQ(ref, out);
            }
        }
        // cbrt
        {
            std::transform(lhs_input.cbegin(), lhs_input.cend(), expected.begin(),
                           [](const value_type& l)
                           { return std::cbrt(l); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type lhs_in, out, ref;
                detail::load_batch(lhs_in, lhs_input, i);
                out = cbrt(lhs_in);
                detail::load_batch(ref, expected, i);
                INFO("cbrt");
                CHECK_BATCH_EQ(ref, out);
            }
        }
    }
};

TEST_CASE_TEMPLATE("[power]", B, BATCH_FLOAT_TYPES)
{
    power_test<B> Test;
    Test.test_pow_exact();
    Test.test_pow_ulp();
    Test.test_power_functions();
}
#endif
