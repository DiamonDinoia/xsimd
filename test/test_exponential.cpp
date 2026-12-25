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

template <class B>
struct exponential_test
{
    using batch_type = B;
    using value_type = typename B::value_type;
    static constexpr size_t size = B::size;
    using vector_type = std::vector<value_type>;

    size_t nb_input;
    vector_type exp_input;
    vector_type log_input;
    vector_type expected;

    exponential_test()
    {
        nb_input = size * 10000;
        exp_input.resize(nb_input);
        log_input.resize(nb_input);
        for (size_t i = 0; i < nb_input; ++i)
        {
            exp_input[i] = value_type(-1.5) + i * value_type(3) / nb_input;
            log_input[i] = value_type(0.001 + i * 100 / nb_input);
        }
        expected.resize(nb_input);
    }

    void test_exponential_functions()
    {
        // exp
        {
            std::transform(exp_input.cbegin(), exp_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::exp(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, exp_input, i);
                out = exp(in);
                detail::load_batch(ref, expected, i);
                INFO("exp");
                CHECK_BATCH_EQ(ref, out);
            }
        }

        // exp2
        {
            std::transform(exp_input.cbegin(), exp_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::exp2(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, exp_input, i);
                out = exp2(in);
                detail::load_batch(ref, expected, i);
                INFO("exp2");
                CHECK_BATCH_EQ(ref, out);
            }
        }

        // exp10
        {
            std::transform(exp_input.cbegin(), exp_input.cend(), expected.begin(),
                           /* imprecise but enough for testing version of exp10 */
                           [](const value_type& v)
                           { return exp(log(10) * v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, exp_input, i);
                out = exp10(in);
                detail::load_batch(ref, expected, i);
                INFO("exp10");
                CHECK_BATCH_EQ(ref, out);
            }
        }

        // expm1
        {
            std::transform(exp_input.cbegin(), exp_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::expm1(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, exp_input, i);
                out = expm1(in);
                detail::load_batch(ref, expected, i);
                INFO("expm1");
                CHECK_BATCH_EQ(ref, out);
            }
        }
    }

    // f is exact to a few units in the last place at both ends of its range: from zero over the
    // subnormal results to the smallest normal values, and from large finite values to infinity.
    template <class F, class R>
    void check_range_ends(const char* name, F f, R scalar_f, double log2_base)
    {
        using limits = std::numeric_limits<value_type>;
        const size_t nb_points = 4096;
        const double width = limits::digits + 4;
        for (double first : { limits::min_exponent - limits::digits - 2., limits::max_exponent + 2 - width })
        {
            for (size_t i = 0; i < nb_points; i += size)
            {
                std::array<value_type, size> in, out;
                for (size_t j = 0; j < size; ++j)
                {
                    in[j] = value_type((first + width * double(i + j) / nb_points) / log2_base);
                }
                f(batch_type::load_unaligned(in.data())).store_unaligned(out.data());
                for (size_t j = 0; j < size; ++j)
                {
                    const value_type ref = scalar_f(in[j]);
                    // finite, so that a finite result does not pass for an infinite reference
                    const value_type tolerance = 4 * limits::epsilon() * (std::min)(ref, (limits::max)()) + limits::denorm_min();
                    INFO(name, ": x = ", in[j], ", result = ", out[j], ", expected = ", ref);
                    CHECK_UNARY(out[j] == ref || std::abs(out[j] - ref) <= tolerance);
                }
            }
        }
        const value_type inf = limits::infinity();
        INFO(name);
        CHECK_UNARY(xsimd::all(f(batch_type(-inf)) == batch_type(0)));
        CHECK_UNARY(xsimd::all(f(batch_type(inf)) == batch_type(inf)));
        CHECK_UNARY(xsimd::all(xsimd::isnan(f(batch_type(limits::quiet_NaN())))));
    }

    void test_range_ends()
    {
        check_range_ends("exp", [](batch_type const& x)
                         { return exp(x); }, [](value_type x)
                         { return std::exp(x); }, 1.4426950408889634);
        check_range_ends("exp2", [](batch_type const& x)
                         { return exp2(x); }, [](value_type x)
                         { return std::exp2(x); }, 1.);
        check_range_ends("exp10", [](batch_type const& x)
                         { return exp10(x); }, [](value_type x)
                         { return std::pow(value_type(10), x); }, 3.3219280948873623);
    }

    void test_log_functions()
    {
        // log
        {
            std::transform(log_input.cbegin(), log_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::log(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, log_input, i);
                out = log(in);
                detail::load_batch(ref, expected, i);
                INFO("log");
                CHECK_BATCH_EQ(ref, out);
            }
        }

        // log2
        {
            std::transform(log_input.cbegin(), log_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::log2(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, log_input, i);
                out = log2(in);
                detail::load_batch(ref, expected, i);
                INFO("log2");
                CHECK_BATCH_EQ(ref, out);
            }
        }

        // log10
        {
            std::transform(log_input.cbegin(), log_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::log10(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, log_input, i);
                out = log10(in);
                detail::load_batch(ref, expected, i);
                INFO("log10");
                CHECK_BATCH_EQ(ref, out);
            }
        }

        // log1p
        {
            std::transform(log_input.cbegin(), log_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::log1p(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, log_input, i);
                out = log1p(in);
                detail::load_batch(ref, expected, i);
                CHECK_BATCH_EQ(ref, out);
            }
        }
    }
};

TEST_CASE_TEMPLATE("[exponential]", B, BATCH_FLOAT_TYPES)
{
    exponential_test<B> Test;

    SUBCASE("exp")
    {
        Test.test_exponential_functions();
    }

#ifndef __FAST_MATH__
    SUBCASE("exp range ends")
    {
        Test.test_range_ends();
    }
#endif

    SUBCASE("log")
    {
        Test.test_log_functions();
    }
}
#endif
