#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <xsimd/xsimd.hpp>
template <class T> void run(int c)
{
    using B = xsimd::batch<T>;
    volatile T a = T(1.5), b = T(2.5);
    volatile double r = 0;
    switch (c)
    {
    case 0: r = std::nextafter(T(a), (std::numeric_limits<T>::max)()); break;
    case 1: r = std::ldexp(T(a), 5); break;
    case 2: r = std::pow(T(a), T(b)); break;
    case 3: r = std::exp2(double(a)) + std::fmod(double(b), 1.) + std::log(double(a)); break;
    case 4: r = xsimd::pow(B(T(a)), B(T(b))).get(0); break;
    case 5: r = std::fesetround(FE_TONEAREST); break;
    case 6: r = std::fesetround(FE_UPWARD); std::fesetround(FE_TONEAREST); break;
    case 7: r = std::fegetround(); break;
    case 8: std::fesetround(FE_UPWARD); r = xsimd::pow(B(T(a)), B(T(b))).get(0); std::fesetround(FE_TONEAREST); break;
    }
    std::printf("case %d size %d result %.9g\n", c, int(sizeof(T)), double(r));
}
int main(int, char** v) { v[2][0] == 'f' ? run<float>(std::atoi(v[1])) : run<double>(std::atoi(v[1])); return 0; }
