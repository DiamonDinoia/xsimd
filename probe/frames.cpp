#include "xsimd/xsimd.hpp"
using bf = xsimd::batch<float>;
using bd = xsimd::batch<double>;
#define F __declspec(noinline)
F bf frame_exp_f1(bf x) { return xsimd::exp(x); }
F bf frame_log_f1(bf x) { return xsimd::log(x); }
F bf frame_pow_f1(bf x, bf y) { return xsimd::pow(x, y); }
F bd frame_pow_d1(bd x, bd y) { return xsimd::pow(x, y); }
F bf frame_pow_f4(bf x, bf y) { return xsimd::pow(xsimd::pow(xsimd::pow(xsimd::pow(x, y), y), y), y); }
F bd frame_pow_d4(bd x, bd y) { return xsimd::pow(xsimd::pow(xsimd::pow(xsimd::pow(x, y), y), y), y); }
int main() { return int(frame_exp_f1(bf(1)).get(0) + frame_log_f1(bf(2)).get(0) + frame_pow_f1(bf(1), bf(2)).get(0) + frame_pow_d1(bd(1), bd(2)).get(0) + frame_pow_f4(bf(1), bf(2)).get(0) + frame_pow_d4(bd(1), bd(2)).get(0)); }
