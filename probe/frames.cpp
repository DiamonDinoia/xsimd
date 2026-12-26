#include "xsimd/xsimd.hpp"
using bf = xsimd::batch<float>;
using bd = xsimd::batch<double>;
#define F __declspec(noinline)
#define P1 x = xsimd::pow(x, y);
#define P4 P1 P1 P1 P1
#define P8 P4 P4
#define P16 P8 P8
#define P32 P16 P16
F bf frame_f1(bf x, bf y) { P1 return x; }
F bf frame_f4(bf x, bf y) { P4 return x; }
F bf frame_f8(bf x, bf y) { P8 return x; }
F bf frame_f16(bf x, bf y) { P16 return x; }
F bf frame_f32(bf x, bf y) { P32 return x; }
F bd frame_d1(bd x, bd y) { P1 return x; }
F bd frame_d4(bd x, bd y) { P4 return x; }
F bd frame_d8(bd x, bd y) { P8 return x; }
F bd frame_d16(bd x, bd y) { P16 return x; }
F bd frame_d32(bd x, bd y) { P32 return x; }
