// Deterministic replacements for the glibc libm transcendentals the
// compressor uses (exp, expf, exp2f, log, logf, log2, log2f, log10, tanh,
// tanhf, sinf, cosf, sincosf; plus the exact llround).  Defining them here makes the executable's own
// definitions win over libm (static link: libm.a members are not pulled; dynamic
// link: the executable's symbols interpose), so the coded probabilities no
// longer depend on the libm version or its CPU-dispatched variants.
//
// Only IEEE basic operations (+ - * /, floor via roundsd) are used; this file
// must be compiled WITHOUT -ffast-math and with -ffp-contract=off (see
// makefile), so its results are bit-identical on every x86-64 host.
// Accuracy: double versions within a few ulp; float versions are computed in
// double and rounded (nearly always correctly rounded).
//
// Build with -DNO_DETMATH to fall back to libm (bisection).
#ifndef NO_DETMATH
#include <stdint.h>
#include <string.h>

namespace {

inline double bits_to_double(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
inline uint64_t double_to_bits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
inline double rint_d(double x) { return __builtin_floor(x + 0.5); }

const double kLn2Hi = 6.93147180369123816490e-01;  // fdlibm split of ln 2
const double kLn2Lo = 1.90821492927058770002e-10;
const double kInvLn2 = 1.44269504088896338700e+00;
const double kInf = __builtin_inf();
const double kNan = __builtin_nan("");

// 2^k for integer k in [-1074, 1023]
inline double pow2i(int k) {
  if (k >= -1022) return bits_to_double(uint64_t(k + 1023) << 52);
  return bits_to_double(uint64_t(1) << (k + 1074));
}

// e^r - 1 for |r| <= 0.35 (Taylor to r^16; truncation < 1e-19 relative)
inline double expm1_small(double r) {
  // Horner: r + r^2/2! + ... + r^16/16!
  static const double c[17] = {0, 1, 1.0 / 2, 1.0 / 6, 1.0 / 24, 1.0 / 120,
      1.0 / 720, 1.0 / 5040, 1.0 / 40320, 1.0 / 362880, 1.0 / 3628800,
      1.0 / 39916800, 1.0 / 479001600, 1.0 / 6227020800.0,
      1.0 / 87178291200.0, 1.0 / 1307674368000.0, 1.0 / 20922789888000.0};
  double p = c[16];
  for (int n = 15; n >= 1; --n) p = c[n] + r * p;
  return r * p;
}

double det_exp(double x) {
  if (x != x) return x;
  if (x > 709.782712893384) return kInf;
  if (x < -745.2) return 0.0;
  double k = rint_d(x * kInvLn2);
  double r = (x - k * kLn2Hi) - k * kLn2Lo;  // |r| <= ~0.347
  double e = 1.0 + expm1_small(r);
  int ki = int(k);
  if (ki > 1023) return e * 2.0 * pow2i(ki - 1);
  if (ki < -1022) return (e * pow2i(ki + 600)) * pow2i(-600);
  return e * pow2i(ki);
}

double det_expm1(double x) {
  if (x > -0.34 && x < 0.34) return expm1_small(x);
  return det_exp(x) - 1.0;
}

double det_log(double x) {
  if (x != x) return x;
  if (x < 0) return kNan;
  if (x == 0) return -kInf;
  if (x == kInf) return x;
  uint64_t u = double_to_bits(x);
  int e = int((u >> 52) & 0x7FF);
  if (e == 0) {  // subnormal
    x *= 18014398509481984.0;  // 2^54
    u = double_to_bits(x);
    e = int((u >> 52) & 0x7FF) - 54;
  }
  e -= 1023;
  double m = bits_to_double((u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
  if (m > 1.4142135623730951) { m *= 0.5; ++e; }
  // log m = 2 atanh(s), s = (m - 1) / (m + 1), |s| <= 0.1716
  double f = m - 1.0;
  double s = f / (m + 1.0);
  double s2 = s * s;
  double p = 1.0 / 23;
  for (int n = 21; n >= 3; n -= 2) p = 1.0 / n + s2 * p;
  // fdlibm arrangement: log(1+f) = f - (hfsq - s*(hfsq + R)),
  // R = 2 s^2 (1/3 + s^2/5 + ...)
  double hfsq = 0.5 * f * f;
  double R = 2.0 * s2 * p;
  double logm = f - (hfsq - s * (hfsq + R));
  return (double(e) * kLn2Hi) + (logm + double(e) * kLn2Lo);
}

// sin / cos of |r| <= pi/4 (Taylor; truncation < 1e-19)
inline double sin_small(double r) {
  double r2 = r * r;
  double p = -1.0 / 1307674368000.0;           // -1/15!
  p = 1.0 / 6227020800.0 + r2 * p;             // 1/13!
  p = -1.0 / 39916800.0 + r2 * p;              // -1/11!
  p = 1.0 / 362880.0 + r2 * p;                 // 1/9!
  p = -1.0 / 5040.0 + r2 * p;                  // -1/7!
  p = 1.0 / 120.0 + r2 * p;                    // 1/5!
  p = -1.0 / 6.0 + r2 * p;                     // -1/3!
  return r + r * r2 * p;
}
inline double cos_small(double r) {
  double r2 = r * r;
  double p = 1.0 / 20922789888000.0;           // 1/16!
  p = -1.0 / 87178291200.0 + r2 * p;           // -1/14!
  p = 1.0 / 479001600.0 + r2 * p;              // 1/12!
  p = -1.0 / 3628800.0 + r2 * p;               // -1/10!
  p = 1.0 / 40320.0 + r2 * p;                  // 1/8!
  p = -1.0 / 720.0 + r2 * p;                   // -1/6!
  p = 1.0 / 24.0 + r2 * p;                     // 1/4!
  return 1.0 - 0.5 * r2 + r2 * r2 * p;
}

// sin and cos of a float argument (accurate for |x| < 2^20; larger: still
// deterministic)
void det_sincos(double x, double* s, double* c) {
  const double kInvPio2 = 6.36619772367581382433e-01;
  const double kPio2_1 = 1.57079632673412561417e+00;   // fdlibm: 33-bit head
  const double kPio2_1t = 6.07710050650619224932e-11;  // pi/2 - kPio2_1
  double k = rint_d(x * kInvPio2);
  double r = (x - k * kPio2_1) - k * kPio2_1t;  // k*kPio2_1 exact for |k| < 2^20
  double sr = sin_small(r), cr = cos_small(r);
  int q = int(int64_t(k) & 3);
  switch (q) {
    case 0: *s = sr; *c = cr; break;
    case 1: *s = cr; *c = -sr; break;
    case 2: *s = -sr; *c = -cr; break;
    default: *s = -cr; *c = sr; break;
  }
}

double det_tanh(double x) {
  if (x != x) return x;
  double a = x < 0 ? -x : x;
  if (a > 22.0) return x < 0 ? -1.0 : 1.0;
  double t = det_expm1(2.0 * a);
  double r = t / (t + 2.0);
  return x < 0 ? -r : r;
}

}  // namespace

extern "C" {
double exp(double x) { return det_exp(x); }
float expf(float x) { return float(det_exp(x)); }
float exp2f(float x) { return float(det_exp(double(x) * 6.93147180559945309417e-01)); }
double log(double x) { return det_log(x); }
float logf(float x) { return float(det_log(x)); }
double log2(double x) { return det_log(x) * kInvLn2; }
float log2f(float x) { return float(det_log(x) * kInvLn2); }
double log10(double x) { return det_log(x) * 4.34294481903251827651e-01; }
double tanh(double x) { return det_tanh(x); }
float tanhf(float x) { return float(det_tanh(x)); }
float sinf(float x) { double s, c; det_sincos(x, &s, &c); return float(s); }
float cosf(float x) { double s, c; det_sincos(x, &s, &c); return float(c); }
// exact (no rounding involved); defined here so the binary needs no libm
long long llround(double x) {
  double t = __builtin_trunc(x);
  double d = x - t;  // exact
  if (d >= 0.5) t += 1.0;
  else if (d <= -0.5) t -= 1.0;
  return (long long)t;
}
void sincosf(float x, float* s, float* c) {
  double sd, cd;
  det_sincos(x, &sd, &cd);
  *s = float(sd);
  *c = float(cd);
}
}
#endif
