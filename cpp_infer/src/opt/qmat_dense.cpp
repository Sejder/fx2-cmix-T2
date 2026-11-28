#include "qmat_dense.h"
#include "cpu_feat.h"

#include <immintrin.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fx2 {
namespace opt {

namespace {

#ifdef CMIX_TERSE
[[noreturn]] void die_line(int line) {
  std::fprintf(stderr, "%s %d\n", "qm", line);
  std::exit(1);
}
#define die(...) die_line(__LINE__)
#else
[[noreturn]] void die(const char* msg) {
  std::fprintf(stderr, "qmat: %s\n", msg);
  std::exit(1);
}
#endif

// positions of set bits per 8-bit mask; unset slots hold 0 (an in-range row
// index) so the 16 B slack writes of the index list stay harmless.
struct IdxLut {
  alignas(64) uint8_t t[256][8];
  IdxLut() {
    for (int m = 0; m < 256; m++) {
      int k = 0;
      for (int b = 0; b < 8; b++)
        if (m & (1 << b)) t[m][k++] = static_cast<uint8_t>(b);
      for (; k < 8; k++) t[m][k] = 0;
    }
  }
};
const IdxLut g_idxlut;

// default software-prefetch lines per 256 B chunk iteration (distance 2 KB,
// MACHINE.md section 2: +2-6% at L3). 4 lines/chunk = ~full coverage.
constexpr int PFN_DEFAULT = 4;

// ---------------------------------------------------------------------------
// epilogue functors: operator()(g, sums8, scl) for 8-row groups,
//                    g4(g, sums4, scl) for 4-row groups
// ---------------------------------------------------------------------------
struct EpiF32 {
  float* out;
  inline void operator()(int g, __m256i sums, const float* scl) {
    _mm256_storeu_ps(out + 8 * g, _mm256_mul_ps(_mm256_cvtepi32_ps(sums),
                                                _mm256_load_ps(scl)));
  }
  inline void g4(int g, __m128i sums, const float* scl) {
    _mm_storeu_ps(out + 4 * g,
                  _mm_mul_ps(_mm_cvtepi32_ps(sums), _mm_load_ps(scl)));
  }
};

struct EpiAdd {
  float* out;
  inline void operator()(int g, __m256i sums, const float* scl) {
    __m256 t = _mm256_mul_ps(_mm256_cvtepi32_ps(sums), _mm256_load_ps(scl));
    _mm256_storeu_ps(out + 8 * g, _mm256_add_ps(_mm256_loadu_ps(out + 8 * g), t));
  }
  inline void g4(int g, __m128i sums, const float* scl) {
    __m128 t = _mm_mul_ps(_mm_cvtepi32_ps(sums), _mm_load_ps(scl));
    _mm_storeu_ps(out + 4 * g, _mm_add_ps(_mm_loadu_ps(out + 4 * g), t));
  }
};

struct EpiI32 {
  int32_t* out;
  inline void operator()(int g, __m256i sums, const float*) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8 * g), sums);
  }
  inline void g4(int g, __m128i sums, const float*) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4 * g), sums);
  }
};

// ---------------------------------------------------------------------------
// core: 8-row groups, d_in <= 256 (NC chunks of 32 columns)
// ---------------------------------------------------------------------------
template <int NC, int PFN, class Epi>
inline void run_g8(const QDense& m, const uint8_t* act, Epi& epi) {
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 64 + NC * 256;
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 64);
    __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act));
    __m256i s0 = _mm256_maddubs_epi16(av, w[0]);
    __m256i s1 = _mm256_maddubs_epi16(av, w[1]);
    __m256i s2 = _mm256_maddubs_epi16(av, w[2]);
    __m256i s3 = _mm256_maddubs_epi16(av, w[3]);
    __m256i s4 = _mm256_maddubs_epi16(av, w[4]);
    __m256i s5 = _mm256_maddubs_epi16(av, w[5]);
    __m256i s6 = _mm256_maddubs_epi16(av, w[6]);
    __m256i s7 = _mm256_maddubs_epi16(av, w[7]);
    for (int k = 0; k < PFN; k++)
      _mm_prefetch(reinterpret_cast<const char*>(gp) + 2048 + 64 * k,
                   _MM_HINT_T0);
    // keep the chunk loop rolled: full unroll makes clang spill 3 of the 8
    // int16 accumulators (measured slower); the rolled body is load-balanced
#if defined(__clang__)
#pragma clang loop unroll(disable)
#else
#pragma GCC unroll 1
#endif
    for (int c = 1; c < NC; c++) {
      const __m256i* wc = w + c * 8;
      for (int k = 0; k < PFN; k++)
        _mm_prefetch(reinterpret_cast<const char*>(gp) + c * 256 + 2048 +
                         64 * k,
                     _MM_HINT_T0);
      av = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(act + 32 * c));
      s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, wc[0]));
      s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, wc[1]));
      s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, wc[2]));
      s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, wc[3]));
      s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, wc[4]));
      s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, wc[5]));
      s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, wc[6]));
      s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, wc[7]));
    }
    // Fast exact horizontal sum of 8 int32 vectors (replaces 6 slow vphaddd)
    __m256i r0 = _mm256_madd_epi16(s0, ones), r1 = _mm256_madd_epi16(s1, ones);
    __m256i r2 = _mm256_madd_epi16(s2, ones), r3 = _mm256_madd_epi16(s3, ones);
    __m256i r4 = _mm256_madd_epi16(s4, ones), r5 = _mm256_madd_epi16(s5, ones);
    __m256i r6 = _mm256_madd_epi16(s6, ones), r7 = _mm256_madd_epi16(s7, ones);
    __m256i t01 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0, r1), _mm256_unpackhi_epi32(r0, r1));
    __m256i t23 = _mm256_add_epi32(_mm256_unpacklo_epi32(r2, r3), _mm256_unpackhi_epi32(r2, r3));
    __m256i t45 = _mm256_add_epi32(_mm256_unpacklo_epi32(r4, r5), _mm256_unpackhi_epi32(r4, r5));
    __m256i t67 = _mm256_add_epi32(_mm256_unpacklo_epi32(r6, r7), _mm256_unpackhi_epi32(r6, r7));
    __m256i q0 = _mm256_add_epi32(_mm256_unpacklo_epi64(t01, t23), _mm256_unpackhi_epi64(t01, t23));
    __m256i q1 = _mm256_add_epi32(_mm256_unpacklo_epi64(t45, t67), _mm256_unpackhi_epi64(t45, t67));
    __m256i sums = _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20),
                                    _mm256_permute2x128_si256(q0, q1, 0x31));
    sums = _mm256_sub_epi32(
        sums, _mm256_load_si256(reinterpret_cast<const __m256i*>(gp)));
    epi(g, sums, reinterpret_cast<const float*>(gp + 32));
  }
}

// ---------------------------------------------------------------------------
// core: 4-row groups, d_in == 768 (24 chunks; widen to int32 every 8 chunks)
// ---------------------------------------------------------------------------
template <int PFN, class Epi>
inline void run_g4_768(const QDense& m, const uint8_t* act, Epi& epi) {
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 32 + 24 * 128;  // 3104
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 32);
    __m256i d0 = _mm256_setzero_si256(), d1 = d0, d2 = d0, d3 = d0;
    for (int b = 0; b < 3; b++) {
      const __m256i* wb = w + b * 32;
      const uint8_t* ab = act + b * 256;
      __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab));
      __m256i s0 = _mm256_maddubs_epi16(av, wb[0]);
      __m256i s1 = _mm256_maddubs_epi16(av, wb[1]);
      __m256i s2 = _mm256_maddubs_epi16(av, wb[2]);
      __m256i s3 = _mm256_maddubs_epi16(av, wb[3]);
      for (int c = 1; c < 8; c++) {
        if (PFN) {
          _mm_prefetch(reinterpret_cast<const char*>(wb) + c * 128 + 2048,
                       _MM_HINT_T0);
          if (PFN > 1)
            _mm_prefetch(reinterpret_cast<const char*>(wb) + c * 128 + 2112,
                         _MM_HINT_T0);
        }
        av = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab + 32 * c));
        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, wb[c * 4 + 0]));
        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, wb[c * 4 + 1]));
        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, wb[c * 4 + 2]));
        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, wb[c * 4 + 3]));
      }
      d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(s0, ones));
      d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(s1, ones));
      d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(s2, ones));
      d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(s3, ones));
    }
    __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1),
                                  _mm256_hadd_epi32(d2, d3));
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(h),
                                 _mm256_extracti128_si256(h, 1));
    sums = _mm_sub_epi32(
        sums, _mm_load_si128(reinterpret_cast<const __m128i*>(gp)));
    epi.g4(g, sums, reinterpret_cast<const float*>(gp + 16));
  }
}

// ---------------------------------------------------------------------------
// AVX512-VNNI (256-bit EVEX, vpdpbusd) variants, runtime-dispatched.
// BIT-IDENTICAL to the AVX2 cores above by construction: all arithmetic is
// exact integer. The AVX2 path sums u8*s8 products in int16 (maddubs pairs +
// add_epi16) and never saturates or wraps, because weights are in [-7,7]
// (qdense_build dies otherwise) and act <= 255: |pair| <= 3570, and at most 8
// chunks are added in int16 (<= 28560 < 32767). vpdpbusd computes the same
// products and adds them straight into int32, so every int32 row dot is the
// same integer; the epilogues are shared. Two accumulator sets (even/odd
// chunks) hide the 5-cycle vpdpbusd latency; AVX512VL gives 32 ymm registers.
// ---------------------------------------------------------------------------
#define FX2_VNNI_TARGET \
  __attribute__((target("avx512f,avx512vl,avx512bw,avx512vnni")))

FX2_VNNI_TARGET static inline __m256i hsum8_vnni(__m256i s0, __m256i s1,
                                                 __m256i s2, __m256i s3,
                                                 __m256i s4, __m256i s5,
                                                 __m256i s6, __m256i s7) {
  __m256i p01 = _mm256_hadd_epi32(s0, s1);
  __m256i p23 = _mm256_hadd_epi32(s2, s3);
  __m256i p45 = _mm256_hadd_epi32(s4, s5);
  __m256i p67 = _mm256_hadd_epi32(s6, s7);
  __m256i q0 = _mm256_hadd_epi32(p01, p23);
  __m256i q1 = _mm256_hadd_epi32(p45, p67);
  return _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20),
                          _mm256_permute2x128_si256(q0, q1, 0x31));
}

template <int NC, int PFN, class Epi>
FX2_VNNI_TARGET inline void run_g8_vnni(const QDense& m, const uint8_t* act,
                                        Epi& epi) {
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 64 + NC * 256;
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 64);
    const __m256i z = _mm256_setzero_si256();
    __m256i s0 = z, s1 = z, s2 = z, s3 = z, s4 = z, s5 = z, s6 = z, s7 = z;
    __m256i t0 = z, t1 = z, t2 = z, t3 = z, t4 = z, t5 = z, t6 = z, t7 = z;
#pragma clang loop unroll(full)
    for (int c = 0; c < NC; c++) {
      const __m256i* wc = w + c * 8;
      for (int k = 0; k < PFN; k++)
        _mm_prefetch(reinterpret_cast<const char*>(gp) + c * 256 + 2048 +
                         64 * k,
                     _MM_HINT_T0);
      const __m256i av =
          _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c));
      if (c & 1) {
        t0 = _mm256_dpbusd_epi32(t0, av, wc[0]);
        t1 = _mm256_dpbusd_epi32(t1, av, wc[1]);
        t2 = _mm256_dpbusd_epi32(t2, av, wc[2]);
        t3 = _mm256_dpbusd_epi32(t3, av, wc[3]);
        t4 = _mm256_dpbusd_epi32(t4, av, wc[4]);
        t5 = _mm256_dpbusd_epi32(t5, av, wc[5]);
        t6 = _mm256_dpbusd_epi32(t6, av, wc[6]);
        t7 = _mm256_dpbusd_epi32(t7, av, wc[7]);
      } else {
        s0 = _mm256_dpbusd_epi32(s0, av, wc[0]);
        s1 = _mm256_dpbusd_epi32(s1, av, wc[1]);
        s2 = _mm256_dpbusd_epi32(s2, av, wc[2]);
        s3 = _mm256_dpbusd_epi32(s3, av, wc[3]);
        s4 = _mm256_dpbusd_epi32(s4, av, wc[4]);
        s5 = _mm256_dpbusd_epi32(s5, av, wc[5]);
        s6 = _mm256_dpbusd_epi32(s6, av, wc[6]);
        s7 = _mm256_dpbusd_epi32(s7, av, wc[7]);
      }
    }
    __m256i sums = hsum8_vnni(
        _mm256_add_epi32(s0, t0), _mm256_add_epi32(s1, t1),
        _mm256_add_epi32(s2, t2), _mm256_add_epi32(s3, t3),
        _mm256_add_epi32(s4, t4), _mm256_add_epi32(s5, t5),
        _mm256_add_epi32(s6, t6), _mm256_add_epi32(s7, t7));
    sums = _mm256_sub_epi32(
        sums, _mm256_load_si256(reinterpret_cast<const __m256i*>(gp)));
    epi(g, sums, reinterpret_cast<const float*>(gp + 32));
  }
}

template <int PFN, class Epi>
FX2_VNNI_TARGET inline void run_g4_768_vnni(const QDense& m,
                                            const uint8_t* act, Epi& epi) {
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 32 + 24 * 128;  // 3104
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 32);
    const __m256i z = _mm256_setzero_si256();
    __m256i a0 = z, a1 = z, a2 = z, a3 = z, b0 = z, b1 = z, b2 = z, b3 = z;
    __m256i c0 = z, c1 = z, c2 = z, c3 = z;
#pragma clang loop unroll_count(2)
    for (int c = 0; c < 24; c += 3) {
      if (PFN) {
        _mm_prefetch(reinterpret_cast<const char*>(w) + c * 128 + 2048,
                     _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w) + c * 128 + 2112,
                     _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w) + c * 128 + 2176,
                     _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w) + c * 128 + 2240,
                     _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w) + c * 128 + 2304,
                     _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w) + c * 128 + 2368,
                     _MM_HINT_T0);
      }
      __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c));
      a0 = _mm256_dpbusd_epi32(a0, av, w[c * 4 + 0]);
      a1 = _mm256_dpbusd_epi32(a1, av, w[c * 4 + 1]);
      a2 = _mm256_dpbusd_epi32(a2, av, w[c * 4 + 2]);
      a3 = _mm256_dpbusd_epi32(a3, av, w[c * 4 + 3]);
      av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c + 32));
      b0 = _mm256_dpbusd_epi32(b0, av, w[c * 4 + 4]);
      b1 = _mm256_dpbusd_epi32(b1, av, w[c * 4 + 5]);
      b2 = _mm256_dpbusd_epi32(b2, av, w[c * 4 + 6]);
      b3 = _mm256_dpbusd_epi32(b3, av, w[c * 4 + 7]);
      av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c + 64));
      c0 = _mm256_dpbusd_epi32(c0, av, w[c * 4 + 8]);
      c1 = _mm256_dpbusd_epi32(c1, av, w[c * 4 + 9]);
      c2 = _mm256_dpbusd_epi32(c2, av, w[c * 4 + 10]);
      c3 = _mm256_dpbusd_epi32(c3, av, w[c * 4 + 11]);
    }
    __m256i d0 = _mm256_add_epi32(_mm256_add_epi32(a0, b0), c0);
    __m256i d1 = _mm256_add_epi32(_mm256_add_epi32(a1, b1), c1);
    __m256i d2 = _mm256_add_epi32(_mm256_add_epi32(a2, b2), c2);
    __m256i d3 = _mm256_add_epi32(_mm256_add_epi32(a3, b3), c3);
    __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1),
                                  _mm256_hadd_epi32(d2, d3));
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(h),
                                 _mm256_extracti128_si256(h, 1));
    sums = _mm_sub_epi32(
        sums, _mm_load_si128(reinterpret_cast<const __m128i*>(gp)));
    epi.g4(g, sums, reinterpret_cast<const float*>(gp + 16));
  }
}

// set once at static-init time; FX2_NO_VNNI=1 in the environment forces the
// AVX2 path (for A/B checks on the same binary)
static bool detect_vnni() {
#ifdef CMIX_DEV  // A/B switches (dev builds only)
  if (const char* e = std::getenv("FX2_NO_VNNI"))
    if (e[0] == '1') return false;
#endif
  return cpu_has_avx512vnni();
}
const bool g_use_vnni = detect_vnni();

// SHAPES: bit mask of the d_in cases compiled in (1: 64, 2: 192, 4: 205/224,
// 8: 768); release builds (FX2_SLIM) link only the shapes cmix uses
constexpr unsigned kAllShapes = 15;
template <int PFN, unsigned SHAPES = kAllShapes, class Epi>
inline void dispatch(const QDense& m, const uint8_t* act, Epi& epi) {
#ifndef FX2_SLIM  // release: Intel runs the packed path; dense-VNNI is dev-only
  if (g_use_vnni) {
    if ((SHAPES & 1) && m.d_in == 64)
      return run_g8_vnni<2, PFN>(m, act, epi);
    else if ((SHAPES & 2) && m.d_in == 192)
      return run_g8_vnni<6, PFN>(m, act, epi);
    else if ((SHAPES & 4) && (m.d_in == 205 || m.d_in == 224))
      return run_g8_vnni<7, PFN>(m, act, epi);
    else if ((SHAPES & 8) && m.d_in == 768)
      return run_g4_768_vnni<(PFN > 0 ? 2 : 0)>(m, act, epi);
  }
#endif
  if ((SHAPES & 1) && m.d_in == 64)
    run_g8<2, PFN>(m, act, epi);
  else if ((SHAPES & 2) && m.d_in == 192)
    run_g8<6, PFN>(m, act, epi);
  else if ((SHAPES & 4) && (m.d_in == 205 || m.d_in == 224))
    run_g8<7, PFN>(m, act, epi);
  else if ((SHAPES & 8) && m.d_in == 768)
    run_g4_768<(PFN > 0 ? 2 : 0)>(m, act, epi);
  else
    die("unsupported d_in");
}
#ifdef FX2_SLIM
constexpr unsigned kF32Shapes = 1 | 2, kAddShapes = 2;  // q/k/v/gates/unembed; o-proj
#else
constexpr unsigned kF32Shapes = kAllShapes, kAddShapes = kAllShapes;
#endif

// ---------------------------------------------------------------------------
// packed int4 core (4-row groups; unsigned nibbles w+7, signed act)
// ---------------------------------------------------------------------------
template <int NPAIR, class Epi>
inline void run_packed(const QPacked& m, const int8_t* act, int32_t corr7,
                       Epi& epi) {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m128i corr = _mm_set1_epi32(corr7);
  const uint8_t* gp = m.arena;
  const ptrdiff_t GB = 32 + static_cast<ptrdiff_t>(NPAIR) * 128;
  const int ng = m.ngroups;
  constexpr int NB = (NPAIR + 3) / 4;  // blocks of <=4 pairs (s16-safe: 8 madd)
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 32);
    __m256i d0 = _mm256_setzero_si256(), d1 = d0, d2 = d0, d3 = d0;
    for (int b = 0; b < NB; b++) {
      constexpr int P0 = 0;  // per-block pair count
      const int np = (b + 1) * 4 <= NPAIR ? 4 : NPAIR - b * 4;
      (void)P0;
      __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
      for (int p = 0; p < np; p++) {
        if (p == 0)
          _mm_prefetch(reinterpret_cast<const char*>(gp) + b * 512 + 2048,
                       _MM_HINT_T0);
        const int pp = b * 4 + p;
        __m256i a0 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(act + 64 * pp));
        __m256i a1 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(act + 64 * pp + 32));
#define QM_PSTEP(r)                                                        \
  {                                                                        \
    __m256i wv = _mm256_load_si256(w + pp * 4 + (r));                      \
    __m256i lo = _mm256_and_si256(wv, m0F);                                \
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(wv, 4), m0F);          \
    s##r = _mm256_add_epi16(s##r, _mm256_maddubs_epi16(lo, a0));           \
    s##r = _mm256_add_epi16(s##r, _mm256_maddubs_epi16(hi, a1));           \
  }
        QM_PSTEP(0) QM_PSTEP(1) QM_PSTEP(2) QM_PSTEP(3)
#undef QM_PSTEP
      }
      d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(s0, ones));
      d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(s1, ones));
      d2 = _mm256_add_epi32(d2, _mm256_madd_epi16(s2, ones));
      d3 = _mm256_add_epi32(d3, _mm256_madd_epi16(s3, ones));
    }
    __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1),
                                  _mm256_hadd_epi32(d2, d3));
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(h),
                                 _mm256_extracti128_si256(h, 1));
    sums = _mm_sub_epi32(sums, corr);
    epi.g4(g, sums, reinterpret_cast<const float*>(gp));
  }
}

// Specialized NPAIR==3 (d_in==192) AVX2 packed int4 core:
// - hoists all 6 activation vectors into YMM registers outside the g loop
// - prefetches all 6 cache lines of gp+2048 (416B/group)
// - eliminates zero-init add_epi16 and vphaddd
template <class Epi>
inline void run_packed_3(const QPacked& m, const int8_t* act, int32_t corr7,
                         Epi& epi) {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m128i corr = _mm_set1_epi32(corr7);
  const __m256i A0_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 0));
  const __m256i A1_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32));
  const __m256i A0_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 64));
  const __m256i A1_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 96));
  const __m256i A0_2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 128));
  const __m256i A1_2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 160));
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 32 + 3 * 128;  // 416 B
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 32);
    const char* pf = reinterpret_cast<const char*>(gp) + 2048;
    _mm_prefetch(pf + 0, _MM_HINT_T0);
    _mm_prefetch(pf + 64, _MM_HINT_T0);
    _mm_prefetch(pf + 128, _MM_HINT_T0);
    _mm_prefetch(pf + 192, _MM_HINT_T0);
    _mm_prefetch(pf + 256, _MM_HINT_T0);
    _mm_prefetch(pf + 320, _MM_HINT_T0);
    __m256i s0, s1, s2, s3;
#define QM_P3_INIT(r)                                                          \
  {                                                                            \
    __m256i wv = _mm256_load_si256(w + (r));                                   \
    s##r = _mm256_add_epi16(                                                   \
        _mm256_maddubs_epi16(_mm256_and_si256(wv, m0F), A0_0),                 \
        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wv, 4), m0F),  \
                             A1_0));                                           \
  }
#define QM_P3_ACC(p, A0, A1, r)                                                \
  {                                                                            \
    __m256i wv = _mm256_load_si256(w + (p) * 4 + (r));                         \
    __m256i t0 = _mm256_maddubs_epi16(_mm256_and_si256(wv, m0F), A0);          \
    __m256i t1 = _mm256_maddubs_epi16(                                         \
        _mm256_and_si256(_mm256_srli_epi16(wv, 4), m0F), A1);                  \
    s##r = _mm256_add_epi16(s##r, _mm256_add_epi16(t0, t1));                   \
  }
    QM_P3_INIT(0) QM_P3_INIT(1) QM_P3_INIT(2) QM_P3_INIT(3)
    QM_P3_ACC(1, A0_1, A1_1, 0) QM_P3_ACC(1, A0_1, A1_1, 1)
    QM_P3_ACC(1, A0_1, A1_1, 2) QM_P3_ACC(1, A0_1, A1_1, 3)
    QM_P3_ACC(2, A0_2, A1_2, 0) QM_P3_ACC(2, A0_2, A1_2, 1)
    QM_P3_ACC(2, A0_2, A1_2, 2) QM_P3_ACC(2, A0_2, A1_2, 3)
#undef QM_P3_INIT
#undef QM_P3_ACC
    __m256i d0 = _mm256_madd_epi16(s0, ones);
    __m256i d1 = _mm256_madd_epi16(s1, ones);
    __m256i d2 = _mm256_madd_epi16(s2, ones);
    __m256i d3 = _mm256_madd_epi16(s3, ones);
    __m256i t01 = _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1));
    __m256i t23 = _mm256_add_epi32(_mm256_unpacklo_epi32(d2, d3), _mm256_unpackhi_epi32(d2, d3));
    __m256i h = _mm256_add_epi32(_mm256_unpacklo_epi64(t01, t23), _mm256_unpackhi_epi64(t01, t23));
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(h),
                                 _mm256_extracti128_si256(h, 1));
    sums = _mm_sub_epi32(sums, corr);
    epi.g4(g, sums, reinterpret_cast<const float*>(gp));
  }
}

template <class Epi>
inline void dispatch_packed(const QPacked& m, const int8_t* act, int32_t corr7,
                            Epi& epi) {
  switch (m.npair) {
    case 1:
      run_packed<1>(m, act, corr7, epi);
      break;
    case 3:
      run_packed_3(m, act, corr7, epi);
      break;
    case 4:
      run_packed<4>(m, act, corr7, epi);
      break;
    case 12:
      run_packed<12>(m, act, corr7, epi);
      break;
    default:
      die("unsupported packed npair");
  }
}

// AVX512-VNNI packed core: same nibble layout; vpdpbusd(acc, nibble_u8,
// act_s8) adds the exact u8*s8 products into int32 (no int16 stage), so the
// int32 dots equal run_packed's. Accumulators split by nibble half and pair
// parity (16 chains) to hide the vpdpbusd latency.
template <int NPAIR, class Epi>
FX2_VNNI_TARGET inline void run_packed_vnni(const QPacked& m, const int8_t* act,
                                            int32_t corr7, Epi& epi) {
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m128i corr = _mm_set1_epi32(corr7);
  const uint8_t* gp = m.arena;
  const ptrdiff_t GB = 32 + static_cast<ptrdiff_t>(NPAIR) * 128;
  const int ng = m.ngroups;
  __m256i A0[NPAIR], A1[NPAIR];
  for (int p = 0; p < NPAIR; p++) {
    A0[p] = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 64 * p));
    A1[p] = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 64 * p + 32));
  }
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 32);
    const __m256i z = _mm256_setzero_si256();
    __m256i e0 = z, e1 = z, e2 = z, e3 = z, f0 = z, f1 = z, f2 = z, f3 = z;
    __m256i o0 = z, o1 = z, o2 = z, o3 = z, u0 = z, u1 = z, u2 = z, u3 = z;
    _mm_prefetch(reinterpret_cast<const char*>(gp) + 2048, _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(gp) + 2112, _MM_HINT_T0);
#pragma clang loop unroll(full)
    for (int p = 0; p < NPAIR; p++) {
      if (p & 1) {
        _mm_prefetch(reinterpret_cast<const char*>(gp) + p * 128 + 2048, _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(gp) + p * 128 + 2112, _MM_HINT_T0);
      }
#define QM_VSTEP(r, E, F)                                                  \
  {                                                                        \
    __m256i wv = _mm256_load_si256(w + p * 4 + (r));                       \
    E = _mm256_dpbusd_epi32(E, _mm256_and_si256(wv, m0F), A0[p]);          \
    F = _mm256_dpbusd_epi32(                                               \
        F, _mm256_and_si256(_mm256_srli_epi16(wv, 4), m0F), A1[p]);        \
  }
      if (p & 1) {
        QM_VSTEP(0, o0, u0) QM_VSTEP(1, o1, u1) QM_VSTEP(2, o2, u2) QM_VSTEP(3, o3, u3)
      } else {
        QM_VSTEP(0, e0, f0) QM_VSTEP(1, e1, f1) QM_VSTEP(2, e2, f2) QM_VSTEP(3, e3, f3)
      }
#undef QM_VSTEP
    }
    __m256i d0 = _mm256_add_epi32(_mm256_add_epi32(e0, f0), _mm256_add_epi32(o0, u0));
    __m256i d1 = _mm256_add_epi32(_mm256_add_epi32(e1, f1), _mm256_add_epi32(o1, u1));
    __m256i d2 = _mm256_add_epi32(_mm256_add_epi32(e2, f2), _mm256_add_epi32(o2, u2));
    __m256i d3 = _mm256_add_epi32(_mm256_add_epi32(e3, f3), _mm256_add_epi32(o3, u3));
    __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1),
                                  _mm256_hadd_epi32(d2, d3));
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(h),
                                 _mm256_extracti128_si256(h, 1));
    sums = _mm_sub_epi32(sums, corr);
    epi.g4(g, sums, reinterpret_cast<const float*>(gp));
  }
}

// packed execution of a QDense (parena set): u8 biased activations (qa+128)
// -> signed qa (xor 0x80), corr7 = 7*sum(qa); then the packed core. The int32
// dot sum_i (w+7)*qa - 7*sum qa = sum_i w*qa equals the unpacked path's
// sum_i w*(qa+128) - 128*sum_i w exactly (all integer, no overflow: see
// run_packed). Only biased d_in in {64, 192} sites are built packed.
template <class Epi>
inline void run_packed_u8(const QDense& m, const uint8_t* act, Epi& epi) {
  alignas(32) int8_t sa[192];
  const int n32 = m.npair * 2;
  __m256i acc = _mm256_setzero_si256();
  const __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
  for (int i = 0; i < n32; i++) {
    __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * i));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, _mm256_setzero_si256()));
    _mm256_store_si256(reinterpret_cast<__m256i*>(sa + 32 * i),
                       _mm256_xor_si256(v, x80));
  }
  __m128i a2 = _mm_add_epi64(_mm256_castsi256_si128(acc),
                             _mm256_extracti128_si256(acc, 1));
  const int64_t su8 = _mm_cvtsi128_si64(a2) + _mm_extract_epi64(a2, 1);
  const int32_t corr7 = static_cast<int32_t>(7 * (su8 - 128 * 32 * n32));
  QPacked q;
  q.arena = m.parena;
  q.ngroups = m.pngroups;
  q.npair = m.npair;
  if (m.npair != 3) die("unsupported packed QDense");
  if (g_use_vnni)
    run_packed_vnni<3>(q, sa, corr7, epi);
  else
    run_packed_3(q, sa, corr7, epi);
}

// one out-of-line float-output instance per ISA for all release call sites
// (code size: the add/relu2q/quant epilogues post-process y, exactly as the
// two-phase epilogues below already do; EpiAdd's "mul rounded, then add" is
// reproduced by storing y and adding it in a separate pass)
__attribute__((noinline)) void packed_f32(const QDense& m, const uint8_t* act,
                                          float* y) {
  EpiF32 e{y};
  run_packed_u8(m, act, e);
}

static bool detect_packed() {
#ifdef CMIX_DEV  // A/B switches (dev builds only)
  if (const char* e = std::getenv("FX2_QFMT")) {
    if (!std::strcmp(e, "packed")) return true;
    if (!std::strcmp(e, "dense")) return false;
  }
#endif
  // Always use packed int4 for d_in=192: halves L3/DRAM weight traffic
  // (2.34 vs 4.44 MB/token), which is a ~+15% total wall-time win inside
  // cmix on AMD CPUs (where fxcm/mixer0/ppmd thrash L3 every token) and
  // identical to Intel's existing default.
  return true;
}

}  // namespace

const bool g_qmat_packed = detect_packed();

// ---------------------------------------------------------------------------
// public kernels
// ---------------------------------------------------------------------------
void qgemv_f32(const QDense& m, const uint8_t* act, float* out) {
  if (m.parena) return packed_f32(m, act, out);
  EpiF32 e{out};
  dispatch<PFN_DEFAULT, kF32Shapes>(m, act, e);
}

void qgemv_f32_nopf(const QDense& m, const uint8_t* act, float* out) {
  EpiF32 e{out};
  dispatch<0>(m, act, e);
}

void qgemv_add(const QDense& m, const uint8_t* act, float* out) {
  if (m.parena) {
    alignas(64) float y[768];
    packed_f32(m, act, y);
    for (int i = 0; i < m.rows_padded; i += 4)
      _mm_storeu_ps(out + i, _mm_add_ps(_mm_loadu_ps(out + i), _mm_load_ps(y + i)));
    return;
  }
  EpiAdd e{out};
  dispatch<PFN_DEFAULT, kAddShapes>(m, act, e);
}

// (c)/(d) are two-phase: the streaming loop stores y = scale*float(dot) into
// an L1-resident stack buffer (bitwise identical to epilogue (a)), then a
// second 8-wide pass does the quantize work. Fusing the div/round/pack chain
// into the group loop was measured ~20 cyc/group slower: the ~40-cycle
// dependency tail (incl. the 12-cycle vdivps) serializes at the ROB boundary,
// while the split phase-2 pass pipelines with no cross-iteration deps.
// Results are bit-identical either way (fp32 store/reload is lossless).
int qgemv_relu2q(const QDense& m, const uint8_t* act, float s_next,
                 uint8_t* q_out, uint16_t* idx_out) {
  if (m.d_in != 192) die("relu2q epilogue requires d_in==192");
  if (m.rows_padded > 768) die("relu2q epilogue requires d_out<=768");
  alignas(64) float y[768];
  EpiF32 e{y};
  if (m.parena)
    packed_f32(m, act, y);
#ifndef FX2_SLIM
  else if (g_use_vnni)
    run_g8_vnni<6, PFN_DEFAULT>(m, act, e);
#endif
  else
    run_g8<6, PFN_DEFAULT>(m, act, e);
  // phase 2a: relu^2 + quantize, two groups (16 outputs) per iteration
  const __m256 vs = _mm256_set1_ps(s_next);
  const __m256 v127 = _mm256_set1_ps(127.0f);
  const __m256 vz = _mm256_setzero_ps();
  const int ng2 = m.ngroups & ~1;
  for (int g = 0; g < ng2; g += 2) {
    __m256 y0 = _mm256_max_ps(_mm256_load_ps(y + 8 * g), vz);  // relu
    __m256 y1 = _mm256_max_ps(_mm256_load_ps(y + 8 * g + 8), vz);
    __m256 t0 = _mm256_div_ps(_mm256_mul_ps(y0, y0), vs);  // IEEE div
    __m256 t1 = _mm256_div_ps(_mm256_mul_ps(y1, y1), vs);
    __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(t0, v127));  // rte
    __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(t1, v127));
    __m256i q16 = _mm256_packs_epi32(q0, q1);  // lanes [q0lo q1lo|q0hi q1hi]
    q16 = _mm256_permute4x64_epi64(q16, _MM_SHUFFLE(3, 1, 2, 0));
    __m128i q8v = _mm_packus_epi16(_mm256_castsi256_si128(q16),
                                   _mm256_extracti128_si256(q16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 8 * g), q8v);
  }
  if (m.ngroups & 1) {
    const int g = m.ngroups - 1;
    __m256 yv = _mm256_max_ps(_mm256_load_ps(y + 8 * g), vz);
    __m256 t = _mm256_div_ps(_mm256_mul_ps(yv, yv), vs);
    __m256i q = _mm256_cvtps_epi32(_mm256_min_ps(t, v127));
    __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                  _mm256_extracti128_si256(q, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_out + 8 * g),
                     _mm_packus_epi16(q16, q16));
  }
  // phase 2b: 32-wide nonzero index scan over the packed bytes
  int nnz = 0;
  const int nblk = m.rows_padded / 32;
  for (int b = 0; b < nblk; b++) {
    __m256i v = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(q_out + 32 * b));
    uint32_t mz = static_cast<uint32_t>(_mm256_movemask_epi8(
        _mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
    uint32_t mk = ~mz;
    for (int k = 0; k < 4; k++) {
      const uint32_t m8 = (mk >> (8 * k)) & 0xFF;
      __m128i lut = _mm_loadl_epi64(
          reinterpret_cast<const __m128i*>(g_idxlut.t[m8]));
      __m128i i16 = _mm_add_epi16(
          _mm_cvtepu8_epi16(lut),
          _mm_set1_epi16(static_cast<short>(32 * b + 8 * k)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(idx_out + nnz), i16);
      nnz += __builtin_popcount(m8);
    }
  }
  for (int r = m.rows_padded & ~31; r < m.rows_padded; r++)  // tail (unused
    if (q_out[r]) idx_out[nnz++] = static_cast<uint16_t>(r);  // for 768)
  return nnz;
}

void qgemv_quant_bias(const QDense& m, const uint8_t* act, float s_next,
                      uint8_t* q_out) {
  if (m.d_in != 192) die("quant_bias epilogue requires d_in==192");
  if (m.rows_padded > 768) die("quant_bias epilogue requires d_out<=768");
  alignas(64) float y[768];
  EpiF32 e{y};
  if (m.parena)
    packed_f32(m, act, y);
#ifndef FX2_SLIM
  else if (g_use_vnni)
    run_g8_vnni<6, PFN_DEFAULT>(m, act, e);
#endif
  else
    run_g8<6, PFN_DEFAULT>(m, act, e);
  const __m256 vs = _mm256_set1_ps(s_next);
  const __m256 vlo = _mm256_set1_ps(-128.0f);
  const __m256 vhi = _mm256_set1_ps(127.0f);
  const __m256i v128 = _mm256_set1_epi32(128);
  for (int g = 0; g < m.ngroups; g++) {
    __m256 t = _mm256_div_ps(_mm256_load_ps(y + 8 * g), vs);
    t = _mm256_min_ps(_mm256_max_ps(t, vlo), vhi);
    __m256i q = _mm256_add_epi32(_mm256_cvtps_epi32(t), v128);  // -> [0,255]
    __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                  _mm256_extracti128_si256(q, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_out + 8 * g),
                     _mm_packus_epi16(q16, q16));
  }
}

void qgemv_i32(const QDense& m, const uint8_t* act, int32_t* out) {
  EpiI32 e{out};
  if (m.parena) return run_packed_u8(m, act, e);
  dispatch<PFN_DEFAULT>(m, act, e);
}

void qgemv_packed_f32(const QPacked& m, const int8_t* act, int32_t corr7,
                      float* out) {
  EpiF32 e{out};
  dispatch_packed(m, act, corr7, e);
}

void qgemv_packed_i32(const QPacked& m, const int8_t* act, int32_t corr7,
                      int32_t* out) {
  EpiI32 e{out};
  dispatch_packed(m, act, corr7, e);
}

// ---------------------------------------------------------------------------
// builders
// ---------------------------------------------------------------------------
size_t qdense_bytes(int d_out, int d_in) {
  const int gr = qmat_group_rows(d_in);
  const int stride = qmat_round_up(d_in, 32);
  const int ng = qmat_round_up(d_out, gr) / gr;
  const size_t gb = (gr == 8 ? 64 : 32) + static_cast<size_t>(stride) * gr;
  return static_cast<size_t>(ng) * gb;
}

__attribute__((minsize))  // load-time only
QDense qdense_build(uint8_t* dst, const int8_t* qw, const float* fold,
                    int d_out, int d_in, bool biased_input) {
  if (reinterpret_cast<uintptr_t>(dst) & 63) die("arena not 64B-aligned");
  QDense m;
  m.arena = dst;
  m.d_out = d_out;
  m.d_in = d_in;
  m.stride = qmat_round_up(d_in, 32);
  m.nchunk = m.stride / 32;
  m.group_rows = qmat_group_rows(d_in);
  m.rows_padded = qmat_round_up(d_out, m.group_rows);
  m.ngroups = m.rows_padded / m.group_rows;
  m.bytes = qdense_bytes(d_out, d_in);
  const int G = m.group_rows;
  const size_t meta = G == 8 ? 64 : 32;
  const size_t gb = meta + static_cast<size_t>(m.stride) * G;
  for (int g = 0; g < m.ngroups; g++) {
    uint8_t* gp = dst + g * gb;
    int32_t* corr = reinterpret_cast<int32_t*>(gp);
    float* scl = reinterpret_cast<float*>(gp + meta / 2);
    for (int r = 0; r < G; r++) {
      const int row = g * G + r;
      int32_t s = 0;
      if (row < d_out && biased_input)
        for (int i = 0; i < d_in; i++) s += qw[static_cast<size_t>(row) * d_in + i];
      corr[r] = 128 * s;
      scl[r] = row < d_out ? fold[row] : 0.0f;
    }
    int8_t* w = reinterpret_cast<int8_t*>(gp + meta);
    for (int c = 0; c < m.nchunk; c++)
      for (int r = 0; r < G; r++) {
        const int row = g * G + r;
        for (int j = 0; j < 32; j++) {
          const int col = 32 * c + j;
          int8_t v = 0;
          if (row < d_out && col < d_in) {
            v = qw[static_cast<size_t>(row) * d_in + col];
            if (v < -7 || v > 7) die("weight out of [-7,7]");
          }
          *w++ = v;
        }
      }
  }
  return m;
}

size_t qsparse_bytes(int d_in) { return static_cast<size_t>(d_in) * 192; }

QSparse qsparse_build(int8_t* dst_cols, float* dst_fold, const int8_t* qw,
                      const float* fold, int d_out, int d_in) {
  if (d_out != 192) die("sparse arena requires d_out==192");
  if (reinterpret_cast<uintptr_t>(dst_cols) & 63) die("cols not 64B-aligned");
  for (int c = 0; c < d_in; c++)
    for (int r = 0; r < 192; r++) {
      int8_t v = qw[static_cast<size_t>(r) * d_in + c];
      if (v < -7 || v > 7) die("weight out of [-7,7]");
      dst_cols[static_cast<size_t>(c) * 192 + r] = v;
    }
  std::memcpy(dst_fold, fold, sizeof(float) * 192);
  QSparse s;
  s.cols = dst_cols;
  s.fold = dst_fold;
  s.d_in = d_in;
  s.d_out = 192;
  return s;
}

size_t qsparse4_bytes(int d_in) { return static_cast<size_t>(d_in) * 128; }

__attribute__((minsize))  // load-time only
QSparse4 qsparse4_build(uint8_t* dst_cols, float* dst_fold, const int8_t* qw,
                        const float* fold, int d_out, int d_in) {
  if (d_out != 192) die("sparse4 arena requires d_out==192");
  if (reinterpret_cast<uintptr_t>(dst_cols) & 63) die("cols not 64B-aligned");
  for (int c = 0; c < d_in; c++) {
    uint8_t* col = dst_cols + static_cast<size_t>(c) * 128;
    for (int b = 0; b < 96; b++) {
      int lo = qw[static_cast<size_t>(b) * d_in + c] + 7;
      int hi = qw[static_cast<size_t>(96 + b) * d_in + c] + 7;
      if (lo < 0 || lo > 14 || hi < 0 || hi > 14) die("weight out of [-7,7]");
      col[b] = static_cast<uint8_t>((hi << 4) | lo);
    }
    std::memset(col + 96, 0, 32);
  }
  std::memcpy(dst_fold, fold, sizeof(float) * 192);
  QSparse4 s;
  s.cols = dst_cols;
  s.fold = dst_fold;
  s.d_in = d_in;
  s.d_out = 192;
  return s;
}

size_t qpacked_bytes(int d_out, int d_in) {
  const int stride4 = qmat_round_up(d_in, 64);
  const int ng = qmat_round_up(d_out, 4) / 4;
  return static_cast<size_t>(ng) * (32 + static_cast<size_t>(stride4) * 2);
}

QPacked qpacked_build(uint8_t* dst, const int8_t* qw, const float* fold,
                      int d_out, int d_in) {
  if (reinterpret_cast<uintptr_t>(dst) & 63) die("arena not 64B-aligned");
  QPacked m;
  m.arena = dst;
  m.d_out = d_out;
  m.d_in = d_in;
  m.stride4 = qmat_round_up(d_in, 64);
  m.npair = m.stride4 / 64;
  m.rows_padded = qmat_round_up(d_out, 4);
  m.ngroups = m.rows_padded / 4;
  m.bytes = qpacked_bytes(d_out, d_in);
  const size_t gb = 32 + static_cast<size_t>(m.stride4) * 2;
  for (int g = 0; g < m.ngroups; g++) {
    uint8_t* gp = dst + g * gb;
    float* scl = reinterpret_cast<float*>(gp);
    for (int r = 0; r < 4; r++) {
      const int row = g * 4 + r;
      scl[r] = row < d_out ? fold[row] : 0.0f;
    }
    std::memset(gp + 16, 0, 16);
    uint8_t* w = gp + 32;
    for (int p = 0; p < m.npair; p++)
      for (int r = 0; r < 4; r++) {
        const int row = g * 4 + r;
        for (int j = 0; j < 32; j++) {
          auto nib = [&](int col) -> int {
            if (row >= d_out || col >= d_in) return 7;  // qw=0 -> 0+7
            return qw[static_cast<size_t>(row) * d_in + col] + 7;
          };
          *w++ = static_cast<uint8_t>((nib(64 * p + 32 + j) << 4) |
                                      nib(64 * p + j));
        }
      }
  }
  return m;
}

size_t qdense_packed_bytes(int d_out, int d_in) {
  return qpacked_bytes(d_out, d_in);
}

__attribute__((minsize))  // load-time only
QDense qdense_build_packed(uint8_t* dst, const int8_t* qw, const float* fold,
                           int d_out, int d_in, bool biased_input) {
  if (!biased_input || d_in != 192)
    die("packed QDense needs biased input and d_in 192");
  QPacked p = qpacked_build(dst, qw, fold, d_out, d_in);
  QDense m;
  m.arena = nullptr;
  m.d_out = d_out;
  m.d_in = d_in;
  m.stride = qmat_round_up(d_in, 32);
  m.nchunk = m.stride / 32;
  m.group_rows = qmat_group_rows(d_in);
  m.rows_padded = qmat_round_up(d_out, m.group_rows);
  m.ngroups = m.rows_padded / m.group_rows;
  m.bytes = p.bytes;
  m.parena = p.arena;
  m.pngroups = p.ngroups;
  m.npair = p.npair;
  if (p.rows_padded != m.rows_padded) die("packed row padding mismatch");
  return m;
}

}  // namespace opt
}  // namespace fx2
