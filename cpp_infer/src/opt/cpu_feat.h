// Tiny runtime CPU checks (cpuid + xgetbv), used to dispatch the optional
// AVX512-VNNI kernels. Every dispatched path is bit-identical to the AVX2
// path, so this only changes speed, never output.
#pragma once
#include <cpuid.h>
#include <cstdint>

namespace fx2 {
namespace opt {

// AVX512F+BW+VL+VNNI supported by the CPU and enabled by the OS
// (XCR0: SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM state)
inline bool cpu_has_avx512vnni() {
  unsigned a, b, c, d;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return false;  // OSXSAVE
  if (__get_cpuid_max(0, nullptr) < 7) return false;
  __cpuid_count(7, 0, a, b, c, d);
  const bool feat = (b & (1u << 16)) && (b & (1u << 30)) && (b & (1u << 31)) &&
                    (c & (1u << 11));
  if (!feat) return false;
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (lo & 0xE6u) == 0xE6u;
}

inline bool cpu_is_intel() {
  unsigned a, b, c, d;
  __cpuid(0, a, b, c, d);
  return b == 0x756e6547u && d == 0x49656e69u && c == 0x6c65746eu;  // GenuineIntel
}

}  // namespace opt
}  // namespace fx2
