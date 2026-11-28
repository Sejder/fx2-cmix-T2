// libc portability shims for the static (musl) release link.
//
// 1) rand()/srand(): the models seed their hash tables from rand(), so the
//    coded bytes depend on the libc's generator.  This is glibc's algorithm
//    (random_r TYPE_3: additive feedback r[i] = r[i-3] + r[i-31], seeded with
//    the 16807 LCG, first 310 outputs discarded), defined in every build so
//    glibc and musl binaries produce identical output.
// 2) MUSL_SHIMS only: the glibc-specific entry points that objects compiled
//    against glibc headers reference (_FORTIFY_SOURCE *_chk wrappers, C23
//    strtol aliases, malloc_trim).
// the Nix compiler wrapper adds -D_FORTIFY_SOURCE; the shims must call the
// plain functions (fortified ones would tail-call straight back into them)
#undef _FORTIFY_SOURCE
#define _POSIX_C_SOURCE 200112L
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>

static int g_f = 3, g_b = 0;  // indices into the 31-word state (front, back)
static int32_t g_state[31];
static int g_seeded = 0;

static void glibc_srand(unsigned int seed) {
  if (seed == 0) seed = 1;
  g_state[0] = (int32_t)seed;
  for (int i = 1; i < 31; ++i) {
    // 16807 * r[i-1] mod (2^31 - 1), Schrage's method as in glibc
    int32_t hi = g_state[i - 1] / 127773;
    int32_t lo = g_state[i - 1] % 127773;
    int32_t word = 16807 * lo - 2836 * hi;
    if (word < 0) word += 2147483647;
    g_state[i] = word;
  }
  g_f = 3;
  g_b = 0;
  g_seeded = 1;
  for (int i = 0; i < 310; ++i) (void)rand();
}
void srand(unsigned int seed) { glibc_srand(seed); }

int rand(void) {
  if (!g_seeded) glibc_srand(1);
  uint32_t v = (uint32_t)g_state[g_f] + (uint32_t)g_state[g_b];
  g_state[g_f] = (int32_t)v;
  int result = (int)(v >> 1);
  if (++g_f >= 31) g_f = 0;
  if (++g_b >= 31) g_b = 0;
  return result;
}

#ifdef MUSL_SHIMS
void* __memcpy_chk(void* d, const void* s, size_t n, size_t dn) { return memcpy(d, s, n); }
int __vfprintf_chk(FILE* f, int fl, const char* fmt, va_list ap) { return vfprintf(f, fmt, ap); }
int __vprintf_chk(int fl, const char* fmt, va_list ap) { return vprintf(fmt, ap); }
int __vsnprintf_chk(char* s, size_t n, int fl, size_t sl, const char* fmt, va_list ap) {
  return vsnprintf(s, n, fmt, ap);
}
int __vsprintf_chk(char* s, int fl, size_t sl, const char* fmt, va_list ap) { return vsprintf(s, fmt, ap); }
int __fprintf_chk(FILE* f, int fl, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = vfprintf(f, fmt, ap); va_end(ap); return r;
}
int __printf_chk(int fl, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = vprintf(fmt, ap); va_end(ap); return r;
}
int __sprintf_chk(char* s, int fl, size_t sl, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = vsprintf(s, fmt, ap); va_end(ap); return r;
}
int __snprintf_chk(char* s, size_t n, int fl, size_t sl, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = vsnprintf(s, n, fmt, ap); va_end(ap); return r;
}
int malloc_trim(size_t pad) { (void)pad; return 0; }
int __open_2(const char* path, int flags) { return open(path, flags); }
#endif

// MUSL_SHIMS or GLIBC_COMPAT_SHIMS (glibc 2.31 link + static libstdc++, see
// portable/build_portable.sh): C23 strtol aliases (GLIBC_2.38) and the
// libstdc++ exception / unwinder stubs.
#if defined(MUSL_SHIMS) || defined(GLIBC_COMPAT_SHIMS)
long __isoc23_strtol(const char* s, char** e, int b) { return strtol(s, e, b); }
long long __isoc23_strtoll(const char* s, char** e, int b) { return strtoll(s, e, b); }
unsigned long __isoc23_strtoul(const char* s, char** e, int b) { return strtoul(s, e, b); }
unsigned long long __isoc23_strtoull(const char* s, char** e, int b) { return strtoull(s, e, b); }
int __isoc23_sscanf(const char* s, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = vsscanf(s, fmt, ap); va_end(ap); return r;
}
// No exception is ever caught (the code has no catch blocks), so a throw can
// only end in std::terminate.  Stubbing the unwinder and the verbose terminate
// handler (which drags in the C++ demangler) keeps that behaviour (abort) and
// saves ~80 KB in the static binary.
void _ZN9__gnu_cxx27__verbose_terminate_handlerEv(void) { abort(); }
// every libstdc++ throw site -> abort (an exception could only terminate)
void _ZSt16__throw_bad_castv(void) { abort(); }
void _ZSt17__throw_bad_allocv(void) { abort(); }
void _ZSt18__throw_bad_typeidv(void) { abort(); }
void _ZSt19__throw_logic_errorPKc(void) { abort(); }
void _ZSt19__throw_range_errorPKc(void) { abort(); }
void _ZSt20__throw_domain_errorPKc(void) { abort(); }
void _ZSt20__throw_length_errorPKc(void) { abort(); }
void _ZSt20__throw_out_of_rangePKc(void) { abort(); }
void _ZSt21__throw_bad_exceptionv(void) { abort(); }
void _ZSt21__throw_runtime_errorPKc(void) { abort(); }
void _ZSt22__throw_overflow_errorPKc(void) { abort(); }
void _ZSt23__throw_underflow_errorPKc(void) { abort(); }
void _ZSt24__throw_invalid_argumentPKc(void) { abort(); }
void _ZSt24__throw_out_of_range_fmtPKcz(void) { abort(); }
void _ZSt28__throw_bad_array_new_lengthv(void) { abort(); }
void _ZSt25__throw_bad_function_callv(void) { abort(); }
void _ZSt20__throw_system_errori(void) { abort(); }
void __cxa_throw(void) { abort(); }
void __cxa_rethrow(void) { abort(); }
void __cxa_allocate_exception(void) { abort(); }
void __cxa_free_exception(void) { abort(); }
void __cxa_begin_catch(void) { abort(); }
void __cxa_end_catch(void) { abort(); }
void __gxx_personality_v0(void) { abort(); }
void __cxa_call_unexpected(void) { abort(); }
void __cxa_get_exception_ptr(void) { abort(); }
// operator new/delete without the bad_alloc machinery (out of memory aborts,
// which is what an uncaught bad_alloc did). Advise MADV_HUGEPAGE on >= 2 MiB
// allocations (large CM/Match/Indirect/History tables) for dTLB locality.
extern int madvise(void*, size_t, int);
static void thp_advise(void* p, size_t n) {
  if (n >= (2u << 20)) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095;
    madvise((void*)a, n + ((uintptr_t)p - a), 14 /* MADV_HUGEPAGE */);
  }
}
static void* xmalloc(size_t n) { void* p = malloc(n ? n : 1); if (!p) abort(); thp_advise(p, n); return p; }
static void* xaligned(size_t n, size_t a) {
  void* p = 0;
  if (posix_memalign(&p, a < sizeof(void*) ? sizeof(void*) : a, n ? n : 1)) abort();
  thp_advise(p, n);
  return p;
}
void* _Znwm(size_t n) { return xmalloc(n); }
void* _Znam(size_t n) { return xmalloc(n); }
void* _ZnwmSt11align_val_t(size_t n, size_t a) { return xaligned(n, a); }
void* _ZnamSt11align_val_t(size_t n, size_t a) { return xaligned(n, a); }
void _ZdlPv(void* p) { free(p); }
void _ZdaPv(void* p) { free(p); }
void _ZdlPvm(void* p, size_t n) { (void)n; free(p); }
void _ZdaPvm(void* p, size_t n) { (void)n; free(p); }
void _ZdlPvSt11align_val_t(void* p, size_t a) { (void)a; free(p); }
void _ZdaPvSt11align_val_t(void* p, size_t a) { (void)a; free(p); }
void _ZdlPvmSt11align_val_t(void* p, size_t n, size_t a) { (void)n; (void)a; free(p); }
void _ZdaPvmSt11align_val_t(void* p, size_t n, size_t a) { (void)n; (void)a; free(p); }
void _Unwind_Backtrace(void) { abort(); }
void _Unwind_DeleteException(void) { abort(); }
void _Unwind_FindEnclosingFunction(void) { abort(); }
void _Unwind_Find_FDE(void) { abort(); }
void _Unwind_ForcedUnwind(void) { abort(); }
void _Unwind_GetCFA(void) { abort(); }
void _Unwind_GetDataRelBase(void) { abort(); }
void _Unwind_GetGR(void) { abort(); }
void _Unwind_GetIP(void) { abort(); }
void _Unwind_GetIPInfo(void) { abort(); }
void _Unwind_GetLanguageSpecificData(void) { abort(); }
void _Unwind_GetRegionStart(void) { abort(); }
void _Unwind_GetTextRelBase(void) { abort(); }
void _Unwind_RaiseException(void) { abort(); }
void _Unwind_Resume(void) { abort(); }
void _Unwind_Resume_or_Rethrow(void) { abort(); }
void _Unwind_SetGR(void) { abort(); }
void _Unwind_SetIP(void) { abort(); }
#endif
