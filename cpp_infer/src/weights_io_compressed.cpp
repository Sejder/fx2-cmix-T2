// weights_io_compressed: decoder for the losslessly compressed weights files
// written by pysrc/weights_compress.py (must stay in exact sync with it).
//
// format v1, magic FX2TFWC1: same container as FX2TFW01 but every DT_I8
// payload (quantized weights, 15 possible values in [-7, 7]) is range-coded
// with a uniform 1/15 model, i.e. log2(15) = 3.907 bits per weight; all other
// payloads and the metadata are raw.
//
// format v2, magic FX2TFWC2: one range-coded stream with adaptive binary
// models (LZMA-style 11-bit probabilities); rope.sin/rope.cos are not stored
// but recomputed with a bit-exact host port of CUDA libdevice
// __nv_sinf/__nv_cosf; DT_I8 uses an adaptive 15-symbol tree, DT_BF16 hi/lo
// byte models, DT_F32/DT_I32 per-byte-plane models, names an order-2
// character model and metadata an order-1 byte model.

#include "weights_io.h"
#include "tfw6_spec.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <algorithm>  // pre-included for tfw5a_dec.hpp (included inside namespace fx2 below)
#include <cstdint>
#include <string>
#include <vector>

namespace fx2 {

namespace {

#ifdef CMIX_TERSE
[[noreturn]] void die_line(int line) {
  std::fprintf(stderr, "%s %d\n", "we", line);
  std::exit(1);
}
#define die(...) die_line(__LINE__)
#else
[[noreturn]] void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "weights_io_compressed: ");
  std::vfprintf(stderr, fmt, ap);
  std::fprintf(stderr, "\n");
  va_end(ap);
  std::exit(1);
}
#endif

size_t dtype_size(uint8_t dtype) {
  switch (dtype) {
    case DT_I8:
      return 1;
    case DT_BF16:
      return 2;
    case DT_F32:
      return 4;
    case DT_I32:
      return 4;
    default:
      die("unknown dtype code %u", unsigned(dtype));
  }
}

struct Reader {
  const uint8_t* p;
  size_t left;
  const char* path;

  void need(size_t n) {
    if (left < n) die("%s: truncated file (need %zu more bytes)", path, n);
  }
  void read(void* dst, size_t n) {
    need(n);
    std::memcpy(dst, p, n);
    p += n;
    left -= n;
  }
  uint32_t u32() {
    uint32_t v;
    read(&v, 4);
    return v;
  }
  uint8_t u8() {
    uint8_t v;
    read(&v, 1);
    return v;
  }
};

// byte-wise range decoder matching pysrc/weights_compress.py RangeDecoder
// (LZMA-style: 32-bit range, renormalization below 2^24)
struct RangeDecoder {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;

  RangeDecoder(const uint8_t* data, size_t len) : p(data), end(data + len) {
    p++;  // the first byte is the encoder's initial zero cache
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }
  void normalize() {
    while (range < (1u << 24)) {
      code = (code << 8) | byte();
      range <<= 8;
    }
  }
  uint32_t decode_uniform(uint32_t tot) {
    uint32_t r = range / tot;
    uint32_t s = code / r;
    if (s > tot - 1) s = tot - 1;
    code -= r * s;
    range = r;
    normalize();
    return s;
  }
};

void decode_i8_uniform15(const uint8_t* stream, size_t stream_len, int8_t* out,
                         size_t count) {
  RangeDecoder rd(stream, stream_len);
  for (size_t i = 0; i < count; i++)
    out[i] = int8_t(int(rd.decode_uniform(15)) - 7);
}

// ---------------------------------------------------------------------------
// format v2
// ---------------------------------------------------------------------------

// payload encodings (pysrc/weights_compress.py)
enum : uint8_t {
  ENC_RAW = 0,
  ENC_INT4 = 1,
  ENC_BF16 = 2,
  ENC_PLANE4 = 3,
  ENC_ROPE_SIN = 4,
  ENC_ROPE_COS = 5,
  ENC_BF16F32 = 6,  // v4: f32 with zero low halves, coded as bf16
  ENC_INT4_SORTED = 7,  // v5: lex-sorted int4 rows, bit-tree binomial counts
};

// --- bit-exact host port of CUDA libdevice __nv_sinf/__nv_cosf --------------
// transcribed from the __nv_sinf/__nv_cosf LLVM IR of CUDA 13.0's
// libdevice.10.bc; verified bit-identical to the rope tables computed by
// torch.sin/cos on CUDA over all 8388608 table entries (incl. 25457
// Payne-Hanek slowpath arguments).  cos(a) is sin's body with quadrant + 1.

inline float fbits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

const uint32_t kI2OverPi[6] = {0x3C439041u, 0xDB629599u, 0xF534DDC0u,
                               0xFC2757D1u, 0x4E441529u, 0xA2F9836Eu};

// __internal_trig_reduction_slowpath: Payne-Hanek for |a| >= 105615
float trig_slowpath(float a, int* quadrant) {
  uint32_t ia;
  std::memcpy(&ia, &a, 4);
  uint32_t sign = ia & 0x80000000u;
  int32_t e = (int32_t)((ia >> 23) & 0xffu) - 128;
  ia = (ia << 8) | 0x80000000u;

  uint32_t result[7];
  uint32_t hi = 0;
  for (int k = 0; k < 6; k++) {
    uint64_t p = (uint64_t)kI2OverPi[k] * ia + hi;
    result[k] = (uint32_t)p;
    hi = (uint32_t)(p >> 32);
  }
  result[6] = hi;

  int idx = 4 - ((uint32_t)e >> 5);  // e >= 16 on this path
  int sh = e & 31;
  uint32_t rhi = result[idx + 2], rlo = result[idx + 1];
  if (sh) {
    rhi = (result[idx + 2] << sh) + (result[idx + 1] >> (32 - sh));
    rlo = (result[idx + 1] << sh) + (result[idx] >> (32 - sh));
  }
  uint32_t q = rhi >> 30;
  uint32_t nhi = (rhi << 2) + (rlo >> 30);
  uint32_t nlo = rlo << 2;
  uint32_t top = nhi >> 31;
  q += top;
  int32_t qi = (int32_t)q;
  if (sign) qi = -qi;
  uint32_t s2 = sign;
  if (top) {
    nhi = ~nhi;
    nlo = ~nlo;
    s2 = sign ^ 0x80000000u;
  }
  *quadrant = qi;
  int64_t prod = (int64_t)(((uint64_t)nhi << 32) | nlo);
  double dscale;
  uint64_t dbits = 0x3BF921FB54442D19ull;  // pi/2 * 2^-64
  std::memcpy(&dscale, &dbits, 8);
  float r = (float)((double)prod * dscale);
  if (s2) r = -r;
  return r;
}

// __nv_sinf(a) for cos_bias 0, __nv_cosf(a) for cos_bias 1
float sincosf_cuda(float a, int cos_bias) {
  int i = (int)lrintf(a * fbits(0x3F22F983u));  // __float2int_rn(a * 2/pi)
  float j = (float)i;
  float t = fmaf(j, fbits(0xBFC90FDAu), a);
  t = fmaf(j, fbits(0xB3A22168u), t);
  t = fmaf(j, fbits(0xA7C234C5u), t);
  if (fabsf(a) >= 105615.0f) {
    if (std::isinf(a)) {
      t = a * 0.0f;
      i = 0;
    } else {
      t = trig_slowpath(a, &i);
    }
  }
  i += cos_bias;
  float x2 = t * t;
  float base = (i & 1) ? 1.0f : t;
  float p = fmaf(x2, base, 0.0f);
  float c = (i & 1) ? fmaf(fbits(0x37CBAC00u), x2, fbits(0xBAB607EDu))
                    : fbits(0xB94D4153u);
  c = fmaf(c, x2, (i & 1) ? fbits(0x3D2AAABBu) : fbits(0x3C0885E4u));
  c = fmaf(c, x2, (i & 1) ? fbits(0xBEFFFFFFu) : fbits(0xBE2AAAA8u));
  float z = fmaf(c, p, base);
  if (i & 2) z = fmaf(z, -1.0f, 0.0f);
  return z;
}

// --- adaptive binary range decoder (LZMA-style, 11-bit probs, shift-5) ------

struct BinDecoder {
  uint32_t limit = 0;  // unused (load_v2 sets it for v4 only)
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;

  BinDecoder(const uint8_t* data, size_t len) : p(data), end(data + len) {
    p++;  // the first byte is the encoder's initial zero cache
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }
  int decode_bit(uint16_t* prob) {
    uint32_t bound = (range >> 11) * *prob;
    int bit;
    if (code < bound) {
      range = bound;
      *prob = uint16_t(*prob + ((2048 - *prob) >> 5));
      bit = 0;
    } else {
      code -= bound;
      range -= bound;
      *prob = uint16_t(*prob - (*prob >> 5));
      bit = 1;
    }
    while (range < (1u << 24)) {
      code = (code << 8) | byte();
      range <<= 8;
    }
    return bit;
  }
  // probs: (1 << nbits) entries, indices 1.. used
  uint32_t decode_tree(uint16_t* probs, int nbits) {
    uint32_t node = 1;
    for (int k = 0; k < nbits; k++) node = (node << 1) | decode_bit(&probs[node]);
    return node - (1u << nbits);
  }
};

// format v3 (FX2TFWC3): the v2 stream with a count-state bit model
// (pysrc/weights_compress.py BinDecoder3): state = p | n << 16, p = P(0)*65536,
// p += (target - p) * DV[n] >> 16, DV[n] = 131072 / (2n + 3), n <= kV3Limit,
// coded at 12 bits with clamp(p >> 4, 1, 4095).
constexpr uint32_t kV3Limit = 255;
constexpr uint32_t kV4Limit = 511;  // v4: counts saturate later
constexpr uint32_t kV3Init = 32768;

struct BinDecoder3 {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;
  uint32_t limit = kV3Limit;
  uint16_t dv[kV4Limit + 1];

  BinDecoder3(const uint8_t* data, size_t len) : p(data), end(data + len) {
    for (uint32_t n = 0; n <= kV4Limit; n++) dv[n] = uint16_t(131072 / (2 * n + 3));
    p++;  // the first byte is the encoder's initial zero cache
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }
  int decode_bit(uint32_t* st) {
    uint32_t v = *st, pr = v & 0xFFFF, n = v >> 16;
    uint32_t q = pr >> 4;
    q = q < 1 ? 1 : q > 4095 ? 4095 : q;
    uint32_t bound = (range >> 12) * q;
    int bit;
    if (code < bound) {
      range = bound;
      bit = 0;
    } else {
      code -= bound;
      range -= bound;
      bit = 1;
    }
    int target = bit ? 0 : 65535;
    pr = uint32_t(int64_t(pr) + ((int64_t(target - int(pr)) * dv[n]) >> 16));
    if (n < limit) n++;
    *st = pr | (n << 16);
    while (range < (1u << 24)) {
      code = (code << 8) | byte();
      range <<= 8;
    }
    return bit;
  }
  uint32_t decode_tree(uint32_t* probs, int nbits) {
    uint32_t node = 1;
    for (int k = 0; k < nbits; k++) node = (node << 1) | decode_bit(&probs[node]);
    return node - (1u << nbits);
  }
  // v5: the count-state update alone, and a symbol coded with a cumulative table
  void upd(uint32_t* st, int bit) {
    uint32_t v = *st, pr = v & 0xFFFF, n = v >> 16;
    int target = bit ? 0 : 65535;
    pr = uint32_t(int64_t(pr) + ((int64_t(target - int(pr)) * dv[n]) >> 16));
    if (n < limit) n++;
    *st = pr | (n << 16);
  }
  int decode_cum(const uint32_t* cum, int n_syms) {
    uint32_t total = cum[n_syms];
    uint32_t r = range / total;
    uint32_t t = code / r;
    if (t >= total) t = total - 1;
    int lo = 0, hi = n_syms;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (cum[mid] <= t) lo = mid; else hi = mid;
    }
    code -= r * cum[lo];
    range = r * (cum[lo + 1] - cum[lo]);
    while (range < (1u << 24)) {
      code = (code << 8) | byte();
      range <<= 8;
    }
    return lo;
  }
};

// v5 (FX2TFWC5, tools/tfw5/tfw5_convert.cpp): the rows of some int4 matrices
// are lex-sorted (a function-preserving permutation of hidden units / head
// channels), and coded column by column as a binary tree over the 4-bit value:
// at each node the count of rows whose next bit is 0 is coded with a binomial
// table from the node's probability. Plain IEEE double + - * / only (no libm,
// no contraction), so encoder and decoder build identical tables.
#pragma clang fp contract(off)
static uint32_t build_binom_cum(int m, uint32_t pr_u16, uint32_t* cum) {
  double p0 = double(pr_u16) / 65536.0;
  if (p0 < 1e-5) p0 = 1e-5;
  if (p0 > 1.0 - 1e-5) p0 = 1.0 - 1e-5;
  double p1 = 1.0 - p0;
  int mu = int(m * p0 + 0.5);
  if (mu < 0) mu = 0;
  if (mu > m) mu = m;
  double pmf[769];
  pmf[mu] = 1.0;
  double sum = 1.0;
  double rup = p0 / p1;
  for (int k = mu + 1; k <= m; k++) {
    pmf[k] = pmf[k - 1] * double(m - k + 1) / double(k) * rup;
    sum += pmf[k];
  }
  double rdn = p1 / p0;
  for (int k = mu - 1; k >= 0; k--) {
    pmf[k] = pmf[k + 1] * double(k + 1) / double(m - k) * rdn;
    sum += pmf[k];
  }
  double scale = 60000.0 / sum;
  cum[0] = 0;
  for (int k = 0; k <= m; k++) {
    uint32_t f = uint32_t(pmf[k] * scale);
    if (f < 1) f = 1;
    cum[k + 1] = cum[k] + f;
  }
  return cum[m + 1];
}

static void dec_sorted_rec(BinDecoder3& dec, uint32_t* int4, int8_t* w, int C,
                           int col, uint32_t node, int bit_idx, int r0, int m) {
  if (m == 0) return;
  if (m == 1) {
    for (int b = bit_idx; b >= 0; b--) node = (node << 1) | dec.decode_bit(&int4[node]);
    w[size_t(r0) * C + col] = int8_t(int(node - 16) - 7);
    for (int c = col + 1; c < C; c++)
      w[size_t(r0) * C + c] = int8_t(int(dec.decode_tree(int4, 4)) - 7);
    return;
  }
  if (bit_idx < 0) {
    int8_t val = int8_t(int(node - 16) - 7);
    for (int i = 0; i < m; i++) w[size_t(r0 + i) * C + col] = val;
    if (col + 1 < C) dec_sorted_rec(dec, int4, w, C, col + 1, 1, 3, r0, m);
    return;
  }
  uint32_t cum[770];
  build_binom_cum(m, int4[node] & 0xFFFF, cum);
  int m0 = dec.decode_cum(cum, m + 1);
  for (int i = 0, acc = 0; i < m; i++) {  // m0 zeros spread over m updates
    acc += m0;
    if (acc >= m) { acc -= m; dec.upd(&int4[node], 0); }
    else dec.upd(&int4[node], 1);
  }
  dec_sorted_rec(dec, int4, w, C, col, node << 1, bit_idx - 1, r0, m0);
  dec_sorted_rec(dec, int4, w, C, col, (node << 1) | 1, bit_idx - 1, r0 + m0, m - m0);
}

// the adaptive model set of the v2/v3 stream (pysrc/weights_compress.py _Models)
template <class S>
struct ModelsT {
  std::vector<S> meta;     // order-1: prev byte -> byte tree
  uint8_t meta_prev = 0;
  std::vector<S> name;     // order-2: (prev2, prev1) -> byte tree
  std::vector<S> raw;      // order-0 byte tree
  std::vector<S> int4;     // 4-bit tree, symbols 0..14
  std::vector<S> bf16_hi;  // byte tree
  std::vector<S> bf16_lo;  // hi byte -> byte tree
  std::vector<S> plane;    // 4 byte trees (byte position mod 4)

  explicit ModelsT(S init)
      : meta(256 * 256, init),
        name(size_t(65536) * 256, init),
        raw(256, init),
        int4(16 * 64, init),  // v7: 64 spread contexts (context 0 = v3-v6 model)
        bf16_hi(64 * 256, init),  // v4: 64 kinds
        bf16_lo(64 * 256 * 256, init),
        plane(4 * 256, init) {}
};

template <class Dec, class S>
WeightsFile load_v2(Reader& r, const char* path, S init, bool v4 = false, bool v5 = false,
                    bool v6 = false, bool v7 = false) {
  uint32_t n_tensors = r.u32();
  // v6: the tensor list (names, shapes, coder choices) is generated, and the
  // header's count field holds the permutation-group mask instead
  std::vector<Tfw6Spec> spec;
  if (v6) spec = tfw6_spec(n_tensors), n_tensors = uint32_t(spec.size());
  Dec dec(r.p, r.left);
  if (v4) dec.limit = kV4Limit;
  ModelsT<S> m(init);

  auto get_meta = [&]() -> uint8_t {
    uint8_t b = uint8_t(dec.decode_tree(&m.meta[size_t(m.meta_prev) * 256], 8));
    m.meta_prev = b;
    return b;
  };

  WeightsFile wf;
  wf.tensors.reserve(n_tensors);
  for (uint32_t i = 0; i < n_tensors; i++) {
    std::string name;
    WTensor t;
    uint8_t encoding;
    size_t kind = 0;
    int n_blocks = 0;
    uint32_t ndim;
#ifdef FX2_V7_ONLY
    {  // release: only the v7 format is linked in
#else
    if (v6) {
#endif
      const Tfw6Spec& q = spec[i];
      name = q.name;
      t.dtype = q.dtype;
      t.shape.assign(q.shape.begin(), q.shape.end());
      ndim = uint32_t(q.shape.size());
      encoding = q.enc;
      kind = q.kind;
      n_blocks = q.nb;
    }
#ifndef FX2_V7_ONLY
    else {
    uint32_t name_len = get_meta();
    name.assign(name_len, '\0');
    uint32_t c2 = 0, c1 = 0;
    for (uint32_t k = 0; k < name_len; k++) {
      uint32_t ch = dec.decode_tree(&m.name[size_t((c2 << 8) | c1) * 256], 8);
      name[k] = char(ch);
      c2 = c1;
      c1 = ch;
    }

    t.dtype = get_meta();
    dtype_size(t.dtype);  // validates the code
    ndim = get_meta();
    if (ndim > 8) die("%s: %s: absurd ndim %u", path, name.c_str(), ndim);
    t.shape.resize(ndim);
    for (uint32_t d = 0; d < ndim; d++) {
      uint32_t v = 0;
      for (int k = 0; k < 4; k++) v |= uint32_t(get_meta()) << (8 * k);
      t.shape[d] = v;
    }
    encoding = get_meta();
    // v4: per-tensor model set for the bf16 coders (pysrc _v4_kind)
    if (v4 && (encoding == ENC_BF16 || encoding == ENC_BF16F32)) {
      kind = get_meta() & 63;
    }
    n_blocks = v5 && encoding == ENC_INT4_SORTED ? get_meta() : 0;
    }
#endif
    size_t numel = 1;
    for (uint32_t d = 0; d < ndim; d++) numel *= t.shape[d];
    t.numel = numel;
    size_t bytes = numel * dtype_size(t.dtype);
    t.data.resize(bytes);

    switch (encoding) {
      case ENC_INT4: {
        if (t.dtype != DT_I8) die("%s: %s: ENC_INT4 on dtype %u", path,
                                  name.c_str(), unsigned(t.dtype));
        int8_t* out = reinterpret_cast<int8_t*>(t.data.data());
        // v7: context = bucketed running mean |q| of the column (rows above)
        // x of the row (columns to the left), 8 x 8 (tools/tfw5 spread_bucket)
        auto bucket = [](uint32_t sum, size_t n) -> uint32_t {
          if (!n) return 0;
          uint32_t a = uint32_t(sum * 4 / n);
          return a > 15 ? 7 : a / 2;
        };
        size_t C = ndim == 2 ? t.shape[1] : numel;
        std::vector<uint32_t> csum(C, 0);
        uint32_t rsum = 0;
        for (size_t k = 0; k < numel; k++) {
          size_t col = k % C;
          if (!col) rsum = 0;
          uint32_t ctx = v7 ? bucket(csum[col], k / C) * 8 + bucket(rsum, col) : 0;
          out[k] = int8_t(int(dec.decode_tree(m.int4.data() + 16 * ctx, 4)) - 7);
          uint32_t a = uint32_t(out[k] < 0 ? -out[k] : out[k]);
          csum[col] += a;
          rsum += a;
        }
        break;
      }
      case ENC_INT4_SORTED: {
        if constexpr (std::is_same<Dec, BinDecoder3>::value) {
          if (!v5 || t.dtype != DT_I8 || ndim != 2 || n_blocks < 1 ||
              t.shape[0] % n_blocks || t.shape[0] / n_blocks > 768)
            die("%s: %s: bad sorted int4 tensor", path, name.c_str());
          int8_t* out = reinterpret_cast<int8_t*>(t.data.data());
          int C = int(t.shape[1]), br = int(t.shape[0]) / n_blocks;
          for (int b = 0; b < n_blocks; b++)
            dec_sorted_rec(dec, m.int4.data(), out + size_t(b) * br * C, C, 0, 1, 3, 0, br);
          break;
        }
        die("%s: %s: sorted int4 needs v5", path, name.c_str());
      }
      case ENC_BF16:
      case ENC_BF16F32: {
        bool f32 = encoding == ENC_BF16F32;
        if (t.dtype != (f32 ? DT_F32 : DT_BF16))
          die("%s: %s: bf16 encoding on dtype %u", path, name.c_str(),
              unsigned(t.dtype));
        for (size_t k = 0; k < numel; k++) {
          uint32_t hi = dec.decode_tree(&m.bf16_hi[kind * 256], 8);
          uint32_t lo = dec.decode_tree(&m.bf16_lo[(kind * 256 + hi) * 256], 8);
          uint32_t v = (hi << 8) | lo;
          if (f32)
            reinterpret_cast<uint32_t*>(t.data.data())[k] = v << 16;
          else
            reinterpret_cast<uint16_t*>(t.data.data())[k] = uint16_t(v);
        }
        break;
      }
      case ENC_PLANE4: {
        if (dtype_size(t.dtype) != 4)
          die("%s: %s: ENC_PLANE4 on dtype %u", path, name.c_str(),
              unsigned(t.dtype));
        for (size_t k = 0; k < bytes; k++)
          t.data[k] = uint8_t(dec.decode_tree(&m.plane[(k & 3) * 256], 8));
        break;
      }
      case ENC_ROPE_SIN:
      case ENC_ROPE_COS: {
        if (t.dtype != DT_F32 || ndim != 2)
          die("%s: %s: bad rope tensor", path, name.c_str());
        if (!wf.has("rope.inv_freq"))
          die("%s: %s: rope.inv_freq not decoded yet", path, name.c_str());
        const WTensor& inv = wf.get("rope.inv_freq");
        if (inv.dtype != DT_F32 || inv.numel != t.shape[1])
          die("%s: %s: rope.inv_freq mismatch", path, name.c_str());
        const float* invf = inv.f32();
        float* out = reinterpret_cast<float*>(t.data.data());
        int cos_bias = encoding == ENC_ROPE_COS ? 1 : 0;
        for (size_t pos = 0; pos < t.shape[0]; pos++)
          for (size_t col = 0; col < t.shape[1]; col++)
            out[pos * t.shape[1] + col] =
                sincosf_cuda(float(pos) * invf[col], cos_bias);
        break;
      }
      case ENC_RAW: {
        for (size_t k = 0; k < bytes; k++)
          t.data[k] = uint8_t(dec.decode_tree(m.raw.data(), 8));
        break;
      }
      default:
        die("%s: %s: unknown encoding %u", path, name.c_str(),
            unsigned(encoding));
    }

    if (!wf.tensors.emplace(name, std::move(t)).second)
      die("%s: duplicate tensor %s", path, name.c_str());
  }
  return wf;
}

}  // namespace

// FX2TFWC5 (cpp_infer/src/tfw5a_dec.hpp): symmetric order-0 + online
// rank-1 Cholesky linear prediction with a Gaussian copula for the int4
// tensors. Double arithmetic only (no libm); this TU has fp contract(off)
// from above, so every op is a plain IEEE-754 instruction on every x86-64 CPU.
#include "tfw5a_dec.hpp"
namespace {
WeightsFile load_tfw5(const std::vector<uint8_t>& buf, const char* path) {
  std::vector<tfw5::Tensor> ts = tfw5::decode(buf.data(), buf.size());
  WeightsFile wf;
  wf.tensors.reserve(ts.size());
  for (tfw5::Tensor& a : ts) {
    WTensor t;
    t.dtype = a.dtype;
    t.shape.assign(a.shape.begin(), a.shape.end());
    size_t numel = 1;
    for (uint32_t d : a.shape) numel *= d;
    t.numel = numel;
    if (a.encoding == ENC_ROPE_SIN || a.encoding == ENC_ROPE_COS) {
      if (t.dtype != DT_F32 || t.shape.size() != 2 || !wf.has("rope.inv_freq"))
        die("%s: %s: bad rope tensor", path, a.name.c_str());
      const WTensor& inv = wf.get("rope.inv_freq");
      if (inv.dtype != DT_F32 || inv.numel != t.shape[1])
        die("%s: %s: rope.inv_freq mismatch", path, a.name.c_str());
      t.data.resize(numel * 4);
      const float* invf = inv.f32();
      float* out = reinterpret_cast<float*>(t.data.data());
      int cos_bias = a.encoding == ENC_ROPE_COS ? 1 : 0;
      for (size_t pos = 0; pos < t.shape[0]; pos++)
        for (size_t col = 0; col < t.shape[1]; col++)
          out[pos * t.shape[1] + col] = sincosf_cuda(float(pos) * invf[col], cos_bias);
    } else {
      t.data = std::move(a.data);
    }
    if (!wf.tensors.emplace(a.name, std::move(t)).second)
      die("%s: duplicate tensor %s", path, a.name.c_str());
  }
  return wf;
}
}  // namespace

WeightsFile WeightsFile::load_compressed(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) die("cannot open %s", path);
  std::fseek(f, 0, SEEK_END);
  long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size < 12) die("%s: too small", path);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  if (std::fread(buf.data(), 1, buf.size(), f) != buf.size())
    die("%s: short read", path);
  std::fclose(f);

  Reader r{buf.data(), buf.size(), path};
  char magic[8];
  r.read(magic, 8);
  // FX2TFWC5 = the format in cpp_infer/src/tfw5a_dec.hpp; the older sorted-int4
  // v5 was superseded by v6/v7 and is no longer read
  if (std::memcmp(magic, "FX2TFWC5", 8) == 0) return load_tfw5(buf, path);
#ifdef FX2_TFW5_ONLY
  die("%s: bad magic", path);  // release: only the FX2TFWC5 format is linked in
#endif
#ifdef FX2_V7_ONLY
  if (std::memcmp(magic, "FX2TFWC7", 8) == 0)
    return load_v2<BinDecoder3, uint32_t>(r, path, kV3Init, true, true, true, true);
  die("%s: bad magic", path);
#endif
  if (std::memcmp(magic, "FX2TFWC", 7) == 0 && magic[7] >= '3' && magic[7] <= '7' && magic[7] != '5')
    return load_v2<BinDecoder3, uint32_t>(r, path, kV3Init, magic[7] >= '4', magic[7] >= '5',
                                          magic[7] >= '6', magic[7] == '7');
#ifdef FX2_V34_ONLY
  // release build: only the v3/v4 formats are linked in (decoder code is
  // counted in the archive size)
  die("%s: bad magic", path);
#else
  if (std::memcmp(magic, "FX2TFWC2", 8) == 0)
    return load_v2<BinDecoder, uint16_t>(r, path, 1024);
  if (std::memcmp(magic, "FX2TFWC1", 8) != 0) die("%s: bad magic", path);

  uint32_t n_tensors = r.u32();
  WeightsFile wf;
  wf.tensors.reserve(n_tensors);
  for (uint32_t i = 0; i < n_tensors; i++) {
    uint32_t name_len = r.u32();
    if (name_len > 4096) die("%s: absurd name length %u", path, name_len);
    std::string name(name_len, '\0');
    r.read(&name[0], name_len);

    WTensor t;
    t.dtype = r.u8();
    dtype_size(t.dtype);  // validates the code
    uint32_t ndim = r.u32();
    if (ndim > 8) die("%s: %s: absurd ndim %u", path, name.c_str(), ndim);
    t.shape.resize(ndim);
    size_t numel = 1;
    for (uint32_t d = 0; d < ndim; d++) {
      t.shape[d] = r.u32();
      numel *= t.shape[d];
    }
    t.numel = numel;
    size_t bytes = numel * dtype_size(t.dtype);
    t.data.resize(bytes);
    if (t.dtype == DT_I8) {
      uint32_t stream_len = r.u32();
      r.need(stream_len);
      decode_i8_uniform15(r.p, stream_len,
                          reinterpret_cast<int8_t*>(t.data.data()), numel);
      r.p += stream_len;
      r.left -= stream_len;
    } else {
      r.read(t.data.data(), bytes);
    }

    if (!wf.tensors.emplace(name, std::move(t)).second)
      die("%s: duplicate tensor %s", path, name.c_str());
  }
  if (r.left != 0)
    die("%s: %zu trailing bytes after last tensor", path, r.left);
  return wf;
#endif
}

}  // namespace fx2
