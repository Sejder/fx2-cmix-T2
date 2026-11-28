// tfw5_convert.cpp: Lossless FX2TFWC4 -> FX2TFWC5 converter + bit-exact round-trip verifier.
// Applies 66 exact functional permutations (12 mlp.up, 9 fg_up, 9 og_up, 9*3 Kimi K-heads, 3*3 Van V-heads)
// and codes sorted int4 blocks with zero-header bit-tree binomial range coding (no libm).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include "../../cpp_infer/src/tfw6_spec.h"

static const uint32_t kV4Limit = 511;
static const uint32_t kV3Init = 32768;

enum { DT_I8 = 0, DT_BF16 = 1, DT_F32 = 2, DT_I32 = 3 };
enum {
  ENC_RAW = 0,
  ENC_INT4 = 1,
  ENC_BF16 = 2,
  ENC_PLANE4 = 3,
  ENC_ROPE_SIN = 4,
  ENC_ROPE_COS = 5,
  ENC_BF16F32 = 6,
  ENC_INT4_SORTED = 7
};

static size_t dtype_sz(uint8_t dt) {
  switch (dt) {
    case DT_F32: case DT_I32: return 4;
    case DT_BF16: return 2;
    case DT_I8: return 1;
    default: fprintf(stderr, "bad dtype %u\n", dt); exit(1);
  }
}

static uint16_t DV[kV4Limit + 1];
static void init_dv() {
  for (uint32_t n = 0; n <= kV4Limit; n++) DV[n] = uint16_t(131072 / (2 * n + 3));
}

static inline void upd_state(uint32_t* st, int bit, uint32_t limit = kV4Limit) {
  uint32_t v = *st, pr = v & 0xFFFF, n = v >> 16;
  int target = bit ? 0 : 65535;
  pr = uint32_t(int64_t(pr) + ((int64_t(target - int(pr)) * DV[n]) >> 16));
  if (n < limit) n++;
  *st = pr | (n << 16);
}

// Compute binomial cumulative table cum[0..m+1] for k = count of bit==0 in m trials,
// given p0 = P(bit==0). Total <= 60769 < 65536. Zero libm!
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

struct BinEncoder3 {
  std::vector<uint8_t> out;
  uint64_t low = 0;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t cache_size = 1;
  uint8_t cache = 0;
  uint32_t limit = kV4Limit;

  void shift_low() {
    uint32_t low_hi = uint32_t(low >> 32);
    if (low_hi != 0 || uint32_t(low) < 0xFF000000u) {
      uint8_t temp = cache;
      do {
        out.push_back(uint8_t(temp + low_hi));
        temp = 0xFF;
      } while (--cache_size != 0);
      cache = uint8_t(uint32_t(low) >> 24);
    }
    cache_size++;
    low = uint64_t(uint32_t(low) << 8);
  }
  void encode_bit(uint32_t* st, int bit) {
    uint32_t v = *st, pr = v & 0xFFFF;
    uint32_t q = pr >> 4;
    q = q < 1 ? 1 : q > 4095 ? 4095 : q;
    uint32_t bound = (range >> 12) * q;
    if (bit == 0) {
      range = bound;
    } else {
      low += bound;
      range -= bound;
    }
    upd_state(st, bit, limit);
    while (range < (1u << 24)) {
      range <<= 8;
      shift_low();
    }
  }
  void encode_tree(uint32_t* probs, int nbits, uint32_t sym) {
    uint32_t node = 1;
    for (int k = nbits - 1; k >= 0; k--) {
      int bit = (sym >> k) & 1;
      encode_bit(&probs[node], bit);
      node = (node << 1) | bit;
    }
  }
  void encode_cum(uint32_t lo, uint32_t hi, uint32_t total) {
    uint32_t r = range / total;
    low += uint64_t(r) * lo;
    range = r * (hi - lo);
    while (range < (1u << 24)) {
      range <<= 8;
      shift_low();
    }
  }
  void finish() {
    for (int i = 0; i < 5; i++) shift_low();
  }
};

struct BinDecoder3 {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;
  uint32_t limit = kV4Limit;

  BinDecoder3(const uint8_t* data, size_t len) : p(data), end(data + len) {
    p++;
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }
  int decode_bit(uint32_t* st) {
    uint32_t v = *st, pr = v & 0xFFFF;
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
    upd_state(st, bit, limit);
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

// v7: context of a plain int4 symbol = bucketed running mean |q| of its column
// (rows above) x of its row (columns to the left): 8 x 8 buckets
static inline uint32_t spread_bucket(uint32_t sum, size_t n) {
  if (!n) return 0;
  uint32_t a = uint32_t(sum * 4 / n);
  return a > 15 ? 7 : a / 2;
}

struct Models {
  std::vector<uint32_t> meta, name, raw, int4, bf16_hi, bf16_lo, plane;
  uint8_t meta_prev = 0;
  Models()
      : meta(256 * 256, kV3Init),
        name(size_t(65536) * 256, kV3Init),
        raw(256, kV3Init),
        int4(16 * 64, kV3Init),  // v7: 64 spread contexts (context 0 = v3-v6 model)
        bf16_hi(64 * 256, kV3Init),
        bf16_lo(64 * 256 * 256, kV3Init),
        plane(4 * 256, kV3Init) {}
};

// Recursive bit-tree binomial encoder/decoder for sorted int4 block [R x C].
static void upd_multi(uint32_t* st, int m0, int m) {
  int acc = 0;
  for (int i = 0; i < m; i++) {
    acc += m0;
    if (acc >= m) { acc -= m; upd_state(st, 0); }
    else upd_state(st, 1);
  }
}

static void enc_sorted_rec(BinEncoder3& enc, Models& mod, const int8_t* w, int C,
                           int col, uint32_t node, int bit_idx, int r0, int m) {
  if (m == 0) return;
  if (m == 1) {
    uint32_t sym = uint32_t(int(w[size_t(r0) * C + col]) + 7);
    for (int b = bit_idx; b >= 0; b--) {
      int bit = (sym >> b) & 1;
      enc.encode_bit(&mod.int4[node], bit);
      node = (node << 1) | bit;
    }
    for (int c = col + 1; c < C; c++)
      enc.encode_tree(mod.int4.data(), 4, uint32_t(int(w[size_t(r0) * C + c]) + 7));
    return;
  }
  if (bit_idx < 0) {
    if (col + 1 < C) enc_sorted_rec(enc, mod, w, C, col + 1, 1, 3, r0, m);
    return;
  }
  int m0 = 0;
  while (m0 < m && (((int(w[size_t(r0 + m0) * C + col]) + 7) >> bit_idx) & 1) == 0) m0++;
  uint32_t cum[770];
  uint32_t total = build_binom_cum(m, mod.int4[node] & 0xFFFF, cum);
  enc.encode_cum(cum[m0], cum[m0 + 1], total);
  upd_multi(&mod.int4[node], m0, m);
  enc_sorted_rec(enc, mod, w, C, col, node << 1, bit_idx - 1, r0, m0);
  enc_sorted_rec(enc, mod, w, C, col, (node << 1) | 1, bit_idx - 1, r0 + m0, m - m0);
}

static void dec_sorted_rec(BinDecoder3& dec, Models& mod, int8_t* w, int C,
                           int col, uint32_t node, int bit_idx, int r0, int m) {
  if (m == 0) return;
  if (m == 1) {
    for (int b = bit_idx; b >= 0; b--)
      node = (node << 1) | dec.decode_bit(&mod.int4[node]);
    w[size_t(r0) * C + col] = int8_t(int(node - 16) - 7);
    for (int c = col + 1; c < C; c++)
      w[size_t(r0) * C + c] = int8_t(int(dec.decode_tree(mod.int4.data(), 4)) - 7);
    return;
  }
  if (bit_idx < 0) {
    int8_t val = int8_t(int(node - 16) - 7);
    for (int i = 0; i < m; i++) w[size_t(r0 + i) * C + col] = val;
    if (col + 1 < C) dec_sorted_rec(dec, mod, w, C, col + 1, 1, 3, r0, m);
    return;
  }
  uint32_t cum[770];
  build_binom_cum(m, mod.int4[node] & 0xFFFF, cum);
  int m0 = dec.decode_cum(cum, m + 1);
  upd_multi(&mod.int4[node], m0, m);
  dec_sorted_rec(dec, mod, w, C, col, node << 1, bit_idx - 1, r0, m0);
  dec_sorted_rec(dec, mod, w, C, col, (node << 1) | 1, bit_idx - 1, r0 + m0, m - m0);
}

struct Tensor {
  std::string name;
  uint8_t dtype = 0;
  std::vector<uint32_t> shape;
  uint8_t encoding = 0;
  uint8_t kind = 0;
  uint8_t n_blocks = 1;  // for ENC_INT4_SORTED
  std::vector<uint8_t> data;
};

static std::vector<Tensor> load_tfw(const std::vector<uint8_t>& buf) {
  if (buf.size() < 12) exit(2);
  bool v7 = (memcmp(buf.data(), "FX2TFWC7", 8) == 0);
  bool v6 = v7 || (memcmp(buf.data(), "FX2TFWC6", 8) == 0);
  bool v5 = v6 || (memcmp(buf.data(), "FX2TFWC5", 8) == 0);
  if (!v5 && memcmp(buf.data(), "FX2TFWC4", 8) != 0) {
    fprintf(stderr, "bad magic\n"); exit(2);
  }
  uint32_t n_tensors;
  memcpy(&n_tensors, buf.data() + 8, 4);
  std::vector<fx2::Tfw6Spec> spec;
  if (v6) spec = fx2::tfw6_spec(n_tensors), n_tensors = uint32_t(spec.size());
  BinDecoder3 dec(buf.data() + 12, buf.size() - 12);
  Models m;
  auto get_meta = [&]() -> uint8_t {
    uint8_t b = uint8_t(dec.decode_tree(&m.meta[size_t(m.meta_prev) * 256], 8));
    m.meta_prev = b;
    return b;
  };
  std::vector<Tensor> out;
  out.reserve(n_tensors);
  for (uint32_t i = 0; i < n_tensors; i++) {
    Tensor t;
    if (v6) {
      const fx2::Tfw6Spec& q = spec[i];
      t.name = q.name; t.dtype = q.dtype; t.shape = q.shape; t.encoding = q.enc;
      t.kind = q.kind; t.n_blocks = q.nb;
    } else {
    uint32_t nlen = get_meta();
    t.name.resize(nlen);
    uint32_t c2 = 0, c1 = 0;
    for (uint32_t k = 0; k < nlen; k++) {
      uint32_t ch = dec.decode_tree(&m.name[size_t((c2 << 8) | c1) * 256], 8);
      t.name[k] = char(ch);
      c2 = c1; c1 = ch;
    }
    t.dtype = get_meta();
    uint32_t ndim = get_meta();
    t.shape.resize(ndim);
    for (uint32_t d = 0; d < ndim; d++) {
      uint32_t v = 0;
      for (int k = 0; k < 4; k++) v |= uint32_t(get_meta()) << (8 * k);
      t.shape[d] = v;
    }
    t.encoding = get_meta();
    if (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32) t.kind = get_meta() & 63;
    if (t.encoding == ENC_INT4_SORTED) t.n_blocks = get_meta();
    }
    size_t numel = 1;
    for (uint32_t v : t.shape) numel *= v;
    size_t bytes = numel * dtype_sz(t.dtype);
    t.data.resize(bytes);

    switch (t.encoding) {
      case ENC_INT4: {
        int8_t* p = reinterpret_cast<int8_t*>(t.data.data());
        size_t C = t.shape.size() == 2 ? t.shape[1] : numel;
        std::vector<uint32_t> csum(C, 0);
        uint32_t rsum = 0;
        for (size_t k = 0; k < numel; k++) {
          size_t col = k % C;
          if (!col) rsum = 0;
          uint32_t ctx = v7 ? spread_bucket(csum[col], k / C) * 8 + spread_bucket(rsum, col) : 0;
          p[k] = int8_t(int(dec.decode_tree(m.int4.data() + 16 * ctx, 4)) - 7);
          csum[col] += uint32_t(abs(int(p[k]))); rsum += uint32_t(abs(int(p[k])));
        }
        break;
      }
      case ENC_INT4_SORTED: {
        int8_t* p = reinterpret_cast<int8_t*>(t.data.data());
        int R = int(t.shape[0]), C = int(t.shape[1]);
        int br = R / int(t.n_blocks);
        for (int b = 0; b < int(t.n_blocks); b++)
          dec_sorted_rec(dec, m, p + size_t(b) * br * C, C, 0, 1, 3, 0, br);
        break;
      }
      case ENC_BF16:
      case ENC_BF16F32: {
        bool f32 = (t.encoding == ENC_BF16F32);
        for (size_t k = 0; k < numel; k++) {
          uint32_t hi = dec.decode_tree(&m.bf16_hi[size_t(t.kind) * 256], 8);
          uint32_t lo = dec.decode_tree(&m.bf16_lo[(size_t(t.kind) * 256 + hi) * 256], 8);
          uint32_t v = (hi << 8) | lo;
          if (f32) reinterpret_cast<uint32_t*>(t.data.data())[k] = v << 16;
          else reinterpret_cast<uint16_t*>(t.data.data())[k] = uint16_t(v);
        }
        break;
      }
      case ENC_PLANE4: {
        for (size_t k = 0; k < bytes; k++)
          t.data[k] = uint8_t(dec.decode_tree(&m.plane[(k & 3) * 256], 8));
        break;
      }
      case ENC_ROPE_SIN:
      case ENC_ROPE_COS:
        break;
      case ENC_RAW: {
        for (size_t k = 0; k < bytes; k++)
          t.data[k] = uint8_t(dec.decode_tree(m.raw.data(), 8));
        break;
      }
      default:
        fprintf(stderr, "unknown enc %u\n", t.encoding); exit(3);
    }
    out.push_back(std::move(t));
  }
  return out;
}

static std::vector<uint8_t> save_tfw(const std::vector<Tensor>& ts, bool v5, int v6g = -1, bool v7 = false) {
  BinEncoder3 enc;
  Models m;
  auto put_meta = [&](uint8_t b) {
    enc.encode_tree(&m.meta[size_t(m.meta_prev) * 256], 8, b);
    m.meta_prev = b;
  };
  for (const auto& t : ts) {
    if (v6g < 0) {
    put_meta(uint8_t(t.name.size()));
    uint32_t c2 = 0, c1 = 0;
    for (char ch : t.name) {
      uint8_t u = uint8_t(ch);
      enc.encode_tree(&m.name[size_t((c2 << 8) | c1) * 256], 8, u);
      c2 = c1; c1 = u;
    }
    put_meta(t.dtype);
    put_meta(uint8_t(t.shape.size()));
    for (uint32_t v : t.shape) {
      for (int k = 0; k < 4; k++) put_meta(uint8_t((v >> (8 * k)) & 0xFF));
    }
    put_meta(t.encoding);
    if (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32) put_meta(t.kind);
    if (t.encoding == ENC_INT4_SORTED) put_meta(t.n_blocks);
    }
    size_t numel = 1;
    for (uint32_t v : t.shape) numel *= v;
    size_t bytes = numel * dtype_sz(t.dtype);
    switch (t.encoding) {
      case ENC_INT4: {
        const int8_t* p = reinterpret_cast<const int8_t*>(t.data.data());
        size_t C = t.shape.size() == 2 ? t.shape[1] : numel;
        std::vector<uint32_t> csum(C, 0);
        uint32_t rsum = 0;
        for (size_t k = 0; k < numel; k++) {
          size_t col = k % C;
          if (!col) rsum = 0;
          uint32_t ctx = v7 ? spread_bucket(csum[col], k / C) * 8 + spread_bucket(rsum, col) : 0;
          enc.encode_tree(m.int4.data() + 16 * ctx, 4, uint32_t(int(p[k]) + 7));
          csum[col] += uint32_t(abs(int(p[k]))); rsum += uint32_t(abs(int(p[k])));
        }
        break;
      }
      case ENC_INT4_SORTED: {
        const int8_t* p = reinterpret_cast<const int8_t*>(t.data.data());
        int R = int(t.shape[0]), C = int(t.shape[1]);
        int br = R / int(t.n_blocks);
        for (int b = 0; b < int(t.n_blocks); b++)
          enc_sorted_rec(enc, m, p + size_t(b) * br * C, C, 0, 1, 3, 0, br);
        break;
      }
      case ENC_BF16:
      case ENC_BF16F32: {
        bool f32 = (t.encoding == ENC_BF16F32);
        for (size_t k = 0; k < numel; k++) {
          uint32_t v = f32 ? (reinterpret_cast<const uint32_t*>(t.data.data())[k] >> 16)
                           : reinterpret_cast<const uint16_t*>(t.data.data())[k];
          uint32_t hi = (v >> 8) & 0xFF, lo = v & 0xFF;
          enc.encode_tree(&m.bf16_hi[size_t(t.kind) * 256], 8, hi);
          enc.encode_tree(&m.bf16_lo[(size_t(t.kind) * 256 + hi) * 256], 8, lo);
        }
        break;
      }
      case ENC_PLANE4: {
        for (size_t k = 0; k < bytes; k++)
          enc.encode_tree(&m.plane[(k & 3) * 256], 8, t.data[k]);
        break;
      }
      case ENC_ROPE_SIN:
      case ENC_ROPE_COS:
        break;
      case ENC_RAW: {
        for (size_t k = 0; k < bytes; k++)
          enc.encode_tree(m.raw.data(), 8, t.data[k]);
        break;
      }
    }
  }
  enc.finish();
  std::vector<uint8_t> out(12 + enc.out.size());
  memcpy(out.data(), v7 ? "FX2TFWC7" : v6g >= 0 ? "FX2TFWC6" : v5 ? "FX2TFWC5" : "FX2TFWC4", 8);
  uint32_t n = v6g >= 0 ? uint32_t(v6g) : uint32_t(ts.size());
  memcpy(out.data() + 8, &n, 4);
  memcpy(out.data() + 12, enc.out.data(), enc.out.size());
  return out;
}

static std::vector<int> lex_sort_rows(const int8_t* w, int R, int C) {
  std::vector<int> perm(R);
  std::iota(perm.begin(), perm.end(), 0);
  std::sort(perm.begin(), perm.end(), [&](int a, int b) {
    const int8_t* ra = w + size_t(a) * C;
    const int8_t* rb = w + size_t(b) * C;
    for (int c = 0; c < C; c++) {
      if (ra[c] != rb[c]) return ra[c] < rb[c];
    }
    return a < b;
  });
  return perm;
}

static void permute_rows(Tensor& t, int r_off, const std::vector<int>& perm) {
  int R = int(perm.size());
  size_t row_bytes = dtype_sz(t.dtype);
  for (size_t d = 1; d < t.shape.size(); d++) row_bytes *= t.shape[d];
  std::vector<uint8_t> tmp(size_t(R) * row_bytes);
  for (int i = 0; i < R; i++)
    memcpy(tmp.data() + size_t(i) * row_bytes,
           t.data.data() + size_t(r_off + perm[i]) * row_bytes, row_bytes);
  memcpy(t.data.data() + size_t(r_off) * row_bytes, tmp.data(), tmp.size());
}

static void permute_cols(Tensor& t, int c_off, const std::vector<int>& perm) {
  int R = int(t.shape[0]), C = int(t.shape[1]), M = int(perm.size());
  size_t esz = dtype_sz(t.dtype);
  std::vector<uint8_t> tmp(size_t(M) * esz);
  for (int r = 0; r < R; r++) {
    uint8_t* row = t.data.data() + size_t(r) * C * esz;
    for (int i = 0; i < M; i++)
      memcpy(tmp.data() + size_t(i) * esz, row + size_t(c_off + perm[i]) * esz, esz);
    memcpy(row + size_t(c_off) * esz, tmp.data(), tmp.size());
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <in.tfw4> <out.tfw5>\n", argv[0]);
    return 1;
  }
  init_dv();
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror("open in"); return 1; }
  fseek(f, 0, SEEK_END);
  size_t sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> inbuf(sz);
  if (fread(inbuf.data(), 1, sz, f) != sz) return 1;
  fclose(f);

  auto ts = load_tfw(inbuf);
  printf("Loaded %zu tensors from %s (%zu B)\n", ts.size(), argv[1], sz);

  // Sanity check: re-encode v4 unchanged
  auto re4 = save_tfw(ts, false);
  printf("Re-encoded v4: %zu B (diff %+zd B)\n", re4.size(), ptrdiff_t(re4.size()) - ptrdiff_t(sz));

  std::unordered_map<std::string, size_t> idx;
  for (size_t i = 0; i < ts.size(); i++) idx[ts[i].name] = i;
  auto get = [&](const std::string& n) -> Tensor& {
    auto it = idx.find(n);
    if (it == idx.end()) { fprintf(stderr, "missing %s\n", n.c_str()); exit(4); }
    return ts[it->second];
  };

  int n_groups = 0;
  // TFW5_GROUPS bitmask: 1 mlp, 2 fg_up, 4 og_up, 8 Kimi K-heads, 16 vanilla V-heads
  const char* gs = getenv("TFW5_GROUPS");
  int G = gs ? atoi(gs) : 31;
  for (int l = 0; l < 12; l++) {
    std::string b = "blocks." + std::to_string(l) + ".";
    // 1. MLP hidden units (768)
    if (G & 1) {
      Tensor& upq = get(b + "mlp.up.weight.q");
      auto perm = lex_sort_rows(reinterpret_cast<const int8_t*>(upq.data.data()), 768, 192);
      permute_rows(upq, 0, perm);
      permute_rows(get(b + "mlp.up.weight.scale"), 0, perm);
      permute_cols(get(b + "mlp.down.weight.q"), 0, perm);
      upq.encoding = ENC_INT4_SORTED;
      upq.n_blocks = 1;
      n_groups++;
    }
    std::string a = b + "attention.";
    if (idx.count(a + "forget_gate_projection.up.weight.q")) {
      // Kimi layer
      // 2. fg_up (64)
      if (G & 2) {
        Tensor& upq = get(a + "forget_gate_projection.up.weight.q");
        auto perm = lex_sort_rows(reinterpret_cast<const int8_t*>(upq.data.data()), 64, 192);
        permute_rows(upq, 0, perm);
        permute_rows(get(a + "forget_gate_projection.up.weight.scale"), 0, perm);
        permute_cols(get(a + "forget_gate_projection.down.weight.q"), 0, perm);
        upq.encoding = ENC_INT4_SORTED;
        upq.n_blocks = 1;
        n_groups++;
      }
      // 3. og_up (64)
      if (G & 4) {
        Tensor& upq = get(a + "output_gate_projection.up.weight.q");
        auto perm = lex_sort_rows(reinterpret_cast<const int8_t*>(upq.data.data()), 64, 192);
        permute_rows(upq, 0, perm);
        permute_rows(get(a + "output_gate_projection.up.weight.scale"), 0, perm);
        permute_cols(get(a + "output_gate_projection.down.weight.q"), 0, perm);
        upq.encoding = ENC_INT4_SORTED;
        upq.n_blocks = 1;
        n_groups++;
      }
      // 4. Kimi K-head channels (3 heads x 64)
      if (G & 8) {
        Tensor& qpq = get(a + "query_projection.weight.q");
        for (int h = 0; h < 3; h++) {
          auto perm = lex_sort_rows(reinterpret_cast<const int8_t*>(qpq.data.data()) + size_t(h) * 64 * 192, 64, 192);
          permute_rows(qpq, h * 64, perm);
          permute_rows(get(a + "query_projection.weight.scale"), h * 64, perm);
          permute_rows(get(a + "key_projection.weight.q"), h * 64, perm);
          permute_rows(get(a + "key_projection.weight.scale"), h * 64, perm);
          permute_rows(get(a + "query_convolution.weight"), h * 64, perm);
          permute_rows(get(a + "key_convolution.weight"), h * 64, perm);
          permute_rows(get(a + "forget_gate_projection.down.weight.q"), h * 64, perm);
          permute_rows(get(a + "forget_gate_projection.down.weight.scale"), h * 64, perm);
          permute_rows(get(a + "dt_bias"), h * 64, perm);
          n_groups++;
        }
        qpq.encoding = ENC_INT4_SORTED;
        qpq.n_blocks = 3;
      }
    } else if (G & 16) {
      // Vanilla layer: V-head channels (3 heads x 64)
      Tensor& vpq = get(a + "value_projection.weight.q");
      for (int h = 0; h < 3; h++) {
        auto perm = lex_sort_rows(reinterpret_cast<const int8_t*>(vpq.data.data()) + size_t(h) * 64 * 192, 64, 192);
        permute_rows(vpq, h * 64, perm);
        permute_rows(get(a + "value_projection.weight.scale"), h * 64, perm);
        permute_cols(get(a + "output_projection.weight.q"), h * 64, perm);
        n_groups++;
      }
      vpq.encoding = ENC_INT4_SORTED;
      vpq.n_blocks = 3;
    }
  }

  auto out5 = save_tfw(ts, true);
  ptrdiff_t delta = ptrdiff_t(out5.size()) - ptrdiff_t(sz);
  printf("Encoded v5 (%d groups): %zu B (delta %+zd B file = %+.2f KB on S x2!)\n",
         n_groups, out5.size(), delta, double(delta) * 2.0 / 1024.0);

  // Bit-exact round-trip verification!
  auto rt = load_tfw(out5);
  if (rt.size() != ts.size()) { fprintf(stderr, "RT count mismatch!\n"); return 5; }
  for (size_t i = 0; i < ts.size(); i++) {
    if (rt[i].name != ts[i].name || rt[i].dtype != ts[i].dtype ||
        rt[i].shape != ts[i].shape || rt[i].data != ts[i].data) {
      fprintf(stderr, "RT MISMATCH on tensor %zu (%s)!\n", i, ts[i].name.c_str());
      return 6;
    }
  }
  printf("TFW5_RT_OK: %zu/%zu tensors BIT-EXACT!\n", rt.size(), ts.size());
  if (getenv("TFW6")) {  // v6: tensor list generated by tfw6_spec(G), not coded
    auto spec = fx2::tfw6_spec(uint32_t(G));
    if (spec.size() != ts.size()) { fprintf(stderr, "v6 spec count %zu != %zu\n", spec.size(), ts.size()); return 7; }
    for (size_t i = 0; i < ts.size(); i++) {
      const auto& q = spec[i]; const auto& t = ts[i];
      bool kind_used = t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32;
      bool nb_used = t.encoding == ENC_INT4_SORTED;
      if (q.name != t.name || q.dtype != t.dtype || q.shape != t.shape || q.enc != t.encoding ||
          (kind_used && q.kind != t.kind) || (nb_used && q.nb != t.n_blocks)) {
        fprintf(stderr, "v6 spec mismatch at %zu (%s vs %s)\n", i, q.name.c_str(), t.name.c_str()); return 8;
      }
    }
    auto out6 = save_tfw(ts, true, G, getenv("TFW7") != nullptr);
    auto rt6 = load_tfw(out6);
    for (size_t i = 0; i < ts.size(); i++)
      if (rt6[i].name != ts[i].name || rt6[i].shape != ts[i].shape || rt6[i].data != ts[i].data) {
        fprintf(stderr, "v6 RT mismatch at %zu\n", i); return 9;
      }
    printf("TFW%d_RT_OK: %zu B (v5 %zu, %+zd)\n", getenv("TFW7") ? 7 : 6, out6.size(), out5.size(), ptrdiff_t(out6.size()) - ptrdiff_t(out5.size()));
    out5 = out6;
  }

  FILE* fo = fopen(argv[2], "wb");
  if (!fo) { perror("open out"); return 1; }
  fwrite(out5.data(), 1, out5.size(), fo);
  fclose(fo);
  return 0;
}
