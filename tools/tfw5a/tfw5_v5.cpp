// tfw5_v5.cpp — Hardened zero-libm FX2TFWC5 v3 with Bayesian per-coord mixJ + long-range prewarm
// Zero libm transcendentals in decoder (only +, -, *, /, IEEE-exact std::sqrt).
// Build: g++ -O3 -ffp-contract=off -fno-math-errno -std=c++17 tools/tfw5a/tfw5_v5.cpp -o tfw5_v5
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <numeric>
#include <unordered_map>
#include "../../cpp_infer/src/tfw6_spec.h"

namespace {

enum : uint8_t { DT_I8 = 0, DT_BF16 = 1, DT_F32 = 2, DT_I32 = 3 };
enum : uint8_t {
  ENC_RAW = 0, ENC_INT4 = 1, ENC_BF16 = 2, ENC_PLANE4 = 3,
  ENC_ROPE_SIN = 4, ENC_ROPE_COS = 5, ENC_BF16F32 = 6, ENC_BF16F32_14 = 7,
};
size_t dtype_size(uint8_t d) { return d == DT_I8 ? 1 : d == DT_BF16 ? 2 : 4; }

struct Tensor {
  std::string name;
  uint8_t dtype = 0, encoding = 0, kind = 0;
  std::vector<uint32_t> shape;
  std::vector<uint8_t> data;
  size_t numel() const { size_t n = 1; for (auto d : shape) n *= d; return n; }
};

constexpr uint32_t kTop = 1u << 24, kV4Limit = 511, kV3Init = 32768;

struct RangeEnc {
  uint64_t low = 0; uint32_t range = ~0u, cache_size = 1; uint8_t cache = 0;
  std::vector<uint8_t> out; uint16_t dv[kV4Limit + 1];
  RangeEnc() { for (uint32_t n = 0; n <= kV4Limit; n++) dv[n] = uint16_t(131072 / (2 * n + 3)); }
  void shift_low() {
    if (low < 0xFF000000ull || low > 0xFFFFFFFFull) {
      uint8_t carry = uint8_t(low >> 32);
      out.push_back(uint8_t(cache + carry));
      for (uint32_t i = 1; i < cache_size; i++) out.push_back(uint8_t(0xFF + carry));
      cache = uint8_t((low >> 24) & 0xFF); cache_size = 0;
    }
    cache_size++; low = (low << 8) & 0xFFFFFFFFull;
  }
  void norm() { while (range < kTop) { range <<= 8; shift_low(); } }
  void enc_bit(uint32_t* st, int bit) {
    uint32_t v = *st, pr = v & 65535, n = v >> 16, q = std::clamp(pr >> 4, 1u, 4095u);
    uint32_t bnd = (range >> 12) * q;
    if (!bit) range = bnd; else { low += bnd; range -= bnd; }
    pr = uint32_t(int64_t(pr) + ((int64_t((bit ? 0 : 65535) - int(pr)) * dv[n]) >> 16));
    *st = pr | ((n < kV4Limit ? n + 1 : kV4Limit) << 16); norm();
  }
  void enc_raw(uint32_t val, int nb) {
    for (int k = nb - 1; k >= 0; k--) { range >>= 1; if ((val >> k) & 1) low += range; norm(); }
  }
  void enc_tree(uint32_t* probs, int nb, uint32_t sym) {
    uint32_t node = 1;
    for (int k = nb - 1; k >= 0; k--) { int b = (sym >> k) & 1; enc_bit(&probs[node], b); node = (node << 1) | b; }
  }
  void enc_cdf(uint32_t cum, uint32_t freq, uint32_t tot) {
    uint32_t r = range / tot; low += uint64_t(r) * cum; range = r * freq; norm();
  }
  void finish() { for (int i = 0; i < 5; i++) shift_low(); }
};

struct RangeDec {
  const uint8_t *p, *end; uint32_t range = ~0u, code = 0; uint16_t dv[kV4Limit + 1];
  RangeDec(const uint8_t* d, size_t n) : p(d + 1), end(d + n) {
    for (uint32_t i = 0; i <= kV4Limit; i++) dv[i] = uint16_t(131072 / (2 * i + 3));
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }
  void norm() { while (range < kTop) { code = (code << 8) | byte(); range <<= 8; } }
  int dec_bit(uint32_t* st) {
    uint32_t v = *st, pr = v & 65535, n = v >> 16, q = std::clamp(pr >> 4, 1u, 4095u);
    uint32_t bnd = (range >> 12) * q; int b = (code >= bnd);
    if (!b) range = bnd; else { code -= bnd; range -= bnd; }
    pr = uint32_t(int64_t(pr) + ((int64_t((b ? 0 : 65535) - int(pr)) * dv[n]) >> 16));
    *st = pr | ((n < kV4Limit ? n + 1 : kV4Limit) << 16); norm(); return b;
  }
  uint32_t dec_raw(int nb) {
    uint32_t v = 0; while (nb--) { range >>= 1; v <<= 1; if (code >= range) { code -= range; v |= 1; } norm(); } return v;
  }
  uint32_t dec_tree(uint32_t* probs, int nb) {
    uint32_t u = 1; for (int k = 0; k < nb; k++) u = (u << 1) | dec_bit(&probs[u]); return u - (1u << nb);
  }
  uint32_t dec_cdf(const uint16_t* cdf, int nsym) {
    uint32_t tot = cdf[nsym], r = range / tot, t = std::min(code / r, tot - 1);
    int s = 0; while (cdf[s + 1] <= t) s++;
    code -= r * cdf[s]; range = r * (cdf[s + 1] - cdf[s]); norm(); return uint32_t(s);
  }
};

std::vector<Tensor> read_tfw4(const char* path) {
  FILE* f = std::fopen(path, "rb"); if (!f) std::exit(1);
  std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(sz); if (std::fread(buf.data(), 1, sz, f) != sz) std::exit(1); std::fclose(f);
  uint32_t nt; std::memcpy(&nt, buf.data() + 8, 4);
  RangeDec dec(buf.data() + 12, sz - 12);
  std::vector<uint32_t> meta(65536, kV3Init), name_m(65536 * 256, kV3Init),
      raw_m(256, kV3Init), int4_m(16, kV3Init), bf_hi(64 * 256, kV3Init),
      bf_lo(64 * 65536, kV3Init), plane_m(1024, kV3Init);
  uint8_t mp = 0; auto gm = [&]() { return mp = uint8_t(dec.dec_tree(&meta[mp * 256], 8)); };
  std::vector<Tensor> ts(nt);
  for (auto& t : ts) {
    uint32_t nl = gm(); t.name.resize(nl); uint32_t c2 = 0, c1 = 0;
    for (uint32_t k = 0; k < nl; k++) { uint32_t ch = dec.dec_tree(&name_m[size_t((c2 << 8) | c1) * 256], 8); t.name[k] = char(ch); c2 = c1; c1 = ch; }
    t.dtype = gm(); uint32_t nd = gm(); t.shape.resize(nd);
    for (uint32_t d = 0; d < nd; d++) { uint32_t v = 0; for (int k = 0; k < 4; k++) v |= uint32_t(gm()) << (8 * k); t.shape[d] = v; }
    t.encoding = gm(); t.kind = (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32) ? (gm() & 63) : 0;
    size_t N = t.numel(), bytes = N * dtype_size(t.dtype);
    if (t.encoding != ENC_ROPE_SIN && t.encoding != ENC_ROPE_COS) t.data.resize(bytes);
    if (t.encoding == ENC_INT4) { int8_t* o = reinterpret_cast<int8_t*>(t.data.data()); for (size_t k = 0; k < N; k++) o[k] = int8_t(int(dec.dec_tree(int4_m.data(), 4)) - 7); }
    else if (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32) {
      bool f32 = (t.encoding == ENC_BF16F32);
      for (size_t k = 0; k < N; k++) {
        uint32_t hi = dec.dec_tree(&bf_hi[t.kind * 256], 8), lo = dec.dec_tree(&bf_lo[(t.kind * 256 + hi) * 256], 8), v = (hi << 8) | lo;
        if (f32) reinterpret_cast<uint32_t*>(t.data.data())[k] = v << 16; else reinterpret_cast<uint16_t*>(t.data.data())[k] = uint16_t(v);
      }
    } else if (t.encoding == ENC_PLANE4) { for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.dec_tree(&plane_m[(k & 3) * 256], 8)); }
    else if (t.encoding == ENC_RAW) { for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.dec_tree(raw_m.data(), 8)); }
  }
  return ts;
}

void write_tfw4(const char* path, const std::vector<Tensor>& ts) {
  RangeEnc enc;
  std::vector<uint32_t> meta(65536, kV3Init), name_m(65536 * 256, kV3Init),
      raw_m(256, kV3Init), int4_m(16, kV3Init), bf_hi(64 * 256, kV3Init),
      bf_lo(64 * 65536, kV3Init), plane_m(1024, kV3Init);
  uint8_t mp = 0; auto pm = [&](uint8_t b) { enc.enc_tree(&meta[mp * 256], 8, b); mp = b; };
  for (const auto& t : ts) {
    pm(uint8_t(t.name.size())); uint32_t c2 = 0, c1 = 0;
    for (unsigned char ch : t.name) { enc.enc_tree(&name_m[size_t((c2 << 8) | c1) * 256], 8, ch); c2 = c1; c1 = ch; }
    pm(t.dtype); pm(uint8_t(t.shape.size()));
    for (uint32_t d : t.shape) for (int k = 0; k < 4; k++) pm(uint8_t((d >> (8 * k)) & 0xFF));
    uint8_t e4 = (t.encoding == ENC_BF16F32_14) ? ENC_BF16F32 : t.encoding;
    pm(e4); if (e4 == ENC_BF16 || e4 == ENC_BF16F32) pm(t.kind);
    size_t N = t.numel(), bytes = t.data.size();
    if (e4 == ENC_INT4) { const int8_t* a = reinterpret_cast<const int8_t*>(t.data.data()); for (size_t k = 0; k < N; k++) enc.enc_tree(int4_m.data(), 4, uint32_t(a[k] + 7)); }
    else if (e4 == ENC_BF16 || e4 == ENC_BF16F32) {
      bool f32 = (e4 == ENC_BF16F32);
      for (size_t k = 0; k < N; k++) {
        uint32_t v = f32 ? (reinterpret_cast<const uint32_t*>(t.data.data())[k] >> 16) : reinterpret_cast<const uint16_t*>(t.data.data())[k];
        enc.enc_tree(&bf_hi[t.kind * 256], 8, v >> 8); enc.enc_tree(&bf_lo[(t.kind * 256 + (v >> 8)) * 256], 8, v & 0xFF);
      }
    } else if (e4 == ENC_PLANE4) { for (size_t k = 0; k < bytes; k++) enc.enc_tree(&plane_m[(k & 3) * 256], 8, t.data[k]); }
    else if (e4 == ENC_RAW) { for (size_t k = 0; k < bytes; k++) enc.enc_tree(raw_m.data(), 8, t.data[k]); }
  }
  enc.finish();
  FILE* f = std::fopen(path, "wb"); std::fwrite("FX2TFWC4", 1, 8, f);
  uint32_t nt = uint32_t(ts.size()); std::fwrite(&nt, 4, 1, f);
  std::fwrite(enc.out.data(), 1, enc.out.size(), f); std::fclose(f);
}

// ============================================================================
// HARDENED ZERO-LIBM MATH
// ============================================================================
static inline double det_exp_neg(double x) {
  if (x < -30.0) return 0.0;
  int ki = int(x * 1.4426950408889634 - 0.5);
  double r = x - double(ki) * 0.6931471805599453;
  double e = 1.0 + r * (1.0 + r * (0.5 + r * (1.0/6.0 + r * (1.0/24.0 + r * (1.0/120.0 + r * (1.0/720.0 + r * (1.0/5040.0)))))));
  uint64_t u = uint64_t(ki + 1023) << 52; double p2; std::memcpy(&p2, &u, 8);
  return e * p2;
}
static inline double det_ncdf(double x) {
  double a = x < 0.0 ? -x : x, t = 1.0 / (1.0 + 0.2316419 * a);
  double poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  double r = 0.39894228040143268 * det_exp_neg(-0.5 * a * a) * poly;
  return x < 0.0 ? r : 1.0 - r;
}
static double det_ninv(double p) {
  p = std::clamp(p, 1e-7, 1.0 - 1e-7);
  double x = (p - 0.5) * 3.0;
  for (int i = 0; i < 8; i++)
    x = std::clamp(x - (det_ncdf(x) - p) / (0.39894228040143268 * det_exp_neg(-0.5 * x * x) + 1e-15), -6.0, 6.0);
  return x;
}
static void chol_rank1_update(double* L, double* x, int D) {
  for (int k = 0; k < D; k++) {
    double lkk = L[k * D + k], xk = x[k], r = std::sqrt(lkk * lkk + xk * xk), c = r / lkk, s = xk / lkk, ic = 1.0 / c;
    L[k * D + k] = r;
    for (int i = k + 1; i < D; i++) { double nl = (L[i * D + k] + s * x[i]) * ic; L[i * D + k] = nl; x[i] = c * x[i] - s * nl; }
  }
}

static constexpr uint32_t kCdfTot = 16384;
static const double kLams[16] = {4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024};
static const double kDecays[4] = {0.93, 0.96, 0.985, 0.996};
static const double kPreWs[8] = {0.0, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00};

static void compute_copula(const double mcnt[8], double mtot, double edges[14], double reps[15], double mp[15]) {
  mp[7] = mcnt[0] / mtot;
  for (int k = 1; k <= 7; k++) mp[7 - k] = mp[7 + k] = 0.5 * mcnt[k] / mtot;
  double c = 0; for (int i = 0; i < 14; i++) c += mp[i], edges[i] = det_ninv(c);
  double c0 = 0;
  for (int i = 0; i < 15; i++) { double c1 = i < 14 ? c0 + mp[i] : 1.0; reps[i] = det_ninv(0.5 * (c0 + c1)); c0 = c1; }
}

// Make mixed 14-bit CDF: p_mix[s] = w_ch * p_chol[s] + (1 - w_ch) * mp[s]
static void make_mixed_cdf(double mu, double sig, const double edges[14], const double mp[15],
                           double w_ch, uint16_t cdf[16], double pch_out[15]) {
  double invs = 1.0 / std::max(sig, 0.10);
  double prev_c = 0.0, cum_mix = 0.0;
  uint32_t acc = 0;
  cdf[0] = 0;
  for (int i = 0; i < 14; i++) {
    double c = det_ncdf((edges[i] - mu) * invs);
    double pc = c - prev_c;
    pch_out[i] = pc;
    prev_c = c;
    cum_mix += w_ch * pc + (1.0 - w_ch) * mp[i];
    uint32_t t = uint32_t(cum_mix * double(kCdfTot - 15) + 0.5) + uint32_t(i + 1);
    t = std::clamp(t, acc + 1, kCdfTot - uint32_t(14 - i));
    cdf[i + 1] = uint16_t(t);
    acc = t;
  }
  pch_out[14] = 1.0 - prev_c;
  cdf[15] = kCdfTot;
}

struct Int4Hist { const int8_t* data; size_t R, C; std::string name; };

struct Int4Cfg {
  uint8_t mode0 = 0; // bit0=tr, bit1=nb3, bits2..3=decay, bits4..7=lam
  uint8_t pw_w_idx = 0;
  uint8_t pw_trans = 0;
  uint8_t pw_back = 0;
};

template <int ACTION>
double run_int4(int8_t* a, size_t R, size_t C, const Int4Cfg& cfg,
                const std::vector<Int4Hist>& hist, RangeEnc* enc, RangeDec* dec) {
  size_t N = R * C;
  if (cfg.mode0 == 0) {
    uint32_t cnt[8] = {1, 1, 1, 1, 1, 1, 1, 1}, tot = 8; double bits = 0.0;
    for (size_t i = 0; i < N; i++) {
      uint16_t cdf[9]; cdf[0] = 0; for (int k = 0; k < 8; k++) cdf[k + 1] = uint16_t(cdf[k] + cnt[k]);
      int m;
      if constexpr (ACTION == 2) { m = int(dec->dec_cdf(cdf, 8)); a[i] = int8_t((m && dec->dec_raw(1)) ? -m : m); }
      else {
        int v = a[i]; m = std::abs(v);
        if constexpr (ACTION == 0) { bits -= std::log2(double(cnt[m]) / double(tot)); if (m) bits += 1.0; }
        else { enc->enc_cdf(cdf[m], cnt[m], tot); if (m) enc->enc_raw(v < 0 ? 1u : 0u, 1); }
      }
      cnt[m]++; tot++;
      if (tot >= 16380) { tot = 0; for (int k = 0; k < 8; k++) tot += (cnt[k] = (cnt[k] + 1) >> 1); }
    }
    return bits;
  }

  bool trans = (cfg.mode0 & 1) != 0;
  int n_blocks = (cfg.mode0 & 2) ? 3 : 1;
  double decay = kDecays[(cfg.mode0 >> 2) & 3];
  double lam = kLams[(cfg.mode0 >> 4) & 15];

  size_t M = trans ? C : R, D = trans ? R : C, B = D / n_blocks;
  double mcnt[8] = {2, 2, 2, 2, 2, 2, 2, 2}, mtot = 16.0;
  double edges[14], reps[15], mp[15];
  compute_copula(mcnt, mtot, edges, reps, mp);

  std::vector<std::vector<double>> Ls(n_blocks, std::vector<double>(B * B, 0.0));
  for (int b = 0; b < n_blocks; b++) for (size_t i = 0; i < B; i++) Ls[b][i * B + i] = std::sqrt(lam);

  if (cfg.pw_w_idx > 0 && cfg.pw_back > 0 && cfg.pw_back <= hist.size()) {
    const auto& ph = hist[hist.size() - cfg.pw_back];
    bool pt = (cfg.pw_trans != 0);
    size_t pM = pt ? ph.C : ph.R, pD = pt ? ph.R : ph.C;
    if (pD == D) {
      double pmc[8] = {}, pmt = 0, pe[14], pr[15], pmp[15];
      for (size_t i = 0; i < ph.R * ph.C; i++) pmc[std::abs(ph.data[i])]++, pmt++;
      compute_copula(pmc, pmt, pe, pr, pmp);
      double sw = std::sqrt(kPreWs[cfg.pw_w_idx]);
      std::vector<double> pu(B);
      for (size_t i = 0; i < pM; i++) {
        for (int b = 0; b < n_blocks; b++) {
          for (size_t j = 0; j < B; j++) {
            size_t gj = b * B + j;
            pu[j] = pr[(pt ? ph.data[gj * ph.C + i] : ph.data[i * ph.C + gj]) + 7] * sw;
          }
          chol_rank1_update(Ls[b].data(), pu.data(), int(B));
        }
      }
    }
  }

  std::vector<double> err2_j(D, 8.0), cnt_j(D, 8.0), w_j(D, 0.5), u(B), z(B);
  double bits = 0.0;

  for (size_t i = 0; i < M; i++) {
    if (i > 0) compute_copula(mcnt, mtot, edges, reps, mp);
    for (int b = 0; b < n_blocks; b++) {
      double* L = Ls[b].data();
      for (size_t j = 0; j < B; j++) {
        size_t gj = b * B + j;
        double mu = 0.0;
        for (size_t k = 0; k < j; k++) mu += L[j * B + k] * z[k];
        double ljj = L[j * B + j];
        double sig = std::sqrt(err2_j[gj] / cnt_j[gj] + 0.035);
        uint16_t cdf[16]; double pch[15];
        make_mixed_cdf(mu, sig, edges, mp, w_j[gj], cdf, pch);

        int sym;
        if constexpr (ACTION == 2) {
          sym = int(dec->dec_cdf(cdf, 15));
          int8_t q = int8_t(sym - 7);
          if (trans) a[gj * C + i] = q; else a[i * C + gj] = q;
        } else {
          int q = trans ? a[gj * C + i] : a[i * C + gj];
          sym = q + 7;
          if constexpr (ACTION == 0) bits -= std::log2(double(cdf[sym + 1] - cdf[sym]) / double(kCdfTot));
          else enc->enc_cdf(cdf[sym], cdf[sym + 1] - cdf[sym], kCdfTot);
        }

        // Zero-libm Bayesian online model averaging update for w_j (Cholesky vs order-0)!
        double p1 = std::max(pch[sym], 1e-6), p0 = std::max(mp[sym], 1e-6);
        double wp = (w_j[gj] * p1) / (w_j[gj] * p1 + (1.0 - w_j[gj]) * p0);
        w_j[gj] = std::clamp(0.96 * wp + 0.02, 0.02, 0.995);

        double uj = reps[sym], err = uj - mu;
        u[j] = uj; z[j] = err / ljj;
        err2_j[gj] = err2_j[gj] * decay + err * err;
        cnt_j[gj] = cnt_j[gj] * decay + 1.0;
      }
      chol_rank1_update(L, u.data(), int(B));
    }
    for (size_t gj = 0; gj < D; gj++) {
      int q = trans ? a[gj * C + i] : a[i * C + gj];
      mcnt[std::abs(q)] += 1.0; mtot += 1.0;
    }
  }
  return bits;
}


static inline void upd_state_s(uint32_t* st, int bit, const uint16_t* dv) {
  uint32_t v = *st, pr = v & 65535, n = v >> 16;
  pr = uint32_t(int64_t(pr) + ((int64_t((bit ? 0 : 65535) - int(pr)) * dv[n]) >> 16));
  *st = pr | ((n < kV4Limit ? n + 1 : kV4Limit) << 16);
}
static uint32_t build_binom_cum_s(int m, uint32_t pr_u16, uint16_t* cum) {
  double p0 = std::clamp(double(pr_u16) / 65536.0, 1e-5, 1.0 - 1e-5), p1 = 1.0 - p0;
  int mu = std::clamp(int(m * p0 + 0.5), 0, m);
  double pmf[769]; pmf[mu] = 1.0; double sum = 1.0, rup = p0 / p1, rdn = p1 / p0;
  for (int k = mu + 1; k <= m; k++) { pmf[k] = pmf[k - 1] * double(m - k + 1) / double(k) * rup; sum += pmf[k]; }
  for (int k = mu - 1; k >= 0; k--) { pmf[k] = pmf[k + 1] * double(k + 1) / double(m - k) * rdn; sum += pmf[k]; }
  double scale = 60000.0 / sum; cum[0] = 0;
  for (int k = 0; k <= m; k++) { uint32_t f = std::max(1u, uint32_t(pmf[k] * scale)); cum[k + 1] = uint16_t(cum[k] + f); }
  return cum[m + 1];
}
static void upd_multi_s(uint32_t* st, int m0, int m, const uint16_t* dv) {
  int acc = 0;
  for (int i = 0; i < m; i++) { acc += m0; if (acc >= m) { acc -= m; upd_state_s(st, 0, dv); } else upd_state_s(st, 1, dv); }
}
static void enc_sorted_rec_s(RangeEnc& enc, uint32_t* i4p, const int8_t* w, int C, int col, uint32_t node, int bit_idx, int r0, int m) {
  if (m == 0) return;
  if (m == 1) {
    uint32_t sym = uint32_t(int(w[size_t(r0) * C + col]) + 7);
    for (int b = bit_idx; b >= 0; b--) { int bit = (sym >> b) & 1; enc.enc_bit(&i4p[node], bit); node = (node << 1) | bit; }
    for (int c = col + 1; c < C; c++) enc.enc_tree(i4p, 4, uint32_t(int(w[size_t(r0) * C + c]) + 7));
    return;
  }
  if (bit_idx < 0) { if (col + 1 < C) enc_sorted_rec_s(enc, i4p, w, C, col + 1, 1, 3, r0, m); return; }
  int m0 = 0;
  while (m0 < m && (((int(w[size_t(r0 + m0) * C + col]) + 7) >> bit_idx) & 1) == 0) m0++;
  uint16_t cum[770]; uint32_t tot = build_binom_cum_s(m, i4p[node] & 65535, cum);
  enc.enc_cdf(cum[m0], cum[m0 + 1] - cum[m0], tot);
  upd_multi_s(&i4p[node], m0, m, enc.dv);
  enc_sorted_rec_s(enc, i4p, w, C, col, node << 1, bit_idx - 1, r0, m0);
  enc_sorted_rec_s(enc, i4p, w, C, col, (node << 1) | 1, bit_idx - 1, r0 + m0, m - m0);
}
static void dec_sorted_rec_s(RangeDec& dec, uint32_t* i4p, int8_t* w, int C, int col, uint32_t node, int bit_idx, int r0, int m) {
  if (m == 0) return;
  if (m == 1) {
    for (int b = bit_idx; b >= 0; b--) node = (node << 1) | dec.dec_bit(&i4p[node]);
    w[size_t(r0) * C + col] = int8_t(int(node - 16) - 7);
    for (int c = col + 1; c < C; c++) w[size_t(r0) * C + c] = int8_t(int(dec.dec_tree(i4p, 4)) - 7);
    return;
  }
  if (bit_idx < 0) {
    int8_t val = int8_t(int(node - 16) - 7);
    for (int i = 0; i < m; i++) w[size_t(r0 + i) * C + col] = val;
    if (col + 1 < C) dec_sorted_rec_s(dec, i4p, w, C, col + 1, 1, 3, r0, m);
    return;
  }
  uint16_t cum[770]; build_binom_cum_s(m, i4p[node] & 65535, cum);
  int m0 = int(dec.dec_cdf(cum, m + 1));
  upd_multi_s(&i4p[node], m0, m, dec.dv);
  dec_sorted_rec_s(dec, i4p, w, C, col, node << 1, bit_idx - 1, r0, m0);
  dec_sorted_rec_s(dec, i4p, w, C, col, (node << 1) | 1, bit_idx - 1, r0 + m0, m - m0);
}
static std::vector<int> lex_sort_rows_s(const int8_t* w, int R, int C) {
  std::vector<int> perm(R); std::iota(perm.begin(), perm.end(), 0);
  std::sort(perm.begin(), perm.end(), [&](int a, int b) {
    const int8_t *ra = w + size_t(a) * C, *rb = w + size_t(b) * C;
    for (int c = 0; c < C; c++) if (ra[c] != rb[c]) return ra[c] < rb[c];
    return a < b;
  });
  return perm;
}
static void perm_rows_s(Tensor& t, int r_off, const std::vector<int>& perm) {
  int R = int(perm.size()); size_t rb = dtype_size(t.dtype);
  for (size_t d = 1; d < t.shape.size(); d++) rb *= t.shape[d];
  std::vector<uint8_t> tmp(size_t(R) * rb);
  for (int i = 0; i < R; i++) memcpy(tmp.data() + size_t(i) * rb, t.data.data() + size_t(r_off + perm[i]) * rb, rb);
  memcpy(t.data.data() + size_t(r_off) * rb, tmp.data(), tmp.size());
}
static void perm_cols_s(Tensor& t, int c_off, const std::vector<int>& perm) {
  int R = int(t.shape[0]), C = int(t.shape[1]), M = int(perm.size()); size_t esz = dtype_size(t.dtype);
  std::vector<uint8_t> tmp(size_t(M) * esz);
  for (int r = 0; r < R; r++) {
    uint8_t* row = t.data.data() + size_t(r) * C * esz;
    for (int i = 0; i < M; i++) memcpy(tmp.data() + size_t(i) * esz, row + size_t(c_off + perm[i]) * esz, esz);
    memcpy(row + size_t(c_off) * esz, tmp.data(), tmp.size());
  }
}

struct Models5 {
  std::vector<uint32_t> meta, name_m, raw_m, plane_m, bf_exp, bf_sign, bf_mh;
  uint8_t meta_prev = 0;
  Models5() : meta(65536, kV3Init), name_m(65536, kV3Init), raw_m(256, kV3Init),
              plane_m(1024, kV3Init), bf_exp(65536, kV3Init), bf_sign(256, kV3Init), bf_mh(65536 * 16, kV3Init) {}
};

// Extract suffix after blocks.<N>. for finding same-type tensors at L-1, L-4, L-8
std::string block_suffix(const std::string& nm, int& blk) {
  blk = -1;
  size_t p = nm.find("blocks.");
  if (p == std::string::npos) return nm;
  size_t d2 = nm.find('.', p + 7);
  if (d2 == std::string::npos) return nm;
  blk = std::atoi(nm.c_str() + p + 7);
  return nm.substr(d2 + 1);
}

void write_tfw5(const char* path, const std::vector<Tensor>& ts) {
  RangeEnc enc; Models5 m;
  auto pm = [&](uint8_t b) { enc.enc_tree(&m.meta[m.meta_prev * 256], 8, b); m.meta_prev = b; };
  auto pv = [&](uint32_t v) { while (v >= 128) { pm(uint8_t((v & 127) | 128)); v >>= 7; } pm(uint8_t(v)); };
  std::string hist_names; uint32_t lz_flag = kV3Init;
  std::vector<Int4Hist> i4hist;
  double b_meta = 0, b_int4 = 0, b_bf16 = 0, b_f32 = 0, b_other = 0;

  for (const auto& t : ts) {
    size_t pos0 = enc.out.size();
    pm(uint8_t(t.name.size()));
    for (size_t k = 0; k < t.name.size(); ) {
      size_t bl = 0, bd = 0, st = hist_names.size() > 16384 ? hist_names.size() - 16384 : 0;
      for (size_t h = st; h < hist_names.size(); h++) {
        size_t l = 0;
        while (k + l < t.name.size() && h + l < hist_names.size() && l < 255 && hist_names[h + l] == t.name[k + l]) l++;
        if (l > bl) { bl = l; bd = hist_names.size() - h; }
      }
      if (bl >= 4) { enc.enc_bit(&lz_flag, 1); pv(uint32_t(bd)); pm(uint8_t(bl)); hist_names.append(t.name, k, bl); k += bl; }
      else {
        enc.enc_bit(&lz_flag, 0);
        uint8_t c1 = hist_names.empty() ? 0 : uint8_t(hist_names.back()), ch = uint8_t(t.name[k]);
        enc.enc_tree(&m.name_m[c1 * 256], 8, ch); hist_names.push_back(char(ch)); k++;
      }
    }
    hist_names.push_back('\0');
    pm(t.dtype); pm(uint8_t(t.shape.size()));
    for (uint32_t d : t.shape) pv(d);

    uint8_t encoding = t.encoding;
    if (encoding == ENC_BF16F32) {
      bool low2 = true; const uint32_t* p = reinterpret_cast<const uint32_t*>(t.data.data());
      for (size_t k = 0; k < t.numel(); k++) if ((p[k] >> 16) & 3) { low2 = false; break; }
      if (low2) encoding = ENC_BF16F32_14;
    }
    pm(encoding);
    if (encoding == ENC_BF16 || encoding == ENC_BF16F32 || encoding == ENC_BF16F32_14) pm(t.kind);
    b_meta += double(enc.out.size() - pos0);

    size_t pos1 = enc.out.size(); size_t N = t.numel();
    if (encoding == ENC_INT4) {
      size_t R = t.shape[0], C = t.shape.size() > 1 ? t.shape[1] : 1;
      int8_t* a = const_cast<int8_t*>(reinterpret_cast<const int8_t*>(t.data.data()));
      Int4Cfg best_cfg;
      double best_b = run_int4<0>(a, R, C, best_cfg, i4hist, nullptr, nullptr);

      if (t.shape.size() == 2 && R >= 32 && C >= 32) {
        std::vector<int> trs = (R <= 205 && C <= 205) ? std::vector<int>{0, 1} : std::vector<int>{C > R ? 1 : 0};
        Int4Cfg s1_best; double s1_b = 1e30;
        for (int tr : trs) {
          size_t D = tr ? R : C, M = tr ? C : R;
          int def_dec = (M >= 512) ? 3 : 1;
          std::vector<int> nbs = {0};
          if (D == 192 && M == 192) nbs.push_back(2);
          for (int nb : nbs)
            for (int li = (M >= 512 ? 9 : 1); li < 16; li++) {
              Int4Cfg c; c.mode0 = uint8_t(tr | nb | (def_dec << 2) | (li << 4));
              double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
              if (b < s1_b) { s1_b = b; s1_best = c; }
            }
        }
        if (s1_b + 24.0 < best_b) { best_b = s1_b; best_cfg = s1_best; }

        // Refine decay on s1_best
        for (int di = 0; di < 4; di++) {
          Int4Cfg c = s1_best; c.mode0 = uint8_t((c.mode0 & ~12) | (di << 2));
          double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
          if (b + 24.0 < best_b) { best_b = b; best_cfg = c; }
        }

        // Prewarm sources: last 2 tensors, embedding (idx 0), PLUS same-type at L-1, L-4, L-8!
        Int4Cfg base_c = best_cfg.mode0 ? best_cfg : s1_best;
        bool tr = base_c.mode0 & 1; size_t D = tr ? R : C;
        int cur_blk = -1; std::string cur_suf = block_suffix(t.name, cur_blk);
        std::vector<size_t> srcs;
        auto add_src = [&](size_t back) {
          if (back >= 1 && back <= i4hist.size() && back <= 255 &&
              std::find(srcs.begin(), srcs.end(), back) == srcs.end()) srcs.push_back(back);
        };
        add_src(1); add_src(2); add_src(i4hist.size());
        if (cur_blk >= 0) {
          for (size_t idx = 0; idx < i4hist.size(); idx++) {
            int sb = -1; std::string ss = block_suffix(i4hist[idx].name, sb);
            if (ss == cur_suf && (sb == cur_blk - 1 || sb == cur_blk - 4 || sb == cur_blk - 8))
              add_src(i4hist.size() - idx);
          }
        }
        for (size_t back : srcs) {
          const auto& ph = i4hist[i4hist.size() - back];
          for (int pt = 0; pt <= 1; pt++) {
            if ((pt ? ph.R : ph.C) != D) continue;
            for (int wi = 1; wi <= 6; wi++) {
              Int4Cfg c = base_c; c.pw_w_idx = uint8_t(wi); c.pw_trans = uint8_t(pt); c.pw_back = uint8_t(back);
              double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
              if (b + 32.0 < best_b) { best_b = b; best_cfg = c; }
            }
          }
        }
        if (best_cfg.pw_w_idx > 0) {
          int li0 = (best_cfg.mode0 >> 4) & 15;
          for (int dli = -2; dli <= 2; dli++) {
            int li = li0 + dli; if (li < 0 || li > 15 || !dli) continue;
            Int4Cfg c = best_cfg; c.mode0 = uint8_t((c.mode0 & 15) | (li << 4));
            double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
            if (b < best_b) { best_b = b; best_cfg = c; }
          }
        }
      }

      pm(best_cfg.mode0);
      if (best_cfg.mode0 > 0) {
        pm(uint8_t(best_cfg.pw_w_idx | (best_cfg.pw_trans << 3)));
        if (best_cfg.pw_w_idx > 0) pm(best_cfg.pw_back);
      }
      run_int4<1>(a, R, C, best_cfg, i4hist, &enc, nullptr);
      i4hist.push_back({a, R, C, t.name});
      b_int4 += double(enc.out.size() - pos1);
    } else if (encoding == ENC_BF16 || encoding == ENC_BF16F32 || encoding == ENC_BF16F32_14) {
      bool is_f32 = (encoding != ENC_BF16), is_14 = (encoding == ENC_BF16F32_14);
      bool is_conv = (t.shape.size() == 2 && t.shape[1] == 4);
      int mhb = is_14 ? 1 : 4, mlb = is_14 ? 4 : 3;
      for (size_t i = 0; i < N; i++) {
        uint16_t v = is_f32 ? uint16_t(reinterpret_cast<const uint32_t*>(t.data.data())[i] >> 16) : reinterpret_cast<const uint16_t*>(t.data.data())[i];
        uint32_t s = v >> 15, e = (v >> 7) & 0xFF, mant = is_14 ? ((v & 0x7F) >> 2) : (v & 0x7F);
        uint32_t ctx = uint32_t(t.kind) * 4 + (is_conv ? uint32_t(i & 3) : 0u);
        enc.enc_tree(&m.bf_exp[ctx * 256], 8, e); enc.enc_bit(&m.bf_sign[ctx], int(s));
        enc.enc_tree(&m.bf_mh[(ctx * 256 + e) * 16], mhb, mant >> mlb); enc.enc_raw(mant & ((1u << mlb) - 1), mlb);
      }
      if (is_f32) b_f32 += double(enc.out.size() - pos1); else b_bf16 += double(enc.out.size() - pos1);
    } else if (encoding == ENC_PLANE4) {
      for (size_t k = 0; k < t.data.size(); k++) enc.enc_tree(&m.plane_m[(k & 3) * 256], 8, t.data[k]);
      b_other += double(enc.out.size() - pos1);
    } else if (encoding == ENC_RAW) {
      for (size_t k = 0; k < t.data.size(); k++) enc.enc_tree(m.raw_m.data(), 8, t.data[k]);
      b_other += double(enc.out.size() - pos1);
    }
  }
  enc.finish();
  FILE* f = std::fopen(path, "wb"); std::fwrite("FX2TFWC5", 1, 8, f);
  uint32_t nt = uint32_t(ts.size()); std::fwrite(&nt, 4, 1, f);
  std::fwrite(enc.out.data(), 1, enc.out.size(), f); std::fclose(f);
  std::printf("FX2TFWC5-v3: META=%.0f B, INT4=%.0f B, BF16=%.0f B, BF16F32=%.0f B, OTHER=%.0f B | TOTAL=%zu B\n",
              b_meta, b_int4, b_bf16, b_f32, b_other, enc.out.size() + 12);
}

static std::unordered_map<std::string, Int4Cfg> g_v3_cfgs;
std::vector<Tensor> read_tfw5(const char* path) {
  FILE* f = std::fopen(path, "rb"); if (!f) std::exit(1);
  std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(sz); if (std::fread(buf.data(), 1, sz, f) != sz) std::exit(1); std::fclose(f);
  uint32_t nt; std::memcpy(&nt, buf.data() + 8, 4);
  RangeDec dec(buf.data() + 12, sz - 12); Models5 m;
  auto gm = [&]() { return m.meta_prev = uint8_t(dec.dec_tree(&m.meta[m.meta_prev * 256], 8)); };
  auto gv = [&]() { uint32_t v = 0, sh = 0; for (;;) { uint8_t b = gm(); v |= uint32_t(b & 127) << sh; if (!(b & 128)) return v; sh += 7; } };
  std::vector<Tensor> ts(nt); std::string hist_names; uint32_t lz_flag = kV3Init;
  std::vector<Int4Hist> i4hist;
  for (auto& t : ts) {
    uint32_t nlen = gm(); t.name.reserve(nlen);
    while (t.name.size() < nlen) {
      if (dec.dec_bit(&lz_flag)) { uint32_t dist = gv(), len = gm(); size_t pos = hist_names.size() - dist; for (uint32_t k = 0; k < len; k++) { char ch = hist_names[pos + k]; t.name.push_back(ch); hist_names.push_back(ch); } }
      else { uint8_t c1 = hist_names.empty() ? 0 : uint8_t(hist_names.back()); char ch = char(dec.dec_tree(&m.name_m[c1 * 256], 8)); t.name.push_back(ch); hist_names.push_back(ch); }
    }
    hist_names.push_back('\0');
    t.dtype = gm(); uint32_t nd = gm(); t.shape.resize(nd);
    for (uint32_t d = 0; d < nd; d++) t.shape[d] = gv();
    t.encoding = gm(); t.kind = (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32 || t.encoding == ENC_BF16F32_14) ? (gm() & 63) : 0;
    size_t N = t.numel(), bytes = N * dtype_size(t.dtype);
    if (t.encoding != ENC_ROPE_SIN && t.encoding != ENC_ROPE_COS) t.data.resize(bytes);
    if (t.encoding == ENC_INT4) {
      size_t R = t.shape[0], C = nd > 1 ? t.shape[1] : 1; int8_t* a = reinterpret_cast<int8_t*>(t.data.data());
      Int4Cfg cfg; cfg.mode0 = gm();
      if (cfg.mode0 > 0) { uint8_t pw = gm(); cfg.pw_w_idx = pw & 7; cfg.pw_trans = (pw >> 3) & 1; if (cfg.pw_w_idx > 0) cfg.pw_back = gm(); }
      g_v3_cfgs[t.name] = cfg; run_int4<2>(a, R, C, cfg, i4hist, nullptr, &dec);
      i4hist.push_back({a, R, C, t.name});
    } else if (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32 || t.encoding == ENC_BF16F32_14) {
      bool is_f32 = (t.encoding != ENC_BF16), is_14 = (t.encoding == ENC_BF16F32_14), is_conv = (nd == 2 && t.shape[1] == 4);
      int mhb = is_14 ? 1 : 4, mlb = is_14 ? 4 : 3;
      for (size_t k = 0; k < N; k++) {
        uint32_t ctx = uint32_t(t.kind) * 4 + (is_conv ? uint32_t(k & 3) : 0u);
        uint32_t e = dec.dec_tree(&m.bf_exp[ctx * 256], 8), s = uint32_t(dec.dec_bit(&m.bf_sign[ctx]));
        uint32_t mh = dec.dec_tree(&m.bf_mh[(ctx * 256 + e) * 16], mhb);
        uint32_t mant = (mh << mlb) | dec.dec_raw(mlb); if (is_14) mant <<= 2;
        uint32_t v = (s << 15) | (e << 7) | mant;
        if (is_f32) reinterpret_cast<uint32_t*>(t.data.data())[k] = v << 16; else reinterpret_cast<uint16_t*>(t.data.data())[k] = uint16_t(v);
      }
    } else if (t.encoding == ENC_PLANE4) { for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.dec_tree(&m.plane_m[(k & 3) * 256], 8)); }
    else if (t.encoding == ENC_RAW) { for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.dec_tree(m.raw_m.data(), 8)); }
  }
  return ts;
}

}  // namespace


void apply_g23(std::vector<Tensor>& ts) {
  std::unordered_map<std::string, size_t> idx;
  for (size_t i = 0; i < ts.size(); i++) idx[ts[i].name] = i;
  for (int l = 0; l < 12; l++) {
    std::string b = "blocks." + std::to_string(l) + ".";
    { // G & 1: MLP 768
      auto& upq = ts[idx.at(b + "mlp.up.weight.q")];
      auto perm = lex_sort_rows_s(reinterpret_cast<const int8_t*>(upq.data.data()), 768, 192);
      perm_rows_s(upq, 0, perm);
      perm_rows_s(ts[idx.at(b + "mlp.up.weight.scale")], 0, perm);
      perm_cols_s(ts[idx.at(b + "mlp.down.weight.q")], 0, perm);
    }
    std::string a = b + "attention.";
    if (idx.count(a + "forget_gate_projection.up.weight.q")) {
      { // G & 2: fg_up 64
        auto& upq = ts[idx.at(a + "forget_gate_projection.up.weight.q")];
        auto perm = lex_sort_rows_s(reinterpret_cast<const int8_t*>(upq.data.data()), 64, 192);
        perm_rows_s(upq, 0, perm);
        perm_rows_s(ts[idx.at(a + "forget_gate_projection.up.weight.scale")], 0, perm);
        perm_cols_s(ts[idx.at(a + "forget_gate_projection.down.weight.q")], 0, perm);
      }
      { // G & 4: og_up 64
        auto& upq = ts[idx.at(a + "output_gate_projection.up.weight.q")];
        auto perm = lex_sort_rows_s(reinterpret_cast<const int8_t*>(upq.data.data()), 64, 192);
        perm_rows_s(upq, 0, perm);
        perm_rows_s(ts[idx.at(a + "output_gate_projection.up.weight.scale")], 0, perm);
        perm_cols_s(ts[idx.at(a + "output_gate_projection.down.weight.q")], 0, perm);
      }
    } else {
      // G & 16: Van V-heads 3x64
      auto& vpq = ts[idx.at(a + "value_projection.weight.q")];
      for (int h = 0; h < 3; h++) {
        auto perm = lex_sort_rows_s(reinterpret_cast<const int8_t*>(vpq.data.data()) + size_t(h) * 64 * 192, 64, 192);
        perm_rows_s(vpq, h * 64, perm);
        perm_rows_s(ts[idx.at(a + "value_projection.weight.scale")], h * 64, perm);
        perm_cols_s(ts[idx.at(a + "output_projection.weight.q")], h * 64, perm);
      }
    }
  }
}

void write_tfw5_v5(const char* path, const std::vector<Tensor>& ts) {
  auto spec = fx2::tfw6_spec(23);
  if (spec.size() != ts.size()) { fprintf(stderr, "spec mismatch %zu vs %zu\n", spec.size(), ts.size()); exit(2); }
  RangeEnc enc; Models5 m;
  auto pm = [&](uint8_t b) { enc.enc_tree(&m.meta[m.meta_prev * 256], 8, b); m.meta_prev = b; };
  std::vector<Int4Hist> i4hist;
  double b_int4 = 0, b_sorted = 0, b_bf16 = 0, b_f32 = 0, b_other = 0;
  int n_sorted_picked = 0;
  for (size_t ti = 0; ti < ts.size(); ti++) {
    const auto& t = ts[ti];
    const auto& sp = spec[ti];
    if (sp.name != t.name || sp.dtype != t.dtype || sp.shape != t.shape) {
      fprintf(stderr, "spec diff at %zu: %s vs %s\n", ti, sp.name.c_str(), t.name.c_str()); exit(3);
    }
    size_t N = t.numel(), pos1 = enc.out.size();
    uint8_t encoding = t.encoding;
    if (encoding == ENC_BF16F32) {
      bool is14 = true;
      for (size_t i = 0; i < N; i++) if (reinterpret_cast<const uint32_t*>(t.data.data())[i] & 0x3FFFFu) { is14 = false; break; }
      if (is14) encoding = ENC_BF16F32_14;
    }
    if (encoding == ENC_INT4) {
      size_t R = t.shape[0], C = t.shape.size() > 1 ? t.shape[1] : 1;
      int8_t* a = const_cast<int8_t*>(reinterpret_cast<const int8_t*>(t.data.data()));
      Int4Cfg best_cfg = g_v3_cfgs.count(t.name) ? g_v3_cfgs[t.name] : Int4Cfg{};
      double best_b = run_int4<0>(a, R, C, best_cfg, i4hist, nullptr, nullptr);
      // Also check order-0 fallback in case permutation changed Cholesky slightly
      { Int4Cfg c0; double b0 = run_int4<0>(a, R, C, c0, i4hist, nullptr, nullptr); if (b0 < best_b) { best_b = b0; best_cfg = c0; } }
      if (getenv("FULL_SEARCH") && R >= 32 && C >= 32) {
        std::vector<Int4Cfg> cands;
        for (int tr = 0; tr <= 1; tr++) {
          size_t D = tr ? R : C;
          if (D > 256) continue;
          int max_nb = (D % 3 == 0 && D == 192) ? 3 : 1;
          for (int nb : (max_nb == 3 ? std::vector<int>{1, 3} : std::vector<int>{1})) {
            for (int di = 0; di < 4; di++)
              for (int li : {2, 4, 6, 8, 10, 12, 14}) {
                Int4Cfg c; c.mode0 = uint8_t((tr & 1) | ((nb == 3 ? 1 : 0) << 1) | (di << 2) | (li << 4));
                double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
                if (b < best_b) { best_b = b; best_cfg = c; }
              }
          }
        }
        if (best_cfg.mode0 > 0) {
          int li0 = (best_cfg.mode0 >> 4) & 15;
          for (int dli = -2; dli <= 2; dli++) {
            int li = li0 + dli; if (li < 0 || li > 15 || !dli) continue;
            Int4Cfg c = best_cfg; c.mode0 = uint8_t((c.mode0 & 15) | (li << 4));
            double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
            if (b < best_b) { best_b = b; best_cfg = c; }
          }
          // Prewarm search
          bool tr = best_cfg.mode0 & 1; size_t D = tr ? R : C;
          for (int bk = 1; bk <= int(i4hist.size()) && bk <= 120; bk++) {
            const auto& ph = i4hist[i4hist.size() - bk];
            for (int pt = 0; pt <= 1; pt++) {
              size_t pD = pt ? ph.R : ph.C;
              if (pD != D) continue;
              for (int wi : {2, 4, 6}) {
                Int4Cfg c = best_cfg; c.pw_w_idx = wi; c.pw_trans = pt; c.pw_back = uint8_t(bk);
                double b = run_int4<0>(a, R, C, c, i4hist, nullptr, nullptr);
                if (b < best_b) { best_b = b; best_cfg = c; }
              }
            }
          }
        }
      }
      // If sp.enc == 7 (G=23 lex-sorted eligible), also measure ENC_INT4_SORTED!
      bool use_sorted = false;
      if (sp.enc == 7) {
        RangeEnc tmp_enc; uint32_t i4p[16]; for (int k = 0; k < 16; k++) i4p[k] = kV3Init;
        int br = int(R) / int(sp.nb);
        for (int b = 0; b < int(sp.nb); b++)
          enc_sorted_rec_s(tmp_enc, i4p, a + size_t(b) * br * C, int(C), 0, 1, 3, 0, br);
        tmp_enc.finish();
        double sorted_bits = double(tmp_enc.out.size()) * 8.0;
        if (sorted_bits < best_b) { use_sorted = true; }
      }
      if (sp.enc == 7) enc.enc_raw(use_sorted ? 1u : 0u, 1);
      if (use_sorted) {
        uint32_t i4p[16]; for (int k = 0; k < 16; k++) i4p[k] = kV3Init;
        int br = int(R) / int(sp.nb);
        for (int b = 0; b < int(sp.nb); b++)
          enc_sorted_rec_s(enc, i4p, a + size_t(b) * br * C, int(C), 0, 1, 3, 0, br);
        b_sorted += double(enc.out.size() - pos1);
        n_sorted_picked++;
      } else {
        pm(best_cfg.mode0);
        if (best_cfg.mode0 > 0) {
          pm(uint8_t(best_cfg.pw_w_idx | (best_cfg.pw_trans << 3)));
          if (best_cfg.pw_w_idx > 0) pm(best_cfg.pw_back);
        }
        run_int4<1>(a, R, C, best_cfg, i4hist, &enc, nullptr);
        b_int4 += double(enc.out.size() - pos1);
      }
      i4hist.push_back({a, R, C, t.name});
    } else if (encoding == ENC_BF16 || encoding == ENC_BF16F32 || encoding == ENC_BF16F32_14) {
      bool is_f32 = (encoding != ENC_BF16), is_14 = (encoding == ENC_BF16F32_14);
      bool is_conv = (t.shape.size() == 2 && t.shape[1] == 4);
      int mhb = is_14 ? 1 : 4, mlb = is_14 ? 4 : 3;
      for (size_t i = 0; i < N; i++) {
        uint16_t v = is_f32 ? uint16_t(reinterpret_cast<const uint32_t*>(t.data.data())[i] >> 16) : reinterpret_cast<const uint16_t*>(t.data.data())[i];
        uint32_t s = v >> 15, e = (v >> 7) & 0xFF, mant = is_14 ? ((v & 0x7F) >> 2) : (v & 0x7F);
        uint32_t ctx = uint32_t(sp.kind) * 4 + (is_conv ? uint32_t(i & 3) : 0u);
        enc.enc_tree(&m.bf_exp[ctx * 256], 8, e); enc.enc_bit(&m.bf_sign[ctx], int(s));
        enc.enc_tree(&m.bf_mh[(ctx * 256 + e) * 16], mhb, mant >> mlb); enc.enc_raw(mant & ((1u << mlb) - 1), mlb);
      }
      if (is_f32) b_f32 += double(enc.out.size() - pos1); else b_bf16 += double(enc.out.size() - pos1);
    } else if (encoding == ENC_PLANE4) {
      for (size_t k = 0; k < t.data.size(); k++) enc.enc_tree(&m.plane_m[(k & 3) * 256], 8, t.data[k]);
      b_other += double(enc.out.size() - pos1);
    } else if (encoding == ENC_RAW) {
      for (size_t k = 0; k < t.data.size(); k++) enc.enc_tree(m.raw_m.data(), 8, t.data[k]);
      b_other += double(enc.out.size() - pos1);
    }
  }
  enc.finish();
  FILE* f = std::fopen(path, "wb"); std::fwrite("FX2TFWC5", 1, 8, f);
  uint32_t magic_g = 0x80000000u | 23u; std::fwrite(&magic_g, 4, 1, f);
  std::fwrite(enc.out.data(), 1, enc.out.size(), f); std::fclose(f);
  std::printf("FX2TFWC5-v5 (G=23 + spec): SORTED(%d)=%.0f B, CHOL=%.0f B, BF16=%.0f B, BF16F32=%.0f B, OTHER=%.0f B | TOTAL=%zu B\n",
              n_sorted_picked, b_sorted, b_int4, b_bf16, b_f32, b_other, enc.out.size() + 12);
}

std::vector<Tensor> read_tfw5_v5(const char* path) {
  FILE* f = std::fopen(path, "rb"); if (!f) std::exit(1);
  std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(sz); if (std::fread(buf.data(), 1, sz, f) != sz) std::exit(1); std::fclose(f);
  uint32_t g; std::memcpy(&g, buf.data() + 8, 4);
  auto spec = fx2::tfw6_spec(g & 0x7FFFFFFFu);
  RangeDec dec(buf.data() + 12, sz - 12); Models5 m;
  auto gm = [&]() { return m.meta_prev = uint8_t(dec.dec_tree(&m.meta[m.meta_prev * 256], 8)); };
  std::vector<Tensor> ts(spec.size());
  std::vector<Int4Hist> i4hist;
  for (size_t ti = 0; ti < spec.size(); ti++) {
    const auto& sp = spec[ti]; auto& t = ts[ti];
    t.name = sp.name; t.dtype = sp.dtype; t.shape = sp.shape; t.kind = sp.kind;
    t.encoding = (sp.enc == 7) ? ENC_INT4 : (sp.enc == 6 ? ENC_BF16F32_14 : sp.enc);
    size_t N = t.numel(), bytes = N * dtype_size(t.dtype);
    if (t.encoding != ENC_ROPE_SIN && t.encoding != ENC_ROPE_COS) t.data.resize(bytes);
    if (t.encoding == ENC_INT4) {
      size_t R = t.shape[0], C = t.shape.size() > 1 ? t.shape[1] : 1;
      int8_t* a = reinterpret_cast<int8_t*>(t.data.data());
      bool is_sorted = (sp.enc == 7) && (dec.dec_raw(1) != 0);
      if (is_sorted) {
        uint32_t i4p[16]; for (int k = 0; k < 16; k++) i4p[k] = kV3Init;
        int br = int(R) / int(sp.nb);
        for (int b = 0; b < int(sp.nb); b++)
          dec_sorted_rec_s(dec, i4p, a + size_t(b) * br * C, int(C), 0, 1, 3, 0, br);
      } else {
        Int4Cfg cfg; cfg.mode0 = gm();
        if (cfg.mode0 > 0) { uint8_t pw = gm(); cfg.pw_w_idx = pw & 7; cfg.pw_trans = (pw >> 3) & 1; if (cfg.pw_w_idx > 0) cfg.pw_back = gm(); }
        run_int4<2>(a, R, C, cfg, i4hist, nullptr, &dec);
      }
      i4hist.push_back({a, R, C, t.name});
    } else if (t.encoding == ENC_BF16 || t.encoding == ENC_BF16F32 || t.encoding == ENC_BF16F32_14) {
      bool is_f32 = (t.encoding != ENC_BF16), is_14 = (t.encoding == ENC_BF16F32_14), is_conv = (t.shape.size() == 2 && t.shape[1] == 4);
      int mhb = is_14 ? 1 : 4, mlb = is_14 ? 4 : 3;
      for (size_t k = 0; k < N; k++) {
        uint32_t ctx = uint32_t(t.kind) * 4 + (is_conv ? uint32_t(k & 3) : 0u);
        uint32_t e = dec.dec_tree(&m.bf_exp[ctx * 256], 8), s = uint32_t(dec.dec_bit(&m.bf_sign[ctx]));
        uint32_t mh = dec.dec_tree(&m.bf_mh[(ctx * 256 + e) * 16], mhb);
        uint32_t mant = (mh << mlb) | dec.dec_raw(mlb); if (is_14) mant <<= 2;
        uint32_t v = (s << 15) | (e << 7) | mant;
        if (is_f32) reinterpret_cast<uint32_t*>(t.data.data())[k] = v << 16; else reinterpret_cast<uint16_t*>(t.data.data())[k] = uint16_t(v);
      }
    } else if (t.encoding == ENC_PLANE4) { for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.dec_tree(&m.plane_m[(k & 3) * 256], 8)); }
    else if (t.encoding == ENC_RAW) { for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.dec_tree(m.raw_m.data(), 8)); }
  }
  return ts;
}

int main(int argc, char** argv) {
  if (argc < 4) return 1;
  std::string cmd = argv[1];
  if (cmd == "v5") {
    auto orig = read_tfw5(argv[2]);
    apply_g23(orig);
    write_tfw5_v5(argv[3], orig);
    auto rt = read_tfw5_v5(argv[3]);
    if (rt.size() != orig.size()) { fprintf(stderr, "RT size mismatch\n"); return 2; }
    for (size_t i = 0; i < orig.size(); i++) {
      if (rt[i].name != orig[i].name || rt[i].shape != orig[i].shape || rt[i].data != orig[i].data) {
        fprintf(stderr, "RT mismatch at %zu (%s)\n", i, orig[i].name.c_str()); return 3;
      }
    }
    printf("round trip ok: %zu/%zu tensors identical\n", rt.size(), orig.size());
    return 0;
  } else if (cmd == "roundtrip") {
    auto orig = read_tfw4(argv[2]);
    auto t1 = std::chrono::steady_clock::now();
    write_tfw5(argv[3], orig);
    auto t2 = std::chrono::steady_clock::now();
    auto dec = read_tfw5(argv[3]);
    auto t3 = std::chrono::steady_clock::now();
    write_tfw4(argv[4], dec);
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    FILE* f4 = std::fopen(argv[2], "rb"); std::fseek(f4, 0, SEEK_END); size_t sz4 = std::ftell(f4); std::fclose(f4);
    FILE* f5 = std::fopen(argv[3], "rb"); std::fseek(f5, 0, SEEK_END); size_t sz5 = std::ftell(f5); std::fclose(f5);
    std::printf("Original: %zu B | New v3: %zu B | SAVED: %+zd B (%.2f KB) | enc=%.1f ms, dec=%.1f ms\n",
                sz4, sz5, ptrdiff_t(sz4) - ptrdiff_t(sz5), double(ptrdiff_t(sz4) - ptrdiff_t(sz5)) / 1024.0,
                ms(t1, t2), ms(t2, t3));
    return 0;
  } else if (cmd == "decode") {
    auto t0 = std::chrono::steady_clock::now();
    auto dec = read_tfw5(argv[2]);
    auto t1 = std::chrono::steady_clock::now();
    write_tfw4(argv[3], dec);
    std::printf("decode_v3 = %.1f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    return 0;
  }
  return 1;
}
