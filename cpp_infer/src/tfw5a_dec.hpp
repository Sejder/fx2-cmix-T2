// tfw5a_dec.hpp: FX2TFWC5 (v3) weight decoder. Minimal, libm-free and deterministic
// Zero libm transcendentals: only +, -, *, /, and IEEE-exact std::sqrt (sqrtsd).
// Compile with: -Os -ffp-contract=off -fno-math-errno -fno-exceptions -fno-rtti
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace tfw5 {

struct Tensor {
  std::string name;
  uint8_t dtype, encoding, kind;
  std::vector<uint32_t> shape;
  std::vector<uint8_t> data;
};

struct Dec {
  const uint8_t *p, *e;
  uint32_t range = ~0u, code = 0;
  uint16_t dv[512];
  Dec(const uint8_t* d, size_t n) : p(d + 1), e(d + n) {
    for (uint32_t i = 0; i < 512; i++) dv[i] = uint16_t(131072 / (2 * i + 3));
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < e ? *p++ : 0; }
  void norm() { while (range < (1u << 24)) code = (code << 8) | byte(), range <<= 8; }
  __attribute__((noinline)) void upd_state(uint32_t* st, int b) {
    uint32_t v = *st, pr = v & 65535, n = v >> 16;
    pr = uint32_t(int64_t(pr) + ((int64_t((b ? 0 : 65535) - int(pr)) * dv[n]) >> 16));
    *st = pr | ((n < 511 ? n + 1 : 511) << 16);
  }
  __attribute__((noinline)) int bit(uint32_t* st) {
    uint32_t v = *st, pr = v & 65535, q = std::clamp(pr >> 4, 1u, 4095u);
    uint32_t bnd = (range >> 12) * q;
    int b = (code >= bnd);
    if (!b) range = bnd; else code -= bnd, range -= bnd;
    upd_state(st, b);
    norm();
    return b;
  }
  __attribute__((noinline)) uint32_t raw(int nb) {
    uint32_t v = 0;
    while (nb--) { range >>= 1; v <<= 1; if (code >= range) code -= range, v |= 1; norm(); }
    return v;
  }
  __attribute__((noinline)) uint32_t tree(uint32_t* pr, int nb) {
    uint32_t u = 1;
    for (int k = 0; k < nb; k++) u = (u << 1) | bit(&pr[u]);
    return u - (1u << nb);
  }
  __attribute__((noinline)) uint32_t cdf(const uint16_t* c, int n) {
    uint32_t tot = c[n], r = range / tot, t = std::min(code / r, tot - 1);
    int s = 0; while (c[s + 1] <= t) s++;
    code -= r * c[s]; range = r * (c[s + 1] - c[s]); norm();
    return uint32_t(s);
  }
};

static __attribute__((noinline)) double dexpn(double x) {
  if (x < -30.0) return 0.0;
  int ki = int(x * 1.4426950408889634 - 0.5);
  double r = x - double(ki) * 0.6931471805599453;
  double e = 1.0 + r * (1.0 + r * (0.5 + r * (1.0/6.0 + r * (1.0/24.0 + r * (1.0/120.0 + r * (1.0/720.0 + r * (1.0/5040.0)))))));
  uint64_t u = uint64_t(ki + 1023) << 52;
  double p2; std::memcpy(&p2, &u, 8);
  return e * p2;
}
static __attribute__((noinline)) double ncdf(double x) {
  double a = x < 0.0 ? -x : x, t = 1.0 / (1.0 + 0.2316419 * a);
  double poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  double r = 0.39894228040143268 * dexpn(-0.5 * a * a) * poly;
  return x < 0.0 ? r : 1.0 - r;
}
static __attribute__((noinline)) double ninv(double p) {
  p = std::clamp(p, 1e-7, 1.0 - 1e-7);
  double x = (p - 0.5) * 3.0;
  for (int i = 0; i < 8; i++)
    x = std::clamp(x - (ncdf(x) - p) / (0.39894228040143268 * dexpn(-0.5 * x * x) + 1e-15), -6.0, 6.0);
  return x;
}
static __attribute__((noinline)) void copula(const double mc[8], double mt, double ed[14], double rp[15], double mp[15]) {
  mp[7] = mc[0] / mt;
  for (int k = 1; k <= 7; k++) mp[7 - k] = mp[7 + k] = 0.5 * mc[k] / mt;
  double c = 0; for (int i = 0; i < 14; i++) c += mp[i], ed[i] = ninv(c);
  c = 0; for (int i = 0; i < 15; i++) { double c1 = i < 14 ? c + mp[i] : 1.0; rp[i] = ninv(0.5 * (c + c1)); c = c1; }
}
static __attribute__((noinline)) void r1upd(double* L, double* x, int D) {
  for (int k = 0; k < D; k++) {
    double l = L[k * D + k], xk = x[k], r = std::sqrt(l * l + xk * xk), c = r / l, s = xk / l, ic = 1.0 / c;
    L[k * D + k] = r;
    for (int i = k + 1; i < D; i++) {
      double nl = (L[i * D + k] + s * x[i]) * ic;
      L[i * D + k] = nl; x[i] = c * x[i] - s * nl;
    }
  }
}
static __attribute__((noinline)) void dec_sorted_rec(Dec& dec, uint32_t* i4p, int8_t* w, int C, int col, uint32_t node, int bit_idx, int r0, int m) {
  if (!m) return;
  if (m == 1) {
    for (int b = bit_idx; b >= 0; b--) node = (node << 1) | dec.bit(&i4p[node]);
    w[size_t(r0) * C + col] = int8_t(int(node - 16) - 7);
    for (int c = col + 1; c < C; c++) w[size_t(r0) * C + c] = int8_t(int(dec.tree(i4p, 4)) - 7);
    return;
  }
  if (bit_idx < 0) {
    int8_t val = int8_t(int(node - 16) - 7);
    for (int i = 0; i < m; i++) w[size_t(r0 + i) * C + col] = val;
    if (col + 1 < C) dec_sorted_rec(dec, i4p, w, C, col + 1, 1, 3, r0, m);
    return;
  }
  double p0 = std::clamp(double(i4p[node] & 65535) / 65536.0, 1e-5, 1.0 - 1e-5), p1 = 1.0 - p0;
  int mu = std::clamp(int(m * p0 + 0.5), 0, m);
  double pmf[769]; pmf[mu] = 1.0; double sum = 1.0, rup = p0 / p1, rdn = p1 / p0;
  for (int k = mu + 1; k <= m; k++) pmf[k] = pmf[k - 1] * double(m - k + 1) / double(k) * rup, sum += pmf[k];
  for (int k = mu - 1; k >= 0; k--) pmf[k] = pmf[k + 1] * double(k + 1) / double(m - k) * rdn, sum += pmf[k];
  double scale = 60000.0 / sum; uint16_t cum[770]; cum[0] = 0;
  for (int k = 0; k <= m; k++) cum[k + 1] = uint16_t(cum[k] + std::max(1u, uint32_t(pmf[k] * scale)));
  int m0 = int(dec.cdf(cum, m + 1));
  for (int i = 0, acc = 0; i < m; i++) {
    acc += m0;
    if (acc >= m) acc -= m, dec.upd_state(&i4p[node], 0);
    else dec.upd_state(&i4p[node], 1);
  }
  dec_sorted_rec(dec, i4p, w, C, col, node << 1, bit_idx - 1, r0, m0);
  dec_sorted_rec(dec, i4p, w, C, col, (node << 1) | 1, bit_idx - 1, r0 + m0, m - m0);
}

inline std::vector<Tensor> decode(const uint8_t* buf, size_t sz) {
  uint32_t nt; std::memcpy(&nt, buf + 8, 4);
  bool use_spec = (nt & 0x80000000u) != 0;
  std::vector<fx2::Tfw6Spec> spec;
  if (use_spec) spec = fx2::tfw6_spec(nt & 0x7FFFFFFFu), nt = uint32_t(spec.size());
  Dec dec(buf + 12, sz - 12);
  std::vector<uint32_t> m(65536 + 65536 + 256 + 1024 + 65536 + 256 + 65536 * 16, 32768);
  uint32_t *meta = m.data(), *nm = meta + 65536, *raw_m = nm + 65536, *pl = raw_m + 256,
           *be = pl + 1024, *bs = be + 65536, *bm = bs + 256;
  uint8_t mp_s = 0;
  auto gm = [&]() { return mp_s = uint8_t(dec.tree(&meta[mp_s * 256], 8)); };
#ifndef FX2_TFW5_ONLY
  uint32_t lzf = 32768;
  auto gv = [&]() { uint32_t v = 0, s = 0; for (;;) { uint8_t b = gm(); v |= uint32_t(b & 127) << s; if (!(b & 128)) return v; s += 7; } };
  std::string hist;
#endif
  static const uint16_t kL[16] = {4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024};
  static const double kD[4] = {0.93, 0.96, 0.985, 0.996};
  static const double kW[8] = {0, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00};

  struct H { const int8_t* d; size_t R, C; };
  H i4h[256]; size_t ni4 = 0;
  std::vector<Tensor> ts(nt);
  std::vector<double> ws;
  for (size_t ti = 0; ti < nt; ti++) {
    auto& t = ts[ti];
    uint8_t nb_sorted = 0;
    size_t N = 1;
    uint32_t nd = 0;
    if (use_spec) {
      const auto& sp = spec[ti];
      t.name = sp.name; t.dtype = sp.dtype; t.shape = sp.shape; t.kind = sp.kind;
      nd = uint32_t(t.shape.size());
      for (uint32_t d : t.shape) N *= d;
      if (sp.enc == 7) { t.encoding = 1; nb_sorted = sp.nb; }
      else t.encoding = (sp.enc == 6) ? 7 : sp.enc;
    } else {
#ifndef FX2_TFW5_ONLY
      uint32_t nl = gm(); t.name.reserve(nl);
      while (t.name.size() < nl) {
        if (dec.bit(&lzf)) {
          uint32_t d = gv(), l = gm(); size_t pos = hist.size() - d;
          for (uint32_t k = 0; k < l; k++) { char c = hist[pos + k]; t.name.push_back(c); hist.push_back(c); }
        } else {
          uint8_t c1 = hist.empty() ? 0 : uint8_t(hist.back());
          char c = char(dec.tree(&nm[c1 * 256], 8)); t.name.push_back(c); hist.push_back(c);
        }
      }
      hist.push_back('\0');
      t.dtype = gm(); nd = gm(); t.shape.resize(nd);
      for (uint32_t d = 0; d < nd; d++) N *= (t.shape[d] = gv());
      t.encoding = gm(); t.kind = (t.encoding == 2 || t.encoding >= 6) ? (gm() & 63) : 0;
#endif
    }
    size_t bytes = N * (t.dtype == 0 ? 1 : t.dtype == 1 ? 2 : 4);
    if (t.encoding != 4 && t.encoding != 5) t.data.resize(bytes);
    if (t.encoding == 1) {
      size_t R = t.shape[0], C = nd > 1 ? t.shape[1] : 1;
      int8_t* a = reinterpret_cast<int8_t*>(t.data.data());
      if (nb_sorted && dec.raw(1)) {
        uint32_t i4p[16]; for (int k = 0; k < 16; k++) i4p[k] = 32768;
        int br = int(R) / int(nb_sorted);
        for (int b = 0; b < int(nb_sorted); b++)
          dec_sorted_rec(dec, i4p, a + size_t(b) * br * C, int(C), 0, 1, 3, 0, br);
      } else {
      uint8_t md = gm();
      if (!md) {
        uint32_t cnt[8] = {1, 1, 1, 1, 1, 1, 1, 1}, tot = 8;
        for (size_t i = 0; i < N; i++) {
          uint16_t c[9]; c[0] = 0; for (int k = 0; k < 8; k++) c[k + 1] = uint16_t(c[k] + cnt[k]);
          int m0 = int(dec.cdf(c, 8));
          a[i] = int8_t((m0 && dec.raw(1)) ? -m0 : m0);
          if (++cnt[m0], ++tot >= 16380) { tot = 0; for (int k = 0; k < 8; k++) tot += (cnt[k] = (cnt[k] + 1) >> 1); }
        }
      } else {
        uint8_t pwb = gm(), pwi = pwb & 7, pwt = (pwb >> 3) & 1, pwbk = pwi ? gm() : 0;
        bool tr = md & 1; int nb = (md & 2) ? 3 : 1;
        double deca = kD[(md >> 2) & 3], sl = std::sqrt(double(kL[(md >> 4) & 15]));
        size_t M = tr ? C : R, D = tr ? R : C, B = D / nb, BB = B * B;
        double mc[8] = {2, 2, 2, 2, 2, 2, 2, 2}, mt = 16, ed[14], rp[15], mp[15];
        copula(mc, mt, ed, rp, mp);
        ws.assign(nb * BB + 3 * D + 2 * B, 0.0);
        double *Ls = ws.data(), *e2 = Ls + nb * BB, *cj = e2 + D, *wj = cj + D, *u = wj + D, *z = u + B;
        for (int b = 0; b < nb; b++) for (size_t i = 0; i < B; i++) Ls[b * BB + i * B + i] = sl;
        for (size_t i = 0; i < D; i++) e2[i] = cj[i] = 8.0, wj[i] = 0.5;
        if (pwi && pwbk && pwbk <= ni4) {
          const H& ph = i4h[ni4 - pwbk];
          size_t pM = pwt ? ph.C : ph.R, pD = pwt ? ph.R : ph.C;
          if (pD == D) {
            double pmc[8] = {}, pmt = 0, pe[14], pr[15], pmp[15], sw = std::sqrt(kW[pwi]);
            for (size_t i = 0; i < ph.R * ph.C; i++) pmc[std::abs(ph.d[i])]++, pmt++;
            copula(pmc, pmt, pe, pr, pmp);
            for (size_t i = 0; i < pM; i++) for (int b = 0; b < nb; b++) {
              for (size_t j = 0; j < B; j++) {
                size_t gj = b * B + j;
                u[j] = pr[(pwt ? ph.d[gj * ph.C + i] : ph.d[i * ph.C + gj]) + 7] * sw;
              }
              r1upd(Ls + b * BB, u, int(B));
            }
          }
        }
        for (size_t i = 0; i < M; i++) {
          if (i) copula(mc, mt, ed, rp, mp);
          for (int b = 0; b < nb; b++) {
            double* L = Ls + b * BB;
            for (size_t j = 0; j < B; j++) {
              size_t gj = b * B + j; double mu = 0;
              for (size_t k = 0; k < j; k++) mu += L[j * B + k] * z[k];
              double invs = 1.0 / std::max(std::sqrt(e2[gj] / cj[gj] + 0.035), 0.10);
              double prev_c = 0.0, cum_mix = 0.0, pch[15], w_ch = wj[gj];
              uint16_t c[16]; uint32_t acc = 0; c[0] = 0;
              for (int k = 0; k < 14; k++) {
                double ck = ncdf((ed[k] - mu) * invs);
                pch[k] = ck - prev_c; prev_c = ck;
                cum_mix += w_ch * pch[k] + (1.0 - w_ch) * mp[k];
                uint32_t t0 = uint32_t(cum_mix * 16369.0 + 0.5) + uint32_t(k + 1);
                c[k + 1] = uint16_t(acc = std::clamp(t0, acc + 1, 16384u - uint32_t(14 - k)));
              }
              pch[14] = 1.0 - prev_c; c[15] = 16384;
              int s = int(dec.cdf(c, 15));
              (tr ? a[gj * C + i] : a[i * C + gj]) = int8_t(s - 7);
              double p1 = std::max(pch[s], 1e-6), p0 = std::max(mp[s], 1e-6);
              double wp = (w_ch * p1) / (w_ch * p1 + (1.0 - w_ch) * p0);
              wj[gj] = std::clamp(0.96 * wp + 0.02, 0.02, 0.995);
              double uj = rp[s], er = uj - mu;
              u[j] = uj; z[j] = er / L[j * B + j];
              e2[gj] = e2[gj] * deca + er * er; cj[gj] = cj[gj] * deca + 1.0;
            }
            r1upd(L, u, int(B));
          }
          for (size_t gj = 0; gj < D; gj++) mc[std::abs(tr ? a[gj * C + i] : a[i * C + gj])]++, mt++;
        }
      }
      }
      if (ni4 < 256) i4h[ni4++] = {a, R, C};
    } else if (t.encoding == 2 || t.encoding >= 6) {
      bool f32 = t.encoding != 2, is14 = t.encoding == 7, cv = (nd == 2 && t.shape[1] == 4);
      int mhb = is14 ? 1 : 4, mlb = is14 ? 4 : 3;
      for (size_t k = 0; k < N; k++) {
        uint32_t cx = t.kind * 4 + (cv ? (k & 3) : 0);
        uint32_t e = dec.tree(&be[cx * 256], 8), s = uint32_t(dec.bit(&bs[cx]));
        uint32_t mh = dec.tree(&bm[(cx * 256 + e) * 16], mhb);
        uint32_t v = (s << 15) | (e << 7) | (((mh << mlb) | dec.raw(mlb)) << (is14 ? 2 : 0));
        if (f32) reinterpret_cast<uint32_t*>(t.data.data())[k] = v << 16;
        else reinterpret_cast<uint16_t*>(t.data.data())[k] = uint16_t(v);
      }
    } else if (t.encoding == 3) {
      for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.tree(&pl[(k & 3) * 256], 8));
    } else if (t.encoding == 0) {
      for (size_t k = 0; k < bytes; k++) t.data[k] = uint8_t(dec.tree(raw_m, 8));
    }
  }
  return ts;
}

}  // namespace tfw5
