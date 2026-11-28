// Text-conditioned dictionary decoder (dict_v3_dec: decode-only, zero unordered_map),
// built with -Os + minsize and placed in .tailcode under CMIX_TAILSPLIT.
#include "dict_graph.h"
#include "../tail.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#ifdef CMIX_TAILSPLIT
#pragma clang attribute push(__attribute__((section(".tailcode"))), apply_to = function)
#endif

namespace dc3_dec {

struct Entry { uint64_t h; uint32_t off, len, cnt, lcnt; };
struct VWord { uint32_t off, len, cnt, lcnt; uint8_t rb, lbin, lenbin; };
static const char* g_arena = nullptr;
static int qcmp_lex(const void* pa, const void* pb) {
  const VWord *a = (const VWord*)pa, *b = (const VWord*)pb;
  uint32_t m = a->len < b->len ? a->len : b->len;
  int r = std::memcmp(g_arena + a->off, g_arena + b->off, m);
  return r ? r : (a->len < b->len ? -1 : a->len > b->len ? 1 : 0);
}
static int qcmp_freq(const void* pa, const void* pb) {
  const VWord *a = (const VWord*)pa, *b = (const VWord*)pb;
  uint64_t ka = uint64_t(a->cnt) + uint64_t(a->lcnt) * 2;
  uint64_t kb = uint64_t(b->cnt) + uint64_t(b->lcnt) * 2;
  return ka != kb ? (ka > kb ? -1 : 1) : qcmp_lex(pa, pb);
}

struct Coder {
  const uint8_t *p, *e;
  uint32_t x1 = 0, x2 = ~0u, x = 0;
  Coder(const std::vector<uint8_t>& b) : p(b.data()), e(b.data() + b.size()) {
    for (int i = 0; i < 4; ++i) x = (x << 8) | in();
  }
  uint8_t in() { return p < e ? *p++ : 0; }
  __attribute__((noinline)) int bit(uint32_t p22) {
    if (p22 < 1) p22 = 1;
    if (p22 > (1u << 22) - 1) p22 = (1u << 22) - 1;
    uint32_t xm = x1 + uint32_t((uint64_t(x2 - x1) * p22) >> 22);
    int b = (x <= xm);
    if (b) x2 = xm; else x1 = xm + 1;
    while (((x1 ^ x2) & 0xff000000u) == 0) { x = (x << 8) | in(); x1 <<= 8; x2 = (x2 << 8) | 255; }
    return b;
  }
};

struct Bit {
  uint16_t n0 = 0, n1 = 0;
  __attribute__((noinline)) int dec(Coder& c) {
    int b = c.bit(uint32_t((((uint64_t)n1 * 4 + 1) << 22) / ((uint64_t)(n0 + n1) * 4 + 2)));
    if (b) n1++; else n0++;
    if (n0 + n1 > 1000) n0 = (n0 + 1) >> 1, n1 = (n1 + 1) >> 1;
    return b;
  }
};

static __attribute__((noinline)) int dec_tree(Coder& c, Bit* t, int nb) {
  int u = 1;
  for (int i = 0; i < nb; ++i) u = u * 2 + t[u].dec(c);
  return u - (1 << nb);
}

static __attribute__((noinline)) int dec_weighted(Coder& c, const uint32_t* w, int m) {
  if (m <= 1) return 0;
  std::vector<uint64_t> ps(m + 1, 0);
  for (int i = 0; i < m; i++) ps[i + 1] = ps[i] + w[i];
  int lo = 0, hi = m;
  while (hi - lo > 1) {
    int mid = (lo + hi) >> 1;
    uint64_t wl = ps[mid] - ps[lo], wh = ps[hi] - ps[mid];
    if (c.bit(uint32_t((wh << 22) / (wl + wh)))) lo = mid; else hi = mid;
  }
  return lo;
}

static inline int ilog2(uint32_t v) { int b = -1; while (v) ++b, v >>= 1; return b; }

static inline int lcp(const char* a, uint32_t la, const char* b, uint32_t lb) {
  uint32_t n = la < lb ? la : lb, i = 0;
  while (i < n && a[i] == b[i]) i++;
  return int(i);
}

}  // namespace dc3_dec

__attribute__((noinline))
void DictDecodeFromText(const char* text, size_t n, std::vector<uint8_t>& code, std::string& out) {
  using namespace dc3_dec;
  const uint32_t MASK = (1u << 22) - 1;
  std::vector<Entry> tab(MASK + 1, {0, 0, 0, 0, 0});
  std::vector<char> arena;
  arena.reserve(16 << 20);
  char wb[256]; uint32_t wl = 0; bool low = true;
  auto add = [&]() {
    uint64_t h = 14695981039346656037ull;
    for (uint32_t i = 0; i < wl; i++) h = (h ^ uint8_t(wb[i])) * 1099511628211ull;
    if (!h) h = 1;
    for (uint32_t idx = uint32_t(h) & MASK;; idx = (idx + 1) & MASK) {
      Entry& e = tab[idx];
      if (!e.h) {
        e = {h, uint32_t(arena.size()), wl, 1, low ? 1u : 0u};
        arena.insert(arena.end(), wb, wb + wl);
        return;
      }
      if (e.h == h && e.len == wl && std::memcmp(arena.data() + e.off, wb, wl) == 0) {
        e.cnt++; if (low) e.lcnt++; return;
      }
    }
  };
  for (size_t i = 0; i <= n; i++) {
    unsigned char ch = i < n ? (unsigned char)text[i] : 0;
    if (ch >= 'a' && ch <= 'z') { if (wl < 255) wb[wl++] = char(ch); }
    else if (ch >= 'A' && ch <= 'Z') { low = false; if (wl < 255) wb[wl++] = char(ch + 32); }
    else if (wl) { add(); wl = 0; low = true; }
  }

  std::vector<VWord> V;
  for (uint32_t i = 0; i <= MASK; i++)
    if (tab[i].h && tab[i].cnt >= 2)
      V.push_back({tab[i].off, tab[i].len, tab[i].cnt, tab[i].lcnt, 0, 0, 0});
  tab.clear(); tab.shrink_to_fit();

  g_arena = arena.data();
  std::qsort(V.data(), V.size(), sizeof(VWord), qcmp_freq);
  for (size_t i = 0; i < V.size(); i++) {
    uint32_t v = uint32_t(i + 1); int b = ilog2(v);
    int sub = (b >= 1 && v >= (3u << (b - 1))) ? 1 : 0;
    V[i].rb = uint8_t(std::min(b * 2 + sub, 39));
    V[i].lbin = V[i].lcnt == 0 ? 0 : (V[i].lcnt * 2 < V[i].cnt ? 1 : 2);
    uint32_t l = V[i].len;
    V[i].lenbin = l <= 2 ? 0 : l <= 4 ? 1 : l <= 9 ? 2 : l <= 13 ? 3 : 4;
  }
  std::qsort(V.data(), V.size(), sizeof(VWord), qcmp_lex);

  const int NV = int(V.size());
  uint32_t pcnt[40] = {}, poff[41] = {};
  for (int i = 0; i < NV; i++) pcnt[V[i].rb]++;
  for (int r = 0; r < 40; r++) poff[r + 1] = poff[r] + pcnt[r];
  std::vector<int> pflat(NV);
  uint32_t pcur[40]; std::memcpy(pcur, poff, 40 * 4);
  for (int i = 0; i < NV; i++) pflat[pcur[V[i].rb]++] = i;

  Coder c(code);
  std::vector<Bit> bm(12 + 4 * 24 * 32 + 2 * 40 * 64 + 32 + 32 * 32);
  Bit *ty = bm.data(), *bt = ty + 12, *rt = bt + 4 * 24 * 32, *lt = rt + 2 * 40 * 64, *ct = lt + 32;
  std::vector<uint8_t> used(NV, 0);
  uint32_t v_rem[120] = {}, v_hits[120] = {}, new_pos[32];
  for (int i = 0; i < NV; i++) v_rem[V[i].rb * 3 + V[i].lbin]++;
  for (int k = 0; k < 32; k++) new_pos[k] = 2;
  uint32_t lcp_h[8] = {4,4,4,4,4,4,4,4}, lcp_s[8] = {64,64,64,64,64,64,64,64};
  uint32_t len_h[5] = {4,4,4,4,4}, len_s[5] = {64,64,64,64,64};
  uint32_t drb_h[8] = {8,8,8,8,8,8,8,8}, drb_s[8] = {64,64,64,64,64,64,64,64};

  auto cw = [&](int x, int prev_p, int prb, bool ul, bool ud, bool inew) -> uint32_t {
    const VWord& vw = V[x];
    int f = vw.rb * 3 + vw.lbin;
    uint64_t w = (uint64_t(v_hits[f] + 1) << 16) / (v_rem[f] + 8);
    if (w < 1) w = 1;
    w = (w * (len_h[vw.lenbin] * 16 + 1)) / (len_s[vw.lenbin] + 1);
    if (inew) w *= new_pos[int((uint64_t(x) * 32) / NV)];
    if (ud && prb >= 0) {
      int dr = std::min(std::abs(int(vw.rb) - prb) / 2, 7);
      w = (w * (drb_h[dr] * 16 + 1)) / (drb_s[dr] + 1);
    }
    if (ul && prev_p >= 0) {
      int lc = std::min(lcp(arena.data() + vw.off, vw.len, arena.data() + V[prev_p].off, V[prev_p].len), 7);
      w = (w * (lcp_h[lc] * 16 + 1)) / (lcp_s[lc] + 1);
    }
    return uint32_t(std::clamp<uint64_t>(w, 1, 1u << 24));
  };

  out.clear(); out.reserve(420000);
  std::vector<int> cands; std::vector<uint32_t> wts;
  int pt = 3, pb = 0, prb = 0, prev = -1;
  for (;;) {
    if (ty[pt * 3 + 0].dec(c)) break;
    if (ty[pt * 3 + 1].dec(c)) {
      int len = dec_tree(c, lt, 5), pc = 0;
      for (int k = 0; k < len; k++) { int ch = dec_tree(c, ct + pc * 32, 5); out.push_back(char('a' + ch)); pc = ch + 1; }
      out.push_back('\n'); pt = 2; prev = -1; continue;
    }
    int isnew = prev >= 0 ? ty[pt * 3 + 2].dec(c) : 1, p;
    cands.clear(); wts.clear();
    if (isnew) {
      int rb = dec_tree(c, rt + prb * 64, 6);
      for (uint32_t j = poff[rb]; j < poff[rb + 1]; j++) {
        int x = pflat[j]; if (!used[x]) cands.push_back(x), wts.push_back(cw(x, -1, -1, false, false, true));
      }
      p = cands[dec_weighted(c, wts.data(), int(wts.size()))];
      new_pos[int((uint64_t(p) * 32) / NV)]++;
      pt = 0; pb = 0;
    } else {
      int b = dec_tree(c, bt + (pt * 24 + pb) * 32, 5);
      int lo = prev + (1 << b), hi = std::min(NV, prev + (2 << b));
      if (b <= 13) {
        bool ul = (b <= 10);
        for (int x = lo; x < hi; x++)
          if (!used[x]) cands.push_back(x), wts.push_back(cw(x, prev, prb, ul, true, false));
        p = cands[dec_weighted(c, wts.data(), int(wts.size()))];
        int step = std::max(1, int(cands.size()) / 64);
        for (size_t k = 0; k < cands.size(); k += step) {
          const VWord& vw = V[cands[k]];
          len_s[vw.lenbin]++;
          drb_s[std::min(std::abs(int(vw.rb) - prb) / 2, 7)]++;
          if (ul) lcp_s[std::min(lcp(arena.data() + vw.off, vw.len, arena.data() + V[prev].off, V[prev].len), 7)]++;
        }
        len_h[V[p].lenbin]++;
        drb_h[std::min(std::abs(int(V[p].rb) - prb) / 2, 7)]++;
        if (ul) lcp_h[std::min(lcp(arena.data() + V[p].off, V[p].len, arena.data() + V[prev].off, V[prev].len), 7)]++;
      } else {
        int rb = dec_tree(c, rt + (40 + prb) * 64, 6);
        const int *a0 = pflat.data() + poff[rb], *a1 = pflat.data() + poff[rb + 1];
        for (const int* jt = std::lower_bound(a0, a1, lo); jt != a1 && *jt < hi; ++jt)
          if (!used[*jt]) cands.push_back(*jt), wts.push_back(cw(*jt, -1, -1, false, false, false));
        p = cands[dec_weighted(c, wts.data(), int(wts.size()))];
      }
      pt = 1; pb = std::min(b, 23);
    }
    used[p] = 1;
    int f = V[p].rb * 3 + V[p].lbin;
    v_hits[f]++; if (v_rem[f]) v_rem[f]--;
    prb = V[p].rb;
    out.append(arena.data() + V[p].off, V[p].len);
    out.push_back('\n');
    prev = p;
  }
}

#ifdef CMIX_TAILSPLIT
#pragma clang attribute pop
#endif
#pragma clang attribute pop
