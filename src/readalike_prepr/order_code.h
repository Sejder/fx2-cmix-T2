#ifndef ORDER_CODE_H
#define ORDER_CODE_H

#include <stdint.h>
#include <string.h>
#include <cstdio>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <vector>

#include "../tail.h"
#ifdef CMIX_TAILSPLIT
#pragma clang attribute push(__attribute__((section(".tailcode"))), apply_to = function)
#endif
namespace oc {

struct Coder {
  uint32_t x1 = 0, x2 = 0xffffffff, x = 0;
  bool enc;
  std::vector<uint8_t>* buf;
  size_t pos = 0;
  Coder(bool e, std::vector<uint8_t>* b) : enc(e), buf(b) {
    if (!enc)
      for (int i = 0; i < 4; ++i) x = (x << 8) | in();
  }
  int in() { return pos < buf->size() ? (*buf)[pos++] : 0; }
  int code(int bit, uint32_t p) {
    uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * p) >> 22);
    if (!enc) bit = x <= xmid;
    if (bit) x2 = xmid; else x1 = xmid + 1;
    while (((x1 ^ x2) & 0xff000000) == 0) {
      if (enc) buf->push_back(x2 >> 24); else x = (x << 8) | in();
      x1 <<= 8;
      x2 = (x2 << 8) | 255;
    }
    return bit;
  }
  void flush() {
    for (int i = 0; i < 4; ++i) buf->push_back(x1 >> 24), x1 <<= 8;
  }
};

struct Cnt {
  uint32_t n0 = 0, n1 = 0;
};

struct Model {
  std::vector<Cnt> t;
  uint32_t limit;
  explicit Model(size_t n, uint32_t lim) : t(n), limit(lim) {}
  inline uint32_t prob(size_t ctx) const {
    const Cnt& k = t[ctx];
    uint64_t p = (((uint64_t)k.n1 * 4 + 1) << 22) / ((uint64_t)(k.n0 + k.n1) * 4 + 2);
    if (p < 1) p = 1;
    if (p > (1 << 22) - 1) p = (1 << 22) - 1;
    return (uint32_t)p;
  }
  inline void update(size_t ctx, int bit) {
    Cnt& k = t[ctx];
    if (bit) k.n1++; else k.n0++;
    if (k.n0 + k.n1 > limit) k.n0 = (k.n0 + 1) >> 1, k.n1 = (k.n1 + 1) >> 1;
  }
  int code(Coder& c, size_t ctx, int bit) {
    bit = c.code(bit, prob(ctx));
    update(ctx, bit);
    return bit;
  }
};

// v5: paq-style integer logistic mixing (deterministic: integers only)
inline int squash(int d) {
  static const int t[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047,
                            2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  if (d > 2047) return 4095;
  if (d < -2047) return 1;
  int w = d & 127;
  d = (d >> 7) + 16;
  return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}
struct Stretch {
  short t[4096];
  Stretch() {
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
      int v = squash(x);
      for (int j = pi; j <= v; ++j) t[j] = (short)x;
      pi = v + 1;
    }
    for (int j = pi; j < 4096; ++j) t[j] = 2047;
  }
};
struct Mix {
  static const int N = 4;
  std::vector<int> w;
  int lr;
  int x[N], ctx = 0, pr = 2048;
  Mix(int nctx, int lr_) : w((size_t)nctx * N, 0), lr(lr_) {
    for (int c = 0; c < nctx; ++c) w[c * N] = 1 << 15, w[c * N + 1] = 1 << 15;
  }
  int p(int s0, int s1, int c, int s2 = 0) {
    x[0] = s0; x[1] = s1; x[2] = 256; x[3] = s2; ctx = c;
    long long dot = 0;
    for (int i = 0; i < N; ++i) dot += (long long)w[c * N + i] * x[i];
    int d = (int)(dot >> 16);
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return pr = squash(d);
  }
  void update(int y) {
    int err = ((y << 12) - pr) * lr;
    for (int i = 0; i < N; ++i) w[ctx * N + i] += (x[i] * err) >> 10;
  }
};

inline int blen(uint32_t v) {
  int b = 0;
  while (v) ++b, v >>= 1;
  return b;
}

struct Graph {
  int n = 0;
  std::vector<std::vector<int>> nb;       // undirected link neighbours
  std::vector<std::vector<int>> out_nb;   // directed outgoing link neighbours
  std::vector<std::vector<int>> in_nb;    // directed incoming link neighbours
  std::vector<std::vector<int>> cats;     // categories + title-word + template + prefix groups
  std::vector<std::vector<int>> members;  // articles of a category/group
  std::vector<uint8_t> ctype;             // 0=Category, 1=TitleWord, 2=Template, 3=TitlePfx
};

inline std::string Norm(const char* s, size_t n) {
  while (n && *s == ' ') ++s, --n;
  while (n && s[n - 1] == ' ') --n;
  std::string t(s, n);
  for (auto& ch : t)
    if (ch == '_') ch = ' ';
  if (!t.empty() && t[0] >= 'a' && t[0] <= 'z') t[0] -= 32;
  return t;
}

template <class Lines>
void BuildGraph(Graph& g, int n, const std::vector<int>& id2page, int npages,
                Lines page_lines) {
  g.n = n;
  std::vector<int> page2id(npages, -1);
  for (int k = 0; k < n; ++k) page2id[id2page[k]] = k;
  std::unordered_map<std::string, int> title;
  std::vector<std::vector<std::string>> links(npages);
  std::unordered_map<std::string, int> catid;
  g.cats.assign(n, {});
  g.ctype.clear();
  auto add_cat = [&](int k, const std::string& key, uint8_t ty) {
    auto it = catid.emplace(key, (int)catid.size());
    if (it.second) g.ctype.push_back(ty);
    g.cats[k].push_back(it.first->second);
  };
  for (int p = 0; p < npages; ++p) {
    bool first = true;
    int k = page2id[p];
    page_lines(p, [&](const std::string& l) {
      const char* s = l.c_str();
      if (first) {
        const char* t = strstr(s, "<title>");
        if (t) {
          const char* e = strstr(t, "</title>");
          if (e) {
            std::string tn = Norm(t + 7, e - t - 7);
            title.emplace(tn, p);
            if (k >= 0) {
              // 4-char title prefix
              if (tn.size() >= 4) add_cat(k, "\x03" + tn.substr(0, 4), 3);
              // >=3-char title words
              size_t i = 0;
              while (i < tn.size()) {
                while (i < tn.size() && (tn[i] == ' ' || tn[i] == '(' || tn[i] == ')' || tn[i] == ',' || tn[i] == '-')) ++i;
                size_t j = i;
                while (j < tn.size() && tn[j] != ' ' && tn[j] != '(' && tn[j] != ')' && tn[j] != ',' && tn[j] != '-') ++j;
                if (j - i >= 3) add_cat(k, "\x01" + tn.substr(i, j - i), 1);
                i = (j == i) ? i + 1 : j;
              }
            }
            first = false;
          }
        }
      }
      for (const char* q = strstr(s, "[["); q; q = strstr(q, "[[")) {
        q += 2;
        size_t m = strcspn(q, "]|#[\n");
        std::string t = Norm(q, m);
        if (t.compare(0, 9, "Category:") == 0) {
          if (k >= 0) add_cat(k, Norm(t.c_str() + 9, t.size() - 9), 0);
        } else if (t.find(':') == std::string::npos) {
          links[p].push_back(t);
        }
      }
      if (k >= 0) {
        for (const char* q = strstr(s, "{{"); q; q = strstr(q, "{{")) {
          q += 2;
          size_t m = strcspn(q, "|}{\n");
          if (m >= 3 && m <= 60) add_cat(k, "\x02" + Norm(q, m), 2);
        }
      }
    });
  }
  auto resolve = [&](const std::string& t) {
    auto it = title.find(t);
    for (int hop = 0; hop < 3 && it != title.end(); ++hop) {
      int p = it->second;
      if (page2id[p] >= 0) return page2id[p];
      if (links[p].empty()) return -1;
      it = title.find(links[p][0]);
    }
    return -1;
  };
  g.nb.assign(n, {});
  g.out_nb.assign(n, {});
  g.in_nb.assign(n, {});
  for (int k = 0; k < n; ++k)
    for (auto& t : links[id2page[k]]) {
      int j = resolve(t);
      if (j >= 0 && j != k) {
        g.nb[k].push_back(j);
        g.nb[j].push_back(k);
        g.out_nb[k].push_back(j);
        g.in_nb[j].push_back(k);
      }
    }
  g.members.assign(catid.size(), {});
  for (int k = 0; k < n; ++k) {
    auto& c = g.cats[k];
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    for (int x : c) g.members[x].push_back(k);
  }
  for (auto& v : g.nb) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }
  for (auto& v : g.out_nb) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }
  for (auto& v : g.in_nb) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }
}

const int kMaxCat = 2000, kMaxHop = 1000;
const uint32_t kLimit = 1 << 16;

inline void Code(bool enc, const Graph& g, std::vector<int>& order,
                 std::vector<uint8_t>& buf) {
  const int n = g.n;
  Coder c(enc, &buf);
  int len = order.size();
  auto raw = [&](uint32_t v, int bits) {
    uint32_t r = 0;
    for (int i = bits - 1; i >= 0; --i)
      r |= (uint32_t)c.code((v >> i) & 1, 1 << 21) << i;
    return r;
  };
  len = raw(len, 24);
  if (!enc) order.assign(len, 0);
  order[0] = raw(order[0], 24);
  std::vector<int> fen(n + 1, 0), par(n + 1);
  for (int i = 1; i <= n; ++i) {
    fen[i] += 1;
    int j = i + (i & -i);
    if (j <= n) fen[j] += fen[i];
  }
  for (int i = 0; i <= n; ++i) par[i] = i;
  auto find = [&](int x) {
    int v = x + 1, r = v;
    while (par[r] != r) r = par[r];
    while (par[v] != r) { int nx = par[v]; par[v] = r; v = nx; }
    return r - 1;
  };
  auto prefix = [&](int x) {
    int s = 0;
    for (int i = x; i > 0; i -= i & -i) s += fen[i];
    return s;
  };
  int log2n = 1;
  while ((1 << log2n) <= n) ++log2n;
  auto select = [&](int k) {
    int pos = 0, rem = k;
    for (int step = 1 << log2n; step; step >>= 1)
      if (pos + step <= n && fen[pos + step] <= rem) pos += step, rem -= fen[pos];
    return pos;
  };
  auto remove = [&](int x) {
    for (int i = x + 1; i <= n; i += i & -i) fen[i] -= 1;
    par[x + 1] = x;
  };
  int unused = n;
  std::vector<uint8_t> degbin(n, 0);
  for (int x = 0; x < n; ++x) {
    size_t d = g.nb[x].size();
    degbin[x] = (d == 0) ? 0 : (d <= 4) ? 1 : (d <= 20) ? 2 : 3;
  }
  std::vector<uint16_t> nl(n, 0), nc(n, 0);
  std::vector<int> stamp(n, -1), ostamp(n, -1), istamp(n, -1), stamp2(n, -1), cstamp(n, -1);
  std::vector<int> touched, sweep;
  auto contrib = [&](int m, int i) {
    for (int x : g.nb[m]) {
      if (!nl[x] && !nc[x]) touched.push_back(x);
      nl[x]++;
    }
    for (int cc : g.cats[m]) {
      auto& mm = g.members[cc];
      int sz = (int)mm.size();
      uint8_t ty = g.ctype[cc];
      uint16_t w = 0;
      if (ty == 0) {
        if (sz > kMaxCat) continue;
        w = (sz <= 15) ? 10 : (sz <= 50) ? 7 : (sz <= 150) ? 5 : (sz <= 500) ? 3 : 2;
      } else if (ty == 1) {
        if (sz > 1500) continue;
        w = (sz <= 15) ? 8 : (sz <= 50) ? 6 : (sz <= 150) ? 4 : (sz <= 500) ? 2 : 1;
      } else if (ty == 2) {
        if (sz > 1000) continue;
        w = (sz <= 20) ? 6 : (sz <= 100) ? 4 : (sz <= 400) ? 2 : 1;
      } else {
        if (sz > 500) continue;
        w = (sz <= 20) ? 5 : (sz <= 100) ? 3 : 1;
      }
      for (int x : mm) {
        if (!nl[x] && !nc[x]) touched.push_back(x);
        nc[x] += w;
        if (sz <= 200 && ty <= 1) cstamp[x] = i;
      }
    }
  };
  auto reset = [&]() {
    for (int x : touched) nl[x] = nc[x] = 0;
    touched.clear();
    sweep.clear();
  };
  auto add = [&](int q, int i) {
    remove(q);
    --unused;
    sweep.push_back(q);
    contrib(q, i);
    for (int x : g.nb[q]) {
      stamp[x] = i;
      if ((int)g.nb[x].size() <= kMaxHop)
        for (int y : g.nb[x]) stamp2[y] = i;
    }
    for (int x : g.out_nb[q]) ostamp[x] = i;
    for (int x : g.in_nb[q]) istamp[x] = i;
  };
  // Models
  Model mE(16 * 16 * 16, kLimit), mEc(16 * 16, kLimit);
  // Rel model: a(6) * bc(7) * ad(6) * d(16) * sl(8)
  Model mHr(6 * 7 * 6 * 16 * 8, kLimit), mHrc(6 * 7 * 6 * 16, kLimit);
  // Unrel model: deg(4) * ad(3) * d(16) * lg(16)
  Model mHu(4 * 5 * 16 * 16, kLimit), mHuc(4 * 5 * 16, kLimit);
  // Sweep start model
  Model mS(64 * 64, kLimit);
  static const Stretch st;
  Mix mix(5 * 6, 1);
  Model mHa(6 * 7 * 6, kLimit);
  add(order[0], 0);
  int lastgap = 0;
  size_t bE = 0, bS = 0, bHrel = 0, bHunr = 0;
  for (int i = 1; i < len; ++i) {
    int p = order[i - 1];
    int q = enc ? order[i] : -1;
    int below = find(p - 1);
    int sl = blen(sweep.size()); if (sl > 15) sl = 15;
    int lg = blen(lastgap); if (lg > 15) lg = 15;
    size_t p0 = buf.size();
    int e = enc ? (q > p) : 0;
    if (below < 0) e = 1;
    else {
      int bp = blen(prefix(p)); if (bp > 15) bp = 15;
      size_t cc = sl * 16 + lg;
      size_t cf = cc * 16 + bp;
      uint32_t pf = mE.prob(cf), pc = mEc.prob(cc);
      uint32_t nf = mE.t[cf].n0 + mE.t[cf].n1;
      uint32_t pm = (uint32_t)(((uint64_t)pf * nf + (uint64_t)pc * 16) / (nf + 16));
      e = c.code(e, pm);
      mE.update(cf, e);
      mEc.update(cc, e);
    }
    if (enc) bE += buf.size() - p0;
    if (e) {
      size_t p1 = buf.size();
      int base = prefix(p + 1);
      int above = unused - base;
      uint32_t r = enc ? prefix(q) - base : 0;
      int b = enc ? blen(r + 1) : 0, bb = 1;
      int maxb = blen(above);
      for (bb = 1; bb < maxb; ++bb) {
        int ctx = (maxb < 20 ? maxb : 19) * 20 + (bb < 20 ? bb : 19);
        int stop = mS.code(c, ctx, enc ? (b == bb) : 0);
        if (stop) break;
      }
      b = bb;
      uint32_t v = 1;
      for (int j = b - 2; j >= 0; --j) {
        int ctx = j >= b - 4 ? 512 + b * 16 + (int)(v & 15) : 511;
        v = v * 2 + mS.code(c, ctx, enc ? ((r + 1) >> j) & 1 : 0);
      }
      r = v - 1;
      if (!enc) q = select(base + r);
      if (enc) bS += buf.size() - p1;
      reset();
      lastgap = 0;
    } else {
      int skipped = 0;
      int sl8 = sl < 8 ? sl : 7;
      for (int x = below;; x = find(x - 1)) {
        int nxt = find(x - 1);
        int hit;
        if (nxt < 0) hit = 1;
        else {
          int a = nl[x] == 0 ? 0 : nl[x] == 1 ? 1 : nl[x] == 2 ? 2 : nl[x] <= 4 ? 3 : nl[x] <= 8 ? 4 : 5;
          int bc = nc[x];
          bc = bc == 0 ? 0 : bc <= 3 ? 1 : bc <= 7 ? 2 : bc <= 15 ? 3 : bc <= 31 ? 4 : bc <= 63 ? 5 : 6;
          int d = blen(skipped); if (d > 15) d = 15;
          size_t px = buf.size();
          if (a || bc) {
            int ad = 0;
            if (ostamp[x] == i - 1 && istamp[x] == i - 1) ad = 5;
            else if (ostamp[x] == i - 1) ad = 4;
            else if (stamp[x] == i - 1) ad = 3;
            else if (cstamp[x] == i - 1) ad = 2;
            else if (stamp[x] >= i - 3 || cstamp[x] >= i - 3) ad = 1;
            size_t ctxc = ((a * 7 + bc) * 6 + ad) * 16 + d;
            size_t ctxf = ctxc * 8 + sl8;
            uint32_t pf = mHr.prob(ctxf), pc = mHrc.prob(ctxc);
            uint32_t nf = mHr.t[ctxf].n0 + mHr.t[ctxf].n1;
            int nb = nf == 0 ? 0 : nf < 4 ? 1 : nf < 16 ? 2 : nf < 64 ? 3 : 4;
            // v5: logistic mix of the fine and coarse counts and an (a, bc, ad)
            // model; weight set by fine-count bucket x link/category recency
            size_t c3 = (size_t)((a * 7 + bc) * 6 + ad);
            int pm12 = mix.p(st.t[pf >> 10], st.t[pc >> 10], nb * 6 + ad, st.t[mHa.prob(c3) >> 10]);
            uint32_t pm = (uint32_t)pm12 << 10;
            hit = c.code(enc ? x == q : 0, pm);
            mix.update(hit);
            mHa.update(c3, hit);
            mHr.update(ctxf, hit);
            mHrc.update(ctxc, hit);
            if (enc) bHrel += buf.size() - px;
          } else {
            int ad = (stamp2[x] == i - 1) ? 4 : (stamp2[x] >= i - 3) ? 3 : (stamp2[x] >= i - 12) ? 2 : (stamp2[x] >= i - 48) ? 1 : 0;
            size_t ctxc = (degbin[x] * 5 + ad) * 16 + d;
            size_t ctxf = ctxc * 16 + lg;
            uint32_t pf = mHu.prob(ctxf), pc = mHuc.prob(ctxc);
            uint32_t nf = mHu.t[ctxf].n0 + mHu.t[ctxf].n1;
            uint32_t pm = (uint32_t)(((uint64_t)pf * nf + (uint64_t)pc * 16) / (nf + 16));
            hit = c.code(enc ? x == q : 0, pm);
            mHu.update(ctxf, hit);
            mHuc.update(ctxc, hit);
            if (enc) bHunr += buf.size() - px;
          }
        }
        if (hit) { q = x; break; }
        ++skipped;
      }
      lastgap = skipped + 1;
    }
    if (!enc) order[i] = q;
    add(q, i);
  }
  if (enc) {
    c.flush();
    printf("  breakdown: mE=%zu mS=%zu mH_rel=%zu mH_unrel=%zu\n", bE, bS, bHrel, bHunr);
  }
}

}  // namespace oc
#ifdef CMIX_TAILSPLIT
#pragma clang attribute pop
#endif
#endif
