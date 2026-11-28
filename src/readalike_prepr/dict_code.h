// Dictionary coder conditioned on the text (CMIX_DICT_CODE): comp9 carries
// english.dic as a code relative to the word statistics of .main, which comp9
// -e has anyway, instead of as a cmix stream (archive9 still gets the cmix
// stream, made at -e time with `cmix -c`, so decompression is unchanged).
//
// Vocabulary: maximal [a-z]+ runs of the lower-cased .main; V = the words seen
// at least twice, ranked by count (ties: byte order), A = V in byte order.
// The dictionary (one word per line) is a sequence of alphabetical runs. Each
// word is one event:
//   NEW  starts a run: rank bucket rb = min(log2(rank+1), 22), then the word as
//        a uniform index among the words of bucket rb;
//   IN   continues the run (word > previous word): b = log2(gap in A), rb, then
//        a uniform index among the bucket-rb words of A in [prev + 2^b, prev + 2^(b+1));
//   ESC  a word outside V: length and letters;
//   END  after the last word.
// Integers only; the same code encodes (enc = true) and decodes.
#ifndef DICT_CODE_H
#define DICT_CODE_H

#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace dc {

struct Coder {  // carry-less binary arithmetic coder, 22-bit probabilities
  uint32_t x1 = 0, x2 = 0xffffffff, x = 0;
  bool enc;
  std::vector<uint8_t>* buf;
  size_t pos = 0;
  Coder(bool e, std::vector<uint8_t>* b) : enc(e), buf(b) {
    if (!enc)
      for (int i = 0; i < 4; ++i) x = (x << 8) | in();
  }
  int in() { return pos < buf->size() ? (*buf)[pos++] : 0; }
  int code(int bit, uint32_t p) {  // p = P(bit = 1) << 22
    if (p < 1) p = 1;
    if (p > (1u << 22) - 1) p = (1u << 22) - 1;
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

// adaptive bit with counts (n0, n1), halved above a limit
struct Bit {
  uint16_t n0 = 0, n1 = 0;
  int code(Coder& c, int bit) {
    uint32_t p = (uint32_t)((((uint64_t)n1 * 4 + 1) << 22) / ((uint64_t)(n0 + n1) * 4 + 2));
    bit = c.code(bit, p);
    if (bit) n1++; else n0++;
    if (n0 + n1 > 1000) n0 = (n0 + 1) >> 1, n1 = (n1 + 1) >> 1;
    return bit;
  }
};

// nbits-bit symbol through a binary tree of adaptive bits (t has 1 << nbits entries)
inline int code_tree(Coder& c, Bit* t, int nbits, int v) {
  int node = 1;
  for (int i = nbits - 1; i >= 0; --i) node = node * 2 + t[node].code(c, (v >> i) & 1);
  return node - (1 << nbits);
}

// uniform index in [0, m): exact conditional bit probabilities
inline int code_uniform(Coder& c, int m, int v) {
  int lo = 0, n = m;
  while (n > 1) {
    int h = n / 2;  // upper part [lo + h, lo + n) has n - h values
    uint32_t p = (uint32_t)(((uint64_t)(n - h) << 22) / n);
    int bit = c.code(v >= lo + h, p);
    if (bit) lo += h, n -= h; else n = h;
  }
  return lo;
}

inline int ilog2(uint32_t v) {
  int b = -1;
  while (v) ++b, v >>= 1;
  return b;
}

struct Vocab {
  std::vector<std::string> A;                 // V in byte order
  std::vector<int> rb_of;                     // A index -> rank bucket
  std::vector<std::vector<int>> plist;        // rank bucket -> A indices (ascending)
  std::unordered_map<std::string, int> pos;   // word -> A index
};

// words: maximal [a-z]+ runs of the lower-cased text
inline void BuildVocab(const char* text, size_t n, Vocab& V) {
  std::unordered_map<std::string, int> cnt;
  cnt.reserve(1 << 21);
  std::string w;
  for (size_t i = 0; i <= n; ++i) {
    int ch = i < n ? (unsigned char)text[i] : 0;
    if (ch >= 'A' && ch <= 'Z') ch += 32;
    if (ch >= 'a' && ch <= 'z') { w.push_back((char)ch); continue; }
    if (!w.empty()) { ++cnt[w]; w.clear(); }
  }
  std::vector<std::pair<int, const std::string*>> r;
  for (auto& kv : cnt)
    if (kv.second >= 2) r.push_back({kv.second, &kv.first});
  std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : *a.second < *b.second;
  });
  std::vector<std::pair<std::string, int>> byword(r.size());
  for (size_t i = 0; i < r.size(); ++i) byword[i] = {*r[i].second, std::min(ilog2((uint32_t)i + 1), 22)};
  std::sort(byword.begin(), byword.end());
  V.A.resize(byword.size());
  V.rb_of.resize(byword.size());
  V.plist.assign(23, {});
  V.pos.reserve(byword.size() * 2);
  for (size_t i = 0; i < byword.size(); ++i) {
    V.A[i] = byword[i].first;
    V.rb_of[i] = byword[i].second;
    V.plist[byword[i].second].push_back((int)i);
    V.pos[V.A[i]] = (int)i;
  }
}

// enc: words -> buf; !enc: buf -> words
#ifdef DC_STATS
static size_t g_dc[8];  // 0 type flags, 1 new rb, 2 new idx, 3 in b, 4 in rb, 5 in idx
#define DCS(k, stmt) do { size_t z0_ = buf.size(); stmt; g_dc[k] += buf.size() - z0_; } while (0)
#else
#define DCS(k, stmt) stmt
#endif
inline void Code(bool enc, const Vocab& V, std::vector<std::string>& words, std::vector<uint8_t>& buf) {
  Coder c(enc, &buf);
  Bit ty[4][3];            // [prev type][flag]: end?, esc?, new?
  Bit bt[4 * 24][32];      // gap bucket | (prev type, prev b)
  Bit rt[2 * 24][32];      // rank bucket | (type, b)
  Bit lt[32], ct[32][32];  // escape: length; letter | previous letter
  int pt = 3, pb = 0, prev = -1;  // previous event type (0 new, 1 in, 2 esc, 3 none), b, A index
  size_t n = enc ? words.size() : 0;
  for (size_t i = 0;; ++i) {
    int end = enc ? i == n : 0;
    int endf; DCS(0, endf = ty[pt][0].code(c, end));
    if (endf) break;
    std::string w = enc ? words[i] : std::string();
    auto it = enc ? V.pos.find(w) : V.pos.end();
    int isesc = enc ? it == V.pos.end() : 0;
    int escf; DCS(0, escf = ty[pt][1].code(c, isesc));
    if (escf) {
      int len = code_tree(c, lt, 5, enc ? (int)w.size() : 0);
      if (!enc) w.assign(len, 'a');
      int pc = 0;
      for (int k = 0; k < len; ++k) {
        int ch = code_tree(c, ct[pc], 5, enc ? w[k] - 'a' : 0);
        w[k] = (char)('a' + ch);
        pc = ch + 1;
      }
      if (!enc) words.push_back(w);
      pt = 2, prev = -1;
      continue;
    }
    int p = enc ? it->second : 0;
    int isnew = 1;
    if (prev >= 0) DCS(0, isnew = ty[pt][2].code(c, enc ? p <= prev : 0));
    int rb;
    if (isnew) {
      DCS(1, rb = code_tree(c, rt[0 * 24 + 23], 5, enc ? V.rb_of[p] : 0));
      const std::vector<int>& L = V.plist[rb];
      int idx = enc ? (int)(std::lower_bound(L.begin(), L.end(), p) - L.begin()) : 0;
      DCS(2, idx = code_uniform(c, (int)L.size(), idx));
      p = L[idx];
      pt = 0, pb = 0;
    } else {
      int b; DCS(3, b = code_tree(c, bt[pt * 24 + pb], 5, enc ? ilog2((uint32_t)(p - prev)) : 0));
      DCS(4, rb = code_tree(c, rt[1 * 24 + b], 5, enc ? V.rb_of[p] : 0));
      const std::vector<int>& L = V.plist[rb];
      int lo = prev + (1 << b), hi = prev + (2 << b);
      int a = (int)(std::lower_bound(L.begin(), L.end(), lo) - L.begin());
      int z = (int)(std::lower_bound(L.begin(), L.end(), hi) - L.begin());
      int m = z - a < 1 ? 1 : z - a;
      int idx = enc ? (int)(std::lower_bound(L.begin(), L.end(), p) - L.begin()) - a : 0;
      DCS(5, idx = code_uniform(c, m, idx));
      p = L[a + idx];
      pt = 1, pb = b < 23 ? b : 23;
    }
    if (!enc) words.push_back(V.A[p]);
    prev = p;
  }
  if (enc) c.flush();
}

}  // namespace dc
#endif
