#ifndef ARTICLE_CACHE_H
#define ARTICLE_CACHE_H

// Strictly causal Intra-Article Short-Match & WRT Topic-Word Bayesian Cache
// (dev experiment, enabled via CMIX_ACACHE bitmask; zero default diff).
//
// Targets the ~78% of enwik9 tokens that lie beyond the transformer's 1024-token
// sliding attention window: resets in O(1) at every article boundary (<page>),
// zero priming required, <1.1 MB RAM total, zero libm transcendentals.
//
// CMIX_ACACHE bitmask:
//   1: Intra-article short match (len >= 3), split by (len_bucket, dist > 1024)
//   2: Intra-article exact WRT 2B/3B topic-word Bayesian cache (reweights softmax!)
//   4: Intra-article byte unigram cache (when art_pos > 1024)

#include <cstdint>
#include <cstring>
#include <vector>

class ArticleCache {
 public:
  enum Rule {
    kNone = 0,
    kMatch3Near = 1,
    kMatch3Far = 2,
    kMatch45Near = 3,
    kMatch45Far = 4,
    kMatch6pNear = 5,
    kMatch6pFar = 6,
    kWord2Near = 7,
    kWord2Far = 8,
    kWord3B1Far = 9,
    kWord3B2Near = 10,
    kWord3B2Far = 11,
    kUniFar = 12,
    kNumRules = 13
  };

  explicit ArticleCache(unsigned int mode)
      : mode_(mode),
        ht3_(kHtSize),
        ht5_(kHtSize),
        w2_(32 * 80),
        w3p_(16 * 32),
        w3_(512 * 80) {
    buf_.reserve(1 << 17);
    ResetAll();
  }

  void ResetAll() {
    gen_ = 1;
    memset(ht3_.data(), 0, ht3_.size() * sizeof(HtSlot));
    memset(ht5_.data(), 0, ht5_.size() * sizeof(HtSlot));
    memset(w2_.data(), 0, w2_.size() * sizeof(GenCnt));
    memset(w3p_.data(), 0, w3p_.size() * sizeof(GenCnt));
    memset(w3_.data(), 0, w3_.size() * sizeof(GenCnt));
    for (int r = 0; r < kNumRules; ++r) {
      hit_cnt_[r] = 4;
      tot_cnt_[r] = 8;
    }
    ResetArticle();
  }

  // O(1) article reset (called on exact article boundary).
  void ResetArticle() {
    ++gen_;
    if (gen_ == 0) {
      ResetAll();
      return;
    }
    buf_.clear();
    match_len_ = 0;
    match_ptr_ = 0;
    match_dist_ = 0;
    esc_ = false;
    clen_ = 0;
    c0_ = c1_ = 0;
    memset(uni_, 0, sizeof(uni_));
    uni_tot_ = 0;
    rule_ = kNone;
    last_exp_ = -1;
    last_match_rule_ = kNone;
  }

  // Called once per completed stored byte.
  void ByteUpdate(unsigned char stored, bool is_article_boundary) {
    // Update match hit statistics from previous prediction
    if (last_match_rule_ != kNone && last_exp_ >= 0) {
      if (tot_cnt_[last_match_rule_] < 200000) {
        ++tot_cnt_[last_match_rule_];
        if ((int)stored == last_exp_) ++hit_cnt_[last_match_rule_];
      }
    }
    last_match_rule_ = kNone;
    last_exp_ = -1;
    rule_ = kNone;

    if (is_article_boundary) {
      ResetArticle();
      return;
    }

    // 1) Update active intra-article match & hash tables
    if (mode_ & 1) {
      if (match_len_ > 0) {
        if (match_ptr_ < buf_.size() && buf_[match_ptr_] == stored) {
          ++match_len_;
          ++match_ptr_;
        } else {
          match_len_ = 0;
        }
      }
      uint32_t cur_pos = (uint32_t)buf_.size();
      if (cur_pos < kMaxArtBuf) {
        // Store previous context hashes pointing to cur_pos (the byte that followed them)
        if (cur_pos >= 3) {
          uint32_t h3 = Hash3(buf_[cur_pos - 3], buf_[cur_pos - 2], buf_[cur_pos - 1]);
          StoreHt(ht3_, h3, cur_pos);
        }
        if (cur_pos >= 5) {
          uint32_t h5 = Hash5(buf_[cur_pos - 5], buf_[cur_pos - 4],
                              buf_[cur_pos - 3], buf_[cur_pos - 2], buf_[cur_pos - 1]);
          StoreHt(ht5_, h5, cur_pos);
        }
        buf_.push_back(stored);
      } else {
        match_len_ = 0;
      }

      // If no active match, search ht5_ then ht3_ for new match ending at buf_.size()
      uint32_t n = (uint32_t)buf_.size();
      if (match_len_ == 0 && n >= 4 && n < kMaxArtBuf) {
        uint32_t best_p = 0, best_l = 0;
        if (n >= 5) {
          uint32_t h5 = Hash5(buf_[n - 5], buf_[n - 4], buf_[n - 3], buf_[n - 2], buf_[n - 1]);
          CheckHt(ht5_, h5, n, 5, &best_p, &best_l);
        }
        if (best_l < 5) {
          uint32_t h3 = Hash3(buf_[n - 3], buf_[n - 2], buf_[n - 1]);
          CheckHt(ht3_, h3, n, 3, &best_p, &best_l);
        }
        if (best_l >= 3 && best_p < n) {
          match_len_ = best_l;
          match_ptr_ = best_p;
          match_dist_ = n - best_p;
        }
      }
    } else {
      // Keep minimal position counter when mode_&1 is off
      if (buf_.size() < kMaxArtBuf) buf_.push_back(stored);
    }

    // 2) Update WRT 2B/3B topic-word exact cache
    if (mode_ & 2) {
      if (esc_) {
        esc_ = false;
      } else if (clen_ == 1) {
        if (c0_ >= 0xF0 && stored >= 0xD0 && stored <= 0xEF) {
          c1_ = stored;
          clen_ = 2;
        } else {
          if (c0_ >= 0xD0 && c0_ <= 0xEF && stored >= 0x80 && stored <= 0xCF) {
            IncCnt(w2_[(c0_ - 0xD0) * 80 + (stored - 0x80)]);
          }
          clen_ = 0;
        }
      } else if (clen_ == 2) {
        if (c0_ >= 0xF0 && c1_ >= 0xD0 && c1_ <= 0xEF &&
            stored >= 0x80 && stored <= 0xCF) {
          IncCnt(w3p_[(c0_ - 0xF0) * 32 + (c1_ - 0xD0)]);
          IncCnt(w3_[((c0_ - 0xF0) * 32 + (c1_ - 0xD0)) * 80 + (stored - 0x80)]);
        }
        clen_ = 0;
      } else {
        if (stored == 0x0C) esc_ = true;
        else if (stored > 0xCF) { c0_ = stored; clen_ = 1; }
      }
    }

    if (mode_ & 4) {
      if (uni_[stored] < 65000) ++uni_[stored];
      ++uni_tot_;
    }

    // 3) Compute next-byte prediction
    ComputePred();
  }

  int rule() const { return rule_; }
  const float* probs() const { return probs_; }

 private:
  static const uint32_t kHtBits = 15;  // 32K slots * 12 B = 384 KB
  static const uint32_t kHtSize = 1u << kHtBits;
  static const uint32_t kHtMask = kHtSize - 1;
  static const uint32_t kMaxArtBuf = 131072;

  struct HtSlot {
    uint32_t gen;
    uint32_t p1;
    uint32_t p2;
  };
  struct GenCnt {
    uint32_t gen;
    uint16_t cnt;
  };

  static inline uint32_t Hash3(uint8_t a, uint8_t b, uint8_t c) {
    uint32_t h = (uint32_t)a | ((uint32_t)b << 8) | ((uint32_t)c << 16);
    h ^= h >> 11;
    h *= 0x9E3779B1u;
    return (h >> (32 - kHtBits)) & kHtMask;
  }
  static inline uint32_t Hash5(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint8_t e) {
    uint32_t h = (uint32_t)a * 257u + (uint32_t)b;
    h = h * 65537u + (uint32_t)c * 257u + (uint32_t)d;
    h = (h ^ ((uint32_t)e << 7)) * 0x9E3779B1u;
    return (h >> (32 - kHtBits)) & kHtMask;
  }

  inline void StoreHt(std::vector<HtSlot>& ht, uint32_t idx, uint32_t pos) {
    HtSlot& sl = ht[idx];
    if (sl.gen != gen_) {
      sl.gen = gen_;
      sl.p1 = pos;
      sl.p2 = 0;
    } else {
      sl.p2 = sl.p1;
      sl.p1 = pos;
    }
  }

  inline void CheckHt(const std::vector<HtSlot>& ht, uint32_t idx, uint32_t n,
                      uint32_t min_l, uint32_t* best_p, uint32_t* best_l) const {
    const HtSlot& sl = ht[idx];
    if (sl.gen != gen_) return;
    uint32_t cands[2] = {sl.p1, sl.p2};
    for (int i = 0; i < 2; ++i) {
      uint32_t q = cands[i];
      if (q < min_l || q >= n) continue;
      uint32_t l = 0;
      uint32_t max_l = q < 64 ? q : 64;
      while (l < max_l && buf_[q - 1 - l] == buf_[n - 1 - l]) ++l;
      if (l >= min_l) {
        // Prefer longer match; on tie prefer far match (>1024) where transformer is blind
        bool better = (l > *best_l) ||
                      (l == *best_l && (n - q > 1024) && (*best_p == 0 || (n - *best_p <= 1024)));
        if (better) {
          *best_l = l;
          *best_p = q;
        }
      }
    }
  }

  inline void IncCnt(GenCnt& g) {
    if (g.gen != gen_) { g.gen = gen_; g.cnt = 1; }
    else if (g.cnt < 65000) ++g.cnt;
  }
  inline uint16_t GetCnt(const GenCnt& g) const {
    return g.gen == gen_ ? g.cnt : 0;
  }

  void ComputePred() {
    uint32_t art_pos = (uint32_t)buf_.size();
    bool is_far_pos = (art_pos > 1024);

    // Priority 1: Active intra-article short match (len >= 3)
    if ((mode_ & 1) && match_len_ >= 3 && match_ptr_ < buf_.size()) {
      bool far = (match_dist_ > 1024);
      int r;
      if (match_len_ >= 6) r = far ? kMatch6pFar : kMatch6pNear;
      else if (match_len_ >= 4) r = far ? kMatch45Far : kMatch45Near;
      else r = far ? kMatch3Far : kMatch3Near;

      unsigned char exp_b = buf_[match_ptr_];
      float p_hit = (float)hit_cnt_[r] / (float)tot_cnt_[r];
      if (p_hit < 0.05f) p_hit = 0.05f;
      if (p_hit > 0.995f) p_hit = 0.995f;
      float rem = (1.0f - p_hit) / 255.0f;
      for (int b = 0; b < 256; ++b) probs_[b] = rem;
      probs_[exp_b] = p_hit;
      last_exp_ = (int)exp_b;
      last_match_rule_ = r;
      rule_ = r;
      return;
    }

    // Priority 2: WRT 2B/3B topic-word Bayesian cache
    if ((mode_ & 2) && clen_ > 0 && art_pos >= 64) {
      if (clen_ == 1 && c0_ >= 0xD0 && c0_ <= 0xEF) {
        // 2-byte word tail (b1 in 0x80..0xCF)
        const GenCnt* row = &w2_[(c0_ - 0xD0) * 80];
        float sum = 0.0f;
        int seen = 0;
        for (int i = 0; i < 80; ++i) {
          uint16_t c = GetCnt(row[i]);
          if (c) ++seen;
        }
        if (seen > 0) {
          for (int b = 0; b < 256; ++b) probs_[b] = 0.0001f;
          for (int i = 0; i < 80; ++i) {
            uint16_t c = GetCnt(row[i]);
            float boost = c ? (1.0f + 4.0f * (float)(c > 8 ? 8 : c)) : 1.0f;
            probs_[0x80 + i] = boost;
            sum += boost;
          }
          float inv = 1.0f / sum;
          for (int b = 0; b < 256; ++b) probs_[b] *= inv;
          rule_ = is_far_pos ? kWord2Far : kWord2Near;
          return;
        }
      } else if (clen_ == 1 && c0_ >= 0xF0) {
        // 3-byte word byte 1 (b1 in 0xD0..0xEF)
        if (is_far_pos) {
          const GenCnt* row = &w3p_[(c0_ - 0xF0) * 32];
          int seen = 0;
          for (int i = 0; i < 32; ++i) if (GetCnt(row[i])) ++seen;
          if (seen > 0) {
            float sum = 0.0f;
            for (int b = 0; b < 256; ++b) {
              float v = (b >= 0x80 && b <= 0xEF) ? 1.0f : 0.01f;
              probs_[b] = v;
              sum += v;
            }
            for (int i = 0; i < 32; ++i) {
              uint16_t c = GetCnt(row[i]);
              if (c) {
                float add = 3.0f * (float)(c > 8 ? 8 : c);
                probs_[0xD0 + i] += add;
                sum += add;
              }
            }
            float inv = 1.0f / sum;
            for (int b = 0; b < 256; ++b) probs_[b] *= inv;
            rule_ = kWord3B1Far;
            return;
          }
        }
      } else if (clen_ == 2 && c0_ >= 0xF0 && c1_ >= 0xD0 && c1_ <= 0xEF) {
        // 3-byte word byte 2 (b2 in 0x80..0xCF)
        const GenCnt* row = &w3_[((c0_ - 0xF0) * 32 + (c1_ - 0xD0)) * 80];
        int seen = 0;
        for (int i = 0; i < 80; ++i) if (GetCnt(row[i])) ++seen;
        if (seen > 0) {
          float sum = 0.0f;
          for (int b = 0; b < 256; ++b) probs_[b] = 0.0001f;
          for (int i = 0; i < 80; ++i) {
            uint16_t c = GetCnt(row[i]);
            float boost = c ? (1.0f + 8.0f * (float)(c > 8 ? 8 : c)) : 1.0f;
            probs_[0x80 + i] = boost;
            sum += boost;
          }
          float inv = 1.0f / sum;
          for (int b = 0; b < 256; ++b) probs_[b] *= inv;
          rule_ = is_far_pos ? kWord3B2Far : kWord3B2Near;
          return;
        }
      }
    }

    // Priority 3: Byte unigram cache (far only, art_pos > 1024)
    if ((mode_ & 4) && is_far_pos && uni_tot_ >= 1024) {
      float sum = 0.0f;
      for (int b = 0; b < 256; ++b) {
        float v = 1.0f + 0.5f * (float)(uni_[b] > 32 ? 32 : uni_[b]);
        probs_[b] = v;
        sum += v;
      }
      float inv = 1.0f / sum;
      for (int b = 0; b < 256; ++b) probs_[b] *= inv;
      rule_ = kUniFar;
    }
  }

  unsigned int mode_ = 0;
  uint32_t gen_ = 1;
  std::vector<uint8_t> buf_;
  std::vector<HtSlot> ht3_, ht5_;
  uint32_t match_len_ = 0, match_ptr_ = 0, match_dist_ = 0;
  uint32_t hit_cnt_[kNumRules] = {};
  uint32_t tot_cnt_[kNumRules] = {};
  int last_exp_ = -1;
  int last_match_rule_ = kNone;

  bool esc_ = false;
  int clen_ = 0;
  uint8_t c0_ = 0, c1_ = 0;
  std::vector<GenCnt> w2_, w3p_, w3_;
  uint16_t uni_[256] = {};
  uint32_t uni_tot_ = 0;

  int rule_ = kNone;
  float probs_[256] = {};
};

#endif
