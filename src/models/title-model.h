#ifndef TITLE_MODEL_H
#define TITLE_MODEL_H

// Strictly causal Article-Title & Wikilink Prefix Model (dev experiment, CMIX_TITLE).
//
// Zero libm transcendentals, deterministic across Intel/AMD, ~45 MB RAM.
// Directly indexes stored WRT byte sequences of:
//   - all seen <title>...</title> strings (243K titles, ~5.4 MB pool)
//   - seen wikilink [Target] strings (capped at 350K unique links, ~7 MB pool)
// Uses a 2M-slot top-3 prefix hash table (32 MB) at prefix lengths k=2,3,4,6,8
// plus normalized-title & previous-redirect lookup for #REDIRECT [Target].
//
// CMIX_TITLE bitmask:
//   1: predict inside #REDIRECT [Target] (from own normalized <title>, prev redirect, & Title/Link prefix pool)
//   2: predict inside ALL wikilinks [Target] across main.txt (prefix len >= 2)
//   4: also index seen [Target] wikilinks into the pool (not only <title>s)

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

class TitleModel {
 public:
  enum Rule {
    kNone = 0,
    kRedir0 = 1,       // #REDIRECT [ at pos==0 (norm own title / prev redirect)
    kRedirShort = 2,   // #REDIRECT [ at pos 1..2
    kRedirLong = 3,    // #REDIRECT [ at pos >= 3
    kLinkShort = 4,    // regular [wikilink at pos 2..3
    kLinkLong = 5,     // regular [wikilink at pos >= 4
    kNumRules = 6
  };

  explicit TitleModel(unsigned int mode) : mode_(mode), pfx_tab_(kTabSize) {
    Reset();
  }

  void Init(FILE* dictionary) {
    words_.clear();
    if (dictionary) {
      long saved = ftell(dictionary);
      fseek(dictionary, 0, SEEK_SET);
      std::string w;
      int c;
      while ((c = getc(dictionary)) != EOF) {
        if (c >= 'a' && c <= 'z') w += (char)c;
        else if (!w.empty()) { words_.push_back(w); w.clear(); }
      }
      if (!w.empty()) words_.push_back(w);
      fseek(dictionary, saved, SEEK_SET);
    }
    Reset();
  }

  void Reset() {
    esc_ = false;
    code_len_ = 0;
    dec_upper_ = false;
    dec_cap_ = false;
    dec_line_.clear();
    raw_line_.clear();
    in_tail_ = false;

    in_bracket_ = 0;
    bracket_run_ = 0;
    in_redir_ = false;
    in_display_ = false;
    cur_link_.clear();
    cur_art_title_raw_.clear();
    cur_art_title_dec_.clear();
    prev_redir_raw_.clear();

    pool_.clear();
    pool_.push_back(0);  // offset 0 reserved as null
    entries_.clear();
    entries_.push_back({0, 0, 0, 0});  // id 0 reserved
    exact_map_.clear();
    norm_title_map_.clear();
    memset(pfx_tab_.data(), 0, pfx_tab_.size() * sizeof(PfxSlot));

    active_ids_.clear();
    rule_ = kNone;
    memset(probs_, 0, sizeof(probs_));
  }

  void PrimeByte(unsigned char stored) { FeedByte(stored, false); }
  void ByteUpdate(unsigned char stored) { FeedByte(stored, true); }

  int rule() const { return rule_; }
  const float* probs() const { return probs_; }
  size_t num_entries() const { return entries_.size() - 1; }

 private:
  static const uint32_t kTabBits = 21;  // 2M slots * 16 B = 32 MB
  static const uint32_t kTabSize = 1u << kTabBits;
  static const uint32_t kTabMask = kTabSize - 1;
  static const uint32_t kMaxEntries = 600000;

  struct Entry {
    uint32_t off;
    uint16_t len;
    uint16_t freq;
    uint8_t is_title;
  };
  struct PfxSlot {
    uint32_t tag;
    uint32_t id[3];
  };

  static inline int Unmap(int c) {
    if (c == 'X' || c == '`') c ^= 'X' ^ '`';
    if ((c >= ':' && c <= '?') || (c >= 'J' && c <= 'O')) c ^= 0x70;
    if (c >= '{' && c < 127) c += 'P' - '{';
    else if (c >= 'P' && c < 'T') c -= 'P' - '{';
    return c;
  }

  static inline uint64_t HashBuf(const char* p, size_t n, uint64_t seed = 1469598103934665603ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
      h ^= (unsigned char)p[i];
      h *= 1099511628211ULL;
    }
    return h;
  }

  static inline uint64_t NormKeyHash(const std::string& dec, bool drop_s = false) {
    uint64_t h = 1469598103934665603ULL;
    size_t len = dec.size();
    if (drop_s && len > 2 && (dec.back() == 's' || dec.back() == 'S')) --len;
    int cnt = 0;
    for (size_t i = 0; i < len; ++i) {
      unsigned char ch = (unsigned char)dec[i];
      if (ch >= 'A' && ch <= 'Z') ch = ch - 'A' + 'a';
      if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) {
        h ^= ch;
        h *= 1099511628211ULL;
        ++cnt;
      }
    }
    return cnt >= 2 ? h : 0;
  }

  void IndexPrefix(const char* s, size_t len, uint32_t id) {
    static const size_t kLens[5] = {2, 3, 4, 6, 8};
    uint16_t f = entries_[id].freq;
    uint8_t ist = entries_[id].is_title;
    for (int li = 0; li < 5; ++li) {
      size_t k = kLens[li];
      if (k > len) break;
      uint64_t h = HashBuf(s, k, 0x9e3779b97f4a7c15ULL ^ (uint64_t)k);
      uint32_t slot_idx = (uint32_t)(h & kTabMask);
      uint32_t tag = (uint32_t)(h >> 32);
      if (tag == 0) tag = 1;
      PfxSlot& sl = pfx_tab_[slot_idx];
      if (sl.tag != tag) {
        // Replace slot if empty or if existing entries have lower priority
        if (sl.tag != 0) {
          uint32_t best_old = sl.id[0];
          if (best_old && (entries_[best_old].is_title > ist ||
                           entries_[best_old].freq > f + 2)) {
            continue;
          }
        }
        sl.tag = tag;
        sl.id[0] = id;
        sl.id[1] = 0;
        sl.id[2] = 0;
      } else {
        // Already present?
        if (sl.id[0] == id || sl.id[1] == id || sl.id[2] == id) continue;
        // Insert into empty slot or replace lowest-priority slot
        int dst = -1;
        uint32_t worst_score = 0xFFFFFFFFu;
        for (int j = 0; j < 3; ++j) {
          if (sl.id[j] == 0) { dst = j; break; }
          uint32_t sc = (uint32_t)entries_[sl.id[j]].freq + (entries_[sl.id[j]].is_title ? 4u : 0u);
          if (sc < worst_score) { worst_score = sc; dst = j; }
        }
        uint32_t my_score = (uint32_t)f + (ist ? 4u : 0u);
        if (dst >= 0 && (sl.id[dst] == 0 || my_score > worst_score)) {
          sl.id[dst] = id;
        }
      }
    }
  }

  uint32_t AddTarget(const std::string& raw, bool is_title) {
    if (raw.size() < 2 || raw.size() > 160) return 0;
    uint64_t h = HashBuf(raw.data(), raw.size());
    auto it = exact_map_.find(h);
    if (it != exact_map_.end()) {
      uint32_t id = it->second;
      if (entries_[id].freq < 60000) ++entries_[id].freq;
      if (is_title) entries_[id].is_title = 1;
      IndexPrefix(pool_.data() + entries_[id].off, entries_[id].len, id);
      return id;
    }
    if (!is_title && entries_.size() >= kMaxEntries) return 0;
    uint32_t id = (uint32_t)entries_.size();
    uint32_t off = (uint32_t)pool_.size();
    pool_.insert(pool_.end(), raw.begin(), raw.end());
    entries_.push_back({off, (uint16_t)raw.size(), (uint16_t)(is_title ? 4 : 1),
                        (uint8_t)(is_title ? 1 : 0)});
    exact_map_.emplace(h, id);
    IndexPrefix(pool_.data() + off, raw.size(), id);
    return id;
  }

  void FeedByte(unsigned char stored, bool compute_pred) {
    rule_ = kNone;
    if (in_tail_) return;

    int c = Unmap(stored);
    if (stored != '\n') {
      if (raw_line_.size() < 2048) raw_line_.push_back((char)stored);
    }

    // Minimal WRT decode only for line headers (<title>, revision>, #REDIRECT)
    if (esc_) {
      esc_ = false;
      dec_upper_ = false;
      if (dec_line_.size() < 256 && c != '\n') dec_line_.push_back((char)c);
    } else if (code_len_ > 0) {
      code_[code_len_++] = c;
      if (code_len_ == 2 && c > 0xCF) {
        // wait
      } else {
        unsigned int idx = (code_len_ == 2)
            ? (80 + (code_[0] - 0xD0) * 80 + (code_[1] - 0x80))
            : (3920 + ((code_[0] - 0xF0) * 32 + (code_[1] - 0xD0)) * 80 + (code_[2] - 0x80));
        code_len_ = 0;
        if (idx < words_.size() && dec_line_.size() < 256) {
          const std::string& w = words_[idx];
          for (size_t i = 0; i < w.size() && dec_line_.size() < 256; ++i) {
            char ch = w[i];
            if ((i == 0 && dec_cap_) || dec_upper_) ch = (char)(ch - 'a' + 'A');
            if (i == 0) dec_cap_ = false;
            dec_line_.push_back(ch);
          }
        } else {
          dec_cap_ = false;
        }
      }
    } else if (c == 0x0C) {
      esc_ = true;
    } else if (c == 0x07) {
      dec_upper_ = true;
    } else if (c == 0x40) {
      dec_cap_ = true;
    } else if (c == 0x06) {
      dec_upper_ = false;
    } else if (c >= 0x80) {
      if (c > 0xCF) {
        code_[0] = c; code_len_ = 1;
      } else {
        unsigned int idx = (unsigned int)(c - 0x80);
        if (idx < words_.size() && dec_line_.size() < 256) {
          const std::string& w = words_[idx];
          for (size_t i = 0; i < w.size() && dec_line_.size() < 256; ++i) {
            char ch = w[i];
            if ((i == 0 && dec_cap_) || dec_upper_) ch = (char)(ch - 'a' + 'A');
            if (i == 0) dec_cap_ = false;
            dec_line_.push_back(ch);
          }
        } else {
          dec_cap_ = false;
        }
      }
    } else {
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) dec_upper_ = false;
      if ((dec_cap_ || dec_upper_) && c >= 'a' && c <= 'z') c = (c - 'a') + 'A';
      dec_cap_ = false;
      if (dec_line_.size() < 256 && c != '\n') dec_line_.push_back((char)c);
    }

    if (stored == '\n') {
      if (dec_line_ == "revision>") {
        in_tail_ = true;
        return;
      }
      if (dec_line_.size() > 19 &&
          dec_line_.compare(0, 11, "    <title>") == 0 &&
          dec_line_.compare(dec_line_.size() - 8, 8, "</title>") == 0) {
        cur_art_title_dec_ = dec_line_.substr(11, dec_line_.size() - 19);
        size_t p1 = raw_line_.find('N');
        size_t p2 = raw_line_.rfind('L');
        if (p1 != std::string::npos && p2 != std::string::npos && p2 > p1 + 1) {
          cur_art_title_raw_ = raw_line_.substr(p1 + 1, p2 - p1 - 1);
          uint32_t id = AddTarget(cur_art_title_raw_, true);
          if (id) {
            uint64_t nk = NormKeyHash(cur_art_title_dec_, false);
            if (nk && norm_title_map_.find(nk) == norm_title_map_.end()) {
              norm_title_map_.emplace(nk, id);
            }
          }
        }
      }
      in_bracket_ = 0;
      bracket_run_ = 0;
      in_redir_ = false;
      in_display_ = false;
      cur_link_.clear();
      active_ids_.clear();
      raw_line_.clear();
      dec_line_.clear();
      return;
    }

    // Track '[' (single '[' = wikilink in ready4cmix; '[[' = external link!)
    if (stored == '[') {
      ++bracket_run_;
      if (bracket_run_ == 1) {
        in_bracket_ = 1;
        in_display_ = false;
        cur_link_.clear();
        active_ids_.clear();
        // Check if preceded by #redirect (case-insensitive)
        in_redir_ = CheckRedirTrigger();
        if (in_redir_) {
          InitRedirCandidates();
          if (compute_pred && (mode_ & 1)) PredictTarget(true);
        }
      } else {
        // '[[' external link -> disable wikilink tracking
        in_bracket_ = 0;
        in_redir_ = false;
        active_ids_.clear();
      }
      return;
    } else {
      bracket_run_ = 0;
    }

    if (in_bracket_ == 1) {
      if (stored == ']' || stored == 'Q' || stored == '#') {  // 'Q' = '|'
        if (!in_display_ && cur_link_.size() >= 2) {
          if (in_redir_) {
            prev_redir_raw_ = cur_link_;
            if (mode_ & 4) AddTarget(cur_link_, false);
          } else if (mode_ & 4) {
            // Skip Category:/Image:/interwiki links with ':' ('J') in first 12 bytes
            size_t cp = cur_link_.find('J');
            if (cp == std::string::npos || cp > 12) {
              AddTarget(cur_link_, false);
            }
          }
        }
        if (stored == ']') {
          in_bracket_ = 0;
          in_redir_ = false;
          in_display_ = false;
          cur_link_.clear();
          active_ids_.clear();
        } else {
          in_display_ = true;
          active_ids_.clear();
        }
        return;
      }
      if (!in_display_) {
        if (cur_link_.size() < 160) cur_link_.push_back((char)stored);
        if (compute_pred) {
          if (in_redir_ && (mode_ & 1)) {
            RefreshPrefixCandidates();
            PredictTarget(true);
          } else if (!in_redir_ && (mode_ & 2) && cur_link_.size() >= 2) {
            RefreshPrefixCandidates();
            PredictTarget(false);
          }
        }
      }
    }
  }

  bool CheckRedirTrigger() const {
    // dec_line_ ends with "#redirect [" (case-insensitive, optional spaces)
    if (dec_line_.size() < 10) return false;
    size_t p = dec_line_.size() - 1;  // '['
    while (p > 0 && (dec_line_[p - 1] == ' ' || dec_line_[p - 1] == ':')) --p;
    if (p < 9) return false;
    static const char kRedir[10] = "#redirect";
    for (int i = 0; i < 9; ++i) {
      char ch = dec_line_[p - 9 + i];
      if (ch >= 'A' && ch <= 'Z') ch = ch - 'A' + 'a';
      if (ch != kRedir[i]) return false;
    }
    return true;
  }

  void InitRedirCandidates() {
    active_ids_.clear();
    redir_str_cands_.clear();
    // 1. Normalized own <title> lookup in norm_title_map_
    uint64_t nk = NormKeyHash(cur_art_title_dec_, false);
    if (nk) {
      auto it = norm_title_map_.find(nk);
      if (it != norm_title_map_.end()) {
        // Avoid self-redirect when exact match; still useful if casing differs
        active_ids_.push_back({it->second, 6.0f});
      }
    }
    uint64_t nk_s = NormKeyHash(cur_art_title_dec_, true);
    if (nk_s && nk_s != nk) {
      auto it = norm_title_map_.find(nk_s);
      if (it != norm_title_map_.end()) active_ids_.push_back({it->second, 4.0f});
    }
    // 2. Immediately preceding redirect target
    if (!prev_redir_raw_.empty()) {
      redir_str_cands_.push_back({prev_redir_raw_, 4.5f});
    }
    // 3. Own title raw (case/prefix variant)
    if (!cur_art_title_raw_.empty()) {
      redir_str_cands_.push_back({cur_art_title_raw_, 2.0f});
    }
  }

  void RefreshPrefixCandidates() {
    size_t pos = cur_link_.size();
    if (pos == 2 || pos == 3 || pos == 4 || pos == 6 || pos == 8) {
      uint64_t h = HashBuf(cur_link_.data(), pos, 0x9e3779b97f4a7c15ULL ^ (uint64_t)pos);
      uint32_t tag = (uint32_t)(h >> 32);
      if (tag == 0) tag = 1;
      const PfxSlot& sl = pfx_tab_[(uint32_t)(h & kTabMask)];
      if (sl.tag == tag) {
        for (int j = 0; j < 3; ++j) {
          uint32_t id = sl.id[j];
          if (!id) continue;
          bool dup = false;
          for (const auto& ac : active_ids_) {
            if (ac.id == id) { dup = true; break; }
          }
          if (!dup && active_ids_.size() < 16) {
            const Entry& e = entries_[id];
            float w = (float)e.freq * (e.is_title ? (in_redir_ ? 4.0f : 1.5f) : 1.0f);
            if (w > 200.0f) w = 200.0f;
            active_ids_.push_back({id, w});
          }
        }
      }
    }
  }

  void PredictTarget(bool is_redir) {
    size_t pos = cur_link_.size();
    float w[256] = {};
    float sum_w = 0.0f;

    for (const auto& ac : active_ids_) {
      const Entry& e = entries_[ac.id];
      const char* s = pool_.data() + e.off;
      if (pos <= e.len && memcmp(s, cur_link_.data(), pos) == 0) {
        if (pos == e.len) {
          if (is_redir) {
            w[']'] += ac.w * 2.0f;
            sum_w += ac.w * 2.0f;
          } else {
            w[']'] += ac.w * 1.4f;
            w['Q'] += ac.w * 0.6f;  // '|'
            sum_w += ac.w * 2.0f;
          }
        } else {
          unsigned char nxt = (unsigned char)s[pos];
          w[nxt] += ac.w;
          sum_w += ac.w;
        }
      }
    }

    if (is_redir) {
      for (const auto& sc : redir_str_cands_) {
        if (pos <= sc.s.size() && memcmp(sc.s.data(), cur_link_.data(), pos) == 0) {
          if (pos == sc.s.size()) {
            w[']'] += sc.w * 1.5f;
            sum_w += sc.w * 1.5f;
          } else {
            unsigned char nxt = (unsigned char)sc.s[pos];
            w[nxt] += sc.w;
            sum_w += sc.w;
          }
        }
      }
    }

    if (sum_w <= 0.0f) return;

    float esc;
    if (is_redir) {
      esc = (pos == 0) ? (sum_w * 2.5f) : ((pos < 3) ? (sum_w * 0.35f) : (sum_w * 0.08f));
    } else {
      esc = (pos == 2) ? (sum_w * 0.90f) : ((pos < 5) ? (sum_w * 0.30f) : (sum_w * 0.12f));
    }
    float per_b = esc / 256.0f;
    float tot = esc + sum_w;
    float inv = 1.0f / tot;
    for (int b = 0; b < 256; ++b) probs_[b] = (w[b] + per_b) * inv;
    rule_ = is_redir ? (pos == 0 ? kRedir0 : (pos < 3 ? kRedirShort : kRedirLong))
                     : (pos < 4 ? kLinkShort : kLinkLong);
  }

  struct ActiveCand { uint32_t id; float w; };
  struct StrCand { std::string s; float w; };

  unsigned int mode_ = 0;
  std::vector<std::string> words_;
  bool esc_ = false;
  int code_len_ = 0;
  int code_[3] = {};
  bool dec_upper_ = false;
  bool dec_cap_ = false;
  std::string dec_line_, raw_line_;
  bool in_tail_ = false;

  int in_bracket_ = 0;
  int bracket_run_ = 0;
  bool in_redir_ = false;
  bool in_display_ = false;
  std::string cur_link_;
  std::string cur_art_title_raw_, cur_art_title_dec_;
  std::string prev_redir_raw_;

  std::vector<char> pool_;
  std::vector<Entry> entries_;
  std::unordered_map<uint64_t, uint32_t> exact_map_;
  std::unordered_map<uint64_t, uint32_t> norm_title_map_;
  std::vector<PfxSlot> pfx_tab_;

  std::vector<ActiveCand> active_ids_;
  std::vector<StrCand> redir_str_cands_;

  int rule_ = kNone;
  float probs_[256] = {};
};

#endif
