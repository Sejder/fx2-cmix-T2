#ifndef TAIL_MODEL_H
#define TAIL_MODEL_H

// Strictly causal cross-section & tail model for hdr.txt and lang.txt
// (dev experiment, enabled via CMIX_HDR / CMIX_LANG bitmasks; zero default diff).
//
// Zero libm transcendentals (uses closed-form rational CDF F(x)=0.5+0.5*u/(1+|u|)),
// deterministic across Intel & AMD, ~22 MB RAM, <0.2% full-file runtime.
//
// CMIX_HDR bitmask:
//   1: username -> uid exact online map (0 conflicts across all 205,397 recs)
//   2: rev_id -> timestamp online std::map bracket + rational CDF (smooth regime)
//   4: page_id -> rev_id online std::map bracket + rational CDF (old imported regime)
//   8: cross-section (comment_hash, minor) from main.txt -> contributor + timestamp
//  16: cross-section (comment_hash, minor) -> smooth rev_id clustering
//
// CMIX_LANG bitmask:
//   1: within-block repeated target & prefix match (strictly beyond [xx:=])
//   2: cross-section English <title> -> exact / stripped-paren / city-paren / prefix
//   4: strictly beyond [xx:=] mode for bit 2 (suppress exact pos==0 title copy)
//   8: online bilingual first-word translation (code, eng_w0)->for_w0 + title-word-in-target

#if defined(CMIX_COMBO) && !defined(CMIX_DEV)
#define TAIL_FIXED_MODES
#endif
#ifndef CMIX_LANG_DEFAULT
#define CMIX_LANG_DEFAULT 187  // lang-tail model mode under CMIX_COMBO (bits 1+2+8+16+32+128)
#endif
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

class TailModel {
 public:
  enum Rule {
    kNone = 0,
    kHdrUid = 1,
    kHdrTsRid = 2,
    kHdrOldRid = 3,
    kHdrContrib = 4,
    kHdrTsSig = 5,
    kLangBlkRep = 6,
    kLangEngTitle = 7,
    kHdrRidSig = 8,
    kLangBiling = 9,
    kNumRules = 10
  };

#ifdef TAIL_FIXED_MODES
  // release with CMIX_COMBO: modes are compile-time constants, so the unused
  // (lang) paths fold away
  TailModel(unsigned int, unsigned int) { Reset(); }
#else
  TailModel(unsigned int hdr_mode, unsigned int lang_mode)
      : hdr_mode_(hdr_mode), lang_mode_(lang_mode) {
    Reset();
  }
#endif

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
    prev_dec_line_.clear();

    in_hdr_ = false;
    in_lang_ = false;
    in_contrib_ = false;
    contrib_line_no_ = 0;
    hdr_field_ = 0;
    hdr_rec_idx_ = 0;
    cur_pid_ = 0;
    cur_rid_ = 0;
    cur_user_hash_ = 0;
    cur_sig_ = 0;
    uid_hits_ = 0;
    uid_misses_ = 0;
    old_rid_hits_ = 0;
    old_rid_tot_ = 0;
    max_nonmono_rid_ = 0;
    memset(rid_bkt_ok_, 0, sizeof(rid_bkt_ok_));
    memset(rid_bkt_bad_, 0, sizeof(rid_bkt_bad_));

    // main.txt tracking
    art_has_minor_ = false;
    art_com_raw_.clear();
    art_title_raw_.clear();
    art_title_dec_.clear();
    art_in_text_ = false;
    art_saw_close_text_ = false;
    art_text_lines_ = 0;
    art_sigs_.clear();
    lang_titles_.clear();

    // hdr maps
    u2id_.clear();
    rid_ts_.clear();
    pid_oldrid_.clear();
    sig_contrib_.clear();
    sig_ts_.clear();
    sig_rid_.clear();

    // lang state
    lang_blk_idx_ = 0;
    lang_in_tgt_ = false;
    lang_cur_code_.clear();
    lang_cur_tgt_.clear();
    lang_blk_tgts_.clear();
    lang_eng_cands_.clear();
    lang_eng_words_.clear();
    lang_eng_w0_.clear();
    lang_eng_w01_.clear();
    lang_eng_wlast_.clear();
    lang_eng_paren_.clear();
    biling_w0_.clear();
    biling_w01_.clear();
    biling_last_.clear();
    biling_last2last_.clear();
    biling_paren_.clear();
    lang_streak_ = 0;

    rule_ = kNone;
    memset(probs_, 0, sizeof(probs_));
  }

  size_t num_art_sigs() const { return art_sigs_.size(); }
  size_t num_lang_titles() const { return lang_titles_.size(); }
  size_t num_hdr_recs() const { return hdr_rec_idx_; }
  size_t num_lang_blks() const { return lang_blk_idx_; }

  // Strictly causal priming from prefix bytes [0..n) before CMIX_SKIP.
  void PrimeByte(unsigned char stored) {
    FeedByte(stored, false);
  }

  // Called once per completed stored byte during coding.
  void ByteUpdate(unsigned char stored) {
    FeedByte(stored, true);
  }

  int rule() const { return rule_; }
  const float* probs() const { return probs_; }

 private:
  static inline int Unmap(int c) {
    if (c == 'X' || c == '`') c ^= 'X' ^ '`';
    if ((c >= ':' && c <= '?') || (c >= 'J' && c <= 'O')) c ^= 0x70;
    if (c >= '{' && c < 127) c += 'P' - '{';
    else if (c >= 'P' && c < 'T') c -= 'P' - '{';
    return c;
  }

  static inline unsigned char MapAscii(int c) {
    return (unsigned char)Unmap(c);  // involution
  }

  static inline uint64_t HashBytes(const std::string& s, uint64_t seed = 1469598103934665603ULL) {
    uint64_t h = seed;
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
    return h;
  }

  // Closed-form zero-libm rational CDF: F(x) = 0.5 + 0.5 * u / (1 + |u|)
  static inline double RCdf(double x, double mu, double sig) {
    double u = (x - mu) / sig;
    double au = u < 0.0 ? -u : u;
    return 0.5 + 0.5 * (u / (1.0 + au));
  }

  static inline double IntervalMass(double a, double b, double lo, double hi,
                                    double mu, double sig, double p_in,
                                    double sig_wide) {
    double a0 = a - 0.5, b0 = b + 0.5;
    double clo = lo - 0.5, chi = hi + 0.5;
    double m_in = 0.0;
    double denom = RCdf(chi, mu, sig) - RCdf(clo, mu, sig);
    if (denom > 1e-12) {
      double aa = a0 > clo ? a0 : clo;
      double bb = b0 < chi ? b0 : chi;
      if (bb > aa) {
        m_in = (RCdf(bb, mu, sig) - RCdf(aa, mu, sig)) / denom;
      }
    }
    double m_out = RCdf(b0, mu, sig_wide) - RCdf(a0, mu, sig_wide);
    return p_in * m_in + (1.0 - p_in) * m_out;
  }

  // Sum mass over all integer intervals [v*10^k, v*10^k + 10^k - 1] <= max_v
  // mapped to [base + a*scale, base + (b+1)*scale - 1].
  static double PrefixIntMass(const std::string& pfx, long long max_v,
                              double base, double scale,
                              double lo, double hi, double mu, double sig,
                              double p_in, double sig_wide) {
    if (pfx.empty()) {
      return IntervalMass(base, base + (max_v + 1) * scale - 1.0,
                          lo, hi, mu, sig, p_in, sig_wide);
    }
    if (pfx == "0") {
      return IntervalMass(base, base + scale - 1.0,
                          lo, hi, mu, sig, p_in, sig_wide);
    }
    long long v = 0;
    for (char ch : pfx) v = v * 10 + (ch - '0');
    if (v > max_v) return 0.0;
    double m = 0.0;
    long long a = v, b = v;
    while (a <= max_v) {
      long long bb = b < max_v ? b : max_v;
      m += IntervalMass(base + a * scale, base + (bb + 1) * scale - 1.0,
                        lo, hi, mu, sig, p_in, sig_wide);
      if (a > max_v / 10) break;
      a = a * 10;
      b = b * 10 + 9;
    }
    return m;
  }

  void FeedByte(unsigned char stored, bool compute_pred) {
    rule_ = kNone;
    // Update WRT decoder + raw_line_ / dec_line_
    int c = Unmap(stored);
    if (stored != '\n') {
      if (raw_line_.size() < 4096) raw_line_.push_back((char)stored);
    }

    if (esc_) {
      esc_ = false;
      dec_upper_ = false;
      AppendDec((char)c);
    } else if (code_len_ > 0) {
      code_[code_len_++] = c;
      if (code_len_ == 2 && c > 0xCF) {
        // wait for 3rd byte
      } else {
        unsigned int idx;
        if (code_len_ == 2) {
          idx = 80 + (code_[0] - 0xD0) * 80 + (code_[1] - 0x80);
        } else {
          idx = 3920 + ((code_[0] - 0xF0) * 32 + (code_[1] - 0xD0)) * 80 +
                (code_[2] - 0x80);
        }
        code_len_ = 0;
        if (idx < words_.size()) {
          const std::string& w = words_[idx];
          for (size_t i = 0; i < w.size(); ++i) {
            char ch = w[i];
            if ((i == 0 && dec_cap_) || dec_upper_) ch = (char)(ch - 'a' + 'A');
            if (i == 0) dec_cap_ = false;
            AppendDec(ch);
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
        code_[0] = c;
        code_len_ = 1;
      } else {
        unsigned int idx = (unsigned int)(c - 0x80);
        if (idx < words_.size()) {
          const std::string& w = words_[idx];
          for (size_t i = 0; i < w.size(); ++i) {
            char ch = w[i];
            if ((i == 0 && dec_cap_) || dec_upper_) ch = (char)(ch - 'a' + 'A');
            if (i == 0) dec_cap_ = false;
            AppendDec(ch);
          }
        } else {
          dec_cap_ = false;
        }
      }
    } else {
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
        dec_upper_ = false;
      }
      if (dec_cap_ || dec_upper_) {
        if (c >= 'a' && c <= 'z') c = (c - 'a') + 'A';
      }
      dec_cap_ = false;
      AppendDec((char)c);
    }

    // Track lang.txt mid-line target bytes
    if (in_lang_) {
      if (stored == '\n') {
        OnLangLineEnd();
      } else if (!lang_in_tgt_) {
        // '[' is 0x5b, ':' is stored as 'J' (0x4a)
        if (!raw_line_.empty() && raw_line_[0] == '[' && stored == 'J' &&
            raw_line_.size() >= 3 && raw_line_.size() <= 16) {
          lang_in_tgt_ = true;
          lang_cur_code_ = raw_line_.substr(1, raw_line_.size() - 2);
          lang_cur_tgt_.clear();
        }
      } else {
        lang_cur_tgt_.push_back((char)stored);
        if (stored == ']') {
          // Stop target prediction once ']' closes the link (avoid predicting </text>)
          lang_in_tgt_ = false;
        }
      }
      if (compute_pred && lang_mode_ && lang_in_tgt_) {
        PredictLang();
      }
      if (stored == '\n') {
        raw_line_.clear();
        dec_line_.clear();
      }
      return;
    }

    if (stored == '\n') {
      OnLineEnd();
      prev_dec_line_ = dec_line_;
      raw_line_.clear();
      dec_line_.clear();
      if (compute_pred) {
        if (in_hdr_ && hdr_mode_) PredictHdr();
        else if (in_lang_ && lang_mode_ && lang_in_tgt_) PredictLang();
      }
      return;
    }

    // Mid-line triggers inside hdr.txt
    if (in_hdr_) {
      // Detect tag completion at '>' (stored 'N')
      if (stored == 'N' && hdr_field_ == 0) {
        if (in_contrib_ && contrib_line_no_ == 1 && dec_line_ == "id>") {
          hdr_field_ = 1;  // user uid value starts now
          hdr_val_.clear();
          hdr_val_raw_.clear();
        } else if (!in_contrib_ && dec_line_ == "id>") {
          hdr_field_ = 2;  // rev_id value starts now
          hdr_val_.clear();
          hdr_val_raw_.clear();
        } else if (!in_contrib_ && dec_line_ == "timestamp>") {
          hdr_field_ = 3;  // timestamp value starts now
          hdr_val_.clear();
          hdr_val_raw_.clear();
        }
      } else if (hdr_field_ >= 1 && hdr_field_ <= 3) {
        hdr_val_.push_back((char)c);
        hdr_val_raw_.push_back((char)stored);
      } else if (in_contrib_ && contrib_line_no_ == 0) {
        // Track contributor line 1 raw bytes (username>... or ip>...)
        hdr_val_raw_.push_back((char)stored);
      }
      if (compute_pred && hdr_mode_) PredictHdr();
    }
  }

  void AppendDec(char ch) {
    if (ch == '\n') return;
    if (dec_line_.size() < 4096) dec_line_.push_back(ch);
  }

  void OnLineEnd() {
    // Check transition from main -> hdr
    if (!in_hdr_ && !in_lang_) {
      if (dec_line_ == "revision>") {
        in_hdr_ = true;
        // Parse previous line's >piddelta if present
        if (!prev_dec_line_.empty() && prev_dec_line_[0] == '>') {
          cur_pid_ += (int32_t)strtol(prev_dec_line_.c_str() + 1, nullptr, 10);
        }
        cur_sig_ = (hdr_rec_idx_ < art_sigs_.size()) ? art_sigs_[hdr_rec_idx_] : 0;
        in_contrib_ = false;
        hdr_field_ = 0;
        return;
      }
      // Direct entry into lang.txt (only when started mid-lang via CMIX_SKIP
      // without seeing main.txt articles): require 5 consecutive lang/end-text lines
      // and zero articles seen so far.
      if (art_sigs_.empty() && lang_titles_.empty() && lang_mode_) {
        bool is_ll = (dec_line_ == "</text>");
        if (!is_ll && !raw_line_.empty() && raw_line_[0] == '[' &&
            raw_line_.back() == ']') {
          size_t cp = raw_line_.find('J');
          if (cp >= 2 && cp <= 14) {
            is_ll = true;
            for (size_t i = 1; i < cp; ++i) {
              char ch = raw_line_[i];
              if (!((ch >= 'a' && ch <= 'z') || ch == '-' || (unsigned char)ch >= 0x80)) {
                is_ll = false; break;
              }
            }
          }
        }
        if (is_ll) {
          if (++lang_streak_ >= 5) {
            in_lang_ = true;
            lang_blk_tgts_.clear();
            LoadEngLangCands();
            return;
          }
        } else {
          lang_streak_ = 0;
        }
      }
      OnMainLineEnd();
      return;
    }

    // Inside hdr.txt
    if (in_hdr_) {
      // Transition from hdr -> lang happens strictly outside contributor>
      if (!in_contrib_ && !raw_line_.empty() && raw_line_[0] == '[' &&
          raw_line_.back() == ']' && raw_line_.find('J') != std::string::npos) {
        in_hdr_ = false;
        in_lang_ = true;
        lang_blk_idx_ = 0;
        lang_blk_tgts_.clear();
        size_t cp = raw_line_.find('J');
        lang_blk_tgts_.push_back(raw_line_.substr(cp + 1));
        LoadEngLangCands();
        return;
      }
      OnHdrLineEnd();
    }
  }

  void OnMainLineEnd() {
    // Track <page>, <title>, <minor, <comment>, <text, </text>, </revision>
    if (dec_line_ == "  <page>") {
      art_has_minor_ = false;
      art_com_raw_.clear();
      art_title_raw_.clear();
      art_title_dec_.clear();
      art_in_text_ = false;
      art_saw_close_text_ = false;
      art_text_lines_ = 0;
      return;
    }
    if (dec_line_.size() > 19 && dec_line_.compare(0, 11, "    <title>") == 0 &&
        dec_line_.compare(dec_line_.size() - 8, 8, "</title>") == 0) {
      art_title_dec_ = dec_line_.substr(11, dec_line_.size() - 19);
      // Extract raw WRT bytes between first '>' ('N') and last '<' ('L')
      size_t p1 = raw_line_.find('N');
      size_t p2 = raw_line_.rfind('L');
      if (p1 != std::string::npos && p2 != std::string::npos && p2 > p1 + 1) {
        art_title_raw_ = raw_line_.substr(p1 + 1, p2 - p1 - 1);
      }
      return;
    }
    if (!art_in_text_) {
      if (dec_line_.compare(0, 12, "      <minor") == 0) {
        art_has_minor_ = true;
        return;
      }
      if (dec_line_.compare(0, 15, "      <comment>") == 0) {
        size_t p1 = raw_line_.find('N');
        size_t p2 = raw_line_.rfind('L');
        if (p1 != std::string::npos && p2 != std::string::npos && p2 > p1 + 1) {
          art_com_raw_ = raw_line_.substr(p1 + 1, p2 - p1 - 1);
        }
        return;
      }
      if (dec_line_.find("<text") != std::string::npos) {
        if (dec_line_.find("<text xml:space=\"preserve\" />") == std::string::npos) {
          art_in_text_ = true;
          art_text_lines_ = 0;  // lnu - f starts at 0 on <text line
          if (dec_line_.find("</text>") != std::string::npos) {
            art_saw_close_text_ = true;
          }
        }
        return;
      }
    } else {
      ++art_text_lines_;
      if (dec_line_.find("</text>") != std::string::npos) {
        art_saw_close_text_ = true;
      }
    }
    if (dec_line_ == "    </revision>") {
      if (hdr_mode_ & (8 | 16)) {
        uint64_t sig = 0;
        if (!art_com_raw_.empty()) {
          sig = HashBytes(art_com_raw_, art_has_minor_ ? 0x9e3779b97f4a7c15ULL
                                                       : 0x517cc1b727220a95ULL);
          if (sig == 0) sig = 1;
        }
        art_sigs_.push_back(sig);
      }
      if ((lang_mode_ & (2 | 8)) && art_in_text_ && !art_saw_close_text_ &&
          art_text_lines_ >= 4) {
        lang_titles_.push_back({art_title_raw_, art_title_dec_});
      }
      art_in_text_ = false;
    }
  }

  void OnHdrLineEnd() {
    if (!in_contrib_) {
      if (!dec_line_.empty() && dec_line_[0] == '>') {
        cur_pid_ += (int32_t)strtol(dec_line_.c_str() + 1, nullptr, 10);
      } else if (dec_line_ == "revision>") {
        cur_sig_ = (hdr_rec_idx_ < art_sigs_.size()) ? art_sigs_[hdr_rec_idx_] : 0;
      } else if (hdr_field_ == 2) {
        // Completed rev_id
        cur_rid_ = (uint32_t)strtoul(hdr_val_.c_str(), nullptr, 10);
        // Update old_rid bracket stats & pid_oldrid_ map
        if (hdr_mode_ & 4) {
          bool is_old = (cur_rid_ <= max_nonmono_rid_ + 20000);
          if (!is_old && pid_oldrid_.empty() && cur_rid_ < 16500000) is_old = true;
          if (have_old_rid_pred_) {
            ++old_rid_tot_;
            if (cur_rid_ >= pred_r0_ && cur_rid_ <= pred_r1_) ++old_rid_hits_;
          }
          if (is_old) {
            pid_oldrid_[cur_pid_] = cur_rid_;
          }
        }
        // Update smooth comment -> rev_id clustering
        if ((hdr_mode_ & 16) && cur_sig_ != 0 && cur_rid_ > 16200000) {
          auto& sr = sig_rid_[cur_sig_];
          if (sr.cnt > 0) {
            uint32_t diff = cur_rid_ > sr.last_rid ? (cur_rid_ - sr.last_rid)
                                                   : (sr.last_rid - cur_rid_);
            if (diff <= 100000) ++sr.close_hits;
          }
          sr.last_rid = cur_rid_;
          ++sr.cnt;
        }
      } else if (hdr_field_ == 3) {
        // Completed timestamp>YYddd:sssss
        int32_t tsec = ParseTs(hdr_val_);
        if (tsec >= 0) {
          // Check monotonicity in rid_ts_ before inserting
          unsigned int b = (cur_rid_ >> 18) & 255;
          bool mono = true;
          auto it_hi = rid_ts_.lower_bound(cur_rid_);
          if (it_hi != rid_ts_.end() && tsec > it_hi->second + 600) mono = false;
          if (it_hi != rid_ts_.begin()) {
            auto it_lo = std::prev(it_hi);
            if (tsec < it_lo->second - 600) mono = false;
          }
          if (mono) {
            if (rid_bkt_ok_[b] < 65000) ++rid_bkt_ok_[b];
          } else {
            if (rid_bkt_bad_[b] < 65000) ++rid_bkt_bad_[b];
            if (cur_rid_ < 20000000 && cur_rid_ > max_nonmono_rid_) {
              max_nonmono_rid_ = cur_rid_;
            }
          }
          // Record in pid_oldrid_ if this bucket is clearly non-monotone
          if ((hdr_mode_ & 4) && (!mono || cur_rid_ <= max_nonmono_rid_ + 20000)) {
            pid_oldrid_[cur_pid_] = cur_rid_;
          }
          rid_ts_[cur_rid_] = tsec;
          if ((hdr_mode_ & 8) && cur_sig_ != 0) {
            auto& st = sig_ts_[cur_sig_];
            if (st.cnt == 0) { st.min_t = st.max_t = st.last_t = tsec; }
            else {
              if (tsec < st.min_t) st.min_t = tsec;
              if (tsec > st.max_t) st.max_t = tsec;
              st.last_t = tsec;
            }
            ++st.cnt;
          }
        }
      } else if (dec_line_ == "contributor>") {
        in_contrib_ = true;
        contrib_line_no_ = 0;
        hdr_val_raw_.clear();
      }
    } else {
      if (dec_line_ == "/contributor>") {
        in_contrib_ = false;
        contrib_line_no_ = 0;
        ++hdr_rec_idx_;
      } else if (contrib_line_no_ == 0) {
        // Finished contributor line 1 (username>... or ip>...)
        cur_user_hash_ = HashBytes(raw_line_);
        if ((hdr_mode_ & 8) && cur_sig_ != 0) {
          std::string full_line = raw_line_ + '\n';
          UpdateSigContrib(cur_sig_, full_line);
        }
        contrib_line_no_ = 1;
        hdr_val_raw_.clear();
      } else if (contrib_line_no_ == 1 && hdr_field_ == 1) {
        // Finished user uid line (id>NNN)
        std::string uid_raw = hdr_val_raw_ + '\n';
        auto it = u2id_.find(cur_user_hash_);
        if (it != u2id_.end()) {
          if (it->second == uid_raw) ++uid_hits_;
          else { ++uid_misses_; it->second = uid_raw; }
        } else {
          u2id_.emplace(cur_user_hash_, std::move(uid_raw));
        }
        contrib_line_no_ = 2;
      }
    }
    hdr_field_ = 0;
    have_old_rid_pred_ = false;
  }

  static int32_t ParseTs(const std::string& s) {
    size_t cp = s.find(':');
    if (cp == std::string::npos || cp < 3) return -1;
    int y = (s[0] - '0') * 10 + (s[1] - '0');
    int d = (int)strtol(s.c_str() + 2, nullptr, 10);
    int sec = (int)strtol(s.c_str() + cp + 1, nullptr, 10);
    if (y < 0 || y > 20 || d < 0 || d > 372 || sec < 0 || sec >= 86400) return -1;
    return (y * 372 + d) * 86400 + sec;
  }

  void PredictHdr() {
    rule_ = kNone;
    // Rule 1: username -> uid (exact stored bytes after "id>")
    if ((hdr_mode_ & 1) && in_contrib_ && hdr_field_ == 1) {
      auto it = u2id_.find(cur_user_hash_);
      if (it != u2id_.end()) {
        const std::string& exp = it->second;
        size_t pos = hdr_val_raw_.size();
        if (pos < exp.size() &&
            memcmp(exp.data(), hdr_val_raw_.data(), pos) == 0) {
          float p_hit = (float)(uid_hits_ + 20) / (float)(uid_hits_ + uid_misses_ + 22);
          if (p_hit > 0.9995f) p_hit = 0.9995f;
          SetSingleByteDist((unsigned char)exp[pos], p_hit);
          rule_ = kHdrUid;
          return;
        }
      }
      return;
    }

    // Rule 4: cross-section comment_hash -> contributor line 1
    if ((hdr_mode_ & 8) && in_contrib_ && contrib_line_no_ == 0 && cur_sig_ != 0) {
      auto it = sig_contrib_.find(cur_sig_);
      if (it != sig_contrib_.end()) {
        const SigContrib& sc = it->second;
        size_t pos = hdr_val_raw_.size();
        if (sc.tot >= 2 && sc.cnt1 * 2 >= sc.tot) {
          bool m1 = (sc.cnt1 >= 2 && pos < sc.c1.size() &&
                     memcmp(sc.c1.data(), hdr_val_raw_.data(), pos) == 0);
          bool m2 = (sc.cnt2 >= 2 && pos < sc.c2.size() &&
                     memcmp(sc.c2.data(), hdr_val_raw_.data(), pos) == 0);
          if (m1 || m2) {
            // Only boost continuation probability AFTER the first byte past '>' ('N')
            // because all username> lines share the same 3-byte prefix "username>"!
            size_t gt_pos = hdr_val_raw_.find('N');
            bool verified = (gt_pos != std::string::npos && pos > gt_pos + 1);
            float p1 = m1 ? (verified ? 0.97f : ((float)sc.cnt1 / (float)(sc.tot + 2))) : 0.0f;
            float p2 = m2 ? (verified ? (m1 ? 0.02f : 0.93f) : ((float)sc.cnt2 / (float)(sc.tot + 2))) : 0.0f;
            float sum_m = p1 + p2;
            if (sum_m > 0.995f) {
              float s = 0.995f / sum_m;
              p1 *= s; p2 *= s; sum_m = 0.995f;
            }
            if (sum_m >= 0.45f) {
              float rem = (1.0f - sum_m) / 256.0f;
              for (int b = 0; b < 256; ++b) probs_[b] = rem;
              if (m1) probs_[(unsigned char)sc.c1[pos]] += p1;
              if (m2) probs_[(unsigned char)sc.c2[pos]] += p2;
              rule_ = kHdrContrib;
              return;
            }
          }
        }
      }
      return;
    }

    // Rule 2: rid -> timestamp (online std::map bracket + closed-form rational CDF)
    if ((hdr_mode_ & 2) && !in_contrib_ && hdr_field_ == 3) {
      unsigned int b = (cur_rid_ >> 18) & 255;
      bool smooth = (rid_bkt_ok_[b] >= 4 && rid_bkt_ok_[b] >= rid_bkt_bad_[b] * 6);
      if (smooth) {
        auto it_hi = rid_ts_.lower_bound(cur_rid_);
        if (it_hi != rid_ts_.end() && it_hi != rid_ts_.begin()) {
          auto it_lo = std::prev(it_hi);
          uint32_t r0 = it_lo->first, r1 = it_hi->first;
          int32_t t0 = it_lo->second, t1 = it_hi->second;
          bool ok = (r1 > r0 && t0 <= t1 && (t1 - t0) <= 30 * 86400);
          if (ok && it_lo != rid_ts_.begin()) {
            if (std::prev(it_lo)->second > t0 + 3600) ok = false;
          }
          if (ok) {
            auto it_hi2 = std::next(it_hi);
            if (it_hi2 != rid_ts_.end() && it_hi2->second < t1 - 3600) ok = false;
          }
          if (ok) {
            double mu = t0 + (double)(t1 - t0) * (double)(cur_rid_ - r0) / (double)(r1 - r0);
            double sig = (double)(t1 - t0) * 0.25;
            if (sig < 20.0) sig = 20.0;
            if (FillTsProbs(hdr_val_, t0, t1, mu, sig, 0.996)) {
              rule_ = kHdrTsRid;
              return;
            }
          }
        }
      }
      // Fallback Rule 5: comment_hash -> timestamp for old / non-smooth records!
      if ((hdr_mode_ & 8) && cur_sig_ != 0) {
        auto it = sig_ts_.find(cur_sig_);
        if (it != sig_ts_.end() && it->second.cnt >= 2) {
          const SigTs& st = it->second;
          int32_t span = st.max_t - st.min_t;
          if (span >= 0 && span <= 14 * 86400) {
            double sig = span * 0.25;
            if (sig < 60.0) sig = 60.0;
            if (FillTsProbs(hdr_val_, st.min_t, st.max_t, (double)st.last_t, sig, 0.90)) {
              rule_ = kHdrTsSig;
              return;
            }
          }
        }
      }
      return;
    }

    // Rule 3: page_id -> old_rid (online std::map bracket + closed-form rational CDF)
    if ((hdr_mode_ & 4) && !in_contrib_ && hdr_field_ == 2 && pid_oldrid_.size() >= 8) {
      auto it_hi = pid_oldrid_.lower_bound(cur_pid_);
      if (it_hi != pid_oldrid_.end() && it_hi != pid_oldrid_.begin()) {
        auto it_lo = std::prev(it_hi);
        int32_t p0 = it_lo->first, p1 = it_hi->first;
        uint32_t r0 = it_lo->second, r1 = it_hi->second;
        if (p1 > p0 && r1 >= r0 && (r1 - r0) <= 50000) {
          have_old_rid_pred_ = true;
          pred_r0_ = r0;
          pred_r1_ = r1;
          // Check if current prefix can still land inside [r0, r1]
          double mu = r0 + (double)(r1 - r0) * (double)(cur_pid_ - p0) / (double)(p1 - p0);
          double sig = (double)(r1 - r0) * 0.25;
          if (sig < 4.0) sig = 4.0;
          // At prefix len < 2, weight by empirical probability of old regime;
          // once prefix len >= 2 matches [r0, r1] (e.g. "15" or "160"), high confidence!
          double p_in;
          if (hdr_val_.size() < 2) {
            p_in = (double)(old_rid_hits_ + 10) / (double)(old_rid_tot_ + 30);
            if (p_in < 0.05) return;
          } else {
            // Verify prefix still overlaps [r0, r1]
            double ov = PrefixIntMass(hdr_val_, 50000000LL, 0.0, 1.0,
                                      (double)r0, (double)r1, mu, sig, 1.0, 1e9);
            if (ov < 1e-6) return;  // not in old regime (e.g. "37...")
            p_in = (hdr_val_.size() >= 3) ? 0.996 : 0.92;
          }
          if (FillRidProbs(hdr_val_, r0, r1, mu, sig, p_in)) {
            rule_ = kHdrOldRid;
            return;
          }
        }
      }
    }

    // Rule 8: comment_hash -> smooth rev_id clustering (bot/batch edits)
    if ((hdr_mode_ & 16) && !in_contrib_ && hdr_field_ == 2 && cur_sig_ != 0) {
      auto it = sig_rid_.find(cur_sig_);
      if (it != sig_rid_.end() && it->second.cnt >= 2 &&
          it->second.close_hits * 3 >= it->second.cnt) {
        const SigRid& sr = it->second;
        uint32_t r0 = sr.last_rid > 100000 ? sr.last_rid - 100000 : 0;
        uint32_t r1 = sr.last_rid + 100000;
        double p_in = (double)(sr.close_hits + 1) / (double)(sr.cnt + 2);
        if (p_in > 0.92) p_in = 0.92;
        if (hdr_val_.size() >= 2) {
          double ov = PrefixIntMass(hdr_val_, 50000000LL, 0.0, 1.0,
                                    (double)r0, (double)r1, (double)sr.last_rid,
                                    25000.0, 1.0, 1e9);
          if (ov < 1e-6) return;
          p_in = (hdr_val_.size() >= 3) ? 0.96 : 0.88;
        }
        if (FillRidProbs(hdr_val_, r0, r1, (double)sr.last_rid, 25000.0, p_in)) {
          rule_ = kHdrRidSig;
          return;
        }
      }
    }
  }

  bool FillTsProbs(const std::string& pfx, int32_t lo, int32_t hi,
                   double mu, double sig, double p_in) {
    double sig_wide = sig * 10.0;
    if (sig_wide < 86400.0) sig_wide = 86400.0;
    double raw[256] = {};
    double tot = 0.0;
    size_t cp = pfx.find(':');
    if (cp == std::string::npos) {
      size_t L = pfx.size();
      if (L == 0) {
        for (int d = 0; d < 10; ++d) {
          double y0 = d * 10, y1 = d * 10 + 9;
          double m = IntervalMass(y0 * 372.0 * 86400.0, (y1 + 1.0) * 372.0 * 86400.0 - 1.0,
                                  lo, hi, mu, sig, p_in, sig_wide);
          raw['0' + d] = m; tot += m;
        }
      } else if (L == 1) {
        int d0 = pfx[0] - '0';
        for (int d = 0; d < 10; ++d) {
          double y = d0 * 10 + d;
          double m = IntervalMass(y * 372.0 * 86400.0, (y + 1.0) * 372.0 * 86400.0 - 1.0,
                                  lo, hi, mu, sig, p_in, sig_wide);
          raw['0' + d] = m; tot += m;
        }
      } else {
        int y = (pfx[0] - '0') * 10 + (pfx[1] - '0');
        std::string dp = pfx.substr(2);
        double base = (double)y * 372.0 * 86400.0;
        if (!dp.empty()) {
          int dv = (int)strtol(dp.c_str(), nullptr, 10);
          if (dv >= 0 && dv <= 371) {
            double m = IntervalMass(base + dv * 86400.0, base + (dv + 1) * 86400.0 - 1.0,
                                    lo, hi, mu, sig, p_in, sig_wide);
            raw[(unsigned char)'J'] = m; tot += m;  // ':' is stored as 'J'
          }
        }
        if (dp != "0") {
          for (int d = 0; d < 10; ++d) {
            std::string np = dp + (char)('0' + d);
            double m = PrefixIntMass(np, 371, base, 86400.0, lo, hi, mu, sig, p_in, sig_wide);
            raw['0' + d] = m; tot += m;
          }
        }
      }
    } else {
      if (cp < 3) return false;
      int y = (pfx[0] - '0') * 10 + (pfx[1] - '0');
      int dv = (int)strtol(pfx.c_str() + 2, nullptr, 10);
      std::string sp = pfx.substr(cp + 1);
      double base = (double)(y * 372 + dv) * 86400.0;
      if (!sp.empty()) {
        int sv = (int)strtol(sp.c_str(), nullptr, 10);
        if (sv >= 0 && sv <= 86399) {
          double m = IntervalMass(base + sv, base + sv, lo, hi, mu, sig, p_in, sig_wide);
          raw[(unsigned char)'\n'] = m; tot += m;
        }
      }
      if (sp != "0") {
        for (int d = 0; d < 10; ++d) {
          std::string np = sp + (char)('0' + d);
          double m = PrefixIntMass(np, 86399, base, 1.0, lo, hi, mu, sig, p_in, sig_wide);
          raw['0' + d] = m; tot += m;
        }
      }
    }
    if (tot <= 1e-12) return false;
    double eps = tot * 1e-4;
    double sum = 0.0;
    for (int b = 0; b < 256; ++b) {
      double v = raw[b];
      if ((b >= '0' && b <= '9') || b == 'J' || b == '\n') v += eps;
      else v = eps * 0.01;
      probs_[b] = (float)v;
      sum += v;
    }
    float inv = (float)(1.0 / sum);
    for (int b = 0; b < 256; ++b) probs_[b] *= inv;
    return true;
  }

  bool FillRidProbs(const std::string& pfx, uint32_t r0, uint32_t r1,
                    double mu, double sig, double p_in) {
    double sig_wide = 8000000.0;
    double raw[256] = {};
    double tot = 0.0;
    if (!pfx.empty()) {
      long long rv = strtoll(pfx.c_str(), nullptr, 10);
      if (rv >= 0 && rv <= 50000000LL) {
        double m = IntervalMass((double)rv, (double)rv, (double)r0, (double)r1,
                                mu, sig, p_in, sig_wide);
        raw[(unsigned char)'\n'] = m; tot += m;
      }
    }
    if (pfx != "0") {
      for (int d = 0; d < 10; ++d) {
        if (pfx.empty() && d == 0) continue;
        std::string np = pfx + (char)('0' + d);
        double m = PrefixIntMass(np, 50000000LL, 0.0, 1.0, (double)r0, (double)r1,
                                 mu, sig, p_in, sig_wide);
        raw['0' + d] = m; tot += m;
      }
    }
    if (tot <= 1e-12) return false;
    double eps = tot * 1e-4;
    double sum = 0.0;
    for (int b = 0; b < 256; ++b) {
      double v = raw[b];
      if ((b >= '0' && b <= '9') || b == '\n') v += eps;
      else v = eps * 0.01;
      probs_[b] = (float)v;
      sum += v;
    }
    float inv = (float)(1.0 / sum);
    for (int b = 0; b < 256; ++b) probs_[b] *= inv;
    return true;
  }

  void SetSingleByteDist(unsigned char target, float p_hit) {
    float other = (1.0f - p_hit) / 255.0f;
    for (int b = 0; b < 256; ++b) probs_[b] = other;
    probs_[target] = p_hit;
  }

  struct SigContrib {
    std::string c1, c2;
    uint32_t cnt1 = 0, cnt2 = 0, tot = 0;
  };

  static void UpdateBiling(std::unordered_map<uint64_t, SigContrib>& m,
                           uint64_t key, const std::string& val) {
    auto& bt = m[key];
    ++bt.tot;
    if (bt.cnt1 == 0 || bt.c1 == val) {
      bt.c1 = val;
      ++bt.cnt1;
    } else if (bt.cnt2 == 0 || bt.c2 == val) {
      bt.c2 = val;
      ++bt.cnt2;
      if (bt.cnt2 > bt.cnt1) {
        std::swap(bt.c1, bt.c2);
        std::swap(bt.cnt1, bt.cnt2);
      }
    } else if (bt.cnt2 <= 1) {
      bt.c2 = val;
      bt.cnt2 = 1;
    }
  }

  static void ScoreBiling(const std::unordered_map<uint64_t, SigContrib>& m,
                          uint64_t key, const char* pfx, size_t pos,
                          float w0_1, float wn_1, float w0_2, float wn_2,
                          bool allow_one, float* w_out, float& sum_out) {
    auto it = m.find(key);
    if (it == m.end()) return;
    const SigContrib& bt = it->second;
    if (bt.cnt1 < 2 && !(allow_one && bt.cnt1 == 1 && bt.tot == 1)) return;
    float mult = (bt.cnt1 == 1) ? 0.45f : ((float)bt.cnt1 / (float)(bt.tot + 1));
    if (pos < bt.c1.size() && memcmp(bt.c1.data(), pfx, pos) == 0) {
      float w = (pos == 0 ? w0_1 : wn_1) * mult;
      w_out[(unsigned char)bt.c1[pos]] += w;
      sum_out += w;
    }
    if (bt.cnt2 >= 2 && pos < bt.c2.size() && memcmp(bt.c2.data(), pfx, pos) == 0) {
      float w = (pos == 0 ? w0_2 : wn_2) * ((float)bt.cnt2 / (float)(bt.tot + 1));
      w_out[(unsigned char)bt.c2[pos]] += w;
      sum_out += w;
    }
  }

  // ---- lang.txt ----
  void OnLangLineEnd() {
    lang_in_tgt_ = false;
    bool ends_text = (dec_line_.size() >= 7 &&
                      dec_line_.compare(dec_line_.size() - 7, 7, "</text>") == 0);
    if (!lang_cur_tgt_.empty()) {
      size_t rb = lang_cur_tgt_.find(']');
      if (rb != std::string::npos) {
        std::string t = lang_cur_tgt_.substr(0, rb + 1);
        if (lang_blk_tgts_.size() < 256) lang_blk_tgts_.push_back(t);
        if (!lang_cur_code_.empty()) {
          uint64_t ch = HashBytes(lang_cur_code_);
          size_t sp = t.find(' ');
          size_t sp2 = (sp != std::string::npos) ? t.find(' ', sp + 1) : std::string::npos;
          // Online bilingual first-word translation update: (lang_code, eng_w0) -> for_w0
          if ((lang_mode_ & 8) && !lang_eng_w0_.empty()) {
            if (sp != std::string::npos && sp >= 2 && sp <= 40) {
              UpdateBiling(biling_w0_, HashBytes(lang_eng_w0_, ch), t.substr(0, sp + 1));
            }
          }
          if (lang_mode_ & 16) {
            if (sp != std::string::npos && sp >= 2 && sp <= 40) {
              if (!lang_eng_w01_.empty() && sp2 != std::string::npos && sp2 <= 48) {
                UpdateBiling(biling_w01_, HashBytes(lang_eng_w01_, ch), t.substr(0, sp2 + 1));
              }
              if (!lang_eng_wlast_.empty()) {
                size_t pfx_end = sp + 1;
                if (sp2 != std::string::npos && sp2 - sp - 1 >= 2 && sp2 - sp - 1 <= 4 && sp2 <= 44) {
                  pfx_end = sp2 + 1;
                }
                UpdateBiling(biling_last_, HashBytes(lang_eng_wlast_, ch), t.substr(0, pfx_end));
                size_t lsp = t.rfind(' ');
                if (lsp != std::string::npos && rb > lsp + 2 && rb - lsp <= 36) {
                  UpdateBiling(biling_last2last_, HashBytes(lang_eng_wlast_, ch), t.substr(lsp + 1));
                }
              }
            }
          }
          if ((lang_mode_ & 32) && !lang_eng_paren_.empty() && rb >= 4 && t[rb - 1] == ')') {
            size_t lp = t.rfind(" (");
            if (lp != std::string::npos && rb - lp - 2 >= 2 && rb - lp - 2 <= 40) {
              UpdateBiling(biling_paren_, HashBytes(lang_eng_paren_, ch), t.substr(lp + 2));
            }
          }
        }
      }
    }
    lang_cur_tgt_.clear();
    lang_cur_code_.clear();
    if (ends_text) {
      lang_blk_tgts_.clear();
      ++lang_blk_idx_;
      LoadEngLangCands();
    }
  }

  __attribute__((minsize))  // one-shot init: size over speed
  void LoadEngLangCands() {
    lang_eng_cands_.clear();
    lang_eng_words_.clear();
    lang_eng_w0_.clear();
    lang_eng_w01_.clear();
    lang_eng_wlast_.clear();
    lang_eng_paren_.clear();
    if (!(lang_mode_ & (2 | 8 | 16 | 32)) || lang_blk_idx_ >= lang_titles_.size()) return;
    const auto& lt = lang_titles_[lang_blk_idx_];
    if (!lt.raw.empty()) {
      if (lang_mode_ & 2) {
        lang_eng_cands_.push_back({lt.raw + ']', true});
        size_t lp = lt.raw.rfind(" (");
        if (lp != std::string::npos && lt.raw.back() == ')' && lp >= 2) {
          lang_eng_cands_.push_back({lt.raw.substr(0, lp) + ']', false});
          lang_eng_cands_.push_back({lt.raw.substr(0, lp + 2), false});
        }
        size_t cm = lt.raw.find(", ");
        if (cm != std::string::npos && cm >= 2 && cm + 2 < lt.raw.size()) {
          std::string city = lt.raw.substr(0, cm);
          std::string st = lt.raw.substr(cm + 2);
          lang_eng_cands_.push_back({city + ']', false});
          lang_eng_cands_.push_back({city + " (" + st + ")]", false});
        }
      }
      if (lang_mode_ & (8 | 16)) {
        size_t sp0 = lt.raw.find(' ');
        if (sp0 != std::string::npos && sp0 >= 2 && sp0 <= 32) {
          lang_eng_w0_ = lt.raw.substr(0, sp0);
          if (lang_mode_ & 16) {
            size_t sp1 = lt.raw.find(' ', sp0 + 1);
            if (sp1 != std::string::npos && sp1 <= 40) {
              lang_eng_w01_ = lt.raw.substr(0, sp1);
            }
          }
        }
        if ((lang_mode_ & 16) && lt.raw.back() != ')') {
          size_t lsp = lt.raw.rfind(' ');
          if (lsp != std::string::npos && lt.raw.size() - lsp - 1 >= 2 &&
              lt.raw.size() - lsp - 1 <= 32) {
            lang_eng_wlast_ = lt.raw.substr(lsp + 1);
          }
        }
        if (lang_mode_ & 8) {
          size_t p = 0;
          while (p < lt.raw.size()) {
            while (p < lt.raw.size() && lt.raw[p] == ' ') ++p;
            size_t q = p;
            while (q < lt.raw.size() && lt.raw[q] != ' ' && lt.raw[q] != '(' && lt.raw[q] != ')') ++q;
            if (q - p >= 3 && lang_eng_words_.size() < 8) {
              lang_eng_words_.push_back(lt.raw.substr(p, q - p));
            }
            p = (q == p) ? p + 1 : q;
          }
        }
      }
      if ((lang_mode_ & 32) && lt.raw.back() == ')') {
        size_t lp = lt.raw.rfind(" (");
        if (lp != std::string::npos && lt.raw.size() - lp - 3 >= 2 &&
            lt.raw.size() - lp - 3 <= 32) {
          lang_eng_paren_ = lt.raw.substr(lp + 2, lt.raw.size() - lp - 3);
        }
      }
    }
  }

  void PredictLang() {
    size_t pos = lang_cur_tgt_.size();
    float w_blk[256] = {};
    float sum_blk = 0.0f;
    if (lang_mode_ & 1) {
      size_t n = lang_blk_tgts_.size();
      for (size_t i = 0; i < n; ++i) {
        const std::string& t = lang_blk_tgts_[i];
        if (pos < t.size() && memcmp(t.data(), lang_cur_tgt_.data(), pos) == 0) {
          float w = (i + 1 == n) ? 2.5f : 1.0f;
          if (pos >= 3) w *= 2.0f;
          w_blk[(unsigned char)t[pos]] += w;
          sum_blk += w;
        }
      }
    }

    float w_eng[256] = {};
    float sum_eng = 0.0f;
    if ((lang_mode_ & 2) && !lang_eng_cands_.empty()) {
      for (const auto& ec : lang_eng_cands_) {
        if ((lang_mode_ & 4) && ec.is_exact && pos < 2) continue;
        if (pos < ec.raw.size() &&
            memcmp(ec.raw.data(), lang_cur_tgt_.data(), pos) == 0) {
          float w = ec.is_exact ? (pos == 0 ? 3.0f : 6.0f) : (pos == 0 ? 1.0f : 3.0f);
          w_eng[(unsigned char)ec.raw[pos]] += w;
          sum_eng += w;
        }
      }
    }

    float w_bi[256] = {};
    float sum_bi = 0.0f;
    bool allow_one = (lang_mode_ & 128) != 0;
    uint64_t ch = (!lang_cur_code_.empty()) ? HashBytes(lang_cur_code_) : 0;
    if (lang_mode_ & 8) {
      if (!lang_cur_code_.empty() && !lang_eng_w0_.empty() &&
          lang_cur_tgt_.find(' ') == std::string::npos) {
        ScoreBiling(biling_w0_, HashBytes(lang_eng_w0_, ch),
                    lang_cur_tgt_.data(), pos, 2.0f, 5.0f, 1.0f, 3.0f, allow_one, w_bi, sum_bi);
      }
      if (!lang_eng_words_.empty() && pos >= 2) {
        size_t lsp = lang_cur_tgt_.rfind(' ');
        if (lsp != std::string::npos) {
          size_t wpos = pos - (lsp + 1);
          if (wpos >= 1) {
            const char* wpfx = lang_cur_tgt_.data() + lsp + 1;
            for (const auto& ew : lang_eng_words_) {
              if (wpos < ew.size() && memcmp(ew.data(), wpfx, wpos) == 0) {
                float w = (wpos >= 2) ? 4.0f : 1.5f;
                w_bi[(unsigned char)ew[wpos]] += w;
                sum_bi += w;
              }
            }
          }
        }
      }
    }
    if ((lang_mode_ & 16) && !lang_cur_code_.empty()) {
      if (!lang_eng_w01_.empty()) {
        ScoreBiling(biling_w01_, HashBytes(lang_eng_w01_, ch),
                    lang_cur_tgt_.data(), pos, 3.0f, 7.0f, 1.5f, 4.0f, allow_one, w_bi, sum_bi);
      }
      if (!lang_eng_wlast_.empty()) {
        ScoreBiling(biling_last_, HashBytes(lang_eng_wlast_, ch),
                    lang_cur_tgt_.data(), pos, 2.5f, 6.0f, 1.2f, 3.5f, allow_one, w_bi, sum_bi);
        size_t lsp = lang_cur_tgt_.rfind(' ');
        if (lsp != std::string::npos) {
          size_t wpos = pos - (lsp + 1);
          ScoreBiling(biling_last2last_, HashBytes(lang_eng_wlast_, ch),
                      lang_cur_tgt_.data() + lsp + 1, wpos, 1.5f, 5.0f, 0.8f, 3.0f, allow_one, w_bi, sum_bi);
        }
      }
    }
    if ((lang_mode_ & 32) && !lang_cur_code_.empty() && !lang_eng_paren_.empty() && pos >= 2) {
      size_t lp = lang_cur_tgt_.rfind(" (");
      if (lp != std::string::npos && pos >= lp + 2) {
        size_t ppos = pos - (lp + 2);
        ScoreBiling(biling_paren_, HashBytes(lang_eng_paren_, ch),
                    lang_cur_tgt_.data() + lp + 2, ppos, 3.0f, 7.0f, 1.5f, 4.0f, allow_one, w_bi, sum_bi);
      }
    }

    if (sum_blk <= 0.0f && sum_eng <= 0.0f && sum_bi <= 0.0f) return;

    int dom_rule = kLangBlkRep;
    if (sum_eng > sum_blk && sum_eng >= sum_bi) dom_rule = kLangEngTitle;
    else if (sum_bi > sum_blk && sum_bi > sum_eng) dom_rule = kLangBiling;
    float esc = (pos == 0) ? 1.5f : ((pos < 3) ? 0.4f : 0.08f);
    float per_b = esc / 256.0f;
    float tot = 0.0f;
    for (int b = 0; b < 256; ++b) {
      float v = per_b + w_blk[b] + w_eng[b] + w_bi[b];
      probs_[b] = v;
      tot += v;
    }
    float inv = 1.0f / tot;
    for (int b = 0; b < 256; ++b) probs_[b] *= inv;
    rule_ = dom_rule;
  }

  void UpdateSigContrib(uint64_t sig, const std::string& line) {
    auto& sc = sig_contrib_[sig];
    ++sc.tot;
    if (sc.cnt1 == 0 || sc.c1 == line) {
      sc.c1 = line;
      ++sc.cnt1;
    } else if (sc.cnt2 == 0 || sc.c2 == line) {
      sc.c2 = line;
      ++sc.cnt2;
      if (sc.cnt2 > sc.cnt1) {
        std::swap(sc.c1, sc.c2);
        std::swap(sc.cnt1, sc.cnt2);
      }
    } else if (sc.cnt2 <= 1) {
      sc.c2 = line;
      sc.cnt2 = 1;
    }
  }

  struct SigTs {
    int32_t min_t = 0, max_t = 0, last_t = 0;
    uint32_t cnt = 0;
  };
  struct SigRid {
    uint32_t last_rid = 0, cnt = 0, close_hits = 0;
  };
  struct LangTitle {
    std::string raw, dec;
  };
  struct EngCand {
    std::string raw;
    bool is_exact;
  };

#ifdef TAIL_FIXED_MODES
  static constexpr unsigned int hdr_mode_ = 7;
  static constexpr unsigned int lang_mode_ = CMIX_LANG_DEFAULT;
#else
  unsigned int hdr_mode_ = 0;
  unsigned int lang_mode_ = 0;
#endif
  std::vector<std::string> words_;

  // WRT streaming decode state
  bool esc_ = false;
  int code_len_ = 0;
  int code_[3] = {};
  bool dec_upper_ = false;
  bool dec_cap_ = false;
  std::string dec_line_, raw_line_, prev_dec_line_;

  // Section & field state
 public:
  int section() const { return in_hdr_ ? 1 : in_lang_ ? 2 : 0; }  // dev (CMIX_SECT_LR)
 private:
  bool in_hdr_ = false;
  bool in_lang_ = false;
  bool in_contrib_ = false;
  int contrib_line_no_ = 0;
  int hdr_field_ = 0;  // 1=user_uid, 2=rev_id, 3=timestamp
  std::string hdr_val_, hdr_val_raw_;
  size_t hdr_rec_idx_ = 0;
  int32_t cur_pid_ = 0;
  uint32_t cur_rid_ = 0;
  uint64_t cur_user_hash_ = 0;
  uint64_t cur_sig_ = 0;

  uint32_t uid_hits_ = 0, uid_misses_ = 0;
  uint32_t old_rid_hits_ = 0, old_rid_tot_ = 0;
  bool have_old_rid_pred_ = false;
  uint32_t pred_r0_ = 0, pred_r1_ = 0;
  uint32_t max_nonmono_rid_ = 0;
  uint16_t rid_bkt_ok_[256] = {};
  uint16_t rid_bkt_bad_[256] = {};

  // main.txt collection
  bool art_has_minor_ = false;
  std::string art_com_raw_, art_title_raw_, art_title_dec_;
  bool art_in_text_ = false;
  bool art_saw_close_text_ = false;
  int art_text_lines_ = 0;
  std::vector<uint64_t> art_sigs_;
  std::vector<LangTitle> lang_titles_;

  // hdr.txt tables
  std::unordered_map<uint64_t, std::string> u2id_;
  std::map<uint32_t, int32_t> rid_ts_;
  std::map<int32_t, uint32_t> pid_oldrid_;
  std::unordered_map<uint64_t, SigContrib> sig_contrib_;
  std::unordered_map<uint64_t, SigTs> sig_ts_;
  std::unordered_map<uint64_t, SigRid> sig_rid_;

  // lang.txt tables
  size_t lang_blk_idx_ = 0;
  int lang_streak_ = 0;
  bool lang_in_tgt_ = false;
  std::string lang_cur_code_;
  std::string lang_cur_tgt_;
  std::vector<std::string> lang_blk_tgts_;
  std::vector<EngCand> lang_eng_cands_;
  std::vector<std::string> lang_eng_words_;
  std::string lang_eng_w0_, lang_eng_w01_, lang_eng_wlast_, lang_eng_paren_;
  std::unordered_map<uint64_t, SigContrib> biling_w0_, biling_w01_, biling_last_, biling_last2last_, biling_paren_;

  int rule_ = kNone;
  float probs_[256] = {};
};

#endif
