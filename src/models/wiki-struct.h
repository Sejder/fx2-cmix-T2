#ifndef WIKI_STRUCT_H
#define WIKI_STRUCT_H

#include <cstdint>
#include <cstring>
#include <vector>

// Lightweight, strictly causal WRT-stream Wikipedia structural state tracker
// (zero libm calls, deterministic across Intel/AMD, <200 KB RAM).
//
// Tracks structural context directly on the WRT-remapped byte stream:
//   - wiki tables ({{| ... |}} in ready4cmix, column index, row header/cell)
//   - templates & infoboxes ({ ... | key = value })
//   - lists (*, #, :, ; at line start + nesting depth)
//   - wikilinks ([target|display]) and external links ([[url ...]])
//   - headings (== ... ==) and XML lines (<page>, <title>, <comment>, ...)
//   - numbers & dates (digit run length, 18xx/19xx/20xx year pattern,
//     after '.', ',', '-', '/', ':', previous 2 digits)
class WikiStruct {
 public:
  WikiStruct() { Reset(); }

  void Reset() {
    esc_ = false;
    code_rem_ = 0;
    col_ = 0;
    line_fc_ = 0;
    line_fc_cnt_ = 0;
    in_xml_ = false;
    in_table_ = false;
    table_col_ = 0;
    tpl_depth_ = 0;
    tpl_kv_ = 0;
    link_state_ = 0;
    num_len_ = 0;
    num_kind_ = 0;
    last_digit_ = 10;
    prev_digit_ = 10;
    prev_char_ = 0;
    prev2_char_ = 0;
    brace_run_ = 0;
    bracket_run_ = 0;
    kv_hash_ = 0;
    word_was_month_ = false;
    d_ctx_ = 0;
    memset(d_tab_, 0, sizeof(d_tab_));
    for (int i = 0; i < kDigitStates; ++i) d_tab_[i] = 32768;  // p=0.5 (16-bit)
  }

  // Exact inverse of preprocessor::encode_text byte remapping.
  static inline int Unmap(int c) {
    if (c == 'X' || c == '`') c ^= 'X' ^ '`';
    if ((c >= ':' && c <= '?') || (c >= 'J' && c <= 'O')) c ^= 0x70;
    if (c >= '{' && c < 127) c += 'P' - '{';
    else if (c >= 'P' && c < 'T') c -= 'P' - '{';
    return c;
  }

  void ByteUpdate(unsigned char stored) {
    int c = Unmap(stored);
    if (esc_) {
      esc_ = false;
      OnNonWord(c);
      return;
    }
    if (code_rem_ > 0) {
      if (code_rem_ == 2 && c > 0xCF) {
        code_rem_ = 1;
      } else {
        code_rem_ = 0;
        OnWordToken();
      }
      return;
    }
    if (c == 0x0C) { esc_ = true; return; }
    if (c == 0x40 || c == 0x07 || c == 0x06) return;
    if (c >= 0x80) {
      if (c > 0xCF) {
        code_rem_ = 2;  // 2- or 3-byte dict code
      } else {
        OnWordToken();
      }
      return;
    }
    OnChar(c);
  }

  // 4-bit structural class (0..15) for mixers & APMs.
  unsigned int StructClass() const {
    if (in_xml_) return 1;
    bool in_num = (num_len_ > 0) || (num_kind_ >= 2 && num_kind_ <= 4);
    if (in_table_) {
      if (col_ <= 2 && (line_fc_ == '|' || line_fc_ == '!')) return 4;
      return in_num ? 6 : 5;
    }
    if (tpl_depth_ > 0) {
      if (tpl_kv_ == 1) return 7;
      return in_num ? 9 : 8;
    }
    if (line_fc_ == '=') return 2;
    if (line_fc_ == '*' || line_fc_ == '#' || line_fc_ == ':' || line_fc_ == ';') {
      return in_num ? 14 : 3;
    }
    if (link_state_ == 3) return 12;
    if (link_state_ == 2) return 11;
    if (link_state_ == 1) return in_num ? 14 : 10;
    if (num_len_ > 0) {
      return (num_kind_ == 1 || num_kind_ >= 2) ? 14 : 13;
    }
    if (num_kind_ >= 2 && num_kind_ <= 4) return 14;
    if (col_ == 0) return 15;
    return 0;
  }

  // Compact digit/number state (0..31); 0 means not in a numeric context.
  unsigned int DigitSubstate() const {
    if (num_len_ == 0) {
      if (num_kind_ >= 2 && num_kind_ <= 4) return 24 + num_kind_;  // right after ./,/-///:
      return 0;
    }
    unsigned int len_b = num_len_ >= 4 ? 4 : num_len_;  // 1..4
    unsigned int k = num_kind_ > 5 ? 5 : num_kind_;
    // 1..24
    unsigned int st = (k * 4 + (len_b - 1)) % 23 + 1;
    return st;
  }

  // Context for a 256-entry digit Layer-0 mixer.
  unsigned int DigitMixerCtx(unsigned int bpos) const {
    return (DigitSubstate() << 3) | (bpos & 7);
  }

  bool InNumberContext() const {
    return num_len_ > 0 || (num_kind_ >= 2 && num_kind_ <= 4);
  }

  // Fine-grained direct bit model for numeric/table/infobox contexts.
  float PredictDigitModel(unsigned int c0) {
    unsigned int st = DigitSubstate();
    if (st == 0 && !in_table_ && tpl_depth_ == 0) {
      d_active_ = false;
      return 0.5f;
    }
    d_active_ = true;
    unsigned int h;
    if (st > 0) {
      h = (st * 131u + last_digit_ * 17u + prev_digit_ * 3u +
           (in_table_ ? 701u : (tpl_depth_ ? 353u : 0u)) +
           (tpl_kv_ == 2 ? (kv_hash_ & 31u) * 19u : 0u));
    } else if (in_table_) {
      h = 4096u + (table_col_ & 7u) * 257u + (prev_char_ & 63u) * 5u;
    } else {
      h = 8192u + (tpl_kv_ * 511u) + (kv_hash_ & 255u) * 7u + (prev_char_ & 31u);
    }
    d_ctx_ = ((h << 8) ^ c0) & (kDigitStates - 1);
    return (float)d_tab_[d_ctx_] * (1.0f / 65536.0f);
  }

  void UpdateDigitModel(int bit) {
    if (!d_active_) return;
    int g = bit ? 65535 : 0;
    int v = d_tab_[d_ctx_];
    d_tab_[d_ctx_] = (uint16_t)(v + ((g - v) >> 5));
  }

  unsigned int TableCol() const { return table_col_; }
  unsigned int TplKv() const { return tpl_kv_; }

 private:
  static const int kDigitStates = 1 << 16;  // 64K entries = 128 KB RAM

  void OnWordToken() {
    ++col_;
    if (tpl_depth_ > 0 && tpl_kv_ == 1) {
      kv_hash_ = kv_hash_ * 33u + 129u;
    }
    // End any active digit run
    num_len_ = 0;
    num_kind_ = 0;
    prev_char_ = 'a';
    prev2_char_ = 'a';
    brace_run_ = 0;
    bracket_run_ = 0;
  }

  void OnNonWord(int c) {
    OnChar(c);
  }

  void OnChar(int c) {
    if (c == '\n') {
      col_ = 0;
      line_fc_ = 0;
      line_fc_cnt_ = 0;
      in_xml_ = false;
      link_state_ = 0;
      if (tpl_depth_ > 6) tpl_depth_ = 0;
      if (tpl_depth_ > 0) tpl_kv_ = 0;
      num_len_ = 0;
      num_kind_ = 0;
      brace_run_ = 0;
      bracket_run_ = 0;
      prev2_char_ = prev_char_;
      prev_char_ = c;
      return;
    }

    if (col_ == 0) {
      if (c != ' ') {
        line_fc_ = c;
        line_fc_cnt_ = 1;
        if (c == '<') in_xml_ = true;
      }
    } else if (line_fc_ == 0 && c != ' ') {
      line_fc_ = c;
      line_fc_cnt_ = 1;
      if (c == '<') in_xml_ = true;
    } else if (c == line_fc_ && col_ < 6 && line_fc_cnt_ < 4) {
      ++line_fc_cnt_;
    }

    // Track braces / tables / templates (remember ready4cmix swapped { <-> {{ and [ <-> [[!)
    if (c == '{') {
      ++brace_run_;
      if (brace_run_ == 1) {
        if (tpl_depth_ < 8) ++tpl_depth_;
        tpl_kv_ = 0;
        kv_hash_ = 0;
      } else if (brace_run_ == 2) {
        // {{ is wikitable start if followed by |; undo single-brace tpl increment
        if (tpl_depth_ > 0) --tpl_depth_;
      }
    } else {
      if (brace_run_ == 2 && c == '|') {
        in_table_ = true;
        table_col_ = 0;
      }
      brace_run_ = 0;
    }

    if (c == '}') {
      if (prev_char_ == '|' && in_table_) {
        in_table_ = false;
        table_col_ = 0;
      } else if (prev_char_ != '}' && tpl_depth_ > 0) {
        --tpl_depth_;
        if (tpl_depth_ == 0) tpl_kv_ = 0;
      }
    }

    // Table columns & template key=value
    if (in_table_) {
      if (c == '|') {
        if (col_ == 0 || prev_char_ == '|') {
          if (table_col_ < 15) ++table_col_;
        }
      } else if (c == '-' && prev_char_ == '|' && col_ <= 2) {
        table_col_ = 0;
      }
    }
    if (tpl_depth_ > 0) {
      if (c == '|') {
        tpl_kv_ = 1;
        kv_hash_ = 0;
      } else if (c == '=' && tpl_kv_ == 1) {
        tpl_kv_ = 2;
      } else if (tpl_kv_ == 1 && c != ' ') {
        kv_hash_ = kv_hash_ * 33u + (unsigned int)(c & 127);
      }
    }

    // Track links ([ = wikilink, [[ = extlink in ready4cmix)
    if (c == '[') {
      ++bracket_run_;
      if (bracket_run_ == 1) link_state_ = 1;
      else if (bracket_run_ == 2) link_state_ = 3;
    } else {
      bracket_run_ = 0;
    }
    if (c == '|' && link_state_ == 1) link_state_ = 2;
    if (c == ']') link_state_ = 0;

    // Track numbers & digits
    if (c >= '0' && c <= '9') {
      int d = c - '0';
      if (num_len_ == 0) {
        if (prev_char_ == '.') num_kind_ = 2;
        else if (prev_char_ == ',') num_kind_ = 3;
        else if (prev_char_ == '-' || prev_char_ == '/' || prev_char_ == ':') num_kind_ = 4;
        else num_kind_ = 5;
        num_len_ = 1;
      } else {
        if (num_len_ < 15) ++num_len_;
        // Detect 18xx / 19xx / 20xx year pattern
        if (num_len_ == 2 && num_kind_ == 5 &&
            ((last_digit_ == 1 && (d == 8 || d == 9)) ||
             (last_digit_ == 2 && d == 0))) {
          num_kind_ = 1;
        }
      }
      prev_digit_ = last_digit_;
      last_digit_ = d;
    } else if ((c == '.' || c == ',' || c == '-' || c == '/' || c == ':') &&
               num_len_ > 0) {
      // Keep numeric separator state for the next char
      num_len_ = 0;
      if (c == '.') num_kind_ = 2;
      else if (c == ',') num_kind_ = 3;
      else num_kind_ = 4;
    } else {
      num_len_ = 0;
      num_kind_ = 0;
    }

    ++col_;
    prev2_char_ = prev_char_;
    prev_char_ = c;
  }

  bool esc_ = false;
  int code_rem_ = 0;
  int col_ = 0;
  int line_fc_ = 0;
  int line_fc_cnt_ = 0;
  bool in_xml_ = false;
  bool in_table_ = false;
  int table_col_ = 0;
  int tpl_depth_ = 0;
  int tpl_kv_ = 0;  // 0=name, 1=key, 2=val
  int link_state_ = 0;
  int num_len_ = 0;
  int num_kind_ = 0;
  int last_digit_ = 10;
  int prev_digit_ = 10;
  int prev_char_ = 0;
  int prev2_char_ = 0;
  int brace_run_ = 0;
  int bracket_run_ = 0;
  unsigned int kv_hash_ = 0;
  bool word_was_month_ = false;

  bool d_active_ = false;
  unsigned int d_ctx_ = 0;
  uint16_t d_tab_[kDigitStates];
};

// Compact Adaptive Logit-Blended APM:
// Maintains a 33-point APM table (initialized to identity) AND a tiny
// per-group 2-weight logit blender (initialized to w0=1.0, w1=0.0 so cold
// contexts NEVER hurt!). Uses only precomputed Sigmoid::Logit and
// Sigmoid::Logistic (no new libm calls).
class LogitApm {
 public:
  LogitApm(unsigned int num_ctx, unsigned int num_groups, float apm_rate,
           float mix_lr)
      : t_(num_ctx * 33), w0_(num_groups, 1.0f), w1_(num_groups, 0.0f),
        rate_(apm_rate), mix_lr_(mix_lr), num_ctx_(num_ctx),
        num_groups_(num_groups) {
    for (unsigned int i = 0; i < num_ctx; ++i) {
      for (int j = 0; j < 33; ++j) {
        t_[i * 33 + j] = Sigmoid::Logistic((j - 16) * 0.5f);
      }
    }
  }

  float Predict(float p, float s, unsigned int ctx, unsigned int group,
                const Sigmoid& sig) {
    if (ctx >= num_ctx_) ctx %= num_ctx_;
    if (group >= num_groups_) group %= num_groups_;
    float sc = s;
    if (sc > 7.999f) sc = 7.999f;
    if (sc < -7.999f) sc = -7.999f;
    float pos = (sc + 8.0f) * 2.0f;
    int j = (int)pos;
    w_ = pos - j;
    idx_ = ctx * 33 + j;
    float ap = t_[idx_] * (1.0f - w_) + t_[idx_ + 1] * w_;
    if (ap < 0.0001f) ap = 0.0001f;
    if (ap > 0.9999f) ap = 0.9999f;
    in0_ = s;
    in1_ = sig.Logit(ap);
    grp_ = group;
    float z = w0_[group] * in0_ + w1_[group] * in1_;
    if (z > 11.0f) z = 11.0f;
    if (z < -11.0f) z = -11.0f;
    out_ = Sigmoid::Logistic(z);
    if (out_ < 0.00002f) out_ = 0.00002f;
    if (out_ > 0.99998f) out_ = 0.99998f;
    active_ = true;
    return out_;
  }

  void Perceive(int bit) {
    if (!active_) return;
    active_ = false;
    t_[idx_] += (bit - t_[idx_]) * rate_ * (1.0f - w_);
    t_[idx_ + 1] += (bit - t_[idx_ + 1]) * rate_ * w_;
    float err = (bit - out_) * mix_lr_;
    w0_[grp_] += err * in0_;
    w1_[grp_] += err * in1_;
  }

  void Skip() { active_ = false; }

 private:
  std::vector<float> t_;
  std::vector<float> w0_, w1_;
  float rate_, mix_lr_;
  unsigned int num_ctx_, num_groups_;
  unsigned int idx_ = 0, grp_ = 0;
  float w_ = 0, in0_ = 0, in1_ = 0, out_ = 0.5f;
  bool active_ = false;
};

#endif
