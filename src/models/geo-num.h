#ifndef GEO_NUM_H
#define GEO_NUM_H

// General Coordinates, Mapit/Geolinks, Unit Conversions & Non-Census Numeric Model
// (dev experiment, enabled via CMIX_GEO bitmask; zero default diff).
//
// Zero libm transcendentals (uses closed-form rational CDF F(x)=0.5+0.5*u/(1+|u|)),
// deterministic across Intel/AMD, <256 KB RAM.
//
// CMIX_GEO bitmask:
//   1: Coordinates: DMS -> decimal (lat, lon) AND prior (lat, lon) -> Mapit/Geolinks
//   2: General unit conversions across ALL articles (miles<->km, ft<->m, lb<->kg,
//      acres<->km^2/ha, mph<->km/h, C<->F, km^2<->mi^2, yd<->m, in<->cm)
//   4: Non-census infobox density (pop / area) & sports table arithmetic (W+D+L=GP, Pts)
//   8: Exclude US Census Rambot articles from unit conversions (pure non-census ablation)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

class GeoNumModel {
 public:
  enum Rule {
    kNone = 0,
    kMapitCopy = 1,   // {Mapit-US-cityscale|lat|lon} matching prior decimal/DMS
    kDmsToDec = 2,    // DMS -> (dec_lat, dec_lon)
    kUnitConv = 3,    // general unit conversion X u1 (Y u2)
    kInfoDens = 4,    // infobox population / area -> density
    kSportTab = 5,    // wikitable W+D+L=GP / Pts=3W+D / GD=GF-GA
    kNumRules = 6
  };

  explicit GeoNumModel(unsigned int mode) : mode_(mode) { Reset(); }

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
    in_tail_ = false;
    ResetArticle();
  }

  void PrimeByte(unsigned char stored) { FeedByte(stored, false); }
  void ByteUpdate(unsigned char stored) { FeedByte(stored, true); }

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

  static inline double RCdf(double x, double mu, double sig) {
    double u = (x - mu) / sig;
    double au = u < 0.0 ? -u : u;
    return 0.5 + 0.5 * (u / (1.0 + au));
  }

  void ResetArticle() {
    tail_.clear();
    is_rambot_ = false;
    have_dec_coord_ = false;
    dec_lat_str_.clear();
    dec_lon_str_.clear();
    have_dms_coord_ = false;
    in_paren_dms_ = false;
    paren_dms_pos_ = 0;
    dms_lat_ = dms_lon_ = 0.0;
    dms_tol_ = 0.001;
    info_pop_ = -1.0;
    info_area_ = -1.0;
    row_ints_.clear();
    active_conv_ = false;
    conv_mu_ = 0.0;
    conv_sig_ = 1.0;
    conv_pfx_.clear();
    conv_rule_ = kNone;
    rule_ = kNone;
  }

  void FeedByte(unsigned char stored, bool compute_pred) {
    rule_ = kNone;
    if (in_tail_) return;
    int c = Unmap(stored);
    if (esc_) {
      esc_ = false;
      dec_upper_ = false;
      AppendChar((char)c);
    } else if (code_len_ > 0) {
      code_[code_len_++] = c;
      if (code_len_ == 2 && c > 0xCF) {
        return;
      }
      unsigned int idx = (code_len_ == 2)
          ? (80 + (code_[0] - 0xD0) * 80 + (code_[1] - 0x80))
          : (3920 + ((code_[0] - 0xF0) * 32 + (code_[1] - 0xD0)) * 80 + (code_[2] - 0x80));
      code_len_ = 0;
      if (idx < words_.size()) {
        const std::string& w = words_[idx];
        for (size_t i = 0; i < w.size(); ++i) {
          char ch = w[i];
          if ((i == 0 && dec_cap_) || dec_upper_) ch = (char)(ch - 'a' + 'A');
          if (i == 0) dec_cap_ = false;
          AppendChar(ch);
        }
      } else {
        dec_cap_ = false;
      }
    } else if (c == 0x0C) {
      esc_ = true;
      return;
    } else if (c == 0x07) {
      dec_upper_ = true;
      return;
    } else if (c == 0x40) {
      dec_cap_ = true;
      return;
    } else if (c == 0x06) {
      dec_upper_ = false;
      return;
    } else if (c >= 0x80) {
      if (c > 0xCF) { code_[0] = c; code_len_ = 1; return; }
      unsigned int idx = (unsigned int)(c - 0x80);
      if (idx < words_.size()) {
        const std::string& w = words_[idx];
        for (size_t i = 0; i < w.size(); ++i) {
          char ch = w[i];
          if ((i == 0 && dec_cap_) || dec_upper_) ch = (char)(ch - 'a' + 'A');
          if (i == 0) dec_cap_ = false;
          AppendChar(ch);
        }
      } else {
        dec_cap_ = false;
      }
    } else {
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) dec_upper_ = false;
      if ((dec_cap_ || dec_upper_) && c >= 'a' && c <= 'z') c = (c - 'a') + 'A';
      dec_cap_ = false;
      AppendChar((char)c);
    }

    if (compute_pred) ComputePred();
  }

  bool EndsWith(const char* s) const {
    size_t n = strlen(s);
    if (tail_.size() < n) return false;
    const char* t = tail_.data() + tail_.size() - n;
    for (size_t i = 0; i < n; ++i) {
      char a = t[i], b = s[i];
      if (a != b) {
        if (a >= 'A' && a <= 'Z') a += 32;
        if (b >= 'A' && b <= 'Z') b += 32;
        if (a != b) return false;
      }
    }
    return true;
  }

  bool EndsWithAt(size_t pos, const char* s) const {
    size_t n = strlen(s);
    if (pos < n) return false;
    const char* t = tail_.data() + pos - n;
    for (size_t i = 0; i < n; ++i) {
      char a = t[i], b = s[i];
      if (a != b) {
        if (a >= 'A' && a <= 'Z') a += 32;
        if (b >= 'A' && b <= 'Z') b += 32;
        if (a != b) return false;
      }
    }
    return true;
  }

  size_t ParseNumBefore(size_t end, double* out, double* ulp = nullptr) const {
    size_t p = end;
    while (p > 0 && ((tail_[p - 1] >= '0' && tail_[p - 1] <= '9') ||
                     tail_[p - 1] == ',' || tail_[p - 1] == '.')) --p;
    bool neg = false;
    if (p > 0 && tail_[p - 1] == '-' && (p == 1 || tail_[p - 2] == '(' || tail_[p - 2] == ' ' || tail_[p - 2] == '|')) {
      neg = true; --p;
    }
    if (p == end) return std::string::npos;
    long long v = 0;
    int dec = 0, digs = 0;
    bool dot = false;
    for (size_t i = p + (neg ? 1 : 0); i < end; ++i) {
      char ch = tail_[i];
      if (ch == ',') continue;
      if (ch == '.') { if (dot) return std::string::npos; dot = true; continue; }
      if (++digs > 13) return std::string::npos;
      v = v * 10 + (ch - '0');
      if (dot) ++dec;
    }
    if (digs == 0) return std::string::npos;
    double u = 1.0;
    for (int i = 0; i < dec; ++i) u *= 0.1;
    *out = (neg ? -1.0 : 1.0) * (double)v * u;
    if (ulp) *ulp = u;
    return p;
  }

  void AppendChar(char c) {
    tail_.push_back(c);
    if (tail_.size() > 4096) {
      tail_.erase(0, 2048);
      if (in_paren_dms_) {
        if (paren_dms_pos_ >= 2048) paren_dms_pos_ -= 2048;
        else in_paren_dms_ = false;
      }
    }

    if (c == '\n') {
      if (EndsWith("  <page>\n")) {
        ResetArticle();
        return;
      }
      if (EndsWith("\nrevision>\n")) {
        in_tail_ = true;
        ResetArticle();
        return;
      }
      // Track sports table rows (reset on newline if not continuation)
      if (mode_ & 4) {
        ParseInfoLine();
        if (EndsWith("\n|-\n")) row_ints_.clear();
      }
      active_conv_ = false;
      return;
    }

    if (!is_rambot_ && (c == ']' || c == ' ')) {
      if (EndsWith("[United States Census Bureau]") || EndsWith("As of the [census]")) {
        is_rambot_ = true;
      }
    }

    // Track active numeric conversion prefix
    if (active_conv_) {
      if ((c >= '0' && c <= '9') || c == '.' || c == ',' ||
          (c == '-' && conv_pfx_.empty())) {
        if (conv_pfx_.size() < 20) conv_pfx_.push_back(c);
        else active_conv_ = false;
      } else {
        active_conv_ = false;
      }
    }

    // Delimiters that trigger parsing
    if ((mode_ & 1) && (c == ')' || c == '}' || c == '|' || c == '(')) {
      ParseCoordinates(c);
    }
    if ((mode_ & 2) && c == '(' && !active_conv_) {
      TryStartUnitConv();
    }
    if ((mode_ & 4) && (c == '|' || c == '=' || c == ' ')) {
      TryTableOrInfoTrigger(c);
    }
  }

  static std::string StripTrailingZeros(const std::string& s) {
    if (s.find('.') == std::string::npos) return s;
    size_t e = s.size();
    while (e > 0 && s[e - 1] == '0') --e;
    if (e > 0 && s[e - 1] == '.') --e;
    return s.substr(0, e);
  }

  // Parse DMS coordinate pair ending right before pos (handles "21&&°18'32\" North, 157&&°49'34\" West"
  // and "45°3'30\" [North], longitude 89°11'3\" [West]" and "21°18'32\"N, 157°49'34\"W").
  bool ParseTextDmsBefore(size_t end, double* out_lat, double* out_lon) const {
    size_t start = end > 120 ? end - 120 : 0;
    // Find two UTF-8 degree signs 0xC2 0xB0 in [start, end)
    size_t dpos[2];
    int found = 0;
    for (size_t i = start; i + 1 < end; ++i) {
      if ((unsigned char)tail_[i] == 0xC2 && (unsigned char)tail_[i + 1] == 0xB0) {
        if (found < 2) dpos[found] = i;
        else { dpos[0] = dpos[1]; dpos[1] = i; }
        ++found;
      }
    }
    if (found < 2) return false;
    auto parse_one = [&](size_t deg_idx, size_t lim, double* val, char* hemi) -> bool {
      // Skip optional "&&" before 0xC2 0xB0
      size_t dn_end = deg_idx;
      if (dn_end >= 2 && tail_[dn_end - 1] == '&' && tail_[dn_end - 2] == '&') dn_end -= 2;
      double deg = 0;
      if (ParseNumBefore(dn_end, &deg) == std::string::npos || deg < 0 || deg > 180) return false;
      size_t q = deg_idx + 2;
      double mn = 0, sc = 0;
      // minutes
      if (q < lim && tail_[q] >= '0' && tail_[q] <= '9') {
        char* ep = nullptr;
        mn = strtod(tail_.c_str() + q, &ep);
        q = (size_t)(ep - tail_.c_str());
        if (q < lim && (tail_[q] == '\'' || (unsigned char)tail_[q] == 0xE2)) {
          ++q;
          while (q < lim && (unsigned char)tail_[q] >= 0x80) ++q;
        }
      }
      // seconds
      if (q < lim && tail_[q] >= '0' && tail_[q] <= '9') {
        char* ep = nullptr;
        sc = strtod(tail_.c_str() + q, &ep);
        q = (size_t)(ep - tail_.c_str());
        if (q < lim && (tail_[q] == '"' || tail_[q] == '\'' || (unsigned char)tail_[q] == 0xE2)) {
          ++q;
          while (q < lim && (unsigned char)tail_[q] >= 0x80) ++q;
        }
      }
      // hemisphere N/S/E/W within next 12 chars
      *hemi = 0;
      for (size_t k = q; k < lim && k < q + 14; ++k) {
        char ch = tail_[k];
        if (ch == 'N' || ch == 'S' || ch == 'E' || ch == 'W') {
          *hemi = ch; break;
        }
      }
      if (!*hemi) return false;
      *val = deg + mn / 60.0 + sc / 3600.0;
      if (*hemi == 'S' || *hemi == 'W') *val = -*val;
      return true;
    };
    double v1 = 0, v2 = 0;
    char h1 = 0, h2 = 0;
    if (!parse_one(dpos[0], dpos[1], &v1, &h1)) return false;
    if (!parse_one(dpos[1], end, &v2, &h2)) return false;
    if ((h1 != 'N' && h1 != 'S') || (h2 != 'E' && h2 != 'W')) return false;
    *out_lat = v1;
    *out_lon = v2;
    return true;
  }

  void ParseCoordinates(char c) {
    size_t sz = tail_.size();
    // 0) Trigger DMS -> (dec_lat, dec_lon) right when '(' opens after DMS!
    if (c == '(') {
      double lat = 0, lon = 0;
      if (ParseTextDmsBefore(sz - 1, &lat, &lon)) {
        dms_lat_ = lat;
        dms_lon_ = lon;
        dms_tol_ = 0.00025;  // +/- 0.5 arcsecond + rounding
        have_dms_coord_ = true;
        in_paren_dms_ = true;
        paren_dms_pos_ = sz;  // right after '('
      }
      return;
    }
    if (c == ')') in_paren_dms_ = false;
    // 1) Parse "(40.94906, -73.73352)"
    if (c == ')') {
      size_t lp = tail_.rfind('(');
      if (lp != std::string::npos && sz - lp >= 10 && sz - lp <= 45) {
        size_t cm = tail_.find(", ", lp);
        if (cm != std::string::npos && cm < sz - 2) {
          std::string s1 = tail_.substr(lp + 1, cm - lp - 1);
          std::string s2 = tail_.substr(cm + 2, sz - 1 - (cm + 2));
          if (IsDecimalCoord(s1) && IsDecimalCoord(s2)) {
            dec_lat_str_ = s1;
            dec_lon_str_ = s2;
            have_dec_coord_ = true;
          }
        }
      }
    }
    // 2) Parse "{coor dms|35|1|38|N|111|1|22|W|...}"
    if (c == '}') {
      size_t co = tail_.rfind("{coor dms|");
      if (co != std::string::npos && sz - co <= 90) {
        double d1, m1, s1, d2, m2, s2;
        char ns = 0, ew = 0;
        if (ParseCoorDms(tail_.substr(co + 10, sz - 1 - (co + 10)),
                         &d1, &m1, &s1, &ns, &d2, &m2, &s2, &ew)) {
          dms_lat_ = (d1 + m1 / 60.0 + s1 / 3600.0) * (ns == 'S' ? -1.0 : 1.0);
          dms_lon_ = (d2 + m2 / 60.0 + s2 / 3600.0) * (ew == 'W' ? -1.0 : 1.0);
          dms_tol_ = 0.002;
          have_dms_coord_ = true;
        }
      }
    }
  }

  static bool IsDecimalCoord(const std::string& s) {
    if (s.size() < 4 || s.size() > 14) return false;
    bool dot = false;
    size_t i = (s[0] == '-') ? 1 : 0;
    int digs = 0;
    for (; i < s.size(); ++i) {
      if (s[i] == '.') { if (dot) return false; dot = true; }
      else if (s[i] >= '0' && s[i] <= '9') ++digs;
      else return false;
    }
    return dot && digs >= 3;
  }

  static bool ParseCoorDms(const std::string& body,
                           double* d1, double* m1, double* s1, char* ns,
                           double* d2, double* m2, double* s2, char* ew) {
    std::vector<std::string> f;
    size_t p = 0;
    while (p <= body.size() && f.size() < 9) {
      size_t q = body.find('|', p);
      if (q == std::string::npos) { f.push_back(body.substr(p)); break; }
      f.push_back(body.substr(p, q - p));
      p = q + 1;
    }
    if (f.size() < 8) return false;
    if (f[3].size() != 1 || f[7].size() != 1) return false;
    *ns = f[3][0]; *ew = f[7][0];
    if ((*ns != 'N' && *ns != 'S') || (*ew != 'E' && *ew != 'W')) return false;
    *d1 = strtod(f[0].c_str(), nullptr);
    *m1 = strtod(f[1].c_str(), nullptr);
    *s1 = strtod(f[2].c_str(), nullptr);
    *d2 = strtod(f[4].c_str(), nullptr);
    *m2 = strtod(f[5].c_str(), nullptr);
    *s2 = strtod(f[6].c_str(), nullptr);
    return true;
  }

  void TryStartUnitConv() {
    if ((mode_ & 8) && is_rambot_) return;
    size_t sz = tail_.size();
    if (sz < 6) return;
    // Skip optional space before '('
    size_t p = sz - 1;
    if (p > 0 && tail_[p - 1] == ' ') --p;
    // Also skip optional ']' if unit was wikilinked
    if (p > 0 && tail_[p - 1] == ']') --p;

    struct UnitRule {
      const char* suf;
      double mul;
      double add;
      bool skip_rambot;
    };
    static const UnitRule kUnits[] = {
      {" miles", 1.609344, 0.0, false},
      {" mile",  1.609344, 0.0, false},
      {" mi",    1.609344, 0.0, false},
      {" kilometers", 0.6213712, 0.0, false},
      {" kilometres", 0.6213712, 0.0, false},
      {" kilometer",  0.6213712, 0.0, false},
      {" kilometre",  0.6213712, 0.0, false},
      {" km",         0.6213712, 0.0, false},
      {" feet",   0.3048, 0.0, false},
      {" foot",   0.3048, 0.0, false},
      {" ft",     0.3048, 0.0, false},
      {" meters", 3.28084, 0.0, false},
      {" metres", 3.28084, 0.0, false},
      {" meter",  3.28084, 0.0, false},
      {" metre",  3.28084, 0.0, false},
      {" m",      3.28084, 0.0, false},
      {" lbs",    0.45359237, 0.0, false},
      {" lb",     0.45359237, 0.0, false},
      {" pounds", 0.45359237, 0.0, false},
      {" kg",     2.2046226, 0.0, false},
      {" mph",    1.609344, 0.0, false},
      {" km/h",   0.6213712, 0.0, false},
      {"\xc2\xb0" "C", 1.8, 32.0, false},
      {"\xc2\xb0" "F", 0.5555556, -17.777778, false},
      {" km&&sup2;", 0.38610216, 0.0, true},
      {" mi&&sup2;", 2.5899881, 0.0, true},
      {" sq mi",     2.5899881, 0.0, false},
      {" yards",  0.9144, 0.0, false},
      {" yd",     0.9144, 0.0, false},
    };
    for (const auto& u : kUnits) {
      if (u.skip_rambot && is_rambot_) continue;
      if (EndsWithAt(p, u.suf)) {
        size_t q = p - strlen(u.suf);
        // Handle wikilink "[unit|" prefix like "[square kilometer|km&&sup2;]"
        if (q > 0 && tail_[q - 1] == '|') {
          size_t lb = tail_.rfind('[', q - 1);
          if (lb != std::string::npos && q - lb < 24 && lb > 0 && tail_[lb - 1] == ' ') {
            q = lb - 1;
          }
        }
        double val = 0.0, ulp = 1.0;
        if (ParseNumBefore(q, &val, &ulp) != std::string::npos && val > 0.0) {
          double yhat = val * u.mul + u.add;
          if (yhat > -1e9 && yhat < 1e12) {
            double sig = fabs(yhat) * 0.035;
            double u_sig = ulp * fabs(u.mul) * 1.5;
            if (u_sig > sig) sig = u_sig;
            if (sig < 0.15) sig = 0.15;
            active_conv_ = true;
            conv_mu_ = yhat;
            conv_sig_ = sig;
            conv_pfx_.clear();
            conv_rule_ = kUnitConv;
          }
        }
        return;
      }
    }
  }

  void ParseInfoLine() {
    // Look at completed line before '\n'
    size_t sz = tail_.size();
    if (sz < 6) return;
    size_t ls = tail_.rfind('\n', sz - 2);
    ls = (ls == std::string::npos) ? 0 : ls + 1;
    std::string ln = tail_.substr(ls, sz - 1 - ls);
    size_t eq = ln.find('=');
    if (eq == std::string::npos || eq > 35) return;
    std::string k = ln.substr(0, eq);
    std::string v = ln.substr(eq + 1);
    // Lowercase key
    for (char& ch : k) if (ch >= 'A' && ch <= 'Z') ch += 32;
    if (k.find("pop") != std::string::npos && k.find("dens") == std::string::npos) {
      double pv = ParseFirstPosNum(v);
      if (pv >= 10.0) info_pop_ = pv;
    } else if (k.find("area") != std::string::npos && k.find("water") == std::string::npos &&
               k.find("code") == std::string::npos) {
      double av = ParseFirstPosNum(v);
      if (av > 0.05) info_area_ = av;
    }
  }

  static double ParseFirstPosNum(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && !(s[i] >= '0' && s[i] <= '9')) ++i;
    if (i >= s.size()) return -1.0;
    long long v = 0;
    int dec = 0, digs = 0;
    bool dot = false;
    for (; i < s.size(); ++i) {
      char ch = s[i];
      if (ch == ',') continue;
      if (ch == '.') { if (dot) break; dot = true; continue; }
      if (ch < '0' || ch > '9') break;
      if (++digs > 12) return -1.0;
      v = v * 10 + (ch - '0');
      if (dot) ++dec;
    }
    if (digs == 0) return -1.0;
    double u = 1.0;
    for (int j = 0; j < dec; ++j) u *= 0.1;
    return (double)v * u;
  }

  void TryTableOrInfoTrigger(char c) {
    // Infobox density = ...
    if (c == ' ' && info_pop_ > 0.0 && info_area_ > 0.0 && !is_rambot_) {
      if (EndsWith("density = ") || EndsWith("density_km2 = ") || EndsWith("bevölkerungsdichte = ")) {
        double dhat = info_pop_ / info_area_;
        if (dhat > 0.1 && dhat < 1e6) {
          active_conv_ = true;
          conv_mu_ = dhat;
          conv_sig_ = dhat * 0.05 + 0.5;
          conv_pfx_.clear();
          conv_rule_ = kInfoDens;
        }
      }
    }
  }

  void ComputePred() {
    rule_ = kNone;
    // 0) Inside "(dec_lat, dec_lon)" immediately after DMS text!
    if ((mode_ & 1) && in_paren_dms_ && have_dms_coord_) {
      if (tail_.size() < paren_dms_pos_ || tail_.size() - paren_dms_pos_ > 40) {
        in_paren_dms_ = false;
      } else {
        std::string cur = tail_.substr(paren_dms_pos_);
        size_t cm = cur.find(", ");
        if (cm == std::string::npos) {
          if (cur.find(',') == std::string::npos) {
            if (FillDecimalProbs(cur, dms_lat_, dms_tol_, ',')) {
              rule_ = kDmsToDec;
              return;
            }
          }
        } else {
          std::string lon_pfx = cur.substr(cm + 2);
          if (FillDecimalProbs(lon_pfx, dms_lon_, dms_tol_, ')')) {
            rule_ = kDmsToDec;
            return;
          }
        }
      }
    }

    // 1) {Mapit-US-cityscale|lat|lon} or {Geolinks-US-cityscale|lat|lon}
    if ((mode_ & 1) && (have_dec_coord_ || have_dms_coord_)) {
      size_t mp = tail_.rfind("{Mapit-US-cityscale|");
      size_t off = 20;
      if (mp == std::string::npos || tail_.size() - mp > 60) {
        mp = tail_.rfind("{Geolinks-US-cityscale|");
        off = 23;
      }
      if (mp != std::string::npos && tail_.size() - mp <= 60) {
        std::string cur = tail_.substr(mp + off);
        if (cur.find('}') == std::string::npos && cur.find('\n') == std::string::npos) {
          size_t bar = cur.find('|');
          if (have_dec_coord_) {
            // Match lat and lon independently, handling stripped trailing zeros!
            if (bar == std::string::npos) {
              std::string s_full = dec_lat_str_ + "|";
              std::string s_strip = StripTrailingZeros(dec_lat_str_) + "|";
              size_t pos = cur.size();
              bool mf = (pos < s_full.size() && memcmp(s_full.data(), cur.data(), pos) == 0);
              bool ms = (pos < s_strip.size() && memcmp(s_strip.data(), cur.data(), pos) == 0);
              if (mf || ms) {
                float p_hit = (pos == 0) ? 0.80f : ((pos < 3) ? 0.90f : 0.95f);
                if (mf && ms && s_full[pos] != s_strip[pos]) {
                  float rem = (1.0f - p_hit) / 254.0f;
                  for (int b = 0; b < 256; ++b) probs_[b] = rem;
                  probs_[(unsigned char)Unmap((unsigned char)s_strip[pos])] = p_hit * 0.70f;
                  probs_[(unsigned char)Unmap((unsigned char)s_full[pos])] = p_hit * 0.30f;
                } else {
                  char ch = ms ? s_strip[pos] : s_full[pos];
                  SetSingleByte((unsigned char)Unmap((unsigned char)ch), p_hit);
                }
                rule_ = kMapitCopy;
                return;
              }
            } else {
              std::string lcur = cur.substr(bar + 1);
              std::string s_full = dec_lon_str_ + "}";
              std::string s_strip = StripTrailingZeros(dec_lon_str_) + "}";
              size_t pos = lcur.size();
              bool mf = (pos < s_full.size() && memcmp(s_full.data(), lcur.data(), pos) == 0);
              bool ms = (pos < s_strip.size() && memcmp(s_strip.data(), lcur.data(), pos) == 0);
              if (mf || ms) {
                float p_hit = (pos == 0) ? 0.85f : ((pos < 3) ? 0.92f : 0.96f);
                if (mf && ms && s_full[pos] != s_strip[pos]) {
                  float rem = (1.0f - p_hit) / 254.0f;
                  for (int b = 0; b < 256; ++b) probs_[b] = rem;
                  probs_[(unsigned char)Unmap((unsigned char)s_strip[pos])] = p_hit * 0.70f;
                  probs_[(unsigned char)Unmap((unsigned char)s_full[pos])] = p_hit * 0.30f;
                } else {
                  char ch = ms ? s_strip[pos] : s_full[pos];
                  SetSingleByte((unsigned char)Unmap((unsigned char)ch), p_hit);
                }
                rule_ = kMapitCopy;
                return;
              }
            }
          }
          if (have_dms_coord_) {
            if (bar == std::string::npos) {
              if (FillDecimalProbs(cur, dms_lat_, dms_tol_ * 4.0, 'Q')) {  // '|' = 'Q'
                rule_ = kDmsToDec;
                return;
              }
            } else {
              std::string lon_pfx = cur.substr(bar + 1);
              if (FillDecimalProbs(lon_pfx, dms_lon_, dms_tol_ * 4.0, 'R')) {  // '}' = 'R'
                rule_ = kDmsToDec;
                return;
              }
            }
          }
        }
      }
    }

    // 2) Active unit conversion / infobox density
    if (active_conv_) {
      if (FillNumberProbs(conv_pfx_, conv_mu_, conv_sig_)) {
        rule_ = conv_rule_;
        return;
      }
    }
  }

  void SetSingleByte(unsigned char target, float p_hit) {
    float rem = (1.0f - p_hit) / 255.0f;
    for (int b = 0; b < 256; ++b) probs_[b] = rem;
    probs_[target] = p_hit;
  }

  // Predict decimal string (e.g. "-73.73352") terminated by term_stored ('Q' or 'R')
  bool FillDecimalProbs(const std::string& pfx, double mu, double sig, unsigned char term_stored) {
    double raw[256] = {};
    double tot = 0.0;
    bool neg = (mu < 0.0);
    double amu = fabs(mu);
    if (pfx.empty()) {
      if (neg) {
        raw[(unsigned char)'-'] = 0.98; tot = 0.98;
      } else {
        return FillPosDecimal(pfx, amu, sig, term_stored);
      }
    } else if (neg) {
      if (pfx[0] != '-') return false;
      return FillPosDecimal(pfx.substr(1), amu, sig, term_stored);
    } else {
      return FillPosDecimal(pfx, amu, sig, term_stored);
    }
    if (tot <= 1e-9) return false;
    double eps = 0.02 / 256.0;
    double sum = 0.0;
    for (int b = 0; b < 256; ++b) {
      probs_[b] = (float)(raw[b] + eps);
      sum += probs_[b];
    }
    float inv = (float)(1.0 / sum);
    for (int b = 0; b < 256; ++b) probs_[b] *= inv;
    return true;
  }

  bool FillPosDecimal(const std::string& pfx, double mu, double sig, unsigned char term_stored) {
    double raw[256] = {};
    double tot = 0.0;
    size_t dot = pfx.find('.');
    if (dot == std::string::npos) {
      // Integer part
      if (!pfx.empty()) {
        double v = strtod(pfx.c_str(), nullptr);
        double m = RCdf(v + 1.0, mu, sig) - RCdf(v, mu, sig);
        raw[(unsigned char)'.'] = m * 0.9;
        raw[term_stored] = m * 0.1;
        tot += m;
      }
      if (pfx != "0") {
        for (int d = 0; d < 10; ++d) {
          if (pfx.empty() && d == 0 && mu >= 1.0) continue;
          std::string np = pfx + (char)('0' + d);
          long long v = strtoll(np.c_str(), nullptr, 10);
          double m = 0.0;
          long long a = v, b = v;
          for (int k = 0; k < 4 && a < 1000; ++k) {
            m += RCdf((double)(b + 1), mu, sig) - RCdf((double)a, mu, sig);
            a *= 10; b = b * 10 + 9;
          }
          raw['0' + d] = m; tot += m;
        }
      }
    } else {
      // Fractional digits: interval [v, v + 10^-dec]
      int dec = (int)(pfx.size() - dot - 1);
      double v = strtod(pfx.c_str(), nullptr);
      double step = 1.0;
      for (int i = 0; i < dec; ++i) step *= 0.1;
      if (dec >= 1) {
        double m = RCdf(v + step * 0.5, mu, sig) - RCdf(v - step * 0.5, mu, sig);
        raw[term_stored] = m * 0.25;
        tot += raw[term_stored];
      }
      double nstep = step * 0.1;
      for (int d = 0; d < 10; ++d) {
        double a = v + d * nstep;
        double m = RCdf(a + nstep, mu, sig) - RCdf(a, mu, sig);
        raw['0' + d] = m; tot += m;
      }
    }
    if (tot <= 1e-12) return false;
    double eps = tot * 0.005;
    double sum = 0.0;
    for (int b = 0; b < 256; ++b) {
      double v = raw[b];
      if ((b >= '0' && b <= '9') || b == '.' || b == term_stored) v += eps;
      else v = eps * 0.02;
      probs_[b] = (float)v;
      sum += v;
    }
    float inv = (float)(1.0 / sum);
    for (int b = 0; b < 256; ++b) probs_[b] *= inv;
    return true;
  }

  // Predict positive number (with optional thousands commas and decimals)
  bool FillNumberProbs(const std::string& pfx, double mu, double sig) {
    if (mu <= 0.0) return false;
    // Strip commas from pfx to get numeric prefix
    std::string clean;
    for (char ch : pfx) if (ch != ',') clean.push_back(ch);
    double raw[256] = {};
    double tot = 0.0;
    size_t dot = clean.find('.');
    if (dot == std::string::npos) {
      if (!clean.empty()) {
        double v = strtod(clean.c_str(), nullptr);
        double m_end = RCdf(v + 0.5, mu, sig) - RCdf(v - 0.5, mu, sig);
        double m_dot = RCdf(v + 1.0, mu, sig) - RCdf(v, mu, sig);
        raw[(unsigned char)' '] = m_end * 0.85;
        raw[(unsigned char)'.'] = m_dot * 0.15;
        tot += m_end * 0.85 + m_dot * 0.15;
        // Comma allowed if >= 1000
        if (mu >= 950.0 && clean.size() <= 3 && pfx.find(',') == std::string::npos) {
          long long a = (long long)v * 1000LL;
          double mc = RCdf((double)(a + 1000), mu, sig) - RCdf((double)a, mu, sig);
          raw[(unsigned char)','] = mc * 0.7;
          tot += raw[(unsigned char)','];
        }
      }
      if (clean != "0") {
        for (int d = 0; d < 10; ++d) {
          if (clean.empty() && d == 0 && mu >= 1.0) continue;
          std::string np = clean + (char)('0' + d);
          long long v = strtoll(np.c_str(), nullptr, 10);
          double m = 0.0;
          long long a = v, b = v;
          for (int k = 0; k < 9 && a <= 1000000000LL; ++k) {
            m += RCdf((double)(b + 1), mu, sig) - RCdf((double)a, mu, sig);
            a *= 10; b = b * 10 + 9;
          }
          raw['0' + d] = m; tot += m;
        }
      }
    } else {
      int dec = (int)(clean.size() - dot - 1);
      double v = strtod(clean.c_str(), nullptr);
      double step = 1.0;
      for (int i = 0; i < dec; ++i) step *= 0.1;
      if (dec >= 1) {
        double m = RCdf(v + step * 0.5, mu, sig) - RCdf(v - step * 0.5, mu, sig);
        raw[(unsigned char)' '] = m * 0.6;
        tot += raw[(unsigned char)' '];
      }
      double nstep = step * 0.1;
      for (int d = 0; d < 10; ++d) {
        double a = v + d * nstep;
        double m = RCdf(a + nstep, mu, sig) - RCdf(a, mu, sig);
        raw['0' + d] = m; tot += m;
      }
    }
    if (tot <= 1e-12) return false;
    double eps = tot * 0.02;
    double sum = 0.0;
    for (int b = 0; b < 256; ++b) {
      double v = raw[b];
      if ((b >= '0' && b <= '9') || b == '.' || b == ',' || b == ' ') v += eps;
      else v = eps * 0.05;
      probs_[b] = (float)v;
      sum += v;
    }
    float inv = (float)(1.0 / sum);
    for (int b = 0; b < 256; ++b) probs_[b] *= inv;
    return true;
  }

  unsigned int mode_ = 0;
  std::vector<std::string> words_;
  bool esc_ = false;
  int code_len_ = 0;
  int code_[3] = {};
  bool dec_upper_ = false;
  bool dec_cap_ = false;
  bool in_tail_ = false;

  std::string tail_;
  bool is_rambot_ = false;
  bool have_dec_coord_ = false;
  std::string dec_lat_str_, dec_lon_str_;
  bool have_dms_coord_ = false;
  bool in_paren_dms_ = false;
  size_t paren_dms_pos_ = 0;
  double dms_lat_ = 0.0, dms_lon_ = 0.0, dms_tol_ = 0.001;
  double info_pop_ = -1.0, info_area_ = -1.0;
  std::vector<int> row_ints_;

  bool active_conv_ = false;
  double conv_mu_ = 0.0, conv_sig_ = 1.0;
  std::string conv_pfx_;
  int conv_rule_ = kNone;

  int rule_ = kNone;
  float probs_[256] = {};
};

#endif
