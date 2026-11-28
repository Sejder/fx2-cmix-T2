#ifndef CENSUS_H
#define CENSUS_H

// Census-math model (dev experiment, enabled with CMIX_CENSUS=1).
//
// Rambot US-census stub articles print many numbers that are arithmetic
// functions of numbers printed earlier in the same article (percentages
// k/N, the last race / age share = N - sum, km^2 <-> mi^2, densities =
// population / land area, ...). This model decodes the WRT token stream
// back to text online (strictly causal: only completed tokens), tracks the
// numbers of the current article, recognises the census sentence templates
// and, when it is inside a constrained number, produces the set of legal
// next characters. Predictor turns that set into mixer inputs by
// conditioning the transformer's byte distribution on it.
//
// Determinism: everything is a pure function of the decoded past text,
// computed by the same code in the compressor and the decompressor.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

class CensusModel {
 public:
  enum Rule {
    kNone = 0, kAreaMi, kWaterKm, kWaterPct, kPopDensKm, kPopDensMi,
    kHousDensKm, kHousDensMi, kNonFam, kRace7, kRaceKN, kHhKH, kAge5,
    kAgeKN, kSex, kSex18, kPeopleCopy, kHhCopy, kHhSize, kLat, kLon,
    kMapLat, kMapLon, kFamSize, kNumRules
  };
  static const char* RuleName(int r) {
    static const char* names[] = {"none", "area_mi", "water_km", "water_pct",
        "popdens_km", "popdens_mi", "housdens_km", "housdens_mi", "nonfam",
        "race7", "race_kN", "hh_kH", "age5", "age_kN", "sex", "sex18",
        "people_copy", "hh_copy", "hh_size", "lat", "lon", "map_lat",
        "map_lon", "fam_size"};
    return names[r];
  }

  // Loads the dictionary exactly as preprocessor::Dictionary does (a word is
  // a maximal run of a-z) and builds the decoded-char -> stored-byte table.
  void Init(FILE* dictionary) {
    long saved = ftell(dictionary);
    fseek(dictionary, 0, SEEK_SET);
    std::string line;
    int c;
    while ((c = getc(dictionary)) != EOF) {
      if (c >= 'a' && c <= 'z') line += (char)c;
      else if (!line.empty()) { words_.push_back(line); line.clear(); }
    }
    if (!line.empty()) words_.push_back(line);
    fseek(dictionary, saved, SEEK_SET);
    for (int i = 0; i < 256; ++i) char_to_byte_[i] = -1;
    for (int s = 0; s < 256; ++s) {
      int d = NextChar(s);
      if (char_to_byte_[d] < 0) char_to_byte_[d] = s;
    }
    ResetArticle();
  }

  // Feeds one completed stored byte; recomputes the allowed-next-char set.
  void ByteUpdate(unsigned char stored) {
    Decode(stored);
    ComputeMask();
  }

  int rule() const { return rule_; }
  // allowed[b] for stored byte values b (valid when rule() != kNone).
  const bool* allowed() const { return allowed_byte_; }
  bool in_census() const { return in_census_; }
  unsigned long long articles() const { return articles_; }
  const std::string& tail() const { return tail_; }

 private:
  static int NextChar(int c) {
    if (c >= '{' && c < 127) c += 'P' - '{';
    else if (c >= 'P' && c < 'T') c -= 'P' - '{';
    else if ((c >= ':' && c <= '?') || (c >= 'J' && c <= 'O')) c ^= 0x70;
    if (c == 'X' || c == '`') c ^= 'X' ^ '`';
    return c;
  }

  // Streaming copy of Dictionary::AddToBuffer.
  void Decode(unsigned char stored) {
    int c = NextChar(stored);
    if (esc_) {
      esc_ = false;
      decode_upper_ = false;
      Append((char)c);
      return;
    }
    if (code_len_ > 0) {
      code_[code_len_++] = c;
      if (code_len_ == 2 && c > 0xCF) return;
      unsigned int idx;
      if (code_len_ == 2) {
        idx = 80 + (code_[0] - 0xD0) * 80 + (code_[1] - 0x80);
      } else {
        idx = 3920 + ((code_[0] - 0xF0) * 32 + (code_[1] - 0xD0)) * 80 +
            (code_[2] - 0x80);
      }
      code_len_ = 0;
      EmitWord(idx);
      return;
    }
    if (c == 0x0C) { esc_ = true; return; }
    if (c == 0x07) { decode_upper_ = true; return; }
    if (c == 0x40) { decode_capital_ = true; return; }
    if (c == 0x06) { decode_upper_ = false; return; }
    if (c >= 0x80) {
      if (c > 0xCF) { code_[0] = c; code_len_ = 1; return; }
      EmitWord(c - 0x80);
      return;
    }
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
      decode_upper_ = false;
    }
    if (decode_capital_ || decode_upper_) c = (c - 'a') + 'A';
    decode_capital_ = false;
    Append((char)c);
  }

  void EmitWord(unsigned int idx) {
    if (idx >= words_.size()) { decode_capital_ = false; return; }
    const std::string& w = words_[idx];
    for (size_t i = 0; i < w.size(); ++i) {
      char ch = w[i];
      if ((i == 0 && decode_capital_) || decode_upper_) ch = ch - 'a' + 'A';
      if (i == 0) decode_capital_ = false;
      Append(ch);
    }
  }

  __attribute__((minsize)) void Append(char c) {
    tail_.push_back(c);
    if (tail_.size() > 4096) tail_.erase(0, 2048);
    if (c == '\n' && EndsWithAt(tail_.size(), "<page>\n")) {
      ResetArticle();
      return;
    }
    if (c == ')' || c == '.' || c == ',' || c == ' ' || c == '%' ||
        c == ']' || c == '}' || c == 's' || c == 'd' || c == '(') {
      OnDelimiter();
    }
  }

  void ResetArticle() {
    ++articles_;
    tail_.clear();
    in_census_ = false;
    N_ = H_ = F_ = U_ = N18p_ = Ntot_ = 0;
    tot_km_ = tot_mi_ = land_km_ = land_mi_ = wat_km_ = wat_mi_ = -1;
    tot_km_u_ = tot_mi_u_ = land_km_u_ = land_mi_u_ = wat_km_u_ =
        wat_mi_u_ = 0;
    pdk_ = -1;
    race_cnt_ = race_sum_ = 0;
    age_cnt_ = age_sum_ = 0;
    dec_lat_.clear(); dec_lon_.clear();
    have_dms_ = false;
  }

  bool EndsWithAt(size_t pos, const char* s) const {
    size_t n = strlen(s);
    if (pos < n) return false;
    // ASCII case-insensitive (Rambot templates vary, e.g. "[race (U.S. census)").
    const char* t = tail_.data() + pos - n;
    for (size_t i = 0; i < n; ++i) {
      if (t[i] != s[i] && (t[i] | 32) != (s[i] | 32)) return false;
    }
    return true;
  }
  bool ContainsNear(size_t pos, size_t window, const char* s) const {
    size_t start = pos > window ? pos - window : 0;
    size_t f = tail_.find(s, start);
    return f != std::string::npos && f < pos;
  }

  // Parses the number ending at tail_[end); returns its start or npos.
  // *ulp = 10^-decimals.
  size_t ParseNumberBefore(size_t end, double* out, double* ulp) const {
    size_t p = end;
    while (p > 0 && ((tail_[p - 1] >= '0' && tail_[p - 1] <= '9') ||
                     tail_[p - 1] == ',' || tail_[p - 1] == '.')) --p;
    if (p == end) return std::string::npos;
    long long v = 0;
    int dec = 0, digits = 0;
    bool dot = false;
    for (size_t i = p; i < end; ++i) {
      char ch = tail_[i];
      if (ch == ',') continue;
      if (ch == '.') { if (dot) return std::string::npos; dot = true; continue; }
      if (++digits > 15) return std::string::npos;
      v = v * 10 + (ch - '0');
      if (dot) ++dec;
    }
    if (digits == 0) return std::string::npos;
    double u = 1;
    for (int i = 0; i < dec; ++i) u /= 10;
    *out = v * u;
    if (ulp) *ulp = u;
    return p;
  }
  bool ParseIntBefore(size_t end, int* out) const {
    double v, u;
    if (ParseNumberBefore(end, &v, &u) == std::string::npos || u != 1 ||
        v > 2e9) return false;
    *out = (int)v;
    return true;
  }

  // "X km&&sup2;" or "X [square kilometer|km&&sup2;" ending at pos.
  bool ParseUnitNumber(size_t pos, const char* unit, const char* long_unit,
      double* v, double* u) const {
    size_t q = pos;
    if (!EndsWithAt(q, unit)) return false;
    q -= strlen(unit);
    if (EndsWithAt(q, long_unit)) q -= strlen(long_unit);
    if (q == 0 || tail_[q - 1] != ' ') return false;
    return ParseNumberBefore(q - 1, v, u) != std::string::npos;
  }

  void OnDelimiter() {
    size_t sz = tail_.size();
    if (!in_census_) {
      if (EndsWithAt(sz, "[United States Census Bureau]") ||
          EndsWithAt(sz, "census, the city had a total population of ") ||
          EndsWithAt(sz, "As of the [census]")) {
        in_census_ = true;
      } else if (!EndsWithAt(sz, " total population of ")) {
        return;
      }
    }
    if (Ntot_ == 0 && sz > 1 && tail_[sz - 1] == '.') {
      size_t p = sz - 1;
      double v, u;
      size_t st = ParseNumberBefore(p, &v, &u);
      if (st != std::string::npos && u == 1 &&
          EndsWithAt(st, "total population of ")) Ntot_ = (int)v;
    }
    if (N_ == 0 && EndsWithAt(sz, " families")) {
      size_t pf = sz - 9;
      int F = 0, H = 0, N = 0;
      if (ParseIntBefore(pf, &F)) {
        size_t ph = tail_.rfind(" households, and ", pf);
        if (ph != std::string::npos && ph + 40 >= pf && ParseIntBefore(ph, &H)) {
          size_t pp = tail_.rfind(" people, ", ph);
          if (pp != std::string::npos && pp + 30 >= ph &&
              ParseIntBefore(pp, &N)) {
            N_ = N; H_ = H; F_ = F;
          }
        }
      }
    }
    if (tail_[sz - 1] == ')' && dec_lat_.empty()) {
      size_t w = tail_.rfind("\" West (", sz);
      if (w == std::string::npos) w = tail_.rfind("\" East (", sz);
      if (w != std::string::npos && sz - w < 40) {
        size_t a = w + 8, cm = tail_.find(", ", a);
        if (cm != std::string::npos && cm < sz) {
          dec_lat_ = tail_.substr(a, cm - a);
          dec_lon_ = tail_.substr(cm + 2, sz - 1 - (cm + 2));
        }
      }
    }
    if (U_ == 0 && EndsWithAt(sz, " housing units")) {
      int U = 0;
      if (ParseIntBefore(sz - 14, &U)) U_ = U;
    }
    if (pdk_ < 0 && EndsWithAt(sz, "/km&&sup2; (") &&
        ContainsNear(sz, 60, "population density")) {
      double v, u;
      if (ParseNumberBefore(sz - 12, &v, &u) != std::string::npos) {
        pdk_ = v; pdk_u_ = u;
      }
    }
    // Areas: "<km> km&&sup2; (<mi> mi&&sup2;)" followed by a role phrase.
    if (EndsWithAt(sz, "mi&&sup2;])") || EndsWithAt(sz, "mi&&sup2;)")) {
      size_t q = sz - 1;
      if (tail_[q - 1] == ']') --q;
      double mi, mu, km, ku;
      if (ParseUnitNumber(q, "mi&&sup2;", "[square mile|", &mi, &mu)) {
        // find "km&&sup2;] (" / "km&&sup2; (" before the mi number
        size_t p = q - 9;
        if (EndsWithAt(p, "[square mile|")) p -= 13;
        p -= 1;  // space
        while (p > 0 && ((tail_[p - 1] >= '0' && tail_[p - 1] <= '9') ||
               tail_[p - 1] == ',' || tail_[p - 1] == '.')) --p;
        size_t k = p;
        if (EndsWithAt(k, " (")) {
          k -= 2;
          if (k > 0 && tail_[k - 1] == ']') --k;
          if (ParseUnitNumber(k, "km&&sup2;", "[square kilometer|", &km, &ku)) {
            last_km_ = km; last_ku_ = ku; last_mi_ = mi; last_mu_ = mu;
            have_last_ = true;
            if (tot_km_ < 0 && ContainsNear(k, 80, "total area of ")) {
              tot_km_ = km; tot_km_u_ = ku; tot_mi_ = mi; tot_mi_u_ = mu;
            }
          }
        }
      }
    }
    if (have_last_ && EndsWithAt(sz, " of it is land")) {
      land_km_ = last_km_; land_km_u_ = last_ku_;
      land_mi_ = last_mi_; land_mi_u_ = last_mu_;
      have_last_ = false;
    }
    if (have_last_ && EndsWithAt(sz, " of it is water")) {
      wat_km_ = last_km_; wat_km_u_ = last_ku_;
      wat_mi_ = last_mi_; wat_mi_u_ = last_mu_;
      have_last_ = false;
    }
    if (N_ > 0 && race_cnt_ < 6) {
      static const char* tags[6] = {"% [White (", "% [African American (",
          "% [Native American (", "% [Asian (", "% [Pacific Islander (",
          "% from [Race ("};
      if (EndsWithAt(sz, tags[race_cnt_])) {
        size_t n = strlen(tags[race_cnt_]);
        double v, u;
        if (ParseNumberBefore(sz - n, &v, &u) != std::string::npos) {
          race_sum_ += (int)llround(v * N_ / 100.0);
          ++race_cnt_;
        }
      }
    }
    if (N_ > 0 && age_cnt_ < 4) {
      static const char* tags[4] = {"% under the age of 18,",
          "% from 18 to 24,", "% from 25 to 44,", "% from 45 to 64,"};
      if (EndsWithAt(sz, tags[age_cnt_])) {
        double v, u;
        if (ParseNumberBefore(sz - strlen(tags[age_cnt_]), &v, &u) !=
            std::string::npos) {
          int k = (int)llround(v * N_ / 100.0);
          if (age_cnt_ == 0) N18p_ = N_ - k;
          age_sum_ += k;
          ++age_cnt_;
        }
      }
    }
  }

  static std::string FmtNum(long long k, int dec) {
    // k in units of 10^-dec, with thousands separators.
    char raw[40];
    long long ip = k, fp = 0, p10 = 1;
    for (int i = 0; i < dec; ++i) p10 *= 10;
    ip = k / p10; fp = k % p10;
    int n = snprintf(raw, sizeof(raw), "%lld", ip);
    std::string s;
    for (int i = 0; i < n; ++i) {
      if (i > 0 && (n - i) % 3 == 0) s.push_back(',');
      s.push_back(raw[i]);
    }
    if (dec > 0) {
      char f[24];
      snprintf(f, sizeof(f), ".%0*lld", dec, fp);
      s += f;
    }
    return s;
  }

  // All strings with `dec` decimals whose value, as a rounding of some
  // x in [lo, hi], is possible. Returns false if there are too many.
  bool AddInterval(double lo, double hi, int dec, std::vector<std::string>* c,
      int max_cands = 400) const {
    if (lo < 0) lo = 0;
    if (hi < lo) return false;
    double u = 1;
    for (int i = 0; i < dec; ++i) u /= 10;
    double slack = 1e-7 * (hi + 1);
    long long k0 = (long long)std::ceil((lo - slack) / u - 0.5);
    long long k1 = (long long)std::floor((hi + slack) / u + 0.5);
    if (k0 < 0) k0 = 0;
    if (k1 - k0 + 1 > max_cands || k1 < k0) return false;
    for (long long k = k0; k <= k1; ++k) c->push_back(FmtNum(k, dec));
    return true;
  }

  static void RatioCache(int denom, int dec, int* cached,
      std::vector<std::string>* cache) {
    if (*cached == denom) return;
    *cached = denom;
    cache->clear();
    char b[24];
    for (int k = 0; k <= denom; ++k) {
      snprintf(b, sizeof(b), "%.*f", dec, 100.0 * k / denom);
      if (cache->empty() || (cache->back() != b &&
          (dec != 1 || (*cache)[cache->size() - 2] != b))) {
        cache->emplace_back(b);
        // County articles print one-decimal shares as "24.10".
        if (dec == 1) cache->emplace_back(std::string(b) + "0");
      }
    }
  }
  static void SexCache(int denom, int* cached,
      std::vector<std::string>* cache) {
    if (*cached == denom) return;
    *cached = denom;
    cache->clear();
    char b[24];
    for (int f = 1; f < denom; ++f) {
      double r = 100.0 * (denom - f) / f;
      if (r >= 10.0 && r <= 1000.0) {
        snprintf(b, sizeof(b), "%.1f", r);
        if (cache->empty() || (*cache)[cache->size() - 2] != b) {
          cache->emplace_back(b);
          cache->emplace_back(std::string(b) + "0");
        }
      }
    }
  }

  static std::string Trim(const std::string& x) {
    if (x.find('.') == std::string::npos) return x;
    size_t e = x.size();
    while (e > 0 && x[e - 1] == '0') --e;
    if (e > 0 && x[e - 1] == '.') --e;
    return x.substr(0, e);
  }
  void AddCoord(double v, bool neg, std::vector<std::string>* c) const {
    size_t n0 = c->size();
    const double h = 1.0 / 7200 + 1e-7;
    AddInterval(v - h, v + h, 6, c);
    AddInterval(v - h, v + h, 4, c);
    if (neg) for (size_t i = n0; i < c->size(); ++i) (*c)[i] = "-" + (*c)[i];
  }
  // Parses 'D&&°M'S" North, D&&°M'S" West (' ending at pos.
  bool ParseDms(size_t pos) {
    size_t st = pos > 64 ? pos - 64 : 0;
    size_t f = tail_.find("&&\xc2\xb0", st);
    if (f == std::string::npos || f >= pos) return false;
    size_t b = f;
    while (b > 0 && tail_[b - 1] >= '0' && tail_[b - 1] <= '9') --b;
    std::string w = tail_.substr(b, pos - b);
    int d1, m1, s1, d2, m2, s2, n = 0;
    char h1[8] = {}, h2[8] = {};
    if (sscanf(w.c_str(), "%d&&\xc2\xb0%d'%d\" %7[A-Za-z], %d&&\xc2\xb0%d'%d\" %7[A-Za-z] (%n",
        &d1, &m1, &s1, h1, &d2, &m2, &s2, h2, &n) < 8 || n != (int)w.size())
      return false;
    lat_dms_ = d1 + m1 / 60.0 + s1 / 3600.0;
    lon_dms_ = d2 + m2 / 60.0 + s2 / 3600.0;
    lat_neg_ = h1[0] == 'S';
    lon_neg_ = h2[0] == 'W';
    have_dms_ = true;
    return true;
  }

  // Land area interval in km^2 from the km and mi figures.
  bool LandInterval(double* lo, double* hi) const {
    double km = land_km_, ku = land_km_u_, mi = land_mi_, mu = land_mi_u_;
    if (km < 0) { km = tot_km_; ku = tot_km_u_; mi = tot_mi_; mu = tot_mi_u_; }
    if (km < 0) return false;
    *lo = km - ku / 2; *hi = km + ku / 2;
    if (mi >= 0) {
      double l2 = (mi - mu / 2) * kMi2Km2, h2 = (mi + mu / 2) * kMi2Km2;
      if (l2 > *lo) *lo = l2;
      if (h2 < *hi) *hi = h2;
    }
    if (*hi <= 0 || *lo > *hi) return false;
    if (*lo < 1e-9) *lo = 1e-9;
    return true;
  }

  static bool Match(const std::vector<std::string>& cands,
      const std::string& prefix, char term, bool allowed[256]) {
    bool any = false;
    size_t n = prefix.size();
    for (const auto& c : cands) {
      if (c.size() >= n && memcmp(c.data(), prefix.data(), n) == 0) {
        unsigned char x = c.size() == n ? (unsigned char)term
                                        : (unsigned char)c[n];
        allowed[x] = true;
        any = true;
      }
    }
    return any;
  }

  // size over speed: runs once per byte on census-template text only
  __attribute__((minsize)) void ComputeMask() {
    rule_ = kNone;
    if (esc_ || code_len_ > 0 || decode_capital_ || decode_upper_) return;
    if (tail_.size() < 12) return;
    char last = tail_.back();
    if (!((last >= '0' && last <= '9') || last == '.' || last == ',' ||
          last == ' ' || last == '(' || last == '-' || last == '|')) return;
    size_t pe = tail_.size(), ps = pe;
    while (ps > 0) {
      char ch = tail_[ps - 1];
      if ((ch >= '0' && ch <= '9') || ch == '.' || ch == ',') --ps;
      else break;
    }
    if (ps > 0 && tail_[ps - 1] == '-') --ps;
    if (pe - ps > 16) return;
    // A number must not start with ',' or '.'.
    std::string prefix = tail_.substr(ps, pe - ps);
    if (!prefix.empty() && (prefix[0] == ',' || prefix[0] == '.')) return;
    if (prefix.size() > 1 && prefix[0] == '-' &&
        (prefix[1] == ',' || prefix[1] == '.')) return;
    bool allowed[256] = {};
    int rule = kNone;
    std::vector<std::string>& c = scratch_;
    c.clear();
    char term = ' ';

    // km^2 -> mi^2 conversion (any article).
    if (ps >= 12 && tail_[ps - 1] == '(' && tail_[ps - 2] == ' ') {
      size_t q = ps - 2;
      if (tail_[q - 1] == ']') --q;
      double km, ku;
      if (ParseUnitNumber(q, "km&&sup2;", "[square kilometer|", &km, &ku)) {
        double lo = (km - ku / 2) * kKm2Mi2, hi = (km + ku / 2) * kKm2Mi2;
        // water mi = total mi - land mi as well
        if (in_census_ && EndsWithAt(ps, " (") && tot_mi_ >= 0 &&
            land_mi_ >= 0 && land_km_ >= 0 && wat_km_ < 0 &&
            ContainsNear(ps, 60, "of it is land and ")) {
          double l2 = tot_mi_ - land_mi_ - (tot_mi_u_ + land_mi_u_) / 2;
          double h2 = tot_mi_ - land_mi_ + (tot_mi_u_ + land_mi_u_) / 2;
          if (l2 > lo) lo = l2;
          if (h2 < hi) hi = h2;
        }
        bool ok = false;
        int d0 = (int)llround(-log10(ku));
        for (int d = d0 > 0 ? d0 - 1 : 0; d <= d0 + 1 && d <= 3; ++d) {
          ok |= AddInterval(lo, hi, d, &c);
        }
        if (ok) { rule = kAreaMi; term = ' '; }
      }
    }
    if (!in_census_ && rule == kNone) return;

    if (rule == kNone && EndsWithAt(ps, "of it is land and ") &&
        tot_km_ >= 0 && land_km_ >= 0) {
      double w = tot_km_ - land_km_, e = tot_km_u_ + land_km_u_;
      int d0 = (int)llround(-log10(tot_km_u_));
      bool ok = false;
      // When land == total the text usually says "none of it is ...".
      if (w - e > 0) {
        for (int d = d0; d <= d0 + 1; ++d) ok |= AddInterval(w - e, w + e, d, &c);
      }
      if (ok) { rule = kWaterKm; term = ' '; }
    }
    if (rule == kNone && EndsWithAt(ps, "The total area is ") &&
        tot_km_ > 0 && wat_km_ >= 0) {
      double lo = 100 * (wat_km_ - wat_km_u_ / 2) / (tot_km_ + tot_km_u_ / 2);
      double hi = 100 * (wat_km_ + wat_km_u_ / 2) /
          std::max(1e-9, tot_km_ - tot_km_u_ / 2);
      if (tot_mi_ > 0 && wat_mi_ >= 0) {
        double l2 = 100 * (wat_mi_ - wat_mi_u_ / 2) / (tot_mi_ + tot_mi_u_ / 2);
        double h2 = 100 * (wat_mi_ + wat_mi_u_ / 2) /
            std::max(1e-9, tot_mi_ - tot_mi_u_ / 2);
        if (l2 > lo) lo = l2;
        if (h2 < hi) hi = h2;
      }
      if (hi > 100) hi = 100;
      if (AddInterval(lo, hi, 2, &c)) { rule = kWaterPct; term = '%'; }
    }
    double llo, lhi;
    if (rule == kNone && N_ > 0 && EndsWithAt(ps, " is ") &&
        ContainsNear(ps, 30, "population density") && LandInterval(&llo, &lhi)) {
      if (AddInterval(N_ / lhi, N_ / llo, 1, &c)) { rule = kPopDensKm; term = '/'; }
    }
    if (rule == kNone && EndsWithAt(ps, "/km&&sup2; (")) {
      bool hous = ContainsNear(ps, 70, "average density of ");
      bool pop = !hous && ContainsNear(ps, 70, "population density");
      double dk, du;
      size_t st = ParseNumberBefore(ps - 12, &dk, &du);
      if ((hous || pop) && st != std::string::npos) {
        // The /mi^2 figure is not an exact conversion of the rounded /km^2
        // one (Rambot used slightly different areas): allow 0.15%.
        double lo = (dk - du / 2) * kKm2PerMi2 * (1 - kRel),
            hi = (dk + du / 2) * kKm2PerMi2 * (1 + kRel);
        int cnt = hous ? U_ : N_;
        if (false && cnt > 0 && LandInterval(&llo, &lhi)) {
          double l2 = cnt / (lhi / kMi2Km2) * (1 - kRel),
              h2 = cnt / (llo / kMi2Km2) * (1 + kRel);
          if (l2 > lo) lo = l2;
          if (h2 < hi) hi = h2;
        }
        if (AddInterval(lo, hi, (int)llround(-log10(du)), &c)) {
          rule = hous ? kHousDensMi : kPopDensMi; term = '/';
        }
      }
    }
    if (rule == kNone && U_ > 0 && N_ > 0 &&
        EndsWithAt(ps, "housing units at an average density of ")) {
      double lo = 1e300, hi = -1;
      if (LandInterval(&llo, &lhi)) { lo = U_ / lhi; hi = U_ / llo; }
      if (pdk_ >= 0) {
        double l2 = (pdk_ - pdk_u_ / 2) * U_ / N_,
            h2 = (pdk_ + pdk_u_ / 2) * U_ / N_;
        if (hi < 0) { lo = l2; hi = h2; }
        else { if (l2 > lo) lo = l2; if (h2 < hi) hi = h2; }
      }
      int d = pdk_ >= 0 ? (int)llround(-log10(pdk_u_)) : 1;
      if (hi >= 0 && AddInterval(lo, hi, d, &c)) { rule = kHousDensKm; term = '/'; }
    }
    if (rule == kNone && Ntot_ > 0 && N_ == 0 &&
        (EndsWithAt(ps, "there are ") || EndsWithAt(ps, "there were ")) &&
        ContainsNear(ps, 60, "census")) {
      c.push_back(FmtNum(Ntot_, 0));
      rule = kPeopleCopy; term = ' ';
    }
    if (rule == kNone && H_ > 0 && EndsWithAt(ps, "no husband present, and ")) {
      char b[24];
      for (int d = -2; d <= 1; ++d) {
        int k = H_ - F_ + d;
        if (k >= 0 && k <= H_) {
          snprintf(b, sizeof(b), "%.1f", 100.0 * k / H_);
          c.emplace_back(b);
          c.emplace_back(std::string(b) + "0");
        }
      }
      rule = kNonFam; term = '%';
    }
    if (rule == kNone && N_ > 0 && race_cnt_ == 6 &&
        EndsWithAt(ps, "other races], and ")) {
      int rem = N_ - race_sum_;
      char b[24];
      for (int d = -2; d <= 2; ++d) {
        int k = rem + d;
        if (k >= 0 && k <= N_) {
          snprintf(b, sizeof(b), "%.2f", 100.0 * k / N_);
          c.emplace_back(b);
        }
      }
      rule = kRace7; term = '%';
    }
    if (rule == kNone && N_ > 0 && N_ <= 30000 &&
        (EndsWithAt(ps, "White], ") || EndsWithAt(ps, "American], ") ||
         EndsWithAt(ps, "Asian], ") || EndsWithAt(ps, "Islander], ") ||
         EndsWithAt(ps, "two or more races.  ") ||
         ((EndsWithAt(ps, " is ") || EndsWithAt(ps, " was ")) &&
          ContainsNear(ps, 40, "racial makeup of the ")))) {
      RatioCache(N_, 2, &race_d_, &race_c_);
      if (Match(race_c_, prefix, '%', allowed)) rule = kRaceKN;
    }
    if (rule == kNone && H_ > 0 && H_ <= 30000 &&
        (EndsWithAt(ps, "households out of which ") ||
         EndsWithAt(ps, "living with them, ") ||
         EndsWithAt(ps, "living together, ") ||
         EndsWithAt(ps, "non-families. ") ||
         EndsWithAt(ps, "non-families.  ") ||
         EndsWithAt(ps, "made up of individuals and "))) {
      RatioCache(H_, 1, &hh_d_, &hh_c_);
      if (Match(hh_c_, prefix, '%', allowed)) rule = kHhKH;
    }
    if (rule == kNone && N_ > 0 && age_cnt_ == 4 &&
        EndsWithAt(ps, "from 45 to 64, and ")) {
      int rem = N_ - age_sum_;
      char b[24];
      for (int d = -2; d <= 2; ++d) {
        int k = rem + d;
        if (k >= 0 && k <= N_) {
          snprintf(b, sizeof(b), "%.1f", 100.0 * k / N_);
          c.emplace_back(b);
          c.emplace_back(std::string(b) + "0");
        }
      }
      rule = kAge5; term = '%';
    }
    if (rule == kNone && N_ > 0 && N_ <= 30000 &&
        (EndsWithAt(ps, "spread out with ") ||
         EndsWithAt(ps, "under the age of 18, ") ||
         EndsWithAt(ps, "from 18 to 24, ") ||
         EndsWithAt(ps, "from 25 to 44, "))) {
      RatioCache(N_, 1, &age_d_, &age_c_);
      if (Match(age_c_, prefix, '%', allowed)) rule = kAgeKN;
    }
    if (rule == kNone && N_ > 1 && N_ <= 30000 &&
        (EndsWithAt(ps, "For every 100 females there are ") ||
         EndsWithAt(ps, "For every 100 females there were "))) {
      SexCache(N_, &sex_d_, &sex_c_);
      if (Match(sex_c_, prefix, ' ', allowed)) rule = kSex;
    }
    if (rule == kNone && N18p_ > 1 && N18p_ <= 30000 &&
        (EndsWithAt(ps, "age 18 and over, there are ") ||
         EndsWithAt(ps, "age 18 and over, there were "))) {
      SexCache(N18p_, &sex18_d_, &sex18_c_);
      if (Match(sex18_c_, prefix, ' ', allowed)) rule = kSex18;
    }
    if (rule == kNone && H_ > 0 &&
        (EndsWithAt(ps, "There are ") || EndsWithAt(ps, "There were ")) &&
        ContainsNear(ps, 30, "of any race.")) {
      c.push_back(FmtNum(H_, 0));
      rule = kHhCopy; term = ' ';
    }
    if (rule == kNone && H_ > 0 && N_ > 0 &&
        EndsWithAt(ps, "average household size is ")) {
      double r = (double)N_ / H_;
      if (AddInterval(r * 0.9, r + 0.005, 2, &c)) { rule = kHhSize; term = ' '; }
    }
    if (rule == kNone && H_ > F_ && F_ > 0 && N_ > 0 &&
        EndsWithAt(ps, "average family size is ")) {
      size_t q = tail_.rfind("household size is ", ps);
      double hs, hu;
      if (q != std::string::npos && ps - q < 80 &&
          ParseNumberBefore(tail_.find(' ', q + 18), &hs, &hu) == q + 18) {
        double hi = (double)(N_ - (H_ - F_)) / F_ + 0.005;
        if (AddInterval(hs - 0.005, hi, 2, &c)) { rule = kFamSize; term = '.'; }
      }
    }
    // Coordinates: D&&°M'S" North, D&&°M'S" West (lat, lon)
    if (rule == kNone && (EndsWithAt(ps, "\" West (") ||
        EndsWithAt(ps, "\" East ("))) {
      if (ParseDms(ps)) {
        AddCoord(lat_dms_, lat_neg_, &c);
        rule = kLat; term = ',';
      }
    }
    if (rule == kNone && have_dms_ && EndsWithAt(ps, ", ") &&
        (ContainsNear(ps, 24, "\" West (") || ContainsNear(ps, 24, "\" East ("))) {
      AddCoord(lon_dms_, lon_neg_, &c);
      rule = kLon; term = ')';
    }
    if (rule == kNone && EndsWithAt(ps, "Mapit-US-cityscale|")) {
      if (!dec_lat_.empty()) { c.push_back(dec_lat_); c.push_back(Trim(dec_lat_)); }
      else if (have_dms_) AddCoord(lat_dms_, lat_neg_, &c);
      if (!c.empty()) { rule = kMapLat; term = '|'; }
    }
    if (rule == kNone && tail_[ps - 1] == '|' &&
        ContainsNear(ps, 32, "Mapit-US-cityscale|")) {
      if (!dec_lon_.empty()) { c.push_back(dec_lon_); c.push_back(Trim(dec_lon_)); }
      else if (have_dms_) AddCoord(lon_dms_, lon_neg_, &c);
      if (!c.empty()) { rule = kMapLon; term = '}'; }
    }
    if (rule == kNone) return;
    if (!c.empty() && !Match(c, prefix, term, allowed)) return;
    // Map decoded chars to stored bytes.
    bool any = false;
    for (int i = 0; i < 256; ++i) allowed_byte_[i] = false;
    for (int ch = 0; ch < 256; ++ch) {
      if (allowed[ch] && char_to_byte_[ch] >= 0) {
        allowed_byte_[char_to_byte_[ch]] = true;
        any = true;
      }
    }
    if (any) rule_ = rule;
  }

  static constexpr double kRel = 0.005;
  static constexpr double kKm2Mi2 = 0.386102158542446;   // mi^2 per km^2
  static constexpr double kMi2Km2 = 2.589988110336;      // km^2 per mi^2
  static constexpr double kKm2PerMi2 = 2.589988110336;   // /km^2 -> /mi^2

  std::vector<std::string> words_;
  int char_to_byte_[256];
  bool esc_ = false, decode_upper_ = false, decode_capital_ = false;
  int code_[3] = {0, 0, 0};
  int code_len_ = 0;
  std::string tail_;

  bool in_census_ = false;
  int N_ = 0, H_ = 0, F_ = 0, U_ = 0, N18p_ = 0, Ntot_ = 0;
  double tot_km_, tot_mi_, land_km_, land_mi_, wat_km_, wat_mi_;
  double tot_km_u_, tot_mi_u_, land_km_u_, land_mi_u_, wat_km_u_, wat_mi_u_;
  double last_km_ = 0, last_ku_ = 0, last_mi_ = 0, last_mu_ = 0;
  bool have_last_ = false;
  double pdk_ = -1, pdk_u_ = 0.1;
  int race_cnt_ = 0, race_sum_ = 0, age_cnt_ = 0, age_sum_ = 0;
  int race_d_ = -1, hh_d_ = -1, age_d_ = -1, sex_d_ = -1, sex18_d_ = -1;
  std::vector<std::string> race_c_, hh_c_, age_c_, sex_c_, sex18_c_;
  std::vector<std::string> scratch_;

  std::string dec_lat_, dec_lon_;
  bool have_dms_ = false, lat_neg_ = false, lon_neg_ = false;
  double lat_dms_ = 0, lon_dms_ = 0;
  int rule_ = kNone;
  unsigned long long articles_ = 0;
  bool allowed_byte_[256] = {};
};

#endif
