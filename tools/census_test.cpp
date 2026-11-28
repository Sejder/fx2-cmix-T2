// Offline check of models/census.h on the WRT token stream: per-rule
// coverage, truth-in-mask rate and mask size; census-article token count.
// Usage: census_test english.dic tokens_file [start_token] [n_tokens]
#include "../src/models/census.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
int main(int argc, char** argv) {
  FILE* dic = fopen(argv[1], "rb");
  FILE* in = fopen(argv[2], "rb");
  unsigned long long start = argc > 3 ? strtoull(argv[3], 0, 10) : 0;
  unsigned long long n = argc > 4 ? strtoull(argv[4], 0, 10) : ~0ULL;
  CensusModel m; m.Init(dic);
  fseek(in, start, SEEK_SET);
  bool vocab[256] = {};
  unsigned long long tok[32] = {}, hit[32] = {}; double lsz[32] = {};
  unsigned long long pos = start, art_tokens = 0, census_tokens = 0, census_articles = 0;
  unsigned long long last_art = m.articles(); bool art_census = false;
  unsigned long long first_c = 0, last_c = 0, total = 0;
  int c; int dbg_n = 0; std::map<std::string, unsigned long long> uncov;
  // vocab: assume all bytes seen in file so far count (approximation for mask size)
  for (int b = 0; b < 256; ++b) vocab[b] = true;
  while (n-- && (c = getc(in)) != EOF) {
    int r = m.rule();
    if (getenv("UNCOV") && m.in_census() && !r && ((c >= '0' && c <= '9'))) {
      const std::string& t = m.tail();
      size_t e = t.size();
      while (e > 0 && ((t[e-1] >= '0' && t[e-1] <= '9') || t[e-1] == '.' || t[e-1] == ',')) --e;
      std::string k = t.substr(e > 28 ? e - 28 : 0, e > 28 ? 28 : e);
      for (auto& ch : k) { if (ch >= '0' && ch <= '9') ch = '#'; if (ch == 10) ch = '~'; }
      ++uncov[k];
    }
    if (r) {
      ++tok[r]; if (m.allowed()[c]) ++hit[r];
      else if (getenv("DBG") && atoi(getenv("DBG")) == r && dbg_n++ < 12) {
        std::string t = m.tail(); for (auto& ch : t) if (ch == 10) ch = 126;
        printf("MISS got '%c' allowed:", c);
        for (int b = 0; b < 256; ++b) if (m.allowed()[b]) printf("%c", b);
        printf(" | %s\n", t.substr(t.size() > 200 ? t.size() - 200 : 0).c_str());
      }
      int k = 0; for (int b = 0; b < 256; ++b) k += m.allowed()[b];
      lsz[r] += std::log2((double)k);
    }
    m.ByteUpdate((unsigned char)c);
    ++pos; ++art_tokens; ++total;
    if (m.in_census()) art_census = true;
    if (m.articles() != last_art) {
      if (art_census) { census_tokens += art_tokens; ++census_articles;
        if (!first_c) first_c = pos - art_tokens; last_c = pos; }
      art_tokens = 0; art_census = false; last_art = m.articles();
    }
  }
  printf("tokens %llu census_articles %llu census_tokens %llu first %llu last %llu\n",
      total, census_articles, census_tokens, first_c, last_c);
  if (getenv("UNCOV")) {
    std::vector<std::pair<unsigned long long, std::string>> v;
    unsigned long long tot = 0;
    for (auto& kv : uncov) { v.push_back({kv.second, kv.first}); tot += kv.second; }
    std::sort(v.rbegin(), v.rend());
    printf("uncovered digit tokens %llu\n", tot);
    for (size_t i = 0; i < v.size() && i < 60; ++i) printf("%8llu [%s]\n", v[i].first, v[i].second.c_str());
  }
  for (int r = 1; r < CensusModel::kNumRules; ++r) if (tok[r])
    printf("%-12s tok %9llu hit %.4f avg_log2_mask %.2f\n", CensusModel::RuleName(r), tok[r], (double)hit[r] / tok[r], lsz[r] / tok[r]);
}
