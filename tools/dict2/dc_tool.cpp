// dc_tool <.main> <english.dic> <out.dc>: builds the vocabulary of .main, codes the
// dictionary with dict_code.h, decodes it again and checks it byte for byte.
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#define DC_STATS
#include "../../src/readalike_prepr/dict_code.h"
static std::vector<char> slurp(const char* p) {
  FILE* f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<char> b(n); if (fread(b.data(), 1, n, f) != (size_t)n) exit(1); fclose(f); return b;
}
int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  std::vector<char> text = slurp(argv[1]), dic = slurp(argv[2]);
  dc::Vocab V; dc::BuildVocab(text.data(), text.size(), V);
  auto t1 = std::chrono::steady_clock::now();
  std::vector<std::string> words; std::string w;
  for (char ch : dic) { if (ch == '\n') { words.push_back(w); w.clear(); } else w.push_back(ch); }
  std::vector<uint8_t> buf; dc::Code(true, V, words, buf);
  auto t2 = std::chrono::steady_clock::now();
  std::vector<std::string> dec; std::vector<uint8_t> b2 = buf; dc::Code(false, V, dec, b2);
  std::string out; for (auto& x : dec) out += x + "\n";
  bool ok = out.size() == dic.size() && memcmp(out.data(), dic.data(), dic.size()) == 0;
  auto t3 = std::chrono::steady_clock::now();
  auto s = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  printf("vocab %zu words, bytes %zu ok %d  vocab %.1fs enc %.2fs dec %.2fs\n", V.A.size(), buf.size(), (int)ok, s(t0, t1), s(t1, t2), s(t2, t3));
  printf("enc bytes: type %zu | NEW rb %zu idx %zu | IN b %zu rb %zu idx %zu\n", dc::g_dc[0], dc::g_dc[1], dc::g_dc[2], dc::g_dc[3], dc::g_dc[4], dc::g_dc[5]);
  FILE* f = fopen(argv[3], "wb"); fwrite(buf.data(), 1, buf.size(), f); fclose(f);
  return ok ? 0 : 2;
}
