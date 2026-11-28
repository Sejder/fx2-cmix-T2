// order2 encoder/verifier: oc_tool <dir with .main> <order ids file> <out> [L M lim]
// build: clang++ -O3 -std=c++17 -DORDER_AS_RANKS oc_tool.cpp ../../src/readalike_prepr/order_graph.cpp
// Encodes the article order with order_code.h, decodes it again and checks.
#define ORDER_GRAPH_CODE
#define ORDER_GRAPH_TOOL
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <chrono>
#include <unistd.h>
int wfgets(char *str, int count, FILE *fp) {
  int c, i = 0;
  while (i < count - 1 && ((c = getc(fp)) != EOF)) { str[i++] = c; if (c == '\n') break; }
  str[i] = 0;
  return i;
}
void wfputs(const char *str, FILE *fp) { for (; *str; str++) putc(*str, fp); }
#include "../../src/readalike_prepr/article_reorder.h"
#include "../../src/readalike_prepr/order_code.h"

int main(int argc, char **argv) {
  if (chdir(argv[1])) return 1;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> id2page = OrderIdToPage();
  auto t1 = std::chrono::steady_clock::now();
  oc::Graph g;
  OrderBuildGraph(g, id2page);
  auto t2 = std::chrono::steady_clock::now();
  std::vector<int> order;
  FILE *f = fopen(argv[2], "r");
  int v;
  while (fscanf(f, "%d", &v) == 1) order.push_back(v);
  fclose(f);
  std::vector<uint8_t> buf;
  oc::Code(true, g, order, buf);
  auto t3 = std::chrono::steady_clock::now();
  std::vector<int> dec;
  std::vector<uint8_t> b2 = buf;
  oc::Code(false, g, dec, b2);
  auto t4 = std::chrono::steady_clock::now();
  auto s = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  printf("bytes %zu ok %d  remap %.1fs graph %.1fs enc %.1fs dec %.1fs (n=%d nb=%zu)\n", buf.size(),
         (int)(dec == order), s(t0, t1), s(t1, t2), s(t2, t3), s(t3, t4), g.n, order.size());
  f = fopen(argv[3], "wb");
  fwrite(buf.data(), 1, buf.size(), f);
  fclose(f);
  return dec == order ? 0 : 2;
}
