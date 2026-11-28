// reorder_test <dir>: runs reorder() of article_reorder.h in <dir> (needs .main and
// .new_article_order there) -> <dir>/.main_reordered. Build once with
// -DORDER_AS_RANKS (rank text) and once with -DORDER_AS_RANKS -DORDER_GRAPH_CODE
// (order_code bitstream) + ../../src/readalike_prepr/order_graph.cpp; outputs must be identical.
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int wfgets(char *str, int count, FILE *fp) {
  int c, i = 0;
  while (i < count - 1 && ((c = getc(fp)) != EOF)) { str[i++] = c; if (c == '\n') break; }
  str[i] = 0;
  return i;
}
void wfputs(const char *str, FILE *fp) { for (; *str; str++) putc(*str, fp); }
#include "../../src/readalike_prepr/article_reorder.h"
int main(int argc, char **argv) {
  if (argc < 2 || chdir(argv[1])) return 1;
  reorder();
  return 0;
}
