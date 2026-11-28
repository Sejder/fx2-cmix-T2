// Standalone preprocess round trip (no cmix): build with g++ -O2 -w -I src tools/xxlinks/pp_roundtrip.cpp;
// run "enc enwik9" in a dir holding .new_article_order, then "dec .ready4cmix" and cmp enwik9_uncompressed.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <string>
#include <vector>
#include "readalike_prepr/article_reorder.h"
#include "readalike_prepr/phda9_preprocess.h"
#include "readalike_prepr/misc.h"
int main(int argc, char** argv) {
  if (argc >= 3 && !strcmp(argv[1], "enc")) {
    split4Comp(argv[2]);
    reorder();
    phda9_prepr();
    cat(".main_phda9prepr", ".intro", "un1");
    cat("un1", ".coda", ".ready4cmix");
    return 0;
  }
  if (argc >= 3 && !strcmp(argv[1], "dec")) {  // argv[2] = ready4cmix-like file
    cat(argv[2], "/dev/null", ".input_decomp");
    split4Decomp();
    phda9_resto();
    sort();
    cat(".intro_decomp", ".main_decomp_restored_sorted", "un1_d");
    cat("un1_d", ".coda_decomp", "enwik9_uncompressed");
    return 0;
  }
  fprintf(stderr, "usage\n"); return 1;
}
