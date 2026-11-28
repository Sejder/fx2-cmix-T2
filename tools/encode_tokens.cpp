// Writes the WRT-encoded token stream of a text file (same transform as
// preprocessor::encode_text, no segment header). Usage: dic in out
#include "../src/preprocess/dictionary.h"
#include <cstdio>
int main(int argc, char** argv) {
  FILE* dic = fopen(argv[1], "rb"); FILE* in = fopen(argv[2], "rb");
  FILE* tmp = tmpfile(); FILE* out = fopen(argv[3], "wb");
  fseek(in, 0, SEEK_END); long len = ftell(in); fseek(in, 0, SEEK_SET);
  preprocessor::Dictionary d(dic, true, false);
  d.Encode(in, (int)len, tmp);
  rewind(tmp); int c;
  while ((c = getc(tmp)) != EOF) {
    if (c>='{' && c<127) c+='P'-'{';
    else if (c>='P' && c<'T') c-='P'-'{';
    else if ( (c>=':' && c<='?') || (c>='J' && c<='O') ) c^=0x70;
    if (c=='X' || c=='`') c^='X'^'`';
    putc(c, out);
  }
}
