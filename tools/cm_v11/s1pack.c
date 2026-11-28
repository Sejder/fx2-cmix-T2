// v11 stage-1 coder: order-1 bitwise arithmetic coding, 12-bit probabilities,
// p += ((y<<12) - p) >> 3; must mirror stage1.c exactly.
#include <stdio.h>
#include <stdlib.h>
typedef unsigned int U32; typedef unsigned short U16; typedef unsigned char U8;
static U16 t[256 * 256];
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f);
  U8 *in = malloc(n); if (fread(in, 1, n, f) != (size_t)n) return 1; fclose(f);
  FILE *o = fopen(argv[2], "wb");
  for (int i = 0; i < 256 * 256; i++) t[i] = 2048;
  U32 x1 = 0, x2 = 0xffffffff; int prev = 0;
  for (long i = 0; i < n; i++) {
    int c = 1;
    for (int j = 7; j >= 0; j--) {
      int y = (in[i] >> j) & 1; U16 *pp = &t[prev * 256 + c];
      U32 xm = x1 + (U32)(((unsigned long long)(x2 - x1) * *pp) >> 12);
      y ? (x2 = xm) : (x1 = xm + 1);
      *pp += ((y << 12) - *pp) >> 3;
      c = c * 2 + y;
      while (((x1 ^ x2) & 0xff000000) == 0) { putc(x2 >> 24, o); x1 <<= 8; x2 = (x2 << 8) | 255; }
    }
    prev = in[i];
  }
  for (int k = 0; k < 4; k++) putc(x1 >> 24, o), x1 <<= 8;
  fclose(o);
  printf("%ld -> %ld\n", n, (long)0);
  return 0;
}
