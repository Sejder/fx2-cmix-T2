#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
static void *al(unsigned long n){ return calloc(n,1); }
int main(int argc,char**argv){
  FILE*f=fopen(argv[2],"rb"); fseek(f,0,2); long n=ftell(f); rewind(f); U8*in=malloc(n+8); n=fread(in,1,n,f); fclose(f);
  minit(al); FILE*o=fopen(argv[3],"wb");
  if(argv[1][0]=='c'){
    e8e9(in,n,1); fwrite(&n,4,1,o); U32 x1=0,x2=0xffffffff; long i; int j;
    long cut = getenv("CUT") ? atol(getenv("CUT")) : -1;
    for(i=0;i<n;i++) { if (i == cut) fprintf(stderr, "CUTPOS %ld\n", ftell(o)); for(j=7;j>=0;j--){ int y=(in[i]>>j)&1; U32 xm=x1+(U32)(((unsigned long long)(x2-x1)*predict())>>12);
      y?(x2=xm):(x1=xm+1); upd(y); while(((x1^x2)&0xff000000)==0){ putc(x2>>24,o); x1<<=8; x2=(x2<<8)|255; } } }
    putc(x1>>24,o); putc(255,o); putc(255,o); putc(255,o);
  } else {
    U32 N=*(U32*)in; U8*p=in+4; U8*out=malloc(N+8); U32 x1=0,x2=0xffffffff,x=0,i; int j;
    for(j=0;j<4;j++) x=(x<<8)|*p++;
    for(i=0;i<N;i++){ int c=0; for(j=0;j<8;j++){ U32 xm=x1+(U32)(((unsigned long long)(x2-x1)*predict())>>12); int y=x<=xm;
      y?(x2=xm):(x1=xm+1); upd(y); c=c*2+y; while(((x1^x2)&0xff000000)==0){ x1<<=8; x2=(x2<<8)|255; x=(x<<8)|(p<in+n?*p:255); p++; } } out[i]=c; }
    e8e9(out,N,0); fwrite(out,1,N,o);
  }
  fclose(o); return 0;
}
