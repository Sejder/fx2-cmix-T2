// v11 stage 2: the v10 CM stub (decodes the payload, writes it to a memfd and
// execveat()s it), built flat at a fixed address and entered from stage 1.
#include "model.h"
static long sc(long n,long a,long b,long c,long d,long e,long f){ long r; register long r10 __asm__("r10")=d; register long r8 __asm__("r8")=e; register long r9 __asm__("r9")=f;
  __asm__ volatile("syscall":"=a"(r):"a"(n),"D"(a),"S"(b),"d"(c),"r"(r10),"r"(r8),"r"(r9):"rcx","r11","memory"); return r; }
static void *al(unsigned long n){ return (void*)sc(9,0,n,3,0x22,-1,0); }
void *memset(void *d,int c,unsigned long n){ U8*p=d; while(n--)*p++=c; return d; }
void *memcpy(void *d,const void *s,unsigned long n){ U8*p=d; const U8*q=s; while(n--)*p++=*q++; return d; }
__attribute__((used,section(".text.s2entry"))) void s2main(long *sp, const U8 *pl, const U8 *ple){
  long argc=sp[0]; char **argv=(char**)(sp+1), **envp=argv+argc+1;
  minit(al); const U8 *p=pl; U32 N=*(const U32*)p; p+=4; U8 *out=al(N);
  U32 x1=0,x2=0xffffffff,x=0,i; int j; for(j=0;j<4;j++) x=(x<<8)|*p++;
  for(i=0;i<N;i++){ int c=0; for(j=0;j<8;j++){ U32 xm=x1+(U32)(((unsigned long long)(x2-x1)*predict())>>12); int y=x<=xm;
    y?(x2=xm):(x1=xm+1); upd(y); c=c*2+y; while(((x1^x2)&0xff000000)==0){ x1<<=8; x2=(x2<<8)|255; x=(x<<8)|(p<ple?*p:255); p++; } } out[i]=c; }
  e8e9(out,N,0);
  int fd=sc(319,(long)"",0,0,0,0,0); sc(1,fd,(long)out,N,0,0,0);
  sc(322,fd,(long)"",(long)argv,(long)envp,0x1000,0); sc(60,127,0,0,0,0,0);
}
