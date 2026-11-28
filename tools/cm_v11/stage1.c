// v11 stage 1: decode stage 2 (order-1 coder, see s1pack.c) into a fixed RWX
// mapping at S2BASE and enter it with the payload bounds.
typedef unsigned int U32; typedef unsigned short U16; typedef unsigned char U8;
static long sc(long n,long a,long b,long c,long d,long e,long f){ long r; register long r10 __asm__("r10")=d; register long r8 __asm__("r8")=e; register long r9 __asm__("r9")=f;
  __asm__ volatile("syscall":"=a"(r):"a"(n),"D"(a),"S"(b),"d"(c),"r"(r10),"r"(r8),"r"(r9):"rcx","r11","memory"); return r; }
extern const U8 s2[], s2e[], pl[], ple[];
__attribute__((used)) void c1(long *sp){
  U8 *m=(U8*)sc(9,S2BASE,S2MEM,7,0x32,-1,0);
  U16 *t=(U16*)sc(9,0,256*256*2,3,0x22,-1,0);
  for (U32 i=0;i<256*256;i++) t[i]=2048;
  const U8 *p=s2; U32 x1=0,x2=0xffffffff,x=0; int j;
  for(j=0;j<4;j++) x=(x<<8)|*p++;
  U32 prev=0;
  for (U32 i=0;i<S2LEN;i++){ U32 c=1;
    for(j=0;j<8;j++){ U16 *pp=&t[prev*256+c]; U32 xm=x1+(U32)(((unsigned long long)(x2-x1)* *pp)>>12); int y=x<=xm;
      y?(x2=xm):(x1=xm+1); *pp+=((y<<12)-*pp)>>3; c=c*2+y;
      while(((x1^x2)&0xff000000)==0){ x1<<=8; x2=(x2<<8)|255; x=(x<<8)|(p<s2e?*p:255); p++; } }
    m[i]=(U8)c; prev=(U8)c; }
  ((void(*)(long*,const U8*,const U8*))(m+S2ENTRY))(sp,pl,ple);
}
__asm__(".globl _start\n_start: mov %rsp,%rdi\n and $-16,%rsp\n call c1\n"
 ".section .rodata\n.globl s2\n.globl s2e\n.globl pl\n.globl ple\ns2: .incbin \"S2CM\"\ns2e:\npl: .incbin \"PAYLOAD\"\nple:\n.text\n");
