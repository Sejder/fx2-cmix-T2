// Small CM model for x86-64 executables (lpaq + bit-history + x86-64 exe + stride + 2x match + 3x APM).
#ifndef AR
#define AR 5
#endif
#ifndef FW
#define FW 1
#endif
#ifndef DK
#define DK 0
#endif
#ifndef LIM
#define LIM 255
#endif
#ifndef SH
#define SH 12
#endif
#ifndef LR2
#define LR2 1
#endif
#ifndef LR
#define LR 3
#endif
#ifndef QR
#define QR 6
#endif
#ifndef WI
#define WI 2048
#endif
#ifndef SH2
#define SH2 13
#endif
#ifndef MINLEN
#define MINLEN 4
#endif
typedef unsigned int U32; typedef unsigned short U16; typedef unsigned char U8;
#ifndef TB
#define TB 22
#endif
#ifndef NI
#define NI 44
#endif          /* context-hash inputs */
#define NIN (NI*3+5)   /* mixer inputs */
static short st_tab[4096];
static int sq(int d){ if(d>2047)return 4095; if(d<-2047)return 1; int w=d&127; d=(d>>7)+16;
  static const short t[33]={1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,2549,2994,3348,3607,3785,3901,3975,4024,4050,4068,4079,4085,4089,4092,4093,4094};
  return (t[d]*(128-w)+t[d+1]*w+64)>>7; }
typedef struct { U16 p,q; U8 n, k, st, z; } Slot;
static U16 SM[NI][256]; static U8 SMN[NI][256];
static U16 I1[256], *I2, Iop[256]; static U32 ep;
static Slot *T[NI];
static U32 H[NI], idx[NI];
static int *W; static U16 *MC; static int X[NIN], nx;
static U16 *A1, *A2, *A3;          /* APMs */
static U8 *buf; static U32 pos, mpos, mlen, mpos2, mlen2; static U32 *MT, *MT2; static U16 MS[64*2], MS2[64*2];
#define NM 8
static U32 mc[8]; static int mp[8]; static int *W2; static int fp;
static U32 c0=1, c4, c8, bp, wh, pr, a1i, a2i, a3i, msel, msel2;
static int dt[256];
/* x86-64 instruction parser state */
static U32 ex_st, ex_op, ex_pop, ex_p2op, ex_rex, ex_mrm, ex_pmrm, ex_disp, ex_imm, ex_vmap, ex_f6;
static __attribute__((noinline)) U32 hh(U32 a,U32 b){ a=(a^b)*0x9E3779B1u; return a^(a>>15); }
static void minit(void *(*al)(unsigned long)){
  int i,x=0; for(i=-2047;i<=2047;i++){ int v=sq(i); for(;x<=v;x++) st_tab[x]=i; } for(;x<4096;x++) st_tab[x]=2047;
  for(i=0;i<256;i++) dt[i]=65536/(i+2);
  for(i=0;i<NI;i++) T[i]=al(sizeof(Slot)<<TB);
  MC=al(2*NM*65536); W=al(sizeof(int)*NIN*NM*65536); for(i=0;i<NIN*NM*65536;i++) W[i]=WI; W2=al(sizeof(int)*8*2048); for(i=0;i<8*2048;i++) W2[i]=65536/NM;
  A1=al(2*33*65536); A2=al(2*33*65536); A3=al(2*33*65536);
  for(i=0;i<33*65536;i++) A1[i]=A2[i]=A3[i]=sq(((i%33)-16)*128)*16;
  buf=al(1<<24); I2=al(2<<16); MT=al(4<<20); MT2=al(4<<20);
  for(i=0;i<128;i++) MS[i]=MS2[i]=32768;
  { int j,k; for(j=0;j<256;j++){ int t=j>>1, n0=t/11, n1=t%11; U16 pv=(U16)(((n1*2+1)*32768)/(n0+n1+1)); for(k=0;k<NI;k++) SM[k][j]=pv; } }
}
static __attribute__((noinline)) void exe_upd(U8 c){
  if(ex_st==7){ if(--ex_disp==0) ex_st=ex_imm?8:0; return; }
  if(ex_st==8){ if(--ex_imm==0) ex_st=0; return; }
  if(ex_st==6){
    if((ex_mrm>>6)==0 && (c&7)==5) ex_disp=4;
    ex_st=ex_disp?7:(ex_imm?8:0); return;
  }
  if(ex_st==5){
    ex_pmrm=ex_mrm; ex_mrm=c; Iop[ex_op&255]=(Iop[ex_op&255]<<8)|c;
    if(ex_f6 && ((c>>3)&7)<2) ex_imm=ex_f6;
    ex_f6=0;
    U32 mod=c>>6, rm=c&7;
    ex_disp=(mod==1)?1:((mod==2||(mod==0&&rm==5))?4:0);
    if(mod!=3 && rm==4) ex_st=6;
    else ex_st=ex_disp?7:(ex_imm?8:0);
    return;
  }
  if(ex_st==3){ ex_vmap=c&31; ex_st=4; return; }
  if(ex_st==4){ ex_st=9; return; }
  if(ex_st==9){
    ex_p2op=ex_pop; ex_pop=ex_op; ex_op=0x200|c; ex_imm=(ex_vmap==3)?1:0;
    ex_st=(c==0x77)?0:5; return;
  }
  if(ex_st==2){ ex_p2op=ex_pop; ex_pop=ex_op; ex_op=0x300|c; ex_st=5; return; }
  if(ex_st==1){
    if(c==0x38||c==0x3A){ ex_imm=(c==0x3A)?1:0; ex_st=2; return; }
    ex_p2op=ex_pop; ex_pop=ex_op; ex_op=0x100|c; ex_imm=0;
    if((c&0xF0)==0x80){ ex_imm=4; ex_st=8; return; }
    if(c==0x05||c==0x07||c==0x0B||c==0x31||c==0x77||c==0xA2||(c>=0xC8&&c<=0xCF)){ ex_st=0; return; }
    if(c==0x70||(c>=0x71&&c<=0x73)||c==0xA4||c==0xAC||c==0xBA||c==0xC2||(c>=0xC4&&c<=0xC6)) ex_imm=1;
    ex_st=5; return;
  }
  if((c&0xF0)==0x40){ ex_rex=c; return; }
  if(c==0x66||c==0x67||c==0xF2||c==0xF3||c==0x64||c==0x2E||c==0x3E||c==0xF0){ ex_rex=(ex_rex&0x1F)|(c&0xE0); return; }
  if(c==0x0F){ ex_st=1; return; }
  if(c==0xC4){ ex_st=3; return; }
  if(c==0xC5){ ex_vmap=1; ex_st=4; return; }
  ex_p2op=ex_pop; ex_pop=ex_op; ex_op=c; ex_imm=0; ex_f6=0;
  U32 rex=ex_rex; ex_rex=0;
  if((c<0x40 && (c&7)<4) || c==0x63 || (c>=0x84&&c<=0x8F) || (c>=0xD0&&c<=0xD3) || c==0xFE || c==0xFF){ ex_st=5; return; }
  if(c==0x69||c==0x81||c==0xC7){ ex_imm=4; ex_st=5; return; }
  if(c==0x6B||c==0x80||c==0x83||c==0xC0||c==0xC1||c==0xC6){ ex_imm=1; ex_st=5; return; }
  if(c==0xF6||c==0xF7){ ex_f6=(c==0xF6)?1:4; ex_st=5; return; }
  if((c<0x40 && (c&7)==4) || c==0x6A || (c>=0x70&&c<=0x7F) || c==0xA8 || (c>=0xB0&&c<=0xB7) || c==0xCD || c==0xEB){ ex_imm=1; ex_st=8; return; }
  if((c<0x40 && (c&7)==5) || c==0x68 || c==0xA9 || c==0xE8 || c==0xE9){ ex_imm=4; ex_st=8; return; }
  if(c>=0xB8 && c<=0xBF){ ex_imm=(rex&8)?8:4; ex_st=8; return; }
  if(c==0xC2){ ex_imm=2; ex_st=8; return; }
  ex_st=0;
}
static int predict(void){
  int i; nx=0;
  for(i=0;i<NI;i++){
    U32 h=hh(H[i], c0*0x2F0B4A13u+i); Slot *s=&T[i][h>>(32-TB)];
    U8 k=(U8)h|1; if(s->k!=k){ s->k=k; s->p=s->q=32768; s->n=0; s->st=0; }
    idx[i]=(U32)(s-T[i]);
    int st=st_tab[s->p>>4];
    X[nx++]=st; X[nx++]=st_tab[s->q>>4]; X[nx++]=st_tab[SM[i][s->st]>>4];
  }
  /* match model 1 (4-byte) */
  { int e=0; if(mlen){ e=((buf[mpos]|256)>>(7-bp))&1; if((((buf[mpos]|256)>>(8-bp)))!=c0) mlen=0; }
    U32 l=mlen>15?15:mlen; msel=(l*2+e)&63; int st=st_tab[MS[msel]>>4];
    X[nx++]=mlen?st:0; X[nx++]=mlen?(e?256:-256)*(l>4?4:l):0; }
  /* match model 2 (6-byte) */
  { int e=0; if(mlen2){ e=((buf[mpos2]|256)>>(7-bp))&1; if((((buf[mpos2]|256)>>(8-bp)))!=c0) mlen2=0; }
    U32 l=mlen2>15?15:mlen2; msel2=(l*2+e)&63; int st=st_tab[MS2[msel2]>>4];
    X[nx++]=mlen2?st:0; X[nx++]=mlen2?(e?256:-256)*(l>4?4:l):0; }
  X[nx++]=256;
  mc[0]=c0; mc[1]=65536+((c4&0xff)<<8|c0); mc[2]=131072+((mlen>15?15:mlen)<<9|(mlen?((buf[mpos]|256)>>(7-bp)&1)<<8:0)|c0);
  mc[3]=196608+((c4>>8&0xff)<<8|c0);
  mc[4]=262144+((((ex_st<<4)|(ex_op&15))&255)<<8|c0);
  mc[5]=327680+((ex_op&255)<<8|c0);
  mc[6]=393216+((ex_pop&255)<<8|c0);
  mc[7]=458752+((ex_mrm&255)<<8|c0);
  int k; for(k=0;k<NM;k++){ int *w=W+mc[k]*NIN; long long d=0; for(i=0;i<NIN;i++) d+=(long long)X[i]*w[i]; d>>=16; if(d>2047)d=2047; if(d<-2047)d=-2047; mp[k]=(int)d; }
  { int *w=W2+(((ex_st&7)<<8)|c0)*NM; long long d=0; for(k=0;k<NM;k++) d+=(long long)mp[k]*w[k]; d>>=16; fp=sq((int)d); }
  int p=fp; int s=st_tab[p]+2048; int lo=s>>7, w=s&127;
  a1i=(c0|(c4&0xff)<<8)*33+lo; a2i=((hh(c4&0xffff,c0)>>16))*33+lo;
  int q1=(A1[a1i]*(128-w)+A1[a1i+1]*w)>>11, q2=(A2[a2i]*(128-w)+A2[a2i+1]*w)>>11;
  a1i+= w>>6; a2i+= w>>6;
  int p1=(p+q1+q2+1)/3; if(p1<1)p1=1; if(p1>4094)p1=4094;
  int s2=st_tab[p1]+2048, lo2=s2>>7, w2=s2&127;
  a3i=((((ex_st<<4)|(ex_op&15))&255)<<8|c0)*33+lo2;
  int q3=(A3[a3i]*(128-w2)+A3[a3i+1]*w2)>>11; a3i+= w2>>6;
  pr=(p1+q3+1)>>1; if(pr<1)pr=1; if(pr>4094)pr=4094;
  return pr;
}
static void upd(int y){
  int i;
  for(i=0;i<NI;i++){ Slot *s=&T[i][idx[i]]; int t=(y<<16)-s->p-y; s->p+= (t*dt[s->n])>>16; if(s->n<LIM) s->n++; t=(y<<16)-s->q-y; s->q+=t>>QR;
    { U8 st=s->st; int t2=(y<<16)-SM[i][st]-y; SM[i][st]+=(t2*dt[SMN[i][st]])>>16; if(SMN[i][st]<127) SMN[i][st]++;
      int u=st>>1, n0=u/11, n1=u%11;
      if(y){ if(n1<10)n1++; if(n0>1)n0=(n0+1)>>1; } else { if(n0<10)n0++; if(n1>1)n1=(n1+1)>>1; }
      s->st=(U8)((n0*11+n1)*2+y); } }
  { int t=(y<<16)-MS[msel]-y; MS[msel]+=t>>5; t=(y<<16)-MS2[msel2]-y; MS2[msel2]+=t>>5; }
  { int k,*w=W+0; for(k=0;k<NM;k++){ w=W+mc[k]*NIN; U16 cn=MC[mc[k]]; if(cn<65535)MC[mc[k]]=cn+1; int e=((y<<12)-sq(mp[k]))*(8+512/(cn+16)); for(i=0;i<NIN;i++) w[i]+=(X[i]*e)>>(SH+2); }
    w=W2+(((ex_st&7)<<8)|c0)*NM; int e=((y<<12)-fp)*LR2; for(k=0;k<NM;k++) w[k]+=(mp[k]*e)>>SH2; }
  A1[a1i]+=((y<<16)-A1[a1i]-y)>>AR; A2[a2i]+=((y<<16)-A2[a2i]-y)>>AR; A3[a3i]+=((y<<16)-A3[a3i]-y)>>AR;
  c0=c0*2+y; bp++;
  if(bp==8){
    U8 c=(U8)c0; buf[pos++]=c; c8=(c8<<8)|(c4>>24); c4=(c4<<8)|c; c0=1; bp=0;
    wh = ((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_') ? hh(wh,c) : 0;
    { U32 c1=(c4>>8)&0xff, c2=(c4>>8)&0xffff; I1[c1]=I1[c1]<<8|c; I2[c2]=I2[c2]<<8|c; }
    if(ep){ ep++; if(ep>4) ep=0; } else if((c&0xFE)==0xE8 || ((c4&0xff00)==0x0F00 && (c&0xF0)==0x80)) ep=1;
    exe_upd(c);
    if(mlen){ mlen++; mpos++; }
    if(mlen2){ mlen2++; mpos2++; }
    U32 mh=(c4*0x2F0B4A13u)>>12&((1<<20)-1);
    if(!mlen && pos>=MINLEN){ U32 q=MT[mh]; if(q){ U32 l=0; while(l<pos && l<q && buf[q-1-l]==buf[pos-1-l] && l<64) l++; if(l>=MINLEN){ mlen=l; mpos=q; } } }
    MT[mh]=pos;
    U32 mh2=hh(c4,c8&0xffff)&((1<<20)-1);
    if(!mlen2 && pos>=6){ U32 q=MT2[mh2]; if(q){ U32 l=0; while(l<pos && l<q && buf[q-1-l]==buf[pos-1-l] && l<64) l++; if(l>=6){ mlen2=l; mpos2=q; } } }
    MT2[mh2]=pos;
    H[0]=0; H[1]=c4&0xff; H[2]=c4&0xffff; H[3]=c4&0xffffff; H[4]=c4; H[5]=hh(c4,c8&0xffff);
    H[6]=hh(c4,c8)+6; H[7]=(c4&0xff00)|7<<24; H[8]=(c4&0xff0000)|8<<24; H[9]=(c4&0xffff00)|9<<24;
    H[10]=hh(wh,10); H[11]=(c4&0xff00ff)|11<<24; H[12]=hh((c4>>8)&0xffffff,12)^ (c4&0xff00ff00);
    H[13]=hh(c4&0xff,I1[c4&0xff])+13; H[14]=hh(c4&0xffff,I2[c4&0xffff])+14;
    H[15]=ep? hh(ep, (ep==1?0:c4&(0xffffffffu>>(8*(5-ep))))) +15 : hh(c4&0xff,0x1234567)+15;
    H[16]=hh(c8&0xffffff,33); H[17]=hh(c8,c4&0xff);
    /* x86-64 instruction-aware contexts */
    U32 es = (ex_st<<12) | (ex_disp<<8) | ex_imm;
    H[18]=hh(es, ex_op)+18;
    H[19]=hh(es^ex_op, ex_pop)+19;
    H[20]=hh(es^ex_op, ex_mrm)+20;
    H[21]=hh(es^ex_pop, ex_p2op)+21;
    H[22]=hh(es^ex_op, c4&0xff)+22;
    H[23]=hh(es^ex_op, ex_rex)+23;
    H[24]=hh(es^ex_mrm, ex_pmrm)+24;
    H[25]=hh(c8&0xffff, c4&0xff)+25;
    /* stride/record contexts */
    H[26]=hh(pos&3, pos>=4?buf[pos-4]:0)+26;
    H[27]=hh(pos&7, pos>=8?buf[pos-8]:0)+27;
    H[28]=hh(pos&15, pos>=16?buf[pos-16]:0)+28;
    H[29]=hh(pos&3, ((pos>=4?buf[pos-4]:0)<<8)|(c4&0xff))+29;
    H[30]=hh(es^ex_op, ex_mrm&0xC7)+30;
    H[31]=hh(es^ex_op, Iop[ex_op&255])+31;
    H[32]=hh(es^ex_op, (ex_mrm>>3)&7)+32;
    H[33]=hh(es^ex_pop, ex_mrm)+33;
    H[34]=hh(c4, hh(c8, pos>=12?buf[pos-9]|(buf[pos-10]<<8)|(buf[pos-11]<<16)|(buf[pos-12]<<24):0))+34;
    H[35]=hh(ex_op, (ex_rex<<8)|(c4&0xff))+35;
    H[36]=hh(es^ex_op, ex_mrm&7)+36;
    H[37]=hh(es^ex_op, ex_mrm>>6)+37;
    H[38]=hh(ex_op, (ex_pop<<8)|(c4&0xff))+38;
    H[39]=hh(es^ex_mrm, c4&0xffff)+39;
    H[40]=hh(c4&0xff, c4>>24)+40;
    H[41]=hh(c4&0xffff, c8&0xff)+41;
    H[42]=hh(pos&7, ((pos>=8?buf[pos-8]:0)<<8)|(c4&0xff))+42;
    H[43]=hh(ex_st, (ex_disp<<16)|(ex_imm<<8)|(c4&0xff))+43;
  }
}
/* E8/E9/0F8x transform: rel32 -> abs32 big-endian */
static void e8e9(U8 *b, U32 n, int enc){
  int pass; for(pass=0;pass<5;pass++){
    int k=enc?(5-pass):(pass+1); U32 i;
    for(i=0;i+k+4<=n;i++){
      int ok=0;
      if(k==1) ok=(b[i]&0xFE)==0xE8;
      else if(k==2) ok=(b[i]==0x0F&&(b[i+1]&0xF0)==0x80)||(b[i]==0xFF&&(b[i+1]==0x15||b[i+1]==0x25));
      else if(k==3) ok=(b[i]&0xF0)==0x40&&(b[i+1]==0x8B||b[i+1]==0x8D||b[i+1]==0x89||b[i+1]==0x63||b[i+1]==0xC7||b[i+1]==0x39||b[i+1]==0x3B||b[i+1]==0x03||b[i+1]==0x01||b[i+1]==0x83||b[i+1]==0x81)&&(b[i+2]&0xC7)==0x05;
      else if(k==4) ok=(b[i]==0xC5&&(b[i+3]&0xC7)==0x05)||((b[i]==0xF2||b[i]==0xF3)&&b[i+1]==0x0F&&(b[i+2]==0x10||b[i+2]==0x11||b[i+2]==0x58||b[i+2]==0x59||b[i+2]==0x5C||b[i+2]==0x5E)&&(b[i+3]&0xC7)==0x05);
      else if(k==5) ok=b[i]==0xC4&&(b[i+1]&0x1F)>=1&&(b[i+1]&0x1F)<=3&&(b[i+4]&0xC7)==0x05;
      if(ok){ U8 *p=b+i+k; U32 a;
        if(enc){ a=p[0]|p[1]<<8|p[2]<<16|(U32)p[3]<<24; a+=i+k+4; p[0]=a>>24;p[1]=a>>16;p[2]=a>>8;p[3]=a; }
        else { a=(U32)p[0]<<24|p[1]<<16|p[2]<<8|p[3]; a-=i+k+4; p[0]=a;p[1]=a>>8;p[2]=a>>16;p[3]=a>>24; }
        i+=k+3; }
    }
  }
}
