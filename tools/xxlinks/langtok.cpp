// Token count of a lang-tail file under the dictionary transform (+ per-block token offsets).
// usage: langtok english.dic lang.txt blocks_out.txt
// Re-implements preprocessor::Dictionary::Encode + encode_text byte remap on ready4cmix,
// writing for every output byte (= stream token) the ready4cmix offset it came from (int32).
// Verifies the token sequence against stream.bin.
// usage: wrtmap english.dic ready4cmix stream.bin out_offsets.i32 vocabmap.txt
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cstring>
static std::vector<uint8_t> outb; static std::vector<int32_t> outo; static int32_t cur;
static void PUT(unsigned c){ outb.push_back((uint8_t)c); outo.push_back(cur); }
const unsigned char kCapitalized=0x40,kUppercase=0x07,kEndUpper=0x06,kEscape=0x0C;
std::unordered_map<std::string,unsigned> bm; unsigned longest=0;
void EncodeByte(unsigned char c){ if(c==kEndUpper||c==kEscape||c==kUppercase||c==kCapitalized||c>=0x80) PUT(kEscape); PUT(c);}
void EncodeBytes(unsigned b){ PUT(b&0xFF); if(b&0xFF00) PUT((b>>8)&0xFF); else return; if(b&0xFF0000) PUT((b>>16)&0xFF);}
bool EncodeSubstring(const std::string& w){ if(w.size()<=7) return false; unsigned size=w.size()-1; if(size>longest) size=longest;
 std::string suf=w.substr(w.size()-size,size); while(suf.size()>=7){auto it=bm.find(suf); if(it!=bm.end()){for(unsigned i=0;i<w.size()-suf.size();i++)PUT((unsigned char)w[i]); EncodeBytes(it->second); return true;} suf.erase(0,1);}
 std::string pre=w.substr(0,size); while(pre.size()>=7){auto it=bm.find(pre); if(it!=bm.end()){EncodeBytes(it->second); for(unsigned i=pre.size();i<w.size();i++)PUT((unsigned char)w[i]); return true;} pre.erase(pre.size()-1,1);} return false;}
void EncodeWord(const std::string& w,int nu,bool nl){ if(nu>1)PUT(kUppercase); else if(nu==1)PUT(kCapitalized); auto it=bm.find(w); if(it!=bm.end())EncodeBytes(it->second); else if(!EncodeSubstring(w)) for(char c:w)PUT((unsigned char)c); if(nu>1&&nl)PUT(kEndUpper);}
int main(int argc,char**argv){
 FILE*d=fopen(argv[1],"rb"); std::string line; int lc=0; const int B1=80,B2=B1+3840; int c;
 while((c=getc(d))!=EOF){ if(c>='a'&&c<='z') line+=c; else if(!line.empty()){ if(line.size()>longest)longest=line.size(); unsigned b;
  if(lc<B1) b=0x80+lc; else if(lc<B2){b=0xD0+((lc-B1)/80); b+=(0x80+((lc-B1)%80))<<8;} else {b=0xF0+(((lc-B2)/80)/32); b+=(0xD0+(((lc-B2)/80)%32))<<8; b+=(0x80+((lc-B2)%80))<<16;}
  bm[line]=b; lc++; line.clear(); } }
 FILE*f=fopen(argv[2],"rb"); fseek(f,0,SEEK_END); long len=ftell(f); fseek(f,0,SEEK_SET); std::vector<uint8_t> in(len); if(fread(in.data(),1,len,f)!=(size_t)len) return 1;
 outb.reserve(len*2); outo.reserve(len*2);
 std::string word; int nu=0,nl=0; int wstart=0;
 for(long pos=0;pos<len;pos++){ unsigned char ch=in[pos]; bool adv=false;
  if(word.size()>longest) adv=true; else if(ch>='a'&&ch<='z'){ if(nu>1) adv=true; else {if(word.empty())wstart=pos; nl++; word+=ch;} }
  else if(ch>='A'&&ch<='Z'){ if(nl>0) adv=true; else {if(word.empty())wstart=pos; nu++; word+=ch-'A'+'a';} } else adv=true;
  if(pos==len-1&&!adv){cur=wstart; EncodeWord(word,nu,false);}
  if(adv){ if(word.empty()){cur=pos; EncodeByte(ch);} else { bool nxl=(ch>='a'&&ch<='z'); cur=wstart; EncodeWord(word,nu,nxl); nl=0;nu=0;word.clear();
    if(nxl){wstart=pos;nl++;word+=ch;} else if(ch>='A'&&ch<='Z'){wstart=pos;nu++;word+=ch-'A'+'a';} else {cur=pos; EncodeByte(ch);}
    if(pos==len-1&&!word.empty()){cur=wstart;EncodeWord(word,nu,false);} } } }
 fprintf(stderr,"encoded %zu bytes\n",outb.size());
 // block boundaries: output token index for each input offset just after "</text>\n"
 FILE*o=fopen(argv[3],"wb");
 size_t k=0;
 for(long pos=0;pos+8<=len;pos++){ if(memcmp(&in[pos],"</text>\n",8)==0){ long e=pos+8; while(k<outo.size() && outo[k]<e) k++; fprintf(o,"%ld %zu\n",e,k);} }
 fclose(o);
 return 0;
}
