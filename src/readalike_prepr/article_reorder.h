#ifndef ARTICLE_REORDER_H 
#define ARTICLE_REORDER_H 


#include <string.h>
#include <string>
#include <vector>
#include <cstdio>
#include "../fio.h"
#include "../tail.h"

#define NUM_OF_ARTICLES 243425

struct Accumulator {
  int id;
  int start;
  int end;
   #ifdef DUMPARTICLE
  std::string title;
  std::string infobox;
  std::string redirect;
  #endif
};

enum ParserState {
  expect_page = 0,
  expect_id,
  expect_pageend
};

int line_count = 0;
static char s[8192*8];

void bubblesort(std::vector<Accumulator>& mylist) {
    for (int i = 1; i < mylist.size(); i++)	{
        for (int j = 0; j < mylist.size() - i; j++) {
            if (mylist[j].id > mylist[j + 1].id) {
            std::swap(mylist[j], mylist[j + 1]);
            }
       }
   }
}
const char *patterns1[] = { "<page>", "<id>", "</page>" };
const int transitions1[3] = { expect_id, expect_pageend, expect_page };
std::vector<Accumulator> vec;
std::vector<std::string> lines;
// in phda9
int wfgets(char *str, int count, FILE  *fp);
void wfputs(const char *str,FILE *fp);

void loadFile(const char *fname) {
   
    line_count = 0;
    int  state = expect_page;
    Accumulator acc;
    FILE* file = fopen(fname, "rb");
    while (wfgets(s, 8192*8, file) )  {
         #ifdef DUMPARTICLE
        char *pt = strstr(s, "<title>");
        if (pt) acc.title=s,acc.title.pop_back();
        if (strstr(s, "infobox ") || strstr(s, "infobox_")  || strstr(s, "Infobox_") || strstr(s, "Infobox ") ) acc.infobox=s,acc.infobox.pop_back();
        if (strstr(s, "#REDIRECT") || strstr(s, "#redirect") || strstr(s, "softredirect")|| strstr(s, "#Redirect")|| strstr(s, "#REdirect")) acc.redirect=s,acc.redirect.pop_back();
        #endif
    char *p = strstr(s, patterns1[state]);
    if (p) {
      if (state==expect_page){
           acc.start = line_count;
      }else if(state==expect_id){
           char *p = strstr(s, patterns1[1]); //id
           if (p){
               p=p+4;
               acc.id = atoi(p);
           }
      }else if(state==expect_pageend){
           acc.end = line_count;
      }
      state = transitions1[state];
      if (state == expect_page){
        vec.push_back(acc);
         #ifdef DUMPARTICLE
        acc.title="",acc.infobox="",acc.redirect="";
        #endif
       }
    } 
    line_count++;
    std::string so=std::string(s);
    lines.push_back(so);
  }
  fclose(file);
  
}
const int kOrderIds = 172315;  // article numbers 0..172314

// Article numbers count the non-redirect pages of .main (see
// article_remap.cpp); this maps them back to page numbers.
CMIX_TAIL std::vector<int> OrderRemap() {
    std::vector<int> remap(kOrderIds, 0);
    FInStream infile(".main");
    std::string line;
    int count1 = -1, count2 = -1;
    bool redirect = false;
    std::vector<std::string> prefix = {
      "      <text xml:space=\"preserve\">#REDIRECT",
      "      <text xml:space=\"preserve\">#redirect",
      "      <text xml:space=\"preserve\">#Redirect",
      "      <text xml:space=\"preserve\">#REdirect",
      "      <text xml:space=\"preserve\">{{softredirect",};
    while (getline(infile, line)) {
      for (auto pre : prefix) {
        if (line.rfind(pre, 0) == 0) {
          redirect = true;
          break;
        }
      }
      if (line == "  <page>") {
        if (count2 >= 0 && count2 < kOrderIds) remap[count2] = count1;
        if (!redirect) {
          ++count2;
        }
        ++count1;
        redirect = false;
      }
    }
    return remap;
}

#ifdef ORDER_GRAPH_CODE
#include "order_graph.h"  // OrderDecodeGraph: src/readalike_prepr/order_graph.cpp (-Os)
CMIX_TAIL static void OrderPageLines(int p, void (*f)(const std::string&, void*), void* ctx) {
    for (int j = vec[p].start; j <= vec[p].end; ++j) f(lines[j], ctx);
}
#ifdef ORDER_GRAPH_TOOL
#include "order_code.h"
// tools/order2/oc_tool.cpp: article number -> page, and the graph for encoding
std::vector<int> OrderIdToPage() {
    if (vec.empty()) loadFile(".main");
    std::vector<int> remap = OrderRemap();
    std::vector<int> r(kOrderIds);
    for (int k = 0; k < kOrderIds; ++k) r[k] = remap[k];
    return r;
}
void OrderBuildGraph(oc::Graph& g, const std::vector<int>& id2page) {
    oc::BuildGraph(g, kOrderIds, id2page, vec.size(), [](int p, auto f) {
        for (int j = vec[p].start; j <= vec[p].end; ++j) f(lines[j]);
    });
}
#endif
#endif

CMIX_TAIL void reorder() {
    std::vector<int> positions;
    std::vector<int> used(NUM_OF_ARTICLES, 0);
    
    loadFile(".main");
    std::vector<int> remap = OrderRemap();
    std::string line;

#if defined(ORDER_GRAPH_CODE)
    // .new_article_order is the order_code.h bitstream, decoded with the
    // link/category graph of .main as side information.
    {
      std::vector<int> id2page(kOrderIds), order;
      for (int k = 0; k < kOrderIds; ++k) id2page[k] = remap[k];
      std::vector<uint8_t> buf;
      FILE* f = fopen(".new_article_order", "rb");
      for (int ch; (ch = getc(f)) != EOF;) buf.push_back(ch);
      fclose(f);
      OrderDecodeGraph(kOrderIds, id2page, vec.size(), OrderPageLines, buf, order);
      for (int k : order) {
        positions.push_back(id2page[k]);
        used[id2page[k]] = 1;
      }
    }
#else
    FInStream infile2(".new_article_order");
#ifdef ORDER_AS_RANKS
    // The order is stored as ranks among the not-yet-used article numbers
    // relative to the previous one (sizework/ord.py): -1 = the next unused
    // number below the previous, 0 = the next unused above, ... which turns
    // the long descending runs of the order into small numbers. A Fenwick
    // tree over the unused numbers turns them back.
    std::vector<int> fen(kOrderIds + 1, 0);
    for (int i = 1; i <= kOrderIds; ++i) {
      fen[i] += 1;
      int j = i + (i & -i);
      if (j <= kOrderIds) fen[j] += fen[i];
    }
    int log2n = 1;
    while ((1 << log2n) <= kOrderIds) ++log2n;
    int prev_below = 0;  // unused numbers below the previous article
    while (getline(infile2, line)) {
      int k = prev_below + stoi(line);  // 0-based rank among unused numbers
      int pos = 0, rem = k;
      for (int step = 1 << log2n; step; step >>= 1) {
        if (pos + step <= kOrderIds && fen[pos + step] <= rem) {
          pos += step;
          rem -= fen[pos];
        }
      }
      for (int i = pos + 1; i <= kOrderIds; i += i & -i) fen[i] -= 1;
      prev_below = k;  // the unused numbers below pos are exactly k
      int res = remap[pos];  // Article numbers get remapped.
#else
    while (getline(infile2, line)) {
      int res = remap[stoi(line)];  // Article numbers get remapped.
#endif
      positions.push_back(res);
      used[res] = 1;
    }
#endif
  
    if (positions.size() < NUM_OF_ARTICLES) {
        for (int i = 0; i < NUM_OF_ARTICLES; i++) {
            if (used[i] == 0) {
                positions.push_back(i);
            }
       }
    }
			  
  FILE* out = fopen(".main_reordered", "wb");
  std::string so;
  for(int i = 0; i < positions.size(); i++) {
    int pos = positions[i];
     #ifdef DUMPARTICLE
     printf("%d\t%d\t%d\t%d\t%s\t%s\t%s\n",pos,vec[pos].id,vec[pos].start,vec[pos].end,vec[pos].title.c_str(),vec[pos].infobox.c_str(),vec[pos].redirect.c_str());
     #else
    for(int j = vec[pos].start; j <= vec[pos].end; j++) {
      so=lines[j];
      wfputs(so.c_str(),out);
    }
    #endif
  } 
  #ifdef DUMPARTICLE
  exit(0);
  #endif
  fclose(out);
  vec.clear();
  std::vector<Accumulator>(vec).swap(vec);  // Why C++? why
  lines.clear();
  std::vector<std::string>(lines).swap(lines);
}

void sort() {
  loadFile(".main_decomp_restored");
 
  bubblesort(vec);
	  
  FILE* out = fopen(".main_decomp_restored_sorted", "wb");
  std::string so;
  for(int i =0; i < vec.size(); i++) {
    for(int j = vec[i].start; j <= vec[i].end; j++) {
      so=lines[j];
      wfputs(so.c_str(),out);
    }
  }
  
  fclose(out);
  vec.clear();
  std::vector<Accumulator>(vec).swap(vec);
  lines.clear(); 
  std::vector<std::string>(lines).swap(lines); 
}
#endif // ARTICLE_REORDER_H 
