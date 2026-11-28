// Graph-coded article order (order_code.h), decode side, in its own
// translation unit built with -Os (the "slow" objects): it runs once per -e,
// and every byte of the binary counts twice in the prize total.
// minsize also covers the std templates first instantiated here.
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#include "order_graph.h"
#include "order_code.h"
#include "../tail.h"
#ifdef CMIX_TAILSPLIT
#pragma clang attribute push(__attribute__((section(".tailcode"))), apply_to = function)
#endif

void OrderDecodeGraph(int n, const std::vector<int>& id2page, int npages,
                      OrderPageLinesFn page_lines,
                      std::vector<uint8_t>& buf, std::vector<int>& order) {
  oc::Graph g;
  oc::BuildGraph(g, n, id2page, npages, [&](int p, auto f) {
    page_lines(p, [](const std::string& l, void* ctx) { (*(decltype(f)*)ctx)(l); }, &f);
  });
  oc::Code(false, g, order, buf);
}
#ifdef CMIX_TAILSPLIT
#pragma clang attribute pop
#endif
#pragma clang attribute pop
