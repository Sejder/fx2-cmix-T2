#ifndef ORDER_GRAPH_H
#define ORDER_GRAPH_H
#include <stdint.h>
#include <string>
#include <vector>
// page_lines(p, f, ctx) must call f(line, ctx) for every line of page p.
typedef void (*OrderPageLinesFn)(int p, void (*f)(const std::string&, void*), void* ctx);
// Decodes the order_code.h bitstream buf (article ids) with the link/category
// graph of the pages as side information.
void OrderDecodeGraph(int n, const std::vector<int>& id2page, int npages,
                      OrderPageLinesFn page_lines,
                      std::vector<uint8_t>& buf, std::vector<int>& order);
#endif
