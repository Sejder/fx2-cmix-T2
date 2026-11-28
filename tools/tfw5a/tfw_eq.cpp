// tfw_eq <a> <b>: loads two weight files through cpp_infer's load_compressed and
// checks that they hold the same tensors (names, dtypes, shapes, bytes).
#include <cstdio>
#include <cstring>
#include "../../cpp_infer/src/weights_io.h"
int main(int argc, char** argv) {
  auto a = fx2::WeightsFile::load_compressed(argv[1]);
  auto b = fx2::WeightsFile::load_compressed(argv[2]);
  size_t bad = 0, n = 0;
  for (auto& kv : a.tensors) {
    ++n;
    auto it = b.tensors.find(kv.first);
    if (it == b.tensors.end()) { printf("missing %s\n", kv.first.c_str()); ++bad; continue; }
    const auto &x = kv.second, &y = it->second;
    if (x.dtype != y.dtype || x.shape != y.shape || x.data != y.data) { printf("DIFF %s\n", kv.first.c_str()); ++bad; }
  }
  if (a.tensors.size() != b.tensors.size()) { printf("count %zu vs %zu\n", a.tensors.size(), b.tensors.size()); ++bad; }
  printf(bad ? "TFW_EQ_FAILED %zu\n" : "TFW_EQ_OK %zu tensors identical\n", bad ? bad : n);
  return bad != 0;
}
