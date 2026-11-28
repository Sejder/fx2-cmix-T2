// FX2TFWC6/7 tensor list: the names, dtypes, shapes and coder choices of the
// fullC model's 434 tensors, generated instead of coded in the weight file
// (they cost ~3.2 KB there, and the weight file counts twice in the prize
// total). Shared by cpp_infer/src/weights_io_compressed.cpp (decoder) and
// tools/tfw5/tfw5_convert.cpp (encoder, which checks the generated list
// against the tensors it actually has before writing a v6/v7 file).
// g = the tfw5 permutation-group mask stored in the header: groups whose int4
// rows are lex-sorted use encoding 7 (ENC_INT4_SORTED).
// Table-driven to keep the decoder's code small.
#ifndef FX2_TFW6_SPEC_H
#define FX2_TFW6_SPEC_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <string>
#include <vector>

namespace fx2 {

struct Tfw6Spec {
  std::string name;
  uint8_t dtype, enc, kind, nb;
  std::vector<uint32_t> shape;
};

// sec: 0 = before the blocks, 1 = per block, 2 = after the blocks
// pre: 0 = "", 1 = "blocks.<l>.", 2 = "blocks.<l>.attention."
// only: 0 = all blocks, 1 = Kimi blocks (l % 4 != 3), 2 = vanilla blocks
// proj: a quantized projection = .weight.q (int4 [r, c], enc 1 or 7 if g & gb,
// nb row blocks) + .weight.scale (bf16 [r], kind k) + .quantize_activation.scale
// (bf16 [1], kind k + 1); otherwise one tensor (dt, enc, kind k, shape [r] or [r, c])
struct Tfw6Row {
  uint8_t sec, pre, only, proj, dt, enc, k, gb, nb;
  uint32_t r, c;
  const char* n;
};
static const Tfw6Row kTfw6Rows[] = {
    {0, 0, 0, 0, 0, 1, 0, 0, 1, 205, 192, "embedding.weight.q"},
    {0, 0, 0, 0, 1, 2, 0, 0, 1, 205, 0, "embedding.weight.scale"},
    {0, 0, 0, 1, 0, 0, 1, 0, 1, 192, 205, "prior_embedding"},
    {0, 0, 0, 0, 2, 6, 3, 0, 1, 6, 0, "skip_connection_weights.value"},
    {1, 1, 0, 0, 2, 6, 4, 0, 1, 1, 0, "residual_stream_coefficient.value"},
    {1, 1, 0, 0, 2, 6, 5, 0, 1, 1, 0, "token_embedding_coefficient.value"},
    {1, 2, 1, 0, 2, 6, 6, 0, 1, 3, 0, "log_baseline_decay_rate"},
    {1, 2, 1, 0, 2, 6, 7, 0, 1, 192, 0, "dt_bias"},
    {1, 2, 0, 1, 0, 0, 8, 8, 3, 192, 192, "query_projection"},  // sorted only in Kimi blocks
    {1, 2, 1, 0, 2, 6, 10, 0, 1, 192, 4, "query_convolution.weight"},
    {1, 2, 0, 1, 0, 0, 11, 0, 1, 192, 192, "key_projection"},
    {1, 2, 1, 0, 2, 6, 13, 0, 1, 192, 4, "key_convolution.weight"},
    {1, 2, 0, 1, 0, 0, 14, 16, 3, 192, 192, "value_projection"},  // sorted only in vanilla blocks
    {1, 2, 1, 0, 2, 6, 16, 0, 1, 192, 4, "value_convolution.weight"},
    {1, 2, 1, 1, 0, 0, 17, 2, 1, 64, 192, "forget_gate_projection.up"},
    {1, 2, 1, 1, 0, 0, 19, 0, 1, 192, 64, "forget_gate_projection.down"},
    {1, 2, 1, 0, 2, 6, 21, 0, 1, 3, 192, "beta_projection.weight"},
    {1, 2, 1, 1, 0, 0, 22, 4, 1, 64, 192, "output_gate_projection.up"},
    {1, 2, 1, 1, 0, 0, 24, 0, 1, 192, 64, "output_gate_projection.down"},
    {1, 2, 1, 0, 2, 6, 26, 0, 1, 64, 0, "output_fused_norm_gate.weight"},
    {1, 2, 2, 0, 1, 2, 33, 0, 1, 3, 0, "quantize_queries.scale"},
    {1, 2, 2, 0, 1, 2, 34, 0, 1, 3, 0, "quantize_keys.scale"},
    {1, 2, 2, 0, 1, 2, 35, 0, 1, 3, 0, "quantize_values.scale"},
    {1, 2, 0, 1, 0, 0, 27, 0, 1, 192, 192, "output_projection"},
    {1, 1, 0, 1, 0, 0, 29, 1, 1, 768, 192, "mlp.up"},
    {1, 1, 0, 1, 0, 0, 31, 0, 1, 192, 768, "mlp.down"},
    {2, 0, 0, 1, 0, 0, 36, 0, 1, 205, 192, "unembedding"},
    {2, 0, 0, 0, 2, 3, 0, 0, 1, 32, 0, "rope.inv_freq"},
    {2, 0, 0, 0, 2, 4, 0, 0, 1, 131072, 32, "rope.sin"},
    {2, 0, 0, 0, 2, 5, 0, 0, 1, 131072, 32, "rope.cos"},
    {2, 0, 0, 0, 3, 3, 0, 0, 1, 11, 0, "config.ints"},
    {2, 0, 0, 0, 3, 3, 0, 0, 1, 12, 0, "config.kimi"},
};

inline std::vector<Tfw6Spec> tfw6_spec(uint32_t g) {
  std::vector<Tfw6Spec> v;
  char b[96];
  auto add = [&](const char* sfx, int dt, int enc, int kind, int nb, uint32_t r, uint32_t c) {
    size_t o = strlen(b);
    strcpy(b + o, sfx);
    Tfw6Spec s{b, uint8_t(dt), uint8_t(enc), uint8_t(kind), uint8_t(nb), {r}};
    if (c) s.shape.push_back(c);
    v.push_back(s);
    b[o] = 0;
  };
  for (int sec = 0; sec < 3; sec++)
    for (int l = 0; l < (sec == 1 ? 12 : 1); l++)
      for (const Tfw6Row& w : kTfw6Rows) {
        bool kimi = l % 4 != 3;
        if (w.sec != sec || (w.only == 1 && !kimi) || (w.only == 2 && kimi)) continue;
        int o = w.pre ? sprintf(b, w.pre == 1 ? "blocks.%d." : "blocks.%d.attention.", l) : 0;
        strcpy(b + o, w.n);
        if (!w.proj) {
          add("", w.dt, w.enc, w.k, 1, w.r, w.c);
          continue;
        }
        // sorted int4 rows: query only in Kimi blocks, value only in vanilla ones
        bool sorted = (g & w.gb) && !(w.gb == 8 && !kimi) && !(w.gb == 16 && kimi);
        add(".weight.q", 0, sorted ? 7 : 1, 0, w.nb, w.r, w.c);
        add(".weight.scale", 1, 2, w.k, 1, w.r, 0);
        add(".quantize_activation.scale", 1, 2, w.k + 1, 1, 1, 0);
      }
  return v;
}

}  // namespace fx2
#endif
