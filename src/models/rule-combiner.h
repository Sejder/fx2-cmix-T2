#ifndef RULE_COMBINER_H
#define RULE_COMBINER_H

#include <cstdint>
#include <cstdio>
#include <vector>
#include "../mixer/sigmoid.h"

// Compact per-(rule, bpos) 3-weight online logit combiner.
// Combines cmix's post-mixer probability p_base with:
//   - pure domain-model bit probability p_pure (from q[256])
//   - Bayes-reweighted bit probability p_cond (from bp[256] * q[256])
// Initialized at (w0=1, w1=0, w2=0) so cold contexts NEVER hurt.
// Zero new libm transcendentals (uses Sigmoid::Logit + Sigmoid::Logistic).
class RuleCombiner {
 public:
  explicit RuleCombiner(int num_rules)
      : num_rules_(num_rules),
        w0_(num_rules * 8, 1.0f),
        w1_(num_rules * 8, 0.0f),
        w2_(num_rules * 8, 0.0f),
        cnt_(num_rules * 8, 0) {}

  float Combine(float p_base, const float* q, const float* bp,
                const std::vector<bool>& vocab, unsigned int c0, int rule_id,
                const Sigmoid& sig) {
    active_ = false;
    if (rule_id <= 0 || rule_id >= num_rules_) return p_base;
    int k = c0 ? 31 - __builtin_clz(c0) : 0;
    int prefix = (int)(c0 ^ (1u << k));
    int span = 1 << (8 - k);
    int half = span >> 1;
    int lo = prefix << (8 - k);
    int mid = lo + half;
    int hi = lo + span;

    double q0 = 0.0, q1 = 0.0, bq0 = 0.0, bq1 = 0.0;
    for (int b = lo; b < mid; ++b) {
      if (!vocab[b]) continue;
      double qv = (double)q[b];
      q0 += qv;
      bq0 += (double)bp[b] * qv;
    }
    for (int b = mid; b < hi; ++b) {
      if (!vocab[b]) continue;
      double qv = (double)q[b];
      q1 += qv;
      bq1 += (double)bp[b] * qv;
    }
    if (q0 + q1 <= 1e-12 || bq0 + bq1 <= 1e-12) return p_base;

    float p_pure = (float)(q1 / (q0 + q1));
    float p_cond = (float)(bq1 / (bq0 + bq1));

    auto clamp_p = [](float x) -> float {
      if (x < 0.00002f) return 0.00002f;
      if (x > 0.99998f) return 0.99998f;
      return x;
    };
    s0_ = sig.Logit(clamp_p(p_base));
    s1_ = sig.Logit(clamp_p(p_pure));
    s2_ = sig.Logit(clamp_p(p_cond));
    ctx_ = rule_id * 8 + k;

    float z = w0_[ctx_] * s0_ + w1_[ctx_] * s1_ + w2_[ctx_] * s2_;
    if (z > 11.2f) z = 11.2f;
    if (z < -11.2f) z = -11.2f;
    out_ = clamp_p(Sigmoid::Logistic(z));
    active_ = true;
    return out_;
  }

  void Perceive(int bit) {
    if (!active_) return;
    active_ = false;
    uint32_t c = cnt_[ctx_]++;
    float lr = 0.06f / (1.0f + (float)c * 0.004f);
    if (lr < 0.003f) lr = 0.003f;
    float err = ((float)bit - out_) * lr;
    w0_[ctx_] += err * s0_;
    w1_[ctx_] += err * s1_;
    w2_[ctx_] += err * s2_;
  }

  void Skip() { active_ = false; }

 private:
  int num_rules_ = 0;
  std::vector<float> w0_, w1_, w2_;
  std::vector<uint32_t> cnt_;
  int ctx_ = 0;
  float s0_ = 0, s1_ = 0, s2_ = 0, out_ = 0.5f;
  bool active_ = false;
};

#endif
