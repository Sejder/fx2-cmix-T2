#ifndef MIXER_H
#define MIXER_H

#include <vector>
#include <valarray>
#include "../ds/emhash_map.hpp"
#include <memory>
#include <sys/mman.h>

struct ContextData {
  unsigned int steps = 0;
  float* weights = nullptr;
  float* extra_weights = nullptr;
};

struct MixerSlab {
  float* base = nullptr;
  size_t bytes = 0;
  size_t stride = 0;
  size_t next = 0;
  MixerSlab() = default;
  MixerSlab(const MixerSlab&) = delete;
  MixerSlab& operator=(const MixerSlab&) = delete;
  MixerSlab(MixerSlab&& o) noexcept
      : base(o.base), bytes(o.bytes), stride(o.stride), next(o.next) {
    o.base = nullptr; o.bytes = 0; o.stride = 0; o.next = 0;
  }
  MixerSlab& operator=(MixerSlab&& o) noexcept {
    if (this != &o) {
      if (base) munmap(base, bytes);
      base = o.base; bytes = o.bytes; stride = o.stride; next = o.next;
      o.base = nullptr; o.bytes = 0; o.stride = 0; o.next = 0;
    }
    return *this;
  }
  ~MixerSlab() { if (base) munmap(base, bytes); }
  void init(size_t input_size, size_t extra_size, size_t max_slots = 10002) {
    stride = (input_size + extra_size + 15) & ~size_t(15);
    bytes = (max_slots * stride * sizeof(float) + 4095) & ~size_t(4095);
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) std::abort();
    constexpr size_t kHuge = 2u << 20;
    if (bytes >= kHuge) {
      uintptr_t a = ((uintptr_t)m + kHuge - 1) & ~(kHuge - 1);
      uintptr_t e = ((uintptr_t)m + bytes) & ~(kHuge - 1);
      if (e > a) madvise((void*)a, e - a, MADV_HUGEPAGE);
    }
    base = static_cast<float*>(m);
    next = 0;
  }
  float* alloc_slot() { return base + (next++) * stride; }
};

class Mixer {
 public:
  Mixer(const std::valarray<float>& inputs,
      const std::valarray<float>& extra_inputs, const unsigned long long& context,
      float learning_rate, unsigned int extra_input_size);
  float Mix();
  void Perceive(int bit);
  // Dev experiment knobs (defaults reproduce the original behaviour).
  int init_mode_ = 0;        // 1: new context gets init_w_ on init_index_; 2: copy last used context
  int init_index_ = -1;
  float init_w_ = 0;
  int ctx_decay_ = 0;        // 1: decay schedule from per-context step count
  float ctx_decay_scale_ = 1;
  // Weights used by the last Mix() (dev statistics only; valid until the
  // next insert into the context map).
  const ContextData* last_data() const { return last_data_; }
  void PerceiveWithProb(int bit, float prob);
  // speed2: cache hint for the next Mix() (no state change).
  void Prefetch();
  void PrefetchHash();
  void PrefetchResolve();
  void PrefetchWeights();
  // dev (CMIX_SECT_LR): restart the learning-rate decay schedule
  void SetSteps(unsigned long long s) { steps_ = s; }

 private:
  const ContextData* last_data_ = nullptr;
  ContextData* GetContextData();
  const std::valarray<float>& inputs_;
  const std::valarray<float>& extra_inputs_vec_;
  // std::valarray<float> extra_inputs_;
  uint16_t extra_inputs_size_;
  float p_, learning_rate_;
  const unsigned long long& context_;
  unsigned long long /*max_steps_,*/ steps_;
  emhash6::HashMap<unsigned int, ContextData> context_map_;
  MixerSlab slab_;
  ContextData context_base_;
  ContextData* cur_ = nullptr;
  // speed2: lookup done by Prefetch() (valid until the next GetContextData)
  ContextData* pf_data_ = nullptr;
  unsigned int pf_ctx_ = 0;
};

#endif

