#include "mixer.h"

#include "sigmoid.h"

#include <numeric>
#include <utility>
#include <math.h>
#include <sys/resource.h>
#include <string.h>
Mixer::Mixer(const std::valarray<float>& inputs,
    const std::valarray<float>& extra_inputs,
    const unsigned long long& context, float learning_rate,
    unsigned int extra_input_size) : inputs_(inputs),
    extra_inputs_vec_(extra_inputs), extra_inputs_size_(extra_input_size),/*extra_inputs_(extra_input_size),*/ p_(0.5),
    learning_rate_(learning_rate), context_(context), /*max_steps_(1),*/ steps_(0)
    {
      slab_.init(inputs.size(), extra_inputs_size_);
      float* p = slab_.alloc_slot();
      context_base_.weights = p;
      context_base_.extra_weights = p + inputs.size();
    }

ContextData* Mixer::GetContextData() {
  ContextData* data;
  if (pf_data_) {
    data = pf_data_;
    pf_data_ = nullptr;
    // same key as Prefetch() found, no insert since: what find() returns
    if (pf_ctx_ == (unsigned int)context_) return data;
  }
  unsigned long long limit = 10000;
  auto it = context_map_.find(context_); 
  if (context_map_.size() >= limit && it == context_map_.end()) {
    data = &context_base_;
  } else {
    if (it != context_map_.end()) {
      data = &it->second;
    } else {
      ContextData init;
      float* p = slab_.alloc_slot();
      init.weights = p;
      init.extra_weights = p + inputs_.size();
      if (init_mode_ == 1 && init_index_ >= 0) init.weights[init_index_] = init_w_;
      else if (init_mode_ == 2 && cur_) {
        memcpy(init.weights, cur_->weights, inputs_.size() * sizeof(float));
        if (extra_inputs_size_) memcpy(init.extra_weights, cur_->extra_weights, extra_inputs_size_ * sizeof(float));
        init.steps = cur_->steps / 2;
      }
      auto [it, success] = context_map_.insert({context_, init});
      data = &it->second;
    }
  }

  return data;
}

float Mixer::Mix() {
  ContextData* data = GetContextData();
  cur_ = data;
  last_data_ = data;
  float p = 0;
  const float* __restrict in = &inputs_[0];
  const float* __restrict w = data->weights;
  const int n = (int)inputs_.size();
  for (int i = 0; i < n; ++i) {
    p += in[i] * w[i];
  }
  p_ = p;
  float e = 0;
  const float* __restrict ex = &extra_inputs_vec_[0];
  const float* __restrict ew = data->extra_weights;
  for (unsigned int i = 0; i < extra_inputs_size_; ++i) {
    e += ex[i] * ew[i];
  }
  p_ += e;
  return p_;
}

void Mixer::Perceive(int bit) {

  ContextData* data = cur_;
  unsigned long long st = steps_;
  if (ctx_decay_) st = (unsigned long long)(data->steps * ctx_decay_scale_);
  ++data->steps;
  float decay=0.2f;
  if ( st < 25000000) {
      decay = 0.3f;
      if ( st < 5000000) { 
          decay = 0.7f;
          if ( st < 1000000)  
              decay = 1.0f;
      }
  }
  ++steps_;
   
  float update =   learning_rate_ * (Sigmoid::Logistic(p_) - bit);
  if(fabs(update)<0.000000000005f && extra_inputs_size_>0) {
      return;
  }
  update = decay * update;
  
  float* __restrict w = data->weights;
  const float* __restrict in = &inputs_[0];
  const size_t n = inputs_.size();
  for (size_t i = 0; i < n; ++i) w[i] -= update * in[i];
  if (extra_inputs_size_) {
    float* __restrict ew = data->extra_weights;
    const float* __restrict ex = &extra_inputs_vec_[0];
    for (unsigned int i = 0; i < extra_inputs_size_; ++i) ew[i] -= update * ex[i];
  }
}

void Mixer::PerceiveWithProb(int bit, float prob) {
  float decay = 0.2f;
  if (steps_ < 25000000) {
    decay = 0.3f;
    if (steps_ < 5000000) {
      decay = 0.7f;
      if (steps_ < 1000000) decay = 1.0f;
    }
  }
  ++steps_;
  float update = learning_rate_ * (prob - bit);
  if (fabs(update) < 0.000000000005f && extra_inputs_size_ > 0) {
    return;
  }
  update = decay * update;
  ContextData* data = GetContextData();
  float* __restrict w = data->weights;
  const float* __restrict in = &inputs_[0];
  const size_t n = inputs_.size();
  for (size_t i = 0; i < n; ++i) w[i] -= update * in[i];
  if (extra_inputs_size_) {
    float* __restrict ew = data->extra_weights;
    const float* __restrict ex = &extra_inputs_vec_[0];
    for (unsigned int i = 0; i < extra_inputs_size_; ++i) ew[i] -= update * ex[i];
  }
}


void Mixer::Prefetch() {
  pf_data_ = nullptr;
  auto it = context_map_.find(context_);
  if (it == context_map_.end()) return;
  pf_data_ = &it->second;
  pf_ctx_ = (unsigned int)context_;
  const char* w = (const char*)it->second.weights;
  size_t n = (inputs_.size() + extra_inputs_size_) * sizeof(float);
  for (size_t k = 0; k < n; k += 64) __builtin_prefetch(w + k);
}

void Mixer::PrefetchHash() {
  context_map_.prefetch((unsigned int)context_);
}

void Mixer::PrefetchResolve() {
  pf_data_ = nullptr;
  auto it = context_map_.find(context_);
  if (it == context_map_.end()) return;
  pf_data_ = &it->second;
  pf_ctx_ = (unsigned int)context_;
}

void Mixer::PrefetchWeights() {
  if (!pf_data_ || pf_ctx_ != (unsigned int)context_) return;
  const char* w = (const char*)pf_data_->weights;
  size_t n = (inputs_.size() + extra_inputs_size_) * sizeof(float);
  for (size_t k = 0; k < n; k += 64) __builtin_prefetch(w + k);
}
