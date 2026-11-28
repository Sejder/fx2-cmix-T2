#ifndef APM_H
#define APM_H

#include <vector>

#include "sigmoid.h"

class Apm {
 public:
  Apm(unsigned int contexts, float rate) : t_(contexts * 33), rate_(rate) {
    for (unsigned int i = 0; i < contexts; ++i) {
      for (int j = 0; j < 33; ++j) {
        t_[i * 33 + j] = Sigmoid::Logistic((j - 16) * 0.5f);
      }
    }
  }

  float Predict(float stretched, unsigned int context) {
    if (stretched > 7.999f) stretched = 7.999f;
    if (stretched < -7.999f) stretched = -7.999f;
    float pos = (stretched + 8.0f) * 2.0f;
    int j = (int)pos;
    w_ = pos - j;
    index_ = context * 33 + j;
    return t_[index_] * (1.0f - w_) + t_[index_ + 1] * w_;
  }

  void Perceive(int bit) {
    t_[index_] += (bit - t_[index_]) * rate_ * (1.0f - w_);
    t_[index_ + 1] += (bit - t_[index_ + 1]) * rate_ * w_;
  }

 private:
  std::vector<float> t_;
  float rate_, w_ = 0;
  unsigned int index_ = 0;
};

#endif
