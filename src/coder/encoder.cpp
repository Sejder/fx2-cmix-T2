#include "encoder.h"
#include "../tail.h"
#ifdef CMIX_TAILSPLIT
#pragma clang attribute push(__attribute__((section(".tailcode"))), apply_to = function)
#endif

Encoder::Encoder(FOutStream* os, Predictor* p) : os_(os), x1_(0),
    x2_(0xffffffff), p_(p) {}

void Encoder::WriteByte(unsigned int byte) {
  out_.push_back(byte);
}

// 32-bit probability (the 16-bit 1 + 65534 p cost ~3.7 KB on enwik9: every
// near-certain bit paid >= 2^-16); IEEE double, so identical on every CPU
unsigned int Encoder::Discretize(float p) {
  double q = (double)p * 4294967296.0;
  return q < 1.0 ? 1u : q > 4294967295.0 ? 4294967295u : (unsigned int)q;
}

void Encoder::Encode(int bit) {
  const unsigned int p = Discretize(p_->Predict());
  const unsigned int xmid = x1_ + (unsigned int)(((unsigned long long)(x2_ - x1_) * p) >> 32);
  if (bit) {
    x2_ = xmid;
  } else {
    x1_ = xmid + 1;
  }
  p_->Perceive(bit);

  while (((x1_^x2_) & 0xff000000) == 0) {
    WriteByte(x2_ >> 24);
    x1_ <<= 8;
    x2_ = (x2_ << 8) + 255;
  }
}

void Encoder::Flush() {
  while (((x1_^x2_) & 0xff000000) == 0) {
    WriteByte(x2_ >> 24);
    x1_ <<= 8;
    x2_ = (x2_ << 8) + 255;
  }
  WriteByte(x2_ >> 24);

  auto* data = reinterpret_cast<const char*>(out_.data());
  os_->write(data, out_.size());
}
#ifdef CMIX_TAILSPLIT
#pragma clang attribute pop
#endif
