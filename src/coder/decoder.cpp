#include "decoder.h"

Decoder::Decoder(FInStream* is, Predictor* p) : is_(is), x1_(0),
    x2_(0xffffffff), x_(0), p_(p) {
  for (int i = 0; i < 4; ++i) {
    x_ = (x_ << 8) + (ReadByte() & 0xff);
  }
}

int Decoder::ReadByte() {
  int byte = (unsigned char)(is_->get());
  if (!is_->good()) return 0;
  return byte;
}

// 32-bit probability (the 16-bit 1 + 65534 p cost ~3.7 KB on enwik9: every
// near-certain bit paid >= 2^-16); IEEE double, so identical on every CPU
unsigned int Decoder::Discretize(float p) {
  double q = (double)p * 4294967296.0;
  return q < 1.0 ? 1u : q > 4294967295.0 ? 4294967295u : (unsigned int)q;
}

int Decoder::Decode() {
  const unsigned int p = Discretize(p_->Predict());
  const unsigned int xmid = x1_ + (unsigned int)(((unsigned long long)(x2_ - x1_) * p) >> 32);
  int bit = 0;
  if (x_ <= xmid) {
    bit = 1;
    x2_ = xmid;
  } else {
    x1_ = xmid + 1;
  }
  p_->Perceive(bit);

  while (((x1_^x2_) & 0xff000000) == 0) {
    x1_ <<= 8;
    x2_ = (x2_ << 8) + 255;
    x_ = (x_ << 8) + ReadByte();
  }
  return bit;
}
