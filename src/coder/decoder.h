#ifndef DECODER_H
#define DECODER_H

#include "../fio.h"

#include "../predictor.h"

class Decoder {
 public:
  Decoder(FInStream* is, Predictor* p);
  int Decode();

 private:
  int ReadByte();
  unsigned int Discretize(float p);

  FInStream* is_;
  unsigned int x1_, x2_, x_;
  Predictor* p_;
};

#endif
