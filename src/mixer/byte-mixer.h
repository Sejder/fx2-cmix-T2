#ifndef BYTE_MIXER_H
#define BYTE_MIXER_H

#include <vector>
#include <memory>

#include "../models/byte-model.h"
#include "lstm.h"

class ByteMixer : public ByteModel {
 public:
  ByteMixer(unsigned int num_models, const unsigned int& bit_context,
      const std::vector<bool>& vocab, unsigned int vocab_size, Lstm* lstm);
  void SetInput(int index, float val);
  void ByteUpdate();
  // Sets the byte-level probability distribution directly (one float per
  // vocabulary byte, in vocabulary order) instead of running the lstm.
  void SetProbs(const float* vocab_probs);

 private:
#ifndef NO_LSTM  // NO_LSTM: the lstm code is not linked at all
  std::unique_ptr<Lstm> lstm_;
#endif
  const unsigned int& byte_;
  std::valarray<int> byte_map_;
  std::valarray<float> inputs_;
  unsigned int num_models_, vocab_size_, offset_;
};

#endif
