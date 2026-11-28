#ifndef DICTIONARY_H
#define DICTIONARY_H

#include <stdio.h>
#include "../ds/emhash_map.hpp"
#include <string>
#include <array>
#include <vector>

namespace preprocessor {

class Dictionary {
 public:
  Dictionary(FILE* dictionary, bool encode, bool decode);
  void Encode(FILE* input, int len, FILE* output);
  unsigned char Decode(FILE* input);

 private:
  void EncodeWord(const std::string& word, int num_upper, bool next_lower,
      FILE* output);
  bool EncodeSubstring(const std::string& word, FILE* output);
  void AddToBuffer(FILE* input);

  emhash6::HashMap<std::string, unsigned int> byte_map_;
  std::vector<std::string> reverse_words_;
  std::string output_buffer_;
  size_t output_pos_ = 0;
  bool decode_upper_ = false, decode_capital_ = false;
  unsigned int longest_word_ = 0;
};

}

#endif
