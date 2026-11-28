#ifndef DICT_GRAPH_H
#define DICT_GRAPH_H
#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>
// Decodes the dictionary (dict_code.h bitstream `code`) with the [a-z]+ word
// statistics of `text` as side information; out = the dictionary file bytes.
void DictDecodeFromText(const char* text, size_t n, std::vector<uint8_t>& code, std::string& out);
#endif
