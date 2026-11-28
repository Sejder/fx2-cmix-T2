#ifndef FIO_H
#define FIO_H

// Minimal stdio-backed stand-ins for the std::ifstream / std::ofstream calls
// the compressor makes.  <fstream>/<iostream> pull the whole libstdc++ locale
// machinery into a static binary (~500 KB); these classes keep the same call
// sites with plain FILE* I/O.  Semantics follow the fstream behaviour the code
// relies on: get() returns EOF and clears good() at end of file, a short
// read() clears good(), seekg() clears the eof state.

#include <stdio.h>
#include <string>

class FInStream {
 public:
  explicit FInStream(const std::string& path) { open(path); }
  FInStream() {}
  ~FInStream() { close(); }
  FInStream(const FInStream&) = delete;
  FInStream& operator=(const FInStream&) = delete;
  void open(const std::string& path) {
    close();
    f_ = fopen(path.c_str(), "rb");
    eof_ = false;
  }
  bool is_open() const { return f_ != nullptr; }
  void close() {
    if (f_) fclose(f_);
    f_ = nullptr;
  }
  int get() {
    int c = getc(f_);
    if (c == EOF) eof_ = true;
    return c;
  }
  FInStream& read(char* buf, unsigned long long n) {
    size_t got = fread(buf, 1, n, f_);
    if (got != n) eof_ = true;
    return *this;
  }
  bool good() const { return f_ && !eof_ && !ferror(f_); }
  void seekg(long long off, int whence) {
    fseeko(f_, off, whence);
    eof_ = false;
  }
  unsigned long long tellg() { return (unsigned long long)ftello(f_); }
  // std::getline equivalent; false at end of input with nothing read
  bool getline(std::string& line) {
    line.clear();
    int c;
    while ((c = getc(f_)) != EOF && c != '\n') line.push_back(char(c));
    if (c == EOF) {
      eof_ = true;
      return !line.empty();
    }
    return true;
  }

 private:
  FILE* f_ = nullptr;
  bool eof_ = false;
};

class FOutStream {
 public:
  explicit FOutStream(const std::string& path) { f_ = fopen(path.c_str(), "wb"); }
  ~FOutStream() { close(); }
  FOutStream(const FOutStream&) = delete;
  FOutStream& operator=(const FOutStream&) = delete;
  bool is_open() const { return f_ != nullptr; }
  void close() {
    if (f_) fclose(f_);
    f_ = nullptr;
  }
  void put(char c) { putc(c, f_); }
  FOutStream& write(const char* buf, unsigned long long n) {
    fwrite(buf, 1, n, f_);
    return *this;
  }
  unsigned long long tellp() { return (unsigned long long)ftello(f_); }

 private:
  FILE* f_ = nullptr;
};

inline bool getline(FInStream& in, std::string& line) { return in.getline(line); }

#endif
