#include "predictor.h"
#include <vector>
#include <stdlib.h>
#include <stdio.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#ifdef __F16C__
#include <immintrin.h>
#endif

#ifdef CMIX_TERSE
void FailLine(int line) {
  fprintf(stderr, "\ncmix error %d\n", line);
  exit(1);
}
#else
void Fail(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  fprintf(stderr, "\ncmix error: ");
  vfprintf(stderr, fmt, args);
  fprintf(stderr, "\n");
  va_end(args);
  exit(1);
}
#endif

namespace {

const size_t kHalfBufferSize = 1 << 22;  // 4M halfs = 8MB per buffer

uint16_t FloatToHalf(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t exp = (int32_t)((x >> 23) & 0xFF) - 112;  // half-biased exponent
  uint32_t mant = x & 0x7FFFFF;
  if (exp >= 31) return sign | 0x7C00;  // overflow, infinity and NaN
  if (exp <= 0) {  // subnormal half (or zero)
    if (exp < -10) return sign;
    mant |= 0x800000;
    int shift = 14 - exp;
    uint16_t h = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return sign | h;
  }
  uint16_t h = sign | (exp << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1FFF;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;  // round to nearest even
  return h;
}

// Note: subnormal halves (values below 2^-14) decode to HALF their true
// value (the exponent term below would be 113-e in an exact decode). The
// F16C bulk path decodes exactly, so only the last n%8 elements of a
// conversion are affected. This quirk is part of the probability rounding
// contract of --save-ppmd-probs/--load-transformer-probs and of the transformer
// path, which reproduces the file pipeline bit-for-bit; changing it would
// change the coded probabilities.
float HalfToFloat(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {  // subnormal half: normalize
      int e = 0;
      while (!(mant & 0x400)) {
        mant <<= 1;
        ++e;
      }
      mant &= 0x3FF;
      x = sign | ((uint32_t)(112 - e) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7F800000 | (mant << 13);
  } else {
    x = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &x, 4);
  return f;
}

void FloatsToHalves(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
#ifdef __F16C__
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
        _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
  }
#endif
  for (; i < n; ++i) dst[i] = FloatToHalf(src[i]);
}

void HalvesToFloats(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
#ifdef __F16C__
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
  }
#endif
  for (; i < n; ++i) dst[i] = HalfToFloat(src[i]);
}

// The encoded article separator ("  <page>\n    <title>" after the WRT
// dictionary transform), as vocabulary indices of the enwik9 preprocessed
// stream. Validated against the dictionary encoding by
// SaveArticleBoundaries in runner.cpp; article boundaries correspond
// exactly to the occurrences of this sequence.
const unsigned char kArticleSeparator[15] = {
    0x08, 0x08, 0x25, 0xac, 0x65, 0x27, 0x05,
    0x08, 0x08, 0x08, 0x08, 0x25, 0xac, 0x68, 0x27};

// Articles longer than this are cut into pieces of exactly this many tokens
// (plus a shorter last piece), each a fresh transformer context — the same
// splitting the training data loader applies (split_article_lengths with
// max_article_tokens = 2^17). Must not exceed the transformer's rope table
// (131072 positions).
const unsigned long long kMaxArticleTokens = 1ULL << 17;

}  // namespace

HalfFileWriter::HalfFileWriter(const std::string& path) : path_(path),
    buffer_(kHalfBufferSize) {
  file_ = fopen(path.c_str(), "wb");
  if (!file_) Fail("cannot open %s for writing", path.c_str());
}

HalfFileWriter::~HalfFileWriter() {
  Flush();
  fclose(file_);
}

void HalfFileWriter::Write(const float* values, size_t n) {
  if (used_ + n > buffer_.size()) Flush();
  FloatsToHalves(values, buffer_.data() + used_, n);
  used_ += n;
}

void HalfFileWriter::WriteHalves(const uint16_t* values, size_t n) {
  if (used_ + n > buffer_.size()) Flush();
  memcpy(buffer_.data() + used_, values, n * sizeof(uint16_t));
  used_ += n;
}

void HalfFileWriter::Flush() {
  if (used_ == 0) return;
  if (fwrite(buffer_.data(), sizeof(uint16_t), used_, file_) != used_) {
    Fail("failed writing to %s (disk full?)", path_.c_str());
  }
  used_ = 0;
}

HalfFileReader::HalfFileReader(const std::string& path,
    unsigned long long num_distributions, unsigned int vocab_size)
    : path_(path), buffer_(kHalfBufferSize) {
  file_ = fopen(path.c_str(), "rb");
  if (!file_) Fail("cannot open %s for reading", path.c_str());
  fseeko(file_, 0, SEEK_END);
  unsigned long long size = ftello(file_);
  fseeko(file_, 0, SEEK_SET);
  unsigned long long expected = num_distributions * vocab_size * 2;
  if (size != expected) {
    Fail("--load-transformer-probs: %s has %llu bytes but exactly %llu were "
        "expected (%llu input bytes x %u vocabulary size x 2 bytes per "
        "float16); the file is too %s", path.c_str(), size, expected,
        num_distributions, vocab_size, size < expected ? "short" : "long");
  }
}

HalfFileReader::~HalfFileReader() {
  fclose(file_);
}

void HalfFileReader::Read(float* values, size_t n) {
  if (available_ < n) {
    memmove(buffer_.data(), buffer_.data() + pos_,
        available_ * sizeof(uint16_t));
    pos_ = 0;
    available_ += fread(buffer_.data() + available_, sizeof(uint16_t),
        buffer_.size() - available_, file_);
    if (available_ < n) {
      Fail("unexpected end of file while reading %s", path_.c_str());
    }
  }
  HalvesToFloats(buffer_.data() + pos_, values, n);
  pos_ += n;
  available_ -= n;
}


// ---------------------------------------------------------------------------
// Dev-only section timing (compile with -DCMIX_PROF). rdtsc ticks are summed
// per section and printed at exit (per byte, and as a share of the total).
#ifdef CMIX_PROF
#include <x86intrin.h>
#include <chrono>
namespace cmixprof {
enum Sec { BRACKET, FXCM, DIRECT, MATCH, INDNS, INDR, PPMD_BIT, PPMD_BYTE,
  TRANSFORMER, BYTEMIX, MIX0_MIX, MIX0_UPD, MIX1, SSE_APM, CTX, INPUTS,
  N_SEC };
const char* kNames[N_SEC] = {"bracket (P+Pe+BU)", "fxcm (paq8 model+mixers)",
  "direct", "match (10)", "indirect_ns (15)", "indirect_r", "ppmd bit",
  "ppmd byte update", "transformer step (+f16 glue)", "byte_mixer",
  "mixer0 Mix (23)", "mixer0 Perceive (23)", "mixer1 Mix+Perceive",
  "sse+apm", "context manager", "input glue (SetInput/logit)"};
unsigned long long t[N_SEC], t_match[16], t_ns[32], t_mix0[32], t_mix0u[32];
unsigned long long t_predict, t_perceive, bits;
std::chrono::steady_clock::time_point wall0;
unsigned long long tsc0;
bool started = false;
inline unsigned long long now() { return __rdtsc(); }
struct Printer {
  ~Printer() {
    if (!bits) return;
    double secs = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall0).count();
    double tsc_hz = (now() - tsc0) / secs;
    double bytes = bits / 8.0;
    double tot = t_predict + t_perceive;
    // The per-model timers advance the section clock, so the group sections
    // only hold the residue: fold the per-model sums back in.
    for (int i = 0; i < 16; ++i) t[MATCH] += t_match[i];
    for (int i = 0; i < 32; ++i) {
      t[INDNS] += t_ns[i];
      t[MIX0_MIX] += t_mix0[i];
      t[MIX0_UPD] += t_mix0u[i];
    }
    fprintf(stderr, "\n== cmix section profile: %.0f bytes, tsc %.3f GHz, "
        "wall since first bit %.2f s (%.2f us/byte) ==\n", bytes, tsc_hz / 1e9,
        secs, secs / bytes * 1e6);
    fprintf(stderr, "Predict+Perceive total: %.2f us/byte\n",
        tot / bytes / tsc_hz * 1e6);
    double acc = 0;
    for (int i = 0; i < N_SEC; ++i) {
      acc += t[i];
      fprintf(stderr, "  %-32s %8.2f us/byte %6.2f%%\n", kNames[i],
          t[i] / bytes / tsc_hz * 1e6, 100.0 * t[i] / tot);
    }
    fprintf(stderr, "  %-32s %8.2f us/byte %6.2f%%\n", "unaccounted",
        (tot - acc) / bytes / tsc_hz * 1e6, 100.0 * (tot - acc) / tot);
    fprintf(stderr, "match per model (us/byte):");
    for (int i = 0; i < 10; ++i) fprintf(stderr, " %.2f", t_match[i] / bytes / tsc_hz * 1e6);
    fprintf(stderr, "\nindirect_ns per model (us/byte):");
    for (int i = 0; i < 15; ++i) fprintf(stderr, " %.2f", t_ns[i] / bytes / tsc_hz * 1e6);
    fprintf(stderr, "\nmixer0 Mix per mixer (us/byte):");
    for (int i = 0; i < 23; ++i) fprintf(stderr, " %.2f", t_mix0[i] / bytes / tsc_hz * 1e6);
    fprintf(stderr, "\nmixer0 Perceive per mixer (us/byte):");
    for (int i = 0; i < 23; ++i) fprintf(stderr, " %.2f", t_mix0u[i] / bytes / tsc_hz * 1e6);
    fprintf(stderr, "\n");
  }
} printer;
}  // namespace cmixprof
#define PROF_T0(v) unsigned long long v = cmixprof::now()
#define PROF_ADD(dst, v) do { unsigned long long _n = cmixprof::now(); \
    (dst) += _n - (v); (v) = _n; } while (0)
#else
#define PROF_T0(v) do {} while (0)
#define PROF_ADD(dst, v) do {} while (0)
#endif

__attribute__((minsize))  // one-shot init: size over speed
Predictor::Predictor(const std::vector<bool>& vocab,
    const PredictorOptions& options) : manager_(),
    sigmoid_(100001), vocab_(vocab),
#ifndef CMIX_NO_ANALYSIS
    ppmd_only_(options.ppmd_only),
    transformer_only_(options.transformer_only),
#endif
    num_input_bytes_(options.num_input_bytes) {
  for (int i = 0; i < 256; ++i) {
    if (vocab_[i]) vocab_bytes_.push_back(i);
  }
  vocab_size_ = vocab_bytes_.size();
  // Uniform, so that the loss of the first byte — predicted before the
  // transformer has produced anything — is counted the same way the byte
  // mixer's initial state makes it count outside --transformer-only.
  probs_scratch_.assign(vocab_size_, 1.0f);
#ifndef CMIX_NO_ANALYSIS
  if (options.transformer_only && options.transformer_weights.empty()) {
    Fail("--transformer-only runs the transformer, but no transformer "
        "weights are available");
  }
  if (!options.save_ppmd_probs.empty()) {
    ppmd_probs_writer_.reset(new HalfFileWriter(options.save_ppmd_probs));
  }
  if (!options.load_transformer_probs.empty()) {
    // The loaded distributions stand in for the transformer's output, so the
    // transformer must be the model that would otherwise have run.
    if (options.transformer_weights.empty() && !ppmd_only_) {
      Fail("--load-transformer-probs replaces the transformer's output "
          "distributions, but no transformer is enabled: the lstm would be "
          "run instead");
    }
    transformer_probs_reader_.reset(new HalfFileReader(
        options.load_transformer_probs, options.num_input_bytes, vocab_size_));
    // The loss of the loaded distributions is the transformer's loss.
    print_transformer_loss_ = true;
  }
#endif
  if (!options.transformer_weights.empty() && !ppmd_only_ &&
      !transformer_probs_reader_) {
    if (vocab_size_ != 205) {
      Fail("the transformer was trained on the enwik9 vocabulary of 205 "
          "bytes, but this input has a vocabulary of %u bytes", vocab_size_);
    }
    transformer_.reset(new fx2::opt::TransformerOpt(
        options.transformer_weights.c_str(), fx2::opt::AttnKind::KVI8));
    half_scratch_.resize(vocab_size_);
    transformer_probs_.resize(vocab_size_);
    print_transformer_loss_ = true;
#ifndef CMIX_NO_ANALYSIS
    if (!options.save_transformer_probs.empty()) {
      transformer_probs_writer_.reset(
          new HalfFileWriter(options.save_transformer_probs));
    }
#endif
  }
  for (int i = 0; i < 256; ++i) byte_to_index_[i] = -1;
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    byte_to_index_[vocab_bytes_[i]] = i;
  }
  // 0xFF is not a vocabulary index, so the window cannot match the
  // separator before 15 real tokens have been seen.
  memset(separator_window_, 0xFF, sizeof(separator_window_));
  memset(acache_sep_window_, 0xFF, sizeof(acache_sep_window_));
  if (ppmd_only_ || transformer_only_) {
    AddPPMD();
    return;
  }
  ParseDevKnobs();
#ifdef CMIX_COMBO
  census_.reset(new CensusModel());  // = CMIX_CENSUS=1
#endif
#ifdef CMIX_DEV
  if (const char* v = getenv("CMIX_CENSUS")) {
    census_.reset(atoi(v) ? new CensusModel() : nullptr);
  }
  if (const char* v = getenv("CMIX_CENSUS_EPS")) census_eps_ = atof(v);
  if (const char* v = getenv("CMIX_COSTDUMP")) {
    cost_file_ = fopen((std::string(v) + ".cost").c_str(), "wb");
    rule_file_ = fopen((std::string(v) + ".rule").c_str(), "wb");
  }
#endif
#if defined(CMIX_COMBO) && defined(CMIX_DEV)
  hdr_mode_ = 7;  // header-tail model (= CMIX_HDR=7); release: constant
  lang_mode_ = CMIX_LANG_DEFAULT;  // lang-tail model (= CMIX_LANG=3)
#endif
#ifdef CMIX_DEV
  if (const char* v = getenv("CMIX_SSE")) sse_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_FXCM_FIX")) fxcm_fix_ = atoi(v);
  if (const char* v = getenv("CMIX_L1_SKIP")) l1_skip_ = atoi(v);
  if (const char* v = getenv("CMIX_FXCM_TF")) fxcm_tf_ = atoi(v);
  if (const char* v = getenv("CMIX_TFCONF")) tfconf_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_TFCONF_LR")) tfconf_lr_ = atof(v);
  if (const char* v = getenv("CMIX_L1_RES_LR")) l1_res_lr_ = atof(v);
  if (const char* v = getenv("CMIX_STRUCT")) struct_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_STRUCT_LR")) struct_lr_ = atof(v);
  if (const char* v = getenv("CMIX_SAPM_R")) sapm_rate_ = atof(v);
  if (const char* v = getenv("CMIX_SAPM_MLR")) sapm_mlr_ = atof(v);
  if (const char* v = getenv("CMIX_HDR")) hdr_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_LANG")) lang_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_TITLE")) title_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_GEO")) geo_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_ACACHE")) acache_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_AUX_TF")) aux_tf_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_PRIME")) prime_enabled_ = atoi(v);
  prime_path_ = options.prime_path;
  prime_bytes_ = options.prime_bytes;
#endif
  if (hdr_mode_ || lang_mode_) {
    tail_model_.reset(new TailModel(hdr_mode_, lang_mode_));
    tail_comb_.reset(new RuleCombiner(TailModel::kNumRules));
  }
#ifdef CMIX_DEV
  if (title_mode_) {
    title_model_.reset(new TitleModel(title_mode_));
    title_comb_.reset(new RuleCombiner(TitleModel::kNumRules));
  }
  if (geo_mode_) {
    geo_model_.reset(new GeoNumModel(geo_mode_));
    geo_comb_.reset(new RuleCombiner(GeoNumModel::kNumRules));
  }
  if (acache_mode_) {
    article_cache_.reset(new ArticleCache(acache_mode_));
    acache_comb_.reset(new RuleCombiner(ArticleCache::kNumRules));
  }
#endif
  fxcmv1::shrink_models = (fxcm_fix_ & 2) ? 1 : 0;
  fxcmv1::tf_mode_flags = (int)fxcm_tf_;
  fxcmv1::tf_conf = 0;
#ifdef CMIX_DEV
  if (struct_mode_ || (tfconf_mode_ & 128) || (fxcm_tf_ & 8)) {
    wiki_struct_.reset(new WikiStruct());
  }
#endif
#if !CMIX_DIB_OFF
  AddBracket();
#endif
  // With load_transformer_probs the ppmd is not run: its mixer input is a
  // constant and the transformer's distributions come from the file.
  AddPPMD();
  fxcm_model_.emplace();
  AddWord();
  AddMatch();
#if !CMIX_DIB_OFF
  AddDoubleIndirect();
#endif
  AddMixers();
  {
    // Exactly what SetInput stores for the float fxcm writes for int x.
    MixerInput scratch(sigmoid_, 1.0e-4);
    scratch.SetNumModels(1);
    for (int x = 0; x < 4096; ++x) {
      volatile float p = x * fxcmv1::conversion_factor;
      scratch.SetInput(0, p);
      fxcm_logit_tab_[x] = scratch.Inputs()[0];
    }
  }
  auxiliary_size_ = 2;
  float apm_rate = 0.02f;
#ifdef CMIX_DEV
  if (const char* v = getenv("CMIX_APM")) apm_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_APM_RATE")) apm_rate = atof(v);
  if (const char* v = getenv("CMIX_APM_W")) apm_w_ = atof(v);
  if (struct_mode_ & 8) sapm_struct_.reset(new LogitApm(16 * 256, 16, sapm_rate_, sapm_mlr_));
  if (struct_mode_ & 16) sapm_digit_.reset(new LogitApm(32 * 256, 32, sapm_rate_, sapm_mlr_));
  if (struct_mode_ & 32) sapm_conf_.reset(new LogitApm(8 * 256, 8, sapm_rate_, sapm_mlr_));
#endif
  apms_.emplace_back(256 * 16, apm_rate);
  apms_.emplace_back(65536, apm_rate);
  apms_.emplace_back(1 << 18, apm_rate);
  apms_.emplace_back(256, apm_rate);
}

unsigned long long Predictor::GetNumModels() {
  unsigned long long num = 0;

  // models
#if !CMIX_DIB_OFF
  num += bracket_model_->NumOutputs(); // bracket
#endif
  fxcm_first_ = 0;
  if (fxcm_used_ && fxcm_used_ < fxcm_model_->NumOutputs()) {
    fxcm_first_ = fxcm_model_->NumOutputs() - fxcm_used_;
  }
  num += fxcm_model_->NumOutputs() - fxcm_first_;
#if !CMIX_DIB_OFF
  num += direct_models_.size();
#endif
  num += match_models_.size();
#if !CMIX_DIB_OFF
  num += indirect_ns_models_.size();
  num += indirect_r_models_.size();
#endif
  num += 1;  // ppmd byte model (a constant input with
             // --load-transformer-probs)
  num += byte_mixer_->NumOutputs();
  if (base_byte_mixer_) num += base_byte_mixer_->NumOutputs();
  if (poe_byte_mixer_) num += poe_byte_mixer_->NumOutputs();
  if (census_) num += 2;
  if (struct_mode_ & 64) num += 1;
  return num;
}

void Predictor::AddMixer(int layer, const unsigned long long& context,
    float learning_rate) {
  learning_rate *= layer == 0 ? lr0_mul_ : lr1_mul_;
  if (layer == 0) {
    mixer_0_.emplace_back(
        layers_[layer].Inputs(), layers_[layer].ExtraInputs(), context,
      learning_rate, mixer_0_.size());
  } else {
    mixer_1_.emplace_back(
        layers_[layer].Inputs(), layers_[layer].ExtraInputs(), context,
      learning_rate, mixer_1_.size());
  }
}

void Predictor::AddBracket() {
#if !CMIX_DIB_OFF
  bracket_model_.emplace(manager_.bit_context_, 200, 10, 100000, vocab_);
  const Context& context = manager_.AddBracketContext(manager_.bit_context_, 256, 15);
  direct_models_.emplace_back(context.GetContext(), manager_.bit_context_, 30, 0,
      context.Size());
  indirect_ns_models_.emplace_back(manager_.nonstationary_, context.GetContext(),
      manager_.bit_context_, 300, manager_.shared_map_);
#endif
}

void Predictor::AddPPMD() {
  byte_model_.emplace(25, 14000, manager_.bit_context_, vocab_);
}

void Predictor::AddWord() {
#if !CMIX_DIB_OFF
  float delta = 200;
  std::vector<std::vector<unsigned int>> model_params = {
  {0},
   {0, 1}, 
      {1}, 
      {1, 2},
      {1, 3}, 
       {2, 3},
       {3, 4},
      {1, 2, 4},
      {2, 3, 4},
       {2}
      };
  for (const auto& params : model_params) {
    const Context& context = manager_.AddSparseContext(manager_.words_, params);
    indirect_ns_models_.emplace_back(manager_.nonstationary_, context.GetContext(),
        manager_.bit_context_, delta, manager_.shared_map_);
  }
#endif

  std::vector<std::vector<unsigned int>> model_params2 = {
  {0}, 
  {1}, 
      {1, 3},
       {1, 2, 3}, 
       {7, 2}};
  for (const auto& params : model_params2) {
    const Context& context = manager_.AddSparseContext(manager_.words_, params);
    match_models_.emplace_back(manager_.history_, context.GetContext(),
        manager_.bit_context_, 200, 0.5, 2000000, &(manager_.longest_match_));
#if !CMIX_DIB_OFF
    if (params[0] == 1 && params.size() == 1) {
      indirect_r_models_.emplace_back(manager_.run_map_, context.GetContext(),
          manager_.bit_context_, delta, manager_.shared_map_);
    }
#endif
  }
}

void Predictor::AddMatch() {
  float delta = 0.5;
  int limit = 200;
  unsigned long long max_size = 2000000;
  std::vector<std::vector<int>> model_params = {
  {0, 8}, 
  {1, 8}, 
  {7, 4},
      {11, 3}, 
      {13, 2}, 
  };

  for (const auto& params : model_params) {
    const Context& context = manager_.AddContextHashContext(manager_.bit_context_,params[0], params[1]);
    match_models_.emplace_back(manager_.history_, context.GetContext(),
        manager_.bit_context_, limit, delta, std::min(max_size, context.Size()),
        &(manager_.longest_match_));
  }
}

void Predictor::AddDoubleIndirect() {
#if !CMIX_DIB_OFF
  float delta = 400;
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind1,  manager_.bit_context_, delta, manager_.shared_map_);
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind2,  manager_.bit_context_, delta, manager_.shared_map_);
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind3,  manager_.bit_context_, delta, manager_.shared_map_);
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind5,  manager_.bit_context_, delta, manager_.shared_map_);
#endif
}
unsigned int Discretize(float p) {
  return 1 + 4094 * p;
}
__attribute__((minsize))  // one-shot init: size over speed
void Predictor::AddMixers() {
#if defined(CMIX_COMBO) && defined(CMIX_DEV)
  // Compile-time default of the confirmed mixer combo (= CMIX_SSE=0
  // CMIX_TFIN=8 CMIX_LR1=0.3); dev env vars below still override.
  // (release: the DEV_KNOB constants in predictor.h)
  sse_mode_ = 0;
  tf_in_ = 8;
  lr1_mul_ = 0.3f;
#endif
#ifdef CMIX_DEV
  if (const char* v = getenv("CMIX_SSE")) sse_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_TFIN")) tf_in_ = atoi(v);
  if (const char* v = getenv("CMIX_LINK")) lin_k_ = atof(v);
  if (const char* v = getenv("CMIX_BIASV")) bias_v_ = atof(v);
  if (const char* v = getenv("CMIX_INIT")) init_mode_ = atoi(v);
  if (const char* v = getenv("CMIX_INITW")) init_w_ = atof(v);
  if (const char* v = getenv("CMIX_INITW1")) init_w1_ = atof(v);
  if (const char* v = getenv("CMIX_LR0")) lr0_mul_ = atof(v);
#ifdef CMIX_DEV
  if (const char* v = getenv("CMIX_SECT_LR")) sect_lr_ = atoll(v);
#endif
  if (const char* v = getenv("CMIX_LR1")) lr1_mul_ = atof(v);
  if (const char* v = getenv("CMIX_CTXDECAY")) ctx_decay_ = atoi(v);
  if (const char* v = getenv("CMIX_CTXDECAY_S")) ctx_decay_scale_ = atof(v);
#endif
  unsigned int vocab_size = 0;
  for (unsigned int i = 0; i < vocab_.size(); ++i) {
    if (vocab_[i]) ++vocab_size;
  }
  // With the transformer the lstm is never run: the byte mixer only carries
  // the externally set distribution, so the lstm (and its memory) is not
  // allocated. Nothing after this point draws from rand(), so skipping the
  // lstm's initialization does not shift any other model's random state.
  byte_mixer_.emplace(1, manager_.bit_context_, vocab_,
      vocab_size,
#ifdef NO_LSTM
      nullptr);
  if (transformer_) {
    base_byte_mixer_.emplace(1, manager_.bit_context_, vocab_, vocab_size, nullptr);
    base_probs_scratch_.assign(vocab_size, 1.0f / vocab_size);
    poe_byte_mixer_.emplace(1, manager_.bit_context_, vocab_, vocab_size, nullptr);
    poe_probs_scratch_.assign(vocab_size, 1.0f / vocab_size);
    for (int b = 0; b < 8; ++b) {
      poe_w_[b][0] = 0.65f; poe_w_[b][1] = 0.25f; poe_w_[b][2] = 0.10f;
      float t = 0.0f;
      for (int q = 0; q < 3; ++q) t += poe_w_[b][q];
      for (int q = 0; q < 3; ++q) poe_w_[b][q] /= t;
    }
  }
#else
      transformer_ ? nullptr :
      new Lstm(vocab_size, vocab_size, 200, 1, 128, 0.03, 10));
#endif

  for (int i = 0; i < 2; ++i) {
    layers_.emplace_back(sigmoid_,
        1.0e-4);
  }

  unsigned long long input_size = GetNumModels();
  tf_in_index_ = input_size;
  if (tf_in_ & 1) ++input_size;
  if (tf_in_ & 2) ++input_size;
  if (tf_in_ & 4) ++input_size;
  printf("num models %llu\n", input_size);
  layers_[0].SetNumModels(input_size);

  AddMixer(0, manager_.mx9, 0.005); 
  AddMixer(0, manager_.mx10, 0.0005); 
  AddMixer(0, manager_.mx11, 0.005); 
  AddMixer(0, manager_.mx12, 0.0005); 
  AddMixer(0, manager_.mx13, 0.005); 
  AddMixer(0, manager_.mxx, 0.001);
  AddMixer(0, manager_.recent_bytes_[2], 0.002);
  AddMixer(0, manager_.line_break_, 0.0007);
  AddMixer(0, manager_.longest_match_, 0.0005);
  AddMixer(0, manager_.mx19cxt, 0.002);
  AddMixer(0, manager_.auxiliary_context_, 0.0005);
  AddMixer(0, manager_.mx18, 0.001);
  AddMixer(0,manager_.mx7, 0.001);
  AddMixer(0, manager_.wordscxt, 0.005);
  AddMixer(0, manager_.b2streamcxt, 0.001);
  AddMixer(0, manager_.mx5, 0.001);
  AddMixer(0, manager_.mx6, 0.005);
  AddMixer(0, manager_.b3streamcxt, 0.001);
  AddMixer(0, manager_.mx8, 0.001);
  AddMixer(0, manager_.mx17, 0.005);
  AddMixer(0, manager_.mx16, 0.005);
  AddMixer(0, manager_.mx14, 0.005);
  AddMixer(0, manager_.mx15, 0.005);
  if (census_) AddMixer(0, census_ctx_, 0.005);

  float tf_lr = 0.002f, l1_lr = 0.0003f;
#ifdef CMIX_DEV
  if (const char* v = getenv("CMIX_TFMIX")) tf_mix_ = atoi(v);
  if (const char* v = getenv("CMIX_TFMIX_LR")) tf_lr = atof(v);
  if (const char* v = getenv("CMIX_L1")) l1_mix_ = atoi(v);
  if (const char* v = getenv("CMIX_L1_LR")) l1_lr = atof(v);
#endif
  if (tf_mix_ & 1) AddMixer(0, tf_ctx_, tf_lr);
  if (tf_mix_ & 2) AddMixer(0, tf_ctx2_, tf_lr);
  if (tfconf_mode_ & 1) AddMixer(0, tfconf_ctx1_, tfconf_lr_);
  if (tfconf_mode_ & 2) AddMixer(0, tfconf_ctx2_, tfconf_lr_);
  if (tfconf_mode_ & 4) AddMixer(0, tfconf_ctx3_, tfconf_lr_);
  if (tfconf_mode_ & 8) AddMixer(0, tfconf_ctx4_, tfconf_lr_);
  if (struct_mode_ & 1) AddMixer(0, struct_ctx1_, struct_lr_);
  if (struct_mode_ & 2) AddMixer(0, struct_ctx2_, struct_lr_);
  if (struct_mode_ & 4) AddMixer(0, struct_dctx_, struct_lr_);

  unsigned int extra_l1 = 0;
  if (l1_skip_ & 1) extra_l1 += 1;  // PPMD direct skip
  if (l1_skip_ & 2) extra_l1 += 1;  // constant bias 1.0
  if (l1_skip_ & 4) extra_l1 += 6;  // FXCM mixer + 5 APMs (indices 423..428)

  input_size = mixer_0_.size() + auxiliary_size_ + extra_l1 + (base_byte_mixer_ ? 1 : 0) + (poe_byte_mixer_ ? 1 : 0);
  layers_[1].SetNumModels(input_size);
  {
    unsigned int tf_index = GetNumModels() - 1;
    for (auto& m : mixer_0_) {
      m.init_mode_ = init_mode_; m.init_index_ = tf_index; m.init_w_ = init_w_;
      m.ctx_decay_ = ctx_decay_; m.ctx_decay_scale_ = ctx_decay_scale_;
    }
  }

  AddMixer(1,manager_.zero_context_, 0.0003);
  if (l1_mix_ & 1) mixer_1_.emplace_back(layers_[1].Inputs(),
      layers_[1].ExtraInputs(), tf_ctx_, l1_lr, 0);
  if (l1_mix_ & 2) mixer_1_.emplace_back(layers_[1].Inputs(),
      layers_[1].ExtraInputs(), tf_ctx2_, l1_lr, 0);
#ifdef CMIX_DEV
  if (tfconf_mode_ & (16 | 32 | 64 | 128)) {
    mixer_1_res_.reset(new Mixer(layers_[1].Inputs(),
        layers_[1].ExtraInputs(), l1_res_ctx_, l1_res_lr_, 0));
  }
#endif

  layers_[0].SetExtraInputSize(mixer_0_.size());

}
int lstmpr=0, lstmex=0;
float byte_mixer_output=0.0f;

void Predictor::ParseDevKnobs() {
#ifdef CMIX_DEV  // release: the off_* masks are constants (predictor.h)
  off_direct_.assign(8, 0); off_match_.assign(16, 0); off_ns_.assign(32, 0);
  off_r_.assign(4, 0); off_mix0_.assign(32, 0);
#ifdef CMIX_COMBO
  // = CMIX_OFF=x0,x1,x13,x16,x19,x20 (CMIX_OFF in dev adds to this).
  for (int i : {0, 1, 13, 16, 19, 20}) off_mix0_[i] = 1;
#endif
  // CMIX_MIXON=0,1,13: re-enable layer-0 mixers that CMIX_COMBO turns off
  if (const char* v = getenv("CMIX_MIXON")) {
    for (const char* q = v; *q;) {
      int i = atoi(q);
      if (i >= 0 && i < 32) off_mix0_[i] = 0;
      while (*q && *q != ',') ++q;
      if (*q == ',') ++q;
    }
  }
#endif
#ifdef CMIX_DEV
  // CMIX_OFF: comma-separated list of models to disable: "b" (bracket),
  // "p" (ppmd mixer input only; the ppmd still feeds the transformer),
  // "dN" direct N, "mN" match N, "nN" indirect_ns N, "rN" indirect_r N,
  // "xN" layer-0 mixer N. Ranges "m0-4" are accepted.
  if (const char* v = getenv("CMIX_OFF")) {
    std::string str(v);
    size_t pos = 0;
    while (pos < str.size()) {
      size_t comma = str.find(',', pos);
      if (comma == std::string::npos) comma = str.size();
      std::string tok = str.substr(pos, comma - pos);
      pos = comma + 1;
      if (tok.empty()) continue;
      char kind = tok[0];
      if (kind == 'b') { off_bracket_ = true; continue; }
      if (kind == 'p') { off_ppmd_input_ = true; continue; }
      int a = atoi(tok.c_str() + 1), b = a;
      size_t dash = tok.find('-');
      if (dash != std::string::npos) b = atoi(tok.c_str() + dash + 1);
      std::vector<char>* vec = kind == 'd' ? &off_direct_ : kind == 'm' ?
          &off_match_ : kind == 'n' ? &off_ns_ : kind == 'r' ? &off_r_ :
          kind == 'x' ? &off_mix0_ : nullptr;
      if (!vec) Fail("CMIX_OFF: unknown model kind '%c'", kind);
      for (int i = a; i <= b; ++i) (*vec)[i] = 1;
    }
  }
  if (const char* v = getenv("CMIX_FXCM_TAIL")) fxcm_used_ = atoi(v);
  if (const char* v = getenv("CMIX_WSTAT")) wstat_ = atoi(v) != 0;
#endif
}

void Predictor::AccumulateWeightStats() {
  // Mean |w_i * x_i| over layer-0 mixers: the contribution of input i to the
  // mixer's dot product. Sampled every 8th bit.
  const std::valarray<float>& in = layers_[0].Inputs();
  if (wstat_acc_.empty()) wstat_acc_.assign(in.size(), 0.0);
  for (auto& m : mixer_0_) {
    const ContextData* d = m.last_data();
    if (!d) continue;
    for (size_t i = 0; i < in.size(); ++i) {
      wstat_acc_[i] += std::fabs(d->weights[i] * in[i]);
    }
  }
  ++wstat_n_;
}

void Predictor::PrintWeightStats() {
  if (!wstat_n_) return;
  FILE* f = fopen("wstat.txt", "w");
  if (!f) return;
  double norm = 1.0 / (wstat_n_ * mixer_0_.size());
  for (size_t i = 0; i < wstat_acc_.size(); ++i) {
    fprintf(f, "%zu %.6g\n", i, wstat_acc_[i] * norm);
  }
  fclose(f);
}

float Predictor::Predict() {
  if (ppmd_only_ || transformer_only_) {
    float p = byte_model_->Predict()[0];
    // Keep the prediction away from 0 and 1 for the arithmetic coder.
    if (p < 0.001f) p = 0.001f;
    if (p > 0.999f) p = 0.999f;
    return p;
  }
#ifdef CMIX_PROF
  if (!cmixprof::started) {
    cmixprof::started = true;
    cmixprof::wall0 = std::chrono::steady_clock::now();
    cmixprof::tsc0 = cmixprof::now();
  }
  unsigned long long prof_start = cmixprof::now();
#endif
  PROF_T0(pt);
  unsigned int input_index = 0;
#if !CMIX_DIB_OFF
  if (off_bracket_) {
    layers_[0].SetStretchedInput(input_index++, 0.0f);
  } else {
    auto bracket_model_output = bracket_model_->Predict()[0];
    layers_[0].SetInput(input_index++, bracket_model_output);
  }
  PROF_ADD(cmixprof::t[cmixprof::BRACKET], pt);
#endif

  const auto& fxcm_model_outputs = fxcm_model_->Predict();
  unsigned int fxcm_first = input_index;
  unsigned int fxcm_n = fxcm_model_->NumOutputs();
  for (unsigned int j = fxcm_first_; j < fxcm_n; ++j) {
    float fx = fxcmv1::model_predictions_x[j];
    if (fx >= 0.0f && fx < 4096.0f)  // an exact int: x * cf is tabulated
      layers_[0].SetRaw(input_index, fxcm_logit_tab_[(int)fx]);
    else if (fx == -1e30f)  // never written: model_predictions' initial 0.5f
      layers_[0].SetInput(input_index, 0.5f);
    else
      layers_[0].SetInput(input_index, fx * fxcmv1::conversion_factor);
    ++input_index;
  }
  auto fxcm_model_index = input_index - 1;
  PROF_ADD(cmixprof::t[cmixprof::INPUTS], pt);
  unsigned int fxcm_real_index = fxcm_first + 428;
  unsigned int aux_fxcm_index = (fxcm_fix_ & (1 | 2 | 8)) ? fxcm_real_index : fxcm_model_index;
  unsigned int l1_fxcm_index = (fxcm_fix_ & (1 | 2 | 4)) ? fxcm_real_index : fxcm_model_index;
  

#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    if (off_direct_[i]) {
      layers_[0].SetStretchedInput(input_index++, 0.0f);
      continue;
    }
    const std::valarray<float>& outputs = direct_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
  }
  PROF_ADD(cmixprof::t[cmixprof::DIRECT], pt);
#endif

  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    if (off_match_[i]) {
      layers_[0].SetStretchedInput(input_index++, 0.0f);
      continue;
    }
    const std::valarray<float>& outputs = match_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
    PROF_ADD(cmixprof::t_match[i], pt);
  }
  PROF_ADD(cmixprof::t[cmixprof::MATCH], pt);
#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    if (off_ns_[i]) {
      layers_[0].SetStretchedInput(input_index++, 0.0f);
      continue;
    }
    const std::valarray<float>& outputs = indirect_ns_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
    PROF_ADD(cmixprof::t_ns[i], pt);
  }
  PROF_ADD(cmixprof::t[cmixprof::INDNS], pt);
 
 for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    if (off_r_[i]) {
      layers_[0].SetStretchedInput(input_index++, 0.0f);
      continue;
    }
    const std::valarray<float>& outputs = indirect_r_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
  }
  PROF_ADD(cmixprof::t[cmixprof::INDR], pt);
#endif
  unsigned int ppmd_index = input_index;
  if (off_ppmd_input_) {
    layers_[0].SetStretchedInput(input_index++, 0.0f);
  } else {
    layers_[0].SetInput(input_index++,
        byte_model_ ? byte_model_->Predict()[0] : 0.5f);
  }
  PROF_ADD(cmixprof::t[cmixprof::PPMD_BIT], pt);

  float byte_mixer_override = -1;

  if (byte_mixer_output == 0 || byte_mixer_output == 1) byte_mixer_override = byte_mixer_output;
  {
    float q = byte_mixer_output;
    if (q < 1e-7f) q = 1e-7f;
    else if (q > 1.0f - 1e-7f) q = 1.0f - 1e-7f;
    layers_[0].SetStretchedInput(input_index++, logf(q / (1.0f - q)));
  }
  auto byte_mixer_index = input_index - 1;
  unsigned int base_bm_index = byte_mixer_index;
  if (base_byte_mixer_) {
    float q = base_byte_mixer_->Predict()[0];
    if (q < 1e-7f) q = 1e-7f;
    else if (q > 1.0f - 1e-7f) q = 1.0f - 1e-7f;
    layers_[0].SetStretchedInput(input_index++, logf(q / (1.0f - q)));
    base_bm_index = input_index - 1;
  }
  unsigned int poe_bm_index = byte_mixer_index;
  if (poe_byte_mixer_) {
    float q = poe_byte_mixer_->Predict()[0];
    if (q < 1e-7f) q = 1e-7f;
    else if (q > 1.0f - 1e-7f) q = 1.0f - 1e-7f;
    layers_[0].SetStretchedInput(input_index++, logf(q / (1.0f - q)));
    poe_bm_index = input_index - 1;
  }
  if ((tf_in_ & 8) && byte_mixer_override < 0) {
    // exact logit instead of the 1e-4-clamped table logit
    float q = byte_mixer_output;
    if (q < 1e-6f) q = 1e-6f;
    if (q > 1 - 1e-6f) q = 1 - 1e-6f;
    layers_[0].SetStretchedInput(byte_mixer_index, logf(q / (1 - q)));
  }
  if (tf_in_ & 1) layers_[0].SetStretchedInput(input_index++, bias_v_);
  if (tf_in_ & 2) layers_[0].SetStretchedInput(input_index++,
      (byte_mixer_output - 0.5f) * lin_k_);
  if (tf_in_ & 4) {
    // confident-only stretch: active when the transformer is sure
    float s = layers_[0].Inputs()[byte_mixer_index];
    layers_[0].SetStretchedInput(input_index++, fabsf(s) > 4.0f ? s : 0.0f);
  }
  if (census_) {
    census_ctx_ = 0;
    float in1 = 0, in2 = 0;
    if (census_->rule() != CensusModel::kNone) {
      unsigned int c0 = manager_.bit_context_ & 255;
      int k = c0 ? 31 - __builtin_clz(c0) : 0;  // bits known
      const bool* ok = census_->allowed();
      const std::valarray<float>& bp = byte_mixer_->BytePredict();
      double s1 = 0, s0 = 0, m1 = 0, m0 = 0;
      for (int b = 0; b < 256; ++b) {
        if (((b | 256) >> (8 - k)) != (int)c0 || !vocab_[b]) continue;
        double w = ok[b] ? 1.0 : census_eps_;
        if ((b >> (7 - k)) & 1) { s1 += bp[b] * w; m1 += w; }
        else { s0 += bp[b] * w; m0 += w; }
      }
      if (s0 + s1 > 0) {
        in1 = sigmoid_.Logit(std::min(0.9999, std::max(0.0001,
            s1 / (s0 + s1))));
        in2 = sigmoid_.Logit(std::min(0.9999, std::max(0.0001,
            m1 / (m0 + m1))));
        census_ctx_ = census_->rule();
      }
    }
    layers_[0].SetStretchedInput(input_index++, in1);
    layers_[0].SetStretchedInput(input_index++, in2);
  }
  if (struct_mode_ & 64) {
    unsigned int c0 = manager_.bit_context_ & 255;
    layers_[0].SetInput(input_index++, wiki_struct_->PredictDigitModel(c0));
  }

  if (aux_tf_mode_ == 1) {
    manager_.auxiliary_context_ = Sigmoid::Logistic(layers_[0].Inputs()[byte_mixer_index]) * 15;
  } else if (aux_tf_mode_ == 2) {
    manager_.auxiliary_context_ = tf_conf4_;
  } else {
    float auxiliary_average = Sigmoid::Logistic(layers_[0].Inputs()[aux_fxcm_index]) + Sigmoid::Logistic(layers_[0].Inputs()[byte_mixer_index]);
    auxiliary_average /= auxiliary_size_;
    manager_.auxiliary_context_ =auxiliary_average * 15;
  }
  {
    float tf = layers_[0].Inputs()[byte_mixer_index];
    int q = (int)((tf + 8.0f) * 1.5f);
    if (q < 0) q = 0;
    if (q > 23) q = 23;
    unsigned int c0 = manager_.bit_context_ & 255;
    tf_ctx_ = q * 256 + c0;
    unsigned int bpos = c0 ? 31 - __builtin_clz(c0) : 0;
    tf_ctx2_ = (q * 8 + bpos) * 16 + ((manager_.recent_bytes_[0] & 255) >> 4);
    if (tfconf_mode_ || (struct_mode_ & 32)) {
      float fx = layers_[0].Inputs()[fxcm_real_index];
      float atf = tf < 0 ? -tf : tf;
      float afx = fx < 0 ? -fx : fx;
      unsigned int agree_q;
      if ((tf >= 0 && fx >= 0) || (tf < 0 && fx < 0)) {
        agree_q = (atf > 3.0f && afx > 2.0f) ? 0u : 1u;
      } else {
        agree_q = (atf > afx) ? 2u : 3u;
      }
      tfconf_ctx1_ = (tf_top1_q_ << 3) | bpos;
      tfconf_ctx2_ = (tf_ent_q_ << 3) | bpos;
      tfconf_ctx3_ = (((tf_top1_q_ << 2) | agree_q) << 3) | bpos;
      tfconf_ctx4_ = (tf_ent_q_ << 8) | c0;
      if (tfconf_mode_ & 16) l1_res_ctx_ = tf_ent_q_;
      else if (tfconf_mode_ & 32) l1_res_ctx_ = (tf_ent_q_ << 2) | agree_q;
      else if (tfconf_mode_ & 64) l1_res_ctx_ = (tf_top1_q_ << 3) | bpos;
      else if (tfconf_mode_ & 128) l1_res_ctx_ = wiki_struct_->StructClass();
    }
    if (wiki_struct_) {
      unsigned int sc = wiki_struct_->StructClass();
      struct_ctx1_ = (sc << 3) | bpos;
      struct_ctx2_ = (sc << 8) | c0;
      struct_dctx_ = wiki_struct_->DigitMixerCtx(bpos);
    }
  }
  PROF_ADD(cmixprof::t[cmixprof::INPUTS], pt);

  for (unsigned int i = 0; i < mixer_0_.size(); ++i) {
    if (!off_mix0_[i]) mixer_0_[i].PrefetchResolve();
  }
  for (unsigned int i = 0; i < 2 && i < mixer_0_.size(); ++i) {
    if (!off_mix0_[i]) mixer_0_[i].PrefetchWeights();
  }
  for (unsigned int i = 0; i < mixer_0_.size(); ++i) {
    if (i + 2 < mixer_0_.size() && !off_mix0_[i + 2]) mixer_0_[i + 2].PrefetchWeights();
    float p = 0.0f;
    if (!off_mix0_[i]) p = mixer_0_[i].Mix();
    layers_[0].SetExtraInput(i, p);
    layers_[1].SetStretchedInput(i, p);
    PROF_ADD(cmixprof::t_mix0[i], pt);
  }
  PROF_ADD(cmixprof::t[cmixprof::MIX0_MIX], pt);
  if (wstat_ && (++wstat_bits_ & 7) == 0) AccumulateWeightStats();
  unsigned int l1_idx = mixer_0_.size();
  layers_[1].SetStretchedInput(l1_idx++, layers_[0].Inputs()[l1_fxcm_index]);
  layers_[1].SetStretchedInput(l1_idx++, layers_[0].Inputs()[byte_mixer_index]);
  if (base_byte_mixer_) {
    layers_[1].SetStretchedInput(l1_idx++, layers_[0].Inputs()[base_bm_index]);
  }
  if (poe_byte_mixer_) {
    layers_[1].SetStretchedInput(l1_idx++, layers_[0].Inputs()[poe_bm_index]);
  }
  if (l1_skip_ & 1) {
    layers_[1].SetStretchedInput(l1_idx++, layers_[0].Inputs()[ppmd_index]);
  }
  if (l1_skip_ & 2) {
    layers_[1].SetStretchedInput(l1_idx++, 1.0f);
  }
  if (l1_skip_ & 4) {
    // FXCM final mixer + 5 APMs (model_predictions[422..427] -> fxcm_first+422..427)
    for (unsigned int k = 422; k <= 427; ++k) {
      layers_[1].SetStretchedInput(l1_idx++, layers_[0].Inputs()[fxcm_first + k]);
    }
  }

  float p;
  if (mixer_1_res_) {
    float z = mixer_1_[0].Mix() + mixer_1_res_->Mix();
    p = Sigmoid::Logistic(z);
    l1_comb_prob_ = p;
  } else if (mixer_1_.size() == 1) {
    p = Sigmoid::Logistic(mixer_1_[0].Mix());
  } else {
    float acc = 0;
    for (auto& m : mixer_1_) acc += m.Mix();
    p = Sigmoid::Logistic(acc / mixer_1_.size());
  }
  PROF_ADD(cmixprof::t[cmixprof::MIX1], pt);
  if (sse_mode_ == 1) p = sse_.Predict(p);
  else if (sse_mode_ == 2) p = 0.5f * (p + sse_.Predict(p));
  else if (sse_mode_ == 3) p = Sigmoid::Logistic(0.5f * (sigmoid_.Logit(p) + sigmoid_.Logit(sse_.Predict(p))));
  else if (sse_mode_ == 4) p = 0.25f * p + 0.75f * sse_.Predict(p);
  if (sapm_struct_) {
    unsigned int sc = wiki_struct_->StructClass();
    unsigned int c0 = manager_.bit_context_ & 255;
    float pc = p < 0.0001f ? 0.0001f : (p > 0.9999f ? 0.9999f : p);
    p = sapm_struct_->Predict(p, sigmoid_.Logit(pc), (sc << 8) | c0, sc, sigmoid_);
  }
  if (sapm_digit_) {
    unsigned int ds = wiki_struct_->DigitSubstate();
    if (ds > 0) {
      unsigned int c0 = manager_.bit_context_ & 255;
      float pc = p < 0.0001f ? 0.0001f : (p > 0.9999f ? 0.9999f : p);
      p = sapm_digit_->Predict(p, sigmoid_.Logit(pc), (ds << 8) | c0, ds, sigmoid_);
    } else {
      sapm_digit_->Skip();
    }
  }
  if (sapm_conf_) {
    unsigned int c0 = manager_.bit_context_ & 255;
    float pc = p < 0.0001f ? 0.0001f : (p > 0.9999f ? 0.9999f : p);
    p = sapm_conf_->Predict(p, sigmoid_.Logit(pc), (tf_ent_q_ << 8) | c0, tf_ent_q_, sigmoid_);
  }
  if (tail_model_) {
    const std::valarray<float>& bp = byte_mixer_->BytePredict();
    p = tail_comb_->Combine(p, tail_model_->probs(), &bp[0], vocab_,
                            manager_.bit_context_ & 255, tail_model_->rule(), sigmoid_);
  }
  if (title_model_) {
    const std::valarray<float>& bp = byte_mixer_->BytePredict();
    p = title_comb_->Combine(p, title_model_->probs(), &bp[0], vocab_,
                             manager_.bit_context_ & 255, title_model_->rule(), sigmoid_);
  }
  if (geo_model_) {
    const std::valarray<float>& bp = byte_mixer_->BytePredict();
    p = geo_comb_->Combine(p, geo_model_->probs(), &bp[0], vocab_,
                           manager_.bit_context_ & 255, geo_model_->rule(), sigmoid_);
  }
  if (article_cache_) {
    const std::valarray<float>& bp = byte_mixer_->BytePredict();
    p = acache_comb_->Combine(p, article_cache_->probs(), &bp[0], vocab_,
                              manager_.bit_context_ & 255, article_cache_->rule(), sigmoid_);
  }
  apm_used_ = 0;
  if (apm_mode_) {
    float s = sigmoid_.Logit(p);
    float tf = layers_[0].Inputs()[byte_mixer_index];
    unsigned int c0 = manager_.bit_context_ & 255;
    unsigned int r0 = manager_.recent_bytes_[0] & 255;
    unsigned int r1 = manager_.recent_bytes_[1] & 255;
    float sum = 0;
    int n = 0;
    if (apm_mode_ & 1) {
      int q = (int)(tf + 8.0f);
      if (q < 0) q = 0;
      if (q > 15) q = 15;
      sum += apms_[0].Predict(s, c0 * 16 + q); ++n;
    }
    if (apm_mode_ & 2) {
      sum += apms_[1].Predict(s, c0 | (r0 << 8)); ++n;
    }
    if (apm_mode_ & 4) {
      unsigned int h = ((r1 << 8 | r0) * 0x9E3779B1u) >> 14;
      sum += apms_[2].Predict(s, (h ^ c0) & ((1 << 18) - 1)); ++n;
    }
    if (apm_mode_ & 8) {
      sum += apms_[3].Predict(tf, c0); ++n;
    }
    apm_used_ = apm_mode_;
    p = p * (1.0f - apm_w_) + apm_w_ * sum / n;
  }
  PROF_ADD(cmixprof::t[cmixprof::SSE_APM], pt);
#ifdef CMIX_PROF
  cmixprof::t_predict += cmixprof::now() - prof_start;
#endif
  if (byte_mixer_override >= 0) {
    last_p_ = byte_mixer_override;
    return byte_mixer_override;
  }
  last_p_ = p;
  return p;
}

void Predictor::UpdateTfConfStats() {
  // Pure arithmetic (no libm transcendentals, bit-exact on Intel & AMD):
  // computes top-1 probability and Renyi-2 concentration s2 = sum(p^2)/(sum p)^2.
  const std::valarray<float>& bp = byte_mixer_->BytePredict();
  float sum = 0.0f, sum2 = 0.0f, mx = 0.0f;
  for (int b : vocab_bytes_) {
    float v = bp[b];
    sum += v;
    sum2 += v * v;
    if (v > mx) mx = v;
  }
  float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
  float top1 = mx * inv;
  float s2 = sum2 * inv * inv;

  static const float kTop1Thr[7] = {0.15f, 0.30f, 0.50f, 0.70f, 0.85f, 0.94f, 0.985f};
  unsigned int tq = 0;
  while (tq < 7 && top1 >= kTop1Thr[tq]) ++tq;
  tf_top1_q_ = tq;

  static const float kS2Thr[7] = {0.08f, 0.16f, 0.28f, 0.44f, 0.62f, 0.78f, 0.92f};
  unsigned int eq = 0;
  while (eq < 7 && s2 >= kS2Thr[eq]) ++eq;
  tf_ent_q_ = eq;

  static const float kTop16[15] = {
      0.08f, 0.14f, 0.21f, 0.29f, 0.38f, 0.48f, 0.58f, 0.68f,
      0.77f, 0.84f, 0.90f, 0.94f, 0.97f, 0.988f, 0.996f};
  unsigned int c4 = 0;
  while (c4 < 15 && top1 >= kTop16[c4]) ++c4;
  tf_conf4_ = c4;
}

void Predictor::WritePpmdProbs() {
  const std::valarray<float>& p = byte_model_->BytePredict();
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    probs_scratch_[i] = p[vocab_bytes_[i]];
  }
  ppmd_probs_writer_->Write(probs_scratch_.data(), vocab_size_);
}

void Predictor::LoadTransformerProbs() {
  transformer_probs_reader_->Read(probs_scratch_.data(), vocab_size_);
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    // Guard against zero (and NaN) probabilities, which would degenerate the
    // bit-level predictions fed to the arithmetic coder. Only probability
    // ratios matter downstream, so no renormalization is needed.
    if (!(probs_scratch_[i] >= 1e-9f)) probs_scratch_[i] = 1e-9f;
  }
  byte_mixer_->SetProbs(probs_scratch_.data());
}

// Replaces the lstm's byte-level update: feeds the completed byte and the
// ppmd's distribution to the pretrained transformer and passes the
// transformer's output distribution (over the next byte) to the byte mixer.
//
// The distributions cross the model boundary exactly as they did in the
// offline pipeline the transformer was trained and evaluated on
// (--save-ppmd-probs -> float16 file -> training / --load-transformer-probs):
// the
// ppmd's prior is rounded to float16 the way WritePpmdProbs writes it, and
// the output row goes through the same float16 rounding and >= 1e-6 guard
// LoadTransformerProbs applies to a file row.
//
// Articles (delimited by kArticleSeparator, and cut at kMaxArticleTokens
// like the training data loader splits them) are independent transformer
// contexts: the KV caches and recurrent states are reset at each piece's
// first token, the piece's last token is never fed (its successor starts a
// fresh context), and at the tokens the transformer therefore cannot
// predict — the first token of each piece — the ppmd's (float16-rounded)
// distribution is passed downstream instead.
void Predictor::TransformerByteUpdate() {
  const std::valarray<float>& p = byte_model_->BytePredict();
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    probs_scratch_[i] = p[vocab_bytes_[i]];
  }
  FloatsToHalves(probs_scratch_.data(), half_scratch_.data(), vocab_size_);

  int token = byte_to_index_[manager_.bit_context_];
  if (token < 0) {
    Fail("transformer: byte 0x%02x is not in the vocabulary",
        manager_.bit_context_);
  }
  memmove(separator_window_, separator_window_ + 1,
      sizeof(separator_window_) - 1);
  separator_window_[sizeof(separator_window_) - 1] = (unsigned char)token;
  ++article_tokens_;

  bool last_of_piece =
      memcmp(separator_window_, kArticleSeparator, sizeof(kArticleSeparator))
          == 0 ||
      article_tokens_ >= kMaxArticleTokens;
  if (last_of_piece) {
    // The next token starts a fresh context; its distribution is the ppmd's.
    HalvesToFloats(half_scratch_.data(), probs_scratch_.data(), vocab_size_);
    article_tokens_ = 0;
  } else {
    if (article_tokens_ == 1) transformer_->begin_article();
    transformer_->step((uint8_t)token, half_scratch_.data(),
        transformer_probs_.data());
    memcpy(probs_scratch_.data(), transformer_probs_.data(),
        vocab_size_ * sizeof(float));
  }
  if (transformer_probs_writer_) {
    transformer_probs_writer_->WriteHalves(half_scratch_.data(), vocab_size_);
  }
  const float pfloor = 1e-9f;
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    if (!(probs_scratch_[i] >= pfloor)) probs_scratch_[i] = pfloor;
  }
  // With --transformer-only there is no byte mixer: probs_scratch_ is the
  // final destination of the distribution (and what the loss is measured on).
  if (byte_mixer_) byte_mixer_->SetProbs(probs_scratch_.data());
  if (base_byte_mixer_) {
    if (last_of_piece) {
      base_byte_mixer_->SetProbs(probs_scratch_.data());
    } else {
      const float* bp = transformer_->last_base_probs();
      for (unsigned int i = 0; i < vocab_size_; ++i) {
        float v = bp[i];
        base_probs_scratch_[i] = (v >= 1e-9f) ? v : 1e-9f;
      }
      base_byte_mixer_->SetProbs(base_probs_scratch_.data());
    }
  }
  if (poe_byte_mixer_) {
    // poe_moe: online linear mixture of {TTA head, frozen base head,
    // PPMD} over the vocabulary, one weight set per PPMD-confidence bucket.
    // Weights follow a Bayesian posterior step on the last token (no
    // transcendentals); its byte mixer is one more mixer input.
    if (poe_has_prev_ && token >= 0 && (unsigned int)token < vocab_size_) {
      float* w = poe_w_[poe_prev_b_];
      float denom = 0.0f;
      float c[3];
      for (int k = 0; k < 3; ++k) {
        c[k] = w[k] * poe_prev_p_exp_[k][token];
        denom += c[k];
      }
      if (denom > 1e-12f) {
        const float lr = 0.01f;
        const float wmin = 0.01f;
        float s = 0.0f;
        for (int k = 0; k < 3; ++k) {
          w[k] = (1.0f - lr) * w[k] + lr * (c[k] / denom);
          if (w[k] < wmin) w[k] = wmin;
          s += w[k];
        }
        for (int k = 0; k < 3; ++k) w[k] /= s;
      }
    }
    if (last_of_piece) {
      poe_byte_mixer_->SetProbs(probs_scratch_.data());
      poe_has_prev_ = false;
    } else {
      float pmax = 0.0f;
      for (unsigned int i = 0; i < vocab_size_; ++i) {
        float pv = p[vocab_bytes_[i]];
        if (pv > pmax) pmax = pv;
      }
      int b = (int)(pmax * 8.0f);
      if (b < 0) b = 0;
      if (b > 7) b = 7;
      const float* w = poe_w_[b];
      for (unsigned int i = 0; i < vocab_size_; ++i) {
        float p2 = p[vocab_bytes_[i]]; if (p2 < 1e-9f) p2 = 1e-9f;
        poe_prev_p_exp_[0][i] = probs_scratch_[i];
        poe_prev_p_exp_[1][i] = base_probs_scratch_[i];
        poe_prev_p_exp_[2][i] = p2;
      }
      float sum = 0.0f;
      for (unsigned int i = 0; i < vocab_size_; ++i) {
        float pr = 0.0f;
        for (int k = 0; k < 3; ++k) pr += w[k] * poe_prev_p_exp_[k][i];
        poe_probs_scratch_[i] = pr;
        sum += pr;
      }
      float inv = sum > 0.0f ? (1.0f / sum) : (1.0f / vocab_size_);
      for (unsigned int i = 0; i < vocab_size_; ++i) {
        float pr = poe_probs_scratch_[i] * inv;
        poe_probs_scratch_[i] = (pr >= 1e-9f) ? pr : 1e-9f;
      }
      poe_byte_mixer_->SetProbs(poe_probs_scratch_.data());
      poe_prev_b_ = b;
      poe_has_prev_ = true;
    }
  }
}

// Accumulates -ln p(byte) for the byte that just completed, where p is the
// distribution (normalized over the vocabulary) the byte mixer used to
// predict it: the transformer's output, or the loaded one with
// --load-transformer-probs.
// Must run before that distribution is replaced with the next byte's.
// Prints the running average every million tokens and at the last token.
void Predictor::AccumulateTransformerLoss() {
  double sum = 0, prob = 0;
  if (byte_mixer_) {
    const std::valarray<float>& p = byte_mixer_->BytePredict();
    for (int byte : vocab_bytes_) sum += p[byte];
    prob = p[manager_.bit_context_];
  } else {
    // --transformer-only: the distribution was left in probs_scratch_.
    for (unsigned int i = 0; i < vocab_size_; ++i) sum += probs_scratch_[i];
    int index = byte_to_index_[manager_.bit_context_];
    if (index >= 0) prob = probs_scratch_[index];
  }
  double ratio = sum > 0 ? prob / sum : 0;
  if (!(ratio > 1e-38)) ratio = 1e-38;  // avoid inf from zero probabilities
  transformer_loss_sum_ -= std::log(ratio);
  ++transformer_tokens_;
  if (transformer_tokens_ % 1000000 == 0 ||
      transformer_tokens_ == num_input_bytes_) {
    fprintf(stderr, "\r%*s\r", 70, "");  // clear the progress line
    printf("transformer loss: %.6f nats/token over %llu tokens\n",
        transformer_loss_sum_ / transformer_tokens_, transformer_tokens_);
    fflush(stdout);
  }
}

void Predictor::Perceive(int bit) {
  if (ppmd_only_ || transformer_only_) {
    byte_model_->Perceive(bit);
    // Mirrors how ContextManager::UpdateContexts maintains bit_context_,
    // which the ppmd reads the completed byte from.
    bool byte_update = manager_.bit_context_ >= 128;
    manager_.bit_context_ += manager_.bit_context_ + bit;
    if (byte_update) {
      manager_.bit_context_ -= 256;
      // Before WritePpmdProbs and TransformerByteUpdate overwrite the
      // distribution the completed byte was predicted with.
      if (print_transformer_loss_) AccumulateTransformerLoss();
      byte_model_->ByteUpdate();
      if (ppmd_probs_writer_) WritePpmdProbs();
      if (transformer_) TransformerByteUpdate();
      manager_.bit_context_ = 1;
    }
    return;
  }
#ifdef CMIX_PROF
  unsigned long long prof_start = cmixprof::now();
  ++cmixprof::bits;
#endif
#ifdef CMIX_DEV
  {
    // cost under the encoder's 16-bit discretization
    double q = (1 + (unsigned int)(65534 * last_p_)) / 65536.0;
    double c = -std::log2(bit ? q : 1 - q);
    cost_all_ += c;
    if (tokens_seen_ >= 2000000) cost_late_ += c;
    if (manager_.bit_context_ >= 128) ++tokens_seen_;
  }
#endif
  PROF_T0(pt);
#if !CMIX_DIB_OFF
  if (!off_bracket_) bracket_model_->Perceive(bit);
  PROF_ADD(cmixprof::t[cmixprof::BRACKET], pt);

  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    if (!off_direct_[i]) direct_models_[i].Perceive(bit);
  }
  PROF_ADD(cmixprof::t[cmixprof::DIRECT], pt);
#endif
  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    if (!off_match_[i]) match_models_[i].Perceive(bit);
    PROF_ADD(cmixprof::t_match[i], pt);
  }
  PROF_ADD(cmixprof::t[cmixprof::MATCH], pt);
#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    if (!off_ns_[i]) indirect_ns_models_[i].Perceive(bit);
    PROF_ADD(cmixprof::t_ns[i], pt);
  }
  PROF_ADD(cmixprof::t[cmixprof::INDNS], pt);
  for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    if (!off_r_[i]) indirect_r_models_[i].Perceive(bit);
  }
  PROF_ADD(cmixprof::t[cmixprof::INDR], pt);
#endif

  if (byte_model_) byte_model_->Perceive(bit);
  PROF_ADD(cmixprof::t[cmixprof::PPMD_BIT], pt);

  byte_mixer_->Perceive(bit);
  if (base_byte_mixer_) base_byte_mixer_->Perceive(bit);
  if (poe_byte_mixer_) poe_byte_mixer_->Perceive(bit);
  PROF_ADD(cmixprof::t[cmixprof::BYTEMIX], pt);

  for (unsigned int i = 0; i < mixer_0_.size(); ++i) {
    if (!off_mix0_[i]) mixer_0_[i].Perceive(bit);
    PROF_ADD(cmixprof::t_mix0u[i], pt);
  }
  PROF_ADD(cmixprof::t[cmixprof::MIX0_UPD], pt);
  if (mixer_1_res_) {
    mixer_1_[0].PerceiveWithProb(bit, l1_comb_prob_);
    mixer_1_res_->PerceiveWithProb(bit, l1_comb_prob_);
  } else {
    for (auto& mixer: mixer_1_) {
      mixer.Perceive(bit);
    }
  }
  PROF_ADD(cmixprof::t[cmixprof::MIX1], pt);

  if (sse_mode_) sse_.Perceive(bit);
  if (sapm_struct_) sapm_struct_->Perceive(bit);
  if (sapm_digit_) sapm_digit_->Perceive(bit);
  if (sapm_conf_) sapm_conf_->Perceive(bit);
  if (tail_comb_) tail_comb_->Perceive(bit);
  if (title_comb_) title_comb_->Perceive(bit);
  if (geo_comb_) geo_comb_->Perceive(bit);
  if (acache_comb_) acache_comb_->Perceive(bit);
  if (struct_mode_ & 64) wiki_struct_->UpdateDigitModel(bit);
  for (int i = 0; i < 4; ++i) {
    if (apm_used_ & (1 << i)) apms_[i].Perceive(bit);
  }
  PROF_ADD(cmixprof::t[cmixprof::SSE_APM], pt);

  bool byte_update = false;
  if (manager_.bit_context_ >= 128) byte_update = true;

#ifdef CMIX_DEV
  if (cost_file_ || census_) {
    float q = bit ? last_p_ : 1.0f - last_p_;
    if (q < 1e-6f) q = 1e-6f;
    token_cost_ -= std::log2(q);
  }
#endif
  manager_.UpdateContexts(bit);
  PROF_ADD(cmixprof::t[cmixprof::CTX], pt);
  if (byte_update) {
#ifdef CMIX_DEV
    if (census_) {
      int r = census_->rule();
      rule_bits_[r] += token_cost_;
      ++rule_tokens_[r];
      if (rule_file_) fputc(r, rule_file_);
    } else if (rule_file_) {
      fputc(0, rule_file_);
    }
    if (cost_file_) fwrite(&token_cost_, sizeof(float), 1, cost_file_);
    token_cost_ = 0;
#endif
    if (census_) census_->ByteUpdate((unsigned char)manager_.bit_context_);
    unsigned char completed_byte = (unsigned char)manager_.bit_context_;
    if (wiki_struct_) wiki_struct_->ByteUpdate(completed_byte);
    if (tail_model_) tail_model_->ByteUpdate(completed_byte);
#ifdef CMIX_DEV
    // CMIX_SECT_LR=N: at the start of the hdr/lang sections, restart the
    // L0/L1 mixers' learning-rate decay from step N (re-warm)
    if (tail_model_ && sect_lr_ >= 0) {
      int sec = tail_model_->section();
      if (sec != last_sect_) {
        if (sec) {
          for (auto& m : mixer_0_) m.SetSteps(sect_lr_);
          for (auto& m : mixer_1_) m.SetSteps(sect_lr_);
          fprintf(stderr, "\nSECT_LR: section %d -> %d, mixer steps reset to %lld\n", last_sect_, sec, sect_lr_);
        }
        last_sect_ = sec;
      }
    }
#endif
    if (title_model_) title_model_->ByteUpdate(completed_byte);
    if (geo_model_) geo_model_->ByteUpdate(completed_byte);
    if (article_cache_) {
      int tok = byte_to_index_[completed_byte];
      memmove(acache_sep_window_, acache_sep_window_ + 1, sizeof(acache_sep_window_) - 1);
      acache_sep_window_[sizeof(acache_sep_window_) - 1] =
          tok >= 0 ? (unsigned char)tok : 0xFF;
      bool is_art_end =
          memcmp(acache_sep_window_, kArticleSeparator, sizeof(kArticleSeparator)) == 0;
      article_cache_->ByteUpdate(completed_byte, is_art_end);
    }
    if (print_transformer_loss_) AccumulateTransformerLoss();
    PROF_ADD(cmixprof::t[cmixprof::TRANSFORMER], pt);
#if !CMIX_DIB_OFF
    if (!off_bracket_) bracket_model_->ByteUpdate();
    PROF_ADD(cmixprof::t[cmixprof::BRACKET], pt);

    for (unsigned int i = 0; i < direct_models_.size(); ++i) {
      if (!off_direct_[i]) direct_models_[i].ByteUpdate();
    }
    PROF_ADD(cmixprof::t[cmixprof::DIRECT], pt);
#endif
    for (unsigned int i = 0; i < match_models_.size(); ++i) {
      if (!off_match_[i]) match_models_[i].ByteUpdate();
      PROF_ADD(cmixprof::t_match[i], pt);
    }
    PROF_ADD(cmixprof::t[cmixprof::MATCH], pt);
#if !CMIX_DIB_OFF
    for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
      if (!off_ns_[i]) indirect_ns_models_[i].ByteUpdate();
      PROF_ADD(cmixprof::t_ns[i], pt);
    }
    PROF_ADD(cmixprof::t[cmixprof::INDNS], pt);

    for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
      if (!off_r_[i]) indirect_r_models_[i].ByteUpdate();
    }
    PROF_ADD(cmixprof::t[cmixprof::INDR], pt);
#endif

    if (byte_model_) {
      byte_model_->ByteUpdate();
      if (ppmd_probs_writer_) WritePpmdProbs();
      PROF_ADD(cmixprof::t[cmixprof::PPMD_BYTE], pt);

      if (transformer_probs_reader_) {
        LoadTransformerProbs();
      } else if (transformer_) {
        TransformerByteUpdate();
      } else {
        const std::valarray<float>& p = byte_model_->BytePredict();
        for (unsigned int j = 0; j < 256; ++j) {
          byte_mixer_->SetInput(j,p[j]);
        }

        byte_mixer_->ByteUpdate();
      }
      PROF_ADD(cmixprof::t[cmixprof::TRANSFORMER], pt);
    } else {
      // --load-transformer-probs: the ppmd and the transformer are not run;
      // the byte-level distribution comes from the file instead.
#ifndef CMIX_NO_ANALYSIS
      LoadTransformerProbs();
#endif
      PROF_ADD(cmixprof::t[cmixprof::TRANSFORMER], pt);
    }
    if (tfconf_mode_ || (fxcm_tf_ & 4) || (struct_mode_ & 32) || aux_tf_mode_ == 2) {
      UpdateTfConfStats();
    }
    if (fxcm_tf_ & 4) {
      fxcmv1::tf_conf = (fxcm_tf_ & 8) && wiki_struct_
          ? (int)wiki_struct_->StructClass()
          : (int)tf_conf4_;
    }
  }
  byte_mixer_output = byte_mixer_->Predict()[0];
  lstmpr=Discretize(byte_mixer_output);
  lstmex=byte_mixer_->ex;
  PROF_ADD(cmixprof::t[cmixprof::BYTEMIX], pt);
  fxcm_model_->Perceive(bit);
  PROF_ADD(cmixprof::t[cmixprof::FXCM], pt);
  if (byte_update)manager_.bit_context_ = 1;
  for (unsigned int i = 0; i < mixer_0_.size(); ++i) mixer_0_[i].PrefetchHash();
  if (wstat_ && byte_update && transformer_tokens_ == num_input_bytes_) {
    PrintWeightStats();
  }
#ifdef CMIX_PROF
  cmixprof::t_perceive += cmixprof::now() - prof_start;
#endif
}

Predictor::~Predictor() {
#ifdef CMIX_DEV
  if (!ppmd_only_ && !transformer_only_)
    fprintf(stderr, "\nDEVCOST total_bytes %.1f late_bytes %.1f tokens %llu\n",
        cost_all_ / 8, cost_late_ / 8, tokens_seen_);
  if (cost_file_) fclose(cost_file_);
  if (rule_file_) fclose(rule_file_);
  if (census_) {
    double tot = 0;
    for (int r = 0; r < CensusModel::kNumRules; ++r) tot += rule_bits_[r];
    printf("census rule stats (coded bytes / tokens):\n");
    for (int r = 0; r < CensusModel::kNumRules; ++r) {
      if (rule_tokens_[r]) printf("  %-12s %12.1f B %10llu tok\n",
          CensusModel::RuleName(r), rule_bits_[r] / 8, rule_tokens_[r]);
    }
    printf("  total        %12.1f B\n", tot / 8);
  }
#endif
}

void Predictor::SetDictionary(FILE* dictionary) {
  if (census_ && dictionary) census_->Init(dictionary);
  if (tail_model_) tail_model_->Init(dictionary);
  if (title_model_) title_model_->Init(dictionary);
  if (geo_model_) geo_model_->Init(dictionary);
#ifdef CMIX_DEV
  if (prime_enabled_ && !prime_path_.empty() && prime_bytes_ > 0 &&
      (tail_model_ || title_model_)) {
    FILE* f = fopen(prime_path_.c_str(), "rb");
    if (!f) Fail("cannot open %s for priming", prime_path_.c_str());
    std::vector<unsigned char> chunk(1 << 20);
    unsigned long long left = prime_bytes_;
    while (left > 0) {
      size_t want = (size_t)std::min<unsigned long long>(left, chunk.size());
      size_t n = fread(chunk.data(), 1, want, f);
      if (n == 0) Fail("short read priming the tail models");
      for (size_t i = 0; i < n; ++i) {
        if (tail_model_) tail_model_->PrimeByte(chunk[i]);
        if (title_model_) title_model_->PrimeByte(chunk[i]);
      }
      left -= n;
    }
    fclose(f);
    fprintf(stderr, "tail models primed with %llu tokens\n", prime_bytes_);
  }
#endif
}

void Predictor::Pretrain(int bit) {
#if !CMIX_DIB_OFF
  bracket_model_->Predict();
#endif
  fxcm_model_->Predict();
#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    direct_models_[i].Predict();
  }
#endif
  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    match_models_[i].Predict();
  }
#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    indirect_ns_models_[i].Predict();
  }
  for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    indirect_r_models_[i].Predict();
  }
#endif

#if !CMIX_DIB_OFF
  bracket_model_->Perceive(bit);
#endif
  fxcm_model_->Perceive(bit);
#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    direct_models_[i].Perceive(bit);
  }
#endif
  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    match_models_[i].Perceive(bit);
  }
#if !CMIX_DIB_OFF
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    indirect_ns_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    indirect_r_models_[i].Perceive(bit);
  }
#endif

  bool byte_update = false;
  if (manager_.bit_context_ >= 128) byte_update = true;
  manager_.UpdateContexts(bit);
  if (byte_update) {
#if !CMIX_DIB_OFF
    bracket_model_->ByteUpdate();

    for (unsigned int i = 0; i < direct_models_.size(); ++i) {
      direct_models_[i].ByteUpdate();
    }
#endif
    for (unsigned int i = 0; i < match_models_.size(); ++i) {
      match_models_[i].ByteUpdate();
    }
#if !CMIX_DIB_OFF
    for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
      indirect_ns_models_[i].ByteUpdate();
    }
    for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
      indirect_r_models_[i].ByteUpdate();
    }
#endif
    manager_.bit_context_ = 1;
  }
}

