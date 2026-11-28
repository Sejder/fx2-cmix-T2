#ifndef PREDICTOR_H
#define PREDICTOR_H

#include "mixer/sigmoid.h"
#include "mixer/mixer-input.h"
#include "mixer/mixer.h"
#include "mixer/byte-mixer.h"
#include "mixer/sse.h"
#include "mixer/apm.h"
#include "models/model.h"
#include "models/byte-model.h"
#include "context-manager.h"
#if !CMIX_DIB_OFF
#include "models/direct.h"
#include "models/direct-hash.h"
#include "models/indirect.h"
#include "models/bracket.h"
#include "contexts/bracket-context.h"
#include "contexts/indirect-hash.h"
#endif
#include "models/match.h"
#include "models/ppmd.h"
#include "models/fxcmv1.h"
#include "models/census.h"
#include "models/wiki-struct.h"
#include "models/rule-combiner.h"
#include "models/tail-model.h"
#include "models/title-model.h"
#include "models/geo-num.h"
#include "models/article-cache.h"
#include "mixer/lstm.h"
#include "contexts/context-hash.h"
#include "contexts/sparse.h"
#include "contexts/interval.h"
#include "contexts/interval-hash.h"
#include "contexts/bit-context.h"
#include "contexts/combined-context.h"

#include "ds/SmallVector.h"
#include "ds/emhash_set.hpp"

#include "../cpp_infer/src/opt/model_opt.h"

#include <vector>
#include <set>
#include <memory>
#include <optional>
#include <string>
#include <cstdint>
#include <cstdio>

// Prints an error message to stderr and exits with a nonzero status.
[[noreturn]] void Fail(const char* fmt, ...);
#ifdef CMIX_TERSE
// release: messages are replaced by the source line (every byte of the
// binary counts twice in the prize total)
[[noreturn]] void FailLine(int line);
#define Fail(...) FailLine(__LINE__)
#endif

struct PredictorOptions {
  // Run only the ppmd model. Predict() returns the ppmd's bit prediction and
  // no other model is constructed or updated.
  bool ppmd_only = false;
  // Run only the ppmd and the transformer it feeds (requires
  // transformer_weights). Like ppmd_only, no other model is constructed or
  // updated and Predict() returns the ppmd's bit prediction, but the
  // transformer is still stepped on every byte, so its distributions can be
  // dumped with save_transformer_probs and its loss is printed.
  bool transformer_only = false;
  // If nonempty, every probability distribution the ppmd outputs is appended
  // to this file: for each processed byte, the probabilities of the bytes in
  // the lstm's vocabulary (in vocabulary order), rounded to float16.
  std::string save_ppmd_probs;
  // If nonempty, the ppmd and the transformer are not run. The byte-level
  // probability distributions the transformer would have produced are read
  // from this file instead (same format as save_ppmd_probs). Requires
  // transformer_weights to be set: the loaded distributions replace the
  // transformer's output, so running the lstm instead is an error.
  std::string load_transformer_probs;
  // Number of bytes the predictor will process. Used to validate the size of
  // the load_transformer_probs file.
  unsigned long long num_input_bytes = 0;
  // If nonempty, the lstm is replaced by the pretrained transformer whose
  // weights (FX2TFW01 or FX2TFWC1/2 format) are loaded from this path. The
  // transformer is not trained; it is fed the ppmd's distribution (rounded
  // to float16 exactly as --save-ppmd-probs writes it) and the completed
  // byte, and its output distribution goes to the code downstream of the
  // lstm through the same float16 rounding and zero guard the
  // --save-ppmd-probs / --load-transformer-probs file pipeline applies.
  // Requires the enwik9 vocabulary (205 bytes). The transformer's loss is
  // always printed.
  std::string transformer_weights;
  // Testing option (requires transformer_weights): if nonempty, every
  // distribution passed downstream in place of the lstm's output (the
  // transformer's float16-rounded rows, and the ppmd's float16 rows at the
  // article-start tokens the transformer cannot predict) is appended to
  // this file, in the format of save_ppmd_probs.
  std::string save_transformer_probs;
  // Dev-only strictly causal priming of prefix [0..prime_bytes) before CMIX_SKIP.
  std::string prime_path;
  unsigned long long prime_bytes = 0;
};

// Buffered writer converting floats to float16 (IEEE half precision).
class HalfFileWriter {
 public:
  explicit HalfFileWriter(const std::string& path);
  ~HalfFileWriter();
  void Write(const float* values, size_t n);
  // Appends values that are already float16.
  void WriteHalves(const uint16_t* values, size_t n);

 private:
  void Flush();
  std::string path_;
  std::vector<uint16_t> buffer_;
  size_t used_ = 0;
  FILE* file_;
};

// Buffered reader converting float16 back to floats. Checks on construction
// that the file holds exactly the expected number of distributions.
class HalfFileReader {
 public:
  HalfFileReader(const std::string& path,
      unsigned long long num_distributions, unsigned int vocab_size);
  ~HalfFileReader();
  void Read(float* values, size_t n);

 private:
  std::string path_;
  std::vector<uint16_t> buffer_;
  size_t pos_ = 0, available_ = 0;
  FILE* file_;
};

// Experimental models that only dev builds can enable: in release builds the
// pointer is a constant-empty stub, so every "if (ptr) ptr->..." folds away and
// the model code is not linked.
#ifdef CMIX_DEV
template <class T>
using DevPtr = std::unique_ptr<T>;
#else
template <class T>
struct DevPtr {
  constexpr explicit operator bool() const { return false; }
  T* operator->() const { return nullptr; }
  T& operator*() const { return *get(); }
  T* get() const { return nullptr; }
};
#endif

// Experiment knobs: plain members in CMIX_DEV builds (set from the
// environment in ParseDevKnobs and friends); compile-time constants in
// release builds, where nothing can change them, so the code of disabled
// experiments is not linked (code size counts in the archive).
#ifdef CMIX_DEV
#define DEV_KNOB(T, n, v) T n = v
#else
#define DEV_KNOB(T, n, v) static constexpr T n = v
#endif
#ifdef CMIX_COMBO
#define COMBO_OR(c, d) c
#else
#define COMBO_OR(c, d) d
#endif

class Predictor {
 public:
  Predictor(const std::vector<bool>& vocab,
      const PredictorOptions& options = PredictorOptions());
  ~Predictor();
  float Predict();
  void Perceive(int bit);
  void Pretrain(int bit);
  // Dev: gives the census model the dictionary (no-op unless CMIX_CENSUS).
  void SetDictionary(FILE* dictionary);

 private:
  unsigned long long GetNumModels();
  void AddMixer(int layer, const unsigned long long& context,
      float learning_rate);
  void AddAuxiliary();
  void AddPPMD();
  void AddBracket();
  void AddWord();
  void AddDirect();
  void AddMatch();
  void AddDoubleIndirect();
  void AddMixers();
  void WritePpmdProbs();
  void LoadTransformerProbs();
  void AccumulateTransformerLoss();
  void TransformerByteUpdate();
  void UpdateTfConfStats();

#if !CMIX_DIB_OFF
  llvm::SmallVector<Indirect<Nonstationary>, 30-7> indirect_ns_models_; // non-stationary
  llvm::SmallVector<Indirect<RunMap>, 1> indirect_r_models_; // run map
  llvm::SmallVector<Direct, 1> direct_models_;
  std::optional<Bracket> bracket_model_;
#endif
  llvm::SmallVector<Match, 10> match_models_;
  size_t auxiliary_size_ = 2; // 0 -> fxcm, 1 -> byte_mixer
  SSE sse_;
  std::vector<Apm> apms_;
  DEV_KNOB(unsigned int, apm_mode_, 0);
  unsigned int apm_used_ = 0;
  DEV_KNOB(unsigned int, tf_mix_, 0);
  DEV_KNOB(unsigned int, l1_mix_, 0);
  unsigned long long tf_ctx_ = 0, tf_ctx2_ = 0;
  DEV_KNOB(float, apm_w_, 0.5f);
 public:
 private:
  // dev experiment knobs
  // (COMBO_OR: the CMIX_COMBO compile-time default of the mixer combo)
  DEV_KNOB(int, sse_mode_, COMBO_OR(0, 1));
  DEV_KNOB(int, tf_in_, COMBO_OR(8, 0));
  DEV_KNOB(int, init_mode_, 0);
  DEV_KNOB(int, ctx_decay_, 0);
  DEV_KNOB(float, init_w_, 0);
  DEV_KNOB(float, init_w1_, 0);
  DEV_KNOB(float, lr0_mul_, 1);
#ifdef CMIX_DEV
  long long sect_lr_ = -1;  // CMIX_SECT_LR
  int last_sect_ = 0;
#endif
  DEV_KNOB(float, lr1_mul_, COMBO_OR(0.3f, 1));
  DEV_KNOB(float, ctx_decay_scale_, 1);
  DEV_KNOB(float, lin_k_, 4);
  DEV_KNOB(float, bias_v_, 0.25f);
  unsigned int tf_in_index_ = 0;
  float last_p_ = 0.5f;
  double cost_all_ = 0, cost_late_ = 0;
  unsigned long long tokens_seen_ = 0;
  llvm::SmallVector<MixerInput,2> layers_;
  llvm::SmallVector<Mixer, 23> mixer_0_;
  llvm::SmallVector<Mixer, 1> mixer_1_;
  std::vector<unsigned int> auxiliary_;
  ContextManager manager_;
  Sigmoid sigmoid_;
  std::optional<PPMD::PPMD> byte_model_;
  std::optional<ByteMixer> byte_mixer_;
  std::optional<ByteMixer> base_byte_mixer_;
  std::vector<float> base_probs_scratch_;
  std::optional<ByteMixer> poe_byte_mixer_;  // poe_moe mixture
  std::vector<float> poe_probs_scratch_;
  float poe_w_[8][3] = {};
  float poe_prev_p_exp_[3][205] = {};
  int poe_prev_b_ = 0;
  bool poe_has_prev_ = false;
  std::vector<bool> vocab_;
  std::optional<FXCM> fxcm_model_;
#ifdef CMIX_NO_ANALYSIS
  // release: the analysis modes and probability dumps do not exist
  static constexpr bool ppmd_only_ = false, transformer_only_ = false;
#else
  bool ppmd_only_ = false;
  bool transformer_only_ = false;
#endif
  unsigned int vocab_size_ = 0;
  std::vector<int> vocab_bytes_;  // byte values in the vocabulary, ascending
  std::vector<float> probs_scratch_;
  // speed2: SetInput(x * fxcmv1::conversion_factor) for the 12-bit fxcm ints
  float fxcm_logit_tab_[4096];
#ifdef CMIX_NO_ANALYSIS
  static constexpr HalfFileWriter* ppmd_probs_writer_ = nullptr;
  static constexpr HalfFileWriter* transformer_probs_writer_ = nullptr;
  static constexpr HalfFileReader* transformer_probs_reader_ = nullptr;
#else
  std::unique_ptr<HalfFileWriter> ppmd_probs_writer_;
  std::unique_ptr<HalfFileWriter> transformer_probs_writer_;
  std::unique_ptr<HalfFileReader> transformer_probs_reader_;
#endif
  bool print_transformer_loss_ = false;
  unsigned long long num_input_bytes_ = 0;
  double transformer_loss_sum_ = 0;
  unsigned long long transformer_tokens_ = 0;

  // Pretrained transformer replacing the lstm (see
  // PredictorOptions::transformer_weights).
  std::unique_ptr<fx2::opt::TransformerOpt> transformer_;
  int byte_to_index_[256];
  std::vector<uint16_t> half_scratch_;   // float16-rounded distributions
  std::vector<float> transformer_probs_; // the transformer's output row
  // Vocabulary indices of the last 15 processed bytes; an article ends
  // exactly where this window matches the encoded article separator.
  unsigned char separator_window_[15];
  // Tokens of the current article piece processed so far. Articles are cut
  // into pieces of at most kMaxArticleTokens tokens, exactly like the
  // training data loader's split_article_lengths; each piece is a fresh
  // transformer context.
  unsigned long long article_tokens_ = 0;

  // Dev knobs (CMIX_DEV builds; see ParseDevKnobs in predictor.cpp).
  // off_*: a disabled model is not run, and its mixer input is held at 0
  // (stretched), i.e. p = 0.5, so it contributes nothing.
  void ParseDevKnobs();
  void AccumulateWeightStats();
  void PrintWeightStats();
#ifdef CMIX_DEV
  bool off_bracket_ = false;
  std::vector<char> off_direct_, off_match_, off_ns_, off_r_, off_mix0_;
  bool off_ppmd_input_ = false;
#else
  // release: nothing is disabled except the CMIX_COMBO layer-0 mixers
  struct NoneOff {
    constexpr char operator[](size_t) const { return 0; }
  };
  struct ComboMix0Off {
    constexpr char operator[](size_t i) const {
#ifdef CMIX_COMBO
      return i == 0 || i == 1 || i == 13 || i == 16 || i == 19 || i == 20;
#else
      return 0;
#endif
    }
  };
  static constexpr bool off_bracket_ = false, off_ppmd_input_ = false;
  static constexpr NoneOff off_direct_{}, off_match_{}, off_ns_{}, off_r_{};
  static constexpr ComboMix0Off off_mix0_{};
#endif
  // Number of fxcm outputs fed to the cmix mixers: the LAST fxcm_used_ ones
  // (the tail holds fxcm's own mixer and APM outputs). 0 = all.
  DEV_KNOB(unsigned int, fxcm_used_, 0);
  unsigned int fxcm_first_ = 0;
#ifdef CMIX_DEV
  bool wstat_ = false;
#else
  static constexpr bool wstat_ = false;
#endif
  unsigned long long wstat_n_ = 0, wstat_bits_ = 0;
  std::vector<double> wstat_acc_;
  // Census-math model (CMIX_DEV + CMIX_CENSUS=1 only; see models/census.h).
  std::unique_ptr<CensusModel> census_;
  unsigned long long census_ctx_ = 0;
  DEV_KNOB(float, census_eps_, 0.002f);
  // Dev cost dump (CMIX_COSTDUMP=prefix): per-token coded bits and rule id.
  FILE* cost_file_ = nullptr;
  FILE* rule_file_ = nullptr;
  float token_cost_ = 0;
  unsigned char token_rule_ = 0;
  double rule_bits_[32] = {};
  unsigned long long rule_tokens_[32] = {};
  // dev experiment knobs (all default to 0 / base = bit-identical to HEAD)
  DEV_KNOB(unsigned int, fxcm_fix_, 0);
  DEV_KNOB(unsigned int, l1_skip_, 1);
  DEV_KNOB(unsigned int, fxcm_tf_, 0);
  DEV_KNOB(unsigned int, tfconf_mode_, 0);
  DEV_KNOB(float, tfconf_lr_, 0.002f);
  DEV_KNOB(float, l1_res_lr_, 0.0003f);
  DEV_KNOB(unsigned int, struct_mode_, 0);
  DEV_KNOB(float, struct_lr_, 0.003f);
  DEV_KNOB(float, sapm_rate_, 0.015f);
  DEV_KNOB(float, sapm_mlr_, 0.003f);

  // Byte-level transformer confidence stats (updated once per byte, no libm)
  unsigned int tf_top1_q_ = 0;
  unsigned int tf_ent_q_ = 0;
  unsigned int tf_conf4_ = 0;
  unsigned long long tfconf_ctx1_ = 0;
  unsigned long long tfconf_ctx2_ = 0;
  unsigned long long tfconf_ctx3_ = 0;
  unsigned long long tfconf_ctx4_ = 0;
  unsigned long long l1_res_ctx_ = 0;
  DevPtr<Mixer> mixer_1_res_;
  float l1_comb_prob_ = 0.5f;

  // Structural state & targeted logit-blended APMs
  DevPtr<WikiStruct> wiki_struct_;
  unsigned long long struct_ctx1_ = 0;
  unsigned long long struct_ctx2_ = 0;
  unsigned long long struct_dctx_ = 0;
  DevPtr<LogitApm> sapm_struct_;
  DevPtr<LogitApm> sapm_digit_;
  DevPtr<LogitApm> sapm_conf_;

  // Phase 2 & 3 domain / cross-section / intra-article models (0 = off)
  DEV_KNOB(unsigned int, hdr_mode_, COMBO_OR(7, 0));  // header-tail model
  DEV_KNOB(unsigned int, lang_mode_, COMBO_OR(CMIX_LANG_DEFAULT, 0));  // lang-tail model (= CMIX_LANG=3)
  DEV_KNOB(unsigned int, title_mode_, 0);
  DEV_KNOB(unsigned int, geo_mode_, 0);
  DEV_KNOB(unsigned int, acache_mode_, 0);
  DEV_KNOB(unsigned int, aux_tf_mode_, 0);
  DEV_KNOB(int, prime_enabled_, 0);
  std::string prime_path_;
  unsigned long long prime_bytes_ = 0;
  std::unique_ptr<TailModel> tail_model_;
  std::unique_ptr<RuleCombiner> tail_comb_;
  DevPtr<TitleModel> title_model_;
  DevPtr<RuleCombiner> title_comb_;
  DevPtr<GeoNumModel> geo_model_;
  DevPtr<RuleCombiner> geo_comb_;
  DevPtr<ArticleCache> article_cache_;
  DevPtr<RuleCombiner> acache_comb_;
  unsigned char acache_sep_window_[15];
};

#endif

