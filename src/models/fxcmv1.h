//#ifndef FXCM_H
//#define FXCM_H

#include "model.h"
#include <vector>
#include <memory>

namespace fxcmv1 {
  class Predictor{

public:
  Predictor();
  int p() ;
  void update();
};
  extern int shrink_models;
  extern int tf_mode_flags;
  extern int tf_conf;
  // speed2: float(x) of every AddPrediction(x) (-1e30f = never written). The
  // original float input is model_predictions_x[j] * conversion_factor; a
  // float array (not int) so its stores cannot alias prediction_index.
  extern float model_predictions_x[];
  extern float conversion_factor;
}

class FXCM : public Model {
 public:
  FXCM();
  const std::valarray<float>& Predict() const;
  unsigned int NumOutputs();
  void Perceive(int bit);
  void ByteUpdate() {};

 private:
  std::unique_ptr<fxcmv1::Predictor> predictor_;
};

//#endif
