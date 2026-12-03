// Streaming anomaly detector: standardise, window, quantise, run the model, score.
// Each step mirrors the Python package, down to where numpy computes in double; the replay
// check (replay.h) compares the two on golden data. Portable: no ESP-IDF headers.
#pragma once

#include <cstdint>

#include "model_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"

namespace edgeml {

constexpr int kWindow = MODEL_WINDOW;
constexpr int kChannels = MODEL_CHANNELS;
constexpr int kWindowValues = kWindow * kChannels;
constexpr int kCalibrationRows = MODEL_CALIBRATION_ROWS;
constexpr int kCalibrationWindows = kCalibrationRows - kWindow + 1;

struct QuantParams {
  float scale;
  int32_t zero_point;
};

constexpr QuantParams kInputQuant = {MODEL_INPUT_SCALE, MODEL_INPUT_ZERO_POINT};
constexpr QuantParams kOutputQuant = {MODEL_OUTPUT_SCALE, MODEL_OUTPUT_ZERO_POINT};

// As contracts.quantize: divide in double, round half away from zero, saturate.
int8_t Quantize(float value, QuantParams params);

// As contracts.dequantize.
float Dequantize(int8_t value, QuantParams params);

// numpy.quantile(values, q) with its default "linear" method. Sorts `values` in place.
double Quantile(double* values, int count, double q);

// As preprocess.Standardizer: per-channel population statistics, computed in double and kept
// as float.
class Standardizer {
 public:
  // `rows` holds row_count samples of kChannels values, row after row.
  void Fit(const float* rows, int row_count);
  // Standardises one sample; `out` may be the same array as `sample`.
  void Apply(const float* sample, float* out) const;

 private:
  float mean_[kChannels] = {};
  float scale_[kChannels] = {};
};

// scoring.window_rule as a stream: true once kWindow - 1 windows in a row alarm, which is
// about kWindow samples after the row the verdict is about.
class WindowRule {
 public:
  bool Push(bool alarm) {
    run_ = alarm ? (run_ < kWindow ? run_ + 1 : run_) : 0;
    return run_ >= kWindow - 1;
  }
  void Reset() { run_ = 0; }

 private:
  int run_ = 0;  // consecutive alarming windows, capped at kWindow
};

enum class Status { kOk, kModelMismatch, kInvokeFailed };

const char* StatusName(Status status);

struct Step {
  bool scored = false;    // a full window of scored samples was evaluated
  double residual = 0.0;  // that window's residual
  bool alarm = false;     // residual above the threshold
  bool anomaly = false;   // kWindow - 1 alarming windows in a row: SKAB's window rule
};

// The first kCalibrationRows samples fit the standardiser and the alarm threshold, as a
// device calibrates on site; after that every sample completes one scored window.
// About 17 KB with the default model: keep it in static storage, not on a task's stack.
class Detector {
 public:
  // `interpreter` must have allocated its tensors; the detector uses it, does not own it.
  Status Attach(tflite::MicroInterpreter* interpreter);

  // Forgets every sample; the next kCalibrationRows samples calibrate again.
  void Reset();

  // `sample` holds kChannels raw values.
  Status Push(const float* sample, Step* step);

  // As scoring.residuals, for one standardised window of kWindowValues values.
  Status Residual(const float* window, double* residual);

  // The model's int8 output for one standardised window.
  Status Reconstruct(const float* window, const int8_t** output);

  bool calibrated() const { return calibrated_; }
  double threshold() const { return threshold_; }

 private:
  Status Calibrate();

  tflite::MicroInterpreter* interpreter_ = nullptr;
  Standardizer standardizer_;
  float calibration_[kCalibrationRows * kChannels] = {};  // raw, then standardised in place
  double calibration_residuals_[kCalibrationWindows] = {};
  float recent_[kWindowValues] = {};  // the last kWindow standardised samples, oldest first
  int calibration_seen_ = 0;
  int scored_seen_ = 0;  // stops counting at kWindow: only "is the window full" matters
  WindowRule window_rule_;
  bool calibrated_ = false;
  double threshold_ = 0.0;
};

}  // namespace edgeml
