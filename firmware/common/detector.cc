#include "detector.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace edgeml {

namespace {

// Row `row` of a row-major buffer of kChannels-wide samples.
float* RowStart(float* rows, int row) {
  return rows + static_cast<std::ptrdiff_t>(row) * kChannels;
}

// preprocess.py: scikit-learn treats a scale below 10 double epsilons as zero variance.
constexpr double kZeroVariance = 10 * 2.220446049250313e-16;

bool HasShape(const TfLiteTensor* tensor) {
  return tensor != nullptr && tensor->type == kTfLiteInt8 && tensor->dims->size == 3 &&
         tensor->dims->data[0] == 1 && tensor->dims->data[1] == kWindow &&
         tensor->dims->data[2] == kChannels;
}

bool HasQuant(const TfLiteTensor* tensor, QuantParams expected) {
  return tensor->params.scale == expected.scale && tensor->params.zero_point == expected.zero_point;
}

}  // namespace

int8_t Quantize(float value, QuantParams params) {
  const double scaled = static_cast<double>(value) / static_cast<double>(params.scale);
  double rounded = std::floor(std::fabs(scaled) + 0.5);
  if (scaled < 0) {
    rounded = -rounded;
  }
  const double shifted = rounded + params.zero_point;
  return static_cast<int8_t>(std::min(127.0, std::max(-128.0, shifted)));
}

float Dequantize(int8_t value, QuantParams params) {
  return static_cast<float>(value - params.zero_point) * params.scale;
}

double Quantile(double* values, int count, double q) {
  std::sort(values, values + count);
  // numpy's "linear" method: position (n - 1) * q, then its two-sided lerp.
  const double position = static_cast<double>(count - 1) * q;
  const int below = static_cast<int>(std::floor(position));
  const int above = std::min(below + 1, count - 1);
  const double t = position - below;
  const double low = values[below];
  const double high = values[above];
  const double difference = high - low;
  return t >= 0.5 ? high - difference * (1.0 - t) : low + difference * t;
}

void Standardizer::Fit(const float* rows, int row_count) {
  for (int c = 0; c < kChannels; ++c) {
    double sum = 0.0;
    for (int r = 0; r < row_count; ++r) {
      sum += static_cast<double>(rows[r * kChannels + c]);
    }
    const double mean = sum / row_count;
    double squares = 0.0;
    for (int r = 0; r < row_count; ++r) {
      const double deviation = static_cast<double>(rows[r * kChannels + c]) - mean;
      squares += deviation * deviation;
    }
    const double std_dev = std::sqrt(squares / row_count);
    mean_[c] = static_cast<float>(mean);
    scale_[c] = static_cast<float>(std_dev < kZeroVariance ? 1.0 : std_dev);
  }
}

void Standardizer::Apply(const float* sample, float* out) const {
  for (int c = 0; c < kChannels; ++c) {
    out[c] = (sample[c] - mean_[c]) / scale_[c];
  }
}

const char* StatusName(Status status) {
  switch (status) {
    case Status::kOk:
      return "ok";
    case Status::kModelMismatch:
      return "model does not match model_config.h";
    case Status::kInvokeFailed:
      return "inference failed";
  }
  return "unknown";
}

Status Detector::Attach(tflite::MicroInterpreter* interpreter) {
  interpreter_ = interpreter;
  if (interpreter == nullptr) {
    return Status::kModelMismatch;
  }
  const TfLiteTensor* input = interpreter->input(0);
  const TfLiteTensor* output = interpreter->output(0);
  if (!HasShape(input) || !HasShape(output) || !HasQuant(input, kInputQuant) ||
      !HasQuant(output, kOutputQuant)) {
    return Status::kModelMismatch;
  }
  Reset();
  return Status::kOk;
}

void Detector::Reset() {
  calibration_seen_ = 0;
  scored_seen_ = 0;
  window_rule_.Reset();
  calibrated_ = false;
  threshold_ = 0.0;
}

Status Detector::Reconstruct(const float* window, const int8_t** output) {
  int8_t* input = interpreter_->input(0)->data.int8;
  for (int i = 0; i < kWindowValues; ++i) {
    input[i] = Quantize(window[i], kInputQuant);
  }
  if (interpreter_->Invoke() != kTfLiteOk) {
    return Status::kInvokeFailed;
  }
  *output = interpreter_->output(0)->data.int8;
  return Status::kOk;
}

Status Detector::Residual(const float* window, double* residual) {
  const int8_t* output = nullptr;
  const Status status = Reconstruct(window, &output);
  if (status != Status::kOk) {
    return status;
  }
  // scoring.residuals: mean over time of |x - x_hat| per channel, then the sum over channels.
  double total = 0.0;
  for (int c = 0; c < kChannels; ++c) {
    double sum = 0.0;
    for (int t = 0; t < kWindow; ++t) {
      const int i = t * kChannels + c;
      const double reconstructed = static_cast<double>(Dequantize(output[i], kOutputQuant));
      sum += std::fabs(static_cast<double>(window[i]) - reconstructed);
    }
    total += sum / kWindow;
  }
  *residual = total;
  return Status::kOk;
}

Status Detector::Calibrate() {
  standardizer_.Fit(calibration_, kCalibrationRows);
  for (int r = 0; r < kCalibrationRows; ++r) {
    standardizer_.Apply(RowStart(calibration_, r), RowStart(calibration_, r));
  }
  for (int w = 0; w < kCalibrationWindows; ++w) {
    const Status status = Residual(RowStart(calibration_, w), &calibration_residuals_[w]);
    if (status != Status::kOk) {
      return status;
    }
  }
  // scoring.upper_control_limit: the 0.999 quantile of the calibration residuals, times 4/3.
  threshold_ =
      Quantile(calibration_residuals_, kCalibrationWindows, MODEL_UCL_QUANTILE) * MODEL_UCL_FACTOR;
  calibrated_ = true;
  return Status::kOk;
}

Status Detector::Push(const float* sample, Step* step) {
  *step = Step{};
  if (!calibrated_) {
    std::memcpy(RowStart(calibration_, calibration_seen_), sample, sizeof(float) * kChannels);
    ++calibration_seen_;
    return calibration_seen_ == kCalibrationRows ? Calibrate() : Status::kOk;
  }
  // Slide the window by one sample: drop the oldest row, standardise the new one into the last.
  std::memmove(recent_, recent_ + kChannels, sizeof(float) * (kWindowValues - kChannels));
  standardizer_.Apply(sample, recent_ + kWindowValues - kChannels);
  scored_seen_ = std::min(scored_seen_ + 1, kWindow);
  if (scored_seen_ < kWindow) {
    return Status::kOk;  // windows use scored samples only, as evaluate.score_stream does
  }
  const Status status = Residual(recent_, &step->residual);
  if (status != Status::kOk) {
    return status;
  }
  step->scored = true;
  step->alarm = step->residual > threshold_;
  step->anomaly = window_rule_.Push(step->alarm);
  return Status::kOk;
}

}  // namespace edgeml
