// The replay check: golden data from the Python export, run through the device's detector.
//
// It passes only if every int8 output is byte for byte what TFLite Micro gave in Python, and
// the threshold, residuals and alarms of the golden stream match the Python detector's.
// The same code runs on the ESP32-S3, in QEMU and in the host test.
#pragma once

#include <cstdint>

#include "detector.h"

namespace edgeml {

struct ReplayReport {
  Status status = Status::kOk;
  int vectors = 0;
  int vectors_differing = 0;           // windows whose int8 output differs in any byte
  double vector_residual_error = 0.0;  // worst relative error against Python
  int stream_windows = 0;
  double threshold_error = 0.0;        // relative error against Python
  double stream_residual_error = 0.0;  // worst relative error against Python
  int alarm_mismatches = 0;            // alarms that differ, other than on a near tie
  int near_ties = 0;                   // residuals within the tolerance of the threshold
  int alarms = 0;
  int anomalies = 0;  // windows where the window rule fired

  bool Passed() const;
};

// Relative tolerance for values computed in double on both sides.
constexpr double kDoubleTolerance = 1e-9;

// `yield`, if not nullptr, is called every few dozen samples so other tasks can run.
ReplayReport RunReplay(Detector* detector, void (*yield)());

void PrintReport(const ReplayReport& report);

// Mean microseconds per window (quantise and invoke) over `runs` runs of the first golden
// window. `now_us` is the platform's clock: esp_timer_get_time on the board, std::chrono here.
double MeanInferenceMicros(Detector* detector, int runs, int64_t (*now_us)());

}  // namespace edgeml
