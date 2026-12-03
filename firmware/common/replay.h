// The replay check: the export's golden data through the device's detector. It passes only if
// every int8 output matches Python byte for byte and the golden stream's threshold, residuals
// and alarms match. Runs on the board, in QEMU and on the host.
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

// `yield`, if not nullptr, lets other tasks run every few dozen samples.
ReplayReport RunReplay(Detector* detector, void (*yield)());

void PrintReport(const ReplayReport& report);

// Mean microseconds to quantise and invoke the first golden window, over `runs` runs.
double MeanInferenceMicros(Detector* detector, int runs, int64_t (*now_us)());

}  // namespace edgeml
