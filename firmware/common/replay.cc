#include "replay.h"

#include <cmath>
#include <cstdio>

#include "golden_stream.h"
#include "golden_vectors.h"

namespace edgeml {

namespace {

double RelativeError(double actual, double expected) {
  const double scale = std::fmax(std::fabs(expected), 1e-12);
  return std::fabs(actual - expected) / scale;
}

void CheckVectors(Detector* detector, ReplayReport* report) {
  for (int v = 0; v < GOLDEN_COUNT; ++v) {
    const int8_t* output = nullptr;
    report->status = detector->Reconstruct(kGoldenInput[v], &output);
    if (report->status != Status::kOk) {
      return;
    }
    for (int i = 0; i < kWindowValues; ++i) {
      if (output[i] != kGoldenOutput[v][i]) {
        ++report->vectors_differing;
        break;
      }
    }
    double residual = 0.0;
    report->status = detector->Residual(kGoldenInput[v], &residual);
    if (report->status != Status::kOk) {
      return;
    }
    report->vector_residual_error =
        std::fmax(report->vector_residual_error, RelativeError(residual, kGoldenResidual[v]));
    ++report->vectors;
  }
}

constexpr int kRowsPerYield = 32;

void CheckStream(Detector* detector, void (*yield)(), ReplayReport* report) {
  detector->Reset();
  for (int row = 0; row < STREAM_ROWS; ++row) {
    if (yield != nullptr && row % kRowsPerYield == 0) {
      yield();
    }
    Step step;
    report->status = detector->Push(kStreamRows[row], &step);
    if (report->status != Status::kOk) {
      return;
    }
    if (!step.scored) {
      continue;
    }
    const int w = report->stream_windows++;
    if (w >= STREAM_SCORED_WINDOWS) {
      report->status = Status::kModelMismatch;  // more windows than Python scored
      return;
    }
    report->stream_residual_error =
        std::fmax(report->stream_residual_error, RelativeError(step.residual, kStreamResiduals[w]));
    const bool near_tie = RelativeError(kStreamResiduals[w], kStreamThreshold) < kDoubleTolerance;
    if (near_tie) {
      ++report->near_ties;
    } else if (step.alarm != (kStreamAlarms[w] != 0)) {
      ++report->alarm_mismatches;
    }
    report->alarms += step.alarm ? 1 : 0;
    report->anomalies += step.anomaly ? 1 : 0;
  }
  report->threshold_error = RelativeError(detector->threshold(), kStreamThreshold);
}

}  // namespace

bool ReplayReport::Passed() const {
  return status == Status::kOk && vectors == GOLDEN_COUNT && vectors_differing == 0 &&
         vector_residual_error <= kDoubleTolerance && stream_windows == STREAM_SCORED_WINDOWS &&
         threshold_error <= kDoubleTolerance && stream_residual_error <= kDoubleTolerance &&
         alarm_mismatches == 0;
}

ReplayReport RunReplay(Detector* detector, void (*yield)()) {
  ReplayReport report;
  CheckVectors(detector, &report);
  if (report.status == Status::kOk) {
    CheckStream(detector, yield, &report);
  }
  return report;
}

void PrintReport(const ReplayReport& report) {
  std::printf("replay: golden vectors %d/%d, %d with differing int8 output, residual error %.3g\n",
              report.vectors, GOLDEN_COUNT, report.vectors_differing, report.vector_residual_error);
  std::printf(
      "replay: golden stream %d/%d windows, threshold error %.3g, residual error %.3g, "
      "%d alarm mismatches, %d near ties, %d alarms, %d window-rule anomalies\n",
      report.stream_windows, STREAM_SCORED_WINDOWS, report.threshold_error,
      report.stream_residual_error, report.alarm_mismatches, report.near_ties, report.alarms,
      report.anomalies);
  if (report.status != Status::kOk) {
    std::printf("replay: stopped: %s\n", StatusName(report.status));
  }
  std::printf("edgeml: replay %s\n", report.Passed() ? "PASS" : "FAIL");
}

double MeanInferenceMicros(Detector* detector, int runs, int64_t (*now_us)()) {
  const int8_t* output = nullptr;
  const int64_t start = now_us();
  for (int i = 0; i < runs; ++i) {
    if (detector->Reconstruct(kGoldenInput[0], &output) != Status::kOk) {
      return -1.0;
    }
  }
  return static_cast<double>(now_us() - start) / runs;
}

}  // namespace edgeml
