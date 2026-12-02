#include "app.h"

#include <cstdio>

#include "model_data.h"
#include "model_ops.h"
#include "replay.h"
#include "tensorflow/lite/micro/system_setup.h"

namespace edgeml {

namespace {
constexpr int kTimingRuns = 20;
}  // namespace

tflite::MicroInterpreter* StartInterpreter(uint8_t* arena, size_t arena_bytes) {
  static bool started = false;
  if (started) {
    std::printf("edgeml: the interpreter is already started\n");
    return nullptr;
  }
  started = true;
  tflite::InitializeTarget();
  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    std::printf("edgeml: model schema %u, this TFLite Micro reads %d\n",
                static_cast<unsigned>(model->version()), TFLITE_SCHEMA_VERSION);
    return nullptr;
  }
  static ModelOpResolver resolver;
  if (AddModelOps(resolver) != kTfLiteOk) {
    std::printf("edgeml: could not register the model's ops\n");
    return nullptr;
  }
  static tflite::MicroInterpreter interpreter(model, resolver, arena, arena_bytes);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::printf("edgeml: tensors do not fit in the %u-byte arena\n",
                static_cast<unsigned>(arena_bytes));
    return nullptr;
  }
  return &interpreter;
}

bool RunChecks(tflite::MicroInterpreter* interpreter, Detector* detector,
               const Platform& platform) {
  std::printf("edgeml: model %s, window %d x %d, %u bytes, on %s\n", MODEL_VERSION, kWindow,
              kChannels, g_model_len, platform.name);
  std::printf("edgeml: arena %u of %d bytes used\n",
              static_cast<unsigned>(interpreter->arena_used_bytes()), MODEL_ARENA_BYTES);
  const Status attached = detector->Attach(interpreter);
  if (attached != Status::kOk) {
    std::printf("edgeml: %s\n", StatusName(attached));
    std::printf("edgeml: replay FAIL\n");
    return false;
  }
  const ReplayReport report = RunReplay(detector, platform.yield);
  PrintReport(report);
  const double micros = MeanInferenceMicros(detector, kTimingRuns, platform.now_us);
  std::printf("edgeml: %.1f us per window (quantise and invoke), mean of %d, on %s\n", micros,
              kTimingRuns, platform.name);
  return report.Passed();
}

}  // namespace edgeml
