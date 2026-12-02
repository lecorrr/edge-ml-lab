// Boot-time setup and checks shared by the board, QEMU and the host test.
#pragma once

#include <cstddef>
#include <cstdint>

#include "detector.h"

namespace edgeml {

// Checks the model's schema, registers its ops (model_ops.h) and allocates its tensors in
// `arena`. Call once. Prints what failed and returns nullptr on failure.
tflite::MicroInterpreter* StartInterpreter(uint8_t* arena, size_t arena_bytes);

// What the checks need from the platform they run on.
struct Platform {
  const char* name;     // printed with every result: "esp32s3", "host", ...
  int64_t (*now_us)();  // a microsecond clock
  void (*yield)();      // lets other tasks run during long checks; may be nullptr
};

// Prints the model's facts, attaches `detector`, runs the replay check and times inference.
// Returns true if the replay passed.
bool RunChecks(tflite::MicroInterpreter* interpreter, Detector* detector, const Platform& platform);

}  // namespace edgeml
