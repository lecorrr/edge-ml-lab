// Boot-time setup and checks shared by the board, QEMU and the host test.
#pragma once

#include <cstddef>
#include <cstdint>

#include "detector.h"

namespace edgeml {

// Checks the model's schema, registers its ops and allocates its tensors in `arena`.
// Call once; on failure prints why and returns nullptr.
tflite::MicroInterpreter* StartInterpreter(uint8_t* arena, size_t arena_bytes);

struct Platform {
  const char* name;     // printed with every result: "esp32s3", "host", ...
  int64_t (*now_us)();  // a microsecond clock
  void (*yield)();      // lets other tasks run during long checks; may be nullptr
};

// Attaches `detector`, runs the replay check and times inference; true if the replay passed.
bool RunChecks(tflite::MicroInterpreter* interpreter, Detector* detector, const Platform& platform);

}  // namespace edgeml
