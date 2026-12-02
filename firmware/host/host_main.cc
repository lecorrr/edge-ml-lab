// The replay check on this computer: the board's code path with the host's clock.
#include <chrono>
#include <cstdint>

#include "app.h"

namespace {

alignas(16) uint8_t g_arena[MODEL_ARENA_BYTES];
edgeml::Detector g_detector;

int64_t NowMicros() {
  const auto since_start = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(since_start).count();
}

}  // namespace

int main() {
  tflite::MicroInterpreter* interpreter = edgeml::StartInterpreter(g_arena, sizeof(g_arena));
  if (interpreter == nullptr) {
    return 1;
  }
  const edgeml::Platform platform = {"host", NowMicros, nullptr};
  return edgeml::RunChecks(interpreter, &g_detector, platform) ? 0 : 1;
}
