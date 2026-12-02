// ESP32-S3 entry point: boot checks now; live sensing when the board and its sensor arrive.
#include <cstdint>
#include <cstdio>

#include "app.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

namespace {

alignas(16) uint8_t g_arena[MODEL_ARENA_BYTES];
edgeml::Detector g_detector;  // about 17 KB: static storage, not the main task's stack

int64_t NowMicros() { return esp_timer_get_time(); }

void Yield() { vTaskDelay(1); }

#if defined(CONFIG_EDGEML_QEMU)
constexpr const char* kPlatform = "qemu (emulated: timings are not measurements)";
#elif defined(CONFIG_NN_ANSI_C)
constexpr const char* kPlatform = "esp32s3, esp-nn ANSI C kernels";
#else
constexpr const char* kPlatform = "esp32s3, esp-nn optimised kernels";
#endif

}  // namespace

extern "C" void app_main(void) {
  const edgeml::Platform platform = {kPlatform, NowMicros, Yield};
  tflite::MicroInterpreter* interpreter = edgeml::StartInterpreter(g_arena, sizeof(g_arena));
  const bool passed =
      interpreter != nullptr && edgeml::RunChecks(interpreter, &g_detector, platform);
  std::printf("edgeml: boot checks %s\n", passed ? "passed" : "failed");
#if defined(CONFIG_EDGEML_QEMU)
  std::fflush(stdout);
  esp_restart();  // ends an emulator started with -no-reboot
#endif
  while (true) {
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}
