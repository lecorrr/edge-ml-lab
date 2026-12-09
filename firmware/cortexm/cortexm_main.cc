// Cortex-M entry point: the boot checks, printed through semihosting in QEMU or ITM on a board.
#include <cstdint>
#include <cstdio>

#include "app.h"

namespace {

alignas(16) uint8_t g_arena[MODEL_ARENA_BYTES];
edgeml::Detector g_detector;

#if defined(EDGEML_QEMU)
// Under `qemu -icount shift=0` the emulator's clock moves one nanosecond per instruction, and
// SysTick counts that clock. A loop of known length tells how many instructions one tick is, so
// a "microsecond" here is a thousand instructions: a deterministic count of the work, not the
// time a real core takes.
volatile uint32_t& SysTickControl() { return *reinterpret_cast<volatile uint32_t*>(0xE000E010u); }
volatile uint32_t& SysTickReload() { return *reinterpret_cast<volatile uint32_t*>(0xE000E014u); }
volatile uint32_t& SysTickValue() { return *reinterpret_cast<volatile uint32_t*>(0xE000E018u); }
constexpr uint32_t kSysTickMask = 0x00FFFFFFu;  // a 24-bit down-counter

uint64_t g_ticks = 0;
uint32_t g_last_value = 0;
double g_instructions_per_tick = 0.0;

// Ticks since the last call. Calls must come less than one wrap apart (2^24 ticks).
uint32_t TicksSinceLastCall() {
  const uint32_t value = SysTickValue();
  const uint32_t elapsed = (g_last_value - value) & kSysTickMask;
  g_last_value = value;
  return elapsed;
}

void StartClock() {
  SysTickReload() = kSysTickMask;
  SysTickValue() = 0;
  SysTickControl() = 0x5u;  // processor clock, no interrupt, enabled
  constexpr uint32_t kIterations = 1000000;  // two instructions each: subs, bne
  uint32_t count = kIterations;
  TicksSinceLastCall();
  __asm__ volatile("1: subs %0, %0, #1\n bne 1b" : "+r"(count) : : "cc");
  g_instructions_per_tick = 2.0 * kIterations / TicksSinceLastCall();
}

int64_t NowMicros() {
  g_ticks += TicksSinceLastCall();
  return static_cast<int64_t>(static_cast<double>(g_ticks) * g_instructions_per_tick / 1000.0);
}
#else
// A board needs its vendor's clock set-up before a timer means anything; this image does none.
void StartClock() {}
int64_t NowMicros() { return 0; }
#endif

}  // namespace

int main() {
  StartClock();
  const edgeml::Platform platform = {EDGEML_PLATFORM, NowMicros, nullptr};
  tflite::MicroInterpreter* interpreter = edgeml::StartInterpreter(g_arena, sizeof(g_arena));
  const bool passed =
      interpreter != nullptr && edgeml::RunChecks(interpreter, &g_detector, platform);
  std::printf("edgeml: boot checks %s\n", passed ? "passed" : "failed");
  return passed ? 0 : 1;
}
