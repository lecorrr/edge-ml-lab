// Cortex-M start-up shared by every image: the vector table, then FPU, .data, .bss, C++ static
// constructors, main and exit. No vendor code: the same file serves STM32, nRF and QEMU's MPS2.
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

extern uint32_t __stack_top;
extern uint32_t __data_start, __data_end, __data_load;
extern uint32_t __bss_start, __bss_end;
extern void (*__preinit_array_start[])(void);
extern void (*__preinit_array_end[])(void);
extern void (*__init_array_start[])(void);
extern void (*__init_array_end[])(void);

int main(void);
void Reset_Handler(void);
void Fault_Handler(void);
void StartC(void) __attribute__((used, noreturn));

// The console's set-up: semihosting in QEMU, nothing for the ITM on a board.
__attribute__((weak)) void edgeml_console_init(void) {}

// What crti.o and crtbegin.o would bring, left out with them by -nostartfiles: StartC runs the
// constructors itself, and C++ registers static destructors under __dso_handle.
void* __dso_handle = 0;
void _init(void) {}
void _fini(void) {}

// A fault ends the run: in QEMU _exit reaches the host through semihosting, on a board the
// library's _exit stops the core where a debugger can see it.
void Fault_Handler(void) { _exit(3); }

// Exceptions 1-15 of the Armv7-M and Armv8-M Mainline profiles; interrupts are not used.
__attribute__((section(".vectors"), used)) void (*const g_vectors[16])(void) = {
    (void (*)(void))(&__stack_top),
    Reset_Handler,
    Fault_Handler,  // NMI
    Fault_Handler,  // HardFault
    Fault_Handler,  // MemManage
    Fault_Handler,  // BusFault
    Fault_Handler,  // UsageFault
    Fault_Handler,  // SecureFault (Armv8-M), reserved on Armv7-M
    0,
    0,
    0,
    Fault_Handler,  // SVCall
    Fault_Handler,  // DebugMonitor
    0,
    Fault_Handler,  // PendSV
    Fault_Handler,  // SysTick
};

void StartC(void) {
  uint32_t* to = &__data_start;
  for (const uint32_t* from = &__data_load; to < &__data_end;) {
    *to++ = *from++;
  }
  for (uint32_t* p = &__bss_start; p < &__bss_end;) {
    *p++ = 0;
  }
  for (void (**f)(void) = __preinit_array_start; f < __preinit_array_end; ++f) {
    (*f)();
  }
  for (void (**f)(void) = __init_array_start; f < __init_array_end; ++f) {
    (*f)();
  }
  edgeml_console_init();
  exit(main());
}

// The FPU must be on before any floating-point instruction, and the compiler may use one in any
// C function, so it is turned on here in assembly: CPACR (0xE000ED88) bits 20-23 give full access
// to coprocessors 10 and 11.
__attribute__((naked, noreturn)) void Reset_Handler(void) {
  __asm volatile(
      "ldr r0, =0xE000ED88\n"
      "ldr r1, [r0]\n"
      "orr r1, r1, #0xF00000\n"
      "str r1, [r0]\n"
      "dsb\n"
      "isb\n"
      "b StartC\n");
}
