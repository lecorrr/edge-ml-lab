// newlib's system calls for a board image: stdout and stderr through ITM stimulus port 0, which a
// debug probe shows over SWO (with no debugger attached the trace unit is off and output is
// dropped), a heap bounded by the linker script, no files, and _exit parking the core.
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

#define ITM_STIM0 (*(volatile uint32_t*)0xE0000000u)
#define ITM_TER (*(volatile uint32_t*)0xE0000E00u)
#define ITM_TCR (*(volatile uint32_t*)0xE0000E80u)

extern char end;           // the heap's start, from the linker script
extern char __heap_limit;  // and its end

int _write(int file, const char* data, int length) {
  (void)file;
  if ((ITM_TCR & 1u) != 0 && (ITM_TER & 1u) != 0) {
    for (int i = 0; i < length; ++i) {
      while ((ITM_STIM0 & 1u) == 0) {
      }
      *(volatile uint8_t*)&ITM_STIM0 = (uint8_t)data[i];
    }
  }
  return length;
}

void* _sbrk(ptrdiff_t increment) {
  static char* top = &end;
  if (increment > &__heap_limit - top || increment < &end - top) {
    errno = ENOMEM;
    return (void*)-1;
  }
  char* previous = top;
  top += increment;
  return previous;
}

int _read(int file, char* data, int length) {
  (void)file, (void)data, (void)length;
  return 0;
}

int _close(int file) {
  (void)file;
  errno = EBADF;
  return -1;
}

int _fstat(int file, struct stat* status) {
  (void)file;
  status->st_mode = S_IFCHR;  // a character device: newlib leaves it unbuffered
  return 0;
}

int _isatty(int file) {
  (void)file;
  return 1;
}

int _lseek(int file, int offset, int whence) {
  (void)file, (void)offset, (void)whence;
  return 0;
}

int _getpid(void) { return 1; }

int _kill(int pid, int signal) {
  (void)pid, (void)signal;
  errno = EINVAL;
  return -1;
}

void _exit(int status) {
  (void)status;
  while (1) {
    __asm volatile("wfi");
  }
}
