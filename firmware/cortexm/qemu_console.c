// QEMU's console: newlib's stdio over Arm semihosting, which QEMU forwards to the host. exit()
// ends the emulator with the program's status (0 or 1 on AArch32 semihosting).
extern void initialise_monitor_handles(void);

void edgeml_console_init(void) { initialise_monitor_handles(); }
