/* Sections shared by every image; each image's script sets MEMORY (FLASH, RAM) and includes this.
   The heap and the stack are reserved here, so an image that does not fit fails to link. */
ENTRY(Reset_Handler)

__heap_size = DEFINED(__heap_size) ? __heap_size : 4K;
__stack_size = DEFINED(__stack_size) ? __stack_size : 8K;

SECTIONS
{
  .vectors : { KEEP(*(.vectors)) } > FLASH

  .text :
  {
    *(.text .text.*)
    *(.rodata .rodata.*)
    KEEP(*(.init))
    KEEP(*(.fini))
    . = ALIGN(4);
  } > FLASH

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
  .ARM.exidx :
  {
    __exidx_start = .;
    *(.ARM.exidx* .gnu.linkonce.armexidx.*)
    __exidx_end = .;
  } > FLASH

  .preinit_array :
  {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array*))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } > FLASH
  .init_array :
  {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array*))
    PROVIDE_HIDDEN(__init_array_end = .);
  } > FLASH
  .fini_array :
  {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*)))
    KEEP(*(.fini_array*))
    PROVIDE_HIDDEN(__fini_array_end = .);
  } > FLASH

  .data :
  {
    . = ALIGN(4);
    __data_start = .;
    *(.data .data.*)
    . = ALIGN(4);
    __data_end = .;
  } > RAM AT > FLASH
  __data_load = LOADADDR(.data);

  .bss (NOLOAD) :
  {
    . = ALIGN(4);
    __bss_start = .;
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(4);
    __bss_end = .;
  } > RAM

  .heap (NOLOAD) :
  {
    . = ALIGN(8);
    end = .;
    __end__ = .;
    . = . + __heap_size;
    __heap_limit = .;
  } > RAM

  .stack (NOLOAD) :
  {
    . = ALIGN(8);
    . = . + __stack_size;
  } > RAM
  __stack_top = ORIGIN(RAM) + LENGTH(RAM);
  ASSERT(__stack_top - __heap_limit >= __stack_size, "the stack does not fit in RAM")
}
