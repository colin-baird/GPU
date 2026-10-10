/* Linker script for riscv-tests targeting the GPU simulator.
 *
 * .text at 0x0000     -- maps to instruction memory (GPU_INSTR_MEM_BYTES,
 *                        32 KB by default).
 * .data at 0x100000   -- maps to data/external memory. The loaders route every
 *                        segment whose address lies below the instruction
 *                        memory's size into the instruction image, so the data
 *                        base must stay above it; 1 MB leaves the
 *                        instruction memory room to grow well past its
 *                        default without relinking these tests.
 */

OUTPUT_ARCH(riscv)
ENTRY(_start)

SECTIONS {
    . = 0x0;
    .text : {
        *(.text.init)
        *(.text)
        *(.text.*)
    }

    . = 0x100000;
    .data : {
        *(.data)
        *(.data.*)
        *(.rodata)
        *(.rodata.*)
        *(.srodata*)
    }
    .bss : {
        *(.bss)
        *(.bss.*)
        *(.sbss*)
    }

    _end = .;
}
