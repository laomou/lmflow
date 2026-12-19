#ifndef LMFLOW_ELF_ABSOLUTE_VALUE
#error LMFLOW_ELF_ABSOLUTE_VALUE must define the absolute symbol value
#endif

#define LMFLOW_ELF_STRINGIFY_INNER(value) #value
#define LMFLOW_ELF_STRINGIFY(value) LMFLOW_ELF_STRINGIFY_INNER(value)

extern "C" {
__asm__(
    ".globl lmflow_elf_absolute\n"
    ".set lmflow_elf_absolute, " LMFLOW_ELF_STRINGIFY(
        LMFLOW_ELF_ABSOLUTE_VALUE));
}
