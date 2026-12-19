#ifndef LMFLOW_ELF_SYMBOL
#error LMFLOW_ELF_SYMBOL must name the fixture export
#endif

extern "C" int LMFLOW_ELF_SYMBOL() { return 42; }
