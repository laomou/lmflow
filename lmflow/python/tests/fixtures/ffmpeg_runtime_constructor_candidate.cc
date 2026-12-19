extern "C" void lmflow_test_constructor_probe();

// If validation were performed only after dlopen returned, this constructor
// would already have called the conflicting host implementation.
__attribute__((constructor)) void CallConstructorProbe() {
  lmflow_test_constructor_probe();
}

// The default-visibility export makes the host/candidate collision visible to
// the pre-load ELF validator. The constructor call above remains interposable.
extern "C" void lmflow_test_constructor_probe() {}
