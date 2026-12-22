// Anchor translation unit for assembling liblmflow.so from liblmflow_core.a
// and liblmflow_kernels.a with whole-archive kernel registration.
#include "lmflow/flow.h"

static_assert(LMFLOW_ABI_VERSION == 6u, "Unexpected LMFlow Core ABI version");
