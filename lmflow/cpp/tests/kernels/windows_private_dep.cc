#include "lmflow/plugin.h"

#ifndef LMFLOW_WINDOWS_DEP_VALUE
#define LMFLOW_WINDOWS_DEP_VALUE 37
#endif

extern "C" LMFLOW_PLUGIN_EXPORT int lmflow_windows_private_dep_value() {
  return LMFLOW_WINDOWS_DEP_VALUE;
}
