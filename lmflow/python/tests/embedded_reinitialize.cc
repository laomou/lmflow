#include <Python.h>

#include <cstdio>
#include <string>

namespace {

std::string Program(int offset) {
  return "OFFSET = " + std::to_string(offset) + "\n" + R"PY(
import _lmflow

class ReinitializedKernel:
    def process(self, ctx):
        ctx.emit(0, ctx.input(0).as_int() + OFFSET)

_lmflow.register_kernel("TEmbeddedReinitialize", ReinitializedKernel)
runner = _lmflow.KernelRunner("TEmbeddedReinitialize")
runner.initialize()
runner.begin_run()
runner.add_input(0, 40)
runner.process(0)
packet = runner.try_next()
assert packet.as_int() == 40 + OFFSET, packet.as_int()
runner.end_run()
runner.shutdown()
del runner, packet, ReinitializedKernel
)PY";
}

}  // namespace

int main() {
  for (int offset : {1, 2}) {
    Py_Initialize();
    const std::string program = Program(offset);
    const int status = PyRun_SimpleString(program.c_str());
    if (status != 0) {
      std::fprintf(stderr, "embedded interpreter run %d failed\n", offset);
      Py_FinalizeEx();
      return 1;
    }
    if (Py_FinalizeEx() != 0) {
      std::fprintf(stderr, "embedded interpreter finalization %d failed\n", offset);
      return 1;
    }
  }
  return 0;
}
