#include <Python.h>

#include <iostream>
#include <stdexcept>
#include <string>

#ifndef LMFLOW_PYTHON_EXTENSION_PATH
#error "LMFLOW_PYTHON_EXTENSION_PATH must name the built _lmflow extension"
#endif

namespace {

std::string python_string(const std::string& value) {
  std::string out = "'";
  for (char c : value) {
    if (c == '\\' || c == '\'') {
      out += '\\';
    }
    out += c;
  }
  out += '\'';
  return out;
}

void run_python(const std::string& source) {
  if (PyRun_SimpleString(source.c_str()) != 0) {
    throw std::runtime_error("embedded Python script failed");
  }
}

}  // namespace

int main() {
  const std::string module_dir = LMFLOW_PYTHON_EXTENSION_PATH;
  const auto slash = module_dir.find_last_of("/\\");
  const std::string extension_dir =
      slash == std::string::npos ? "." : module_dir.substr(0, slash);

  try {
    Py_Initialize();
    run_python("import sys\n"
               "sys.path.insert(0, " + python_string(extension_dir) + ")\n"
               "import _lmflow\n"
               "class InterpreterReinitProbe:\n"
               "    def process(self, cc):\n"
               "        pass\n"
               "_lmflow.register_kernel('InterpreterReinitProbe', InterpreterReinitProbe)\n");
    if (Py_FinalizeEx() != 0) {
      throw std::runtime_error("first interpreter finalization failed");
    }

    Py_Initialize();
    run_python("import sys\n"
               "sys.path.insert(0, " + python_string(extension_dir) + ")\n"
               "try:\n"
               "    import _lmflow\n"
               "except ImportError as exc:\n"
               "    assert 'cannot be reinitialized after Python kernel registration' in str(exc), str(exc)\n"
               "else:\n"
               "    raise AssertionError('extension reinitialization was not rejected')\n");
    if (Py_FinalizeEx() != 0) {
      throw std::runtime_error("second interpreter finalization failed");
    }
  } catch (const std::exception& error) {
    std::cerr << "interpreter_reinit_test: " << error.what() << '\n';
    if (Py_IsInitialized()) {
      Py_FinalizeEx();
    }
    return 1;
  }

  std::cout << "interpreter_reinit_test: passed\n";
  return 0;
}
