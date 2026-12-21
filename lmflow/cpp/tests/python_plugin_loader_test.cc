#include "lmflow/flow.h"
#include "lmflow/plugin.h"
#include "python/src/kernel_plugin.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

void Require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string ErrorText() {
  const char *error = lmflow_last_error();
  return error != nullptr ? error : "unknown LMFlow error";
}

std::string BasePluginName() {
#if defined(_WIN32)
  return "lmflow_cpp_plugin.dll";
#elif defined(__APPLE__)
  return "liblmflow_cpp_plugin.dylib";
#else
  return "liblmflow_cpp_plugin.so";
#endif
}

std::string AudioPluginName() {
#if defined(_WIN32)
  return "lmflow_ffmpeg_audio_plugin.dll";
#elif defined(__APPLE__)
  return "liblmflow_ffmpeg_audio_plugin.dylib";
#else
  return "liblmflow_ffmpeg_audio_plugin.so";
#endif
}

std::string VideoPluginName() {
#if defined(_WIN32)
  return "lmflow_ffmpeg_video_plugin.dll";
#elif defined(__APPLE__)
  return "liblmflow_ffmpeg_video_plugin.dylib";
#else
  return "liblmflow_ffmpeg_video_plugin.so";
#endif
}

struct TempDirectory {
  std::filesystem::path path;

  TempDirectory() {
    const auto timestamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = getpid();
#endif
    path = std::filesystem::temp_directory_path() /
           ("lmflow-python-plugin-test-" + std::to_string(pid) + "-" +
            std::to_string(timestamp));
    std::filesystem::create_directories(path / "kernels");
  }

  ~TempDirectory() {
#if !defined(_WIN32)
    // Windows cannot remove a DLL while it is mapped, and the production loader
    // intentionally retains every opened DSO until process exit.
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
#endif
  }
};

void CopyPlugin(const std::string &source,
                const std::filesystem::path &destination) {
  Require(std::filesystem::exists(source), "missing plugin fixture: " + source);
  std::filesystem::copy_file(source, destination,
                             std::filesystem::copy_options::overwrite_existing);
}

void ExpectAbsent(const char *type_name, const char *kernel_name) {
  const uint64_t type_id = lmflow_type_id(type_name);
  Require(lmflow_type_size(type_id) == 0,
          std::string(type_name) + " must have no layout");
  Require(lmflow_kernel_runner_new(kernel_name, 1, 0) == nullptr,
          std::string(kernel_name) + " must not be published");
}

LMFlowStatus RunSingleNodeGraph(const std::string &kernel_name) {
  const std::string yaml = "input_ports: [in]\n"
                           "nodes:\n"
                           "  - name: n\n"
                           "    kernel: " +
                           kernel_name +
                           "\n"
                           "    input_ports: [in]\n";
  LMFlowGraph *graph = lmflow_graph_new();
  Require(graph != nullptr, "lmflow_graph_new failed");
  LMFlowStatus status = lmflow_graph_init_from_yaml(graph, yaml.c_str());
  if (status == LMFLOW_OK)
    status = lmflow_graph_start(graph);
  if (status == LMFLOW_OK) {
    status =
        lmflow_graph_add_packet(graph, "in", lmflow_packet_from_i64(42, 0));
  }
  lmflow_graph_close_all_inputs(graph);
  const LMFlowStatus wait_status = lmflow_graph_wait_done(graph);
  lmflow_graph_free(graph);
  return status == LMFLOW_OK ? wait_status : status;
}

void ExpectRuns(const char *kernel_name) {
  const LMFlowStatus status = RunSingleNodeGraph(kernel_name);
  Require(status == LMFLOW_OK,
          std::string(kernel_name) + " must execute: " + ErrorText());
}

void TestSuccess(const std::string &tx_valid, const std::string &tx_valid_b,
                 const std::string &tx_valid_c) {
  TempDirectory directory;
  CopyPlugin(tx_valid, directory.path / BasePluginName());
#if !defined(_WIN32)
  CopyPlugin(tx_valid_b, directory.path / "kernels" / AudioPluginName());
  CopyPlugin(tx_valid_c, directory.path / "kernels" / VideoPluginName());
#endif

  lmflow::LoadKernelPlugins(directory.path.string(), true);
  Require(lmflow_type_size(
              lmflow_type_id("lmflow.test.plugin.tx_valid_type")) == 16,
          "required base plugin type must be published");
  ExpectRuns("PluginTxValid");
#if !defined(_WIN32)
  Require(lmflow::HasFfmpegKernels(),
          "optional plugin must be reported as loaded");
  Require(lmflow::FfmpegKernelLoadError().empty(),
          "successful optional plugin must not report an error");
  Require(lmflow_type_size(
              lmflow_type_id("lmflow.test.plugin.tx_valid_b_type")) == 16,
          "optional plugin type must be published");
  ExpectRuns("PluginTxValidB");
  Require(lmflow_type_size(
              lmflow_type_id("lmflow.test.plugin.tx_valid_c_type")) == 16,
          "second optional plugin type must be published");
  ExpectRuns("PluginTxValidC");
#endif

  // The native loader is idempotent after success, and previously published
  // vtables stay usable.
  lmflow::LoadKernelPlugins(directory.path.string(), false);
  ExpectRuns("PluginTxValid");
#if !defined(_WIN32)
  ExpectRuns("PluginTxValidB");
  ExpectRuns("PluginTxValidC");
#endif
}

void TestRequiredFailure(const std::string &partial_fail) {
  TempDirectory directory;
  CopyPlugin(partial_fail, directory.path / BasePluginName());

  bool threw = false;
  try {
    lmflow::LoadKernelPlugins(directory.path.string(), false);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  Require(threw, "required plugin batch failure must throw");
  ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");

  // A failed required load is sticky: no later call may expose a partially
  // published batch.
  threw = false;
  try {
    lmflow::LoadKernelPlugins(directory.path.string(), false);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  Require(threw,
          "repeated required plugin load must repeat the sticky failure");
  ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");
}

void TestCoreAbiMismatch(const std::string &core_mismatch) {
  TempDirectory directory;
  CopyPlugin(core_mismatch, directory.path / BasePluginName());

  bool threw = false;
  try {
    lmflow::LoadKernelPlugins(directory.path.string(), false);
  } catch (const std::runtime_error &error) {
    threw = true;
    const std::string message = error.what();
    Require(message.find("requires core ABI version 5") != std::string::npos,
            "missing legacy core ABI diagnostic: " + message);
    Require(message.find("host core ABI version 6") != std::string::npos,
            "missing host core ABI diagnostic: " + message);
  }
  Require(threw, "core ABI v5 plugin must be rejected before registration");
}

#if !defined(_WIN32)
void TestOptionalFailure(const std::string &tx_valid,
                         const std::string &partial_fail) {
  TempDirectory directory;
  CopyPlugin(tx_valid, directory.path / BasePluginName());
  CopyPlugin(partial_fail, directory.path / "kernels" / AudioPluginName());

  // Optional FFmpeg failures must not roll back an earlier required plugin.
  lmflow::LoadKernelPlugins(directory.path.string(), true);
  Require(!lmflow::HasFfmpegKernels(),
          "failed optional plugin must not be reported as loaded");
  Require(!lmflow::FfmpegKernelLoadError().empty(),
          "failed optional plugin must report an error");
  Require(lmflow_type_size(
              lmflow_type_id("lmflow.test.plugin.tx_valid_type")) == 16,
          "required plugin type must survive optional plugin failure");
  ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");
  ExpectRuns("PluginTxValid");

  lmflow::LoadKernelPlugins(directory.path.string(), true);
  ExpectRuns("PluginTxValid");
}
#endif

void TestLoadPluginSuccess(const std::string &tx_valid,
                           const std::string &tx_valid_b) {
  TempDirectory directory;
  const std::filesystem::path plugin_a = directory.path / "out_of_tree_a.bin";
  const std::filesystem::path plugin_b = directory.path / "out_of_tree_b.bin";
  CopyPlugin(tx_valid, plugin_a);
  CopyPlugin(tx_valid_b, plugin_b);

  lmflow::LoadPlugin(plugin_a.string());
  Require(lmflow_type_size(
              lmflow_type_id("lmflow.test.plugin.tx_valid_type")) == 16,
          "LoadPlugin must publish plugin A type");
  ExpectRuns("PluginTxValid");

  // Reloading the same canonical path must be an idempotent no-op.
  lmflow::LoadPlugin(plugin_a.string());
#if !defined(_WIN32)
  const std::filesystem::path alias_a = directory.path / "alias_a.so";
  std::filesystem::create_symlink(plugin_a, alias_a);
  lmflow::LoadPlugin(alias_a.string());
#endif

  // Independent out-of-tree plugins can be loaded incrementally.
  lmflow::LoadPlugin(plugin_b.string());
  Require(lmflow_type_size(
              lmflow_type_id("lmflow.test.plugin.tx_valid_b_type")) == 16,
          "LoadPlugin must publish plugin B type");
  ExpectRuns("PluginTxValidB");
}

void TestLoadPluginErrors(const std::string &tx_valid,
                          const std::string &partial_fail,
                          const std::string &core_mismatch) {
  TempDirectory directory;
  auto expect_throws = [](const std::string &path,
                          const std::string &expected_substr) {
    bool threw = false;
    try {
      lmflow::LoadPlugin(path);
    } catch (const std::runtime_error &error) {
      threw = true;
      const std::string msg = error.what();
      Require(msg.find(expected_substr) != std::string::npos,
              "unexpected LoadPlugin error: " + msg);
    }
    Require(threw, "LoadPlugin must throw for: " + path);
  };

  expect_throws("", "must not be empty");
  expect_throws((directory.path / "missing_plugin.so").string(),
                "does not exist");
  expect_throws(directory.path.string(), "not a regular file");
  expect_throws(core_mismatch, "requires core ABI version 5");

  // Load a valid plugin first, then confirm a failing plugin rolls back cleanly.
  lmflow::LoadPlugin(tx_valid);
  ExpectRuns("PluginTxValid");
  expect_throws(partial_fail, "failed to register kernel plugin");
  ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");
  ExpectRuns("PluginTxValid");
}

#if !defined(_WIN32)
void TestLoadPluginUnresolvedCore(const std::string &unresolved_plugin) {
  lmflow::LoadPlugin(unresolved_plugin);
  // Reloading must be idempotent.
  lmflow::LoadPlugin(unresolved_plugin);
  const std::string yaml = "input_ports: [in]\n"
                           "output_ports: [out]\n"
                           "nodes:\n"
                           "  - name: s\n"
                           "    kernel: SdkSmokeScale\n"
                           "    input_ports: [in]\n"
                           "    output_ports: [out]\n"
                           "    options: { factor: 3 }\n";
  LMFlowGraph *graph = lmflow_graph_new();
  Require(graph != nullptr, "lmflow_graph_new failed");
  Require(lmflow_graph_init_from_yaml(graph, yaml.c_str()) == LMFLOW_OK,
          "init_from_yaml failed: " + ErrorText());
  LMFlowPoller *poller = lmflow_graph_add_poller(graph, "out");
  Require(poller != nullptr, "add_poller failed");
  Require(lmflow_graph_start(graph) == LMFLOW_OK,
          "graph_start failed: " + ErrorText());
  Require(lmflow_graph_add_packet(graph, "in", lmflow_packet_from_i64(7, 1)) ==
              LMFLOW_OK,
          "add_packet failed");
  LMFlowPacket out{};
  Require(lmflow_poller_next_timeout(poller, &out, 1000) == LMFLOW_OK,
          "poller_next_timeout failed");
  int64_t value = 0;
  Require(lmflow_packet_as_i64(&out, &value), "expected I64 output packet");
  Require(value == 21,
          "expected scaled output 21, got " + std::to_string(value));
  lmflow_packet_drop(&out);
  lmflow_poller_free(poller);
  lmflow_graph_close_all_inputs(graph);
  Require(lmflow_graph_wait_done(graph) == LMFLOW_OK,
          "graph_wait_done failed: " + ErrorText());
  lmflow_graph_free(graph);
}
#endif

} // namespace

int main(int argc, char **argv) {
  try {
    Require(argc == 7 || argc == 8,
            "usage: python_plugin_loader_test <mode> <tx_valid> "
            "<tx_valid_b> <tx_valid_c> <partial_fail> <core_mismatch> "
            "[unresolved_plugin]");
    const std::string mode = argv[1];
    const std::string tx_valid = argv[2];
    const std::string tx_valid_b = argv[3];
    const std::string tx_valid_c = argv[4];
    const std::string partial_fail = argv[5];
    const std::string core_mismatch = argv[6];
    if (mode == "success") {
      TestSuccess(tx_valid, tx_valid_b, tx_valid_c);
    } else if (mode == "required_failure") {
      TestRequiredFailure(partial_fail);
    } else if (mode == "core_abi_mismatch") {
      TestCoreAbiMismatch(core_mismatch);
    } else if (mode == "optional_failure") {
#if defined(_WIN32)
      Require(false, "optional plugin mode is unavailable on Windows");
#else
      TestOptionalFailure(tx_valid, partial_fail);
#endif
    } else if (mode == "load_plugin_success") {
      TestLoadPluginSuccess(tx_valid, tx_valid_b);
    } else if (mode == "load_plugin_errors") {
      TestLoadPluginErrors(tx_valid, partial_fail, core_mismatch);
    } else if (mode == "load_plugin_unresolved_core") {
#if defined(_WIN32)
      Require(false, "unresolved core promotion mode is POSIX-only");
#else
      Require(argc == 8, "missing unresolved plugin path");
      TestLoadPluginUnresolvedCore(argv[7]);
#endif
    } else {
      Require(false, "unknown mode: " + mode);
    }
    std::cout << "python plugin loader " << mode << " test passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "python_plugin_loader_test: " << error.what() << '\n';
    return 1;
  }
}
