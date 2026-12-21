#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "lmflow/flow.h"

namespace {
LMFlowStatus TryGraphWithKernel(const char* kernel) {
  char yaml[512];
  std::snprintf(yaml, sizeof(yaml),
                "nodes:\n"
                "  - { name: probe, kernel: %s, input_ports: [in], "
                "output_ports: [out] }\n"
                "input_ports: [in]\n"
                "output_ports: [out]\n",
                kernel);
  LMFlowGraph* graph = lmflow_graph_new();
  if (graph == nullptr)
    return LMFLOW_ERR_STATE;
  const LMFlowStatus status = lmflow_graph_init_from_yaml(graph, yaml);
  lmflow_graph_free(graph);
  return status;
}
} // namespace

int main() {
  const char* type_name = "lmflow.test.DynamicBoundary";
  const uint64_t type_id = lmflow_type_id(type_name);
  if (type_id == 0) {
    std::fprintf(stderr, "lmflow_type_id failed: %s\n", lmflow_last_error());
    return 1;
  }
  if (lmflow_register_type_descriptor(type_id, type_name, 16, 8) != LMFLOW_OK ||
      lmflow_register_type_descriptor(type_id, type_name, 16, 8) != LMFLOW_OK) {
    std::fprintf(stderr, "type descriptor registration failed: %s\n", lmflow_last_error());
    return 2;
  }
  if (lmflow_type_size(type_id) != 16 || lmflow_type_align(type_id) != 8) {
    std::fprintf(stderr, "registered type descriptor is not queryable\n");
    return 3;
  }
  if (lmflow_register_type_descriptor(type_id, type_name, 24, 8) == LMFLOW_OK) {
    std::fprintf(stderr, "conflicting type layout was accepted\n");
    return 4;
  }
  if (lmflow_register_type_descriptor(type_id + 1, type_name, 16, 8) == LMFLOW_OK) {
    std::fprintf(stderr, "noncanonical type id was accepted\n");
    return 5;
  }

  const char* removed_kernels[] = {
      "NormalizeKernel", "FeedbackAddKernel", "BatchSumKernel",
      "StringifyKernel", "AbiProbeKernel",
  };
  for (const char* kernel : removed_kernels) {
    const LMFlowStatus status = TryGraphWithKernel(kernel);
    if (status != LMFLOW_ERR_NOT_FOUND) {
      std::fprintf(stderr, "%s should not be registered, got status %d\n",
                   kernel, status);
      return 6;
    }
  }

  LMFlowGraph* graph = lmflow_graph_new();
  if (graph == nullptr) {
    std::fprintf(stderr, "lmflow_graph_new failed: %s\n", lmflow_last_error());
    return 6;
  }
  const char* yaml = R"(
nodes:
  - { name: pass, kernel: PassThroughKernel, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
)";
  const LMFlowStatus status = lmflow_graph_init_from_yaml(graph, yaml);
  if (status != LMFLOW_OK) {
    std::fprintf(stderr, "automatic kernel registration failed: %s\n", lmflow_last_error());
    lmflow_graph_free(graph);
    return 7;
  }
  lmflow_graph_free(graph);

  // Verify SinkKernel resets its internal packet count across Graph::reset().
  {
    std::vector<std::string> logs;
    auto capture_log = [](void* user, LMFlowLogLevel, const char* msg) {
      if (user && msg) static_cast<std::vector<std::string>*>(user)->emplace_back(msg);
    };
    lmflow_set_log_callback(capture_log, &logs);

    LMFlowGraph* sink_graph = lmflow_graph_new();
    if (!sink_graph) return 8;
    const char* sink_yaml = R"(
nodes:
  - { name: sink, kernel: SinkKernel, input_ports: [in] }
input_ports: [in]
)";
    if (lmflow_graph_init_from_yaml(sink_graph, sink_yaml) != LMFLOW_OK) {
      lmflow_set_log_callback(nullptr, nullptr);
      lmflow_graph_free(sink_graph);
      return 9;
    }
    LMFlowInput* in = lmflow_graph_input(sink_graph, "in");
    if (!in) {
      lmflow_set_log_callback(nullptr, nullptr);
      lmflow_graph_free(sink_graph);
      return 10;
    }

    // Run 1: send 2 packets
    if (lmflow_graph_start(sink_graph) != LMFLOW_OK ||
        lmflow_input_send(in, lmflow_packet_from_i64(1, 0)) != LMFLOW_OK ||
        lmflow_input_send(in, lmflow_packet_from_i64(2, 1)) != LMFLOW_OK) {
      lmflow_input_free(in);
      lmflow_set_log_callback(nullptr, nullptr);
      lmflow_graph_free(sink_graph);
      return 11;
    }
    lmflow_graph_close_all_inputs(sink_graph);
    if (lmflow_graph_wait_done(sink_graph) != LMFLOW_OK) {
      lmflow_input_free(in);
      lmflow_set_log_callback(nullptr, nullptr);
      lmflow_graph_free(sink_graph);
      return 12;
    }

    // Run 2: reset and send 1 packet — SinkKernel must log "processed 1 packets in total"
    logs.clear();
    if (lmflow_graph_reset(sink_graph) != LMFLOW_OK ||
        lmflow_graph_start(sink_graph) != LMFLOW_OK ||
        lmflow_input_send(in, lmflow_packet_from_i64(3, 0)) != LMFLOW_OK) {
      lmflow_input_free(in);
      lmflow_set_log_callback(nullptr, nullptr);
      lmflow_graph_free(sink_graph);
      return 13;
    }
    lmflow_graph_close_all_inputs(sink_graph);
    if (lmflow_graph_wait_done(sink_graph) != LMFLOW_OK) {
      lmflow_input_free(in);
      lmflow_set_log_callback(nullptr, nullptr);
      lmflow_graph_free(sink_graph);
      return 14;
    }
    lmflow_input_free(in);
    lmflow_set_log_callback(nullptr, nullptr);
    lmflow_graph_free(sink_graph);

    bool saw_one = false;
    for (const auto& line : logs) {
      if (line.find("processed 1 packets in total") != std::string::npos) {
        saw_one = true;
      }
    }
    if (!saw_one) {
      std::fprintf(stderr, "SinkKernel did not reset count_ across Graph::reset()\n");
      return 15;
    }
  }
  return 0;
}
