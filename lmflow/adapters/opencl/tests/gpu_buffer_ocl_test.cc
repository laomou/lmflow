/*
 * gpu_buffer_ocl_test.cc — OpenCL GpuBuffer Export/Import and cross-backend
 * host download tests.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "lmflow/flow.hpp"
#include "lmflow/gpu_buffer.hpp"
#include "lmflow/opencl.hpp"

namespace {

void Check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("CHECK failed: " + msg);
}

void TestOclGpuBufferGraph() {
  constexpr int kH = 4;
  constexpr int kW = 6;
  constexpr int kC = 3;
  std::vector<uint8_t> rgb(static_cast<size_t>(kH * kW * kC));
  for (size_t i = 0; i < rgb.size(); ++i) {
    rgb[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
  }

  const char* yaml = R"(
    input_ports: [rgb]
    output_ports: [via_ocl_import, via_host_download]
    nodes:
      - name: upload
        kernel: OclUpload
        input_ports: [rgb]
        output_ports: [ocl_rgb]
      - name: to_tensor
        kernel: OclToTensor
        input_ports: [ocl_rgb]
        output_ports: [ocl_tensor]
        options:
          layout: nchw
          scale: 0.00392156862745098
      - name: export_gpu
        kernel: OclExportGpuBuffer
        input_ports: [ocl_tensor]
        output_ports: [gpu_tensor]
      - name: import_gpu
        kernel: OclImportGpuBuffer
        input_ports: [gpu_tensor]
        output_ports: [ocl_reimported]
      - name: download
        kernel: OclDownload
        input_ports: [ocl_reimported]
        output_ports: [via_ocl_import]
      - name: host_dl
        kernel: GpuBufferToHost
        input_ports: [gpu_tensor]
        output_ports: [via_host_download]
  )";

  lmflow::Graph g = lmflow::Graph::from_yaml(yaml);
  lmflow::Poller p_ocl = g.add_poller("via_ocl_import");
  lmflow::Poller p_host = g.add_poller("via_host_download");
  Check(g.start().ok(), std::string("graph start failed: ") + g.last_error());

  const int64_t shape[3] = {kH, kW, kC};
  LMFlowBuffer in_buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &in_buf);
  std::memcpy(in_buf.data, rgb.data(), rgb.size());
  pkt.At(7);
  auto in_port = g.input("rgb");
  Check(in_port.send(std::move(pkt)).ok(), "send failed");
  in_port.close();

  auto out_ocl = p_ocl.next_timeout(5000);
  auto out_host = p_host.next_timeout(5000);
  Check(g.finish().ok(), std::string("graph finish failed: ") + g.last_error());
  Check(out_ocl.has_value() && out_host.has_value(), "both outputs arrived");

  auto verify = [&](const lmflow::Packet& p, const char* tag) {
    LMFlowBuffer b{};
    Check(p.AsBuffer(&b), std::string(tag) + " is LMFlowBuffer");
    Check(b.dtype == LMFLOW_DTYPE_F32 && b.ndim == 4 &&
              b.shape[0] == 1 && b.shape[1] == kC && b.shape[2] == kH &&
              b.shape[3] == kW,
          std::string(tag) + " shape matches [1,3,4,6] F32");
    const auto* data = static_cast<const float*>(b.data);
    for (int c = 0; c < kC; ++c) {
      for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
          const float expected =
              static_cast<float>(rgb[(y * kW + x) * kC + c]) / 255.0f;
          const float actual = data[(c * kH + y) * kW + x];
          Check(std::fabs(actual - expected) < 1e-4f,
                std::string(tag) + " value mismatch");
        }
      }
    }
  };
  verify(*out_ocl, "via_ocl_import");
  verify(*out_host, "via_host_download");
  std::printf("gpu_buffer_ocl_test: ALL PASSED\n");
}

}  // namespace

int main() {
  try {
    auto probe = lmflow::ocl::Context::Shared();
    (void)probe;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_buffer_ocl_test: skip (no OpenCL device): %s\n",
                 e.what());
    return 77;
  }

  try {
    TestOclGpuBufferGraph();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_buffer_ocl_test FAILED: %s\n", e.what());
    return 1;
  }
}
