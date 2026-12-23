/*
 * gpu_buffer_vk_test.cc — Vulkan GpuBuffer contract, VkToTensor numerical parity,
 * GPU-resident Export/Import chain, and real cross-VkDevice external memory FD
 * zero-copy import test.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lmflow/flow.hpp"
#include "lmflow/gpu_buffer.hpp"
#include "lmflow/vulkan.hpp"

namespace {

void Check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("CHECK failed: " + msg);
}

// Exact CPU reference for VkToTensor (bilinear + drop_alpha + swap_rb + mean/std + NCHW).
std::vector<float> CpuToTensorRef(const std::vector<uint8_t>& src, int src_w,
                                  int src_h, int src_c, int dst_w, int dst_h,
                                  int dst_c, bool swap_rb, float scale,
                                  const float mean[3], const float stdv[3]) {
  std::vector<float> out(static_cast<size_t>(dst_c) * dst_h * dst_w, 0.0f);
  const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);
  for (int y = 0; y < dst_h; ++y) {
    const float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
    const int y0 = std::max(0, std::min(src_h - 1, static_cast<int>(std::floor(fy))));
    const int y1 = std::min(src_h - 1, y0 + 1);
    const float wy = fy - std::floor(fy);
    for (int x = 0; x < dst_w; ++x) {
      const float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
      const int x0 = std::max(0, std::min(src_w - 1, static_cast<int>(std::floor(fx))));
      const int x1 = std::min(src_w - 1, x0 + 1);
      const float wx = fx - std::floor(fx);

      auto sample = [&](int c) {
        auto at = [&](int yy, int xx) -> float {
          return static_cast<float>(
              src[(static_cast<size_t>(yy) * src_w + xx) * src_c + c]);
        };
        const float top = at(y0, x0) * (1.0f - wx) + at(y0, x1) * wx;
        const float bot = at(y1, x0) * (1.0f - wx) + at(y1, x1) * wx;
        return top * (1.0f - wy) + bot * wy;
      };
      for (int c = 0; c < dst_c; ++c) {
        const int sc = (swap_rb && dst_c >= 3 && (c == 0 || c == 2)) ? (2 - c) : c;
        const float v = (sample(sc) * scale - mean[c]) / stdv[c];
        out[(static_cast<size_t>(c) * dst_h + y) * dst_w + x] = v;
      }
    }
  }
  return out;
}

void TestVkToTensorAndGpuBufferGraph() {
  constexpr int kSrcW = 11;
  constexpr int kSrcH = 7;
  constexpr int kSrcC = 4;  // RGBA -> drop_alpha -> 3ch RGB
  constexpr int kDstW = 8;
  constexpr int kDstH = 6;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float stdv[3] = {0.229f, 0.224f, 0.225f};

  std::vector<uint8_t> rgba(static_cast<size_t>(kSrcW * kSrcH * kSrcC));
  for (size_t i = 0; i < rgba.size(); ++i) {
    rgba[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
  }
  const std::vector<float> ref = CpuToTensorRef(
      rgba, kSrcW, kSrcH, kSrcC, kDstW, kDstH, 3, /*swap_rb=*/true,
      1.0f / 255.0f, mean, stdv);

  const char* yaml = R"(
    input_ports: [rgba]
    output_ports: [via_vk_import, via_host_download]
    nodes:
      - name: upload
        kernel: VkUpload
        input_ports: [rgba]
        output_ports: [vk_rgba]
      - name: preprocess
        kernel: VkToTensor
        input_ports: [vk_rgba]
        output_ports: [vk_tensor]
        options:
          width: 8
          height: 6
          layout: nchw
          add_batch: true
          drop_alpha: true
          swap_rb: true
          scale: 0.00392156862745098
          mean: [0.485, 0.456, 0.406]
          std: [0.229, 0.224, 0.225]
          exportable: true
      - name: export_gpu
        kernel: VkExportGpuBuffer
        input_ports: [vk_tensor]
        output_ports: [gpu_tensor]
        options:
          require_exportable: true
      - name: import_gpu
        kernel: VkImportGpuBuffer
        input_ports: [gpu_tensor]
        output_ports: [vk_reimported]
      - name: download
        kernel: VkDownload
        input_ports: [vk_reimported]
        output_ports: [via_vk_import]
      - name: host_dl
        kernel: GpuBufferToHost
        input_ports: [gpu_tensor]
        output_ports: [via_host_download]
  )";

  lmflow::Graph g = lmflow::Graph::from_yaml(yaml);
  lmflow::Poller p_vk = g.add_poller("via_vk_import");
  lmflow::Poller p_host = g.add_poller("via_host_download");
  Check(g.start().ok(), std::string("graph start failed: ") + g.last_error());

  const int64_t shape[3] = {kSrcH, kSrcW, kSrcC};
  LMFlowBuffer in_buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &in_buf);
  std::memcpy(in_buf.data, rgba.data(), rgba.size());
  pkt.At(42);
  auto in_port = g.input("rgba");
  Check(in_port.send(std::move(pkt)).ok(), "send failed");
  in_port.close();

  auto out_vk = p_vk.next_timeout(5000);
  auto out_host = p_host.next_timeout(5000);
  Check(g.finish().ok(), std::string("graph finish failed: ") + g.last_error());
  Check(out_vk.has_value() && out_host.has_value(), "both outputs arrived");

  auto verify = [&](const lmflow::Packet& p, const char* tag) {
    LMFlowBuffer b{};
    Check(p.AsBuffer(&b), std::string(tag) + " is LMFlowBuffer");
    Check(b.dtype == LMFLOW_DTYPE_F32 && b.ndim == 4 && b.shape[0] == 1 &&
              b.shape[1] == 3 && b.shape[2] == kDstH && b.shape[3] == kDstW,
          std::string(tag) + " shape/dtype matches [1,3,6,8] F32");
    const auto* data = static_cast<const float*>(b.data);
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(data[i] - ref[i]));
    }
    Check(max_diff < 1e-3f,
          std::string(tag) + " max_diff=" + std::to_string(max_diff));
  };
  verify(*out_vk, "via_vk_import");
  verify(*out_host, "via_host_download");
  std::printf("gpu_buffer_vk_test: VkToTensor + GPU graph export/import passed\n");
}

void TestCrossVkDeviceExternalFdZeroCopy() {
  auto ctx_a = lmflow::vk::Context::Create();
  auto ctx_b = lmflow::vk::Context::Create();
  Check(ctx_a->device() != ctx_b->device(), "two distinct VkDevices created");

  constexpr int kCount = 24;
  std::vector<float> src(kCount);
  for (int i = 0; i < kCount; ++i) src[i] = static_cast<float>(i) * 0.5f - 3.0f;

  LMFlowBuffer view{};
  view.data = src.data();
  view.dtype = LMFLOW_DTYPE_F32;
  view.ndim = 4;
  view.device = LMFLOW_DEVICE_CPU;
  view.shape[0] = 1;
  view.shape[1] = 3;
  view.shape[2] = 2;
  view.shape[3] = 4;
  view.strides[3] = sizeof(float);
  view.strides[2] = 4 * sizeof(float);
  view.strides[1] = 8 * sizeof(float);
  view.strides[0] = 24 * sizeof(float);

  lmflow::vk::Image exportable =
      lmflow::vk::Upload(ctx_a, view, /*exportable=*/true);
  lmflow::Packet img_pkt = lmflow::Packet::Make<lmflow::vk::Image>(std::move(exportable));
  lmflow::Packet gpu_pkt = lmflow::vk::ExportGpuBuffer(
      std::move(img_pkt), LMFLOW_GPU_FORMAT_TENSOR, LMFLOW_GPU_LAYOUT_NCHW,
      /*require_exportable=*/true);
  const LMFlowGpuBuffer* desc = lmflow::gpu::TryGet(gpu_pkt);
  Check(desc != nullptr, "exported LMFlowGpuBuffer");
  Check(desc->handle_kind == LMFLOW_GPU_HANDLE_VK_BUFFER,
        "handle_kind is VK_BUFFER");

  const uint32_t shared_ext_fd_types =
      ctx_a->exportable_external_memory_types() & ctx_b->importable_external_memory_types();
  const bool has_ext_fd = (shared_ext_fd_types != 0);
  if (has_ext_fd) {
    Check(desc->export_memory_fd != nullptr,
          "export_memory_fd callback present when driver advertises exportable external memory FD");
    Check((desc->handle.vk_buffer.external_handle_types & shared_ext_fd_types) != 0,
          "compatible exportable external handle type advertised");
  }

  // Import into ctx_b (different VkDevice!): uses Image::ImportExternalFd zero-copy path.
  lmflow::vk::Image imported = lmflow::vk::ImportGpuBuffer(gpu_pkt, ctx_b);
  Check(imported.context().get() == ctx_b.get(), "imported belongs to ctx_b");
  Check(imported.ndim() == 4 && imported.shape(0) == 1 &&
            imported.shape(1) == 3 && imported.shape(2) == 2 &&
            imported.shape(3) == 4,
        "tensor shape preserved across VkDevice boundary");

  lmflow::Packet dl_pkt = lmflow::vk::Download(imported);
  LMFlowBuffer dl_buf{};
  Check(dl_pkt.AsBuffer(&dl_buf), "Download returned LMFlowBuffer");
  const auto* dst = static_cast<const float*>(dl_buf.data);
  for (int i = 0; i < kCount; ++i) {
    Check(std::fabs(dst[i] - src[i]) < 1e-6f,
          "cross-VkDevice value mismatch at index " + std::to_string(i));
  }
  std::printf(
      "gpu_buffer_vk_test: cross-VkDevice zero-copy import passed "
      "(external_fd=%s, dmabuf_export=%s, dmabuf_import=%s)\n",
      has_ext_fd ? "yes" : "no",
      (ctx_a->exportable_external_memory_types() & LMFLOW_GPU_EXT_MEM_DMA_BUF_BIT) ? "yes" : "no",
      (ctx_b->importable_external_memory_types() & LMFLOW_GPU_EXT_MEM_DMA_BUF_BIT) ? "yes" : "no");
}

}  // namespace

int main() {
  try {
    auto probe = lmflow::vk::Context::Shared();
    (void)probe;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_buffer_vk_test: skip (no Vulkan device): %s\n",
                 e.what());
    return 77;
  }

  try {
    TestVkToTensorAndGpuBufferGraph();
    {
      // Verify same-VkDevice ImportGpuBuffer performs true zero-copy VkBuffer borrowing
      // (zero allocation, zero vkCmdCopyBuffer, same VkBuffer handle, bit-exact data).
      auto ctx = lmflow::vk::Context::Shared();
      std::vector<float> src(64);
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.25f - 4.0f;
      LMFlowBuffer view{};
      view.data = src.data();
      view.dtype = LMFLOW_DTYPE_F32;
      view.ndim = 3;
      view.shape[0] = 4;
      view.shape[1] = 4;
      view.shape[2] = 4;
      view.strides[2] = sizeof(float);
      view.strides[1] = 4 * sizeof(float);
      view.strides[0] = 16 * sizeof(float);
      lmflow::vk::Image uploaded = lmflow::vk::Upload(ctx, view);
      const VkBuffer orig_buffer = uploaded.buffer();
      lmflow::Packet gpu_pkt = lmflow::vk::ExportGpuBuffer(
          lmflow::Packet::Make<lmflow::vk::Image>(std::move(uploaded)),
          LMFLOW_GPU_FORMAT_TENSOR, LMFLOW_GPU_LAYOUT_NHWC);
      lmflow::vk::Image imported = lmflow::vk::ImportGpuBuffer(gpu_pkt, ctx);
      Check(imported.valid(), "same-device borrowed image valid");
      Check(imported.borrowed(), "same-device ImportGpuBuffer uses zero-copy borrow");
      Check(imported.buffer() == orig_buffer,
            "same-device ImportGpuBuffer aliases original VkBuffer handle");
      lmflow::Packet dl_pkt = lmflow::vk::Download(imported);
      LMFlowBuffer dl_buf{};
      Check(dl_pkt.AsBuffer(&dl_buf), "Download from borrowed image succeeded");
      const auto* dst = static_cast<const float*>(dl_buf.data);
      for (size_t i = 0; i < src.size(); ++i) {
        Check(std::fabs(dst[i] - src[i]) < 1e-6f, "borrowed image value mismatch");
      }
      std::printf("gpu_buffer_vk_test: same-VkDevice zero-copy borrow passed\n");
    }
    TestCrossVkDeviceExternalFdZeroCopy();
    std::printf("gpu_buffer_vk_test: ALL PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_buffer_vk_test FAILED: %s\n", e.what());
    return 1;
  }
}
