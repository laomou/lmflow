// video_decode_hw.cc — FFmpeg hardware-accelerated video decoder emitting LMFlowGpuBuffer.
//
// Kernel name: "VideoDecodeHw"
// Contract:    0 inputs -> 1 output (LMFlowGpuBuffer / "lmflow.gpu.Buffer")
//
// Options:
//   path          (required string): video file path or stream URL
//   hw_device     (string, default "auto"): "auto" | "vaapi" | "drm" | "videotoolbox" | "none"
//   device_node   (string, optional): e.g. "/dev/dri/renderD128" for VAAPI/DRM
//   require_hw    (bool, default false): fail instead of falling back to CPU decode
//   pixel_format  (string, default "auto"): "auto" (DMABUF when VAAPI/DRM export succeeds,
//                 else packed RGB8) | "rgb8" (always packed U8 [H, W, 3] RGB8)
//   max_frames    (int64, default 0): stop after N frames (0 = decode entire file)
//
// When VAAPI/DRM hardware decoding produces an AV_PIX_FMT_DRM_PRIME surface and
// pixel_format == "auto", emits a zero-copy LMFLOW_GPU_HANDLE_DMABUF packet whose
// owner retains the AVFrame* reference and supports both export_memory_fd (dup)
// and lazy host_map (hw transfer + RGB8 sws_scale) for seamless CPU/Vulkan/OpenCL interop.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "ffmpeg/video_ffmpeg.hpp"

extern "C" {
#include <libavutil/hwcontext.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<libavutil/hwcontext_drm.h>)
#include <libavutil/hwcontext_drm.h>
#define LMFLOW_HAVE_FFMPEG_DRM_PRIME 1
#endif
#endif
}

#include <lmflow/gpu_buffer.hpp>

namespace {

bool ScaleAvFrameToRgb8(const AVFrame* src, std::vector<uint8_t>* out_rgb) {
  if (!src || src->width <= 0 || src->height <= 0) return false;
  SwsContext* sws = sws_getContext(
      src->width, src->height, static_cast<AVPixelFormat>(src->format),
      src->width, src->height, AV_PIX_FMT_RGB24, SWS_BILINEAR,
      nullptr, nullptr, nullptr);
  if (!sws) return false;
  out_rgb->resize(static_cast<size_t>(src->width) * static_cast<size_t>(src->height) * 3u);
  uint8_t* dst_data[4] = {out_rgb->data(), nullptr, nullptr, nullptr};
  int dst_linesize[4] = {src->width * 3, 0, 0, 0};
  const int scaled = sws_scale(sws, src->data, src->linesize, 0, src->height,
                               dst_data, dst_linesize);
  sws_freeContext(sws);
  return scaled > 0;
}

struct Rgb8HostOwner {
  std::vector<uint8_t> rgb;
};

int Rgb8HostMap(void* owner_ctx, void** out_ptr, size_t* out_bytes) {
  auto* owner = static_cast<Rgb8HostOwner*>(owner_ctx);
  if (!owner || !out_ptr || !out_bytes) return LMFLOW_ERR_INVALID_ARG;
  *out_ptr = owner->rgb.data();
  *out_bytes = owner->rgb.size();
  return LMFLOW_OK;
}

void Rgb8HostUnmap(void* /*owner_ctx*/, void* /*mapped_ptr*/) {}

#ifdef LMFLOW_HAVE_FFMPEG_DRM_PRIME
struct DmaBufFrameOwner {
  lmflow::ffmpeg::FramePtr hw_frame;   // Source HW frame for lazy host fallback transfer
  lmflow::ffmpeg::FramePtr drm_frame;  // AV_PIX_FMT_DRM_PRIME frame keeping dmabuf fds alive
  int primary_fd = -1;
  std::mutex map_mutex;
  std::vector<uint8_t> rgb_cache;
};

int DmaBufExportFd(void* owner_ctx, uint32_t handle_type, int* out_fd) {
  auto* owner = static_cast<DmaBufFrameOwner*>(owner_ctx);
  if (!owner || !out_fd || owner->primary_fd < 0) return LMFLOW_ERR_INVALID_ARG;
  if (handle_type != 0 && handle_type != LMFLOW_GPU_EXT_MEM_DMA_BUF_BIT) {
    return LMFLOW_ERR_UNSUPPORTED;
  }
  const int duped = ::dup(owner->primary_fd);
  if (duped < 0) return LMFLOW_ERR_KERNEL;
  *out_fd = duped;
  return LMFLOW_OK;
}

int DmaBufLazyHostMap(void* owner_ctx, void** out_ptr, size_t* out_bytes) {
  auto* owner = static_cast<DmaBufFrameOwner*>(owner_ctx);
  if (!owner || !owner->hw_frame || !out_ptr || !out_bytes) return LMFLOW_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> guard(owner->map_mutex);
  if (owner->rgb_cache.empty()) {
    lmflow::ffmpeg::FramePtr sw(av_frame_alloc());
    if (!sw) return LMFLOW_ERR_KERNEL;
    if (av_hwframe_transfer_data(sw.get(), owner->hw_frame.get(), 0) < 0) {
      return LMFLOW_ERR_KERNEL;
    }
    if (!ScaleAvFrameToRgb8(sw.get(), &owner->rgb_cache)) {
      owner->rgb_cache.clear();
      return LMFLOW_ERR_KERNEL;
    }
  }
  *out_ptr = owner->rgb_cache.data();
  *out_bytes = owner->rgb_cache.size();
  return LMFLOW_OK;
}

void DmaBufLazyHostUnmap(void* /*owner_ctx*/, void* /*mapped_ptr*/) {}
#endif  // LMFLOW_HAVE_FFMPEG_DRM_PRIME

struct HwDecodeContext {
  AVPixelFormat hw_pix_fmt = AV_PIX_FMT_NONE;
};

AVPixelFormat SelectHwPixelFormat(AVCodecContext* ctx, const AVPixelFormat* pix_fmts) {
  const auto* state = static_cast<const HwDecodeContext*>(ctx->opaque);
  if (state && state->hw_pix_fmt != AV_PIX_FMT_NONE) {
    for (const AVPixelFormat* p = pix_fmts; p && *p != AV_PIX_FMT_NONE; ++p) {
      if (*p == state->hw_pix_fmt) return *p;
    }
  }
  return pix_fmts ? pix_fmts[0] : AV_PIX_FMT_NONE;
}

class VideoDecodeHwKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.OutputSet<LMFlowGpuBuffer>(0);
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    Close();
    const char* path = nullptr;
    if (cc.RequireOption("path", &path) != LMFLOW_OK || !path || !*path) {
      return cc.Fail("VideoDecodeHw requires options.path");
    }
    path_ = path;
    hw_device_opt_ = cc.OptionStr("hw_device", "auto");
    device_node_ = cc.OptionStr("device_node", "");
    require_hw_ = cc.OptionBool("require_hw", false);
    pixel_format_opt_ = cc.OptionStr("pixel_format", "auto");
    if (pixel_format_opt_ != "auto" && pixel_format_opt_ != "rgb8") {
      return cc.Fail("VideoDecodeHw pixel_format must be 'auto' or 'rgb8'");
    }
    max_frames_ = cc.OptionI64("max_frames", 0);
    if (max_frames_ < 0) return cc.Fail("VideoDecodeHw max_frames must be >= 0");

    std::string error;
    if (!Open(&error)) {
      Close();
      return cc.Fail(("VideoDecodeHw: " + error).c_str());
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (done_ || (max_frames_ > 0 && frames_emitted_ >= max_frames_)) {
      done_ = true;
      cc.SourceDone();
      return lmflow::Status::Ok();
    }

    lmflow::ffmpeg::FramePtr frame;
    bool eof = false;
    std::string error;
    if (!NextAvFrame(&frame, &eof, &error)) {
      return cc.Fail(("VideoDecodeHw: " + error).c_str());
    }
    if (eof || !frame) {
      done_ = true;
      cc.SourceDone();
      return lmflow::Status::Ok();
    }

    const int64_t raw_pts =
        (frame->best_effort_timestamp != AV_NOPTS_VALUE) ? frame->best_effort_timestamp
                                                         : frame->pts;
    const int64_t ts_us = timestamp_tracker_.Next(raw_pts, time_base_, fps_num_, fps_den_);

    lmflow::Packet out_pkt;
    bool emitted_dmabuf = false;

#ifdef LMFLOW_HAVE_FFMPEG_DRM_PRIME
    if (pixel_format_opt_ == "auto" && frame->hw_frames_ctx != nullptr) {
      lmflow::ffmpeg::FramePtr drm(av_frame_alloc());
      if (drm) {
        drm->format = AV_PIX_FMT_DRM_PRIME;
        if (av_hwframe_map(drm.get(), frame.get(), AV_HWFRAME_MAP_READ) == 0 &&
            drm->data[0] != nullptr) {
          const auto* desc = reinterpret_cast<const AVDRMFrameDescriptor*>(drm->data[0]);
          if (desc->nb_objects > 0 && desc->objects[0].fd >= 0 && desc->nb_layers > 0) {
            LMFlowGpuBuffer g = lmflow::gpu::MakeDescriptor();
            g.handle_kind = LMFLOW_GPU_HANDLE_DMABUF;
            g.memory_space = LMFLOW_GPU_MEMORY_DEVICE_LOCAL;
            g.flags = LMFLOW_GPU_FLAG_READONLY | LMFLOW_GPU_FLAG_EXPORTABLE_FD;
            g.width = static_cast<uint32_t>(frame->width);
            g.height = static_cast<uint32_t>(frame->height);
            g.channels = 3;
            g.format = LMFLOW_GPU_FORMAT_NV12;
            g.layout = LMFLOW_GPU_LAYOUT_NHWC;
            g.dtype = LMFLOW_DTYPE_U8;
            g.ndim = 3;
            g.tensor_shape[0] = frame->height;
            g.tensor_shape[1] = frame->width;
            g.tensor_shape[2] = 3;
            g.byte_size = static_cast<uint64_t>(desc->objects[0].size);
            g.handle.dmabuf.fd = desc->objects[0].fd;
            for (uint32_t p = 0; p < LMFLOW_GPU_MAX_PLANES; ++p) {
              g.handle.dmabuf.plane_fds[p] = -1;
            }
            g.handle.dmabuf.drm_fourcc = desc->layers[0].format;
            const uint32_t nplanes = std::min<uint32_t>(
                static_cast<uint32_t>(desc->layers[0].nb_planes), LMFLOW_GPU_MAX_PLANES);
            g.plane_count = nplanes;
            for (uint32_t p = 0; p < nplanes; ++p) {
              const int obj_idx = desc->layers[0].planes[p].object_index;
              g.handle.dmabuf.plane_fds[p] =
                  (obj_idx >= 0 && obj_idx < desc->nb_objects) ? desc->objects[obj_idx].fd
                                                               : desc->objects[0].fd;
              g.planes[p].offset = static_cast<uint64_t>(desc->layers[0].planes[p].offset);
              g.planes[p].stride = static_cast<uint32_t>(desc->layers[0].planes[p].pitch);
              g.planes[p].height = (p == 0) ? g.height : (g.height / 2u);
              g.planes[p].modifier =
                  (obj_idx >= 0 && obj_idx < desc->nb_objects)
                      ? desc->objects[obj_idx].format_modifier
                      : desc->objects[0].format_modifier;
            }

            auto owner = std::make_shared<DmaBufFrameOwner>();
            owner->primary_fd = desc->objects[0].fd;
            owner->hw_frame = std::move(frame);
            owner->drm_frame = std::move(drm);

            out_pkt = lmflow::gpu::MakePacket(
                g, std::move(owner),
                [](LMFlowGpuBuffer& d, std::shared_ptr<DmaBufFrameOwner>& o) {
                  d.owner_ctx = o.get();
                  d.export_memory_fd = &DmaBufExportFd;
                  d.host_map = &DmaBufLazyHostMap;
                  d.host_unmap = &DmaBufLazyHostUnmap;
                });
            emitted_dmabuf = true;
          }
        }
      }
    }
#endif

    if (!emitted_dmabuf) {
      lmflow::ffmpeg::FramePtr sw_storage;
      const AVFrame* sw_frame = frame.get();
      if (frame->hw_frames_ctx != nullptr) {
        sw_storage.reset(av_frame_alloc());
        if (!sw_storage) return cc.Fail("VideoDecodeHw: failed to allocate transfer AVFrame");
        const int rc = av_hwframe_transfer_data(sw_storage.get(), frame.get(), 0);
        if (rc < 0) {
          return cc.Fail(("VideoDecodeHw: av_hwframe_transfer_data failed: " +
                          lmflow::ffmpeg::AvError(rc))
                             .c_str());
        }
        sw_frame = sw_storage.get();
      }
      Rgb8HostOwner owner;
      if (!ScaleAvFrameToRgb8(sw_frame, &owner.rgb)) {
        return cc.Fail("VideoDecodeHw: failed to scale decoded frame to RGB8");
      }
      const int w = sw_frame->width;
      const int h = sw_frame->height;
      LMFlowGpuBuffer g = lmflow::gpu::MakeDescriptor();
      g.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
      g.memory_space = LMFLOW_GPU_MEMORY_HOST_PINNED;
      g.flags = LMFLOW_GPU_FLAG_READONLY | LMFLOW_GPU_FLAG_HOST_VISIBLE |
                LMFLOW_GPU_FLAG_HOST_COHERENT;
      const int64_t shape[3] = {h, w, 3};
      lmflow::gpu::SetTensorShape(g, 3, shape, LMFLOW_DTYPE_U8, LMFLOW_GPU_LAYOUT_NHWC);
      g.format = LMFLOW_GPU_FORMAT_RGB8;
      g.width = static_cast<uint32_t>(w);
      g.height = static_cast<uint32_t>(h);
      g.channels = 3;
      g.plane_count = 1;
      g.planes[0].offset = 0;
      g.planes[0].stride = static_cast<uint32_t>(w * 3);
      g.planes[0].height = static_cast<uint32_t>(h);
      g.handle.host_buffer.size = owner.rgb.size();

      out_pkt = lmflow::gpu::MakePacket(
          g, std::move(owner), [](LMFlowGpuBuffer& d, Rgb8HostOwner& o) {
            d.owner_ctx = &o;
            d.handle.host_buffer.ptr = o.rgb.data();
            d.host_map = &Rgb8HostMap;
            d.host_unmap = &Rgb8HostUnmap;
          });
    }

    lmflow::ffmpeg::SetVideoMetadata(out_pkt, width_, height_, fps_num_, fps_den_);
    out_pkt.SetMetadata("video.hw_backend", active_hw_backend_.c_str());
    out_pkt.At(ts_us);
    cc.Emit(0, std::move(out_pkt));

    cc.CounterAdd("video.hw_frames_decoded", 1);
    if (emitted_dmabuf) {
      cc.CounterAdd("video.dmabuf_frames", 1);
    } else if (using_hw_) {
      cc.CounterAdd("video.hw_transfer_frames", 1);
    } else {
      cc.CounterAdd("video.sw_fallback_frames", 1);
    }

    ++frames_emitted_;
    if (max_frames_ > 0 && frames_emitted_ >= max_frames_) done_ = true;
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override {
    Close();
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    Close();
    return lmflow::Status::Ok();
  }

 private:
  void Close() {
    codec_.reset();
    if (hw_device_ctx_) {
      av_buffer_unref(&hw_device_ctx_);
      hw_device_ctx_ = nullptr;
    }
    format_.reset();
    stream_index_ = -1;
    width_ = 0;
    height_ = 0;
    fps_num_ = 30;
    fps_den_ = 1;
    time_base_ = AVRational{1, 1000000};
    timestamp_tracker_ = lmflow::ffmpeg::VideoTimestampTracker{};
    hw_state_ = HwDecodeContext{};
    using_hw_ = false;
    active_hw_backend_ = "software";
    flushed_ = false;
    done_ = false;
    frames_emitted_ = 0;
  }

  bool TryInitHwAccel(const AVCodec* decoder) {
    if (hw_device_opt_ == "none" || hw_device_opt_ == "cpu" || hw_device_opt_ == "software") {
      return false;
    }
    std::vector<std::string> candidates;
    if (hw_device_opt_ == "auto") {
#if defined(__linux__)
      candidates = {"vaapi", "drm"};
#elif defined(__APPLE__)
      candidates = {"videotoolbox"};
#elif defined(_WIN32)
      candidates = {"d3d11va", "dxva2"};
#endif
    } else {
      candidates = {hw_device_opt_};
    }

    for (const std::string& name : candidates) {
      const AVHWDeviceType dev_type = av_hwdevice_find_type_by_name(name.c_str());
      if (dev_type == AV_HWDEVICE_TYPE_NONE) continue;
      AVPixelFormat matched_fmt = AV_PIX_FMT_NONE;
      for (int i = 0;; ++i) {
        const AVCodecHWConfig* cfg = avcodec_get_hw_config(decoder, i);
        if (!cfg) break;
        if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) &&
            cfg->device_type == dev_type) {
          matched_fmt = cfg->pix_fmt;
          break;
        }
      }
      if (matched_fmt == AV_PIX_FMT_NONE) continue;
      AVBufferRef* dev_ctx = nullptr;
      const char* dev_node = device_node_.empty() ? nullptr : device_node_.c_str();
      if (av_hwdevice_ctx_create(&dev_ctx, dev_type, dev_node, nullptr, 0) == 0 &&
          dev_ctx != nullptr) {
        hw_device_ctx_ = dev_ctx;
        hw_state_.hw_pix_fmt = matched_fmt;
        codec_->opaque = &hw_state_;
        codec_->get_format = &SelectHwPixelFormat;
        codec_->hw_device_ctx = av_buffer_ref(hw_device_ctx_);
        using_hw_ = true;
        active_hw_backend_ = name;
        return true;
      }
    }
    return false;
  }

  bool Open(std::string* error) {
    AVFormatContext* raw_fmt = nullptr;
    int rc = avformat_open_input(&raw_fmt, path_.c_str(), nullptr, nullptr);
    if (rc < 0) {
      *error = "avformat_open_input failed for '" + path_ + "': " + lmflow::ffmpeg::AvError(rc);
      return false;
    }
    format_.reset(raw_fmt);
    rc = avformat_find_stream_info(format_.get(), nullptr);
    if (rc < 0) {
      *error = "avformat_find_stream_info failed: " + lmflow::ffmpeg::AvError(rc);
      return false;
    }
    stream_index_ = av_find_best_stream(format_.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream_index_ < 0) {
      *error = "no video stream found in '" + path_ + "'";
      return false;
    }
    AVStream* stream = format_->streams[stream_index_];
    const AVCodec* decoder = avcodec_find_decoder(stream->codecpar->codec_id);
    if (!decoder) {
      *error = "no decoder found for video stream";
      return false;
    }
    codec_.reset(avcodec_alloc_context3(decoder));
    if (!codec_) {
      *error = "avcodec_alloc_context3 failed";
      return false;
    }
    rc = avcodec_parameters_to_context(codec_.get(), stream->codecpar);
    if (rc < 0) {
      *error = "avcodec_parameters_to_context failed: " + lmflow::ffmpeg::AvError(rc);
      return false;
    }

    const bool hw_ok = TryInitHwAccel(decoder);
    if (!hw_ok && require_hw_) {
      *error = "hardware decoder '" + hw_device_opt_ + "' is unavailable (require_hw=true)";
      return false;
    }

    rc = avcodec_open2(codec_.get(), decoder, nullptr);
    if (rc < 0 && using_hw_ && !require_hw_) {
      // Fall back cleanly to software decode if the HW device cannot decode this codec profile.
      codec_.reset(avcodec_alloc_context3(decoder));
      if (!codec_ || avcodec_parameters_to_context(codec_.get(), stream->codecpar) < 0) {
        *error = "failed to re-initialize software decoder fallback";
        return false;
      }
      if (hw_device_ctx_) {
        av_buffer_unref(&hw_device_ctx_);
        hw_device_ctx_ = nullptr;
      }
      using_hw_ = false;
      active_hw_backend_ = "software";
      rc = avcodec_open2(codec_.get(), decoder, nullptr);
    }
    if (rc < 0) {
      *error = "avcodec_open2 failed: " + lmflow::ffmpeg::AvError(rc);
      return false;
    }

    width_ = codec_->width;
    height_ = codec_->height;
    time_base_ = (stream->time_base.num > 0 && stream->time_base.den > 0)
                     ? stream->time_base
                     : AVRational{1, 1000000};
    AVRational rate = stream->avg_frame_rate;
    if (rate.num <= 0 || rate.den <= 0) rate = stream->r_frame_rate;
    if (rate.num > 0 && rate.den > 0) {
      fps_num_ = rate.num;
      fps_den_ = rate.den;
    }
    return true;
  }

  bool NextAvFrame(lmflow::ffmpeg::FramePtr* out_frame, bool* eof, std::string* error) {
    *eof = false;
    lmflow::ffmpeg::FramePtr frame(av_frame_alloc());
    lmflow::ffmpeg::PacketPtr pkt(av_packet_alloc());
    if (!frame || !pkt) {
      *error = "failed to allocate AVFrame/AVPacket";
      return false;
    }
    for (;;) {
      int rc = avcodec_receive_frame(codec_.get(), frame.get());
      if (rc == 0) {
        if (frame->width > 0) width_ = frame->width;
        if (frame->height > 0) height_ = frame->height;
        *out_frame = std::move(frame);
        return true;
      }
      if (rc == AVERROR_EOF) {
        *eof = true;
        return true;
      }
      if (rc != AVERROR(EAGAIN)) {
        *error = "avcodec_receive_frame failed: " + lmflow::ffmpeg::AvError(rc);
        return false;
      }
      if (flushed_) {
        *eof = true;
        return true;
      }
      for (;;) {
        rc = av_read_frame(format_.get(), pkt.get());
        if (rc == AVERROR_EOF) {
          flushed_ = true;
          rc = avcodec_send_packet(codec_.get(), nullptr);
          if (rc < 0 && rc != AVERROR_EOF) {
            *error = "avcodec_send_packet(flush) failed: " + lmflow::ffmpeg::AvError(rc);
            return false;
          }
          break;
        }
        if (rc < 0) {
          *error = "av_read_frame failed: " + lmflow::ffmpeg::AvError(rc);
          return false;
        }
        if (pkt->stream_index != stream_index_) {
          av_packet_unref(pkt.get());
          continue;
        }
        rc = avcodec_send_packet(codec_.get(), pkt.get());
        av_packet_unref(pkt.get());
        if (rc < 0) {
          *error = "avcodec_send_packet failed: " + lmflow::ffmpeg::AvError(rc);
          return false;
        }
        break;
      }
    }
  }

  std::string path_;
  std::string hw_device_opt_ = "auto";
  std::string device_node_;
  std::string pixel_format_opt_ = "auto";
  bool require_hw_ = false;
  int64_t max_frames_ = 0;

  lmflow::ffmpeg::FormatContextPtr format_;
  lmflow::ffmpeg::CodecContextPtr codec_;
  AVBufferRef* hw_device_ctx_ = nullptr;
  HwDecodeContext hw_state_{};
  int stream_index_ = -1;
  int width_ = 0;
  int height_ = 0;
  int fps_num_ = 30;
  int fps_den_ = 1;
  AVRational time_base_{1, 1000000};
  lmflow::ffmpeg::VideoTimestampTracker timestamp_tracker_;
  bool using_hw_ = false;
  std::string active_hw_backend_ = "software";
  bool flushed_ = false;
  bool done_ = false;
  int64_t frames_emitted_ = 0;
};

}  // namespace

LMFLOW_REGISTER_GPU_BUFFER_TYPE()
namespace {
lmflow::KernelRegistration<VideoDecodeHwKernel> g_register_VideoDecodeHwKernel("VideoDecodeHw");
}  // namespace
