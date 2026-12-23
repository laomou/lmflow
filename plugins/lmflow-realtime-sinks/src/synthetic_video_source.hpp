#pragma once

#include <lmflow/flow.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace lmflow_rt {

class SyntheticVideoSourceKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    if (c.NumInputs() != 0 || c.NumOutputs() != 1) {
      throw std::invalid_argument("SyntheticVideoSource expects 0 inputs and 1 output");
    }
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& ctx) override {
    width_ = static_cast<int>(ctx.OptionI64("width", 320));
    height_ = static_cast<int>(ctx.OptionI64("height", 180));
    max_frames_ = static_cast<int>(ctx.OptionI64("max_frames", 30));
    realtime_pace_ = ctx.OptionBool("realtime_pace", false);

    if (width_ < 16 || width_ > 4096 || height_ < 16 || height_ > 4096) {
      return ctx.Fail("SyntheticVideoSource: width/height must be in [16, 4096]");
    }
    return ApplyLiveOptions(ctx);
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    frames_emitted_ = 0;
    next_ts_us_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& ctx) override {
    return ApplyLiveOptions(ctx);
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    if (max_frames_ > 0 && frames_emitted_ >= max_frames_) {
      ctx.SourceDone();
      return lmflow::Status::Ok();
    }

    int64_t shape[3] = {height_, width_, 3};
    LMFlowBuffer buf{};
    auto pkt = lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &buf);
    auto* px = static_cast<uint8_t*>(buf.data);

    const int bar_x = (frames_emitted_ * phase_step_) % width_;
    const int bar_w = std::max(8, width_ / 12);

    for (int y = 0; y < height_; ++y) {
      const uint8_t gy = static_cast<uint8_t>((y * 200) / std::max(1, height_));
      for (int x = 0; x < width_; ++x) {
        uint8_t r = static_cast<uint8_t>((x * 220) / std::max(1, width_));
        uint8_t g = gy;
        uint8_t b = static_cast<uint8_t>(220 - r / 2);
        const int dx = (x - bar_x + width_) % width_;
        if (dx < bar_w) {
          r = static_cast<uint8_t>(accent_r_);
          g = static_cast<uint8_t>(accent_g_);
          b = static_cast<uint8_t>(accent_b_);
        }
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width_) +
                            static_cast<size_t>(x)) * 3;
        px[idx + 0] = r;
        px[idx + 1] = g;
        px[idx + 2] = b;
      }
    }

    pkt.SetMetadata("video.width", static_cast<int64_t>(width_));
    pkt.SetMetadata("video.height", static_cast<int64_t>(height_));
    pkt.SetMetadata("video.pixel_format", "rgb8");

    const int64_t ts = next_ts_us_;
    const int64_t step_us = fps_ > 0.0 ? static_cast<int64_t>(1000000.0 / fps_) : 33333;
    next_ts_us_ += std::max<int64_t>(1, step_us);
    ++frames_emitted_;

    ctx.Emit(0, std::move(pkt).At(ts));
    ctx.CounterAdd("synthetic_video.frames_emitted", 1);

    if (max_frames_ > 0 && frames_emitted_ >= max_frames_) {
      ctx.SourceDone();
      return lmflow::Status::Ok();
    }
    if (realtime_pace_ && fps_ > 0.0) {
      const uint64_t delay_ms = std::max<uint64_t>(1, static_cast<uint64_t>(1000.0 / fps_));
      ctx.SourceYield(delay_ms);
    }
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status ApplyLiveOptions(lmflow::Context& ctx) {
    const double fps = ctx.OptionF64("fps", 15.0);
    if (!(fps >= 0.0 && fps <= 240.0)) {
      return ctx.Fail("SyntheticVideoSource: fps must be in [0, 240]");
    }
    const int step = static_cast<int>(ctx.OptionI64("phase_step", 12));
    if (step < 0 || step > 512) {
      return ctx.Fail("SyntheticVideoSource: phase_step must be in [0, 512]");
    }
    fps_ = fps;
    phase_step_ = step;
    accent_r_ = std::clamp<int>(static_cast<int>(ctx.OptionI64("accent_r", 255)), 0, 255);
    accent_g_ = std::clamp<int>(static_cast<int>(ctx.OptionI64("accent_g", 210)), 0, 255);
    accent_b_ = std::clamp<int>(static_cast<int>(ctx.OptionI64("accent_b", 60)), 0, 255);
    return lmflow::Status::Ok();
  }

  int width_ = 320;
  int height_ = 180;
  int max_frames_ = 30;
  bool realtime_pace_ = false;
  double fps_ = 15.0;
  int phase_step_ = 12;
  int accent_r_ = 255;
  int accent_g_ = 210;
  int accent_b_ = 60;

  int frames_emitted_ = 0;
  int64_t next_ts_us_ = 0;
};

}  // namespace lmflow_rt
