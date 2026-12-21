// video_ffmpeg.hpp — shared RGB24 decode/encode helpers for optional video kernels.
#ifndef LMFLOW_CPP_KERNELS_FFMPEG_VIDEO_FFMPEG_HPP_
#define LMFLOW_CPP_KERNELS_FFMPEG_VIDEO_FFMPEG_HPP_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "ffmpeg_common.hpp"

namespace lmflow::ffmpeg {

struct VideoFrame {
  std::vector<uint8_t> rgb;  // packed RGB24
  int width = 0;
  int height = 0;
  int fps_num = 30;
  int fps_den = 1;
  int64_t timestamp_us = 0;
};

inline int64_t NominalVideoFrameDurationUs(int fps_num, int fps_den) {
  if (fps_num <= 0 || fps_den <= 0) return 0;
  return std::max<int64_t>(
      1, av_rescale_q(1, AVRational{fps_den, fps_num},
                      AVRational{1, 1000000}));
}

// Decoder timestamps are allowed to be absent on the first frame (common for
// live devices). Start that timeline at zero instead of LMFLOW_TS_UNSET, then
// advance by the nominal frame duration until a real timestamp appears.
struct VideoTimestampTracker {
  int64_t fallback_us = 0;

  int64_t Next(int64_t timestamp, const AVRational& time_base, int fps_num,
               int fps_den) {
    const int64_t timestamp_us = TimestampUs(timestamp, time_base, fallback_us);
    fallback_us = NextFallbackTimestampUs(
        timestamp_us, NominalVideoFrameDurationUs(fps_num, fps_den));
    return timestamp_us;
  }
};

// Encoders may emit a packet for an older input frame after a lookahead delay.
// Recover that frame's duration from its own PTS instead of using the duration
// of the frame most recently submitted to the codec.
inline int64_t VideoPacketDurationUs(const std::vector<VideoFrame>& frames,
                                     int64_t timestamp_origin_us,
                                     int64_t nominal_duration_us,
                                     int64_t packet_pts_us) {
  if (frames.empty()) return 0;
  const auto after = std::upper_bound(
      frames.begin(), frames.end(), packet_pts_us,
      [timestamp_origin_us](int64_t pts, const VideoFrame& frame) {
        return pts < frame.timestamp_us - timestamp_origin_us;
      });
  const size_t index = after == frames.begin()
                           ? 0
                           : static_cast<size_t>(after - frames.begin() - 1);
  if (index + 1 < frames.size())
    return frames[index + 1].timestamp_us - frames[index].timestamp_us;
  return nominal_duration_us;
}

inline bool ExtractVideoPacket(const lmflow::Packet& packet, VideoFrame* frame,
                               std::string* error) {
  LMFlowBuffer buffer{};
  if (!packet.AsBuffer(&buffer)) {
    if (error) *error = "video input must be a BUFFER packet";
    return false;
  }
  if (buffer.device != LMFLOW_DEVICE_CPU) {
    if (error) *error = "video BUFFER must reside on CPU";
    return false;
  }
  if (buffer.ndim != 3 || buffer.dtype != LMFLOW_DTYPE_U8 || !buffer.data ||
      buffer.shape[0] <= 0 || buffer.shape[1] <= 0 || buffer.shape[2] != 3 ||
      buffer.strides[0] < 0 || buffer.strides[1] < 0 || buffer.strides[2] <= 0) {
    if (error) *error = "video BUFFER must be U8 with shape [height, width, 3]";
    return false;
  }
  int width = 0;
  int height = 0;
  int fps_num = 0;
  int fps_den = 0;
  if (!ReadVideoMetadata(packet, &width, &height, &fps_num, &fps_den) ||
      width != buffer.shape[1] || height != buffer.shape[0]) {
    if (error) *error = "video BUFFER metadata is missing or inconsistent";
    return false;
  }
  const size_t row_bytes = static_cast<size_t>(width) * 3;
  uint64_t source_row_bytes = 0;
  uint64_t source_extent = 0;
  uint64_t output_bytes = 0;
  const uint64_t channel_extent =
      2 * static_cast<uint64_t>(buffer.strides[2]) + 1;
  if (!CheckedMultiplyAdd(static_cast<uint64_t>(width - 1),
                          static_cast<uint64_t>(buffer.strides[1]),
                          channel_extent, &source_row_bytes) ||
      !CheckedMultiplyAdd(static_cast<uint64_t>(height - 1),
                          static_cast<uint64_t>(buffer.strides[0]),
                          source_row_bytes, &source_extent) ||
      !CheckedMultiplyAdd(static_cast<uint64_t>(height - 1), row_bytes, row_bytes,
                          &output_bytes) ||
      source_extent > std::numeric_limits<size_t>::max() ||
      output_bytes > std::numeric_limits<size_t>::max()) {
    if (error) *error = "video BUFFER is too large";
    return false;
  }
  frame->rgb.resize(static_cast<size_t>(output_bytes));
  const auto* base = static_cast<const uint8_t*>(buffer.data);
  for (int y = 0; y < height; ++y) {
    const auto* row = base + static_cast<size_t>(y) *
                               static_cast<size_t>(buffer.strides[0]);
    auto* output = frame->rgb.data() + static_cast<size_t>(y) * row_bytes;
    if (buffer.strides[1] == 3 && buffer.strides[2] == 1) {
      std::memcpy(output, row, row_bytes);
      continue;
    }
    for (int x = 0; x < width; ++x) {
      for (int channel = 0; channel < 3; ++channel) {
        output[static_cast<size_t>(x) * 3 + static_cast<size_t>(channel)] =
            row[static_cast<size_t>(x) *
                    static_cast<size_t>(buffer.strides[1]) +
                static_cast<size_t>(channel) *
                    static_cast<size_t>(buffer.strides[2])];
      }
    }
  }
  frame->width = width;
  frame->height = height;
  frame->fps_num = fps_num;
  frame->fps_den = fps_den;
  const int64_t timestamp = packet.Timestamp();
  frame->timestamp_us = timestamp >= 0 ? timestamp : 0;
  return true;
}

inline lmflow::Packet MakeVideoPacket(const VideoFrame& frame) {
  if (frame.width <= 0 || frame.height <= 0 ||
      frame.rgb.size() != static_cast<size_t>(frame.width) * frame.height * 3) {
    return {};
  }
  const int64_t shape[3] = {frame.height, frame.width, 3};
  LMFlowBuffer buffer{};
  lmflow::Packet packet =
      lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &buffer);
  if (packet.IsEmpty()) return {};
  if (buffer.data) std::memcpy(buffer.data, frame.rgb.data(), frame.rgb.size());
  SetVideoMetadata(packet, frame.width, frame.height, frame.fps_num, frame.fps_den);
  packet.At(frame.timestamp_us);
  return packet;
}

class VideoDecoder {
 public:
  ~VideoDecoder() { Close(); }

  void Close() {
    // Destroy codec and format before memory_: format_->pb borrows memory_'s AVIOContext.
    scaler_.reset();
    codec_.reset();
    format_.reset();
    memory_.reset();
    stream_index_ = -1;
    width_ = 0;
    height_ = 0;
    fps_num_ = 30;
    fps_den_ = 1;
    input_format_ = -1;
    timestamp_tracker_ = VideoTimestampTracker{};
    eof_ = false;
  }

  bool OpenMemory(const std::vector<uint8_t>& bytes, std::string* error,
                  AVCodecID expected_codec = AV_CODEC_ID_NONE) {
    Close();
    memory_ = std::make_unique<MemoryInput>(bytes);
    AVFormatContext* format = nullptr;
    if (!memory_->Open(&format, error)) {
      Close();
      return false;
    }
    format_.reset(format);
    if (!OpenCodec(error, expected_codec)) {
      Close();
      return false;
    }
    return true;
  }

  bool OpenDevice(const char* input_format, const char* path, std::string* error) {
    Close();
    AVFormatContext* format = nullptr;
    if (!OpenInputDevice(input_format, path, &format, error)) return false;
    format_.reset(format);
    if (!OpenCodec(error)) {
      Close();
      return false;
    }
    return true;
  }

  bool NextFrame(VideoFrame* output, bool* eof, std::string* error) {
    if (eof_) {
      *eof = true;
      return true;
    }
    for (;;) {
      FramePtr frame(av_frame_alloc());
      if (!frame) {
        if (error) *error = "av_frame_alloc failed";
        return false;
      }
      int result = avcodec_receive_frame(codec_.get(), frame.get());
      if (result == 0) return ConvertFrame(frame.get(), output, error);
      if (result == AVERROR_EOF) {
        eof_ = true;
        *eof = true;
        return true;
      }
      if (result != AVERROR(EAGAIN)) {
        if (error) *error = "avcodec_receive_frame failed: " + AvError(result);
        return false;
      }

      PacketPtr packet(av_packet_alloc());
      if (!packet) {
        if (error) *error = "av_packet_alloc failed";
        return false;
      }
      result = av_read_frame(format_.get(), packet.get());
      if (result < 0) {
        if (result != AVERROR_EOF) {
          if (error) *error = "av_read_frame failed: " + AvError(result);
          return false;
        }
        result = avcodec_send_packet(codec_.get(), nullptr);
        if (result < 0) {
          if (error) *error = "avcodec_send_packet(flush) failed: " + AvError(result);
          return false;
        }
        continue;
      }
      if (packet->stream_index != stream_index_) continue;
      result = avcodec_send_packet(codec_.get(), packet.get());
      if (result < 0) {
        if (error) *error = "avcodec_send_packet failed: " + AvError(result);
        return false;
      }
    }
  }

 private:
  bool OpenCodec(std::string* error,
                 AVCodecID expected_codec = AV_CODEC_ID_NONE) {
    eof_ = false;
    scaler_.reset();
    input_format_ = -1;
    stream_index_ = av_find_best_stream(format_.get(), AVMEDIA_TYPE_VIDEO, -1, -1,
                                        nullptr, 0);
    if (stream_index_ < 0) {
      if (error) *error = "no video stream found";
      return false;
    }
    AVStream* stream = format_->streams[stream_index_];
    if (expected_codec != AV_CODEC_ID_NONE &&
        stream->codecpar->codec_id != expected_codec) {
      if (error) *error = "input video codec does not match decoder";
      return false;
    }
    const AVCodec* codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (!codec) {
      if (error) *error = "video decoder not found";
      return false;
    }
    codec_ = CodecContextPtr(avcodec_alloc_context3(codec));
    if (!codec_ ||
        avcodec_parameters_to_context(codec_.get(), stream->codecpar) < 0 ||
        avcodec_open2(codec_.get(), codec, nullptr) < 0) {
      if (error) *error = "failed to open video decoder";
      return false;
    }
    if (codec_->width <= 0 || codec_->height <= 0) {
      if (error) *error = "invalid video stream dimensions";
      return false;
    }
    width_ = codec_->width;
    height_ = codec_->height;
    fps_num_ = stream->avg_frame_rate.num;
    fps_den_ = stream->avg_frame_rate.den;
    if (fps_num_ <= 0 || fps_den_ <= 0) {
      fps_num_ = stream->r_frame_rate.num;
      fps_den_ = stream->r_frame_rate.den;
    }
    if (fps_num_ <= 0 || fps_den_ <= 0) {
      fps_num_ = 30;
      fps_den_ = 1;
    }
    stream_time_base_ = stream->time_base;
    timestamp_tracker_ = VideoTimestampTracker{};
    return true;
  }

  bool ConvertFrame(AVFrame* frame, VideoFrame* output, std::string* error) {
    if (frame->width <= 0 || frame->height <= 0) {
      if (error) *error = "invalid decoded video frame dimensions";
      return false;
    }
    const AVPixelFormat format = static_cast<AVPixelFormat>(frame->format);
    if (!scaler_ || width_ != frame->width || height_ != frame->height ||
        input_format_ != format) {
      SwsContext* scaler = sws_getContext(
          frame->width, frame->height, format, frame->width, frame->height,
          AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
      if (!scaler) {
        if (error) *error = "sws_getContext(video decoder) failed";
        return false;
      }
      scaler_.reset(scaler);
      width_ = frame->width;
      height_ = frame->height;
      input_format_ = format;
    }
    if (width_ > std::numeric_limits<int>::max() / 3) {
      if (error) *error = "decoded video frame is too wide";
      return false;
    }
    output->rgb.resize(static_cast<size_t>(width_) * height_ * 3);
    uint8_t* output_planes[4] = {output->rgb.data(), nullptr, nullptr, nullptr};
    const int output_strides[4] = {width_ * 3, 0, 0, 0};
    const int sliced = sws_scale(scaler_.get(), frame->data, frame->linesize, 0,
                                 frame->height, output_planes, output_strides);
    if (sliced != frame->height) {
      if (error) *error = "sws_scale(video decoder) failed";
      return false;
    }
    output->width = width_;
    output->height = height_;
    output->fps_num = fps_num_;
    output->fps_den = fps_den_;
    output->timestamp_us = timestamp_tracker_.Next(
        frame->best_effort_timestamp, stream_time_base_, fps_num_, fps_den_);
    return true;
  }

  std::unique_ptr<MemoryInput> memory_;
  FormatContextPtr format_;
  CodecContextPtr codec_;
  SwsContextPtr scaler_;
  int stream_index_ = -1;
  int width_ = 0;
  int height_ = 0;
  int fps_num_ = 30;
  int fps_den_ = 1;
  int input_format_ = -1;
  VideoTimestampTracker timestamp_tracker_;
  AVRational stream_time_base_{1, 1000000};
  bool eof_ = false;
};

class VideoEncoder {
 public:
  VideoEncoder(AVCodecID codec_id, const char* format_name)
      : codec_id_(codec_id), format_name_(format_name) {}
  ~VideoEncoder() = default;

  bool AddFrame(const VideoFrame& frame, std::string* error) {
    if (frame.width <= 0 || frame.height <= 0 || frame.fps_num <= 0 ||
        frame.fps_den <= 0 ||
        frame.width > std::numeric_limits<int>::max() / 3 ||
        frame.rgb.size() !=
            static_cast<size_t>(frame.width) * frame.height * 3) {
      if (error) *error = "invalid RGB24 video frame";
      return false;
    }
    if ((frame.width & 1) || (frame.height & 1)) {
      if (error) *error = "H.264/H.265 encoding requires even width and height";
      return false;
    }
    if (frame.timestamp_us < 0) {
      if (error) *error = "video frame timestamps must be non-negative";
      return false;
    }
    if (!frames_.empty() && frame.timestamp_us <= frames_.back().timestamp_us) {
      if (error) *error = "video frame timestamps must be strictly increasing";
      return false;
    }
    if (width_ == 0) {
      width_ = frame.width;
      height_ = frame.height;
      fps_num_ = frame.fps_num;
      fps_den_ = frame.fps_den;
    } else if (width_ != frame.width || height_ != frame.height ||
               fps_num_ != frame.fps_num || fps_den_ != frame.fps_den) {
      if (error) *error = "video dimensions/fps changed within one stream";
      return false;
    }
    frames_.push_back(frame);
    return true;
  }

  bool Finish(std::vector<uint8_t>* output, std::string* error) {
    if (frames_.empty()) {
      if (error) *error = "cannot encode an empty video stream";
      return false;
    }
    const AVCodec* codec = avcodec_find_encoder_by_name(
        codec_id_ == AV_CODEC_ID_H264 ? "libx264" : "libx265");
    if (!codec) codec = avcodec_find_encoder(codec_id_);
    if (!codec) {
      if (error) *error = "H.264/H.265 encoder not found in this FFmpeg build";
      return false;
    }
    MemoryOutput memory;
    if (!memory.Open(format_name_, error)) return false;
    AVFormatContext* format = memory.context();
    AVStream* stream = avformat_new_stream(format, nullptr);
    if (!stream) {
      if (error) *error = "avformat_new_stream failed";
      return false;
    }
    CodecContextPtr context(avcodec_alloc_context3(codec));
    if (!context) {
      if (error) *error = "avcodec_alloc_context3 failed";
      return false;
    }
    context->width = width_;
    context->height = height_;
    context->pix_fmt = AV_PIX_FMT_YUV420P;
    // Microsecond PTS preserves variable frame spacing. fps remains metadata for
    // the nominal duration of the final frame.
    context->time_base = AVRational{1, 1000000};
    context->framerate = AVRational{fps_num_, fps_den_};
    context->bit_rate = 4000000;
    context->gop_size = 12;
    context->max_b_frames = 0;
    if (format->oformat->flags & AVFMT_GLOBALHEADER)
      context->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    av_opt_set(context->priv_data, "preset", "medium", 0);
    int result = avcodec_open2(context.get(), codec, nullptr);
    if (result < 0) {
      if (error) *error = "avcodec_open2(video encoder) failed: " + AvError(result);
      return false;
    }
    result = avcodec_parameters_from_context(stream->codecpar, context.get());
    if (result < 0) {
      if (error) *error = "avcodec_parameters_from_context failed: " + AvError(result);
      return false;
    }
    stream->time_base = context->time_base;
    stream->avg_frame_rate = context->framerate;
    result = avformat_write_header(format, nullptr);
    if (result < 0) {
      if (error) *error = "avformat_write_header failed: " + AvError(result);
      return false;
    }

    SwsContext* scaler = sws_getContext(
        width_, height_, AV_PIX_FMT_RGB24, width_, height_, AV_PIX_FMT_YUV420P,
        SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!scaler) {
      if (error) *error = "sws_getContext(video encoder) failed";
      return false;
    }
    SwsContextPtr scaler_ptr(scaler);
    FramePtr frame(av_frame_alloc());
    if (!frame) {
      if (error) *error = "av_frame_alloc failed";
      return false;
    }
    frame->format = context->pix_fmt;
    frame->width = width_;
    frame->height = height_;
    result = av_frame_get_buffer(frame.get(), 0);
    if (result < 0) {
      if (error) *error = "av_frame_get_buffer failed: " + AvError(result);
      return false;
    }

    const int64_t timestamp_origin_us = frames_.front().timestamp_us;
    const int64_t nominal_duration_us =
        NominalVideoFrameDurationUs(fps_num_, fps_den_);
    for (size_t index = 0; index < frames_.size(); ++index) {
      const VideoFrame& input = frames_[index];
      const int64_t pts_us = input.timestamp_us - timestamp_origin_us;
      const int64_t duration_us =
          index + 1 < frames_.size()
              ? frames_[index + 1].timestamp_us - input.timestamp_us
              : nominal_duration_us;
      if (duration_us <= 0 ||
          pts_us > std::numeric_limits<int64_t>::max() - duration_us) {
        if (error) *error = "video frame timestamps cannot be represented";
        return false;
      }
      result = av_frame_make_writable(frame.get());
      if (result < 0) {
        if (error) *error = "av_frame_make_writable failed: " + AvError(result);
        return false;
      }
      const uint8_t* input_planes[4] = {input.rgb.data(), nullptr, nullptr, nullptr};
      const int input_strides[4] = {width_ * 3, 0, 0, 0};
      const int sliced = sws_scale(
          scaler_ptr.get(), input_planes, input_strides, 0, height_,
          frame->data, frame->linesize);
      if (sliced != height_) {
        if (error) *error = "sws_scale(video encoder) failed";
        return false;
      }
      frame->pts = pts_us;
      // AVFrame::duration is an int, while packet durations below retain the
      // full int64 microsecond gap.
      frame->duration = static_cast<int>(
          std::min<int64_t>(duration_us, std::numeric_limits<int>::max()));
      if (!SendFrame(frame.get(), context.get(), format, stream,
                     timestamp_origin_us, nominal_duration_us, error)) {
        return false;
      }
    }
    if (!SendFrame(nullptr, context.get(), format, stream, timestamp_origin_us,
                   nominal_duration_us, error))
      return false;
    result = av_write_trailer(format);
    if (result < 0) {
      if (error) *error = "av_write_trailer failed: " + AvError(result);
      return false;
    }
    return memory.Finish(output, error);
  }

 private:
  bool SendFrame(AVFrame* frame, AVCodecContext* codec, AVFormatContext* format,
                 AVStream* stream, int64_t timestamp_origin_us,
                 int64_t nominal_duration_us, std::string* error) {
    int result = avcodec_send_frame(codec, frame);
    if (result < 0) {
      if (error) *error = "avcodec_send_frame failed: " + AvError(result);
      return false;
    }
    for (;;) {
      PacketPtr packet(av_packet_alloc());
      if (!packet) {
        if (error) *error = "av_packet_alloc failed";
        return false;
      }
      result = avcodec_receive_packet(codec, packet.get());
      if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) return true;
      if (result < 0) {
        if (error) *error = "avcodec_receive_packet failed: " + AvError(result);
        return false;
      }
      int64_t packet_pts_us = packet->pts;
      if (packet_pts_us != AV_NOPTS_VALUE)
        packet_pts_us = av_rescale_q(packet_pts_us, codec->time_base,
                                    AVRational{1, 1000000});
      const int64_t duration_us =
          packet_pts_us == AV_NOPTS_VALUE
              ? nominal_duration_us
              : VideoPacketDurationUs(frames_, timestamp_origin_us,
                                      nominal_duration_us, packet_pts_us);
      av_packet_rescale_ts(packet.get(), codec->time_base, stream->time_base);
      packet->duration =
          av_rescale_q(duration_us, AVRational{1, 1000000}, stream->time_base);
      packet->stream_index = stream->index;
      result = av_interleaved_write_frame(format, packet.get());
      if (result < 0) {
        if (error) *error = "av_interleaved_write_frame failed: " + AvError(result);
        return false;
      }
    }
  }

  AVCodecID codec_id_;
  const char* format_name_;
  int width_ = 0;
  int height_ = 0;
  int fps_num_ = 30;
  int fps_den_ = 1;
  std::vector<VideoFrame> frames_;
};

}  // namespace lmflow::ffmpeg

#endif  // LMFLOW_CPP_KERNELS_FFMPEG_VIDEO_FFMPEG_HPP_
