#include <lmflow/plugin.hpp>

#include "audio_capture_source.hpp"
#include "audio_playback_sink.hpp"
#include "mjpeg_http_sink.hpp"
#include "synthetic_video_source.hpp"

using AudioPlaybackSinkKernel = lmflow_rt::AudioPlaybackSinkKernel;
using AudioCaptureSourceKernel = lmflow_rt::AudioCaptureSourceKernel;
using MjpegHttpSinkKernel = lmflow_rt::MjpegHttpSinkKernel;
using SyntheticVideoSourceKernel = lmflow_rt::SyntheticVideoSourceKernel;

LMFLOW_REGISTER_KERNEL_AS(AudioPlaybackSinkKernel, "AudioPlaybackSink");
LMFLOW_REGISTER_KERNEL_AS(AudioCaptureSourceKernel, "AudioCaptureSource");
LMFLOW_REGISTER_KERNEL_AS(MjpegHttpSinkKernel, "MjpegHttpSink");
LMFLOW_REGISTER_KERNEL_AS(SyntheticVideoSourceKernel, "SyntheticVideoSource");

LMFLOW_DEFINE_KERNEL_PLUGIN()
