# FFmpeg audio/video examples

These graphs use the optional C++ kernels under `lmflow/cpp/kernels/audio` and
`lmflow/cpp/kernels/video`. FFmpeg is **not vendored**: native builds require FFmpeg
5.1 or newer on the build host. Native CLI plugins require the exact FFmpeg shared-library
ABI majors recorded in the release archive's `FFMPEG-ABI.txt` at runtime; Python plugin
builds use FFmpeg 7.x and a separate runtime loader.

## Build

The default build remains FFmpeg-free. CLI builds always load the 26 base/image C++
kernels from `liblmflow_cpp_plugin`; the CLI executable itself contains only Rust
`FileSource`/`FileSink`.

### FFmpeg plugin pack

Build the media operators as separate loadable plugins while keeping the CLI
itself FFmpeg-free:

```bash
# Linux (Debian/Ubuntu)
sudo apt install ffmpeg libavformat-dev libavcodec-dev libavdevice-dev \
  libswresample-dev libswscale-dev pkg-config
cmake -B build-plugins -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_FFMPEG_PLUGINS=ON -DLMFLOW_BUILD_CLI=ON
cmake --build build-plugins
cmake --install build-plugins --prefix /opt/lmflow
/opt/lmflow/bin/lmflow kernels --json
```

This installs `liblmflow_cpp_plugin`, `liblmflow_audio_plugin`, and
`liblmflow_video_plugin` (platform suffixes vary) under `bin/kernels/`. The CLI
discovers them next to the executable. `LMFLOW_BUILD_FFMPEG_PLUGINS` requires at least
one enabled plugin host (`LMFLOW_BUILD_CLI` or `LMFLOW_BUILD_PYTHON`).

The test build adds `ffmpeg_graph_test`, `ffmpeg_plugin_fixture`, and
`ffmpeg_plugin_cli`; the latter runs real WAV/MP3 and H.264/H.265 conversions
through the installed-layout CLI and plugin pack:

```bash
ctest --test-dir build-plugins -R 'ffmpeg_(graph_test|plugin_fixture|plugin_cli)' --output-on-failure
```

### Windows (MSVC)

Download an FFmpeg 7.1.x shared development archive containing `include/`, `lib/`, and `bin/`
(for example `ffmpeg-7.1.1-full_build-shared.zip` from GyanD/codexffmpeg, or install
`ffmpeg:x64-windows` via vcpkg), extract it, and pass its root via `LMFLOW_FFMPEG_ROOT`:

```powershell
$ffmpegRoot = "C:\deps\ffmpeg-7.1.1-full_build-shared"

# 1. Native CLI + FFmpeg plugins (MSVC)
cmake -S . -B build-plugins -A x64 `
  -DLMFLOW_BUILD_SHARED_LIBS=OFF `
  -DLMFLOW_BUILD_CLI=ON `
  -DLMFLOW_BUILD_FFMPEG_PLUGINS=ON `
  "-DLMFLOW_FFMPEG_ROOT=$ffmpegRoot"
cmake --build build-plugins --config Release --parallel
ctest --test-dir build-plugins -C Release `
  -R "ffmpeg_(graph_test|plugin_fixture|plugin_video_fixture|plugin_cli)" `
  --output-on-failure

# 2. Installed CLI runtime: place FFmpeg *.dll next to lmflow.exe (or in bin/kernels/ or PATH)
cmake --install build-plugins --config Release --prefix C:\opt\lmflow
Copy-Item "$ffmpegRoot\bin\*.dll" C:\opt\lmflow\bin\
C:\opt\lmflow\bin\lmflow.exe kernels --json
```

## Python wheels and runtime plugins

Linux, macOS, and Windows builds support the eleven media operators as optional runtime plugins
without redistributing FFmpeg binaries. Install a compatible FFmpeg 7.x shared runtime with the
codecs used by your graphs (including `libx264`, `libx265`, and `libmp3lame` for the bundled
encoding tests):

```bash
# Debian/Ubuntu: choose a package source that provides FFmpeg 7.x.
sudo apt install ffmpeg
# macOS
brew install ffmpeg
```

```powershell
# Windows (PowerShell): build the Python package against FFmpeg 7.x headers
$env:LMFLOW_FFMPEG_ROOT = "C:\deps\ffmpeg-7.1.1-full_build-shared"
python -m pip install -v .

# At runtime, expose the FFmpeg 7.x DLL directory via LMFLOW_FFMPEG_LIBRARY_DIR,
# PATH, or os.add_dll_directory():
$env:LMFLOW_FFMPEG_LIBRARY_DIR = "C:\deps\ffmpeg-7.1.1-full_build-shared\bin"
python -c "import lmflow; print(lmflow.has_ffmpeg_kernels(), lmflow.ffmpeg_kernel_load_error())"
```

For a nonstandard library location on any platform, set `LMFLOW_FFMPEG_LIBRARY_DIR` before
importing (`:`-separated on Linux/macOS, `;`-separated on Windows):

```python
import lmflow

if lmflow.has_ffmpeg_kernels():
    print("media kernels ready")
else:
    print(lmflow.ffmpeg_kernel_load_error())
```

Missing or incompatible FFmpeg does not prevent importing the base package.
`LMFLOW_DISABLE_FFMPEG_KERNELS=1` skips plugin loading. To build the plugins from source,
configure with `LMFLOW_BUILD_PYTHON=ON LMFLOW_BUILD_FFMPEG_PLUGINS=ON` and FFmpeg 7.x
development files visible to `pkg-config` (Linux/macOS) or `LMFLOW_FFMPEG_ROOT` (Windows).
The resulting extension and plugins have no link-time FFmpeg dependency.

## Release binaries and runtime dependencies

GitHub Releases provide `lmflow-<version>-linux-x86_64-ffmpeg.tar.gz` and
`lmflow-<version>-macos-arm64-ffmpeg.tar.gz` desktop SDK archives with all 11
audio/video kernels in the plugin pack under `bin/kernels/`, not statically in
`bin/lmflow`. Keep that directory beside the executable when copying or moving the
archive. The archives do not bundle FFmpeg. Inspect `FFMPEG-ABI.txt` at the archive root
before installing runtime packages: it records the build-time versions and the exact shared-library
ABI majors required by the audio and video plugins. FFmpeg 5.1+ is only the build minimum; a different
runtime ABI major is not guaranteed to be compatible. For example, the v0.4.1 Linux FFmpeg archive
requires `libavdevice.so.62`, `libavformat.so.62`, `libavcodec.so.62`, `libavutil.so.60`,
`libswresample.so.6`, and `libswscale.so.9`.

```bash
# Choose a package source or FFmpeg build that supplies the manifest's exact ABI majors.
# Debian/Ubuntu packages are suitable only when their versions match the manifest.
sudo apt install ffmpeg

# Likewise, verify the Homebrew FFmpeg formula before installing it on macOS.
brew install ffmpeg
```

After extraction, put the archive's `bin` directory on `PATH`, inspect `FFMPEG-ABI.txt`, and verify
the kernel inventory with `lmflow kernels --json`. For local source builds, use `readelf -d` or
`otool -L` on the installed plugins to identify their required ABI majors; the release manifest is
generated by `.github/scripts/write_ffmpeg_abi_manifest.sh` during release packaging.

When `LMFLOW_BUILD_TESTS=ON`, the build also adds `ffmpeg_graph_test`. It
generates its own WAV and H.264 fixtures, runs the file-read/decode/encode/file-write
graphs, and verifies the results without requiring the `ffmpeg` executable:

```bash
ctest --test-dir build -R ffmpeg_graph_test --output-on-failure
```

The H.264/H.265 portion is skipped when the system FFmpeg does not provide
`libx264` and `libx265`.

## Packet formats

- Audio PCM: `BUFFER`, F32, shape `[frames, channels]`, interleaved.
- Video: `BUFFER`, U8, shape `[height, width, 3]`, packed RGB24.
- Encoded/file data: `BYTES`.

Audio metadata keys are `audio.sample_rate`, `audio.channels`, and
`audio.sample_format=f32`. Video metadata keys are `video.width`,
`video.height`, `video.fps_num`, `video.fps_den`, and
`video.pixel_format=rgb24`.

### Timestamp semantics

`AudioEncode` concatenates PCM samples in arrival order. Input packet timestamps,
gaps, overlaps, and nonzero timeline origins are not preserved; the encoded audio
timeline starts at zero. MP3 encoder delay and padding can make decoded timestamps
start after zero and extend the duration beyond the input sample count.

`VideoEncode` preserves input presentation timing. It normalizes the first frame to
PTS zero and keeps each subsequent frame's `timestamp_us` gap, so variable-frame-rate
or timestamp-gapped input remains variable-frame-rate output. Frame timestamps must
be non-negative and strictly increasing; duplicate or decreasing timestamps are
rejected. `video.fps_num` / `video.fps_den` remains stream rate metadata and supplies
the nominal duration of the final frame.

## Run

Run from this directory, or use absolute paths. Unlike `FileSource` and
`FileSink`, the FFmpeg file kernels resolve relative paths against the process
working directory.

```bash
# Record five seconds from the default ALSA device.
lmflow run audio_capture_mp3.yaml -- \
  device=default input_format=alsa duration_ms=5000 output=/tmp/recording.mp3

# Record five seconds from the default ALSA device as WAV.
lmflow run audio_capture_wav.yaml -- \
  device=default input_format=alsa duration_ms=5000 output=/tmp/recording.wav

# Transcode MP3 to WAV.
lmflow run audio_mp3_to_wav.yaml -- \
  input=/tmp/recording.mp3 output=/tmp/recording.wav

# Record 120 frames from /dev/video0 as H.264 in MP4.
lmflow run video_capture_h264.yaml -- \
  device=0 input_format=v4l2 duration_ms=0 max_frames=120 output=/tmp/video.mp4

# Record 120 frames from /dev/video0 as H.265 in MP4.
lmflow run video_capture_h265.yaml -- \
  device=0 input_format=v4l2 duration_ms=0 max_frames=120 output=/tmp/video.mp4

# Transcode H.264 to H.265.
lmflow run video_h264_to_h265.yaml -- \
  input=/tmp/input.mp4 output=/tmp/output.mp4

# Stream-copy H.264 video and MP3 audio into one MP4 without re-encoding.
lmflow run media_mux.yaml -- \
  video=/tmp/input.mp4 audio=/tmp/input.mp3 output=/tmp/muxed.mp4
```

Default capture input formats are ALSA/v4l2 on Linux, AVFoundation on macOS, and
DirectShow on Windows. Device path syntax is platform-specific.

## Limitations

- File readers load the complete file into memory.
- `MediaMux` buffers both complete input files and stream-copies their packets into MP4;
  it does not re-encode and both inputs are required.
- Decoders currently process one complete encoded byte packet and emit all frames.
- Encoders buffer the complete stream and emit one complete MP3/WAV/MP4 byte
  packet at normal close. This keeps WAV/MP4 muxing simple but uses memory
  proportional to the recording.
- H.264/H.265 output is MP4 with YUV420P; width and height must be even.
- `AudioDecode` and `VideoDecode` reject input whose codec or container does
  not match the selected `format`.
- Capture cancellation is cooperative. Use `duration_ms` or `max_frames` for
  bounded capture; a blocking device read can delay Ctrl-C shutdown.
