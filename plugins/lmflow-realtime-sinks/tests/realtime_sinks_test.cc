#include <lmflow/flow.hpp>

#include "audio_capture_source.hpp"
#include "audio_playback_sink.hpp"
#include "mjpeg_http_sink.hpp"
#include "synthetic_video_source.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

std::string HttpGet(int port, const std::string& path, size_t max_bytes = 256 * 1024) {
#if defined(_WIN32)
  (void)port;
  (void)path;
  (void)max_bytes;
  return "";
#else
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  timeval tv{};
  tv.tv_sec = 3;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
  CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  ssize_t sent = ::send(fd, req.data(), req.size(), 0);
  CHECK(sent == static_cast<ssize_t>(req.size()));

  std::string out;
  char buf[4096];
  while (out.size() < max_bytes) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
#endif
}

int ReadPortFile(const std::string& path) {
  for (int i = 0; i < 100; ++i) {
    std::ifstream in(path);
    int port = 0;
    if (in && (in >> port) && port > 0) return port;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return 0;
}

void TestAudioCaptureAndPlaybackWavRoundTrip() {
  const std::string wav_path = "/tmp/lmflow_rt_test_roundtrip.wav";
  std::remove(wav_path.c_str());

  const std::string yaml = R"(
nodes:
  - name: mic
    kernel: AudioCaptureSource
    output_ports: [pcm]
    options:
      backend: synthetic
      sample_rate: 16000
      channels: 1
      chunk_ms: 50
      max_chunks: 6
  - name: spk
    kernel: AudioPlaybackSink
    input_ports: [pcm]
    options:
      backend: wav
      output_wav: ")" + wav_path + R"("
      volume: 0.75
)";

  auto g = lmflow::Graph::from_yaml(yaml.c_str());
  g.start();
  g.wait_done();

  std::ifstream in(wav_path, std::ios::binary);
  CHECK(in.good());
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  CHECK(bytes.size() == 44 + 6 * 800 * 2);
  CHECK(std::memcmp(bytes.data(), "RIFF", 4) == 0);
  CHECK(std::memcmp(bytes.data() + 8, "WAVE", 4) == 0);

  const std::string replay_yaml = R"(
output_ports: [pcm]
nodes:
  - name: wav_in
    kernel: AudioCaptureSource
    output_ports: [pcm]
    options:
      backend: wav
      input_wav: ")" + wav_path + R"("
      chunk_ms: 50
)";
  auto g2 = lmflow::Graph::from_yaml(replay_yaml.c_str());
  auto poller = g2.add_poller("pcm");
  g2.start();
  size_t total_frames = 0;
  int chunks = 0;
  while (auto pkt = poller.next()) {
    LMFlowBuffer buf{};
    CHECK(pkt->AsBuffer(&buf));
    CHECK(buf.dtype == LMFLOW_DTYPE_F32);
    CHECK(buf.ndim == 2 && buf.shape[1] == 1);
    total_frames += static_cast<size_t>(buf.shape[0]);
    int64_t sr = 0;
    CHECK(pkt->Metadata("audio.sample_rate", &sr) && sr == 16000);
    ++chunks;
  }
  g2.wait_done();
  CHECK(chunks == 6);
  CHECK(total_frames == 6 * 800);
  std::remove(wav_path.c_str());
  std::cout << "[PASS] TestAudioCaptureAndPlaybackWavRoundTrip\n";
}

void TestAudioPlaybackLiveBargeInAndRollback() {
  const std::string wav_path = "/tmp/lmflow_rt_test_bargein.wav";
  std::remove(wav_path.c_str());

  const std::string yaml = R"(
input_ports: [pcm]
nodes:
  - name: spk
    kernel: AudioPlaybackSink
    input_ports: [pcm]
    options:
      backend: wav
      output_wav: ")" + wav_path + R"("
      sample_rate: 16000
      channels: 1
)";
  auto g = lmflow::Graph::from_yaml(yaml.c_str());
  g.start();

  g.update_node_options("spk", R"({"volume": 99.0})");
  g.update_node_options("spk", R"({"cancel_generation": 1, "drop_older_than_us": 200000})");

  auto make_chunk = [](int64_t ts_us, float amp) {
    int64_t shape[2] = {160, 1};
    LMFlowBuffer buf{};
    auto pkt = lmflow::Packet::NewBuffer(2, shape, LMFLOW_DTYPE_F32, &buf);
    auto* data = static_cast<float*>(buf.data);
    for (int i = 0; i < 160; ++i) data[i] = amp;
    pkt.SetMetadata("audio.sample_rate", static_cast<int64_t>(16000));
    return std::move(pkt).At(ts_us);
  };

  auto in_port = g.input("pcm");
  in_port.send(make_chunk(100000, 0.5f));
  in_port.send(make_chunk(200000, 0.5f));
  in_port.send(make_chunk(300000, 0.25f));
  in_port.close();
  g.wait_done();

  std::ifstream in(wav_path, std::ios::binary);
  CHECK(in.good());
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  CHECK(bytes.size() == 44 + 320 * 2);
  std::remove(wav_path.c_str());
  std::cout << "[PASS] TestAudioPlaybackLiveBargeInAndRollback\n";
}

void TestMjpegHttpSinkLiveServerAndOptions() {
  const std::string port_file = "/tmp/lmflow_rt_mjpeg_port.txt";
  const std::string snap_file = "/tmp/lmflow_rt_mjpeg_snap.jpg";
  std::remove(port_file.c_str());
  std::remove(snap_file.c_str());

  const std::string yaml = R"(
input_ports: [video]
nodes:
  - name: preview
    kernel: MjpegHttpSink
    input_ports: [video]
    options:
      bind: "127.0.0.1"
      port: 0
      quality: 75
      port_file: ")" + port_file + R"("
      snapshot_path: ")" + snap_file + R"("
)";

  auto g = lmflow::Graph::from_yaml(yaml.c_str());
  g.start();

  const int port = ReadPortFile(port_file);
  CHECK(port > 0);

  auto send_rgb_frame = [&](int64_t ts_us, uint8_t r, uint8_t g_val, uint8_t b) {
    int64_t shape[3] = {48, 64, 3};
    LMFlowBuffer buf{};
    auto pkt = lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &buf);
    auto* px = static_cast<uint8_t*>(buf.data);
    for (int i = 0; i < 48 * 64; ++i) {
      px[i * 3 + 0] = r;
      px[i * 3 + 1] = g_val;
      px[i * 3 + 2] = b;
    }
    g.input("video").send(std::move(pkt).At(ts_us));
  };

  send_rgb_frame(1000, 220, 40, 40);
  std::string stats;
  for (int i = 0; i < 100; ++i) {
    stats = HttpGet(port, "/stats.json");
    if (stats.find("\"frames_encoded\":1") != std::string::npos) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(stats.find("200 OK") != std::string::npos);
  CHECK(stats.find("\"frames_encoded\":1") != std::string::npos);
  CHECK(stats.find("\"width\":64") != std::string::npos);
  CHECK(stats.find("\"height\":48") != std::string::npos);

  const std::string html = HttpGet(port, "/");
  CHECK(html.find("200 OK") != std::string::npos);
  CHECK(html.find("/stream.mjpg") != std::string::npos);

  const std::string snap = HttpGet(port, "/snapshot.jpg");
  CHECK(snap.find("200 OK") != std::string::npos);
  CHECK(snap.find("image/jpeg") != std::string::npos);
  const size_t body_pos = snap.find("\r\n\r\n");
  CHECK(body_pos != std::string::npos);
  const std::string jpg_body = snap.substr(body_pos + 4);
  CHECK(jpg_body.size() > 100);
  CHECK(static_cast<uint8_t>(jpg_body[0]) == 0xFF && static_cast<uint8_t>(jpg_body[1]) == 0xD8);

  g.update_node_options("preview", R"({"paused": true})");
  send_rgb_frame(2000, 40, 220, 40);
  g.update_node_options("preview", R"({"quality": 999})");
  g.update_node_options("preview", R"({"paused": false, "quality": 90})");
  send_rgb_frame(3000, 40, 40, 220);

  std::string mjpeg_chunk;
  std::thread client([&]() {
    mjpeg_chunk = HttpGet(port, "/stream.mjpg", 2048);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto passthrough = lmflow::Packet::FromBytes(jpg_body.data(), jpg_body.size()).At(4000);
  g.input("video").send(std::move(passthrough));

  for (int i = 0; i < 100; ++i) {
    stats = HttpGet(port, "/stats.json");
    if (stats.find("\"frames_encoded\":3") != std::string::npos) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(stats.find("\"frames_encoded\":3") != std::string::npos);
  CHECK(stats.find("\"quality\":90") != std::string::npos);

  g.input("video").close();
  g.wait_done();
  g = lmflow::Graph{};
  client.join();

  CHECK(mjpeg_chunk.find("multipart/x-mixed-replace; boundary=lmflowmjpeg") != std::string::npos);
  CHECK(mjpeg_chunk.find("--lmflowmjpeg\r\n") != std::string::npos);

  std::ifstream sf(snap_file, std::ios::binary);
  CHECK(sf.good());
  std::remove(port_file.c_str());
  std::remove(snap_file.c_str());
  std::cout << "[PASS] TestMjpegHttpSinkLiveServerAndOptions\n";
}

void TestSyntheticVideoToMjpegPipeline() {
  const std::string snap_file = "/tmp/lmflow_rt_synth_snap.jpg";
  std::remove(snap_file.c_str());
  const std::string yaml = R"(
nodes:
  - name: cam
    kernel: SyntheticVideoSource
    output_ports: [frame]
    options:
      width: 160
      height: 90
      fps: 30.0
      max_frames: 5
  - name: preview
    kernel: MjpegHttpSink
    input_ports: [frame]
    options:
      bind: "127.0.0.1"
      port: 0
      snapshot_path: ")" + snap_file + R"("
)";
  auto g = lmflow::Graph::from_yaml(yaml.c_str());
  g.start();
  g.wait_done();

  std::ifstream in(snap_file, std::ios::binary);
  CHECK(in.good());
  std::vector<uint8_t> jpg((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
  CHECK(jpg.size() > 200);
  CHECK(jpg[0] == 0xFF && jpg[1] == 0xD8);
  std::remove(snap_file.c_str());
  std::cout << "[PASS] TestSyntheticVideoToMjpegPipeline\n";
}

}  // namespace

int main() {
  lmflow::RegisterKernel<lmflow_rt::AudioPlaybackSinkKernel>("AudioPlaybackSink");
  lmflow::RegisterKernel<lmflow_rt::AudioCaptureSourceKernel>("AudioCaptureSource");
  lmflow::RegisterKernel<lmflow_rt::MjpegHttpSinkKernel>("MjpegHttpSink");
  lmflow::RegisterKernel<lmflow_rt::SyntheticVideoSourceKernel>("SyntheticVideoSource");

  TestAudioCaptureAndPlaybackWavRoundTrip();
  TestAudioPlaybackLiveBargeInAndRollback();
  TestMjpegHttpSinkLiveServerAndOptions();
  TestSyntheticVideoToMjpegPipeline();
  std::cout << "All lmflow-realtime-sinks tests PASSED.\n";
  return 0;
}
