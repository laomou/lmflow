#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <lmflow/flow.hpp>

#include "mock_rtsp_server.hpp"
#include "rtsp_kernel.hpp"

namespace {

int g_failures = 0;

void Check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::cerr << "FAIL [line " << line << "]: " << expr << "\n";
    ++g_failures;
  }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

template <typename Pred>
bool WaitForCondition(Pred pred, int timeout_ms = 1000) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return true;
}

using lmflow_rtsp::AssembledFrame;
using lmflow_rtsp::Base64Encode;
using lmflow_rtsp::Md5Hex;
using lmflow_rtsp::MonotonicTimestampTracker;
using lmflow_rtsp::ParseRtpPacket;
using lmflow_rtsp::ParseRtspUrl;
using lmflow_rtsp::ParseSdp;
using lmflow_rtsp::RtpFrameAssembler;
using lmflow_rtsp::RtpPacketView;
using lmflow_rtsp::RtspAuthState;
using lmflow_rtsp::RtspSourceKernel;
using lmflow_rtsp::RtspUrl;
using lmflow_rtsp::SdpTrack;
using lmflow_rtsp_test::BuildRtpPacket;
using lmflow_rtsp_test::MockRtpPacketSpec;
using lmflow_rtsp_test::MockRtspConfig;
using lmflow_rtsp_test::MockRtspServer;

// ---- Shared test collector kernels for full Graph integration tests ----

struct RecordedPacket {
  int64_t timestamp = -1;
  std::vector<uint8_t> bytes;
  int64_t reconnect_count = -1;
  std::string transport;
  std::string codec;
  std::string url;
};

struct CollectorState {
  std::mutex mu;
  std::vector<RecordedPacket> packets;
  int sleep_ms = 0;

  void Clear(int sleep = 0) {
    std::lock_guard<std::mutex> lock(mu);
    packets.clear();
    sleep_ms = sleep;
  }

  std::vector<RecordedPacket> Snapshot() {
    std::lock_guard<std::mutex> lock(mu);
    return packets;
  }
};

CollectorState g_collector;

class TestByteCollectorKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BYTES);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    const void* data = nullptr;
    size_t len = 0;
    if (!pkt.AsBytes(&data, &len)) {
      return cc.Fail("expected BYTES packet");
    }
    RecordedPacket rec;
    rec.timestamp = pkt.Timestamp();
    rec.bytes.assign(static_cast<const uint8_t*>(data),
                     static_cast<const uint8_t*>(data) + len);
    (void)pkt.Metadata("rtsp.reconnect_count", &rec.reconnect_count);
    const char* s = nullptr;
    if (pkt.Metadata("rtsp.transport", &s) && s) rec.transport = s;
    if (pkt.Metadata("rtsp.codec", &s) && s) rec.codec = s;
    if (pkt.Metadata("rtsp.url", &s) && s) rec.url = s;

    int delay = 0;
    {
      std::lock_guard<std::mutex> lock(g_collector.mu);
      g_collector.packets.push_back(std::move(rec));
      delay = g_collector.sleep_ms;
    }
    if (delay > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    }
    return lmflow::Status::Ok();
  }
};

// Downstream desktop analytics kernel with live confidence_threshold and ROI options.
class RtspLiveAnalyticsKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BYTES);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BYTES);
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet in_pkt = cc.Input(0);
    const void* data = nullptr;
    size_t len = 0;
    if (!in_pkt.AsBytes(&data, &len) || len == 0) {
      return cc.Fail("expected non-empty BYTES packet");
    }
    const uint8_t frame_id = static_cast<const uint8_t*>(data)[0];
    // Deterministic score = 0.60 so lowering/raising confidence_threshold around 0.60
    // cleanly flips detection state without dropping any frame.
    const double score = 0.60;
    const int64_t alert = (score >= confidence_threshold_) ? 1 : 0;

    lmflow::Packet out = in_pkt.Clone();
    out.SetMetadata("analytics.frame_id", static_cast<int64_t>(frame_id));
    out.SetMetadata("analytics.alert", alert);
    out.SetMetadata("analytics.roi_w", roi_w_);
    out.SetMetadata("analytics.threshold", confidence_threshold_);
    out.SetMetadata("analytics.options_version", static_cast<int64_t>(cc.OptionsVersion()));
    cc.Emit(0, std::move(out).At(cc.InputTimestamp()));
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& cc) {
    const double next_thr = cc.OptionF64("confidence_threshold", 0.5);
    const int64_t next_roi_w = cc.OptionI64("roi_width", 640);
    if (next_thr < 0.0 || next_thr > 1.0) {
      return cc.Fail("confidence_threshold must be in [0.0, 1.0]");
    }
    if (next_roi_w <= 0) {
      return cc.Fail("roi_width must be positive");
    }
    confidence_threshold_ = next_thr;
    roi_w_ = next_roi_w;
    return lmflow::Status::Ok();
  }

  double confidence_threshold_ = 0.5;
  int64_t roi_w_ = 640;
};

struct RtspRouteCollectorState {
  std::mutex mu;
  std::vector<int64_t> frame_ids;
  std::vector<int64_t> roi_ws;
  std::vector<int64_t> reconnects;

  void Clear() {
    std::lock_guard<std::mutex> lock(mu);
    frame_ids.clear();
    roi_ws.clear();
    reconnects.clear();
  }
};

RtspRouteCollectorState g_rtsp_alerts;
RtspRouteCollectorState g_rtsp_archive;

class RtspBranchCollectorKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BYTES);
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    branch_ = cc.OptionStr("branch", "alert");
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    int64_t fid = -1;
    int64_t roi_w = -1;
    int64_t rec = -1;
    (void)pkt.Metadata("analytics.frame_id", &fid);
    (void)pkt.Metadata("analytics.roi_w", &roi_w);
    (void)pkt.Metadata("rtsp.reconnect_count", &rec);
    auto& target = (branch_ == "alert") ? g_rtsp_alerts : g_rtsp_archive;
    std::lock_guard<std::mutex> lock(target.mu);
    target.frame_ids.push_back(fid);
    target.roi_ws.push_back(roi_w);
    target.reconnects.push_back(rec);
    return lmflow::Status::Ok();
  }

 private:
  std::string branch_;
};

LMFLOW_REGISTER_KERNEL_AS(RtspSourceKernel, "RtspSource");
LMFLOW_REGISTER_KERNEL_AS(TestByteCollectorKernel, "TestByteCollector");
LMFLOW_REGISTER_KERNEL_AS(RtspLiveAnalyticsKernel, "RtspLiveAnalytics");
LMFLOW_REGISTER_KERNEL_AS(RtspBranchCollectorKernel, "RtspBranchCollector");

// ---- 1. Pure protocol & timestamp unit tests ----

void TestProtocolUnit() {
  // RFC 1321 MD5 test vectors.
  CHECK(Md5Hex("") == "d41d8cd98f00b204e9800998ecf8427e");
  CHECK(Md5Hex("abc") == "900150983cd24fb0d6963f7d28e17f72");
  CHECK(Md5Hex("message digest") == "f96b697d7cb7938d525a2f31aaf161d0");

  // RTSP URL parsing & credential redaction.
  RtspUrl u;
  std::string err;
  CHECK(ParseRtspUrl("rtsp://alice:s3cr3t@127.0.0.1:8554/cam/main?hd=1", &u, &err));
  CHECK(u.username == "alice");
  CHECK(u.password == "s3cr3t");
  CHECK(u.host == "127.0.0.1");
  CHECK(u.port == 8554);
  CHECK(u.path == "/cam/main?hd=1");
  CHECK(u.RequestUri() == "rtsp://127.0.0.1:8554/cam/main?hd=1");

  CHECK(ParseRtspUrl("rtsp://[::1]:554/live", &u, &err));
  CHECK(u.is_ipv6 && u.host == "::1" && u.port == 554);

  CHECK(!ParseRtspUrl("http://127.0.0.1/live", &u, &err));
  CHECK(!ParseRtspUrl("rtsp://127.0.0.1:0/live", &u, &err));
  CHECK(!ParseRtspUrl("rtsp://127.0.0.1:99999/live", &u, &err));
  CHECK(!ParseRtspUrl("rtsp://127.0.0.1/bad\r\nheader", &u, &err));

  // SDP parsing with H.264 sprop-parameter-sets.
  const std::string sps_b64 = Base64Encode(std::string("\x67\x42\x00\x1e", 4));
  const std::string pps_b64 = Base64Encode(std::string("\x68\xce\x3c\x80", 4));
  const std::string sdp =
      "v=0\r\n"
      "m=audio 0 RTP/AVP 97\r\n"
      "a=rtpmap:97 MPEG4-GENERIC/48000/2\r\n"
      "a=control:trackAudio\r\n"
      "m=video 0 RTP/AVP 96\r\n"
      "a=rtpmap:96 H264/90000\r\n"
      "a=fmtp:96 packetization-mode=1; sprop-parameter-sets=" + sps_b64 + "," + pps_b64 + "\r\n"
      "a=control:trackVideo\r\n";
  SdpTrack track;
  CHECK(ParseSdp(sdp, "video", "rtsp://127.0.0.1:8554/stream/", "rtsp://127.0.0.1:8554/stream", &track, &err));
  CHECK(track.codec == "H264");
  CHECK(track.clock_rate == 90000);
  CHECK(track.payload_type == 96);
  CHECK(track.control_url == "rtsp://127.0.0.1:8554/stream/trackVideo");
  CHECK(track.h264_sprop_annexb.size() == 16u);  // 4+4 SPS + 4+4 PPS

  SdpTrack audio_track;
  CHECK(ParseSdp(sdp, "audio", "", "rtsp://127.0.0.1:8554/stream", &audio_track, &err));
  CHECK(audio_track.clock_rate == 48000);
  CHECK(audio_track.control_url == "rtsp://127.0.0.1:8554/stream/trackAudio");

  // H.264 RFC 6184 depacketizer: Single NAL IDR (prepends SPS/PPS), STAP-A, FU-A, and dropped fragment.
  RtpFrameAssembler assembler;
  assembler.Configure("H264", true, track.h264_sprop_annexb);

  // IDR Single NAL (type 5 -> 0x65)
  MockRtpPacketSpec idr_spec;
  idr_spec.payload = {0x65, 0x88, 0x99};
  idr_spec.rtp_timestamp = 90000;
  idr_spec.sequence = 1;
  idr_spec.marker = true;
  auto raw_idr = BuildRtpPacket(idr_spec);
  RtpPacketView view;
  CHECK(ParseRtpPacket(raw_idr.data(), raw_idr.size(), &view));
  std::vector<AssembledFrame> frames;
  int64_t dropped = 0;
  assembler.PushRtp(view, &frames, &dropped);
  CHECK(frames.size() == 1u);
  CHECK(dropped == 0);
  // Expect [SPS(8) + PPS(8) + start_code(4) + IDR(3)] = 23 bytes
  CHECK(frames[0].data.size() == 23u);
  CHECK(frames[0].data[16] == 0x00 && frames[0].data[19] == 0x01 && frames[0].data[20] == 0x65);

  // FU-A across 2 packets for non-IDR slice (type 1 -> 0x41)
  frames.clear();
  MockRtpPacketSpec fua1;
  fua1.payload = {0x5C, 0x81, 0xAA, 0xBB};  // NRI=2, type=28; S=1, E=0, orig=1 -> 0x41
  fua1.rtp_timestamp = 93000;
  fua1.sequence = 2;
  fua1.marker = false;
  MockRtpPacketSpec fua2;
  fua2.payload = {0x5C, 0x41, 0xCC, 0xDD};  // E=1
  fua2.rtp_timestamp = 93000;
  fua2.sequence = 3;
  fua2.marker = true;
  auto r1 = BuildRtpPacket(fua1);
  auto r2 = BuildRtpPacket(fua2);
  CHECK(ParseRtpPacket(r1.data(), r1.size(), &view));
  assembler.PushRtp(view, &frames, &dropped);
  CHECK(frames.empty());
  CHECK(ParseRtpPacket(r2.data(), r2.size(), &view));
  assembler.PushRtp(view, &frames, &dropped);
  CHECK(frames.size() == 1u);
  CHECK(frames[0].data == std::vector<uint8_t>({0x00, 0x00, 0x00, 0x01, 0x41, 0xAA, 0xBB, 0xCC, 0xDD}));

  // FU-A with missing middle sequence drops cleanly and increments dropped counter.
  frames.clear();
  MockRtpPacketSpec bad1 = fua1;
  bad1.rtp_timestamp = 96000;
  bad1.sequence = 10;
  MockRtpPacketSpec bad2 = fua2;
  bad2.rtp_timestamp = 96000;
  bad2.sequence = 12;  // skipped 11!
  auto b1 = BuildRtpPacket(bad1);
  auto b2 = BuildRtpPacket(bad2);
  CHECK(ParseRtpPacket(b1.data(), b1.size(), &view));
  assembler.PushRtp(view, &frames, &dropped);
  CHECK(ParseRtpPacket(b2.data(), b2.size(), &view));
  assembler.PushRtp(view, &frames, &dropped);
  CHECK(frames.empty());
  CHECK(dropped == 1);

  // STAP-A (type 24) containing 2 NAL units.
  frames.clear();
  MockRtpPacketSpec stap;
  stap.payload = {0x78, 0x00, 0x02, 0x41, 0x11, 0x00, 0x02, 0x41, 0x22};
  stap.rtp_timestamp = 99000;
  stap.sequence = 20;
  stap.marker = true;
  auto rs = BuildRtpPacket(stap);
  CHECK(ParseRtpPacket(rs.data(), rs.size(), &view));
  assembler.PushRtp(view, &frames, &dropped);
  CHECK(frames.size() == 1u);
  CHECK(frames[0].data == std::vector<uint8_t>({0x00, 0x00, 0x00, 0x01, 0x41, 0x11,
                                                0x00, 0x00, 0x00, 0x01, 0x41, 0x22}));

  // MonotonicTimestampTracker: 32-bit wraparound + backward jump + reconnect gap.
  MonotonicTimestampTracker tracker;
  tracker.Reset(MonotonicTimestampTracker::Mode::kRtp, 1000000);
  const int64_t t0 = tracker.NextTimestampUs(0xFFFFF800u, 90000, 1000000);
  const int64_t t1 = tracker.NextTimestampUs(0x00000400u, 90000, 1034000);  // +3072 ticks = +34133 us
  const int64_t t2 = tracker.NextTimestampUs(0x00000200u, 90000, 1050000);  // backward jump -> clamped > t1
  CHECK(t0 == 0);
  CHECK(t1 == 34133);
  CHECK(t2 == t1 + 1);

  // Reconnect 50ms later with a brand-new lower RTP epoch (1000).
  tracker.OnReconnect(1100000);
  const int64_t t3 = tracker.NextTimestampUs(1000u, 90000, 1100000);
  const int64_t t4 = tracker.NextTimestampUs(4000u, 90000, 1133333);  // +3000 ticks = +33333 us
  CHECK(t3 >= t2 + 50000);
  CHECK(t4 == t3 + 33333);
}

// ---- 2. Contract & Option Validation via KernelRunner ----

void TestContractAndInvalidOptions() {
  auto check_bad_options = [](const char* json) {
    lmflow::KernelRunner r("RtspSource", 0, 1);
    if (json) CHECK(r.set_options_json(json).ok());
    CHECK(r.initialize().ok());
    CHECK(!r.begin_run().ok());
    (void)r.shutdown();
  };
  check_bad_options(nullptr);
  check_bad_options(R"({"url": "http://127.0.0.1:8554/live"})");
  check_bad_options(R"({"url": "rtsp://127.0.0.1:8554/live", "transport": "sctp"})");
  check_bad_options(R"({"url": "rtsp://127.0.0.1:8554/live", "max_retries": -2})");
  check_bad_options(R"({"url": "rtsp://127.0.0.1:8554/live", "timestamp_mode": "ntp"})");
}

// ---- 3. TCP Interleaved + Reconnect + PTS Wraparound + Digest Auth ----

void TestTcpReconnectAndDigestAuth() {
  MockRtspConfig cfg;
  cfg.codec = "H264";
  cfg.payload_type = 96;
  cfg.clock_rate = 90000;
  cfg.h264_sprop_b64 = Base64Encode(std::string("\x67\x42\x00\x1e", 4)) + "," +
                       Base64Encode(std::string("\x68\xce\x3c\x80", 4));
  cfg.auth_mode = "digest";
  cfg.username = "cam";
  cfg.password = "pass123";

  // Session 0: 2 frames across 32-bit wraparound, then server drops TCP!
  std::vector<MockRtpPacketSpec> s0;
  s0.push_back({{0x65, 0x01, 0x02}, 0xFFFFF800u, 1, 96, true, 0});
  s0.push_back({{0x41, 0x03, 0x04}, 0x00000400u, 2, 96, true, 0});  // wraps 32-bit!
  // Session 1 (after reconnect): starts at lower RTP timestamp 100 and includes a backward jump.
  std::vector<MockRtpPacketSpec> s1;
  s1.push_back({{0x65, 0x05, 0x06}, 100u, 10, 96, true, 0});
  s1.push_back({{0x41, 0x07, 0x08}, 50u, 11, 96, true, 0});    // backward PTS!
  s1.push_back({{0x41, 0x09, 0x0A}, 3100u, 12, 96, true, 0});
  cfg.sessions = {s0, s1};

  MockRtspServer server(cfg);
  CHECK(server.Start());

  g_collector.Clear(0);
  const std::string yaml =
      "stats: full\n"
      "nodes:\n"
      "  - name: src\n"
      "    kernel: RtspSource\n"
      "    output_ports: [pkt]\n"
      "    options:\n"
      "      url: \"" + server.Url("/live", /*with_creds=*/true) + "\"\n"
      "      transport: tcp\n"
      "      reconnect_delay_ms: 25\n"
      "      max_retries: 3\n"
      "      io_timeout_ms: 2000\n"
      "      poll_interval_ms: 15\n"
      "      max_frames: 5\n"
      "  - name: sink\n"
      "    kernel: TestByteCollector\n"
      "    input_ports: [pkt]\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());
  CHECK(g.start().ok());
  CHECK(g.wait_done().ok());

  const auto pkts = g_collector.Snapshot();
  CHECK(pkts.size() == 5u);
  CHECK(server.ConnectionCount() >= 2);
  CHECK(server.AuthChallenges() >= 2);
  // EndRun()/CloseTransport() sends TEARDOWN without blocking on a 200 OK reply,
  // so synchronize with the mock server thread before checking TeardownCount().
  CHECK(WaitForCondition([&] { return server.TeardownCount() >= 1; }));

  if (pkts.size() == 5u) {
    // Strictly monotonic timestamps across wraparound, reconnect, and backward PTS jump.
    for (size_t i = 1; i < pkts.size(); ++i) {
      CHECK(pkts[i].timestamp > pkts[i - 1].timestamp);
    }
    CHECK(pkts[0].timestamp == 0);
    CHECK(pkts[1].timestamp == 34133);
    CHECK(pkts[0].reconnect_count == 0);
    CHECK(pkts[1].reconnect_count == 0);
    CHECK(pkts[2].reconnect_count == 1);
    CHECK(pkts[4].reconnect_count == 1);
    // Credentials must be redacted in metadata.
    CHECK(pkts[0].url.find("pass123") == std::string::npos);
    CHECK(pkts[0].url.find("cam@") == std::string::npos);
    CHECK(pkts[0].transport == "tcp");
    CHECK(pkts[0].codec == "H264");
    // IDR frames (0 and 2) got SDP SPS/PPS prepended.
    CHECK(pkts[0].bytes.size() == 23u);
    CHECK(pkts[2].bytes.size() == 23u);
  }
  server.Stop();
}

// ---- 4. UDP Unicast + Basic Auth ----

void TestUdpUnicastAndBasicAuth() {
  MockRtspConfig cfg;
  cfg.codec = "RAW";
  cfg.payload_type = 97;
  cfg.clock_rate = 90000;
  cfg.auth_mode = "basic";
  cfg.username = "u";
  cfg.password = "p";
  std::vector<MockRtpPacketSpec> s0;
  for (int i = 0; i < 4; ++i) {
    s0.push_back({{static_cast<uint8_t>('A' + i), 0x42},
                  static_cast<uint32_t>(10000 + i * 3000),
                  static_cast<uint16_t>(100 + i),
                  97,
                  true,
                  5});
  }
  cfg.sessions = {s0};

  MockRtspServer server(cfg);
  CHECK(server.Start());

  g_collector.Clear(0);
  const std::string yaml =
      "nodes:\n"
      "  - name: src\n"
      "    kernel: RtspSource\n"
      "    output_ports: [pkt]\n"
      "    options:\n"
      "      url: \"" + server.Url("/udp", /*with_creds=*/true) + "\"\n"
      "      transport: udp\n"
      "      reconnect_delay_ms: 20\n"
      "      max_retries: 2\n"
      "      io_timeout_ms: 2000\n"
      "      poll_interval_ms: 15\n"
      "      max_frames: 4\n"
      "  - name: sink\n"
      "    kernel: TestByteCollector\n"
      "    input_ports: [pkt]\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());
  CHECK(g.start().ok());
  CHECK(g.wait_done().ok());

  const auto pkts = g_collector.Snapshot();
  CHECK(pkts.size() == 4u);
  for (size_t i = 0; i < pkts.size(); ++i) {
    CHECK(pkts[i].transport == "udp");
    CHECK(pkts[i].bytes == std::vector<uint8_t>({static_cast<uint8_t>('A' + i), 0x42}));
    if (i > 0) CHECK(pkts[i].timestamp > pkts[i - 1].timestamp);
  }
  server.Stop();
}

// ---- 5. max_retries Exhaustion ----

void TestMaxRetriesExhausted() {
  MockRtspConfig cfg;
  cfg.close_immediately = true;
  MockRtspServer server(cfg);
  CHECK(server.Start());

  const std::string yaml =
      "nodes:\n"
      "  - name: src\n"
      "    kernel: RtspSource\n"
      "    output_ports: [pkt]\n"
      "    options:\n"
      "      url: \"" + server.Url("/dead") + "\"\n"
      "      transport: tcp\n"
      "      reconnect_delay_ms: 10\n"
      "      max_retries: 2\n"
      "      io_timeout_ms: 500\n"
      "      poll_interval_ms: 10\n"
      "  - name: sink\n"
      "    kernel: TestByteCollector\n"
      "    input_ports: [pkt]\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());
  CHECK(g.start().ok());
  const lmflow::Status st = g.wait_done();
  CHECK(!st.ok());
  // 1 initial attempt + 2 retries = 3 connections.
  CHECK(server.ConnectionCount() == 3);
  server.Stop();
}

// ---- 6. Responsive Graph::Cancel() on Stalled Live Stream ----

void TestResponsiveCancelOnStalledStream() {
  MockRtspConfig cfg;
  cfg.stall_after_play = true;
  MockRtspServer server(cfg);
  CHECK(server.Start());

  const std::string yaml =
      "nodes:\n"
      "  - name: src\n"
      "    kernel: RtspSource\n"
      "    output_ports: [pkt]\n"
      "    options:\n"
      "      url: \"" + server.Url("/stall") + "\"\n"
      "      transport: tcp\n"
      "      reconnect_delay_ms: 5000\n"
      "      max_retries: -1\n"
      "      io_timeout_ms: 30000\n"
      "      poll_interval_ms: 20\n"
      "      max_frames: 0\n"
      "  - name: sink\n"
      "    kernel: TestByteCollector\n"
      "    input_ports: [pkt]\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());
  CHECK(g.start().ok());

  // Wait until the client has connected and entered streaming.
  CHECK(WaitForCondition([&] { return server.ConnectionCount() == 1; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  const auto t0 = std::chrono::steady_clock::now();
  g.cancel();
  const lmflow::Status st = g.wait_done();
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
  CHECK(st.code() == LMFLOW_ERR_CANCELLED);
  CHECK(elapsed_ms < 500);
  server.Stop();
}

// ---- 7. Bounded Latest-Frame Drop (fixed_size capacity=1) + Graph::Reset() ----

void TestBoundedDropAndGraphReset() {
  MockRtspConfig cfg;
  cfg.codec = "RAW";
  cfg.payload_type = 97;
  cfg.clock_rate = 90000;
  std::vector<MockRtpPacketSpec> burst;
  for (int i = 0; i < 16; ++i) {
    burst.push_back({{static_cast<uint8_t>(i)},
                     static_cast<uint32_t>(i * 3000),
                     static_cast<uint16_t>(i + 1),
                     97,
                     true,
                     0});
  }
  cfg.sessions = {burst};

  MockRtspServer server(cfg);
  CHECK(server.Start());

  const std::string yaml =
      "stats: full\n"
      "max_queue_size: 4\n"
      "nodes:\n"
      "  - name: src\n"
      "    kernel: RtspSource\n"
      "    output_ports: [pkt]\n"
      "    options:\n"
      "      url: \"" + server.Url("/burst") + "\"\n"
      "      transport: tcp\n"
      "      reconnect_delay_ms: 20\n"
      "      max_retries: 1\n"
      "      io_timeout_ms: 2000\n"
      "      poll_interval_ms: 15\n"
      "      max_frames: 16\n"
      "  - name: slow_sink\n"
      "    kernel: TestByteCollector\n"
      "    input_ports: [pkt]\n"
      "    input_policy:\n"
      "      type: fixed_size\n"
      "      capacity: 1\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());

  // Run 1: slow consumer (15 ms/frame) drops stale frames under fixed_size capacity=1.
  g_collector.Clear(15);
  CHECK(g.start().ok());
  CHECK(g.wait_done().ok());
  const auto run1 = g_collector.Snapshot();
  CHECK(!run1.empty());
  CHECK(run1.size() < 16u);
  CHECK(run1.back().bytes == std::vector<uint8_t>({15u}));
  for (size_t i = 1; i < run1.size(); ++i) {
    CHECK(run1[i].timestamp > run1[i - 1].timestamp);
  }

  // Run 2 via Graph::Reset(): fast consumer receives all 16 frames cleanly from ts=0.
  CHECK(g.reset().ok());
  g_collector.Clear(0);
  CHECK(g.start().ok());
  CHECK(g.wait_done().ok());
  const auto run2 = g_collector.Snapshot();
  CHECK(!run2.empty());
  CHECK(run2.front().timestamp == 0);
  for (size_t i = 1; i < run2.size(); ++i) {
    CHECK(run2[i].timestamp > run2[i - 1].timestamp);
  }

  server.Stop();
}

// ---- 7. Live zero-downtime control plane on desktop RTSP pipeline (0 dropped frames) ----

void TestLiveControlPlaneZeroDroppedFrames() {
  constexpr int kTotalFrames = 60;
  MockRtspConfig cfg;
  cfg.codec = "RAW";
  cfg.payload_type = 96;
  cfg.clock_rate = 90000;

  std::vector<MockRtpPacketSpec> stream;
  stream.reserve(kTotalFrames);
  for (int i = 0; i < kTotalFrames; ++i) {
    stream.push_back(
        {{static_cast<uint8_t>(i)},
         static_cast<uint32_t>(90000 + i * 3000),
         static_cast<uint16_t>(i + 1),
         96,
         true,
         8});
  }
  cfg.sessions = {stream};

  MockRtspServer server(cfg);
  CHECK(server.Start());

  g_rtsp_alerts.Clear();
  g_rtsp_archive.Clear();

  const std::string yaml =
      "executors:\n"
      "  - { name: rtsp_pool, num_threads: 3 }\n"
      "max_queue_size: 64\n"
      "nodes:\n"
      "  - name: src\n"
      "    kernel: RtspSource\n"
      "    executor: rtsp_pool\n"
      "    output_ports: [raw_frame]\n"
      "    options:\n"
      "      url: \"" + server.Url("/live") + "\"\n"
      "      transport: tcp\n"
      "      reconnect_delay_ms: 50\n"
      "      max_retries: 2\n"
      "      io_timeout_ms: 2000\n"
      "      poll_interval_ms: 10\n"
      "      max_frames: 60\n"
      "      depacketize: false\n"
      "  - name: detect\n"
      "    kernel: RtspLiveAnalytics\n"
      "    executor: rtsp_pool\n"
      "    input_ports: [raw_frame]\n"
      "    output_ports: [analyzed]\n"
      "    options:\n"
      "      confidence_threshold: 0.5\n"
      "      roi_width: 640\n"
      "  - name: router\n"
      "    type: route\n"
      "    executor: rtsp_pool\n"
      "    input_ports: [analyzed]\n"
      "    output_ports: [alert_out, archive_out]\n"
      "    mode: first\n"
      "    routes:\n"
      "      - to: alert_out\n"
      "        when:\n"
      "          metadata: analytics.alert\n"
      "          op: eq\n"
      "          value: 1\n"
      "      - to: archive_out\n"
      "        default: true\n"
      "  - name: alert_sink\n"
      "    kernel: RtspBranchCollector\n"
      "    executor: rtsp_pool\n"
      "    input_ports: [alert_out]\n"
      "    options:\n"
      "      branch: alert\n"
      "  - name: archive_sink\n"
      "    kernel: RtspBranchCollector\n"
      "    executor: rtsp_pool\n"
      "    input_ports: [archive_out]\n"
      "    options:\n"
      "      branch: archive\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());
  CHECK(g.start().ok());

  CHECK(WaitForCondition([] {
    std::lock_guard<std::mutex> lock(g_rtsp_alerts.mu);
    return g_rtsp_alerts.frame_ids.size() >= 10u;
  }, 3000));

  // 1) Live-update RtspSource operational options (poll_interval_ms, user_agent) +
  //    reject structural URL, credential, and timestamp_mode changes via rollback.
  CHECK(g.update_node_options("src", R"({"poll_interval_ms":5,"io_timeout_ms":3000,"user_agent":"LMFlow-Test/2.0"})").ok());
  CHECK(g.update_node_options("src", R"({"url":"rtsp://127.0.0.1:9/forbidden"})").ok());
  CHECK(g.update_node_options("src", R"({"timestamp_mode":"wall"})").ok());

  // 2) Live-update detector confidence_threshold above score (0.85 > 0.60) + ROI width 320,
  //    plus invalid negative threshold (must roll back cleanly).
  CHECK(g.update_node_options("detect", R"({"confidence_threshold":0.85,"roi_width":320})").ok());
  CHECK(g.update_node_options("detect", R"({"confidence_threshold":-1.0})").ok());

  CHECK(WaitForCondition([] {
    std::lock_guard<std::mutex> lock(g_rtsp_archive.mu);
    return g_rtsp_archive.frame_ids.size() >= 10u;
  }, 3000));

  // 3) Live-update route node rules so alert==0 now routes back to alert_out.
  CHECK(g.update_node_options(
      "router",
      R"({"routes":[{"to":"alert_out","when":{"metadata":"analytics.alert","op":"eq","value":0}},{"to":"archive_out","default":true}]})")
      .ok());

  CHECK(g.wait_done().ok());
  server.Stop();

  std::vector<int> seen(kTotalFrames, 0);
  bool saw_roi_640 = false;
  bool saw_roi_320 = false;
  size_t total_alerts = 0;
  size_t total_archives = 0;
  {
    std::lock_guard<std::mutex> lock(g_rtsp_alerts.mu);
    total_alerts = g_rtsp_alerts.frame_ids.size();
    for (size_t i = 0; i < g_rtsp_alerts.frame_ids.size(); ++i) {
      const int64_t fid = g_rtsp_alerts.frame_ids[i];
      CHECK(fid >= 0 && fid < kTotalFrames);
      if (fid >= 0 && fid < kTotalFrames) ++seen[static_cast<size_t>(fid)];
      if (g_rtsp_alerts.roi_ws[i] == 640) saw_roi_640 = true;
      if (g_rtsp_alerts.roi_ws[i] == 320) saw_roi_320 = true;
      CHECK(g_rtsp_alerts.reconnects[i] == 0);
    }
  }
  {
    std::lock_guard<std::mutex> lock(g_rtsp_archive.mu);
    total_archives = g_rtsp_archive.frame_ids.size();
    for (size_t i = 0; i < g_rtsp_archive.frame_ids.size(); ++i) {
      const int64_t fid = g_rtsp_archive.frame_ids[i];
      CHECK(fid >= 0 && fid < kTotalFrames);
      if (fid >= 0 && fid < kTotalFrames) ++seen[static_cast<size_t>(fid)];
      if (g_rtsp_archive.roi_ws[i] == 320) saw_roi_320 = true;
      CHECK(g_rtsp_archive.reconnects[i] == 0);
    }
  }

  CHECK(total_alerts + total_archives == static_cast<size_t>(kTotalFrames));
  CHECK(total_alerts >= 15u && total_archives >= 10u);
  CHECK(saw_roi_640 && saw_roi_320);
  for (int i = 0; i < kTotalFrames; ++i) {
    CHECK(seen[static_cast<size_t>(i)] == 1);
  }
  const std::string src_json = g.node_options_json("src");
  CHECK(!src_json.empty());
  CHECK(src_json.find("forbidden") == std::string::npos);
  CHECK(src_json.find("wall") == std::string::npos);
  CHECK(src_json.find("LMFlow-Test/2.0") != std::string::npos);

  // Verify post-reset endpoint update is allowed before the next BeginRun().
  MockRtspConfig cfg2;
  cfg2.codec = "RAW";
  cfg2.payload_type = 96;
  cfg2.clock_rate = 90000;
  cfg2.sessions = {{{{0x77}, 90000, 1, 96, true, 0}}};
  MockRtspServer server2(cfg2);
  CHECK(server2.Start());
  CHECK(g.reset().ok());
  const std::string next_url_patch =
      std::string(R"({"url":")") + server2.Url("/live2") + R"(","max_frames":1})";
  CHECK(g.update_node_options("src", next_url_patch.c_str()).ok());
  g_rtsp_alerts.Clear();
  g_rtsp_archive.Clear();
  CHECK(g.start().ok());
  CHECK(g.wait_done().ok());
  server2.Stop();
  const std::string src_json_run2 = g.node_options_json("src");
  CHECK(src_json_run2.find("/live2") != std::string::npos);

  std::cout << "[PASS] Desktop RTSP live control plane (" << total_alerts
            << " alert + " << total_archives << " archive = " << kTotalFrames
            << "/" << kTotalFrames << " frames, 0 drops, 0 reconnects, post-reset URL switch ok)\n";
}
}  // namespace

int main() {
  TestProtocolUnit();
  TestContractAndInvalidOptions();
  TestTcpReconnectAndDigestAuth();
  TestUdpUnicastAndBasicAuth();
  TestMaxRetriesExhausted();
  TestResponsiveCancelOnStalledStream();
  TestBoundedDropAndGraphReset();
  TestLiveControlPlaneZeroDroppedFrames();

  if (g_failures == 0) {
    std::cout << "rtsp_kernel_test: ALL TESTS PASSED\n";
    return 0;
  }
  std::cerr << "rtsp_kernel_test: " << g_failures << " failure(s)\n";
  return 1;
}
