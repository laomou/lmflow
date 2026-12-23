#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "record_diff.hpp"
#include "record_kernel.hpp"

namespace lmflow_record {
LMFLOW_REGISTER_KERNEL_AS(PacketRecorderKernel, "PacketRecorder");
LMFLOW_REGISTER_KERNEL_AS(PacketReplayerKernel, "PacketReplayer");
}  // namespace lmflow_record

struct alignas(32) CustomTelemetry {
  int64_t frame_seq;
  double exposure_ms;
  float gain;
  uint32_t flags;
  float matrix[4];
};

LMFLOW_DECLARE_TYPE_NAME(CustomTelemetry, "lmflow_record.test.CustomTelemetry");

#define CHECK(cond)                                                            do {                                                                           if (!(cond)) {                                                                 std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "                 << #cond << "\n";                                                 std::exit(1);                                                              }                                                                          } while (0)

namespace {

std::filesystem::path MakeTempPath(const std::string& suffix) {
  static uint64_t seq = 0;
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  return std::filesystem::temp_directory_path() /
         ("lmflow-record-test-" + std::to_string(tick) + "-" + std::to_string(seq++) + suffix);
}

std::string EscapeYamlStr(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

void TestMultiPortRoundtripAllTypesAndMetadata() {
  CHECK(lmflow::RegisterType<CustomTelemetry>() == LMFLOW_OK);

  const auto rec_path = MakeTempPath("_multi.lmrec");
  const auto rec_copy_path = MakeTempPath("_multi_replayed.lmrec");

  const std::string rec_yaml =
      "input_ports: [frames, telemetry, labels, scalars]\n"
      "nodes:\n"
      "  - name: rec\n"
      "    kernel: PacketRecorder\n"
      "    input_policy: { type: immediate }\n"
      "    input_ports: [frames, telemetry, labels, scalars]\n"
      "    options:\n"
      "      path: \"" +
      EscapeYamlStr(rec_path.string()) +
      "\"\n"
      "      flush_each: true\n";

  // Strided 2x3 float32 matrix (row stride has 8 bytes padding) to verify stride compaction.
  alignas(16) float padded_rows[2][5] = {
      {1.25f, -2.5f, 3.75f, 999.0f, 999.0f},
      {4.0f, 5.5f, -6.25f, 999.0f, 999.0f},
  };
  LMFlowBuffer strided{};
  strided.data = padded_rows;
  strided.ndim = 2;
  strided.shape[0] = 2;
  strided.shape[1] = 3;
  strided.strides[0] = sizeof(padded_rows[0]);
  strided.strides[1] = sizeof(float);
  strided.dtype = LMFLOW_DTYPE_F32;
  strided.flags = LMFLOW_BUF_FLAG_READONLY;
  strided.device = LMFLOW_DEVICE_CPU;

  {
    lmflow::Graph g;
    CHECK(g.init_from_yaml(rec_yaml.c_str()).ok());
    auto in_frames = g.input("frames");
    auto in_telemetry = g.input("telemetry");
    auto in_labels = g.input("labels");
    auto in_scalars = g.input("scalars");
    CHECK(g.start().ok());

    // Frame 0: strided F32 buffer + full typed metadata
    {
      LMFlowPacket raw = lmflow_packet_from_buffer(&strided, 1000);
      CHECK(raw.owner != nullptr);
      CHECK(lmflow_packet_set_metadata_i64(&raw, "camera_id", 7) == LMFLOW_OK);
      CHECK(lmflow_packet_set_metadata_f64(&raw, "fps", 29.97) == LMFLOW_OK);
      CHECK(lmflow_packet_set_metadata_bool(&raw, "keyframe", true) == LMFLOW_OK);
      CHECK(lmflow_packet_set_metadata_str(&raw, "codec", "raw_f32") == LMFLOW_OK);
      CHECK(in_frames.send(lmflow::Packet::Adopt(raw)).ok());
    }

    // Frame 1: U8 RGB buffer (2x2x3)
    {
      const int64_t shape[3] = {2, 2, 3};
      LMFlowBuffer view{};
      LMFlowPacket raw = lmflow_packet_new_buffer(3, shape, LMFLOW_DTYPE_U8, 2000, &view);
      CHECK(raw.owner != nullptr);
      auto* px = static_cast<uint8_t*>(view.data);
      for (int i = 0; i < 12; ++i) px[i] = static_cast<uint8_t>(i * 17);
      CHECK(in_frames.send(lmflow::Packet::Adopt(raw)).ok());
    }

    // Telemetry 0 & 1: over-aligned custom struct WITH metadata (via MakeOwned)
    {
      CustomTelemetry t0{101, 8.25, 1.5f, 0xCAFEu, {1.0f, 2.0f, 3.0f, 4.0f}};
      lmflow::Packet p0 = lmflow::Packet::MakeOwned(t0).At(1000);
      CHECK(p0.SetMetadata("sensor", "imu_front") == LMFLOW_OK);
      CHECK(p0.SetMetadata("calibrated", true) == LMFLOW_OK);
      CHECK(in_telemetry.send(std::move(p0)).ok());

      CustomTelemetry t1{102, 16.5, 2.25f, 0xBEEFu, {-1.0f, 0.5f, 0.25f, 8.0f}};
      lmflow::Packet p1 = lmflow::Packet::MakeOwned(t1).At(2500);
      CHECK(in_telemetry.send(std::move(p1)).ok());
    }

    // Labels: UTF-8 JSON Str + Bytes
    {
      LMFlowPacket raw =
          lmflow_packet_from_str("{\"class\":\"person\",\"label\":\"caf\xc3\xa9\"}", 1000);
      CHECK(lmflow_packet_set_metadata_str(&raw, "lang", "utf8") == LMFLOW_OK);
      CHECK(in_labels.send(lmflow::Packet::Adopt(raw)).ok());

      const uint8_t blob[5] = {0x00, 0xFF, 0x7F, 0x10, 0x42};
      LMFlowPacket b = lmflow_packet_from_bytes(blob, sizeof(blob), 2000);
      CHECK(in_labels.send(lmflow::Packet::Adopt(b)).ok());
    }

    // Scalars: I64, F64 (including negative zero), Bool
    {
      CHECK(in_scalars.send(lmflow::Packet::Adopt(lmflow_packet_from_i64(-9876543210LL, 1000))).ok());
      CHECK(in_scalars.send(lmflow::Packet::Adopt(lmflow_packet_from_f64(-0.0, 1500))).ok());
      CHECK(in_scalars.send(lmflow::Packet::Adopt(lmflow_packet_from_bool(false, 2000))).ok());
      CHECK(in_scalars.send(lmflow::Packet::Adopt(lmflow_packet_from_bool(true, 3000))).ok());
    }

    g.close_all_inputs();
    CHECK(g.wait_done().ok());
  }

  // Inspect recording summary
  const auto summary = lmflow_record::InspectRecording(rec_path.string());
  CHECK(summary.ok);
  CHECK(summary.eos_found);
  CHECK(summary.total_packets == 10);
  CHECK(summary.ports.size() == 4);
  CHECK(summary.ports[0].name == "frames" && summary.ports[0].packet_count == 2);
  CHECK(summary.ports[1].name == "telemetry" && summary.ports[1].packet_count == 2);
  CHECK(summary.ports[2].name == "labels" && summary.ports[2].packet_count == 2);
  CHECK(summary.ports[3].name == "scalars" && summary.ports[3].packet_count == 4);

  // Replay into a graph with SWAPPED output port order (testing port_map: name) AND re-record!
  const std::string replay_yaml =
      "output_ports: [scalars, telemetry, frames, labels]\n"
      "nodes:\n"
      "  - name: rep\n"
      "    kernel: PacketReplayer\n"
      "    output_ports: [scalars, telemetry, frames, labels]\n"
      "    options:\n"
      "      path: \"" +
      EscapeYamlStr(rec_path.string()) +
      "\"\n"
      "      pace: full_speed\n"
      "      port_map: name\n"
      "  - name: rec2\n"
      "    kernel: PacketRecorder\n"
      "    input_policy: { type: immediate }\n"
      "    input_ports: [scalars, telemetry, frames, labels]\n"
      "    options:\n"
      "      path: \"" +
      EscapeYamlStr(rec_copy_path.string()) +
      "\"\n";

  {
    lmflow::Graph g;
    CHECK(g.init_from_yaml(replay_yaml.c_str()).ok());
    auto p_frames = g.add_poller("frames");
    auto p_telemetry = g.add_poller("telemetry");
    auto p_labels = g.add_poller("labels");
    auto p_scalars = g.add_poller("scalars");
    CHECK(g.start().ok());

    // Verify frame 0 (strided F32 compacted cleanly + metadata bit-exact)
    auto f0_opt = p_frames.next();
    CHECK(f0_opt.has_value());
    const lmflow::Packet& f0 = *f0_opt;
    CHECK(f0.Timestamp() == 1000);
    int64_t cam_id = 0;
    double fps = 0.0;
    bool kf = false;
    const char* codec = nullptr;
    CHECK(f0.Metadata("camera_id", &cam_id) && cam_id == 7);
    CHECK(f0.Metadata("fps", &fps) && fps == 29.97);
    CHECK(f0.Metadata("keyframe", &kf) && kf == true);
    CHECK(f0.Metadata("codec", &codec) && std::string(codec) == "raw_f32");
    LMFlowBuffer f0_buf{};
    CHECK(f0.AsBuffer(&f0_buf));
    CHECK(f0_buf.ndim == 2 && f0_buf.shape[0] == 2 && f0_buf.shape[1] == 3);
    CHECK(f0_buf.dtype == LMFLOW_DTYPE_F32);
    const float* f0_vals = static_cast<const float*>(f0_buf.data);
    const float expected[6] = {1.25f, -2.5f, 3.75f, 4.0f, 5.5f, -6.25f};
    for (int i = 0; i < 6; ++i) CHECK(f0_vals[i] == expected[i]);

    auto f1_opt = p_frames.next();
    CHECK(f1_opt.has_value());
    CHECK(f1_opt->Timestamp() == 2000);
    LMFlowBuffer f1_buf{};
    CHECK(f1_opt->AsBuffer(&f1_buf));
    CHECK(f1_buf.ndim == 3 && f1_buf.dtype == LMFLOW_DTYPE_U8);
    const auto* px = static_cast<const uint8_t*>(f1_buf.data);
    for (int i = 0; i < 12; ++i) CHECK(px[i] == static_cast<uint8_t>(i * 17));
    CHECK(!p_frames.next().has_value());

    // Verify over-aligned custom struct + metadata bit-exact
    auto t0_opt = p_telemetry.next();
    CHECK(t0_opt.has_value());
    CHECK(t0_opt->Timestamp() == 1000);
    const CustomTelemetry* ct0 = t0_opt->TryGet<CustomTelemetry>();
    CHECK(ct0 != nullptr);
    CHECK(reinterpret_cast<uintptr_t>(ct0) % alignof(CustomTelemetry) == 0);
    CHECK(ct0->frame_seq == 101 && ct0->exposure_ms == 8.25 && ct0->gain == 1.5f &&
          ct0->flags == 0xCAFEu && ct0->matrix[3] == 4.0f);
    const char* sensor = nullptr;
    bool cal = false;
    CHECK(t0_opt->Metadata("sensor", &sensor) && std::string(sensor) == "imu_front");
    CHECK(t0_opt->Metadata("calibrated", &cal) && cal == true);

    auto t1_opt = p_telemetry.next();
    CHECK(t1_opt.has_value());
    CHECK(t1_opt->Timestamp() == 2500);
    const CustomTelemetry* ct1 = t1_opt->TryGet<CustomTelemetry>();
    CHECK(ct1 != nullptr && ct1->frame_seq == 102 && ct1->flags == 0xBEEFu);
    CHECK(!p_telemetry.next().has_value());

    // Verify labels (JSON Str + binary Bytes)
    auto l0_opt = p_labels.next();
    CHECK(l0_opt.has_value());
    CHECK(l0_opt->Timestamp() == 1000);
    const char* s0 = nullptr;
    CHECK(l0_opt->AsStr(&s0) &&
          std::string(s0) == "{\"class\":\"person\",\"label\":\"caf\xc3\xa9\"}");
    const char* lang = nullptr;
    CHECK(l0_opt->Metadata("lang", &lang) && std::string(lang) == "utf8");

    auto l1_opt = p_labels.next();
    CHECK(l1_opt.has_value());
    CHECK(l1_opt->Timestamp() == 2000);
    const void* bdata = nullptr;
    size_t blen = 0;
    CHECK(l1_opt->AsBytes(&bdata, &blen) && blen == 5);
    CHECK(static_cast<const uint8_t*>(bdata)[1] == 0xFF &&
          static_cast<const uint8_t*>(bdata)[4] == 0x42);
    CHECK(!p_labels.next().has_value());

    // Verify scalars including -0.0 bit pattern
    int64_t iv = 0;
    double fv = 0.0;
    bool bv = false;
    auto s_opt = p_scalars.next();
    CHECK(s_opt.has_value() && s_opt->Timestamp() == 1000 && s_opt->AsI64(&iv) && iv == -9876543210LL);
    s_opt = p_scalars.next();
    CHECK(s_opt.has_value() && s_opt->Timestamp() == 1500 && s_opt->AsF64(&fv) && std::signbit(fv));
    s_opt = p_scalars.next();
    CHECK(s_opt.has_value() && s_opt->Timestamp() == 2000 && s_opt->AsBool(&bv) && bv == false);
    s_opt = p_scalars.next();
    CHECK(s_opt.has_value() && s_opt->Timestamp() == 3000 && s_opt->AsBool(&bv) && bv == true);
    CHECK(!p_scalars.next().has_value());

    CHECK(g.wait_done().ok());
  }

  // Golden diff across swapped port order must match 100% bit-exactly by port name!
  const auto diff = lmflow_record::CompareRecordings(rec_path.string(), rec_copy_path.string());
  CHECK(diff.ok);
  CHECK(diff.ports_compared == 4);
  CHECK(diff.packets_compared == 10);
  CHECK(diff.total_mismatches == 0);
  CHECK(diff.max_float_abs_diff == 0.0);

  std::filesystem::remove(rec_path);
  std::filesystem::remove(rec_copy_path);
}

void TestWindowSlicingAndRealtimePacing() {
  const auto rec_path = MakeTempPath("_paced.lmrec");
  {
    lmflow_record::RecordingWriter w;
    std::string err;
    CHECK(w.Open(rec_path.string(), {"tick"}, true, &err));
    // 5 packets spaced 20ms apart (ts = 0, 20000, 40000, 60000, 80000 us)
    for (int i = 0; i < 5; ++i) {
      lmflow_record::RecordedPacket rec;
      rec.port_index = 0;
      rec.timestamp = static_cast<int64_t>(i) * 20000;
      rec.kind = lmflow_record::RecordTypeKind::I64;
      rec.i64_val = i;
      CHECK(w.WriteRecord(rec, nullptr, &err));
    }
    CHECK(w.Close(&err));
  }

  // Slice [20000, 60000] at 2.0x realtime -> 40ms span / 2.0 = ~20ms wall time, 3 packets!
  const std::string yaml =
      "output_ports: [tick]\n"
      "nodes:\n"
      "  - name: rep\n"
      "    kernel: PacketReplayer\n"
      "    output_ports: [tick]\n"
      "    options:\n"
      "      path: \"" +
      EscapeYamlStr(rec_path.string()) +
      "\"\n"
      "      pace: realtime\n"
      "      speed: 2.0\n"
      "      start_ts: 20000\n"
      "      end_ts: 60000\n";

  lmflow::Graph g;
  CHECK(g.init_from_yaml(yaml.c_str()).ok());
  auto poller = g.add_poller("tick");
  const auto t0 = std::chrono::steady_clock::now();
  CHECK(g.start().ok());
  std::vector<int64_t> ts_seen;
  while (auto pkt = poller.next()) {
    ts_seen.push_back(pkt->Timestamp());
  }
  CHECK(g.wait_done().ok());
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
          .count();
  CHECK(ts_seen.size() == 3);
  CHECK(ts_seen[0] == 20000 && ts_seen[1] == 40000 && ts_seen[2] == 60000);
  CHECK(elapsed_ms >= 15);  // Paced at ~20ms (tolerant of scheduler jitter)

  std::filesystem::remove(rec_path);
}

void TestCrcCorruptionTruncationAndGoldenDiffTolerances() {
  const auto golden_path = MakeTempPath("_golden.lmrec");
  const auto noisy_path = MakeTempPath("_noisy.lmrec");
  const auto corrupt_path = MakeTempPath("_corrupt.lmrec");
  const auto trunc_path = MakeTempPath("_trunc.lmrec");

  auto write_float_rec = [](const std::filesystem::path& path, float delta, int64_t ts_shift,
                            const std::string& meta_tag) {
    lmflow_record::RecordingWriter w;
    std::string err;
    CHECK(w.Open(path.string(), {"tensor"}, true, &err));
    lmflow_record::RecordedPacket rec;
    rec.port_index = 0;
    rec.timestamp = 100 + ts_shift;
    rec.kind = lmflow_record::RecordTypeKind::Buffer;
    rec.buf_ndim = 1;
    rec.buf_dtype = LMFLOW_DTYPE_F32;
    rec.buf_shape[0] = 4;
    const float vals[4] = {1.0f + delta, 2.0f - delta, 3.0f, 4.0f};
    rec.payload.resize(sizeof(vals));
    std::memcpy(rec.payload.data(), vals, sizeof(vals));
    lmflow_record::MetadataEntry m;
    m.key = "host";
    m.kind = lmflow_record::MetadataKind::Str;
    m.str_val = meta_tag;
    rec.metadata.push_back(m);
    CHECK(w.WriteRecord(rec, nullptr, &err));
    CHECK(w.Close(&err));
  };

  write_float_rec(golden_path, 0.0f, 0, "machine_a");
  write_float_rec(noisy_path, 1e-4f, 0, "machine_b");

  // Strict diff fails on both metadata and float delta
  const auto strict = lmflow_record::CompareRecordings(golden_path.string(), noisy_path.string());
  CHECK(!strict.ok);
  CHECK(strict.total_mismatches == 2);

  // Tolerance + ignore_metadata_keys passes cleanly
  lmflow_record::DiffOptions tol_opts;
  tol_opts.float_atol = 1e-3;
  tol_opts.ignore_metadata_keys.insert("host");
  const auto tol_ok =
      lmflow_record::CompareRecordings(golden_path.string(), noisy_path.string(), tol_opts);
  CHECK(tol_ok.ok);
  CHECK(tol_ok.max_float_abs_diff > 5e-5 && tol_ok.max_float_abs_diff < 2e-4);

  // Tight tolerance still catches the float delta
  tol_opts.float_atol = 1e-5;
  const auto tol_fail =
      lmflow_record::CompareRecordings(golden_path.string(), noisy_path.string(), tol_opts);
  CHECK(!tol_fail.ok);
  CHECK(tol_fail.total_mismatches == 1);

  // Bit-flip corruption must be caught by CRC32
  std::filesystem::copy_file(golden_path, corrupt_path,
                             std::filesystem::copy_options::overwrite_existing);
  {
    std::fstream f(corrupt_path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg(0, std::ios::end);
    const auto sz = f.tellg();
    CHECK(sz > 20);
    f.seekg(sz - std::streamoff(16));
    char byte = 0;
    f.read(&byte, 1);
    byte ^= 0x55;
    f.seekp(sz - std::streamoff(16));
    f.write(&byte, 1);
  }
  const auto bad_summary = lmflow_record::InspectRecording(corrupt_path.string(), true, false);
  CHECK(!bad_summary.ok);
  CHECK(bad_summary.error.find("CRC32") != std::string::npos);

  // Truncated EOS trailer rejected strictly, recovered when allow_truncated=true
  std::filesystem::copy_file(golden_path, trunc_path,
                             std::filesystem::copy_options::overwrite_existing);
  const auto orig_size = std::filesystem::file_size(trunc_path);
  std::filesystem::resize_file(trunc_path, orig_size - 12);  // chop EOS1 trailer
  CHECK(!lmflow_record::InspectRecording(trunc_path.string(), true, false).ok);
  const auto recovered = lmflow_record::InspectRecording(trunc_path.string(), true, true);
  CHECK(recovered.ok);
  CHECK(!recovered.eos_found);
  CHECK(recovered.total_packets == 1);

  std::filesystem::remove(golden_path);
  std::filesystem::remove(noisy_path);
  std::filesystem::remove(corrupt_path);
  std::filesystem::remove(trunc_path);
}

}  // namespace

int main() {
  TestMultiPortRoundtripAllTypesAndMetadata();
  TestWindowSlicingAndRealtimePacing();
  TestCrcCorruptionTruncationAndGoldenDiffTolerances();
  std::cout << "record_kernel_test: ALL PASSED\n";
  return 0;
}
