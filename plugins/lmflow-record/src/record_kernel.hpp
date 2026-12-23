#ifndef LMFLOW_RECORD_KERNEL_HPP_
#define LMFLOW_RECORD_KERNEL_HPP_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <lmflow/flow.hpp>

#include "record_format.hpp"

namespace lmflow_record {

class PacketRecorderKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    const size_t n_in = c.NumInputs();
    const size_t n_out = c.NumOutputs();
    if (n_in == 0) {
      throw std::invalid_argument("PacketRecorder requires at least 1 input port");
    }
    if (n_out != 0) {
      throw std::invalid_argument("PacketRecorder is a sink kernel and accepts 0 output ports");
    }
    for (size_t i = 0; i < n_in; ++i) {
      c.InputSetAny(i);
    }
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    const char* path = nullptr;
    if (cc.RequireOption("path", &path) != LMFLOW_OK || !path || path[0] == '\0') {
      return cc.Fail("PacketRecorder requires non-empty string option 'path'");
    }
    path_ = path;
    flush_each_ = cc.OptionBool("flush_each", false);
    allow_custom_types_ = cc.OptionBool("allow_custom_types", true);

    const size_t n_in = cc.NumInputs();
    port_names_.clear();
    port_names_.reserve(n_in);
    const size_t override_count = cc.OptionCount("port_names");
    if (override_count > 0) {
      if (override_count != n_in) {
        return cc.Fail("PacketRecorder option 'port_names' length must match NumInputs()");
      }
      std::vector<const char*> raw_names(override_count, nullptr);
      cc.OptionArray("port_names", raw_names.data(), override_count);
      for (size_t i = 0; i < n_in; ++i) {
        if (!raw_names[i] || raw_names[i][0] == '\0') {
          return cc.Fail("PacketRecorder option 'port_names' entries must be non-empty");
        }
        port_names_.emplace_back(raw_names[i]);
      }
    } else {
      for (size_t i = 0; i < n_in; ++i) {
        const char* name = cc.InputName(i);
        if (name && name[0] != '\0') {
          port_names_.emplace_back(name);
        } else {
          port_names_.push_back("in_" + std::to_string(i));
        }
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    std::string err;
    if (!writer_.Open(path_, port_names_, flush_each_, &err)) {
      return cc.Fail(err.c_str());
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const size_t n_in = cc.NumInputs();
    for (size_t i = 0; i < n_in; ++i) {
      const size_t count = cc.InputCount(i);
      for (size_t k = 0; k < count; ++k) {
        lmflow::Packet pkt = cc.InputAt(i, k);
        if (pkt.IsEmpty()) continue;
        RecordedPacket rec;
        std::string err;
        if (!EncodePacket(static_cast<uint32_t>(i), pkt.Raw(), allow_custom_types_, &rec, &err)) {
          return cc.Fail(err.c_str());
        }
        uint64_t bytes = 0;
        if (!writer_.WriteRecord(rec, &bytes, &err)) {
          return cc.Fail(err.c_str());
        }
        cc.CounterAdd("packets_recorded", 1);
        cc.CounterAdd("bytes_written", static_cast<int64_t>(bytes));
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    std::string err;
    if (!writer_.Close(&err)) {
      return cc.Fail(err.c_str());
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    writer_.Close(nullptr);
    return lmflow::Status::Ok();
  }

 private:
  std::string path_;
  bool flush_each_ = false;
  bool allow_custom_types_ = true;
  std::vector<std::string> port_names_;
  RecordingWriter writer_;
};

class PacketReplayerKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    const size_t n_in = c.NumInputs();
    const size_t n_out = c.NumOutputs();
    if (n_in != 0) {
      throw std::invalid_argument("PacketReplayer is a source kernel and accepts 0 input ports");
    }
    if (n_out == 0) {
      throw std::invalid_argument("PacketReplayer requires at least 1 output port");
    }
    for (size_t i = 0; i < n_out; ++i) {
      c.OutputSetAny(i);
    }
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    const char* path = nullptr;
    if (cc.RequireOption("path", &path) != LMFLOW_OK || !path || path[0] == '\0') {
      return cc.Fail("PacketReplayer requires non-empty string option 'path'");
    }
    path_ = path;

    const std::string pace = cc.OptionStr("pace", "full_speed");
    if (pace == "full_speed") {
      realtime_ = false;
    } else if (pace == "realtime") {
      realtime_ = true;
    } else {
      return cc.Fail("PacketReplayer option 'pace' must be 'full_speed' or 'realtime'");
    }

    speed_ = cc.OptionF64("speed", 1.0);
    if (!std::isfinite(speed_) || speed_ <= 0.0) {
      return cc.Fail("PacketReplayer option 'speed' must be a finite number > 0");
    }

    port_map_mode_ = cc.OptionStr("port_map", "name_or_index");
    if (port_map_mode_ != "name_or_index" && port_map_mode_ != "name" && port_map_mode_ != "index") {
      return cc.Fail("PacketReplayer option 'port_map' must be 'name_or_index', 'name', or 'index'");
    }

    has_start_ts_ = cc.HasOption("start_ts");
    start_ts_ = has_start_ts_ ? cc.OptionI64("start_ts", LMFLOW_TS_MIN) : LMFLOW_TS_MIN;
    has_end_ts_ = cc.HasOption("end_ts");
    end_ts_ = has_end_ts_ ? cc.OptionI64("end_ts", LMFLOW_TS_MAX) : LMFLOW_TS_MAX;
    if (has_start_ts_ && has_end_ts_ && start_ts_ > end_ts_) {
      return cc.Fail("PacketReplayer option 'start_ts' must be <= 'end_ts'");
    }

    verify_crc_ = cc.OptionBool("verify_crc", true);
    allow_truncated_ = cc.OptionBool("allow_truncated", false);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    reader_.Close();
    peek_.reset();
    peek_bytes_ = 0;
    wall_origin_set_ = false;
    first_ts_ = 0;
    recorded_to_output_.clear();

    std::string err;
    if (!reader_.Open(path_, verify_crc_, allow_truncated_, &err)) {
      return cc.Fail(err.c_str());
    }

    if (!BuildPortMapping(cc, &err)) {
      reader_.Close();
      return cc.Fail(err.c_str());
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    std::string err;
    if (!EnsurePeeked(&err)) {
      if (!err.empty()) return cc.Fail(err.c_str());
      cc.SourceDone();
      return lmflow::Status::Ok();
    }

    const int64_t tick_ts = peek_->timestamp;

    if (realtime_) {
      const auto now = std::chrono::steady_clock::now();
      if (!wall_origin_set_) {
        wall_origin_set_ = true;
        wall_origin_ = now;
        first_ts_ = tick_ts;
      } else if (tick_ts > first_ts_) {
        const double scaled_us = static_cast<double>(tick_ts - first_ts_) / speed_;
        const auto target =
            wall_origin_ + std::chrono::microseconds(static_cast<int64_t>(std::llround(scaled_us)));
        if (target > now) {
          const auto remaining_us =
              std::chrono::duration_cast<std::chrono::microseconds>(target - now).count();
          if (remaining_us >= 2000) {
            // Yield cooperatively so worker threads stay free and cancel() wakes immediately.
            cc.SourceYield(static_cast<uint64_t>(remaining_us / 1000));
            return lmflow::Status::Ok();
          }
          std::this_thread::sleep_until(target);
        }
      }
    }

    const size_t n_out = cc.NumOutputs();
    std::vector<bool> emitted_this_tick(n_out, false);

    while (peek_.has_value() && peek_->timestamp == tick_ts) {
      const int mapped = recorded_to_output_[peek_->port_index];
      if (mapped < 0) {
        // Recorded port not wired to any output port; discard and continue.
        peek_.reset();
        peek_bytes_ = 0;
        if (!EnsurePeeked(&err)) {
          if (!err.empty()) return cc.Fail(err.c_str());
          break;
        }
        continue;
      }
      const size_t out_idx = static_cast<size_t>(mapped);
      if (emitted_this_tick[out_idx]) {
        // Never emit two packets on the same output port in the same tick.
        break;
      }

      lmflow::Packet pkt;
      if (!DecodePacketToLmFlow(*peek_, &pkt, &err)) {
        return cc.Fail(err.c_str());
      }
      const uint64_t bytes = peek_bytes_;
      peek_.reset();
      peek_bytes_ = 0;

      cc.Emit(out_idx, std::move(pkt));
      emitted_this_tick[out_idx] = true;
      cc.CounterAdd("packets_replayed", 1);
      cc.CounterAdd("bytes_read", static_cast<int64_t>(bytes));

      if (!EnsurePeeked(&err)) {
        if (!err.empty()) return cc.Fail(err.c_str());
        break;
      }
    }

    if (!peek_.has_value()) {
      cc.SourceDone();
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override {
    reader_.Close();
    peek_.reset();
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    reader_.Close();
    peek_.reset();
    return lmflow::Status::Ok();
  }

 private:
  bool BuildPortMapping(lmflow::Context& cc, std::string* err) {
    const auto& rec_ports = reader_.header().ports;
    const size_t n_out = cc.NumOutputs();
    recorded_to_output_.assign(rec_ports.size(), -1);

    std::map<std::string, size_t> rec_by_name;
    for (size_t i = 0; i < rec_ports.size(); ++i) {
      rec_by_name[rec_ports[i].name] = i;
    }

    auto try_map_by_name = [&](std::vector<int>* out_map, std::string* missing_name) -> bool {
      out_map->assign(rec_ports.size(), -1);
      for (size_t out_idx = 0; out_idx < n_out; ++out_idx) {
        const char* oname = cc.OutputName(out_idx);
        const std::string key = (oname && oname[0] != '\0') ? std::string(oname) : std::string();
        auto it = rec_by_name.find(key);
        if (it == rec_by_name.end()) {
          if (missing_name) *missing_name = key;
          return false;
        }
        if ((*out_map)[it->second] != -1) {
          if (missing_name) *missing_name = "duplicate output port '" + key + "'";
          return false;
        }
        (*out_map)[it->second] = static_cast<int>(out_idx);
      }
      return true;
    };

    if (port_map_mode_ == "name") {
      std::string missing;
      if (!try_map_by_name(&recorded_to_output_, &missing)) {
        if (err) {
          *err = "PacketReplayer port_map='name': output port '" + missing +
                 "' not found in recording header";
        }
        return false;
      }
      return true;
    }

    if (port_map_mode_ == "index") {
      if (n_out > rec_ports.size()) {
        if (err) {
          *err = "PacketReplayer port_map='index': graph declares " + std::to_string(n_out) +
                 " output ports, but recording only contains " + std::to_string(rec_ports.size());
        }
        return false;
      }
      for (size_t i = 0; i < n_out; ++i) {
        recorded_to_output_[i] = static_cast<int>(i);
      }
      return true;
    }

    // name_or_index: prefer exact name match when every output name exists in the recording;
    // otherwise fall back to positional 0..N-1 mapping if counts are compatible.
    std::string ignored;
    if (try_map_by_name(&recorded_to_output_, &ignored)) {
      return true;
    }
    if (n_out <= rec_ports.size()) {
      recorded_to_output_.assign(rec_ports.size(), -1);
      for (size_t i = 0; i < n_out; ++i) {
        recorded_to_output_[i] = static_cast<int>(i);
      }
      return true;
    }
    if (err) {
      *err = "PacketReplayer could not map " + std::to_string(n_out) +
             " output ports to recording with " + std::to_string(rec_ports.size()) + " ports";
    }
    return false;
  }

  bool EnsurePeeked(std::string* err) {
    while (!peek_.has_value()) {
      RecordedPacket rec;
      uint64_t bytes = 0;
      const auto st = reader_.ReadNext(&rec, &bytes, err);
      if (st == RecordingReader::ReadStatus::Eof) return false;
      if (st == RecordingReader::ReadStatus::Error) return false;
      if (has_start_ts_ && rec.timestamp < start_ts_) continue;
      if (has_end_ts_ && rec.timestamp > end_ts_) continue;
      if (recorded_to_output_[rec.port_index] < 0) continue;
      peek_ = std::move(rec);
      peek_bytes_ = bytes;
      return true;
    }
    return true;
  }

  std::string path_;
  bool realtime_ = false;
  double speed_ = 1.0;
  std::string port_map_mode_ = "name_or_index";
  bool has_start_ts_ = false;
  int64_t start_ts_ = LMFLOW_TS_MIN;
  bool has_end_ts_ = false;
  int64_t end_ts_ = LMFLOW_TS_MAX;
  bool verify_crc_ = true;
  bool allow_truncated_ = false;

  RecordingReader reader_;
  std::vector<int> recorded_to_output_;
  std::optional<RecordedPacket> peek_;
  uint64_t peek_bytes_ = 0;

  bool wall_origin_set_ = false;
  std::chrono::steady_clock::time_point wall_origin_{};
  int64_t first_ts_ = 0;
};

}  // namespace lmflow_record

#endif  // LMFLOW_RECORD_KERNEL_HPP_
