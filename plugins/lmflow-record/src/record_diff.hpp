#ifndef LMFLOW_RECORD_DIFF_HPP_
#define LMFLOW_RECORD_DIFF_HPP_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "record_format.hpp"

namespace lmflow_record {

struct DiffOptions {
  double float_atol = 0.0;
  double float_rtol = 0.0;
  bool verify_crc = true;
  bool allow_truncated = false;
  bool match_ports_by_name = true;
  size_t max_diffs = 50;
  std::set<std::string> ignore_metadata_keys;
  std::set<std::string> only_ports;  // empty => compare all ports
};

struct DiffMismatch {
  std::string port_name;
  size_t port_record_index = 0;
  int64_t golden_ts = LMFLOW_TS_UNSET;
  int64_t actual_ts = LMFLOW_TS_UNSET;
  std::string field;
  std::string message;
};

struct DiffReport {
  bool ok = true;
  size_t ports_compared = 0;
  size_t packets_compared = 0;
  size_t total_mismatches = 0;
  double max_float_abs_diff = 0.0;
  std::vector<DiffMismatch> mismatches;
  std::string error;  // non-empty if I/O or format error occurred
};

struct PortSummary {
  uint32_t index = 0;
  std::string name;
  uint64_t packet_count = 0;
  bool has_timestamps = false;
  int64_t min_ts = 0;
  int64_t max_ts = 0;
  std::set<std::string> types_seen;
};

struct RecordingSummary {
  bool ok = false;
  uint32_t version = 0;
  int64_t created_unix_us = 0;
  uint64_t total_packets = 0;
  uint64_t bytes_read = 0;
  bool eos_found = false;
  std::vector<PortSummary> ports;
  std::string error;
};

inline std::string EscapeJson(std::string_view input) {
  std::ostringstream oss;
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        oss << "\\" << '"';
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\b':
        oss << "\\b";
        break;
      case '\f':
        oss << "\\f";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        if (c < 0x20u) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<unsigned>(c) << std::dec;
        } else {
          oss << static_cast<char>(c);
        }
        break;
    }
  }
  return oss.str();
}

inline double HalfBitsToDouble(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) >> 15u) & 1u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t frac = static_cast<uint32_t>(h) & 0x3FFu;
  double val = 0.0;
  if (exp == 0u) {
    val = std::ldexp(static_cast<double>(frac), -24);
  } else if (exp == 31u) {
    if (frac == 0u) {
      val = std::numeric_limits<double>::infinity();
    } else {
      return std::numeric_limits<double>::quiet_NaN();
    }
  } else {
    val = std::ldexp(static_cast<double>(1024u + frac), static_cast<int>(exp) - 25);
  }
  return sign ? -val : val;
}

inline bool FloatsClose(double a, double b, double atol, double rtol, double* abs_diff_out) {
  if (atol == 0.0 && rtol == 0.0) {
    uint64_t ba = 0;
    uint64_t bb = 0;
    std::memcpy(&ba, &a, sizeof(ba));
    std::memcpy(&bb, &b, sizeof(bb));
    if (abs_diff_out) *abs_diff_out = (ba == bb) ? 0.0 : std::fabs(a - b);
    return ba == bb;
  }
  if (std::isnan(a) && std::isnan(b)) {
    if (abs_diff_out) *abs_diff_out = 0.0;
    return true;
  }
  if (std::isnan(a) || std::isnan(b)) {
    if (abs_diff_out) *abs_diff_out = std::numeric_limits<double>::infinity();
    return false;
  }
  if (std::isinf(a) || std::isinf(b)) {
    const bool same = (a == b);
    if (abs_diff_out) *abs_diff_out = same ? 0.0 : std::numeric_limits<double>::infinity();
    return same;
  }
  const double diff = std::fabs(a - b);
  if (abs_diff_out) *abs_diff_out = diff;
  return diff <= atol + rtol * std::max(std::fabs(a), std::fabs(b));
}

inline void RecordMismatch(DiffReport& report, const DiffOptions& opts, DiffMismatch m) {
  report.ok = false;
  ++report.total_mismatches;
  if (report.mismatches.size() < opts.max_diffs) {
    report.mismatches.push_back(std::move(m));
  }
}

inline bool LoadAllRecordsByPort(const std::string& path, bool verify_crc, bool allow_truncated,
                                 RecordingHeader* header_out,
                                 std::vector<std::vector<RecordedPacket>>* per_port_out,
                                 std::string* err) {
  RecordingReader reader;
  if (!reader.Open(path, verify_crc, allow_truncated, err)) return false;
  *header_out = reader.header();
  per_port_out->assign(header_out->ports.size(), {});
  while (true) {
    RecordedPacket rec;
    const auto st = reader.ReadNext(&rec, nullptr, err);
    if (st == RecordingReader::ReadStatus::Eof) break;
    if (st == RecordingReader::ReadStatus::Error) return false;
    (*per_port_out)[rec.port_index].push_back(std::move(rec));
  }
  return true;
}

inline DiffReport CompareRecordings(const std::string& golden_path, const std::string& actual_path,
                                    const DiffOptions& opts = {}) {
  DiffReport report;
  RecordingHeader golden_hdr;
  RecordingHeader actual_hdr;
  std::vector<std::vector<RecordedPacket>> golden_ports;
  std::vector<std::vector<RecordedPacket>> actual_ports;

  if (!LoadAllRecordsByPort(golden_path, opts.verify_crc, opts.allow_truncated, &golden_hdr,
                            &golden_ports, &report.error)) {
    report.ok = false;
    return report;
  }
  if (!LoadAllRecordsByPort(actual_path, opts.verify_crc, opts.allow_truncated, &actual_hdr,
                            &actual_ports, &report.error)) {
    report.ok = false;
    return report;
  }

  struct PortPair {
    std::string label;
    size_t golden_idx = 0;
    size_t actual_idx = 0;
  };
  std::vector<PortPair> pairs;

  if (opts.match_ports_by_name) {
    std::map<std::string, size_t> actual_by_name;
    for (size_t i = 0; i < actual_hdr.ports.size(); ++i) {
      actual_by_name[actual_hdr.ports[i].name] = i;
    }
    std::set<size_t> matched_actual;
    for (size_t gi = 0; gi < golden_hdr.ports.size(); ++gi) {
      const std::string& pname = golden_hdr.ports[gi].name;
      if (!opts.only_ports.empty() && opts.only_ports.count(pname) == 0) continue;
      auto it = actual_by_name.find(pname);
      if (it == actual_by_name.end()) {
        RecordMismatch(report, opts,
                       DiffMismatch{pname, 0, LMFLOW_TS_UNSET, LMFLOW_TS_UNSET, "ports",
                                    "port present in golden recording is missing in actual"});
        continue;
      }
      matched_actual.insert(it->second);
      pairs.push_back(PortPair{pname, gi, it->second});
    }
    if (opts.only_ports.empty()) {
      for (size_t ai = 0; ai < actual_hdr.ports.size(); ++ai) {
        if (matched_actual.count(ai) == 0) {
          RecordMismatch(
              report, opts,
              DiffMismatch{actual_hdr.ports[ai].name, 0, LMFLOW_TS_UNSET, LMFLOW_TS_UNSET, "ports",
                           "unexpected extra port in actual recording"});
        }
      }
    }
  } else {
    const size_t min_ports = std::min(golden_hdr.ports.size(), actual_hdr.ports.size());
    if (golden_hdr.ports.size() != actual_hdr.ports.size()) {
      RecordMismatch(report, opts,
                     DiffMismatch{"", 0, LMFLOW_TS_UNSET, LMFLOW_TS_UNSET, "ports",
                                  "port count mismatch: golden=" +
                                      std::to_string(golden_hdr.ports.size()) +
                                      ", actual=" + std::to_string(actual_hdr.ports.size())});
    }
    for (size_t i = 0; i < min_ports; ++i) {
      const std::string& pname = golden_hdr.ports[i].name;
      if (!opts.only_ports.empty() && opts.only_ports.count(pname) == 0) continue;
      pairs.push_back(PortPair{pname, i, i});
    }
  }

  report.ports_compared = pairs.size();

  for (const PortPair& pair : pairs) {
    const auto& g_list = golden_ports[pair.golden_idx];
    const auto& a_list = actual_ports[pair.actual_idx];
    if (g_list.size() != a_list.size()) {
      RecordMismatch(report, opts,
                     DiffMismatch{pair.label, std::min(g_list.size(), a_list.size()),
                                  LMFLOW_TS_UNSET, LMFLOW_TS_UNSET, "count",
                                  "packet count mismatch on port '" + pair.label + "': golden=" +
                                      std::to_string(g_list.size()) +
                                      ", actual=" + std::to_string(a_list.size())});
    }

    const size_t n = std::min(g_list.size(), a_list.size());
    for (size_t idx = 0; idx < n; ++idx) {
      const RecordedPacket& g = g_list[idx];
      const RecordedPacket& a = a_list[idx];
      ++report.packets_compared;

      if (g.timestamp != a.timestamp) {
        RecordMismatch(report, opts,
                       DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "timestamp",
                                    "timestamp mismatch: golden=" + std::to_string(g.timestamp) +
                                        ", actual=" + std::to_string(a.timestamp)});
      }

      if (g.kind != a.kind) {
        RecordMismatch(report, opts,
                       DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "type",
                                    std::string("packet type mismatch: golden=") +
                                        TypeKindName(g.kind) + ", actual=" + TypeKindName(a.kind)});
        continue;
      }

      // Compare metadata maps (excluding ignored keys).
      std::map<std::string, const MetadataEntry*> g_meta;
      std::map<std::string, const MetadataEntry*> a_meta;
      for (const auto& m : g.metadata) {
        if (opts.ignore_metadata_keys.count(m.key) == 0) g_meta[m.key] = &m;
      }
      for (const auto& m : a.metadata) {
        if (opts.ignore_metadata_keys.count(m.key) == 0) a_meta[m.key] = &m;
      }
      for (const auto& [k, gm] : g_meta) {
        auto it = a_meta.find(k);
        if (it == a_meta.end()) {
          RecordMismatch(report, opts,
                         DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "metadata." + k,
                                      "missing metadata key '" + k + "' in actual"});
          continue;
        }
        const MetadataEntry* am = it->second;
        if (gm->kind != am->kind) {
          RecordMismatch(report, opts,
                         DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "metadata." + k,
                                      "metadata type mismatch for key '" + k + "'"});
          continue;
        }
        bool match = true;
        if (gm->kind == MetadataKind::I64) {
          match = (gm->i64_val == am->i64_val);
        } else if (gm->kind == MetadataKind::F64) {
          double diff = 0.0;
          match = FloatsClose(gm->f64_val, am->f64_val, opts.float_atol, opts.float_rtol, &diff);
          if (std::isfinite(diff)) {
            report.max_float_abs_diff = std::max(report.max_float_abs_diff, diff);
          }
        } else if (gm->kind == MetadataKind::Bool) {
          match = (gm->bool_val == am->bool_val);
        } else if (gm->kind == MetadataKind::Str) {
          match = (gm->str_val == am->str_val);
        }
        if (!match) {
          RecordMismatch(report, opts,
                         DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "metadata." + k,
                                      "metadata value mismatch for key '" + k + "'"});
        }
      }
      for (const auto& [k, am] : a_meta) {
        (void)am;
        if (g_meta.count(k) == 0) {
          RecordMismatch(report, opts,
                         DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "metadata." + k,
                                      "unexpected extra metadata key '" + k + "' in actual"});
        }
      }

      // Compare payload by kind.
      switch (g.kind) {
        case RecordTypeKind::Empty:
          break;
        case RecordTypeKind::I64:
          if (g.i64_val != a.i64_val) {
            RecordMismatch(report, opts,
                           DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "payload",
                                        "I64 mismatch: golden=" + std::to_string(g.i64_val) +
                                            ", actual=" + std::to_string(a.i64_val)});
          }
          break;
        case RecordTypeKind::F64: {
          double diff = 0.0;
          const bool ok =
              FloatsClose(g.f64_val, a.f64_val, opts.float_atol, opts.float_rtol, &diff);
          if (std::isfinite(diff)) {
            report.max_float_abs_diff = std::max(report.max_float_abs_diff, diff);
          }
          if (!ok) {
            std::ostringstream msg;
            msg << "F64 mismatch: golden=" << std::setprecision(17) << g.f64_val
                << ", actual=" << a.f64_val << " (abs_diff=" << diff << ")";
            RecordMismatch(report, opts,
                           DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "payload",
                                        msg.str()});
          }
          break;
        }
        case RecordTypeKind::Bool:
          if (g.bool_val != a.bool_val) {
            RecordMismatch(
                report, opts,
                DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "payload",
                             std::string("Bool mismatch: golden=") +
                                 (g.bool_val ? "true" : "false") +
                                 ", actual=" + (a.bool_val ? "true" : "false")});
          }
          break;
        case RecordTypeKind::Bytes:
        case RecordTypeKind::Str:
          if (g.payload != a.payload) {
            std::ostringstream msg;
            msg << TypeKindName(g.kind) << " payload mismatch (golden_len=" << g.payload.size()
                << ", actual_len=" << a.payload.size() << ")";
            if (g.kind == RecordTypeKind::Str && g.payload.size() <= 128 &&
                a.payload.size() <= 128) {
              msg << ": golden=\""
                  << std::string(reinterpret_cast<const char*>(g.payload.data()), g.payload.size())
                  << "\", actual=\""
                  << std::string(reinterpret_cast<const char*>(a.payload.data()), a.payload.size())
                  << "\"";
            }
            RecordMismatch(report, opts,
                           DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "payload",
                                        msg.str()});
          }
          break;
        case RecordTypeKind::Buffer: {
          bool shape_same = (g.buf_ndim == a.buf_ndim && g.buf_dtype == a.buf_dtype &&
                             g.buf_device == a.buf_device);
          for (int32_t d = 0; shape_same && d < g.buf_ndim; ++d) {
            if (g.buf_shape[d] != a.buf_shape[d]) shape_same = false;
          }
          if (!shape_same) {
            RecordMismatch(report, opts,
                           DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "buffer.layout",
                                        "Buffer shape/dtype/device mismatch"});
            break;
          }
          const bool use_float_tol = (opts.float_atol > 0.0 || opts.float_rtol > 0.0) &&
                                     (g.buf_dtype == LMFLOW_DTYPE_F16 ||
                                      g.buf_dtype == LMFLOW_DTYPE_F32 ||
                                      g.buf_dtype == LMFLOW_DTYPE_F64);
          if (!use_float_tol) {
            if (g.payload != a.payload) {
              size_t first_byte = 0;
              const size_t min_len = std::min(g.payload.size(), a.payload.size());
              while (first_byte < min_len && g.payload[first_byte] == a.payload[first_byte]) {
                ++first_byte;
              }
              RecordMismatch(report, opts,
                             DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "buffer.data",
                                          "Buffer bit-exact mismatch at byte offset " +
                                              std::to_string(first_byte)});
            }
          } else {
            const size_t elem_size = lmflow_dtype_size(g.buf_dtype);
            const size_t count = elem_size > 0 ? g.payload.size() / elem_size : 0;
            size_t bad_count = 0;
            size_t first_bad = 0;
            double worst_diff = 0.0;
            double first_g = 0.0;
            double first_a = 0.0;
            for (size_t e = 0; e < count; ++e) {
              double gv = 0.0;
              double av = 0.0;
              if (g.buf_dtype == LMFLOW_DTYPE_F16) {
                uint16_t gh = 0;
                uint16_t ah = 0;
                std::memcpy(&gh, g.payload.data() + e * 2, 2);
                std::memcpy(&ah, a.payload.data() + e * 2, 2);
                gv = HalfBitsToDouble(gh);
                av = HalfBitsToDouble(ah);
              } else if (g.buf_dtype == LMFLOW_DTYPE_F32) {
                float gf = 0.0f;
                float af = 0.0f;
                std::memcpy(&gf, g.payload.data() + e * 4, 4);
                std::memcpy(&af, a.payload.data() + e * 4, 4);
                gv = static_cast<double>(gf);
                av = static_cast<double>(af);
              } else {
                std::memcpy(&gv, g.payload.data() + e * 8, 8);
                std::memcpy(&av, a.payload.data() + e * 8, 8);
              }
              double diff = 0.0;
              const bool ok = FloatsClose(gv, av, opts.float_atol, opts.float_rtol, &diff);
              if (std::isfinite(diff)) {
                report.max_float_abs_diff = std::max(report.max_float_abs_diff, diff);
                worst_diff = std::max(worst_diff, diff);
              }
              if (!ok) {
                if (bad_count == 0) {
                  first_bad = e;
                  first_g = gv;
                  first_a = av;
                }
                ++bad_count;
              }
            }
            if (bad_count > 0) {
              std::ostringstream msg;
              msg << "Buffer float mismatch (" << bad_count << "/" << count
                  << " elements exceed tolerance; first at flat index " << first_bad
                  << ": golden=" << first_g << ", actual=" << first_a
                  << ", max_abs_diff=" << worst_diff << ")";
              RecordMismatch(report, opts,
                             DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "buffer.data",
                                          msg.str()});
            }
          }
          break;
        }
        case RecordTypeKind::CustomRaw:
          if (g.custom_type_id != a.custom_type_id || g.custom_type_name != a.custom_type_name ||
              g.custom_type_size != a.custom_type_size ||
              g.custom_type_align != a.custom_type_align) {
            RecordMismatch(report, opts,
                           DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "custom.type",
                                        "Custom type descriptor mismatch: golden='" +
                                            g.custom_type_name + "', actual='" +
                                            a.custom_type_name + "'"});
          } else if (g.payload != a.payload) {
            size_t first_byte = 0;
            while (first_byte < g.payload.size() &&
                   g.payload[first_byte] == a.payload[first_byte]) {
              ++first_byte;
            }
            RecordMismatch(report, opts,
                           DiffMismatch{pair.label, idx, g.timestamp, a.timestamp, "custom.data",
                                        "Custom struct '" + g.custom_type_name +
                                            "' raw bytes differ at byte offset " +
                                            std::to_string(first_byte)});
          }
          break;
      }
    }
  }

  return report;
}

inline RecordingSummary InspectRecording(const std::string& path, bool verify_crc = true,
                                         bool allow_truncated = false) {
  RecordingSummary summary;
  RecordingReader reader;
  if (!reader.Open(path, verify_crc, allow_truncated, &summary.error)) {
    summary.ok = false;
    return summary;
  }
  summary.version = reader.header().version;
  summary.created_unix_us = reader.header().created_unix_us;
  summary.ports.reserve(reader.header().ports.size());
  for (const RecordedPort& p : reader.header().ports) {
    PortSummary ps;
    ps.index = p.index;
    ps.name = p.name;
    summary.ports.push_back(std::move(ps));
  }

  while (true) {
    RecordedPacket rec;
    const auto st = reader.ReadNext(&rec, nullptr, &summary.error);
    if (st == RecordingReader::ReadStatus::Eof) break;
    if (st == RecordingReader::ReadStatus::Error) {
      summary.ok = false;
      return summary;
    }
    PortSummary& ps = summary.ports[rec.port_index];
    ++ps.packet_count;
    if (!ps.has_timestamps) {
      ps.has_timestamps = true;
      ps.min_ts = rec.timestamp;
      ps.max_ts = rec.timestamp;
    } else {
      ps.min_ts = std::min(ps.min_ts, rec.timestamp);
      ps.max_ts = std::max(ps.max_ts, rec.timestamp);
    }
    if (rec.kind == RecordTypeKind::Buffer) {
      ps.types_seen.insert(std::string("Buffer<") + DTypeName(rec.buf_dtype) + ">");
    } else if (rec.kind == RecordTypeKind::CustomRaw) {
      ps.types_seen.insert("Custom<" + rec.custom_type_name + ">");
    } else {
      ps.types_seen.insert(TypeKindName(rec.kind));
    }
  }

  summary.total_packets = reader.records_read();
  summary.bytes_read = reader.bytes_read();
  summary.eos_found = reader.eos_found();
  summary.ok = true;
  return summary;
}

inline std::string FormatDiffReportJson(const DiffReport& r) {
  std::ostringstream oss;
  oss << "{"
      << "\"ok\":" << (r.ok ? "true" : "false") << ","
      << "\"ports_compared\":" << r.ports_compared << ","
      << "\"packets_compared\":" << r.packets_compared << ","
      << "\"total_mismatches\":" << r.total_mismatches << ","
      << "\"max_float_abs_diff\":" << std::setprecision(12) << r.max_float_abs_diff << ",";
  if (!r.error.empty()) {
    oss << "\"error\":\"" << EscapeJson(r.error) << "\",";
  }
  oss << "\"mismatches\":[";
  for (size_t i = 0; i < r.mismatches.size(); ++i) {
    const auto& m = r.mismatches[i];
    if (i > 0) oss << ",";
    oss << "{"
        << "\"port\":\"" << EscapeJson(m.port_name) << "\","
        << "\"index\":" << m.port_record_index << ","
        << "\"golden_ts\":" << m.golden_ts << ","
        << "\"actual_ts\":" << m.actual_ts << ","
        << "\"field\":\"" << EscapeJson(m.field) << "\","
        << "\"message\":\"" << EscapeJson(m.message) << "\""
        << "}";
  }
  oss << "]}";
  return oss.str();
}

inline std::string FormatSummaryJson(const RecordingSummary& s) {
  std::ostringstream oss;
  oss << "{"
      << "\"ok\":" << (s.ok ? "true" : "false") << ","
      << "\"version\":" << s.version << ","
      << "\"created_unix_us\":" << s.created_unix_us << ","
      << "\"total_packets\":" << s.total_packets << ","
      << "\"bytes_read\":" << s.bytes_read << ","
      << "\"eos_found\":" << (s.eos_found ? "true" : "false") << ",";
  if (!s.error.empty()) {
    oss << "\"error\":\"" << EscapeJson(s.error) << "\",";
  }
  oss << "\"ports\":[";
  for (size_t i = 0; i < s.ports.size(); ++i) {
    const auto& p = s.ports[i];
    if (i > 0) oss << ",";
    oss << "{"
        << "\"index\":" << p.index << ","
        << "\"name\":\"" << EscapeJson(p.name) << "\","
        << "\"packet_count\":" << p.packet_count << ","
        << "\"min_ts\":" << (p.has_timestamps ? p.min_ts : 0) << ","
        << "\"max_ts\":" << (p.has_timestamps ? p.max_ts : 0) << ","
        << "\"types\":[";
    bool first = true;
    for (const auto& t : p.types_seen) {
      if (!first) oss << ",";
      first = false;
      oss << "\"" << EscapeJson(t) << "\"";
    }
    oss << "]}";
  }
  oss << "]}";
  return oss.str();
}

}  // namespace lmflow_record

#endif  // LMFLOW_RECORD_DIFF_HPP_
