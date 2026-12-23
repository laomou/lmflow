#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "record_diff.hpp"

namespace {

void PrintUsage() {
  std::cerr
      << "Usage:\n"
      << "  lmflow-record-diff compare <golden.lmrec> <actual.lmrec> [options]\n"
      << "  lmflow-record-diff inspect <file.lmrec> [--json] [--no-crc] [--allow-truncated]\n\n"
      << "Compare options:\n"
      << "  --json                       Emit structured JSON diff report\n"
      << "  --float-atol <val>           Absolute tolerance for F64 scalars and F16/F32/F64 buffers (default: 0 = bit-exact)\n"
      << "  --float-rtol <val>           Relative tolerance for floating-point values (default: 0 = bit-exact)\n"
      << "  --ignore-metadata-key <key>  Ignore a packet metadata key (repeatable)\n"
      << "  --ports <a,b,...>            Compare only the listed port names\n"
      << "  --match-by-index             Match ports positionally instead of by name\n"
      << "  --max-diffs <N>              Maximum detailed mismatches to report (default: 50)\n"
      << "  --no-crc                     Skip per-record CRC32 verification\n"
      << "  --allow-truncated            Allow recordings without EOS1 trailer\n";
}

bool ParseDouble(const char* s, double* out) {
  if (!s || s[0] == '\0') return false;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (!end || *end != '\0' || !std::isfinite(v) || v < 0.0) return false;
  *out = v;
  return true;
}

bool ParseSize(const char* s, size_t* out) {
  if (!s || s[0] == '\0') return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (!end || *end != '\0') return false;
  *out = static_cast<size_t>(v);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    PrintUsage();
    return 2;
  }

  const std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help") {
    PrintUsage();
    return 0;
  }

  if (cmd == "inspect") {
    if (argc < 3) {
      PrintUsage();
      return 2;
    }
    const std::string path = argv[2];
    bool json = false;
    bool verify_crc = true;
    bool allow_truncated = false;
    for (int i = 3; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--json") {
        json = true;
      } else if (arg == "--no-crc") {
        verify_crc = false;
      } else if (arg == "--allow-truncated") {
        allow_truncated = true;
      } else {
        std::cerr << "Unknown option: " << arg << "\n";
        return 2;
      }
    }
    const auto summary = lmflow_record::InspectRecording(path, verify_crc, allow_truncated);
    if (json) {
      std::cout << lmflow_record::FormatSummaryJson(summary) << "\n";
    } else if (!summary.ok) {
      std::cerr << "ERROR: " << summary.error << "\n";
    } else {
      std::cout << "LMREC v" << summary.version << " — " << summary.total_packets << " packets ("
                << summary.bytes_read << " bytes, eos=" << (summary.eos_found ? "yes" : "no")
                << ")\n";
      for (const auto& p : summary.ports) {
        std::cout << "  [" << p.index << "] " << p.name << ": " << p.packet_count << " packets";
        if (p.has_timestamps) {
          std::cout << ", ts=[" << p.min_ts << ", " << p.max_ts << "]";
        }
        if (!p.types_seen.empty()) {
          std::cout << ", types={";
          bool first = true;
          for (const auto& t : p.types_seen) {
            if (!first) std::cout << ", ";
            first = false;
            std::cout << t;
          }
          std::cout << "}";
        }
        std::cout << "\n";
      }
    }
    return summary.ok ? 0 : 2;
  }

  if (cmd == "compare") {
    if (argc < 4) {
      PrintUsage();
      return 2;
    }
    const std::string golden_path = argv[2];
    const std::string actual_path = argv[3];
    lmflow_record::DiffOptions opts;
    bool json = false;

    for (int i = 4; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--json") {
        json = true;
      } else if (arg == "--float-atol" && i + 1 < argc) {
        if (!ParseDouble(argv[++i], &opts.float_atol)) {
          std::cerr << "Invalid --float-atol value\n";
          return 2;
        }
      } else if (arg == "--float-rtol" && i + 1 < argc) {
        if (!ParseDouble(argv[++i], &opts.float_rtol)) {
          std::cerr << "Invalid --float-rtol value\n";
          return 2;
        }
      } else if (arg == "--ignore-metadata-key" && i + 1 < argc) {
        opts.ignore_metadata_keys.insert(argv[++i]);
      } else if (arg == "--ports" && i + 1 < argc) {
        std::stringstream ss(argv[++i]);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) opts.only_ports.insert(item);
        }
      } else if (arg == "--match-by-index") {
        opts.match_ports_by_name = false;
      } else if (arg == "--max-diffs" && i + 1 < argc) {
        if (!ParseSize(argv[++i], &opts.max_diffs)) {
          std::cerr << "Invalid --max-diffs value\n";
          return 2;
        }
      } else if (arg == "--no-crc") {
        opts.verify_crc = false;
      } else if (arg == "--allow-truncated") {
        opts.allow_truncated = true;
      } else {
        std::cerr << "Unknown or incomplete option: " << arg << "\n";
        return 2;
      }
    }

    const auto report = lmflow_record::CompareRecordings(golden_path, actual_path, opts);
    if (json) {
      std::cout << lmflow_record::FormatDiffReportJson(report) << "\n";
    } else if (!report.error.empty()) {
      std::cerr << "ERROR: " << report.error << "\n";
    } else if (report.ok) {
      std::cout << "MATCH: " << report.packets_compared << " packets across "
                << report.ports_compared << " port(s) matched (max_float_abs_diff="
                << report.max_float_abs_diff << ")\n";
    } else {
      std::cerr << "MISMATCH: " << report.total_mismatches << " difference(s) across "
                << report.packets_compared << " packet(s):\n";
      for (const auto& m : report.mismatches) {
        std::cerr << "  port='" << m.port_name << "' #" << m.port_record_index << " [" << m.field
                  << "]: " << m.message << "\n";
      }
    }
    if (!report.error.empty()) return 2;
    return report.ok ? 0 : 1;
  }

  std::cerr << "Unknown subcommand: " << cmd << "\n";
  PrintUsage();
  return 2;
}
