#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <lmflow/flow.h>

namespace lmflow_rtsp {

inline std::string ToLowerAscii(const std::string& input) {
  std::string out = input;
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

inline std::string ToUpperAscii(const std::string& input) {
  std::string out = input;
  for (char& ch : out) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return out;
}

inline std::string TrimAscii(const std::string& input) {
  size_t begin = 0;
  while (begin < input.size() &&
         std::isspace(static_cast<unsigned char>(input[begin]))) {
    ++begin;
  }
  size_t end = input.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(input[end - 1]))) {
    --end;
  }
  return input.substr(begin, end - begin);
}

inline bool ContainsControlChars(const std::string& s) {
  for (unsigned char ch : s) {
    if (ch < 0x20 || ch == 0x7f) return true;
  }
  return false;
}

// ---------- Base64 ----------

inline std::string Base64Encode(const std::string& input) {
  static constexpr char kTable[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((input.size() + 2) / 3) * 4);
  size_t i = 0;
  while (i + 3 <= input.size()) {
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8) |
        static_cast<uint32_t>(static_cast<unsigned char>(input[i + 2]));
    out.push_back(kTable[(v >> 18) & 0x3F]);
    out.push_back(kTable[(v >> 12) & 0x3F]);
    out.push_back(kTable[(v >> 6) & 0x3F]);
    out.push_back(kTable[v & 0x3F]);
    i += 3;
  }
  if (i < input.size()) {
    const uint32_t b0 = static_cast<unsigned char>(input[i]);
    const uint32_t b1 = (i + 1 < input.size()) ? static_cast<unsigned char>(input[i + 1]) : 0;
    const uint32_t v = (b0 << 16) | (b1 << 8);
    out.push_back(kTable[(v >> 18) & 0x3F]);
    out.push_back(kTable[(v >> 12) & 0x3F]);
    out.push_back((i + 1 < input.size()) ? kTable[(v >> 6) & 0x3F] : '=');
    out.push_back('=');
  }
  return out;
}

inline bool Base64Decode(const std::string& input, std::vector<uint8_t>* out) {
  if (!out) return false;
  out->clear();
  auto decode_char = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : input) {
    if (std::isspace(c)) continue;
    if (c == '=') break;
    const int d = decode_char(c);
    if (d < 0) return false;
    val = (val << 6) | static_cast<uint32_t>(d);
    bits += 6;
    if (bits >= 0) {
      out->push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return true;
}

// ---------- RFC 1321 MD5 (for RTSP Digest Auth) ----------

inline std::string Md5Hex(const std::string& msg) {
  static constexpr uint32_t kShifts[64] = {
      7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
      5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
      4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
      6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
  static constexpr uint32_t kConst[64] = {
      0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
      0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
      0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
      0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
      0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
      0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
      0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
      0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
      0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
      0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
      0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};

  std::vector<uint8_t> data(msg.begin(), msg.end());
  const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8u;
  data.push_back(0x80u);
  while ((data.size() % 64u) != 56u) {
    data.push_back(0x00u);
  }
  for (int i = 0; i < 8; ++i) {
    data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
  }

  uint32_t a0 = 0x67452301u;
  uint32_t b0 = 0xefcdab89u;
  uint32_t c0 = 0x98badcfeu;
  uint32_t d0 = 0x10325476u;

  for (size_t offset = 0; offset < data.size(); offset += 64u) {
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) {
      const size_t p = offset + static_cast<size_t>(i) * 4u;
      m[i] = static_cast<uint32_t>(data[p]) |
             (static_cast<uint32_t>(data[p + 1]) << 8) |
             (static_cast<uint32_t>(data[p + 2]) << 16) |
             (static_cast<uint32_t>(data[p + 3]) << 24);
    }
    uint32_t a = a0, b = b0, c = c0, d = d0;
    for (uint32_t i = 0; i < 64u; ++i) {
      uint32_t f = 0, g = 0;
      if (i < 16u) {
        f = (b & c) | ((~b) & d);
        g = i;
      } else if (i < 32u) {
        f = (d & b) | ((~d) & c);
        g = (5u * i + 1u) % 16u;
      } else if (i < 48u) {
        f = b ^ c ^ d;
        g = (3u * i + 5u) % 16u;
      } else {
        f = c ^ (b | (~d));
        g = (7u * i) % 16u;
      }
      const uint32_t tmp = d;
      d = c;
      c = b;
      const uint32_t x = a + f + kConst[i] + m[g];
      b = b + ((x << kShifts[i]) | (x >> (32u - kShifts[i])));
      a = tmp;
    }
    a0 += a;
    b0 += b;
    c0 += c;
    d0 += d;
  }

  static constexpr char kHex[] = "0123456789abcdef";
  const uint32_t words[4] = {a0, b0, c0, d0};
  std::string hex;
  hex.reserve(32);
  for (uint32_t w : words) {
    for (int i = 0; i < 4; ++i) {
      const uint8_t byte = static_cast<uint8_t>((w >> (i * 8)) & 0xFFu);
      hex.push_back(kHex[(byte >> 4) & 0xFu]);
      hex.push_back(kHex[byte & 0xFu]);
    }
  }
  return hex;
}

// ---------- RTSP URL ----------

struct RtspUrl {
  std::string host;
  uint16_t port = 554;
  std::string path = "/";
  std::string username;
  std::string password;
  bool is_ipv6 = false;

  std::string RequestUri() const {
    std::string uri = "rtsp://";
    if (is_ipv6) {
      uri += "[" + host + "]";
    } else {
      uri += host;
    }
    if (port != 554) {
      uri += ":" + std::to_string(port);
    }
    uri += path;
    return uri;
  }
};

inline bool ParseRtspUrl(const std::string& raw, RtspUrl* out, std::string* error) {
  if (!out) return false;
  *out = RtspUrl{};
  if (raw.empty() || ContainsControlChars(raw)) {
    if (error) *error = "invalid RTSP url: empty or contains control characters";
    return false;
  }
  static constexpr const char* kScheme = "rtsp://";
  if (raw.size() <= 7 || ToLowerAscii(raw.substr(0, 7)) != kScheme) {
    if (error) *error = "invalid RTSP url: must start with rtsp://";
    return false;
  }

  const size_t auth_start = 7;
  const size_t slash_pos = raw.find('/', auth_start);
  const size_t query_pos = raw.find('?', auth_start);
  const size_t path_pos = std::min(slash_pos, query_pos);
  const std::string authority =
      (path_pos == std::string::npos) ? raw.substr(auth_start) : raw.substr(auth_start, path_pos - auth_start);
  if (path_pos == std::string::npos) {
    out->path = "/";
  } else if (raw[path_pos] == '?') {
    out->path = "/" + raw.substr(path_pos);
  } else {
    out->path = raw.substr(path_pos);
  }

  if (authority.empty()) {
    if (error) *error = "invalid RTSP url: missing host";
    return false;
  }

  std::string hostport = authority;
  const size_t at_pos = authority.rfind('@');
  if (at_pos != std::string::npos) {
    const std::string userinfo = authority.substr(0, at_pos);
    hostport = authority.substr(at_pos + 1);
    const size_t colon = userinfo.find(':');
    if (colon == std::string::npos) {
      out->username = userinfo;
    } else {
      out->username = userinfo.substr(0, colon);
      out->password = userinfo.substr(colon + 1);
    }
  }

  if (hostport.empty()) {
    if (error) *error = "invalid RTSP url: missing host after credentials";
    return false;
  }

  std::string port_str;
  if (hostport.front() == '[') {
    const size_t close = hostport.find(']');
    if (close == std::string::npos) {
      if (error) *error = "invalid RTSP url: unterminated IPv6 bracket";
      return false;
    }
    out->host = hostport.substr(1, close - 1);
    out->is_ipv6 = true;
    if (close + 1 < hostport.size()) {
      if (hostport[close + 1] != ':') {
        if (error) *error = "invalid RTSP url: unexpected characters after IPv6 host";
        return false;
      }
      port_str = hostport.substr(close + 2);
    }
  } else {
    const size_t colon = hostport.rfind(':');
    if (colon != std::string::npos) {
      out->host = hostport.substr(0, colon);
      port_str = hostport.substr(colon + 1);
    } else {
      out->host = hostport;
    }
  }

  if (out->host.empty()) {
    if (error) *error = "invalid RTSP url: empty host";
    return false;
  }
  if (!port_str.empty()) {
    uint64_t parsed = 0;
    for (char ch : port_str) {
      if (!std::isdigit(static_cast<unsigned char>(ch))) {
        if (error) *error = "invalid RTSP url: non-numeric port";
        return false;
      }
      parsed = parsed * 10 + static_cast<uint64_t>(ch - '0');
      if (parsed > 65535) {
        if (error) *error = "invalid RTSP url: port out of range 1..65535";
        return false;
      }
    }
    if (parsed == 0) {
      if (error) *error = "invalid RTSP url: port must be >= 1";
      return false;
    }
    out->port = static_cast<uint16_t>(parsed);
  }
  return true;
}

// ---------- RTSP Auth ----------

struct RtspAuthState {
  enum class Mode { kNone, kBasic, kDigest };
  Mode mode = Mode::kNone;
  std::string realm;
  std::string nonce;
  std::string opaque;
  bool use_qop_auth = false;
  uint32_t nc = 0;

  static std::string ExtractQuotedOrToken(const std::string& header, const std::string& key) {
    const std::string lower = ToLowerAscii(header);
    const std::string needle = ToLowerAscii(key) + "=";
    size_t pos = lower.find(needle);
    while (pos != std::string::npos) {
      if (pos == 0 || header[pos - 1] == ' ' || header[pos - 1] == ',' || header[pos - 1] == '\t') {
        size_t vstart = pos + needle.size();
        if (vstart >= header.size()) return "";
        if (header[vstart] == '"') {
          ++vstart;
          const size_t vend = header.find('"', vstart);
          if (vend == std::string::npos) return header.substr(vstart);
          return header.substr(vstart, vend - vstart);
        }
        size_t vend = vstart;
        while (vend < header.size() && header[vend] != ',' && header[vend] != ' ') {
          ++vend;
        }
        return header.substr(vstart, vend - vstart);
      }
      pos = lower.find(needle, pos + 1);
    }
    return "";
  }

  bool ParseChallenge(const std::string& www_authenticate) {
    const std::string trimmed = TrimAscii(www_authenticate);
    const std::string lower = ToLowerAscii(trimmed);
    if (lower.rfind("digest ", 0) == 0) {
      mode = Mode::kDigest;
      realm = ExtractQuotedOrToken(trimmed, "realm");
      nonce = ExtractQuotedOrToken(trimmed, "nonce");
      opaque = ExtractQuotedOrToken(trimmed, "opaque");
      const std::string qop = ToLowerAscii(ExtractQuotedOrToken(trimmed, "qop"));
      use_qop_auth = (qop.find("auth") != std::string::npos);
      nc = 0;
      return !nonce.empty();
    }
    if (lower.rfind("basic", 0) == 0) {
      mode = Mode::kBasic;
      return true;
    }
    return false;
  }

  std::string BuildHeader(const std::string& method,
                          const std::string& uri,
                          const std::string& username,
                          const std::string& password) {
    if (username.empty() && password.empty()) return "";
    if (mode == Mode::kBasic) {
      return "Basic " + Base64Encode(username + ":" + password);
    }
    if (mode == Mode::kDigest) {
      const std::string ha1 = Md5Hex(username + ":" + realm + ":" + password);
      const std::string ha2 = Md5Hex(method + ":" + uri);
      std::string response;
      std::string header = "Digest username=\"" + username + "\", realm=\"" + realm +
                           "\", nonce=\"" + nonce + "\", uri=\"" + uri + "\"";
      if (use_qop_auth) {
        ++nc;
        char nc_buf[16];
        std::snprintf(nc_buf, sizeof(nc_buf), "%08x", nc);
        const std::string cnonce = "lmflow01";
        response = Md5Hex(ha1 + ":" + nonce + ":" + nc_buf + ":" + cnonce + ":auth:" + ha2);
        header += ", qop=auth, nc=" + std::string(nc_buf) + ", cnonce=\"" + cnonce + "\"";
      } else {
        response = Md5Hex(ha1 + ":" + nonce + ":" + ha2);
      }
      header += ", response=\"" + response + "\"";
      if (!opaque.empty()) {
        header += ", opaque=\"" + opaque + "\"";
      }
      return header;
    }
    return "";
  }
};

// ---------- RTSP Response & Interleaved Demux ----------

struct RtspResponse {
  int status_code = 0;
  std::string reason;
  std::map<std::string, std::string> headers;
  std::string body;

  std::string Header(const std::string& lower_key) const {
    const auto it = headers.find(lower_key);
    return it == headers.end() ? std::string() : it->second;
  }
};

struct InterleavedFrame {
  uint8_t channel = 0;
  std::vector<uint8_t> payload;
};

class RtspStreamBuffer {
 public:
  static constexpr size_t kMaxBufferBytes = 4u * 1024u * 1024u;
  static constexpr size_t kMaxRtspBodyBytes = 1024u * 1024u;

  void Clear() { buf_.clear(); }
  size_t Size() const { return buf_.size(); }

  bool Append(const uint8_t* data, size_t len, std::string* error) {
    if (len == 0) return true;
    if (buf_.size() + len > kMaxBufferBytes) {
      if (error) *error = "RTSP receive buffer exceeded 4 MiB limit";
      return false;
    }
    buf_.insert(buf_.end(), data, data + len);
    return true;
  }

  enum class NextKind { kNeedMore, kResponse, kInterleaved, kError };

  NextKind TryPop(RtspResponse* resp_out,
                  InterleavedFrame* frame_out,
                  std::string* error) {
    while (!buf_.empty() && (buf_[0] == '\r' || buf_[0] == '\n')) {
      buf_.erase(buf_.begin());
    }
    if (buf_.empty()) return NextKind::kNeedMore;

    if (buf_[0] == '$') {
      if (buf_.size() < 4u) return NextKind::kNeedMore;
      const uint8_t channel = buf_[1];
      const size_t length =
          (static_cast<size_t>(buf_[2]) << 8) | static_cast<size_t>(buf_[3]);
      if (buf_.size() < 4u + length) return NextKind::kNeedMore;
      if (frame_out) {
        frame_out->channel = channel;
        frame_out->payload.assign(buf_.begin() + 4, buf_.begin() + 4 + static_cast<ptrdiff_t>(length));
      }
      buf_.erase(buf_.begin(), buf_.begin() + 4 + static_cast<ptrdiff_t>(length));
      return NextKind::kInterleaved;
    }

    size_t header_end = std::string::npos;
    for (size_t i = 0; i + 3 < buf_.size(); ++i) {
      if (buf_[i] == '\r' && buf_[i + 1] == '\n' &&
          buf_[i + 2] == '\r' && buf_[i + 3] == '\n') {
        header_end = i;
        break;
      }
    }
    if (header_end == std::string::npos) {
      if (buf_.size() > 65536u) {
        if (error) *error = "malformed RTSP header: no CRLFCRLF within 64 KiB";
        return NextKind::kError;
      }
      return NextKind::kNeedMore;
    }

    const std::string header_block(
        reinterpret_cast<const char*>(buf_.data()), header_end);
    RtspResponse resp;
    std::istringstream iss(header_block);
    std::string line;
    if (!std::getline(iss, line)) {
      if (error) *error = "empty RTSP status line";
      return NextKind::kError;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t sp1 = line.find(' ');
    if (sp1 == std::string::npos || ToUpperAscii(line.substr(0, 5)) != "RTSP/") {
      if (error) *error = "unexpected RTSP status line: " + line;
      return NextKind::kError;
    }
    const size_t sp2 = line.find(' ', sp1 + 1);
    const std::string code_str =
        (sp2 == std::string::npos) ? line.substr(sp1 + 1) : line.substr(sp1 + 1, sp2 - sp1 - 1);
    try {
      resp.status_code = std::stoi(code_str);
    } catch (...) {
      if (error) *error = "invalid RTSP status code: " + code_str;
      return NextKind::kError;
    }
    resp.reason = (sp2 == std::string::npos) ? "" : line.substr(sp2 + 1);

    size_t content_length = 0;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      const size_t colon = line.find(':');
      if (colon == std::string::npos) continue;
      const std::string key = ToLowerAscii(TrimAscii(line.substr(0, colon)));
      const std::string value = TrimAscii(line.substr(colon + 1));
      if (key == "www-authenticate" && resp.headers.count(key) != 0) {
        if (ToLowerAscii(value).rfind("digest", 0) == 0) {
          resp.headers[key] = value;
        }
      } else {
        resp.headers[key] = value;
      }
      if (key == "content-length") {
        try {
          const long long parsed = std::stoll(value);
          if (parsed < 0 || static_cast<uint64_t>(parsed) > kMaxRtspBodyBytes) {
            if (error) *error = "invalid RTSP Content-Length: " + value;
            return NextKind::kError;
          }
          content_length = static_cast<size_t>(parsed);
        } catch (...) {
          if (error) *error = "malformed RTSP Content-Length: " + value;
          return NextKind::kError;
        }
      }
    }

    const size_t total = header_end + 4u + content_length;
    if (buf_.size() < total) return NextKind::kNeedMore;

    if (content_length > 0) {
      resp.body.assign(
          reinterpret_cast<const char*>(buf_.data() + header_end + 4u),
          content_length);
    }
    buf_.erase(buf_.begin(), buf_.begin() + static_cast<ptrdiff_t>(total));
    if (resp_out) *resp_out = std::move(resp);
    return NextKind::kResponse;
  }

 private:
  std::vector<uint8_t> buf_;
};

// ---------- SDP Track Parser ----------

struct SdpTrack {
  std::string media_type;
  int payload_type = -1;
  std::string codec = "RAW";
  int64_t clock_rate = 90000;
  std::string control_url;
  std::vector<uint8_t> h264_sprop_annexb;
};

inline std::string ResolveControlUrl(const std::string& control,
                                     const std::string& content_base,
                                     const std::string& fallback_url) {
  const std::string base = !content_base.empty() ? content_base : fallback_url;
  if (control.empty() || control == "*") return base;
  if (ToLowerAscii(control).rfind("rtsp://", 0) == 0) return control;
  if (!control.empty() && control.front() == '/') {
    const size_t scheme_end = base.find("://");
    if (scheme_end != std::string::npos) {
      const size_t path_start = base.find('/', scheme_end + 3);
      if (path_start != std::string::npos) {
        return base.substr(0, path_start) + control;
      }
      return base + control;
    }
  }
  if (!base.empty() && base.back() == '/') return base + control;
  return base + "/" + control;
}

inline void ParseH264SpropParameterSets(const std::string& fmtp_value,
                                        std::vector<uint8_t>* annexb_out) {
  if (!annexb_out) return;
  annexb_out->clear();
  const std::string lower = ToLowerAscii(fmtp_value);
  const std::string key = "sprop-parameter-sets=";
  const size_t pos = lower.find(key);
  if (pos == std::string::npos) return;
  const size_t end = fmtp_value.find(';', pos + key.size());
  const std::string list = (end == std::string::npos)
                               ? fmtp_value.substr(pos + key.size())
                               : fmtp_value.substr(pos + key.size(), end - (pos + key.size()));
  std::istringstream ss(list);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const std::string trimmed = TrimAscii(item);
    if (trimmed.empty()) continue;
    std::vector<uint8_t> nal;
    if (Base64Decode(trimmed, &nal) && !nal.empty()) {
      annexb_out->push_back(0x00);
      annexb_out->push_back(0x00);
      annexb_out->push_back(0x00);
      annexb_out->push_back(0x01);
      annexb_out->insert(annexb_out->end(), nal.begin(), nal.end());
    }
  }
}

inline bool ParseSdp(const std::string& sdp,
                     const std::string& desired_media_type,
                     const std::string& content_base,
                     const std::string& fallback_url,
                     SdpTrack* out_track,
                     std::string* error) {
  if (!out_track) return false;
  *out_track = SdpTrack{};
  const std::string target_media = ToLowerAscii(desired_media_type);

  std::string session_control;
  bool in_media = false;
  bool matched_media = false;
  bool found_track = false;
  SdpTrack current;

  std::istringstream iss(sdp);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.size() < 2 || line[1] != '=') continue;
    const char type = line[0];
    const std::string value = line.substr(2);

    if (type == 'm') {
      if (matched_media) {
        found_track = true;
        break;
      }
      in_media = true;
      matched_media = false;
      std::istringstream mss(value);
      std::string media, port, proto, pt_str;
      if (mss >> media >> port >> proto >> pt_str) {
        if (ToLowerAscii(media) == target_media) {
          matched_media = true;
          current = SdpTrack{};
          current.media_type = target_media;
          current.clock_rate = (target_media == "audio") ? 8000 : 90000;
          try {
            current.payload_type = std::stoi(pt_str);
          } catch (...) {
            current.payload_type = -1;
          }
          if (current.payload_type == 26) {
            current.codec = "JPEG";
            current.clock_rate = 90000;
          } else if (current.payload_type == 0) {
            current.codec = "PCMU";
            current.clock_rate = 8000;
          } else if (current.payload_type == 8) {
            current.codec = "PCMA";
            current.clock_rate = 8000;
          }
        }
      }
      continue;
    }

    if (type == 'a') {
      if (!in_media) {
        if (value.rfind("control:", 0) == 0) {
          session_control = TrimAscii(value.substr(8));
        }
        continue;
      }
      if (!matched_media) continue;

      if (value.rfind("control:", 0) == 0) {
        current.control_url = TrimAscii(value.substr(8));
      } else if (value.rfind("rtpmap:", 0) == 0) {
        const std::string rest = TrimAscii(value.substr(7));
        const size_t sp = rest.find(' ');
        if (sp != std::string::npos) {
          int pt = -1;
          try {
            pt = std::stoi(rest.substr(0, sp));
          } catch (...) {
            pt = -1;
          }
          if (current.payload_type < 0 || pt == current.payload_type) {
            current.payload_type = pt;
            const std::string spec = TrimAscii(rest.substr(sp + 1));
            const size_t slash1 = spec.find('/');
            if (slash1 != std::string::npos) {
              current.codec = ToUpperAscii(spec.substr(0, slash1));
              const size_t slash2 = spec.find('/', slash1 + 1);
              const std::string rate_str =
                  (slash2 == std::string::npos)
                      ? spec.substr(slash1 + 1)
                      : spec.substr(slash1 + 1, slash2 - slash1 - 1);
              try {
                const int64_t rate = std::stoll(rate_str);
                if (rate > 0) current.clock_rate = rate;
              } catch (...) {
              }
            }
          }
        }
      } else if (value.rfind("fmtp:", 0) == 0) {
        const std::string rest = TrimAscii(value.substr(5));
        const size_t sp = rest.find(' ');
        if (sp != std::string::npos) {
          int pt = -1;
          try {
            pt = std::stoi(rest.substr(0, sp));
          } catch (...) {
            pt = -1;
          }
          if (current.payload_type < 0 || pt == current.payload_type) {
            ParseH264SpropParameterSets(rest.substr(sp + 1), &current.h264_sprop_annexb);
          }
        }
      }
    }
  }

  if (matched_media) found_track = true;
  if (!found_track) {
    if (error) *error = "SDP contains no '" + target_media + "' media track";
    return false;
  }

  const std::string rel =
      !current.control_url.empty() ? current.control_url : session_control;
  current.control_url = ResolveControlUrl(rel, content_base, fallback_url);
  *out_track = std::move(current);
  return true;
}

inline void ParseSessionHeader(const std::string& header,
                               std::string* session_id_out,
                               int64_t* timeout_sec_out) {
  if (session_id_out) session_id_out->clear();
  if (timeout_sec_out) *timeout_sec_out = 60;
  const size_t semi = header.find(';');
  if (session_id_out) {
    *session_id_out = TrimAscii(semi == std::string::npos ? header : header.substr(0, semi));
  }
  if (semi != std::string::npos && timeout_sec_out) {
    const std::string lower = ToLowerAscii(header.substr(semi + 1));
    const size_t tpos = lower.find("timeout=");
    if (tpos != std::string::npos) {
      size_t end = tpos + 8;
      while (end < lower.size() && std::isdigit(static_cast<unsigned char>(lower[end]))) {
        ++end;
      }
      if (end > tpos + 8) {
        try {
          const int64_t sec = std::stoll(lower.substr(tpos + 8, end - (tpos + 8)));
          if (sec > 0) *timeout_sec_out = sec;
        } catch (...) {
        }
      }
    }
  }
}

inline void ParseInterleavedChannels(const std::string& transport_header,
                                     uint8_t* rtp_ch_out,
                                     uint8_t* rtcp_ch_out) {
  if (rtp_ch_out) *rtp_ch_out = 0;
  if (rtcp_ch_out) *rtcp_ch_out = 1;
  const std::string lower = ToLowerAscii(transport_header);
  const size_t pos = lower.find("interleaved=");
  if (pos == std::string::npos) return;
  const size_t vstart = pos + 12;
  const size_t vend = lower.find(';', vstart);
  const std::string val =
      (vend == std::string::npos) ? lower.substr(vstart) : lower.substr(vstart, vend - vstart);
  const size_t dash = val.find('-');
  try {
    const int a = std::stoi(dash == std::string::npos ? val : val.substr(0, dash));
    if (a >= 0 && a <= 255 && rtp_ch_out) *rtp_ch_out = static_cast<uint8_t>(a);
    if (dash != std::string::npos) {
      const int b = std::stoi(val.substr(dash + 1));
      if (b >= 0 && b <= 255 && rtcp_ch_out) *rtcp_ch_out = static_cast<uint8_t>(b);
    }
  } catch (...) {
  }
}

// ---------- RFC 3550 RTP Packet Parser ----------

struct RtpPacketView {
  uint8_t payload_type = 0;
  bool marker = false;
  uint16_t sequence = 0;
  uint32_t timestamp = 0;
  uint32_t ssrc = 0;
  const uint8_t* payload = nullptr;
  size_t payload_size = 0;
};

inline bool ParseRtpPacket(const uint8_t* data, size_t size, RtpPacketView* out) {
  if (!data || !out || size < 12u) return false;
  const uint8_t v = static_cast<uint8_t>((data[0] >> 6) & 0x03u);
  if (v != 2u) return false;
  const bool has_padding = (data[0] & 0x20u) != 0;
  const bool has_extension = (data[0] & 0x10u) != 0;
  const size_t csrc_count = static_cast<size_t>(data[0] & 0x0Fu);
  size_t offset = 12u + csrc_count * 4u;
  if (offset > size) return false;

  if (has_extension) {
    if (offset + 4u > size) return false;
    const size_t ext_words =
        (static_cast<size_t>(data[offset + 2]) << 8) | static_cast<size_t>(data[offset + 3]);
    offset += 4u + ext_words * 4u;
    if (offset > size) return false;
  }

  size_t payload_end = size;
  if (has_padding) {
    const size_t pad = data[size - 1];
    if (pad == 0 || pad > payload_end - offset) return false;
    payload_end -= pad;
  }

  out->marker = (data[1] & 0x80u) != 0;
  out->payload_type = static_cast<uint8_t>(data[1] & 0x7Fu);
  out->sequence =
      static_cast<uint16_t>((static_cast<uint16_t>(data[2]) << 8) | data[3]);
  out->timestamp =
      (static_cast<uint32_t>(data[4]) << 24) |
      (static_cast<uint32_t>(data[5]) << 16) |
      (static_cast<uint32_t>(data[6]) << 8) |
      static_cast<uint32_t>(data[7]);
  out->ssrc =
      (static_cast<uint32_t>(data[8]) << 24) |
      (static_cast<uint32_t>(data[9]) << 16) |
      (static_cast<uint32_t>(data[10]) << 8) |
      static_cast<uint32_t>(data[11]);
  out->payload = data + offset;
  out->payload_size = payload_end - offset;
  return true;
}

// ---------- RTP Frame Assembler / RFC 6184 H.264 Depacketizer ----------

struct AssembledFrame {
  std::vector<uint8_t> data;
  uint32_t rtp_timestamp = 0;
  uint16_t last_sequence = 0;
  uint8_t payload_type = 0;
  bool marker = false;
  uint32_t packet_count = 0;
};

class RtpFrameAssembler {
 public:
  void Configure(const std::string& codec,
                 bool depacketize,
                 const std::vector<uint8_t>& h264_sprop_annexb,
                 size_t max_frame_bytes = 16u * 1024u * 1024u) {
    codec_ = ToUpperAscii(codec);
    depacketize_ = depacketize;
    h264_sprop_annexb_ = h264_sprop_annexb;
    max_frame_bytes_ = max_frame_bytes;
    ResetSession();
  }

  void ResetSession() {
    au_buf_.clear();
    au_has_ts_ = false;
    au_has_sps_ = false;
    au_rtp_ts_ = 0;
    au_last_seq_ = 0;
    au_pt_ = 0;
    au_packet_count_ = 0;
    fu_active_ = false;
    fu_buf_.clear();
    fu_last_seq_ = 0;
  }

  void PushRtp(const RtpPacketView& pkt,
               std::vector<AssembledFrame>* out_frames,
               int64_t* dropped_fragments_out) {
    if (!out_frames || pkt.payload_size == 0) return;

    if (!depacketize_) {
      AssembledFrame f;
      f.data.assign(pkt.payload, pkt.payload + pkt.payload_size);
      f.rtp_timestamp = pkt.timestamp;
      f.last_sequence = pkt.sequence;
      f.payload_type = pkt.payload_type;
      f.marker = pkt.marker;
      f.packet_count = 1;
      out_frames->push_back(std::move(f));
      return;
    }

    if (au_has_ts_ && pkt.timestamp != au_rtp_ts_) {
      if (fu_active_) {
        fu_active_ = false;
        fu_buf_.clear();
        if (dropped_fragments_out) *dropped_fragments_out += 1;
      }
      FlushAu(false, out_frames);
    }

    if (!au_has_ts_) {
      au_has_ts_ = true;
      au_rtp_ts_ = pkt.timestamp;
      au_pt_ = pkt.payload_type;
    }
    au_last_seq_ = pkt.sequence;
    au_packet_count_ += 1;

    if (codec_ == "H264") {
      HandleH264Payload(pkt, dropped_fragments_out);
    } else {
      if (au_buf_.size() + pkt.payload_size <= max_frame_bytes_) {
        au_buf_.insert(au_buf_.end(), pkt.payload, pkt.payload + pkt.payload_size);
      } else {
        au_buf_.clear();
        if (dropped_fragments_out) *dropped_fragments_out += 1;
      }
    }

    if (pkt.marker) {
      if (fu_active_) {
        fu_active_ = false;
        fu_buf_.clear();
        if (dropped_fragments_out) *dropped_fragments_out += 1;
      }
      FlushAu(true, out_frames);
    }
  }

 private:
  void AppendNalAnnexB(const uint8_t* nal, size_t size, int64_t* dropped_fragments_out) {
    if (size == 0) return;
    const uint8_t nal_type = static_cast<uint8_t>(nal[0] & 0x1Fu);
    if (nal_type == 7u) {
      au_has_sps_ = true;
    } else if (nal_type == 5u && !au_has_sps_ && !h264_sprop_annexb_.empty()) {
      if (au_buf_.size() + h264_sprop_annexb_.size() <= max_frame_bytes_) {
        au_buf_.insert(
            au_buf_.end(), h264_sprop_annexb_.begin(), h264_sprop_annexb_.end());
        au_has_sps_ = true;
      }
    }
    if (au_buf_.size() + 4u + size > max_frame_bytes_) {
      au_buf_.clear();
      if (dropped_fragments_out) *dropped_fragments_out += 1;
      return;
    }
    au_buf_.push_back(0x00);
    au_buf_.push_back(0x00);
    au_buf_.push_back(0x00);
    au_buf_.push_back(0x01);
    au_buf_.insert(au_buf_.end(), nal, nal + size);
  }

  void HandleH264Payload(const RtpPacketView& pkt, int64_t* dropped_fragments_out) {
    const uint8_t* p = pkt.payload;
    const size_t n = pkt.payload_size;
    const uint8_t nal_type = static_cast<uint8_t>(p[0] & 0x1Fu);

    if (nal_type >= 1u && nal_type <= 23u) {
      if (fu_active_) {
        fu_active_ = false;
        fu_buf_.clear();
        if (dropped_fragments_out) *dropped_fragments_out += 1;
      }
      AppendNalAnnexB(p, n, dropped_fragments_out);
      return;
    }

    if (nal_type == 24u) {
      if (fu_active_) {
        fu_active_ = false;
        fu_buf_.clear();
        if (dropped_fragments_out) *dropped_fragments_out += 1;
      }
      size_t off = 1u;
      while (off + 2u <= n) {
        const size_t unit_len =
            (static_cast<size_t>(p[off]) << 8) | static_cast<size_t>(p[off + 1]);
        off += 2u;
        if (unit_len == 0 || off + unit_len > n) {
          if (dropped_fragments_out) *dropped_fragments_out += 1;
          break;
        }
        AppendNalAnnexB(p + off, unit_len, dropped_fragments_out);
        off += unit_len;
      }
      return;
    }

    if (nal_type == 28u) {
      if (n < 2u) {
        if (dropped_fragments_out) *dropped_fragments_out += 1;
        return;
      }
      const uint8_t fu_indicator = p[0];
      const uint8_t fu_header = p[1];
      const bool start_bit = (fu_header & 0x80u) != 0;
      const bool end_bit = (fu_header & 0x40u) != 0;
      const uint8_t orig_nal_header =
          static_cast<uint8_t>((fu_indicator & 0xE0u) | (fu_header & 0x1Fu));

      if (start_bit) {
        if (fu_active_ && dropped_fragments_out) *dropped_fragments_out += 1;
        fu_active_ = true;
        fu_buf_.clear();
        fu_buf_.push_back(orig_nal_header);
        if (n > 2u) {
          fu_buf_.insert(fu_buf_.end(), p + 2, p + n);
        }
        fu_last_seq_ = pkt.sequence;
      } else {
        if (!fu_active_) {
          if (dropped_fragments_out) *dropped_fragments_out += 1;
          return;
        }
        if (static_cast<uint16_t>(fu_last_seq_ + 1u) != pkt.sequence) {
          fu_active_ = false;
          fu_buf_.clear();
          if (dropped_fragments_out) *dropped_fragments_out += 1;
          return;
        }
        if (fu_buf_.size() + (n - 2u) > max_frame_bytes_) {
          fu_active_ = false;
          fu_buf_.clear();
          if (dropped_fragments_out) *dropped_fragments_out += 1;
          return;
        }
        if (n > 2u) {
          fu_buf_.insert(fu_buf_.end(), p + 2, p + n);
        }
        fu_last_seq_ = pkt.sequence;
      }

      if (end_bit && fu_active_) {
        AppendNalAnnexB(fu_buf_.data(), fu_buf_.size(), dropped_fragments_out);
        fu_active_ = false;
        fu_buf_.clear();
      }
      return;
    }

    if (dropped_fragments_out) *dropped_fragments_out += 1;
  }

  void FlushAu(bool marker, std::vector<AssembledFrame>* out_frames) {
    if (!au_buf_.empty()) {
      AssembledFrame f;
      f.data = std::move(au_buf_);
      f.rtp_timestamp = au_rtp_ts_;
      f.last_sequence = au_last_seq_;
      f.payload_type = au_pt_;
      f.marker = marker;
      f.packet_count = au_packet_count_;
      out_frames->push_back(std::move(f));
    }
    au_buf_.clear();
    au_has_ts_ = false;
    au_has_sps_ = false;
    au_packet_count_ = 0;
  }

  std::string codec_ = "RAW";
  bool depacketize_ = true;
  std::vector<uint8_t> h264_sprop_annexb_;
  size_t max_frame_bytes_ = 16u * 1024u * 1024u;

  std::vector<uint8_t> au_buf_;
  bool au_has_ts_ = false;
  bool au_has_sps_ = false;
  uint32_t au_rtp_ts_ = 0;
  uint16_t au_last_seq_ = 0;
  uint8_t au_pt_ = 0;
  uint32_t au_packet_count_ = 0;

  bool fu_active_ = false;
  std::vector<uint8_t> fu_buf_;
  uint16_t fu_last_seq_ = 0;
};

// ---------- Strictly Monotonic Microsecond Timestamp Tracker ----------

class MonotonicTimestampTracker {
 public:
  enum class Mode { kRtp, kWall };

  void Reset(Mode mode, int64_t run_start_wall_us) {
    mode_ = mode;
    run_start_wall_us_ = run_start_wall_us;
    has_emitted_ = false;
    last_emitted_ts_ = -1;
    next_min_ts_ = 0;
    last_emit_wall_us_ = run_start_wall_us;
    session_base_us_ = 0;
    has_session_rtp_ = false;
    prev_rtp_ts_ = 0;
    session_elapsed_ticks_ = 0;
  }

  void OnReconnect(int64_t now_wall_us) {
    has_session_rtp_ = false;
    session_elapsed_ticks_ = 0;
    if (has_emitted_) {
      const int64_t wall_gap = std::max<int64_t>(1, now_wall_us - last_emit_wall_us_);
      session_base_us_ = ClampAdd(last_emitted_ts_, wall_gap);
      if (session_base_us_ < next_min_ts_) {
        session_base_us_ = next_min_ts_;
      }
    }
  }

  int64_t NextTimestampUs(uint32_t rtp_ts, int64_t clock_rate, int64_t now_wall_us) {
    int64_t candidate = next_min_ts_;
    if (mode_ == Mode::kWall) {
      candidate = std::max<int64_t>(0, now_wall_us - run_start_wall_us_);
    } else {
      const int64_t rate = clock_rate > 0 ? clock_rate : 90000;
      if (!has_session_rtp_) {
        has_session_rtp_ = true;
        prev_rtp_ts_ = rtp_ts;
        session_elapsed_ticks_ = 0;
        candidate = session_base_us_;
      } else {
        const int32_t delta = static_cast<int32_t>(rtp_ts - prev_rtp_ts_);
        if (delta > 0) {
          prev_rtp_ts_ = rtp_ts;
          session_elapsed_ticks_ += static_cast<int64_t>(delta);
          const int64_t whole_sec = session_elapsed_ticks_ / rate;
          const int64_t rem_ticks = session_elapsed_ticks_ % rate;
          const int64_t session_us =
              ClampAdd(ClampMul(whole_sec, 1000000LL), (rem_ticks * 1000000LL) / rate);
          candidate = ClampAdd(session_base_us_, session_us);
        } else {
          candidate = next_min_ts_;
        }
      }
    }

    if (candidate < next_min_ts_) candidate = next_min_ts_;
    if (candidate > LMFLOW_TS_POST_STREAM) candidate = LMFLOW_TS_POST_STREAM;

    has_emitted_ = true;
    last_emitted_ts_ = candidate;
    last_emit_wall_us_ = now_wall_us;
    next_min_ts_ = (candidate < LMFLOW_TS_POST_STREAM) ? (candidate + 1) : LMFLOW_TS_POST_STREAM;
    return candidate;
  }

  int64_t NextMinTs() const { return next_min_ts_; }
  int64_t LastEmittedTs() const { return last_emitted_ts_; }

 private:
  static int64_t ClampAdd(int64_t a, int64_t b) {
    if (b > 0 && a > LMFLOW_TS_POST_STREAM - b) return LMFLOW_TS_POST_STREAM;
    return a + b;
  }
  static int64_t ClampMul(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) return 0;
    if (a > LMFLOW_TS_POST_STREAM / b) return LMFLOW_TS_POST_STREAM;
    return a * b;
  }

  Mode mode_ = Mode::kRtp;
  int64_t run_start_wall_us_ = 0;
  bool has_emitted_ = false;
  int64_t last_emitted_ts_ = -1;
  int64_t next_min_ts_ = 0;
  int64_t last_emit_wall_us_ = 0;
  int64_t session_base_us_ = 0;
  bool has_session_rtp_ = false;
  uint32_t prev_rtp_ts_ = 0;
  int64_t session_elapsed_ticks_ = 0;
};

}  // namespace lmflow_rtsp
