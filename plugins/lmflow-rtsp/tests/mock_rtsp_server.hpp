#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rtsp_protocol.hpp"
#include "rtsp_socket.hpp"

namespace lmflow_rtsp_test {

struct MockRtpPacketSpec {
  std::vector<uint8_t> payload;
  uint32_t rtp_timestamp = 0;
  uint16_t sequence = 0;
  uint8_t payload_type = 96;
  bool marker = true;
  int delay_before_ms = 0;
};

struct MockRtspConfig {
  std::string codec = "H264";
  uint8_t payload_type = 96;
  int clock_rate = 90000;
  std::string h264_sprop_b64;  // e.g. "Z0IAKeKQFge2,aM48gA=="
  std::string auth_mode;       // "", "basic", "digest"
  std::string username = "cam";
  std::string password = "secret";
  bool stall_after_play = false;
  bool close_immediately = false;
  std::vector<std::vector<MockRtpPacketSpec>> sessions;
};

inline std::vector<uint8_t> BuildRtpPacket(const MockRtpPacketSpec& spec,
                                           uint32_t ssrc = 0x12345678u) {
  std::vector<uint8_t> pkt(12u + spec.payload.size());
  pkt[0] = 0x80u;  // V=2
  pkt[1] = static_cast<uint8_t>((spec.marker ? 0x80u : 0x00u) | (spec.payload_type & 0x7Fu));
  pkt[2] = static_cast<uint8_t>((spec.sequence >> 8) & 0xFFu);
  pkt[3] = static_cast<uint8_t>(spec.sequence & 0xFFu);
  pkt[4] = static_cast<uint8_t>((spec.rtp_timestamp >> 24) & 0xFFu);
  pkt[5] = static_cast<uint8_t>((spec.rtp_timestamp >> 16) & 0xFFu);
  pkt[6] = static_cast<uint8_t>((spec.rtp_timestamp >> 8) & 0xFFu);
  pkt[7] = static_cast<uint8_t>(spec.rtp_timestamp & 0xFFu);
  pkt[8] = static_cast<uint8_t>((ssrc >> 24) & 0xFFu);
  pkt[9] = static_cast<uint8_t>((ssrc >> 16) & 0xFFu);
  pkt[10] = static_cast<uint8_t>((ssrc >> 8) & 0xFFu);
  pkt[11] = static_cast<uint8_t>(ssrc & 0xFFu);
  if (!spec.payload.empty()) {
    std::memcpy(pkt.data() + 12, spec.payload.data(), spec.payload.size());
  }
  return pkt;
}

class MockRtspServer {
 public:
  explicit MockRtspServer(MockRtspConfig cfg) : cfg_(std::move(cfg)) {}
  ~MockRtspServer() { Stop(); }

  bool Start() {
    lmflow_rtsp::EnsureSocketsInitialized();
    listen_sock_.Reset(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    if (!listen_sock_.Valid()) return false;
    const int one = 1;
#ifdef _WIN32
    ::setsockopt(listen_sock_.Fd(), SOL_SOCKET, SO_REUSEADDR,
                 reinterpret_cast<const char*>(&one), sizeof(one));
#else
    ::setsockopt(listen_sock_.Fd(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listen_sock_.Fd(), reinterpret_cast<const struct sockaddr*>(&addr),
               sizeof(addr)) != 0) {
      return false;
    }
    struct sockaddr_in bound{};
#ifdef _WIN32
    int len = sizeof(bound);
#else
    socklen_t len = sizeof(bound);
#endif
    if (::getsockname(listen_sock_.Fd(), reinterpret_cast<struct sockaddr*>(&bound),
                      &len) != 0) {
      return false;
    }
    port_ = ntohs(bound.sin_port);
    if (::listen(listen_sock_.Fd(), 8) != 0) return false;
    std::string ignored;
    if (!lmflow_rtsp::SetNonBlocking(listen_sock_.Fd(), &ignored)) return false;

    stop_.store(false);
    thread_ = std::thread([this]() { ServeLoop(); });
    return true;
  }

  void Stop() {
    stop_.store(true);
    if (thread_.joinable()) {
      thread_.join();
    }
    listen_sock_.Reset();
  }

  uint16_t Port() const { return port_; }
  int ConnectionCount() const { return connections_.load(); }
  int TeardownCount() const { return teardowns_.load(); }
  int AuthChallenges() const { return auth_challenges_.load(); }

  std::string Url(const std::string& path = "/live", bool with_creds = false) const {
    std::ostringstream oss;
    oss << "rtsp://";
    if (with_creds) {
      oss << cfg_.username << ":" << cfg_.password << "@";
    }
    oss << "127.0.0.1:" << port_ << path;
    return oss.str();
  }

 private:
  static bool SendAll(lmflow_rtsp::NativeSocket fd,
                      const void* data,
                      size_t size,
                      const std::atomic<bool>& stop) {
    const char* ptr = static_cast<const char*>(data);
    size_t off = 0;
    while (off < size && !stop.load()) {
      size_t sent = 0;
      std::string err;
      const auto rc = lmflow_rtsp::SendSlice(fd, ptr + off, size - off, &sent, 20, &err);
      if (rc == lmflow_rtsp::IoResult::kOk) {
        off += sent;
      } else if (rc == lmflow_rtsp::IoResult::kTimeout) {
        continue;
      } else {
        return false;
      }
    }
    return off == size;
  }

  static bool ReadRtspRequest(lmflow_rtsp::NativeSocket fd,
                              std::string* req_out,
                              const std::atomic<bool>& stop,
                              int max_wait_ms = 2000) {
    req_out->clear();
    const int64_t deadline = lmflow_rtsp::SteadyNowUs() + static_cast<int64_t>(max_wait_ms) * 1000LL;
    uint8_t buf[2048];
    while (!stop.load() && lmflow_rtsp::SteadyNowUs() < deadline) {
      size_t got = 0;
      std::string err;
      const auto rc = lmflow_rtsp::RecvSlice(fd, buf, sizeof(buf), &got, 20, &err);
      if (rc == lmflow_rtsp::IoResult::kOk) {
        req_out->append(reinterpret_cast<const char*>(buf), got);
        if (req_out->find("\r\n\r\n") != std::string::npos) return true;
      } else if (rc == lmflow_rtsp::IoResult::kTimeout) {
        continue;
      } else {
        return false;
      }
    }
    return false;
  }

  bool CheckAuth(const std::string& method,
                 const std::string& uri,
                 const std::string& auth_header) const {
    if (cfg_.auth_mode.empty()) return true;
    if (cfg_.auth_mode == "basic") {
      const std::string expected =
          "Basic " + lmflow_rtsp::Base64Encode(cfg_.username + ":" + cfg_.password);
      return lmflow_rtsp::TrimAscii(auth_header) == expected;
    }
    if (cfg_.auth_mode == "digest") {
      const std::string resp =
          lmflow_rtsp::RtspAuthState::ExtractQuotedOrToken(auth_header, "response");
      const std::string nc =
          lmflow_rtsp::RtspAuthState::ExtractQuotedOrToken(auth_header, "nc");
      const std::string cnonce =
          lmflow_rtsp::RtspAuthState::ExtractQuotedOrToken(auth_header, "cnonce");
      const std::string ha1 =
          lmflow_rtsp::Md5Hex(cfg_.username + ":lmflow-test:" + cfg_.password);
      const std::string ha2 = lmflow_rtsp::Md5Hex(method + ":" + uri);
      const std::string expected =
          lmflow_rtsp::Md5Hex(ha1 + ":nonce1234:" + nc + ":" + cnonce + ":auth:" + ha2);
      return !resp.empty() && resp == expected;
    }
    return true;
  }

  void HandleClient(lmflow_rtsp::SocketHandle client, int conn_index) {
    lmflow_rtsp::DisableSigPipe(client.Fd());
    std::string ignored;
    (void)lmflow_rtsp::SetNonBlocking(client.Fd(), &ignored);

    if (cfg_.close_immediately) return;

    bool use_udp = false;
    uint16_t client_udp_port = 0;
    const std::string session_id = "LMFLOWSESS" + std::to_string(conn_index + 1);

    while (!stop_.load()) {
      std::string req;
      if (!ReadRtspRequest(client.Fd(), &req, stop_, 1500)) break;

      std::istringstream iss(req);
      std::string req_line;
      std::getline(iss, req_line);
      if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
      std::istringstream rl(req_line);
      std::string method, uri, ver;
      rl >> method >> uri >> ver;

      std::string cseq = "1";
      std::string transport_hdr;
      std::string auth_hdr;
      std::string line;
      while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t col = line.find(':');
        if (col == std::string::npos) continue;
        const std::string k = lmflow_rtsp::ToLowerAscii(lmflow_rtsp::TrimAscii(line.substr(0, col)));
        const std::string v = lmflow_rtsp::TrimAscii(line.substr(col + 1));
        if (k == "cseq") cseq = v;
        else if (k == "transport") transport_hdr = v;
        else if (k == "authorization") auth_hdr = v;
      }

      if (method == "TEARDOWN") {
        teardowns_.fetch_add(1);
        const std::string resp =
            "RTSP/1.0 200 OK\r\nCSeq: " + cseq + "\r\nSession: " + session_id + "\r\n\r\n";
        (void)SendAll(client.Fd(), resp.data(), resp.size(), stop_);
        break;
      }

      if (!CheckAuth(method, uri, auth_hdr)) {
        auth_challenges_.fetch_add(1);
        std::string challenge = (cfg_.auth_mode == "digest")
                                    ? "Digest realm=\"lmflow-test\", nonce=\"nonce1234\", qop=\"auth\""
                                    : "Basic realm=\"lmflow-test\"";
        const std::string resp =
            "RTSP/1.0 401 Unauthorized\r\nCSeq: " + cseq +
            "\r\nWWW-Authenticate: " + challenge + "\r\n\r\n";
        if (!SendAll(client.Fd(), resp.data(), resp.size(), stop_)) break;
        continue;
      }

      if (method == "OPTIONS") {
        const std::string resp =
            "RTSP/1.0 200 OK\r\nCSeq: " + cseq +
            "\r\nPublic: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n";
        if (!SendAll(client.Fd(), resp.data(), resp.size(), stop_)) break;
      } else if (method == "DESCRIBE") {
        std::ostringstream sdp;
        sdp << "v=0\r\n"
            << "o=- 0 0 IN IP4 127.0.0.1\r\n"
            << "s=LMFlow Mock RTSP\r\n"
            << "t=0 0\r\n"
            << "m=video 0 RTP/AVP " << static_cast<int>(cfg_.payload_type) << "\r\n"
            << "a=rtpmap:" << static_cast<int>(cfg_.payload_type) << " " << cfg_.codec
            << "/" << cfg_.clock_rate << "\r\n";
        if (!cfg_.h264_sprop_b64.empty()) {
          sdp << "a=fmtp:" << static_cast<int>(cfg_.payload_type)
              << " packetization-mode=1; sprop-parameter-sets=" << cfg_.h264_sprop_b64
              << "\r\n";
        }
        sdp << "a=control:track0\r\n";
        const std::string body = sdp.str();
        std::ostringstream resp;
        resp << "RTSP/1.0 200 OK\r\n"
             << "CSeq: " << cseq << "\r\n"
             << "Content-Base: " << uri << "/\r\n"
             << "Content-Type: application/sdp\r\n"
             << "Content-Length: " << body.size() << "\r\n\r\n"
             << body;
        const std::string r = resp.str();
        if (!SendAll(client.Fd(), r.data(), r.size(), stop_)) break;
      } else if (method == "SETUP") {
        const std::string lower = lmflow_rtsp::ToLowerAscii(transport_hdr);
        if (lower.find("interleaved=") != std::string::npos) {
          use_udp = false;
          const std::string resp =
              "RTSP/1.0 200 OK\r\nCSeq: " + cseq +
              "\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n"
              "Session: " + session_id + ";timeout=30\r\n\r\n";
          if (!SendAll(client.Fd(), resp.data(), resp.size(), stop_)) break;
        } else {
          use_udp = true;
          const size_t cp = lower.find("client_port=");
          if (cp != std::string::npos) {
            const size_t dash = lower.find('-', cp + 12);
            const std::string pstr = (dash == std::string::npos)
                                         ? lower.substr(cp + 12)
                                         : lower.substr(cp + 12, dash - (cp + 12));
            client_udp_port = static_cast<uint16_t>(std::stoi(pstr));
          }
          const std::string resp =
              "RTSP/1.0 200 OK\r\nCSeq: " + cseq +
              "\r\nTransport: RTP/AVP;unicast;client_port=" +
              std::to_string(client_udp_port) + "-" + std::to_string(client_udp_port + 1) +
              ";server_port=50000-50001\r\n"
              "Session: " + session_id + ";timeout=30\r\n\r\n";
          if (!SendAll(client.Fd(), resp.data(), resp.size(), stop_)) break;
        }
      } else if (method == "PLAY") {
        const std::string resp =
            "RTSP/1.0 200 OK\r\nCSeq: " + cseq +
            "\r\nSession: " + session_id + "\r\n\r\n";
        if (!SendAll(client.Fd(), resp.data(), resp.size(), stop_)) break;

        if (cfg_.stall_after_play) {
          // Keep TCP socket open and listen for TEARDOWN until stop_ or client closes.
          while (!stop_.load()) {
            std::string late_req;
            if (ReadRtspRequest(client.Fd(), &late_req, stop_, 50)) {
              if (late_req.rfind("TEARDOWN ", 0) == 0) {
                teardowns_.fetch_add(1);
                break;
              }
            }
            // Check peer close via non-blocking peek.
            uint8_t probe[1];
            short revents = 0;
            const int prc = lmflow_rtsp::PollSingleSocket(client.Fd(), POLLIN, 10, &revents);
            if (prc > 0 && (revents & (POLLHUP | POLLERR)) != 0) break;
            if (prc > 0 && (revents & POLLIN) != 0) {
              const int n = ::recv(client.Fd(), reinterpret_cast<char*>(probe), 1, MSG_PEEK);
              if (n == 0) break;
            }
          }
          break;
        }

        const size_t session_idx =
            cfg_.sessions.empty()
                ? 0
                : std::min<size_t>(static_cast<size_t>(conn_index), cfg_.sessions.size() - 1);
        lmflow_rtsp::SocketHandle udp_sender;
        struct sockaddr_in udp_dest{};
        if (use_udp) {
          udp_sender.Reset(::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
          udp_dest.sin_family = AF_INET;
          udp_dest.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
          udp_dest.sin_port = htons(client_udp_port);
        }

        if (!cfg_.sessions.empty()) {
          for (const auto& pkt_spec : cfg_.sessions[session_idx]) {
            if (stop_.load()) break;
            if (pkt_spec.delay_before_ms > 0) {
              std::this_thread::sleep_for(std::chrono::milliseconds(pkt_spec.delay_before_ms));
            }
            const std::vector<uint8_t> rtp = BuildRtpPacket(pkt_spec);
            if (use_udp) {
              if (!udp_sender.Valid()) break;
              ::sendto(udp_sender.Fd(),
                       reinterpret_cast<const char*>(rtp.data()),
                       static_cast<int>(rtp.size()),
                       0,
                       reinterpret_cast<const struct sockaddr*>(&udp_dest),
                       sizeof(udp_dest));
            } else {
              std::vector<uint8_t> frame(4u + rtp.size());
              frame[0] = '$';
              frame[1] = 0u;
              frame[2] = static_cast<uint8_t>((rtp.size() >> 8) & 0xFFu);
              frame[3] = static_cast<uint8_t>(rtp.size() & 0xFFu);
              std::memcpy(frame.data() + 4, rtp.data(), rtp.size());
              if (!SendAll(client.Fd(), frame.data(), frame.size(), stop_)) break;
            }
          }
        }

        // If another scripted session exists, drop TCP immediately to simulate a
        // mid-stream network disconnect and force the client to reconnect.
        if (static_cast<size_t>(conn_index + 1) < cfg_.sessions.size()) {
          // Small pause so final packet flushes to client before EOF.
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
          break;
        }

        // Otherwise wait briefly for graceful TEARDOWN from client.
        std::string tail_req;
        if (ReadRtspRequest(client.Fd(), &tail_req, stop_, 2000) &&
            tail_req.rfind("TEARDOWN ", 0) == 0) {
          teardowns_.fetch_add(1);
        }
        break;
      } else {
        const std::string resp =
            "RTSP/1.0 501 Not Implemented\r\nCSeq: " + cseq + "\r\n\r\n";
        (void)SendAll(client.Fd(), resp.data(), resp.size(), stop_);
        break;
      }
    }
  }

  void ServeLoop() {
    while (!stop_.load()) {
      short revents = 0;
      const int rc = lmflow_rtsp::PollSingleSocket(listen_sock_.Fd(), POLLIN, 20, &revents);
      if (rc <= 0) continue;
      lmflow_rtsp::SocketHandle client(::accept(listen_sock_.Fd(), nullptr, nullptr));
      if (!client.Valid()) continue;
      const int idx = connections_.fetch_add(1);
      HandleClient(std::move(client), idx);
    }
  }

  MockRtspConfig cfg_;
  lmflow_rtsp::SocketHandle listen_sock_;
  uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic<int> connections_{0};
  std::atomic<int> teardowns_{0};
  std::atomic<int> auth_challenges_{0};
  std::thread thread_;
};

}  // namespace lmflow_rtsp_test
