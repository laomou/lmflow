#pragma once

#include <lmflow/flow.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace lmflow_rt {

namespace detail {

#if defined(_WIN32)
using SocketFd = SOCKET;
constexpr SocketFd kInvalidSocket = INVALID_SOCKET;
inline void CloseSocket(SocketFd s) {
  if (s != kInvalidSocket) closesocket(s);
}
#else
using SocketFd = int;
constexpr SocketFd kInvalidSocket = -1;
inline void CloseSocket(SocketFd s) {
  if (s != kInvalidSocket) ::close(s);
}
#endif

inline bool SendAll(SocketFd fd, const void* data, size_t len) {
  const auto* p = static_cast<const char*>(data);
  size_t sent = 0;
  while (sent < len) {
#if defined(_WIN32)
    int n = ::send(fd, p + sent, static_cast<int>(len - sent), 0);
#elif defined(MSG_NOSIGNAL)
    ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
#else
    ssize_t n = ::send(fd, p + sent, len - sent, 0);
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

inline void StbAppendCallback(void* context, void* data, int size) {
  if (!context || !data || size <= 0) return;
  auto* out = static_cast<std::vector<uint8_t>*>(context);
  const auto* bytes = static_cast<const uint8_t*>(data);
  out->insert(out->end(), bytes, bytes + size);
}

inline std::string BuildPreviewHtml(const std::string& title) {
  std::ostringstream os;
  os << "<!doctype html><html><head><meta charset=\"utf-8\">"
     << "<title>" << title << "</title>"
     << "<style>"
     << "body{margin:0;background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif;"
     << "display:flex;flex-direction:column;align-items:center;padding:16px;gap:12px}"
     << ".card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px;"
     << "max-width:100%}"
     << "img{display:block;max-width:92vw;max-height:78vh;border-radius:6px;background:#000}"
     << ".hud{display:flex;gap:16px;font-size:13px;color:#8b949e;margin-top:8px;flex-wrap:wrap}"
     << "a{color:#58a6ff;text-decoration:none}"
     << "</style></head><body>"
     << "<h3 style=\"margin:0\">" << title << "</h3>"
     << "<div class=\"card\">"
     << "<img id=\"view\" src=\"/stream.mjpg\" alt=\"LMFlow live MJPEG stream\">"
     << "<div class=\"hud\">"
     << "<span id=\"meta\">Connecting...</span>"
     << "<a href=\"/snapshot.jpg\" target=\"_blank\">snapshot.jpg</a>"
     << "<a href=\"/stats.json\" target=\"_blank\">stats.json</a>"
     << "</div></div>"
     << "<script>"
     << "async function poll(){try{const r=await fetch('/stats.json');if(!r.ok)return;"
     << "const s=await r.json();"
     << "document.getElementById('meta').textContent="
     << "s.width+'x'+s.height+' | frames='+s.frames_encoded+' | q='+s.quality"
     << "+' | clients='+s.clients_connected+(s.paused?' | PAUSED':'');"
     << "}catch(_){}}setInterval(poll,500);poll();"
     << "</script></body></html>";
  return os.str();
}

}  // namespace detail

class MjpegHttpSinkKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    if (c.NumInputs() != 1 || c.NumOutputs() != 0) {
      throw std::invalid_argument("MjpegHttpSink expects 1 input and 0 outputs");
    }
    c.InputSetAny(0);
  }

  ~MjpegHttpSinkKernel() noexcept(false) override { StopServer(); }

  lmflow::Status Initialize(lmflow::Context& ctx) override {
    bind_host_ = ctx.OptionStr("bind", "127.0.0.1");
    configured_port_ = static_cast<int>(ctx.OptionI64("port", 8081));
    title_ = ctx.OptionStr("title", "LMFlow Live Preview");
    port_file_ = ctx.OptionStr("port_file", "");
    snapshot_path_ = ctx.OptionStr("snapshot_path", "");

    if (configured_port_ < 0 || configured_port_ > 65535) {
      return ctx.Fail("MjpegHttpSink: port must be in [0, 65535]");
    }
    auto st = ApplyLiveOptions(ctx);
    if (!st.ok()) return st;

    std::string err;
    if (!StartServer(&err)) {
      return ctx.Fail(("MjpegHttpSink: " + err).c_str());
    }
    const std::string info =
        "MjpegHttpSink listening on http://" + bind_host_ + ":" + std::to_string(bound_port_) + "/";
    ctx.LogInfo(info.c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    last_emit_tp_ = std::chrono::steady_clock::time_point{};
    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& ctx) override {
    return ApplyLiveOptions(ctx);
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    if (ctx.InputIsEmpty(0)) return lmflow::Status::Ok();
    auto pkt = ctx.Input(0);
    if (pkt.IsEmpty()) return lmflow::Status::Ok();

    frames_received_.fetch_add(1, std::memory_order_relaxed);
    ctx.CounterAdd("mjpeg_sink.frames_received", 1);

    if (paused_.load(std::memory_order_relaxed)) {
      return lmflow::Status::Ok();
    }

    const double max_fps = max_fps_.load(std::memory_order_relaxed);
    const auto now = std::chrono::steady_clock::now();
    if (max_fps > 0.0 && last_emit_tp_ != std::chrono::steady_clock::time_point{}) {
      const auto min_interval = std::chrono::duration<double>(1.0 / max_fps);
      if (now - last_emit_tp_ < min_interval) {
        return lmflow::Status::Ok();
      }
    }
    last_emit_tp_ = now;

    std::vector<uint8_t> jpeg;
    int width = 0;
    int height = 0;

    LMFlowBuffer buf{};
    const void* raw_bytes = nullptr;
    size_t raw_size = 0;

    if (pkt.AsBuffer(&buf)) {
      if (!buf.data) {
        return ctx.Fail("MjpegHttpSink: input Buffer has null data");
      }
      if (buf.dtype != LMFLOW_DTYPE_U8) {
        return ctx.Fail("MjpegHttpSink: Buffer dtype must be U8 ([H,W,3] RGB or [H,W] gray)");
      }
      int channels = 1;
      if (buf.ndim == 2) {
        height = static_cast<int>(buf.shape[0]);
        width = static_cast<int>(buf.shape[1]);
        channels = 1;
      } else if (buf.ndim == 3) {
        height = static_cast<int>(buf.shape[0]);
        width = static_cast<int>(buf.shape[1]);
        channels = static_cast<int>(buf.shape[2]);
      } else {
        return ctx.Fail("MjpegHttpSink: Buffer must be 2D [H,W] or 3D [H,W,C]");
      }
      if (width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) {
        return ctx.Fail("MjpegHttpSink: unsupported image dimensions/channels (need 1, 3, or 4)");
      }
      const int quality = quality_.load(std::memory_order_relaxed);
      jpeg.reserve(static_cast<size_t>(width * height) / 4 + 4096);
      const int ok = stbi_write_jpg_to_func(&detail::StbAppendCallback, &jpeg, width, height,
                                            channels, buf.data, quality);
      if (!ok || jpeg.empty()) {
        return ctx.Fail("MjpegHttpSink: JPEG encoding failed");
      }
    } else if (pkt.AsBytes(&raw_bytes, &raw_size)) {
      if (!raw_bytes || raw_size < 2) {
        return ctx.Fail("MjpegHttpSink: Bytes input is empty");
      }
      const auto* b = static_cast<const uint8_t*>(raw_bytes);
      jpeg.assign(b, b + raw_size);
    } else {
      return ctx.Fail("MjpegHttpSink: input 0 must be a U8 Buffer or JPEG Bytes packet");
    }

    auto shared_jpeg = std::make_shared<std::vector<uint8_t>>(std::move(jpeg));
    {
      std::lock_guard<std::mutex> lk(frame_mu_);
      latest_jpeg_ = shared_jpeg;
      latest_width_ = width;
      latest_height_ = height;
      ++frame_seq_;
    }
    frame_cv_.notify_all();
    frames_encoded_.fetch_add(1, std::memory_order_relaxed);
    ctx.CounterAdd("mjpeg_sink.frames_encoded", 1);

    if (!snapshot_path_.empty()) {
      std::ofstream out(snapshot_path_, std::ios::binary | std::ios::trunc);
      if (out) {
        out.write(reinterpret_cast<const char*>(shared_jpeg->data()),
                  static_cast<std::streamsize>(shared_jpeg->size()));
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    StopServer();
    return lmflow::Status::Ok();
  }

  int BoundPort() const noexcept { return bound_port_; }

 private:
  lmflow::Status ApplyLiveOptions(lmflow::Context& ctx) {
    const int q = static_cast<int>(ctx.OptionI64("quality", 80));
    if (q < 1 || q > 100) {
      return ctx.Fail("MjpegHttpSink: quality must be in [1, 100]");
    }
    const double fps = ctx.OptionF64("max_fps", 0.0);
    if (!(fps >= 0.0)) {
      return ctx.Fail("MjpegHttpSink: max_fps must be >= 0");
    }
    quality_.store(q, std::memory_order_relaxed);
    max_fps_.store(fps, std::memory_order_relaxed);
    paused_.store(ctx.OptionBool("paused", false), std::memory_order_relaxed);
    return lmflow::Status::Ok();
  }

  bool StartServer(std::string* err_out) {
    StopServer();
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      if (err_out) *err_out = "WSAStartup failed";
      return false;
    }
    wsa_started_ = true;
#endif
    detail::SocketFd fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == detail::kInvalidSocket) {
      if (err_out) *err_out = "socket() failed";
      return false;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(configured_port_));
    if (bind_host_.empty() || bind_host_ == "0.0.0.0") {
      addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
      detail::CloseSocket(fd);
      if (err_out) *err_out = "invalid IPv4 bind address '" + bind_host_ + "'";
      return false;
    }

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      detail::CloseSocket(fd);
      if (err_out) {
        *err_out = "bind(" + bind_host_ + ":" + std::to_string(configured_port_) + ") failed";
      }
      return false;
    }
    if (::listen(fd, 16) != 0) {
      detail::CloseSocket(fd);
      if (err_out) *err_out = "listen() failed";
      return false;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
      bound_port_ = ntohs(bound.sin_port);
    } else {
      bound_port_ = configured_port_;
    }

    if (!port_file_.empty()) {
      std::ofstream pf(port_file_, std::ios::trunc);
      if (pf) {
        pf << bound_port_ << "\n";
      }
    }

    listen_fd_ = fd;
    stop_.store(false, std::memory_order_release);
    accept_thread_ = std::thread([this]() { AcceptLoop(); });
    return true;
  }

  void StopServer() noexcept {
    stop_.store(true, std::memory_order_release);
    frame_cv_.notify_all();
    if (listen_fd_ != detail::kInvalidSocket) {
#if !defined(_WIN32)
      ::shutdown(listen_fd_, SHUT_RDWR);
#endif
      detail::CloseSocket(listen_fd_);
      listen_fd_ = detail::kInvalidSocket;
    }
    if (accept_thread_.joinable()) {
      accept_thread_.join();
    }
    std::vector<std::thread> clients;
    {
      std::lock_guard<std::mutex> lk(clients_mu_);
      clients.swap(client_threads_);
    }
    for (auto& t : clients) {
      if (t.joinable()) t.join();
    }
#if defined(_WIN32)
    if (wsa_started_) {
      WSACleanup();
      wsa_started_ = false;
    }
#endif
  }

  void AcceptLoop() {
    while (!stop_.load(std::memory_order_acquire)) {
#if !defined(_WIN32)
      pollfd pfd{};
      pfd.fd = listen_fd_;
      pfd.events = POLLIN;
      int prc = ::poll(&pfd, 1, 50);
      if (prc <= 0) continue;
#endif
      sockaddr_in cli{};
      socklen_t clen = sizeof(cli);
      detail::SocketFd cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
      if (cfd == detail::kInvalidSocket) {
        if (stop_.load(std::memory_order_acquire)) break;
        continue;
      }
      if (stop_.load(std::memory_order_acquire)) {
        detail::CloseSocket(cfd);
        break;
      }
      std::lock_guard<std::mutex> lk(clients_mu_);
      client_threads_.emplace_back([this, cfd]() { HandleClient(cfd); });
    }
  }

  void HandleClient(detail::SocketFd fd) {
#if defined(__APPLE__)
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    char req_buf[2048];
#if !defined(_WIN32)
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    if (::poll(&pfd, 1, 2000) <= 0) {
      detail::CloseSocket(fd);
      return;
    }
#endif
    const auto n = ::recv(fd, req_buf, sizeof(req_buf) - 1, 0);
    if (n <= 0) {
      detail::CloseSocket(fd);
      return;
    }
    req_buf[n] = '\0';
    std::string req(req_buf, static_cast<size_t>(n));
    std::string path = "/";
    if (req.rfind("GET ", 0) == 0) {
      const size_t sp = req.find(' ', 4);
      if (sp != std::string::npos) {
        path = req.substr(4, sp - 4);
        const size_t q = path.find('?');
        if (q != std::string::npos) path.resize(q);
      }
    } else {
      const std::string resp =
          "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
      detail::SendAll(fd, resp.data(), resp.size());
      detail::CloseSocket(fd);
      return;
    }

    if (path == "/" || path == "/index.html") {
      const std::string body = detail::BuildPreviewHtml(title_);
      std::ostringstream hdr;
      hdr << "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
          << "Cache-Control: no-store\r\nContent-Length: " << body.size()
          << "\r\nConnection: close\r\n\r\n";
      const std::string h = hdr.str();
      detail::SendAll(fd, h.data(), h.size());
      detail::SendAll(fd, body.data(), body.size());
    } else if (path == "/stats.json") {
      int w = 0;
      int h = 0;
      uint64_t seq = 0;
      {
        std::lock_guard<std::mutex> lk(frame_mu_);
        w = latest_width_;
        h = latest_height_;
        seq = frame_seq_;
      }
      std::ostringstream body;
      body << "{\"frames_received\":" << frames_received_.load(std::memory_order_relaxed)
           << ",\"frames_encoded\":" << frames_encoded_.load(std::memory_order_relaxed)
           << ",\"frame_seq\":" << seq
           << ",\"width\":" << w
           << ",\"height\":" << h
           << ",\"quality\":" << quality_.load(std::memory_order_relaxed)
           << ",\"max_fps\":" << max_fps_.load(std::memory_order_relaxed)
           << ",\"paused\":" << (paused_.load(std::memory_order_relaxed) ? "true" : "false")
           << ",\"clients_connected\":" << active_stream_clients_.load(std::memory_order_relaxed)
           << ",\"port\":" << bound_port_ << "}";
      const std::string b = body.str();
      std::ostringstream hdr;
      hdr << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
          << "Cache-Control: no-store\r\nContent-Length: " << b.size()
          << "\r\nConnection: close\r\n\r\n";
      const std::string hs = hdr.str();
      detail::SendAll(fd, hs.data(), hs.size());
      detail::SendAll(fd, b.data(), b.size());
    } else if (path == "/snapshot.jpg") {
      std::shared_ptr<std::vector<uint8_t>> frame;
      {
        std::lock_guard<std::mutex> lk(frame_mu_);
        frame = latest_jpeg_;
      }
      if (!frame || frame->empty()) {
        const std::string resp =
            "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\n"
            "Content-Length: 14\r\nConnection: close\r\n\r\nno frame ready";
        detail::SendAll(fd, resp.data(), resp.size());
      } else {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n"
            << "Content-Length: " << frame->size() << "\r\nConnection: close\r\n\r\n";
        const std::string hs = hdr.str();
        detail::SendAll(fd, hs.data(), hs.size());
        detail::SendAll(fd, frame->data(), frame->size());
      }
    } else if (path == "/stream.mjpg") {
      active_stream_clients_.fetch_add(1, std::memory_order_relaxed);
      const std::string hdr =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: multipart/x-mixed-replace; boundary=lmflowmjpeg\r\n"
          "Cache-Control: no-cache, no-store, must-revalidate\r\n"
          "Pragma: no-cache\r\n"
          "Connection: close\r\n\r\n";
      if (detail::SendAll(fd, hdr.data(), hdr.size())) {
        uint64_t last_seq = 0;
        while (!stop_.load(std::memory_order_acquire)) {
          std::shared_ptr<std::vector<uint8_t>> frame;
          {
            std::unique_lock<std::mutex> lk(frame_mu_);
            frame_cv_.wait_for(lk, std::chrono::milliseconds(100), [&]() {
              return stop_.load(std::memory_order_acquire) ||
                     (latest_jpeg_ && frame_seq_ != last_seq);
            });
            if (stop_.load(std::memory_order_acquire)) break;
            if (!latest_jpeg_ || frame_seq_ == last_seq) continue;
            frame = latest_jpeg_;
            last_seq = frame_seq_;
          }
          std::ostringstream part;
          part << "--lmflowmjpeg\r\nContent-Type: image/jpeg\r\nContent-Length: "
               << frame->size() << "\r\n\r\n";
          const std::string p = part.str();
          if (!detail::SendAll(fd, p.data(), p.size()) ||
              !detail::SendAll(fd, frame->data(), frame->size()) ||
              !detail::SendAll(fd, "\r\n", 2)) {
            break;
          }
        }
      }
      active_stream_clients_.fetch_sub(1, std::memory_order_relaxed);
    } else {
      const std::string resp =
          "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
      detail::SendAll(fd, resp.data(), resp.size());
    }
    detail::CloseSocket(fd);
  }

  std::string bind_host_ = "127.0.0.1";
  int configured_port_ = 8081;
  int bound_port_ = 0;
  std::string title_ = "LMFlow Live Preview";
  std::string port_file_;
  std::string snapshot_path_;

  std::atomic<int> quality_{80};
  std::atomic<double> max_fps_{0.0};
  std::atomic<bool> paused_{false};
  std::chrono::steady_clock::time_point last_emit_tp_{};

  std::atomic<uint64_t> frames_received_{0};
  std::atomic<uint64_t> frames_encoded_{0};
  std::atomic<int> active_stream_clients_{0};

  std::mutex frame_mu_;
  std::condition_variable frame_cv_;
  std::shared_ptr<std::vector<uint8_t>> latest_jpeg_;
  int latest_width_ = 0;
  int latest_height_ = 0;
  uint64_t frame_seq_ = 0;

  detail::SocketFd listen_fd_ = detail::kInvalidSocket;
  std::atomic<bool> stop_{true};
  std::thread accept_thread_;
  std::mutex clients_mu_;
  std::vector<std::thread> client_threads_;
#if defined(_WIN32)
  bool wsa_started_ = false;
#endif
};

}  // namespace lmflow_rt
