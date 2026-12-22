#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace lmflow_rtsp {

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSocket = INVALID_SOCKET;
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidSocket = -1;
#endif

inline void EnsureSocketsInitialized() {
#ifdef _WIN32
  static const bool kInitialized = []() {
    WSADATA wsa{};
    return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
  }();
  (void)kInitialized;
#endif
}

inline int LastSocketError() {
#ifdef _WIN32
  return WSAGetLastError();
#else
  return errno;
#endif
}

inline std::string SocketErrorMessage(int code) {
#ifdef _WIN32
  return "WSA error " + std::to_string(code);
#else
  return std::string(std::strerror(code)) + " (errno=" + std::to_string(code) + ")";
#endif
}

inline bool IsWouldBlockError(int code) {
#ifdef _WIN32
  return code == WSAEWOULDBLOCK || code == WSAEINPROGRESS;
#else
  return code == EAGAIN || code == EWOULDBLOCK || code == EINPROGRESS;
#endif
}

inline void CloseNativeSocket(NativeSocket fd) {
  if (fd == kInvalidSocket) return;
#ifdef _WIN32
  ::closesocket(fd);
#else
  ::close(fd);
#endif
}

inline bool SetNonBlocking(NativeSocket fd, std::string* error) {
#ifdef _WIN32
  u_long mode = 1;
  if (::ioctlsocket(fd, FIONBIO, &mode) != 0) {
    if (error) *error = "ioctlsocket(FIONBIO) failed: " + SocketErrorMessage(LastSocketError());
    return false;
  }
  return true;
#else
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    if (error) *error = "fcntl(O_NONBLOCK) failed: " + SocketErrorMessage(LastSocketError());
    return false;
  }
  return true;
#endif
}

inline void DisableSigPipe(NativeSocket fd) {
#if defined(SO_NOSIGPIPE) && !defined(_WIN32)
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

inline int SendFlags() {
#if defined(MSG_NOSIGNAL) && !defined(_WIN32)
  return MSG_NOSIGNAL;
#else
  return 0;
#endif
}

class SocketHandle {
 public:
  SocketHandle() = default;
  explicit SocketHandle(NativeSocket fd) : fd_(fd) {}
  ~SocketHandle() { Reset(); }

  SocketHandle(const SocketHandle&) = delete;
  SocketHandle& operator=(const SocketHandle&) = delete;

  SocketHandle(SocketHandle&& other) noexcept : fd_(other.fd_) {
    other.fd_ = kInvalidSocket;
  }
  SocketHandle& operator=(SocketHandle&& other) noexcept {
    if (this != &other) {
      Reset();
      fd_ = other.fd_;
      other.fd_ = kInvalidSocket;
    }
    return *this;
  }

  bool Valid() const { return fd_ != kInvalidSocket; }
  NativeSocket Fd() const { return fd_; }

  void Reset(NativeSocket fd = kInvalidSocket) {
    if (fd_ != kInvalidSocket) {
      CloseNativeSocket(fd_);
    }
    fd_ = fd;
  }

 private:
  NativeSocket fd_ = kInvalidSocket;
};

enum class IoResult {
  kOk,
  kTimeout,
  kEof,
  kError,
};

inline int PollSingleSocket(NativeSocket fd, short events, int timeout_ms, short* revents_out) {
  if (revents_out) *revents_out = 0;
#ifdef _WIN32
  WSAPOLLFD pfd{};
  pfd.fd = fd;
  pfd.events = events;
  const int rc = ::WSAPoll(&pfd, 1, timeout_ms);
  if (revents_out) *revents_out = pfd.revents;
  return rc;
#else
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = events;
  int rc = 0;
  do {
    rc = ::poll(&pfd, 1, timeout_ms);
  } while (rc < 0 && errno == EINTR);
  if (revents_out) *revents_out = pfd.revents;
  return rc;
#endif
}

inline bool ConnectTcpStart(const std::string& host,
                            uint16_t port,
                            SocketHandle* out_sock,
                            bool* out_in_progress,
                            std::string* error) {
  EnsureSocketsInitialized();
  if (out_sock) out_sock->Reset();
  if (out_in_progress) *out_in_progress = false;

  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;

  const std::string port_str = std::to_string(port);
  struct addrinfo* list = nullptr;
  const int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &list);
  if (gai != 0 || !list) {
    if (error) {
      *error = "failed to resolve host '" + host + ":" + port_str + "'";
    }
    return false;
  }

  std::string last_err = "unable to connect to " + host + ":" + port_str;
  for (struct addrinfo* cur = list; cur != nullptr; cur = cur->ai_next) {
    SocketHandle sock(::socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol));
    if (!sock.Valid()) {
      last_err = "socket() failed: " + SocketErrorMessage(LastSocketError());
      continue;
    }
    DisableSigPipe(sock.Fd());
    if (!SetNonBlocking(sock.Fd(), &last_err)) {
      continue;
    }
    const int rc =
        ::connect(sock.Fd(), cur->ai_addr, static_cast<int>(cur->ai_addrlen));
    if (rc == 0) {
      if (out_sock) *out_sock = std::move(sock);
      if (out_in_progress) *out_in_progress = false;
      ::freeaddrinfo(list);
      return true;
    }
    const int err = LastSocketError();
    if (IsWouldBlockError(err)) {
      if (out_sock) *out_sock = std::move(sock);
      if (out_in_progress) *out_in_progress = true;
      ::freeaddrinfo(list);
      return true;
    }
    last_err = "connect(" + host + ":" + port_str + ") failed: " + SocketErrorMessage(err);
  }
  ::freeaddrinfo(list);
  if (error) *error = last_err;
  return false;
}

inline IoResult ConnectTcpPoll(NativeSocket fd, int timeout_ms, std::string* error) {
  short revents = 0;
  const int rc = PollSingleSocket(fd, POLLOUT, timeout_ms, &revents);
  if (rc == 0) return IoResult::kTimeout;
  if (rc < 0) {
    if (error) *error = "poll(connect) failed: " + SocketErrorMessage(LastSocketError());
    return IoResult::kError;
  }
  int so_err = 0;
#ifdef _WIN32
  int optlen = sizeof(so_err);
  const int gsrc = ::getsockopt(
      fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &optlen);
#else
  socklen_t optlen = sizeof(so_err);
  const int gsrc = ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &optlen);
#endif
  if (gsrc != 0) {
    if (error) *error = "getsockopt(SO_ERROR) failed: " + SocketErrorMessage(LastSocketError());
    return IoResult::kError;
  }
  if (so_err != 0) {
    if (error) *error = "TCP connect failed: " + SocketErrorMessage(so_err);
    return IoResult::kError;
  }
  if ((revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
    if (error) *error = "TCP connect failed: peer closed or socket error";
    return IoResult::kError;
  }
  return IoResult::kOk;
}

inline IoResult SendSlice(NativeSocket fd,
                          const char* data,
                          size_t size,
                          size_t* sent_out,
                          int timeout_ms,
                          std::string* error) {
  if (sent_out) *sent_out = 0;
  if (size == 0) return IoResult::kOk;
  short revents = 0;
  const int rc = PollSingleSocket(fd, POLLOUT, timeout_ms, &revents);
  if (rc == 0) return IoResult::kTimeout;
  if (rc < 0) {
    if (error) *error = "poll(send) failed: " + SocketErrorMessage(LastSocketError());
    return IoResult::kError;
  }
  if ((revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
    if (error) *error = "socket write closed by peer";
    return IoResult::kEof;
  }
#ifdef _WIN32
  const int chunk = size > 65536 ? 65536 : static_cast<int>(size);
  const int n = ::send(fd, data, chunk, SendFlags());
#else
  ssize_t n = 0;
  do {
    n = ::send(fd, data, size, SendFlags());
  } while (n < 0 && errno == EINTR);
#endif
  if (n > 0) {
    if (sent_out) *sent_out = static_cast<size_t>(n);
    return IoResult::kOk;
  }
  const int err = LastSocketError();
  if (IsWouldBlockError(err)) return IoResult::kTimeout;
  if (error) *error = "send() failed: " + SocketErrorMessage(err);
  return IoResult::kError;
}

inline IoResult RecvSlice(NativeSocket fd,
                          uint8_t* buf,
                          size_t cap,
                          size_t* got_out,
                          int timeout_ms,
                          std::string* error) {
  if (got_out) *got_out = 0;
  short revents = 0;
  const int rc = PollSingleSocket(fd, POLLIN, timeout_ms, &revents);
  if (rc == 0) return IoResult::kTimeout;
  if (rc < 0) {
    if (error) *error = "poll(recv) failed: " + SocketErrorMessage(LastSocketError());
    return IoResult::kError;
  }
  if ((revents & POLLNVAL) != 0) {
    if (error) *error = "socket invalid during recv";
    return IoResult::kError;
  }
#ifdef _WIN32
  const int n = ::recv(fd, reinterpret_cast<char*>(buf), static_cast<int>(cap), 0);
#else
  ssize_t n = 0;
  do {
    n = ::recv(fd, buf, cap, 0);
  } while (n < 0 && errno == EINTR);
#endif
  if (n > 0) {
    if (got_out) *got_out = static_cast<size_t>(n);
    return IoResult::kOk;
  }
  if (n == 0) return IoResult::kEof;
  const int err = LastSocketError();
  if (IsWouldBlockError(err)) return IoResult::kTimeout;
  if (error) *error = "recv() failed: " + SocketErrorMessage(err);
  return IoResult::kError;
}

inline bool BindUdpPair(SocketHandle* rtp_out,
                        SocketHandle* rtcp_out,
                        uint16_t* rtp_port_out,
                        std::string* error) {
  EnsureSocketsInitialized();
  if (rtp_out) rtp_out->Reset();
  if (rtcp_out) rtcp_out->Reset();
  if (rtp_port_out) *rtp_port_out = 0;

  for (int attempt = 0; attempt < 32; ++attempt) {
    SocketHandle rtp(::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
    if (!rtp.Valid()) {
      if (error) *error = "UDP socket() failed: " + SocketErrorMessage(LastSocketError());
      return false;
    }
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = 0;
    if (::bind(rtp.Fd(), reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      continue;
    }
    struct sockaddr_in bound{};
#ifdef _WIN32
    int len = sizeof(bound);
#else
    socklen_t len = sizeof(bound);
#endif
    if (::getsockname(rtp.Fd(), reinterpret_cast<struct sockaddr*>(&bound), &len) != 0) {
      continue;
    }
    uint16_t port = ntohs(bound.sin_port);
    if ((port & 1u) != 0 || port >= 65534) {
      const uint16_t candidate = static_cast<uint16_t>((port & ~1u) < 1024 ? 1024 : (port & ~1u));
      if (candidate >= 65534) continue;
      SocketHandle even_rtp(::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
      if (!even_rtp.Valid()) continue;
      addr.sin_port = htons(candidate);
      if (::bind(even_rtp.Fd(), reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        continue;
      }
      rtp = std::move(even_rtp);
      port = candidate;
    }

    SocketHandle rtcp(::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
    if (!rtcp.Valid()) continue;
    struct sockaddr_in rtcp_addr{};
    rtcp_addr.sin_family = AF_INET;
    rtcp_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    rtcp_addr.sin_port = htons(static_cast<uint16_t>(port + 1));
    if (::bind(rtcp.Fd(), reinterpret_cast<const struct sockaddr*>(&rtcp_addr), sizeof(rtcp_addr)) != 0) {
      continue;
    }

    const int rcvbuf = 1 << 20;
#ifdef _WIN32
    ::setsockopt(rtp.Fd(), SOL_SOCKET, SO_RCVBUF,
                 reinterpret_cast<const char*>(&rcvbuf), sizeof(rcvbuf));
#else
    ::setsockopt(rtp.Fd(), SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
#endif
    if (!SetNonBlocking(rtp.Fd(), error) || !SetNonBlocking(rtcp.Fd(), error)) {
      return false;
    }
    if (rtp_out) *rtp_out = std::move(rtp);
    if (rtcp_out) *rtcp_out = std::move(rtcp);
    if (rtp_port_out) *rtp_port_out = port;
    return true;
  }

  if (error) *error = "failed to bind an even/odd local UDP port pair for RTP/RTCP";
  return false;
}

inline IoResult RecvUdpDatagram(NativeSocket fd,
                                uint8_t* buf,
                                size_t cap,
                                size_t* got_out,
                                int timeout_ms,
                                std::string* error) {
  if (got_out) *got_out = 0;
  short revents = 0;
  const int rc = PollSingleSocket(fd, POLLIN, timeout_ms, &revents);
  if (rc == 0) return IoResult::kTimeout;
  if (rc < 0) {
    if (error) *error = "poll(udp) failed: " + SocketErrorMessage(LastSocketError());
    return IoResult::kError;
  }
#ifdef _WIN32
  const int n = ::recvfrom(
      fd, reinterpret_cast<char*>(buf), static_cast<int>(cap), 0, nullptr, nullptr);
#else
  ssize_t n = 0;
  do {
    n = ::recvfrom(fd, buf, cap, 0, nullptr, nullptr);
  } while (n < 0 && errno == EINTR);
#endif
  if (n > 0) {
    if (got_out) *got_out = static_cast<size_t>(n);
    return IoResult::kOk;
  }
  if (n == 0) return IoResult::kTimeout;
  const int err = LastSocketError();
  if (IsWouldBlockError(err)) return IoResult::kTimeout;
  if (error) *error = "recvfrom() failed: " + SocketErrorMessage(err);
  return IoResult::kError;
}

inline void DrainUdpNonBlocking(NativeSocket fd) {
  if (fd == kInvalidSocket) return;
  uint8_t scratch[2048];
  for (int i = 0; i < 16; ++i) {
#ifdef _WIN32
    const int n = ::recvfrom(
        fd, reinterpret_cast<char*>(scratch), sizeof(scratch), 0, nullptr, nullptr);
#else
    const ssize_t n = ::recvfrom(fd, scratch, sizeof(scratch), 0, nullptr, nullptr);
#endif
    if (n <= 0) break;
  }
}

inline int64_t SteadyNowUs() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

}  // namespace lmflow_rtsp
