#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <sstream>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "rtsp_protocol.hpp"
#include "rtsp_socket.hpp"

namespace lmflow_rtsp {

class RtspSourceKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BYTES);
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    CloseTransport(/*send_teardown=*/false);

    const char* raw_url = nullptr;
    if (cc.RequireOption("url", &raw_url) != LMFLOW_OK || !raw_url || !*raw_url) {
      return cc.Fail("RtspSource requires a non-empty string option 'url'");
    }
    std::string parse_err;
    if (!ParseRtspUrl(raw_url, &url_, &parse_err)) {
      return cc.Fail(("RtspSource: " + parse_err).c_str());
    }
    sanitized_url_ = url_.RequestUri();

    transport_ = ToLowerAscii(cc.OptionStr("transport", "tcp"));
    if (transport_ != "tcp" && transport_ != "udp") {
      return cc.Fail("RtspSource option 'transport' must be 'tcp' or 'udp'");
    }

    reconnect_delay_ms_ = cc.OptionI64("reconnect_delay_ms", 1000);
    if (reconnect_delay_ms_ < 0 || reconnect_delay_ms_ > 300000) {
      return cc.Fail("RtspSource option 'reconnect_delay_ms' must be in 0..300000");
    }

    max_retries_ = cc.OptionI64("max_retries", 3);
    if (max_retries_ < -1) {
      return cc.Fail("RtspSource option 'max_retries' must be >= -1");
    }

    io_timeout_ms_ = cc.OptionI64("io_timeout_ms", 5000);
    if (io_timeout_ms_ < 10 || io_timeout_ms_ > 600000) {
      return cc.Fail("RtspSource option 'io_timeout_ms' must be in 10..600000");
    }

    poll_interval_ms_ = cc.OptionI64("poll_interval_ms", 25);
    if (poll_interval_ms_ < 1 || poll_interval_ms_ > 1000) {
      return cc.Fail("RtspSource option 'poll_interval_ms' must be in 1..1000");
    }
    if (poll_interval_ms_ > io_timeout_ms_) {
      poll_interval_ms_ = io_timeout_ms_;
    }

    max_frames_ = cc.OptionI64("max_frames", 0);
    if (max_frames_ < 0) {
      return cc.Fail("RtspSource option 'max_frames' must be >= 0");
    }

    media_type_ = ToLowerAscii(cc.OptionStr("media_type", "video"));
    if (media_type_ != "video" && media_type_ != "audio") {
      return cc.Fail("RtspSource option 'media_type' must be 'video' or 'audio'");
    }

    depacketize_ = cc.OptionBool("depacketize", true);

    const std::string ts_mode_str = ToLowerAscii(cc.OptionStr("timestamp_mode", "rtp"));
    if (ts_mode_str == "rtp") {
      ts_mode_ = MonotonicTimestampTracker::Mode::kRtp;
    } else if (ts_mode_str == "wall") {
      ts_mode_ = MonotonicTimestampTracker::Mode::kWall;
    } else {
      return cc.Fail("RtspSource option 'timestamp_mode' must be 'rtp' or 'wall'");
    }

    user_agent_ = cc.OptionStr("user_agent", "LMFlow-RtspSource/0.1");
    if (user_agent_.empty() || ContainsControlChars(user_agent_)) {
      return cc.Fail("RtspSource option 'user_agent' must be non-empty without control characters");
    }

    state_ = State::kConnectStart;
    handshake_step_ = HandshakeStep::kOptions;
    auth_ = RtspAuthState{};
    auth_retried_step_ = false;
    cseq_ = 0;
    session_id_.clear();
    session_timeout_sec_ = 60;
    rtp_interleaved_ch_ = 0;
    rtcp_interleaved_ch_ = 1;
    udp_rtp_port_ = 0;
    track_ = SdpTrack{};
    stream_buf_.Clear();
    send_buf_.clear();
    send_offset_ = 0;
    ready_frames_.clear();
    assembler_.ResetSession();

    frames_emitted_ = 0;
    consecutive_retries_ = 0;
    total_reconnects_ = 0;
    received_frame_this_session_ = false;
    const int64_t now_us = SteadyNowUs();
    ts_tracker_.Reset(ts_mode_, now_us);
    deadline_us_ = now_us + io_timeout_ms_ * 1000LL;
    last_keepalive_us_ = now_us;
    run_active_ = true;

    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override {
    const char* raw_url = nullptr;
    if (cc.RequireOption("url", &raw_url) != LMFLOW_OK || !raw_url || !*raw_url) {
      return cc.Fail("RtspSource requires a non-empty string option 'url'");
    }
    RtspUrl next_url;
    std::string parse_err;
    if (!ParseRtspUrl(raw_url, &next_url, &parse_err)) {
      return cc.Fail(("RtspSource: " + parse_err).c_str());
    }
    const std::string next_transport = ToLowerAscii(cc.OptionStr("transport", "tcp"));
    if (next_transport != "tcp" && next_transport != "udp") {
      return cc.Fail("RtspSource option 'transport' must be 'tcp' or 'udp'");
    }
    const std::string next_media = ToLowerAscii(cc.OptionStr("media_type", "video"));
    if (next_media != "video" && next_media != "audio") {
      return cc.Fail("RtspSource option 'media_type' must be 'video' or 'audio'");
    }
    const std::string next_ts_mode_str = ToLowerAscii(cc.OptionStr("timestamp_mode", "rtp"));
    MonotonicTimestampTracker::Mode next_ts_mode = MonotonicTimestampTracker::Mode::kRtp;
    if (next_ts_mode_str == "rtp") {
      next_ts_mode = MonotonicTimestampTracker::Mode::kRtp;
    } else if (next_ts_mode_str == "wall") {
      next_ts_mode = MonotonicTimestampTracker::Mode::kWall;
    } else {
      return cc.Fail("RtspSource option 'timestamp_mode' must be 'rtp' or 'wall'");
    }
    const std::string next_user_agent = cc.OptionStr("user_agent", "LMFlow-RtspSource/0.1");
    if (next_user_agent.empty() || ContainsControlChars(next_user_agent)) {
      return cc.Fail("RtspSource option 'user_agent' must be non-empty without control characters");
    }

    // While a run is active, reject structural endpoint/credential/transport/timestamp edits
    // that would require tearing down the active RTSP session or breaking timestamp continuity.
    // Between runs (after Graph::reset() and before BeginRun()), allow them so BeginRun connects
    // to the updated endpoint cleanly.
    if (run_active_) {
      if (next_url.RequestUri() != sanitized_url_ ||
          next_url.username != url_.username ||
          next_url.password != url_.password) {
        return cc.Fail("RtspSource live update cannot change 'url' or credentials without reconnect");
      }
      if (next_transport != transport_) {
        return cc.Fail("RtspSource live update cannot change 'transport' without reconnect");
      }
      if (next_media != media_type_) {
        return cc.Fail("RtspSource live update cannot change 'media_type' without reconnect");
      }
      if (next_ts_mode != ts_mode_) {
        return cc.Fail("RtspSource live update cannot change 'timestamp_mode' mid-stream");
      }
    }

    const int64_t next_reconnect_delay_ms = cc.OptionI64("reconnect_delay_ms", 1000);
    if (next_reconnect_delay_ms < 0 || next_reconnect_delay_ms > 300000) {
      return cc.Fail("RtspSource option 'reconnect_delay_ms' must be in 0..300000");
    }
    const int64_t next_max_retries = cc.OptionI64("max_retries", 3);
    if (next_max_retries < -1) {
      return cc.Fail("RtspSource option 'max_retries' must be >= -1");
    }
    const int64_t next_io_timeout_ms = cc.OptionI64("io_timeout_ms", 5000);
    if (next_io_timeout_ms < 10 || next_io_timeout_ms > 600000) {
      return cc.Fail("RtspSource option 'io_timeout_ms' must be in 10..600000");
    }
    int64_t next_poll_interval_ms = cc.OptionI64("poll_interval_ms", 25);
    if (next_poll_interval_ms < 1 || next_poll_interval_ms > 1000) {
      return cc.Fail("RtspSource option 'poll_interval_ms' must be in 1..1000");
    }
    if (next_poll_interval_ms > next_io_timeout_ms) {
      next_poll_interval_ms = next_io_timeout_ms;
    }
    const int64_t next_max_frames = cc.OptionI64("max_frames", 0);
    if (next_max_frames < 0) {
      return cc.Fail("RtspSource option 'max_frames' must be >= 0");
    }
    const bool next_depacketize = cc.OptionBool("depacketize", true);

    if (!run_active_) {
      url_ = std::move(next_url);
      sanitized_url_ = url_.RequestUri();
      transport_ = next_transport;
      media_type_ = next_media;
      ts_mode_ = next_ts_mode;
    }
    const int64_t prev_io_timeout_ms = io_timeout_ms_;
    reconnect_delay_ms_ = next_reconnect_delay_ms;
    max_retries_ = next_max_retries;
    io_timeout_ms_ = next_io_timeout_ms;
    poll_interval_ms_ = next_poll_interval_ms;
    max_frames_ = next_max_frames;
    user_agent_ = next_user_agent;
    if (next_depacketize != depacketize_) {
      depacketize_ = next_depacketize;
      if (state_ == State::kStreaming) {
        assembler_.Configure(track_.codec, depacketize_, track_.h264_sprop_annexb);
      }
    }
    if (run_active_ && next_io_timeout_ms != prev_io_timeout_ms &&
        state_ != State::kReconnectWait && state_ != State::kDone) {
      const int64_t delta_us = (next_io_timeout_ms - prev_io_timeout_ms) * 1000LL;
      deadline_us_ += delta_us;
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (state_ == State::kDone) {
      cc.SourceDone();
      return lmflow::Status::Ok();
    }

    if (!ready_frames_.empty()) {
      return EmitNextReadyFrame(cc);
    }

    if (state_ == State::kReconnectWait) {
      state_ = State::kConnectStart;
    }

    const int64_t slice_deadline_us = SteadyNowUs() + poll_interval_ms_ * 1000LL;

    while (true) {
      const int64_t now_us = SteadyNowUs();
      const int remaining_slice_ms = static_cast<int>(
          std::max<int64_t>(0, (slice_deadline_us - now_us) / 1000LL));

      switch (state_) {
        case State::kConnectStart: {
          CloseTransport(/*send_teardown=*/false);
          stream_buf_.Clear();
          send_buf_.clear();
          send_offset_ = 0;
          session_id_.clear();
          auth_ = RtspAuthState{};
          auth_retried_step_ = false;
          cseq_ = 0;
          received_frame_this_session_ = false;

          bool in_progress = false;
          std::string err;
          if (!ConnectTcpStart(url_.host, url_.port, &tcp_sock_, &in_progress, &err)) {
            return HandleDisconnect(cc, err);
          }
          deadline_us_ = SteadyNowUs() + io_timeout_ms_ * 1000LL;
          if (in_progress) {
            state_ = State::kConnecting;
          } else {
            BeginHandshakeStep(HandshakeStep::kOptions);
          }
          break;
        }

        case State::kConnecting: {
          std::string err;
          const IoResult rc = ConnectTcpPoll(tcp_sock_.Fd(), remaining_slice_ms, &err);
          if (rc == IoResult::kOk) {
            BeginHandshakeStep(HandshakeStep::kOptions);
            break;
          }
          if (rc == IoResult::kError || rc == IoResult::kEof) {
            return HandleDisconnect(cc, err);
          }
          if (SteadyNowUs() >= deadline_us_) {
            return HandleDisconnect(cc, "TCP connect timed out");
          }
          return YieldWaiting(cc, 1);
        }

        case State::kHandshakeSend: {
          size_t sent = 0;
          std::string err;
          const IoResult rc = SendSlice(
              tcp_sock_.Fd(),
              send_buf_.data() + send_offset_,
              send_buf_.size() - send_offset_,
              &sent,
              remaining_slice_ms,
              &err);
          if (rc == IoResult::kOk) {
            send_offset_ += sent;
            if (send_offset_ >= send_buf_.size()) {
              send_buf_.clear();
              send_offset_ = 0;
              state_ = State::kHandshakeRecv;
            }
            break;
          }
          if (rc == IoResult::kError || rc == IoResult::kEof) {
            return HandleDisconnect(cc, err);
          }
          if (SteadyNowUs() >= deadline_us_) {
            return HandleDisconnect(cc, "RTSP request send timed out");
          }
          return YieldWaiting(cc, 1);
        }

        case State::kHandshakeRecv: {
          RtspResponse resp;
          InterleavedFrame ilv;
          std::string parse_err;
          const auto kind = stream_buf_.TryPop(&resp, &ilv, &parse_err);
          if (kind == RtspStreamBuffer::NextKind::kError) {
            return HandleDisconnect(cc, parse_err);
          }
          if (kind == RtspStreamBuffer::NextKind::kInterleaved) {
            break;
          }
          if (kind == RtspStreamBuffer::NextKind::kResponse) {
            std::string hs_err;
            if (!OnHandshakeResponse(resp, &hs_err)) {
              return HandleDisconnect(cc, hs_err);
            }
            if (!ready_frames_.empty()) {
              return EmitNextReadyFrame(cc);
            }
            break;
          }

          uint8_t tmp[4096];
          size_t got = 0;
          std::string err;
          const IoResult rc = RecvSlice(
              tcp_sock_.Fd(), tmp, sizeof(tmp), &got, remaining_slice_ms, &err);
          if (rc == IoResult::kOk) {
            if (!stream_buf_.Append(tmp, got, &err)) {
              return HandleDisconnect(cc, err);
            }
            break;
          }
          if (rc == IoResult::kEof) {
            return HandleDisconnect(cc, "RTSP peer closed connection during handshake");
          }
          if (rc == IoResult::kError) {
            return HandleDisconnect(cc, err);
          }
          if (SteadyNowUs() >= deadline_us_) {
            return HandleDisconnect(cc, "RTSP handshake timed out");
          }
          return YieldWaiting(cc, 1);
        }

        case State::kStreaming: {
          MaybeSendKeepalive();
          if (transport_ == "tcp") {
            const lmflow::Status st = PumpTcpStreaming(cc, remaining_slice_ms);
            if (!st.ok() || state_ != State::kStreaming || !ready_frames_.empty()) {
              if (!st.ok()) return st;
              if (!ready_frames_.empty()) return EmitNextReadyFrame(cc);
              return lmflow::Status::Ok();
            }
          } else {
            const lmflow::Status st = PumpUdpStreaming(cc, remaining_slice_ms);
            if (!st.ok() || state_ != State::kStreaming || !ready_frames_.empty()) {
              if (!st.ok()) return st;
              if (!ready_frames_.empty()) return EmitNextReadyFrame(cc);
              return lmflow::Status::Ok();
            }
          }
          if (SteadyNowUs() >= deadline_us_) {
            return HandleDisconnect(cc, "RTSP stream read timed out");
          }
          return YieldWaiting(cc, 1);
        }

        case State::kReconnectWait:
          return YieldWaiting(cc, static_cast<uint64_t>(reconnect_delay_ms_));

        case State::kDone:
          cc.SourceDone();
          return lmflow::Status::Ok();
      }

      if (SteadyNowUs() >= slice_deadline_us) {
        return YieldWaiting(cc, 1);
      }
    }
  }

  lmflow::Status EndRun(lmflow::Context&) override {
    run_active_ = false;
    CloseTransport(/*send_teardown=*/true);
    ready_frames_.clear();
    stream_buf_.Clear();
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    run_active_ = false;
    CloseTransport(/*send_teardown=*/true);
    ready_frames_.clear();
    stream_buf_.Clear();
    return lmflow::Status::Ok();
  }

 private:
  enum class State {
    kConnectStart,
    kConnecting,
    kHandshakeSend,
    kHandshakeRecv,
    kStreaming,
    kReconnectWait,
    kDone,
  };

  enum class HandshakeStep {
    kOptions,
    kDescribe,
    kSetup,
    kPlay,
  };

  std::string CurrentStepMethod() const {
    switch (handshake_step_) {
      case HandshakeStep::kOptions: return "OPTIONS";
      case HandshakeStep::kDescribe: return "DESCRIBE";
      case HandshakeStep::kSetup: return "SETUP";
      case HandshakeStep::kPlay: return "PLAY";
    }
    return "OPTIONS";
  }

  std::string CurrentStepUri() const {
    if (handshake_step_ == HandshakeStep::kSetup && !track_.control_url.empty()) {
      return track_.control_url;
    }
    return sanitized_url_;
  }

  void BeginHandshakeStep(HandshakeStep step) {
    handshake_step_ = step;
    auth_retried_step_ = false;
    QueueCurrentHandshakeRequest();
  }

  void QueueCurrentHandshakeRequest() {
    ++cseq_;
    const std::string method = CurrentStepMethod();
    const std::string uri = CurrentStepUri();
    std::ostringstream oss;
    oss << method << " " << uri << " RTSP/1.0\r\n";
    oss << "CSeq: " << cseq_ << "\r\n";
    oss << "User-Agent: " << user_agent_ << "\r\n";
    const std::string auth_hdr = auth_.BuildHeader(method, uri, url_.username, url_.password);
    if (!auth_hdr.empty()) {
      oss << "Authorization: " << auth_hdr << "\r\n";
    }
    if (!session_id_.empty() && handshake_step_ != HandshakeStep::kOptions &&
        handshake_step_ != HandshakeStep::kDescribe) {
      oss << "Session: " << session_id_ << "\r\n";
    }
    if (handshake_step_ == HandshakeStep::kDescribe) {
      oss << "Accept: application/sdp\r\n";
    } else if (handshake_step_ == HandshakeStep::kSetup) {
      if (transport_ == "tcp") {
        oss << "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n";
      } else {
        oss << "Transport: RTP/AVP;unicast;client_port=" << udp_rtp_port_ << "-"
            << (udp_rtp_port_ + 1) << "\r\n";
      }
    } else if (handshake_step_ == HandshakeStep::kPlay) {
      oss << "Range: npt=0.000-\r\n";
    }
    oss << "\r\n";

    send_buf_ = oss.str();
    send_offset_ = 0;
    deadline_us_ = SteadyNowUs() + io_timeout_ms_ * 1000LL;
    state_ = State::kHandshakeSend;
  }

  bool OnHandshakeResponse(const RtspResponse& resp, std::string* error) {
    if (resp.status_code == 401) {
      if (auth_retried_step_ || (url_.username.empty() && url_.password.empty())) {
        if (error) *error = "RTSP authentication failed (401 Unauthorized)";
        return false;
      }
      const std::string challenge = resp.Header("www-authenticate");
      if (!auth_.ParseChallenge(challenge)) {
        if (error) *error = "RTSP 401 response missing supported WWW-Authenticate challenge";
        return false;
      }
      auth_retried_step_ = true;
      QueueCurrentHandshakeRequest();
      return true;
    }

    if (resp.status_code < 200 || resp.status_code >= 300) {
      if (error) {
        *error = "RTSP " + CurrentStepMethod() + " failed with status " +
                 std::to_string(resp.status_code) + " " + resp.reason;
      }
      return false;
    }

    switch (handshake_step_) {
      case HandshakeStep::kOptions:
        BeginHandshakeStep(HandshakeStep::kDescribe);
        return true;

      case HandshakeStep::kDescribe: {
        const std::string content_base = resp.Header("content-base");
        std::string sdp_err;
        if (!ParseSdp(resp.body, media_type_, content_base, sanitized_url_, &track_, &sdp_err)) {
          if (error) *error = "RTSP DESCRIBE SDP error: " + sdp_err;
          return false;
        }
        if (transport_ == "udp") {
          std::string udp_err;
          if (!BindUdpPair(&udp_rtp_sock_, &udp_rtcp_sock_, &udp_rtp_port_, &udp_err)) {
            if (error) *error = udp_err;
            return false;
          }
        }
        BeginHandshakeStep(HandshakeStep::kSetup);
        return true;
      }

      case HandshakeStep::kSetup: {
        const std::string sess = resp.Header("session");
        if (!sess.empty()) {
          ParseSessionHeader(sess, &session_id_, &session_timeout_sec_);
        }
        if (transport_ == "tcp") {
          const std::string tr = resp.Header("transport");
          ParseInterleavedChannels(tr, &rtp_interleaved_ch_, &rtcp_interleaved_ch_);
        }
        BeginHandshakeStep(HandshakeStep::kPlay);
        return true;
      }

      case HandshakeStep::kPlay: {
        const std::string sess = resp.Header("session");
        if (!sess.empty() && session_id_.empty()) {
          ParseSessionHeader(sess, &session_id_, &session_timeout_sec_);
        }
        assembler_.Configure(track_.codec, depacketize_, track_.h264_sprop_annexb);
        const int64_t now_us = SteadyNowUs();
        deadline_us_ = now_us + io_timeout_ms_ * 1000LL;
        last_keepalive_us_ = now_us;
        state_ = State::kStreaming;
        return true;
      }
    }
    return false;
  }

  void MaybeSendKeepalive() {
    if (!tcp_sock_.Valid() || session_id_.empty()) return;
    const int64_t interval_us =
        std::max<int64_t>(5, session_timeout_sec_ / 2) * 1000000LL;
    const int64_t now_us = SteadyNowUs();
    if (now_us - last_keepalive_us_ < interval_us) return;
    last_keepalive_us_ = now_us;

    ++cseq_;
    std::ostringstream oss;
    oss << "OPTIONS " << sanitized_url_ << " RTSP/1.0\r\n"
        << "CSeq: " << cseq_ << "\r\n"
        << "User-Agent: " << user_agent_ << "\r\n";
    const std::string auth_hdr =
        auth_.BuildHeader("OPTIONS", sanitized_url_, url_.username, url_.password);
    if (!auth_hdr.empty()) {
      oss << "Authorization: " << auth_hdr << "\r\n";
    }
    oss << "Session: " << session_id_ << "\r\n\r\n";
    const std::string req = oss.str();
    size_t sent = 0;
    std::string ignored;
    (void)SendSlice(tcp_sock_.Fd(), req.data(), req.size(), &sent, 0, &ignored);
  }

  void IngestRtpPacket(lmflow::Context& cc, const uint8_t* data, size_t size) {
    RtpPacketView rtp;
    if (!ParseRtpPacket(data, size, &rtp)) return;
    if (track_.payload_type >= 0 &&
        static_cast<int>(rtp.payload_type) != track_.payload_type) {
      return;
    }
    cc.CounterAdd("rtsp.packets", 1);
    int64_t dropped = 0;
    std::vector<AssembledFrame> produced;
    assembler_.PushRtp(rtp, &produced, &dropped);
    if (dropped > 0) {
      cc.CounterAdd("rtsp.dropped_fragments", dropped);
    }
    for (auto& frame : produced) {
      ready_frames_.push_back(std::move(frame));
    }
    deadline_us_ = SteadyNowUs() + io_timeout_ms_ * 1000LL;
  }

  lmflow::Status PumpTcpStreaming(lmflow::Context& cc, int remaining_slice_ms) {
    while (ready_frames_.empty()) {
      RtspResponse resp;
      InterleavedFrame ilv;
      std::string parse_err;
      const auto kind = stream_buf_.TryPop(&resp, &ilv, &parse_err);
      if (kind == RtspStreamBuffer::NextKind::kError) {
        return HandleDisconnect(cc, parse_err);
      }
      if (kind == RtspStreamBuffer::NextKind::kResponse) {
        continue;
      }
      if (kind == RtspStreamBuffer::NextKind::kInterleaved) {
        if (ilv.channel == rtp_interleaved_ch_) {
          IngestRtpPacket(cc, ilv.payload.data(), ilv.payload.size());
        } else {
          deadline_us_ = SteadyNowUs() + io_timeout_ms_ * 1000LL;
        }
        continue;
      }

      uint8_t tmp[16384];
      size_t got = 0;
      std::string err;
      const IoResult rc = RecvSlice(
          tcp_sock_.Fd(), tmp, sizeof(tmp), &got, remaining_slice_ms, &err);
      if (rc == IoResult::kOk) {
        if (!stream_buf_.Append(tmp, got, &err)) {
          return HandleDisconnect(cc, err);
        }
        remaining_slice_ms = 0;
        continue;
      }
      if (rc == IoResult::kEof) {
        return HandleDisconnect(cc, "RTSP TCP stream closed by peer");
      }
      if (rc == IoResult::kError) {
        return HandleDisconnect(cc, err);
      }
      break;
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status PumpUdpStreaming(lmflow::Context& cc, int remaining_slice_ms) {
    DrainUdpNonBlocking(udp_rtcp_sock_.Fd());

    if (tcp_sock_.Valid()) {
      uint8_t ctrl[1024];
      size_t ctrl_got = 0;
      std::string ctrl_err;
      const IoResult crc = RecvSlice(tcp_sock_.Fd(), ctrl, sizeof(ctrl), &ctrl_got, 0, &ctrl_err);
      if (crc == IoResult::kEof) {
        return HandleDisconnect(cc, "RTSP control channel closed by peer");
      }
      if (crc == IoResult::kError) {
        return HandleDisconnect(cc, ctrl_err);
      }
      if (crc == IoResult::kOk) {
        std::string ignored;
        (void)stream_buf_.Append(ctrl, ctrl_got, &ignored);
        RtspResponse r;
        InterleavedFrame f;
        while (stream_buf_.TryPop(&r, &f, &ignored) == RtspStreamBuffer::NextKind::kResponse) {
        }
      }
    }

    uint8_t pkt[65536];
    size_t got = 0;
    std::string err;
    const IoResult rc = RecvUdpDatagram(
        udp_rtp_sock_.Fd(), pkt, sizeof(pkt), &got, remaining_slice_ms, &err);
    if (rc == IoResult::kOk) {
      IngestRtpPacket(cc, pkt, got);
      return lmflow::Status::Ok();
    }
    if (rc == IoResult::kError) {
      return HandleDisconnect(cc, err);
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EmitNextReadyFrame(lmflow::Context& cc) {
    AssembledFrame frame = std::move(ready_frames_.front());
    ready_frames_.pop_front();

    if (!received_frame_this_session_) {
      received_frame_this_session_ = true;
      consecutive_retries_ = 0;
    }

    const int64_t ts_us =
        ts_tracker_.NextTimestampUs(frame.rtp_timestamp, track_.clock_rate, SteadyNowUs());
    lmflow::Packet packet =
        lmflow::Packet::FromBytes(frame.data.data(), frame.data.size()).At(ts_us);
    if (packet.IsEmpty()) {
      return cc.Fail("RtspSource: failed to allocate output BYTES packet");
    }

    packet.SetMetadata("rtsp.url", sanitized_url_.c_str());
    packet.SetMetadata("rtsp.transport", transport_.c_str());
    packet.SetMetadata("rtsp.codec", track_.codec.c_str());
    packet.SetMetadata("rtsp.clock_rate", track_.clock_rate);
    packet.SetMetadata("rtsp.rtp_timestamp", static_cast<int64_t>(frame.rtp_timestamp));
    packet.SetMetadata("rtsp.sequence", static_cast<int64_t>(frame.last_sequence));
    packet.SetMetadata("rtsp.payload_type", static_cast<int64_t>(frame.payload_type));
    packet.SetMetadata("rtsp.reconnect_count", total_reconnects_);
    packet.SetMetadata("rtsp.marker", frame.marker);
    if (!session_id_.empty()) {
      packet.SetMetadata("rtsp.session_id", session_id_.c_str());
    }

    cc.Emit(0, std::move(packet));
    cc.CounterAdd("rtsp.frames", 1);
    cc.CounterAdd("rtsp.bytes", static_cast<int64_t>(frame.data.size()));
    ++frames_emitted_;

    if (max_frames_ > 0 && frames_emitted_ >= max_frames_) {
      CloseTransport(/*send_teardown=*/true);
      state_ = State::kDone;
      cc.SourceDone();
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status HandleDisconnect(lmflow::Context& cc, const std::string& reason) {
    CloseTransport(/*send_teardown=*/false);
    ready_frames_.clear();
    stream_buf_.Clear();
    assembler_.ResetSession();

    if (max_retries_ >= 0 && consecutive_retries_ >= max_retries_) {
      const std::string msg = "RtspSource: disconnected from " + sanitized_url_ +
                              " and exhausted max_retries (" +
                              std::to_string(max_retries_) + "): " + reason;
      return cc.Fail(msg.c_str());
    }

    ++consecutive_retries_;
    ++total_reconnects_;
    ts_tracker_.OnReconnect(SteadyNowUs());
    cc.CounterAdd("rtsp.reconnects", 1);
    const std::string warn = "RtspSource: " + reason + "; reconnecting (attempt " +
                             std::to_string(consecutive_retries_) + ") in " +
                             std::to_string(reconnect_delay_ms_) + " ms";
    cc.LogWarn(warn.c_str());
    state_ = State::kReconnectWait;
    return YieldWaiting(cc, static_cast<uint64_t>(reconnect_delay_ms_));
  }

  lmflow::Status YieldWaiting(lmflow::Context& cc, uint64_t delay_ms) {
    cc.SetNextTimestampBound(0, ts_tracker_.NextMinTs());
    cc.SourceYield(delay_ms);
    return lmflow::Status::Ok();
  }

  void CloseTransport(bool send_teardown) {
    if (send_teardown && tcp_sock_.Valid() && !session_id_.empty()) {
      ++cseq_;
      std::ostringstream oss;
      oss << "TEARDOWN " << sanitized_url_ << " RTSP/1.0\r\n"
          << "CSeq: " << cseq_ << "\r\n"
          << "User-Agent: " << user_agent_ << "\r\n";
      const std::string auth_hdr =
          auth_.BuildHeader("TEARDOWN", sanitized_url_, url_.username, url_.password);
      if (!auth_hdr.empty()) {
        oss << "Authorization: " << auth_hdr << "\r\n";
      }
      oss << "Session: " << session_id_ << "\r\n\r\n";
      const std::string req = oss.str();
      size_t sent = 0;
      std::string ignored;
      (void)SendSlice(tcp_sock_.Fd(), req.data(), req.size(), &sent, 25, &ignored);
    }
    tcp_sock_.Reset();
    udp_rtp_sock_.Reset();
    udp_rtcp_sock_.Reset();
    udp_rtp_port_ = 0;
    session_id_.clear();
  }

  RtspUrl url_;
  std::string sanitized_url_;
  std::string transport_ = "tcp";
  int64_t reconnect_delay_ms_ = 1000;
  int64_t max_retries_ = 3;
  int64_t io_timeout_ms_ = 5000;
  int64_t poll_interval_ms_ = 25;
  int64_t max_frames_ = 0;
  std::string media_type_ = "video";
  bool depacketize_ = true;
  MonotonicTimestampTracker::Mode ts_mode_ = MonotonicTimestampTracker::Mode::kRtp;
  std::string user_agent_ = "LMFlow-RtspSource/0.1";

  bool run_active_ = false;
  State state_ = State::kDone;
  HandshakeStep handshake_step_ = HandshakeStep::kOptions;
  RtspAuthState auth_;
  bool auth_retried_step_ = false;
  uint32_t cseq_ = 0;
  std::string session_id_;
  int64_t session_timeout_sec_ = 60;
  uint8_t rtp_interleaved_ch_ = 0;
  uint8_t rtcp_interleaved_ch_ = 1;
  uint16_t udp_rtp_port_ = 0;
  SdpTrack track_;

  SocketHandle tcp_sock_;
  SocketHandle udp_rtp_sock_;
  SocketHandle udp_rtcp_sock_;
  RtspStreamBuffer stream_buf_;
  std::string send_buf_;
  size_t send_offset_ = 0;
  RtpFrameAssembler assembler_;
  std::deque<AssembledFrame> ready_frames_;

  MonotonicTimestampTracker ts_tracker_;
  int64_t frames_emitted_ = 0;
  int64_t consecutive_retries_ = 0;
  int64_t total_reconnects_ = 0;
  bool received_frame_this_session_ = false;
  int64_t deadline_us_ = 0;
  int64_t last_keepalive_us_ = 0;
};

}  // namespace lmflow_rtsp
