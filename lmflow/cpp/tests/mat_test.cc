#include "lmflow/mat.hpp"

#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int g_tracked_destructions = 0;
struct TrackedPacketValue {
  ~TrackedPacketValue() { ++g_tracked_destructions; }
};

struct ReentrantToPacketState {
  lmflow::Mat *mat = nullptr;
  int release_calls = 0;
  int conversion_failures = 0;
  std::string error;
};

void release_reentrant_to_packet(void *user_data) {
  auto *state = static_cast<ReentrantToPacketState *>(user_data);
  ++state->release_calls;
  try {
    auto packet = state->mat->ToPacket();
    (void)packet;
  } catch (const std::runtime_error &error) {
    ++state->conversion_failures;
    state->error = error.what();
  }
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename F> void require_invalid(F &&fn, const char *message) {
  bool caught = false;
  try {
    fn();
  } catch (const std::runtime_error &) {
    caught = true;
  }
  require(caught, message);
}

} // namespace

int main() {
  try {
    lmflow_mat_free(nullptr);
    require(lmflow_mat_clone(nullptr) == nullptr,
            "null clone must fail safely");
    LMFlowPacket null_packet = lmflow_mat_to_packet(nullptr);
    require(null_packet.payload == nullptr && null_packet.owner == nullptr,
            "null mat conversion must return an empty packet");

    const int64_t bad_ndim[] = {2, 2, 2, 2};
    require(lmflow_mat_new(4, bad_ndim, LMFLOW_DTYPE_U8) == nullptr,
            "Mat must reject non-2D/HWC shapes");
    require(lmflow_mat_new(2, nullptr, LMFLOW_DTYPE_U8) == nullptr,
            "Mat must reject a null shape");
    const int64_t bad_dtype[] = {2, 2};
    require(lmflow_mat_new(2, bad_dtype, 99) == nullptr,
            "Mat must reject an unknown dtype");
    const int64_t overflow[] = {std::numeric_limits<int64_t>::max(), 2};
    require(lmflow_mat_new(2, overflow, LMFLOW_DTYPE_F64) == nullptr,
            "Mat must reject overflowing layouts");

    const int64_t shape[] = {2, 3, 2};
    auto mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_U8);
    require(mat.View().readonly(), "Mat::View must be read-only");
    require(mat.View().rows() == 2 && mat.View().cols() == 3 &&
                mat.View().channels() == 2,
            "Mat view dimensions are wrong");
    require(mat.View().is_contiguous(), "new Mat must be contiguous");

    // Valid exclusive-borrow sequence: finish every use of the mutable view
    // before cloning.  Cloning while `writable` is live would violate the
    // MutableMatView contract.
    {
      auto writable = mat.MutableView();
      require(!writable.readonly(), "mutable Mat view must be writable");
      auto *bytes = static_cast<unsigned char *>(writable.data());
      for (int i = 0; i < 12; ++i)
        bytes[i] = static_cast<unsigned char>(i + 1);
    }

    auto clone = mat.Clone();
    {
      auto writable = mat.MutableView();
      std::memset(writable.data(), 9, 12);
    }
    const auto *clone_bytes =
        static_cast<const unsigned char *>(clone.View().data());
    for (int i = 0; i < 12; ++i) {
      require(clone_bytes[i] == static_cast<unsigned char>(i + 1),
              "Mat clone must isolate later copy-on-write mutations");
    }

    auto packet = std::move(mat).ToPacket();
    require(packet.type_id() == LMFLOW_TYPE_BUFFER,
            "Mat conversion must preserve the BUFFER type id");
    packet.At(42);
    require(packet.SetMetadata("frame", int64_t{7}) == LMFLOW_OK,
            "packet metadata setup failed");

    auto roundtrip = lmflow::Mat::FromPacket(std::move(packet));
    auto restored = std::move(roundtrip).ToPacket();
    require(restored.Timestamp() == 42, "Mat roundtrip lost packet timestamp");
    int64_t frame = 0;
    require(restored.Metadata("frame", &frame) && frame == 7,
            "Mat roundtrip lost packet metadata");
    LMFlowBuffer restored_buffer{};
    require(restored.AsBuffer(&restored_buffer),
            "Mat packet lost its buffer view");
    require(restored_buffer.ndim == 3 && restored_buffer.shape[0] == 2 &&
                restored_buffer.shape[1] == 3 && restored_buffer.shape[2] == 2,
            "Mat roundtrip changed its shape");
    const auto *restored_bytes =
        static_cast<const unsigned char *>(restored_buffer.data);
    for (int i = 0; i < 12; ++i) {
      require(restored_bytes[i] == 9,
              "Mat packet roundtrip changed its contents");
    }

    require_invalid(
        [] {
          auto scalar = lmflow::Packet::FromI64(1);
          auto invalid = lmflow::Mat::FromPacket(std::move(scalar));
          (void)invalid;
        },
        "Mat must reject non-BUFFER packets");

    // A failed conversion consumes the local packet just like the engine-owned case.
    // Its foreign payload must be released exactly once rather than leaked.
    auto local = lmflow::Packet::Make<TrackedPacketValue>({});
    g_tracked_destructions = 0;
    require_invalid(
        [&] {
          auto invalid = lmflow::Mat::FromPacket(std::move(local));
          (void)invalid;
        },
        "Mat must reject local custom-type packets without leaking them");
    require(g_tracked_destructions == 1,
            "rejected local packet payload must be destroyed exactly once");

    LMFlowPacket rejected = lmflow_packet_from_i64(1, 0);
    void *rejected_owner = rejected.owner;
    require(rejected_owner != nullptr, "scalar packet must be engine-owned");
    require(lmflow_mat_from_packet(&rejected) == nullptr,
            "raw Mat conversion must reject non-BUFFER packets");
    require(rejected.owner == rejected_owner &&
                rejected.type_id == LMFLOW_TYPE_I64,
            "failed Mat conversion must preserve caller packet ownership");
    lmflow_packet_drop(&rejected);

    LMFlowMat *raw = lmflow_mat_new(3, shape, LMFLOW_DTYPE_U8);
    require(raw != nullptr, "raw Mat construction failed");
    LMFlowBuffer raw_view{};
    require(lmflow_mat_as_buffer(raw, &raw_view) == LMFLOW_OK,
            "raw Mat read view failed");
    require((raw_view.flags & LMFLOW_BUF_FLAG_READONLY) != 0,
            "raw Mat read view must be marked read-only");
    require(lmflow_mat_make_mutable_buffer(raw, &raw_view) == LMFLOW_OK,
            "raw Mat mutable view failed");
    require((raw_view.flags & LMFLOW_BUF_FLAG_READONLY) == 0,
            "raw Mat mutable view must not be marked read-only");
    require(lmflow_mat_as_buffer(raw, nullptr) == LMFLOW_ERR_INVALID_ARG,
            "null view output must be rejected");
    require(lmflow_mat_make_mutable_buffer(nullptr, &raw_view) ==
                LMFLOW_ERR_INVALID_ARG,
            "null mutable Mat must be rejected");
    lmflow_mat_free(raw);

    unsigned char adopted_bytes[12];
    for (int i = 0; i < 12; ++i)
      adopted_bytes[i] = static_cast<unsigned char>(i + 1);
    LMFlowBuffer adopted{};
    adopted.data = adopted_bytes;
    adopted.shape[0] = 2;
    adopted.shape[1] = 3;
    adopted.shape[2] = 2;
    adopted.strides[0] = 6;
    adopted.strides[1] = 2;
    adopted.strides[2] = 1;
    adopted.ndim = 3;
    adopted.dtype = LMFLOW_DTYPE_U8;
    adopted.flags = LMFLOW_BUF_FLAG_READONLY;
    adopted.device = LMFLOW_DEVICE_CPU;

    ReentrantToPacketState reentrant;
    auto adopted_packet = lmflow::Packet::AdoptBuffer(
        adopted, release_reentrant_to_packet, &reentrant);
    auto reentrant_mat = lmflow::Mat::FromPacket(std::move(adopted_packet));
    reentrant.mat = &reentrant_mat;
    {
      auto writable = reentrant_mat.MutableView();
      require(!writable.readonly(), "adopted Mat must detach on mutation");
      static_cast<unsigned char *>(writable.data())[0] = 77;
    }
    require(reentrant.release_calls == 1,
            "CoW must release the adopted buffer exactly once");
    require(reentrant.conversion_failures == 1,
            "reentrant ToPacket must fail while the Mat is mutating");
    require(reentrant.error.find("busy with a mutable operation") !=
                std::string::npos,
            "reentrant ToPacket must report the busy Mat");
    require(!reentrant_mat.empty(),
            "failed reentrant ToPacket must preserve Mat ownership");
    {
      auto view = reentrant_mat.View();
      require(view.data() != adopted_bytes,
              "Mat must own the detached buffer after CoW");
      require(static_cast<const unsigned char *>(view.data())[0] == 77,
              "Mat must remain usable after reentrant ToPacket fails");
    }
    LMFlowMat *reentrant_handle = reentrant_mat.release();
    require(reentrant_handle != nullptr,
            "Mat must retain a freeable handle after reentrant ToPacket fails");
    lmflow_mat_free(reentrant_handle);
    require(reentrant.release_calls == 1,
            "freeing the detached Mat must not release the old buffer again");

    std::cout << "mat_test passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "mat_test failed: " << error.what() << '\n';
    return 1;
  }
}
