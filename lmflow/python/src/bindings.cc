/*
 * bindings.cc —— lmflow 的 Python 扩展模块(pybind11)。
 *
 * 公开调用走 include/flow.h 这一层 C ABI,和 C++ 算子走同一条路 ——
 * 引擎对「算子是什么语言写的」一无所知。绑定另用两个仓内私有符号获取图身份与
 * 关闭状态;它们不进入稳定 flow.h / C ABI v6。
 *
 * 三件必须处理对的事:
 *
 *  1. **GIL**
 *     - 算子的 initialize/begin_run/process/end_run/shutdown 由引擎线程回调 → 进入 Python 前必须 acquire;
 *     - 宿主侧一切可能阻塞的接口(wait_done / poller.next / send / graph 析构)
 *       必须 release,否则引擎线程拿不到 GIL,直接死锁。
 *
 *  2. **异常不得穿越 FFI**
 *     Python 异常在蹦床里捕获并转成错误码 + lmflow_ctx_set_error,绝不让它逃出 extern "C"。
 *
 *  3. **解释器生命周期**
 *     图必须在解释器开始销毁之前停掉。Graph 提供上下文管理器与显式 close();
 *     析构里兜底,但不保证时机 —— 文档强调用 with。Python 内核注册支持完整
 *     解释器的顺序 reinitialize,但不支持子解释器或并发解释器。
 *
 * 数据类型:遵循「Python 算子只收发内建类型」(见 flow.h 的说明)。
 * 大块数值数据走 LMFlowBuffer,与 numpy 零拷贝互通。
 */
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>

#include "lmflow/flow.h"
#include "dlpack_interop.h"
#include "kernel_plugin.h"
#include "python_callback.h"

// In-repository binding interface. These symbols are intentionally absent from the
// stable public flow.h / C ABI v6; only this bundled adapter may call them.
extern "C" LMFlowStatus lmflow_internal_graph_close(LMFlowGraph* graph);
extern "C" int lmflow_internal_is_graph_callback(LMFlowGraph* graph);

namespace py = pybind11;

// ---------------------------------------------------------------- 工具

namespace {

[[noreturn]] void throw_timeout_error(const std::string& msg) {
  PyErr_SetString(PyExc_TimeoutError, msg.c_str());
  throw py::error_already_set();
}

int64_t timeout_milliseconds(double timeout) {
  const double milliseconds = timeout * 1000.0;
  // INT64_MAX rounds to 2^63 as a double, so the upper bound must be exclusive.
  if (!std::isfinite(timeout) || timeout < 0.0 || !std::isfinite(milliseconds) ||
      milliseconds >= -static_cast<double>(std::numeric_limits<int64_t>::min())) {
    throw py::value_error(
        "timeout must be finite, non-negative, and representable in milliseconds");
  }
  return static_cast<int64_t>(milliseconds);
}

/// LMFLOW_ERR_KERNEL 的载体,由模块初始化处注册成 `lmflow.KernelError`。
///
/// 派生自 `std::runtime_error` 是刻意的:Python 侧 KernelError 派生自 RuntimeError,
/// 于是既能 `except lmflow.KernelError` 精确接,也不破坏原先 `except RuntimeError` 的代码。
class KernelFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// 把 C ABI 的失败转成 Python 异常,并带上引擎给的可读原因。
void check(LMFlowStatus st, const char* what) {
  if (st == LMFLOW_OK) return;
  const char* detail = lmflow_last_error();
  std::string msg = std::string(what) + " failed (code=" + std::to_string(st) + ")";
  if (detail && *detail) msg += ": " + std::string(detail);
  switch (st) {
    case LMFLOW_ERR_TIMEOUT:
      throw_timeout_error(msg);
    case LMFLOW_ERR_KERNEL:
      throw KernelFailure(msg);
    case LMFLOW_ERR_INVALID_ARG:
    case LMFLOW_ERR_UNSUPPORTED:
      throw py::value_error(msg);
    case LMFLOW_ERR_NOT_FOUND:
      throw py::key_error(msg);
    default:
      throw std::runtime_error(msg);
  }
}

int dtype_from_numpy(const py::dtype& dt) {
  if (dt.is(py::dtype::of<uint8_t>())) return LMFLOW_DTYPE_U8;
  if (dt.is(py::dtype::of<int8_t>())) return LMFLOW_DTYPE_I8;
  if (dt.is(py::dtype::of<uint16_t>())) return LMFLOW_DTYPE_U16;
  if (dt.is(py::dtype::of<int16_t>())) return LMFLOW_DTYPE_I16;
  if (dt.is(py::dtype::of<int32_t>())) return LMFLOW_DTYPE_I32;
  if (dt.is(py::dtype::of<int64_t>())) return LMFLOW_DTYPE_I64;
  if (dt.is(py::dtype::of<float>())) return LMFLOW_DTYPE_F32;
  if (dt.is(py::dtype::of<double>())) return LMFLOW_DTYPE_F64;
  // float16:C++ 无标准 half 类型,按 numpy 的 kind('f')+itemsize(2) 辨认。
  // 放在 F32/F64 之后,不会误伤它们。fp16 是模型推理的主力类型,必须支持。
  if (dt.kind() == 'f' && dt.itemsize() == 2) {
    if (!dt.attr("isnative").cast<bool>()) {
      throw py::value_error("non-native byte order is not supported for float16 buffers");
    }
    return LMFLOW_DTYPE_F16;
  }
  throw py::value_error(
      "unsupported numpy dtype; supported: "
      "uint8/int8/uint16/int16/int32/int64/float16/float32/float64");
}

py::dtype numpy_from_dtype(int dt) {
  switch (dt) {
    case LMFLOW_DTYPE_U8: return py::dtype::of<uint8_t>();
    case LMFLOW_DTYPE_I8: return py::dtype::of<int8_t>();
    case LMFLOW_DTYPE_U16: return py::dtype::of<uint16_t>();
    case LMFLOW_DTYPE_I16: return py::dtype::of<int16_t>();
    case LMFLOW_DTYPE_I32: return py::dtype::of<int32_t>();
    case LMFLOW_DTYPE_I64: return py::dtype::of<int64_t>();
    case LMFLOW_DTYPE_F16: return py::dtype("float16");
    case LMFLOW_DTYPE_F32: return py::dtype::of<float>();
    case LMFLOW_DTYPE_F64: return py::dtype::of<double>();
    default: throw py::value_error("unknown LMFLOW_DTYPE");
  }
}

/// 把 LMFlowBuffer 包成 numpy 视图(**零拷贝**)。
/// Pin the current payload independently of the mutable Python Packet wrapper.
py::array wrap_buffer(const LMFlowBuffer& b, const LMFlowPacket& packet, bool writable) {
  auto release = [](LMFlowPacket* packet) {
    lmflow_packet_drop(packet);
    delete packet;
  };
  std::unique_ptr<LMFlowPacket, decltype(release)> retained(
      new LMFlowPacket(lmflow_packet_clone(&packet)), release);
  if (!retained->owner) {
    throw std::runtime_error(std::string("buffer view failed: ") + lmflow_last_error());
  }
  py::capsule owner(retained.get(), [](void* ptr) {
    auto* packet = static_cast<LMFlowPacket*>(ptr);
    lmflow_packet_drop(packet);
    delete packet;
  });
  retained.release();
  std::vector<py::ssize_t> shape(b.shape, b.shape + b.ndim);
  std::vector<py::ssize_t> strides(b.strides, b.strides + b.ndim);
  auto dt = numpy_from_dtype(b.dtype);
  py::array arr(dt, shape, strides, b.data, owner);
  if (!writable) {
    // 用 numpy 自己的公开 API 清掉 writeable —— 比直接改 flags 位稳,
    // 也比依赖 pybind11 的 const 重载可靠(该重载并不清这个标志)。
    arr.attr("setflags")(py::arg("write") = false);
  }
  return arr;
}

struct NumpyBufferOwner {
  py::array array;
  bool restore_writable;
  size_t references = 1;
};

// Accessed only while holding the GIL. Each adopted payload holds one reference;
// clones of that payload are counted by the engine instead.
std::unordered_map<PyObject*, NumpyBufferOwner*>& numpy_buffer_owners() {
  static std::unordered_map<PyObject*, NumpyBufferOwner*> owners;
  return owners;
}

void release_numpy_buffer(void* user_data) noexcept {
  auto* raw_owner = static_cast<NumpyBufferOwner*>(user_data);
  if (!raw_owner) return;
  lmflow_python::callback::run_void_manual(
      "numpy.release", "lmflow: numpy buffer release callback raised an exception",
      [&] {
        if (--raw_owner->references != 0) return;
        // Own the final release before doing anything that can fail. Both the registry entry and
        // the Python array reference must be gone even when a non-standard exception is thrown.
        std::unique_ptr<NumpyBufferOwner> owner(raw_owner);
        numpy_buffer_owners().erase(owner->array.ptr());
        if (owner->restore_writable) {
          try {
            lmflow_python::callback::invoke(owner->array.attr("setflags"),
                                                    py::arg("write") = true);
          } catch (py::error_already_set& error) {
            lmflow_python::callback::detail::discard_python_callback_exception(
                error, "lmflow: failed to restore adopted numpy array writability");
          }
        }
        lmflow_python::callback::detail::inject_callback_fault("numpy.release");
      });
}

}  // namespace

// 类名刻意不用 `Py*` 前缀:那是 CPython 的命名空间(例如 CPython 自己就有
// `PyContext`),占用它会撞名。绑定包装类型也不能放进公开 `lmflow` 命名空间,
// 否则与 flow.hpp 的 Packet / Context / Contract 在 LTO 下构成 ODR 冲突。
namespace lmflow_python {

// ---------------------------------------------------------------- Packet

/// Python packet wrappers distinguish borrowed, owned, and transferred references.
class Packet {
  enum class Ownership { Borrowed, Owned, BorrowedRetained, Transferred };

 public:
  Packet() { raw_ = LMFlowPacket{nullptr, 0, LMFLOW_TS_UNSET, nullptr, nullptr}; }
  explicit Packet(LMFlowPacket raw, bool owned)
      : raw_(raw), ownership_(owned ? Ownership::Owned : Ownership::Borrowed) {}

  Packet(const Packet&) = delete;
  Packet& operator=(const Packet&) = delete;

  ~Packet() { release(); }

  void release() {
    writable_views_.clear();
    if (ownership_ == Ownership::Owned || ownership_ == Ownership::BorrowedRetained) {
      lmflow_packet_drop(&raw_);
    }
    raw_ = LMFlowPacket{nullptr, 0, LMFLOW_TS_UNSET, nullptr, nullptr};
    ownership_ = Ownership::Transferred;
  }

  /// Retain an engine-owned reference for a packet exposed to Python. This keeps
  /// callback-borrowed input/side/observer packets valid after the callback returns.
  static Packet* clone_borrowed(LMFlowPacket raw) {
    if (!raw.owner) return new Packet(raw, /*owned=*/false);
    LMFlowPacket retained = lmflow_packet_clone(&raw);
    if (!retained.owner) {
      throw std::runtime_error(std::string("Packet clone failed: ") + lmflow_last_error());
    }
    auto* packet = new Packet(retained, /*owned=*/true);
    packet->ownership_ = Ownership::BorrowedRetained;
    return packet;
  }

  /// Move owned packets once; borrow-based forwarding needs a separate engine reference.
  LMFlowPacket surrender() {
    if (ownership_ == Ownership::Transferred) {
      throw py::value_error("Packet ownership has already been transferred");
    }
    if (ownership_ == Ownership::Borrowed || ownership_ == Ownership::BorrowedRetained) {
      if (!raw_.owner) return raw_;  // An empty borrowed packet owns no reference.
      LMFlowPacket retained = lmflow_packet_clone(&raw_);
      if (!retained.owner) {
        throw std::runtime_error(std::string("Packet clone failed: ") + lmflow_last_error());
      }
      return retained;
    }
    revoke_writable_views();
    LMFlowPacket transferred = raw_;
    raw_ = LMFlowPacket{nullptr, 0, LMFLOW_TS_UNSET, nullptr, nullptr};
    ownership_ = Ownership::Transferred;
    return transferred;
  }

  const LMFlowPacket& raw() const { return raw_; }
  LMFlowPacket* raw_mut() { return &raw_; }

  int64_t timestamp() const { return raw_.timestamp; }
  void set_timestamp(int64_t ts) { raw_.timestamp = ts; }
  bool is_empty() const { return raw_.payload == nullptr; }
  uint64_t type_id() const { return raw_.type_id; }

  std::string type_name() const { return lmflow_type_name(raw_.type_id); }

  std::string repr() const {
    const char* s = lmflow_packet_debug_string(&raw_);
    return s ? std::string(s) : std::string("Packet{?}");
  }

  // ---- 内建类型读取 ----
  std::optional<int64_t> as_int() const {
    int64_t v = 0;
    return lmflow_packet_as_i64(&raw_, &v) ? std::optional<int64_t>(v) : std::nullopt;
  }
  std::optional<double> as_float() const {
    double v = 0;
    return lmflow_packet_as_f64(&raw_, &v) ? std::optional<double>(v) : std::nullopt;
  }
  std::optional<bool> as_bool() const {
    bool v = false;
    return lmflow_packet_as_bool(&raw_, &v) ? std::optional<bool>(v) : std::nullopt;
  }
  std::optional<std::string> as_str() const {
    const char* s = nullptr;
    return lmflow_packet_as_str(&raw_, &s) ? std::optional<std::string>(s) : std::nullopt;
  }
  std::optional<py::bytes> as_bytes() const {
    const void* d = nullptr;
    size_t n = 0;
    if (!lmflow_packet_as_bytes(&raw_, &d, &n)) return std::nullopt;
    return py::bytes(static_cast<const char*>(d), n);
  }

  void set_metadata(const std::string& key, const py::object& value) {
    require_owned();
    LMFlowStatus status = LMFLOW_ERR_INVALID_ARG;
    if (py::isinstance<py::bool_>(value)) {
      status = lmflow_packet_set_metadata_bool(&raw_, key.c_str(), value.cast<bool>());
    } else if (py::isinstance<py::int_>(value)) {
      status = lmflow_packet_set_metadata_i64(&raw_, key.c_str(), value.cast<int64_t>());
    } else if (py::isinstance<py::float_>(value)) {
      status = lmflow_packet_set_metadata_f64(&raw_, key.c_str(), value.cast<double>());
    } else if (py::isinstance<py::str>(value)) {
      std::string text = value.cast<std::string>();
      status = lmflow_packet_set_metadata_str(&raw_, key.c_str(), text.c_str());
    } else {
      throw py::type_error("metadata value must be bool, int, float, or str");
    }
    if (status != LMFLOW_OK) throw std::runtime_error(lmflow_last_error());
  }

  py::object metadata(const std::string& key) const {
    bool boolean = false;
    if (lmflow_packet_metadata_bool(&raw_, key.c_str(), &boolean)) return py::bool_(boolean);
    int64_t integer = 0;
    if (lmflow_packet_metadata_i64(&raw_, key.c_str(), &integer)) return py::int_(integer);
    double floating = 0;
    if (lmflow_packet_metadata_f64(&raw_, key.c_str(), &floating)) return py::float_(floating);
    const char* text = nullptr;
    if (lmflow_packet_metadata_str(&raw_, key.c_str(), &text)) return py::str(text);
    return py::none();
  }

  bool has_metadata(const std::string& key) const {
    return lmflow_packet_has_metadata(&raw_, key.c_str());
  }

  bool remove_metadata(const std::string& key) {
    require_owned();
    return lmflow_packet_remove_metadata(&raw_, key.c_str());
  }

  std::vector<std::string> metadata_keys() const {
    std::vector<std::string> keys;
    const size_t count = lmflow_packet_metadata_count(&raw_);
    keys.reserve(count);
    for (size_t index = 0; index < count; ++index) {
      const char* key = lmflow_packet_metadata_key_at(&raw_, index);
      if (key) keys.emplace_back(key);
    }
    return keys;
  }

  /// Read-only zero-copy view retaining its own reference to the current payload.
  py::array as_numpy(const py::object&) {
    LMFlowBuffer b{};
    if (!lmflow_packet_as_buffer(&raw_, &b)) {
      throw py::value_error("this packet is not an LMFlowBuffer (construct it with new_buffer or from_numpy)");
    }
    revoke_writable_views();
    return wrap_buffer(b, raw_, /*writable=*/false);
  }

  /// Create and track a writable numpy view for an owned buffer packet.
  py::array wrap_writable_view(const LMFlowBuffer& b) {
    require_owned();
    py::array view = wrap_buffer(b, raw_, /*writable=*/true);
    writable_views_.push_back(view);
    return view;
  }

  /// 可写 numpy 视图(写时复制)。独占则零拷贝;被共享才复制。
  /// 前置条件:本包为调用方所拥有 —— 典型来自 `Context.take_input`。
  py::array make_mutable(const py::object&) {
    require_owned();
    prune_unreferenced_writable_views();
    const void* previous_owner = raw_.owner;
    LMFlowBuffer b{};
    check(lmflow_packet_make_mutable_buffer(&raw_, &b), "make_mutable");
    if (raw_.owner != previous_owner) {
      // Copy-on-write replaced this packet's payload; prior views remain valid for the
      // detached buffer and no longer alias this packet.
      writable_views_.clear();
    } else {
      revoke_writable_views();
    }
    return wrap_writable_view(b);
  }

  // ---- 内建类型构造 ----
  static Packet* from_int(int64_t v, int64_t ts) {
    return new Packet(lmflow_packet_from_i64(v, ts), true);
  }
  static Packet* from_float(double v, int64_t ts) {
    return new Packet(lmflow_packet_from_f64(v, ts), true);
  }
  static Packet* from_bool(bool v, int64_t ts) {
    return new Packet(lmflow_packet_from_bool(v, ts), true);
  }
  static Packet* from_str(const std::string& v, int64_t ts) {
    return new Packet(lmflow_packet_from_str(v.c_str(), ts), true);
  }
  static Packet* from_bytes(const py::bytes& v, int64_t ts) {
    py::buffer_info info(py::buffer(v).request());
    return new Packet(lmflow_packet_from_bytes(info.ptr, static_cast<size_t>(info.size), ts), true);
  }

  /// 接管 numpy 数组。对齐时零拷贝,否则先复制到对齐的引擎缓冲。
  /// 零拷贝 Packet 存活期间将传入数组标记为只读;最后一个 Packet 引用释放时在 GIL 下
  /// 恢复原 writeable 标志并归还 Python 引用。
  static Packet* from_numpy(const py::array& a, int64_t ts) {
    py::array arr = py::array::ensure(a);
    if (!arr) throw py::value_error("not a valid numpy array");
    if (arr.ndim() < 1 || arr.ndim() > LMFLOW_MAX_DIMS) {
      throw py::value_error("ndim must be in 1..=8");
    }
    LMFlowBuffer b{};
    b.data = const_cast<void*>(arr.data());
    b.ndim = static_cast<int32_t>(arr.ndim());
    b.dtype = dtype_from_numpy(arr.dtype());
    b.flags = LMFLOW_BUF_FLAG_READONLY;
    for (py::ssize_t i = 0; i < arr.ndim(); ++i) {
      b.shape[i] = arr.shape(i);
      b.strides[i] = arr.strides(i);
    }

    // adopt 是零拷贝契约,要求基址和有效步长都满足 dtype 自然对齐。numpy 的
    // 字节切片/任意 strides 视图很容易破坏这一点;这类视图走 from_buffer 的
    // 逐字节安全拷贝,避免把未对齐指针交给会做 typed load/store 的 C++ 算子。
    const size_t alignment = lmflow_dtype_align(b.dtype);
    if (alignment == 0) throw py::value_error("unsupported buffer dtype alignment");
    bool aligned = true;
    if (arr.size() > 0) {
      aligned = reinterpret_cast<std::uintptr_t>(b.data) % alignment == 0;
      for (py::ssize_t i = 0; aligned && i < arr.ndim(); ++i) {
        if (b.shape[i] > 1 && b.strides[i] % static_cast<int64_t>(alignment) != 0) {
          aligned = false;
        }
      }
    }
    if (arr.size() > 0 && !aligned) {
      LMFlowPacket copied = lmflow_packet_from_buffer(&b, ts);
      if (!copied.payload) {
        throw std::runtime_error("from_numpy failed: " + std::string(lmflow_last_error()));
      }
      return new Packet(copied, true);
    }

    auto& owners = numpy_buffer_owners();
    auto existing = owners.find(arr.ptr());
    NumpyBufferOwner* owner;
    if (existing != owners.end()) {
      owner = existing->second;
      ++owner->references;
    } else {
      auto fresh = std::make_unique<NumpyBufferOwner>(
          NumpyBufferOwner{arr, static_cast<bool>(arr.writeable())});
      owners.emplace(arr.ptr(), fresh.get());
      try {
        if (fresh->restore_writable) {
          arr.attr("setflags")(py::arg("write") = false);
        }
      } catch (...) {
        owners.erase(arr.ptr());
        throw;
      }
      owner = fresh.release();
    }
    LMFlowPacket raw =
        lmflow_packet_adopt_buffer(&b, ts, &release_numpy_buffer, owner);
    if (!raw.payload) {
      const std::string error = lmflow_last_error();
      release_numpy_buffer(owner);
      throw std::runtime_error("from_numpy failed: " + error);
    }
    return new Packet(raw, true);
  }

  bool is_gpu_buffer() const { return lmflow_python::is_gpu_buffer_packet(raw_); }

  py::object gpu_buffer_info() const { return lmflow_python::gpu_buffer_info_dict(raw_); }

  py::tuple dlpack_device() const { return lmflow_python::packet_dlpack_device(raw_); }

  py::capsule dlpack(const py::object& stream, const py::object& max_version,
                     const py::object& dl_device, const py::object& copy) {
    revoke_writable_views();
    return lmflow_python::packet_to_dlpack(raw_, stream, max_version, dl_device, copy);
  }

  static Packet* from_dlpack(const py::object& obj, int64_t ts = LMFLOW_TS_UNSET) {
    return new Packet(lmflow_python::packet_from_dlpack(obj, ts), true);
  }

  static Packet* from_dlpack_gpu(const py::object& obj, int64_t ts = LMFLOW_TS_UNSET) {
    return new Packet(lmflow_python::gpu_buffer_packet_from_dlpack(obj, ts), true);
  }

 private:
  void require_owned() const {
    if (ownership_ == Ownership::Transferred) {
      throw py::value_error("Packet ownership has already been transferred");
    }
    if (ownership_ != Ownership::Owned) {
      throw py::value_error("mutation requires an owned Packet; use Context.take_input first");
    }
  }

  void prune_unreferenced_writable_views() {
    writable_views_.erase(
        std::remove_if(writable_views_.begin(), writable_views_.end(),
                       [](const py::array& view) {
                         return Py_REFCNT(view.ptr()) == 1;
                       }),
        writable_views_.end());
  }

  void revoke_writable_views() {
    for (auto& view : writable_views_) {
      view.attr("setflags")(py::arg("write") = false);
    }
    writable_views_.clear();
  }

  LMFlowPacket raw_{};
  Ownership ownership_ = Ownership::Owned;
  std::vector<py::array> writable_views_;
};

/// 把 Python 值转成包:既接受 Packet,也接受裸的 int/float/bool/str/bytes/ndarray。
static LMFlowPacket to_flow_packet(const py::object& o, int64_t ts) {
  if (py::isinstance<Packet>(o)) {
    auto* p = o.cast<Packet*>();
    LMFlowPacket packet = p->surrender();
    if (ts != LMFLOW_TS_UNSET) packet.timestamp = ts;
    return packet;
  }
  if (py::isinstance<py::array>(o)) {
    std::unique_ptr<Packet> p(Packet::from_numpy(o.cast<py::array>(), ts));
    return p->surrender();
  }
  if (py::isinstance<py::bool_>(o)) return lmflow_packet_from_bool(o.cast<bool>(), ts);
  if (py::isinstance<py::int_>(o)) return lmflow_packet_from_i64(o.cast<int64_t>(), ts);
  if (py::isinstance<py::float_>(o)) return lmflow_packet_from_f64(o.cast<double>(), ts);
  if (py::isinstance<py::bytes>(o)) {
    std::unique_ptr<Packet> p(Packet::from_bytes(o.cast<py::bytes>(), ts));
    return p->surrender();
  }
  if (py::isinstance<py::str>(o)) {
    return lmflow_packet_from_str(o.cast<std::string>().c_str(), ts);
  }
  if (py::hasattr(o, "__dlpack__")) {
    return lmflow_python::packet_from_dlpack(o, ts);
  }
  throw py::type_error(
      "can only send a Packet, DLPack tensor, or built-in type (int/float/bool/str/bytes/ndarray). "
      "Python kernels cannot put arbitrary Python objects into the dataflow; "
      "for structured data use an N×K ndarray or a JSON string");
}

// ---------------------------------------------------------------- Contract

struct CallbackLifetime {
  std::atomic<bool> active{true};
};

class Contract {
 public:
  explicit Contract(LMFlowContract* c, std::shared_ptr<CallbackLifetime> lifetime)
      : c_{c, std::move(lifetime)} {}
  size_t num_inputs() const { return lmflow_contract_num_inputs(c_); }
  size_t num_outputs() const { return lmflow_contract_num_outputs(c_); }
  size_t input_id(const std::string& tag, size_t i) const {
    return lmflow_contract_input_id(c_, tag.c_str(), i);
  }
  size_t output_id(const std::string& tag, size_t i) const {
    return lmflow_contract_output_id(c_, tag.c_str(), i);
  }
  std::string input_name(size_t i) const { return lmflow_contract_input_name(c_, i); }
  std::string output_name(size_t i) const { return lmflow_contract_output_name(c_, i); }
  void input_set_any(size_t i) { lmflow_contract_input_set_any(c_, i); }
  void output_set_any(size_t i) { lmflow_contract_output_set_any(c_, i); }
  void input_set_type(size_t i, uint64_t t) { lmflow_contract_input_set_type(c_, i, t); }
  void output_set_type(size_t i, uint64_t t) { lmflow_contract_output_set_type(c_, i, t); }
  void require_side_packet(const std::string& n) {
    lmflow_contract_require_side_packet(c_, n.c_str());
  }

 private:
  struct GuardedPointer {
    LMFlowContract* pointer;
    std::shared_ptr<CallbackLifetime> lifetime;

    operator LMFlowContract*() const {
      if (!lifetime || !lifetime->active.load(std::memory_order_acquire)) {
        throw py::value_error("Contract is only valid during get_contract");
      }
      return pointer;
    }
  };

  GuardedPointer c_;
};

// ---------------------------------------------------------------- Context

class Context {
 public:
  explicit Context(LMFlowContext* c, std::shared_ptr<CallbackLifetime> lifetime)
      : c_{c, std::move(lifetime)} {}

  size_t num_inputs() const { return lmflow_ctx_num_inputs(c_); }
  size_t num_outputs() const { return lmflow_ctx_num_outputs(c_); }
  size_t input_id(const std::string& tag, size_t i) const {
    return lmflow_ctx_input_id(c_, tag.c_str(), i);
  }
  size_t output_id(const std::string& tag, size_t i) const {
    return lmflow_ctx_output_id(c_, tag.c_str(), i);
  }
  size_t input_index(const std::string& n) const { return lmflow_ctx_input_index(c_, n.c_str()); }
  std::string input_name(size_t i) const { return lmflow_ctx_input_name(c_, i); }
  std::string output_name(size_t i) const { return lmflow_ctx_output_name(c_, i); }

  std::string node_name() const { return lmflow_ctx_node_name(c_); }
  std::string kernel_name() const { return lmflow_ctx_kernel_name(c_); }
  int termination_kind() const { return static_cast<int>(lmflow_ctx_termination_kind(c_)); }

  bool input_is_empty(size_t i) const { return lmflow_ctx_input_is_empty(c_, i); }
  bool input_is_done(size_t i) const { return lmflow_ctx_input_is_done(c_, i); }
  int64_t input_timestamp() const { return lmflow_ctx_input_timestamp(c_); }

  /// 返回保留引用的输入包;回调返回后仍可安全读取。
  Packet* input(size_t i) const { return Packet::clone_borrowed(lmflow_ctx_input(c_, i)); }

  /// 本次某输入口的包数(单包策略恒 0/1;`batch` 策略为该批大小)。
  size_t input_count(size_t i) const { return lmflow_ctx_input_count(c_, i); }
  /// 返回保留引用的第 k 个输入包(`batch` 策略下配合 input_count 遍历一批)。
  Packet* input_at(size_t i, size_t k) const {
    return Packet::clone_borrowed(lmflow_ctx_input_at(c_, i, k));
  }

  /// 取走第 0 项(所有权移交)。`batch` 策略下其他项须用 take_input_at。
  Packet* take_input(size_t i) { return new Packet(lmflow_ctx_take_input(c_, i), true); }
  /// 取走第 k 项(所有权移交);剩余项保持原相对顺序。
  Packet* take_input_at(size_t i, size_t k) {
    return new Packet(lmflow_ctx_take_input_at(c_, i, k), true);
  }

  void emit(size_t out, const py::object& value, std::optional<int64_t> ts) {
    // Validate callback lifetime before converting value: C++ argument evaluation
    // order is unspecified, and throwing after to_flow_packet would leak the packet
    // or leave an adopted ndarray permanently read-only.
    LMFlowContext* ctx = c_;
    lmflow_ctx_emit(ctx, out, to_flow_packet(value, ts.value_or(LMFLOW_TS_UNSET)));
  }
  /// `batch` 策略下只转发第 0 项;其他项须用 forward_at。
  void forward(size_t in, size_t out) { lmflow_ctx_forward(c_, in, out); }
  void forward_at(size_t in, size_t k, size_t out) { lmflow_ctx_forward_at(c_, in, k, out); }
  void set_next_timestamp_bound(size_t out, int64_t b) {
    lmflow_ctx_set_next_ts_bound(c_, out, b);
  }

  /// 让**引擎**分配缓冲,返回 (packet, 可写 numpy 视图)。
  /// 推荐的产出路径:直接把结果写进引擎内存,不产生中间帧。
  py::tuple new_buffer(const std::vector<int64_t>& shape, const py::object& dtype);

  // ---- 参数 ----
  bool has_option(const std::string& k) const { return lmflow_ctx_has_option(c_, k.c_str()); }
  int64_t option_int(const std::string& k, int64_t d) const {
    return lmflow_ctx_option_i64(c_, k.c_str(), d);
  }
  double option_float(const std::string& k, double d) const {
    return lmflow_ctx_option_f64(c_, k.c_str(), d);
  }
  bool option_bool(const std::string& k, bool d) const {
    return lmflow_ctx_option_bool(c_, k.c_str(), d);
  }
  std::string option_str(const std::string& k, const std::string& d) const {
    const char* v = lmflow_ctx_option_str(c_, k.c_str(), d.c_str());
    return v ? v : d;
  }
  std::string options_json() const {
    const char* s = lmflow_ctx_options_json(c_);
    return s ? s : "{}";
  }
  uint64_t options_version() const {
    return lmflow_ctx_options_version(c_);
  }
  /// 必需参数:缺失或类型不符直接抛异常 —— 让配置错误当场暴露,而不是静默用默认值。
  int64_t require_option_int(const std::string& k) const {
    int64_t v = 0;
    check(lmflow_ctx_require_option_i64(c_, k.c_str(), &v), "require_option_int");
    return v;
  }
  double require_option_float(const std::string& k) const {
    double v = 0;
    check(lmflow_ctx_require_option_f64(c_, k.c_str(), &v), "require_option_float");
    return v;
  }
  std::string require_option_str(const std::string& k) const {
    const char* v = nullptr;
    check(lmflow_ctx_require_option_str(c_, k.c_str(), &v), "require_option_str");
    return v ? v : "";
  }
  std::vector<int64_t> option_int_array(const std::string& k) const {
    size_t n = lmflow_ctx_option_count(c_, k.c_str());
    std::vector<int64_t> out(n);
    if (n) lmflow_ctx_option_i64_array(c_, k.c_str(), out.data(), n);
    return out;
  }
  std::vector<double> option_float_array(const std::string& k) const {
    size_t n = lmflow_ctx_option_count(c_, k.c_str());
    std::vector<double> out(n);
    if (n) lmflow_ctx_option_f64_array(c_, k.c_str(), out.data(), n);
    return out;
  }

  // ---- side packet / 日志 / 计数器 ----
  bool has_side_packet(const std::string& n) const {
    return lmflow_ctx_has_side_packet(c_, n.c_str());
  }
  Packet* side_packet(const std::string& n) const {
    return Packet::clone_borrowed(lmflow_ctx_side_packet(c_, n.c_str()));
  }
  void log(int level, const std::string& msg) const {
    lmflow_ctx_log(c_, static_cast<LMFlowLogLevel>(level), msg.c_str());
  }
  void set_error(const std::string& msg) const { lmflow_ctx_set_error(c_, msg.c_str()); }
  void source_done() const { lmflow_ctx_source_done(c_); }
  void source_yield(double delay_seconds) const {
    const double milliseconds = delay_seconds * 1000.0;
    // UINT64_MAX rounds up to 2^64 as a double. Validate the converted value,
    // not seconds, and keep 2^64 itself out of the uint64_t conversion range.
    constexpr double kUInt64Limit = 0x1p64;
    if (!std::isfinite(delay_seconds) || delay_seconds < 0.0 ||
        !std::isfinite(milliseconds) || milliseconds >= kUInt64Limit) {
      throw py::value_error("delay_seconds must be finite, non-negative, and representable");
    }
    lmflow_ctx_source_yield(c_, static_cast<uint64_t>(milliseconds));
  }
  void continue_streaming() const { lmflow_ctx_request_continue(c_); }
  uint64_t continuation_step() const { return lmflow_ctx_continuation_step(c_); }
  void counter_add(const std::string& n, int64_t d) const {
    lmflow_ctx_counter_add(c_, n.c_str(), d);
  }

 private:
  // Every C ABI call goes through this conversion, so all Context methods reject
  // expired callback contexts before touching the native pointer.
  struct GuardedPointer {
    LMFlowContext* pointer;
    std::shared_ptr<CallbackLifetime> lifetime;

    operator LMFlowContext*() const {
      if (!lifetime || !lifetime->active.load(std::memory_order_acquire)) {
        throw py::value_error("Context is only valid during its kernel callback");
      }
      return pointer;
    }
  };

  GuardedPointer c_;
};

// ---------------------------------------------------------------- Python 算子蹦床

namespace {

struct PyKernelReg {
  py::object cls;
  std::string name;
  int64_t interpreter_id;
  uint64_t generation;
};

// The native registry is process-lifetime, so it must never retain a pointer to a
// short-lived PyKernelReg directly. A stable slot is registered once; the current
// interpreter's record can then be replaced after sequential reinitialization.
struct PyKernelSlot {
  std::atomic<PyKernelReg*> current{nullptr};
};

struct PyKernelRegistry {
  std::mutex mutex;
  std::unordered_map<std::string, std::unique_ptr<PyKernelSlot>> slots;
  int64_t owner_interpreter = 0;
  bool has_owner = false;
  uint64_t owner_generation = 0;
};

PyKernelRegistry& py_registry() {
  static PyKernelRegistry registry;
  return registry;
}

// CPython may reuse an interpreter ID after finalization. The Python atexit hook
// runs before module teardown and advances a process generation without touching
// any old py::object; those records remain intentionally leaked.
std::atomic<uint64_t> interpreter_generation{0};

void cleanup_python_registry() {
  interpreter_generation.fetch_add(1, std::memory_order_acq_rel);
  auto& registry = py_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (auto& entry : registry.slots) {
    entry.second->current.store(nullptr, std::memory_order_release);
  }
  registry.has_owner = false;
}

int64_t current_python_interpreter_id() {
  PyThreadState* state = PyThreadState_Get();
  if (!state || !state->interp) {
    throw std::runtime_error("Python interpreter state is unavailable");
  }
  return PyInterpreterState_GetID(state->interp);
}

void prepare_python_registry_locked(PyKernelRegistry& registry) {
  const int64_t current = current_python_interpreter_id();
  const uint64_t generation =
      interpreter_generation.load(std::memory_order_acquire);
  if (!registry.has_owner) {
    registry.has_owner = true;
    registry.owner_interpreter = current;
    registry.owner_generation = generation;
    return;
  }
  if (registry.owner_interpreter == current &&
      registry.owner_generation == generation) {
    return;
  }
  if (registry.owner_generation == generation) {
    throw std::runtime_error(
        "LMFlow Python kernels support one interpreter per process generation; "
        "finalize and reinitialize Python before using another interpreter");
  }
  registry.owner_interpreter = current;
  registry.owner_generation = generation;
  for (auto& entry : registry.slots) {
    entry.second->current.store(nullptr, std::memory_order_release);
  }
}

PyKernelReg* current_python_registration(void* factory) {
  auto* slot = static_cast<PyKernelSlot*>(factory);
  if (!slot) return nullptr;
  auto* reg = slot->current.load(std::memory_order_acquire);
  if (!reg || reg->interpreter_id != current_python_interpreter_id() ||
      reg->generation !=
          interpreter_generation.load(std::memory_order_acquire)) {
    return nullptr;
  }
  return reg;
}

void* py_create(void* factory) noexcept {
  return callback::run_value(
      "create", "lmflow: Python kernel construction failed",
      [&]() -> void* {
        auto* reg = current_python_registration(factory);
        if (!reg) {
          throw std::runtime_error(
              "Python kernel is unavailable in this interpreter; register it again");
        }
        return new py::object(callback::invoke(reg->cls));
      },
      static_cast<void*>(nullptr));
}

void py_destroy(void* self) noexcept {
  if (!self) return;
  callback::run_void_after(
      "destroy", "lmflow: Python kernel destruction raised an exception",
      [&] {
        std::unique_ptr<py::object> object(static_cast<py::object*>(self));
        object.reset();
      });
}

/// 调 Python 算子的某个方法。异常一律转错误码,绝不穿越 extern "C"。
LMFlowStatus py_invoke(void* self, LMFlowContext* ctx, const char* method) {
  if (!self) {
    if (ctx) lmflow_ctx_set_error(ctx, "Python kernel instance is null");
    return LMFLOW_ERR_KERNEL;
  }
  return callback::run_status(method, ctx, [&]() -> LMFlowStatus {
    auto* obj = static_cast<py::object*>(self);
    if (!py::hasattr(*obj, method)) return LMFLOW_OK;
    auto lifetime = std::make_shared<CallbackLifetime>();
    Context pc(ctx, lifetime);
    struct Expire {
      std::shared_ptr<CallbackLifetime> lifetime;
      ~Expire() { lifetime->active.store(false, std::memory_order_release); }
    } expire{std::move(lifetime)};
    callback::invoke(obj->attr(method),
                             py::cast(pc, py::return_value_policy::move));
    return LMFLOW_OK;
  });
}

LMFlowStatus py_initialize(void* self, LMFlowContext* c) noexcept {
  return py_invoke(self, c, "initialize");
}

LMFlowStatus py_begin_run(void* self, LMFlowContext* c) noexcept {
  return py_invoke(self, c, "begin_run");
}

LMFlowStatus py_process(void* self, LMFlowContext* c) noexcept {
  return py_invoke(self, c, "process");
}

LMFlowStatus py_end_run(void* self, LMFlowContext* c, uint32_t kind,
                        const char* error) noexcept {
  return py_invoke(self, c, "end_run");
}

LMFlowStatus py_on_options_updated(void* self, LMFlowContext* c) noexcept {
  return py_invoke(self, c, "on_options_updated");
}

LMFlowStatus py_shutdown(void* self, LMFlowContext* c) noexcept {
  return py_invoke(self, c, "shutdown");
}

void py_get_contract(void* factory, LMFlowContract* out) noexcept {
  callback::run_contract("contract", out, [&] {
    auto* reg = current_python_registration(factory);
    if (!reg) {
      throw std::runtime_error(
          "Python kernel is unavailable in this interpreter; register it again");
    }
    if (!py::hasattr(reg->cls, "get_contract")) return;
    auto lifetime = std::make_shared<CallbackLifetime>();
    Contract pc(out, lifetime);
    struct Expire {
      std::shared_ptr<CallbackLifetime> lifetime;
      ~Expire() { lifetime->active.store(false, std::memory_order_release); }
    } expire{std::move(lifetime)};
    callback::invoke(reg->cls.attr("get_contract"),
                             py::cast(pc, py::return_value_policy::move));
  });
}

const LMFlowKernelVTable kPyVTable = {&py_create, &py_get_contract, &py_initialize, &py_begin_run,
                                    &py_process, &py_end_run, &py_shutdown, &py_destroy};
const LMFlowKernelHooks kPyHooks = {sizeof(LMFlowKernelHooks), &py_on_options_updated};

void register_python_kernel(const std::string& name, const py::object& cls) {
  auto& registry = py_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  prepare_python_registry_locked(registry);

  auto reg = std::make_unique<PyKernelReg>(
      PyKernelReg{cls, name, current_python_interpreter_id(),
                  interpreter_generation.load(std::memory_order_acquire)});
  auto found = registry.slots.find(name);
  if (found != registry.slots.end()) {
    auto* slot = found->second.get();
    if (slot->current.load(std::memory_order_acquire)) {
      // Let the native registry produce the canonical duplicate-name error. The
      // temporary record is destroyed on failure, so no class reference leaks.
      check(lmflow_register_kernel_with_language(name.c_str(), &kPyVTable, slot,
                                                 LMFLOW_KERNEL_LANGUAGE_PYTHON),
            "register_kernel");
      return;
    }
    // Sequential interpreter reinitialization: the native name is already
    // registered, so only refresh the stable slot's current Python record.
    slot->current.store(reg.release(), std::memory_order_release);
    return;
  }

  auto slot = std::make_unique<PyKernelSlot>();
  auto inserted = registry.slots.emplace(name, std::move(slot));
  auto* stable_slot = inserted.first->second.get();
  const LMFlowStatus status = lmflow_register_kernel_with_language(
      name.c_str(), &kPyVTable, stable_slot, LMFLOW_KERNEL_LANGUAGE_PYTHON);
  if (status != LMFLOW_OK) {
    registry.slots.erase(inserted.first);
    check(status, "register_kernel");
  }
  const LMFlowStatus hook_status = lmflow_register_kernel_hooks(name.c_str(), &kPyHooks);
  if (hook_status != LMFLOW_OK) {
    check(hook_status, "register_kernel_hooks");
  }
  stable_slot->current.store(reg.release(), std::memory_order_release);
}

}  // namespace

// ---------------------------------------------------------------- Graph / Input / Poller

class Graph;

class Input {
 public:
  explicit Input(LMFlowInput* h) : h_(h) {}
  ~Input() { lmflow_input_free(h_); }
  Input(const Input&) = delete;
  Input& operator=(const Input&) = delete;

  /// 送包。可能因背压而阻塞 → **必须释放 GIL**,否则引擎线程拿不到 GIL 而死锁。
  void send(const py::object& value, std::optional<int64_t> ts) {
    LMFlowPacket p = to_flow_packet(value, ts.value_or(LMFLOW_TS_UNSET));
    LMFlowStatus st;
    {
      py::gil_scoped_release unlock;
      st = lmflow_input_send(h_, p);
    }
    check(st, "send");
  }
  bool try_send(const py::object& value, std::optional<int64_t> ts) {
    LMFlowPacket p = to_flow_packet(value, ts.value_or(LMFLOW_TS_UNSET));
    LMFlowStatus st;
    {
      py::gil_scoped_release unlock;
      st = lmflow_input_try_send(h_, p);
    }
    if (st == LMFLOW_ERR_WOULD_BLOCK) return false;
    check(st, "try_send");
    return true;
  }
  void close() {
    py::gil_scoped_release unlock;
    lmflow_input_close(h_);
  }
 private:
  LMFlowInput* h_;
};

class Poller {
 public:
  explicit Poller(LMFlowPoller* h)
      : h_(h, [](LMFlowPoller* p) { lmflow_poller_free(p); }) {}
  ~Poller() { close(); }
  Poller(const Poller&) = delete;
  Poller& operator=(const Poller&) = delete;

  /// 取下一个包。`timeout` 为 None 表示不限时。正常结束返回 None,取消或图失败抛错,超时抛 TimeoutError。
  py::object next(std::optional<double> timeout) {
    auto h = native_handle();
    if (!h) return py::none();
    LMFlowPacket out{};
    if (timeout.has_value()) {
      const auto ms = timeout_milliseconds(*timeout);
      LMFlowStatus st;
      {
        py::gil_scoped_release unlock;
        st = lmflow_poller_next_timeout(h.get(), &out, ms);
      }
      if (st == LMFLOW_ERR_CLOSED) return py::none();
      check(st, "poller.next");
    } else {
      LMFlowStatus st;
      {
        py::gil_scoped_release unlock;
        st = lmflow_poller_next_status(h.get(), &out);
      }
      if (st == LMFLOW_ERR_CLOSED) return py::none();
      check(st, "poller.next");
    }
    return py::cast(new Packet(out, true), py::return_value_policy::take_ownership);
  }

  py::object try_next() {
    auto h = native_handle();
    if (!h) return py::none();
    LMFlowPacket out{};
    LMFlowStatus st;
    {
      py::gil_scoped_release unlock;
      st = lmflow_poller_try_next_status(h.get(), &out);
    }
    if (st == LMFLOW_ERR_WOULD_BLOCK || st == LMFLOW_ERR_CLOSED) return py::none();
    check(st, "poller.try_next");
    return py::cast(new Packet(out, true), py::return_value_policy::take_ownership);
  }

  /// 确定性释放本订阅。重复调用安全；调用后 next/try_next 立即返回 None。
  /// 已进入 native next 的调用持有共享句柄，直到该调用返回后才真正 free，避免 UAF。
  void close() {
    std::shared_ptr<LMFlowPoller> h;
    {
      std::lock_guard<std::mutex> lock(h_mu_);
      h.swap(h_);
    }
    if (!h) return;
    py::gil_scoped_release unlock;
    h.reset();
  }

 private:
  std::shared_ptr<LMFlowPoller> native_handle() {
    std::lock_guard<std::mutex> lock(h_mu_);
    return h_;
  }

  std::mutex h_mu_;
  std::shared_ptr<LMFlowPoller> h_;
};

class KernelRunner {
 public:
  KernelRunner(const std::string& kernel, std::size_t input_ports,
               std::size_t output_ports, const py::object& options,
               const py::dict& side_packets) {
    {
      py::gil_scoped_release unlock;
      h_ = lmflow_kernel_runner_new(kernel.c_str(), input_ports, output_ports);
    }
    if (!h_) throw std::runtime_error(std::string("KernelRunner failed: ") + lmflow_last_error());
    try {
      if (!options.is_none()) {
        const std::string json =
            py::module_::import("json").attr("dumps")(options).cast<std::string>();
        LMFlowStatus status;
        {
          py::gil_scoped_release unlock;
          status = lmflow_kernel_runner_set_options_json(h_, json.c_str());
        }
        check(status, "KernelRunner.set_options");
      }
      for (auto item : side_packets) {
        const std::string name = py::cast<std::string>(item.first);
        const py::object value = py::reinterpret_borrow<py::object>(item.second);
        const LMFlowPacket packet = to_flow_packet(value, LMFLOW_TS_UNSET);
        LMFlowStatus status;
        {
          py::gil_scoped_release unlock;
          status = lmflow_kernel_runner_set_side_packet(h_, name.c_str(), packet);
        }
        check(status, "KernelRunner.set_side_packet");
      }
    } catch (...) {
      LMFlowKernelRunner* runner = h_;
      h_ = nullptr;
      py::gil_scoped_release unlock;
      lmflow_kernel_runner_free(runner);
      throw;
    }
  }
  ~KernelRunner() {
    Operation operation(*this);
    if (h_) {
      py::gil_scoped_release unlock;
      lmflow_kernel_runner_free(h_);
      h_ = nullptr;
    }
  }
  KernelRunner(const KernelRunner&) = delete;
  KernelRunner& operator=(const KernelRunner&) = delete;

  KernelRunner& enter() {
    initialize();
    return *this;
  }
  void exit(const py::args&) {
    try {
      end_run(LMFLOW_TERMINATION_KIND_NORMAL, nullptr);
    } catch (...) {
    }
    try {
      shutdown();
    } catch (...) {
    }
  }
  void initialize() {
    Operation operation(*this);
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_initialize(h_);
    }
    check(status, "KernelRunner.initialize");
  }
  void begin_run() {
    Operation operation(*this);
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_begin_run(h_);
    }
    check(status, "KernelRunner.begin_run");
  }
  uint64_t update_options(const py::object& options,
                          const py::object& mode = py::int_(LMFLOW_OPTIONS_MERGE_PATCH)) {
    Operation operation(*this);
    uint32_t raw_mode = LMFLOW_OPTIONS_MERGE_PATCH;
    if (py::isinstance<py::str>(mode)) {
      std::string text = mode.cast<std::string>();
      const auto first = text.find_first_not_of(" \t\r\n");
      const auto last = text.find_last_not_of(" \t\r\n");
      text = (first == std::string::npos) ? std::string() : text.substr(first, last - first + 1);
      for (char& ch : text) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
      }
      if (text == "merge" || text == "merge_patch") {
        raw_mode = LMFLOW_OPTIONS_MERGE_PATCH;
      } else if (text == "replace") {
        raw_mode = LMFLOW_OPTIONS_REPLACE;
      } else {
        throw py::value_error("unknown options update mode: '" + text +
                              "' (expected 'merge' or 'replace')");
      }
    } else if (py::isinstance<py::bool_>(mode)) {
      throw py::type_error("options update mode must be an int or 'merge'/'replace'");
    } else {
      const int64_t idx = mode.cast<int64_t>();
      if (idx < 0 || idx > static_cast<int64_t>(UINT32_MAX)) {
        throw py::value_error("options update mode out of range");
      }
      raw_mode = static_cast<uint32_t>(idx);
    }
    std::string json;
    if (py::isinstance<py::str>(options)) {
      json = options.cast<std::string>();
    } else {
      json = py::module_::import("json").attr("dumps")(options).cast<std::string>();
    }
    uint64_t version = 0;
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_update_options_json(h_, json.c_str(), raw_mode, &version);
    }
    check(status, "KernelRunner.update_options");
    return version;
  }
  uint64_t options_version() {
    Operation operation(*this);
    return lmflow_kernel_runner_options_version(h_);
  }
  void add_input(std::size_t port, const py::object& value, std::optional<int64_t> ts) {
    Operation operation(*this);
    const LMFlowPacket packet = to_flow_packet(value, ts.value_or(LMFLOW_TS_UNSET));
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_add_input(h_, port, packet);
    }
    check(status, "KernelRunner.add_input");
  }
  void process(int64_t timestamp) {
    Operation operation(*this);
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_process(h_, timestamp);
    }
    check(status, "KernelRunner.process");
  }
  bool wants_continue() {
    Operation operation(*this);
    return lmflow_kernel_runner_wants_continue(h_);
  }
  void continue_process() {
    Operation operation(*this);
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_continue_process(h_);
    }
    check(status, "KernelRunner.continue_process");
  }
  py::object try_next(std::size_t port) {
    Operation operation(*this);
    LMFlowPacket out{};
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_try_next(h_, port, &out);
    }
    if (status == LMFLOW_ERR_WOULD_BLOCK) return py::none();
    check(status, "KernelRunner.try_next");
    return py::cast(new Packet(out, true), py::return_value_policy::take_ownership);
  }
  void end_run(uint32_t kind = LMFLOW_TERMINATION_KIND_NORMAL,
                const char* error = nullptr) {
    Operation operation(*this);
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_end_run(h_, kind, error);
    }
    check(status, "KernelRunner.end_run");
  }
  void shutdown() {
    Operation operation(*this);
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_kernel_runner_shutdown(h_);
    }
    check(status, "KernelRunner.shutdown");
  }
  std::string cleanup_report_json() {
    Operation operation(*this);
    const char* report = lmflow_kernel_runner_cleanup_report_json(h_);
    return report ? report : "{}";
  }
  py::object termination() {
    Operation operation(*this);
    uint32_t kind = 0;
    const char* error = nullptr;
    check(lmflow_kernel_runner_termination(h_, &kind, &error),
          "KernelRunner.termination");
    if (kind == LMFLOW_TERMINATION_KIND_NORMAL) return py::none();
    py::object message = py::none();
    if (error) message = py::str(error);
    return py::make_tuple(kind, message);
  }

 private:
  class Operation {
   public:
    explicit Operation(KernelRunner& owner)
        : owner_(owner), lock_(owner.operation_mutex_, std::defer_lock) {
      if (active_runner_ == &owner_) {
        throw std::runtime_error(
            "KernelRunner methods cannot be called reentrantly from its own callback");
      }
      // Never wait for another native call while holding the GIL: that call may be
      // invoking a Python kernel callback which needs the GIL to make progress.
      if (!lock_.try_lock()) {
        py::gil_scoped_release unlock;
        lock_.lock();
      }
      previous_runner_ = active_runner_;
      active_runner_ = &owner_;
    }
    ~Operation() { active_runner_ = previous_runner_; }

    Operation(const Operation&) = delete;
    Operation& operator=(const Operation&) = delete;

   private:
    KernelRunner& owner_;
    std::unique_lock<std::mutex> lock_;
    const KernelRunner* previous_runner_ = nullptr;
  };

  static thread_local const KernelRunner* active_runner_;
  std::mutex operation_mutex_;
  LMFlowKernelRunner* h_ = nullptr;
};

thread_local const KernelRunner* KernelRunner::active_runner_ = nullptr;

/// 图。**必须在解释器销毁前关闭** —— 用 with 语句,或显式 close()。
class Graph {
 public:
  class Call {
   public:
    explicit Call(const Graph& owner) {
      std::lock_guard<std::mutex> lock(owner.state_mutex_);
      if (owner.closing_ || owner.closed_ || !owner.g_) {
        throw std::runtime_error("graph is closed");
      }
      handle_ = owner.g_;
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;
    LMFlowGraph* get() const { return handle_; }

   private:
    LMFlowGraph* handle_ = nullptr;
  };

  Graph() : callbacks_(std::make_unique<CallbackState>()) {
    if (lmflow_abi_version() != LMFLOW_ABI_VERSION) {
      throw std::runtime_error("lmflow: ABI version mismatch; extension module and engine library versions differ");
    }
    g_ = lmflow_graph_new();
    if (!g_) throw std::runtime_error(std::string("lmflow_graph_new failed: ") + lmflow_last_error());
  }
  ~Graph() {
    // A callback can drop the last Python reference to its graph.  Rejecting close in
    // that context is preferable to self-deadlock; never let the exception escape a
    // destructor.  If native teardown did not complete, both the native handle and the
    // callback adapter must survive: native callbacks may still hold their raw pointers.
    try {
      close();
    } catch (...) {
      callbacks_.release();
    }
  }

  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  Call acquire_call() const { return Call(*this); }

  void init_from_yaml(const std::string& yaml) {
    auto call = acquire_call();
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_init_from_yaml(call.get(), yaml.c_str());
    }
    check(status, "init_from_yaml");
  }
  void init_from_yaml_file(const std::string& path) {
    auto call = acquire_call();
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_init_from_yaml_file(call.get(), path.c_str());
    }
    check(status, "init_from_yaml_file");
  }

  void set_side_packet(const std::string& name, const py::object& value) {
    auto call = acquire_call();
    check(lmflow_graph_set_side_packet(call.get(), name.c_str(), to_flow_packet(value, LMFLOW_TS_UNSET)),
          "set_side_packet");
  }

  uint64_t update_node_options(const std::string& node, const std::string& options_json,
                               uint32_t mode, std::optional<int64_t> effective_ts) {
    auto call = acquire_call();
    uint64_t version = 0;
    LMFlowStatus status;
    const int64_t ts = effective_ts.value_or(LMFLOW_TS_UNSET);
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_update_node_options_ex(
          call.get(), node.c_str(), options_json.c_str(), mode, ts, &version);
    }
    check(status, "update_node_options");
    return version;
  }

  std::pair<std::string, uint64_t> node_options_json(const std::string& node) const {
    auto call = acquire_call();
    const char* json = nullptr;
    uint64_t version = 0;
    const LMFlowStatus status =
        lmflow_graph_node_options_json(call.get(), node.c_str(), &json, &version);
    check(status, "node_options_json");
    return {json ? std::string(json) : std::string("{}"), version};
  }

  Poller* add_poller(const std::string& port, bool observe_timestamp_bounds) {
    auto call = acquire_call();
    LMFlowPoller* p = lmflow_graph_add_poller_ex(call.get(), port.c_str(), observe_timestamp_bounds);
    if (!p) throw py::key_error(std::string("add_poller failed: ") + lmflow_last_error());
    return new Poller(p);
  }

  void observe(const std::string& port, const py::function& fn,
               bool observe_timestamp_bounds) {
    auto call = acquire_call();
    std::shared_ptr<py::function> slot;
    {
      std::lock_guard<std::mutex> lock(callbacks_->mutex);
      if (callbacks_->closed) throw std::runtime_error("graph is closed");
      // The native lifecycle keeps registered callbacks alive through quiescence.
      // A shared owner also covers a registration losing a race with close: the
      // native call rejects the stale handle without dereferencing the user pointer.
      slot = std::make_shared<py::function>(fn);
      callbacks_->observers.push_back(slot);
    }
    const LMFlowStatus status = lmflow_graph_observe_ex(
        call.get(), port.c_str(), observe_timestamp_bounds, &observer_trampoline,
        slot.get());
    if (status != LMFLOW_OK) {
      std::lock_guard<std::mutex> lock(callbacks_->mutex);
      callbacks_->observers.remove(slot);
    }
    check(status, "observe");
  }

  void start() {
    auto call = acquire_call();
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_start(call.get());
    }
    check(status, "start");
  }
  void reset() {
    auto call = acquire_call();
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_reset(call.get());
    }
    check(status, "reset");
  }

  Input* input(const std::string& port) {
    auto call = acquire_call();
    LMFlowInput* h = lmflow_graph_input(call.get(), port.c_str());
    if (!h) throw py::key_error(std::string("graph.input failed: ") + lmflow_last_error());
    return new Input(h);
  }

  void close_input(const std::string& port) {
    auto call = acquire_call();
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_close_input(call.get(), port.c_str());
    }
    check(status, "close_input");
  }
  void close_all_inputs() {
    auto call = acquire_call();
    py::gil_scoped_release unlock;
    lmflow_graph_close_all_inputs(call.get());
  }
  void cancel() {
    auto call = acquire_call();
    py::gil_scoped_release unlock;
    lmflow_graph_cancel(call.get());
  }
  void pause() {
    auto call = acquire_call();
    py::gil_scoped_release unlock;
    lmflow_graph_pause(call.get());
  }
  void resume() {
    auto call = acquire_call();
    py::gil_scoped_release unlock;
    lmflow_graph_resume(call.get());
  }

  /// 等待图跑完。阻塞 → 释放 GIL。
  void wait_done(std::optional<double> timeout) {
    const auto timeout_ms = timeout ? std::optional<int64_t>(timeout_milliseconds(*timeout))
                                    : std::nullopt;
    auto call = acquire_call();
    LMFlowStatus st;
    {
      py::gil_scoped_release unlock;
      st = timeout_ms ? lmflow_graph_wait_done_timeout(call.get(), *timeout_ms)
                      : lmflow_graph_wait_done(call.get());
    }
    check(st, "wait_done");
  }

  void wait_until_idle(std::optional<double> timeout) {
    const auto timeout_ms = timeout ? std::optional<int64_t>(timeout_milliseconds(*timeout))
                                    : std::nullopt;
    auto call = acquire_call();
    LMFlowStatus st;
    {
      py::gil_scoped_release unlock;
      st = timeout_ms ? lmflow_graph_wait_until_idle_timeout(call.get(), *timeout_ms)
                      : lmflow_graph_wait_until_idle(call.get());
    }
    check(st, "wait_until_idle");
  }

  bool pump_step() {
    auto call = acquire_call();
    py::gil_scoped_release unlock;
    return lmflow_graph_pump_step(call.get());
  }
  std::size_t pump_steps(std::size_t max_steps) {
    auto call = acquire_call();
    py::gil_scoped_release unlock;
    return lmflow_graph_pump_steps(call.get(), max_steps);
  }

  void set_wakeup_callback(const py::object& callback) {
    auto call = acquire_call();
    if (lmflow_internal_is_graph_callback(call.get())) {
      throw std::runtime_error(
          "Graph.set_wakeup_callback() cannot be called from a Python callback: "
          "the native wakeup dispatcher may be waiting for this callback to return.");
    }
    const bool clearing = callback.is_none();
    if (!clearing && !PyCallable_Check(callback.ptr())) {
      throw py::type_error("wakeup callback must be callable or None");
    }

    // Declare Python references before update_lock so their Py_DECREF finalizers
    // never run while wakeup_update_mutex_ is held (a finalizer may reenter).
    std::shared_ptr<py::object> next = clearing ? nullptr : std::make_shared<py::object>(callback);
    std::shared_ptr<py::object> previous;

    // Native replacement waits for in-flight wakeup callbacks. Serialize the complete
    // Python-slot/native-slot transaction, but never wait on this mutex while holding
    // the GIL: an in-flight callback may need it to finish.
    std::unique_lock<std::mutex> update_lock(wakeup_update_mutex_, std::defer_lock);
    {
      py::gil_scoped_release unlock;
      update_lock.lock();
    }

    if (clearing) {
      {
        std::lock_guard<std::mutex> lock(callbacks_->mutex);
        if (callbacks_->closed) throw std::runtime_error("graph is closed");
        previous.swap(callbacks_->wakeup);
      }
      LMFlowStatus status;
      {
        py::gil_scoped_release unlock;
        status = lmflow_graph_set_wakeup_callback(call.get(), nullptr, nullptr);
      }
      if (status != LMFLOW_OK) {
        std::lock_guard<std::mutex> lock(callbacks_->mutex);
        if (!callbacks_->closed && !callbacks_->wakeup) callbacks_->wakeup = previous;
      }
      update_lock.unlock();
      check(status, "set_wakeup_callback");
      return;
    }

    {
      std::lock_guard<std::mutex> lock(callbacks_->mutex);
      if (callbacks_->closed) throw std::runtime_error("graph is closed");
      previous.swap(callbacks_->wakeup);
      callbacks_->wakeup = next;
    }
    LMFlowStatus status;
    {
      py::gil_scoped_release unlock;
      status = lmflow_graph_set_wakeup_callback(call.get(), &wakeup_trampoline, callbacks_.get());
    }
    if (status != LMFLOW_OK) {
      std::lock_guard<std::mutex> lock(callbacks_->mutex);
      if (!callbacks_->closed) callbacks_->wakeup = previous;
    }
    update_lock.unlock();
    check(status, "set_wakeup_callback");
  }

  int state() const {
    auto call = acquire_call();
    return static_cast<int>(lmflow_graph_state(call.get()));
  }
  std::size_t node_count() const {
    auto call = acquire_call();
    return lmflow_graph_num_nodes(call.get());
  }
  std::size_t node_input_port_count(std::size_t node_idx) const {
    auto call = acquire_call();
    if (node_idx >= lmflow_graph_num_nodes(call.get())) {
      throw py::index_error("node index out of range");
    }
    return lmflow_graph_node_num_input_ports(call.get(), node_idx);
  }
  py::dict node_stats(std::size_t node_idx) const {
    auto call = acquire_call();
    if (node_idx >= lmflow_graph_num_nodes(call.get())) {
      throw py::index_error("node index out of range");
    }
    LMFlowNodeStats stats{};
    stats.struct_size = sizeof(stats);
    if (!lmflow_graph_node_stats(call.get(), node_idx, &stats)) {
      throw std::runtime_error(std::string("node_stats failed: ") + lmflow_last_error());
    }
    py::dict result;
    result["node_name"] = stats.node_name ? stats.node_name : "";
    result["kernel_name"] = stats.kernel_name ? stats.kernel_name : "";
    result["running"] = stats.running;
    result["running_for_us"] = stats.running_for_us;
    result["processed"] = stats.processed;
    result["errors"] = stats.errors;
    result["total_process_us"] = stats.total_process_us;
    result["max_process_us"] = stats.max_process_us;
    result["packets_in"] = stats.packets_in;
    result["packets_out"] = stats.packets_out;
    result["peak_queue_depth"] = stats.peak_queue_depth;
    result["queued"] = stats.queued;
    return result;
  }
  py::dict input_queue_stats(std::size_t node_idx, std::size_t port_idx) const {
    auto call = acquire_call();
    if (node_idx >= lmflow_graph_num_nodes(call.get())) {
      throw py::index_error("node index out of range");
    }
    if (port_idx >= lmflow_graph_node_num_input_ports(call.get(), node_idx)) {
      throw py::index_error("input port index out of range");
    }
    LMFlowInputQueueStats stats{};
    stats.struct_size = sizeof(stats);
    if (!lmflow_graph_input_queue_stats(call.get(), node_idx, port_idx, &stats)) {
      throw std::runtime_error(std::string("input_queue_stats failed: ") + lmflow_last_error());
    }
    py::dict result;
    result["node_name"] = stats.node_name ? stats.node_name : "";
    result["port_name"] = stats.port_name ? stats.port_name : "";
    result["producer_name"] = stats.producer_name ? stats.producer_name : "";
    result["packet_capacity"] = stats.packet_capacity;
    result["queued_packets"] = stats.queued_packets;
    result["queued_bytes"] = stats.queued_bytes;
    result["reserved_packets"] = stats.reserved_packets;
    result["peak_queued_packets"] = stats.peak_queued_packets;
    result["peak_queued_bytes"] = stats.peak_queued_bytes;
    result["blocked"] = stats.blocked;
    result["blocked_for_us"] = stats.blocked_for_us;
    result["block_events"] = stats.block_events;
    result["total_blocked_us"] = stats.total_blocked_us;
    return result;
  }
  std::string to_dot_view(int view) const {
    auto call = acquire_call();
    const char* s = lmflow_graph_to_dot_view(call.get(), static_cast<LMFlowDotView>(view));
    if (!s || s[0] == '\0') check(LMFLOW_ERR_INVALID_ARG, "to_dot_view");
    return s;
  }
  std::string to_chrome_trace() const {
    auto call = acquire_call();
    const char* s = lmflow_graph_to_chrome_trace(call.get());
    if (!s || s[0] == '\0') check(LMFLOW_ERR_INVALID_ARG, "to_chrome_trace");
    return s;
  }
  std::string last_error() const {
    auto call = acquire_call();
    const char* s = lmflow_graph_last_error(call.get());
    return s ? s : "";
  }
  uint64_t dropped_count(const std::string& p) const {
    auto call = acquire_call();
    return lmflow_graph_dropped_count(call.get(), p.c_str());
  }
  int64_t counter_value(const std::string& n) const {
    auto call = acquire_call();
    return lmflow_graph_counter_value(call.get(), n.c_str());
  }
  /// 宿主侧分配引擎缓冲:返回 (packet, 可写 numpy 视图)。
  py::tuple new_buffer(const std::vector<int64_t>& shape, const py::object& dtype);

  /// Expose the private callback-scope query to the Python close adapter so it can
  /// reject reentrant close before waiting for another closer or taking the pump gate.
  bool in_callback() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    LMFlowGraph* graph = g_;
    return graph && lmflow_internal_is_graph_callback(graph);
  }

  /// Close is a barrier owned by Rust: reject new calls, cancel to unblock admitted
  /// operations, and wait for native callback quiescence. This adapter only serializes
  /// concurrent close callers and keeps Python callback objects alive until that barrier.
  void close() {
    for (;;) {
      LMFlowGraph* graph = nullptr;
      {
        std::unique_lock<std::mutex> lock(state_mutex_);
        if (closed_) return;
        graph = g_;
        // Rust owns the authoritative callback stack, including create/get_contract,
        // destroy, observer, wakeup, and nested cross-graph callbacks. Query before
        // waiting: a same-graph callback close would otherwise wait for itself.
        if (graph && lmflow_internal_is_graph_callback(graph)) {
          throw std::runtime_error(
              "Graph.close() cannot be called from a Python kernel callback "
              "(initialize/begin_run/process/end_run/shutdown/create/get_contract/destroy, observer, or wakeup): "
              "close waits for the callback itself to return. "
              "Close the graph from outside the callback after it returns.");
        }
        if (closing_) {
          py::gil_scoped_release unlock;
          close_cv_.wait(lock, [this] { return closed_ || !closing_; });
          // Release state_mutex_ before ~gil_scoped_release reacquires the GIL,
          // otherwise a GIL-holding thread entering close()/state() deadlocks.
          lock.unlock();
          continue;
        }
        closing_ = true;
      }

      {
        std::lock_guard<std::mutex> lock(callbacks_->mutex);
        callbacks_->closed = true;
      }

      LMFlowStatus status = LMFLOW_OK;
      {
        py::gil_scoped_release unlock;
        if (graph) {
          // Keep g_ valid throughout native teardown: kernel Close/destroy callbacks
          // may reenter close(), and the graph-specific query must still identify them.
          // close_slot cancels immediately after begin_close().
          status = lmflow_internal_graph_close(graph);
        }
      }
      if (status != LMFLOW_OK) {
        {
          std::lock_guard<std::mutex> lock(callbacks_->mutex);
          callbacks_->closed = false;
        }
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          closing_ = false;
        }
        close_cv_.notify_all();
        check(status, "Graph.close");
      }

      // Native teardown has quiesced and removed every host callback before returning.
      // Publish the closed state before dropping Python objects: a callable's finalizer
      // is Python code and may reenter close(), at which point the native handle must
      // already be invalidated rather than looked up as a dangling callback context.
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        g_ = nullptr;
        closed_ = true;
        closing_ = false;
      }
      close_cv_.notify_all();

      // Move the objects out under the registry lock, then drop them without that lock.
      std::shared_ptr<py::object> wakeup;
      std::list<std::shared_ptr<py::function>> observers;
      {
        std::lock_guard<std::mutex> lock(callbacks_->mutex);
        wakeup.swap(callbacks_->wakeup);
        observers.swap(callbacks_->observers);
      }
      wakeup.reset();
      observers.clear();
      return;
    }
  }

 private:

  static void observer_trampoline(void* user, LMFlowPacket pkt) noexcept {
    callback::run_void(
        "observer", "lmflow: observer callback raised an exception", [&] {
          auto* fn = static_cast<py::function*>(user);
          auto* p = Packet::clone_borrowed(pkt);
          callback::invoke(*fn,
                                   py::cast(p, py::return_value_policy::take_ownership));
        });
  }

  static void wakeup_trampoline(void* user) noexcept {
    callback::run_void(
        "wakeup", "lmflow: wakeup callback raised an exception", [&] {
          auto* state = static_cast<CallbackState*>(user);
          std::shared_ptr<py::object> slot;
          {
            std::lock_guard<std::mutex> lock(state->mutex);
            slot = state->wakeup;
          }
          if (!slot) return;
          callback::invoke(*slot);
        });
  }

  LMFlowGraph* g_ = nullptr;
  mutable std::mutex state_mutex_;
  mutable std::condition_variable close_cv_;
  bool closing_ = false;
  bool closed_ = false;
  struct CallbackState {
    std::mutex mutex;
    bool closed = false;
    std::list<std::shared_ptr<py::function>> observers;
    std::shared_ptr<py::object> wakeup;
  };

  std::unique_ptr<CallbackState> callbacks_;
  std::mutex wakeup_update_mutex_;
};

py::tuple Context::new_buffer(const std::vector<int64_t>& shape, const py::object& dtype) {
  static_cast<void>(static_cast<LMFlowContext*>(c_));
  LMFlowBuffer b{};
  int dt = dtype_from_numpy(py::dtype::from_args(dtype));
  LMFlowPacket raw = lmflow_packet_new_buffer(static_cast<int32_t>(shape.size()), shape.data(), dt,
                                          LMFLOW_TS_UNSET, &b);
  if (!raw.payload) throw std::runtime_error(std::string("new_buffer failed: ") + lmflow_last_error());
  auto* p = new Packet(raw, true);
  py::object owner = py::cast(p, py::return_value_policy::take_ownership);
  return py::make_tuple(owner, p->wrap_writable_view(b));
}

py::tuple Graph::new_buffer(const std::vector<int64_t>& shape, const py::object& dtype) {
  LMFlowBuffer b{};
  int dt = dtype_from_numpy(py::dtype::from_args(dtype));
  LMFlowPacket raw = lmflow_packet_new_buffer(static_cast<int32_t>(shape.size()), shape.data(), dt,
                                          LMFLOW_TS_UNSET, &b);
  if (!raw.payload) throw std::runtime_error(std::string("new_buffer failed: ") + lmflow_last_error());
  auto* p = new Packet(raw, true);
  py::object owner = py::cast(p, py::return_value_policy::take_ownership);
  return py::make_tuple(owner, p->wrap_writable_view(b));
}

// ---------------------------------------------------------------- 模块

// 仅当以 --with-cv-test 构建时:CV 测试算子(链 OpenCV)被编进本扩展,
// 由 cpp/tests/cv_test_register.cc 提供这个 extern "C" 注册入口。生产构建里它不存在,
// 扩展保持零 OpenCV 依赖(ADR #14)。
#ifdef LMFLOW_WITH_CV_TEST
extern "C" void lmflow_register_cv_test_kernels(void);
#endif

namespace {
// The pointer itself is trivially destructible. The owned py::object is released by
// cleanup_log_callback() during atexit, or intentionally leaked if teardown is bypassed;
// destroying a static py::object after interpreter finalization is undefined behavior.
py::object* g_log_cb = nullptr;
std::atomic<bool> g_log_callback_disabled{false};

void log_trampoline(void* /*user*/, LMFlowLogLevel level, const char* msg) noexcept {
  callback::run_void(
      "log", "lmflow: log callback raised an exception",
      [] {
        return !g_log_callback_disabled.load(std::memory_order_acquire) &&
               Py_IsInitialized();
      },
      [&] {
        if (!g_log_cb) return;
        // Keep the callable alive even if it clears or replaces itself reentrantly.
        py::object slot = *g_log_cb;
        callback::invoke(slot, static_cast<int>(level),
                                 std::string(msg ? msg : ""));
      });
}

void set_python_log_callback(const py::object& cb) {
  // atexit may run while a native worker is still finishing a callback. Do not let a
  // late Python caller install a new process-global callback during interpreter teardown.
  if (g_log_callback_disabled.load(std::memory_order_acquire)) return;

  py::object* replacement = cb.is_none() ? nullptr : new py::object(cb);
  py::object* previous = g_log_cb;
  g_log_cb = replacement;
  bool install_trampoline = replacement != nullptr;

  // Native replacement waits for old dispatches without holding the GIL. Concurrent
  // setters can swap the Python pointer while this thread waits, so reconcile the
  // native enabled/disabled state with the latest Python state before returning.
  for (;;) {
    {
      py::gil_scoped_release unlock;
      lmflow_set_log_callback(install_trampoline ? &log_trampoline : nullptr, nullptr);
    }
    const bool current = g_log_cb != nullptr;
    if (current == install_trampoline) break;
    install_trampoline = current;
  }

  // Native quiescence has completed and every in-flight trampoline holds its own
  // reference, so dropping the old global reference is safe on this thread.
  delete previous;
}

void cleanup_log_callback() {
  g_log_callback_disabled.store(true, std::memory_order_release);
  py::object* previous = g_log_cb;
  g_log_cb = nullptr;
  {
    // Let any native log dispatch that is waiting for the GIL observe the disabled
    // flag and finish before the native runtime drops its callback pointer.
    py::gil_scoped_release unlock;
    lmflow_set_log_callback(nullptr, nullptr);
  }
  delete previous;
}
}  // namespace

}  // namespace lmflow_python

using namespace lmflow_python;

namespace {

// pybind11 keeps process-static internals, including a TLS thread-state cache.
// A full Py_FinalizeEx/Py_Initialize cycle invalidates both. Reset the internals
// pointer at the next module import, before PYBIND11_ENSURE_INTERNALS_READY can
// reuse the previous interpreter's objects. Normal reimports in one interpreter
// keep the existing internals.
void prepare_python_module_internals() {
  static std::atomic<uint64_t> module_generation{
      std::numeric_limits<uint64_t>::max()};
  const uint64_t generation =
      interpreter_generation.load(std::memory_order_acquire);
  if (module_generation.exchange(generation, std::memory_order_acq_rel) !=
      generation) {
    pybind11::detail::get_internals_pp() = nullptr;
  }
}

}  // namespace

static void pybind11_init__lmflow(py::module_ &m);
static py::module_::module_def pybind11_module_def__lmflow;

PYBIND11_PLUGIN_IMPL(_lmflow) {
  PYBIND11_CHECK_PYTHON_VERSION
  prepare_python_module_internals();
  PYBIND11_ENSURE_INTERNALS_READY
  auto m = py::module_::create_extension_module(
      "_lmflow", nullptr, &pybind11_module_def__lmflow);
  try {
    pybind11_init__lmflow(m);
    return m.ptr();
  }
  PYBIND11_CATCH_INIT_EXCEPTIONS
}

static void pybind11_init__lmflow(py::module_ &m) {
  m.doc() = "Python bindings for the lmflow engine (pybind11)";

  // A subinterpreter can reinitialize this extension after a previous interpreter
  // finalized. Never touch a py::object from that older interpreter; atexit normally
  // cleared it, and bypassed teardown deliberately leaks it instead.
  g_log_cb = nullptr;
  g_log_callback_disabled.store(false, std::memory_order_release);
  py::module_::import("atexit").attr("register")(py::cpp_function(&cleanup_log_callback));
  py::module_::import("atexit").attr("register")(
      py::cpp_function(&cleanup_python_registry));

  // 算子失败(LMFLOW_ERR_KERNEL)有自己的异常类,好让宿主把「算子炸了」与 cancel / 状态错误
  // 区分开 —— 从前它们一律塌成裸 RuntimeError。基类取 RuntimeError,故旧代码不受影响。
  py::register_exception<KernelFailure>(m, "KernelError", PyExc_RuntimeError);

  m.attr("ABI_VERSION") = LMFLOW_ABI_VERSION;
  m.attr("TS_UNSET") = LMFLOW_TS_UNSET;
  m.attr("TS_PRE_STREAM") = LMFLOW_TS_PRE_STREAM;
  m.attr("TS_POST_STREAM") = LMFLOW_TS_POST_STREAM;
  m.attr("TS_DONE") = LMFLOW_TS_DONE;
  m.attr("INVALID_ID") = static_cast<uint64_t>(LMFLOW_INVALID_ID);

  m.attr("TERMINATION_NORMAL") = static_cast<int>(LMFLOW_TERMINATION_KIND_NORMAL);
  m.attr("TERMINATION_ERROR") = static_cast<int>(LMFLOW_TERMINATION_KIND_ERROR);
  m.attr("TERMINATION_CANCELLED") = static_cast<int>(LMFLOW_TERMINATION_KIND_CANCELLED);
  m.attr("OPTIONS_MERGE_PATCH") = static_cast<uint32_t>(LMFLOW_OPTIONS_MERGE_PATCH);
  m.attr("OPTIONS_REPLACE") = static_cast<uint32_t>(LMFLOW_OPTIONS_REPLACE);

  m.def("abi_version", &lmflow_abi_version);
  m.def("load_kernels", &lmflow::LoadKernelPlugins,
        py::arg("directory"), py::arg("load_ffmpeg") = true,
        "Load the bundled base/image plugin and optional FFmpeg plugins.");
  m.def("load_plugin", &lmflow::LoadPlugin,
        py::arg("path"),
        py::call_guard<py::gil_scoped_release>(),
        "Load an out-of-tree Plugin ABI v3 / Core ABI v6 kernel plugin.");
  m.def("has_ffmpeg_kernels", &lmflow::HasFfmpegKernels,
        "Whether optional FFmpeg audio/video kernels were loaded successfully.");
  m.def("ffmpeg_kernel_load_error",
        []() { return lmflow::FfmpegKernelLoadError(); },
        "Return the last optional FFmpeg kernel plugin load error, if any.");
#ifdef LMFLOW_WITH_CV_TEST
  m.def("register_cv_test_kernels", [] { lmflow_register_cv_test_kernels(); },
        "Test-only: register the CV kernel (CvInvertTest); present only when the extension is built with --with-cv-test");
#endif
  m.def("register_kernel", &register_python_kernel, py::arg("name"), py::arg("cls"),
        "Register a Python class as a kernel");
  // Test-only hooks: inject C++ / non-std exceptions at real Python->C ABI boundaries.
  m.def("_arm_callback_fault", &callback::arm_callback_fault, py::arg("callback"),
        py::arg("kind"));
  m.def("_clear_callback_fault", &callback::clear_callback_fault);
  m.def("_callback_fault_pending", &callback::callback_fault_pending);
  m.def(
      "set_log_callback",
      &set_python_log_callback,
      py::arg("cb"),
      "Set the log callback fn(level, msg); pass None to go silent. "
      "Replacement releases the GIL while waiting for in-flight callbacks to finish.");
  m.def(
      "type_id",
      [](const std::string& stable_name) {
        const uint64_t id = lmflow_type_id(stable_name.c_str());
        if (id == 0) check(LMFLOW_ERR_INVALID_ARG, "type_id");
        return id;
      },
      py::arg("stable_name"), "Compute the canonical id for a stable custom type name.");
  lmflow_python::ensure_gpu_buffer_type_registered();
  m.def("type_name", [](uint64_t id) { return std::string(lmflow_type_name(id)); });
  m.def(
      "from_dlpack", &Packet::from_dlpack, py::arg("obj"), py::arg("ts") = LMFLOW_TS_UNSET,
      "Adopt a DLPack tensor (NumPy / PyTorch / JAX / CuPy host) as a zero-copy Packet.");

  py::class_<Packet>(
      m, "Packet",
      "Immutable timestamped data packet; passed by reference across kernels "
      "(clone only bumps the refcount, no data copy).")
      .def(py::init<>())
      .def_property("timestamp", &Packet::timestamp, &Packet::set_timestamp, "Packet timestamp (int).")
      .def_property_readonly("is_empty", &Packet::is_empty, "Whether this is an empty packet.")
      .def_property_readonly("type_id", &Packet::type_id, "Payload type id.")
      .def_property_readonly("type_name", &Packet::type_name, "Human-readable payload type name.")
      .def_property_readonly("is_gpu_buffer", &Packet::is_gpu_buffer,
                             "Whether this packet carries a validated LMFlowGpuBuffer payload.")
      .def("gpu_buffer_info", &Packet::gpu_buffer_info,
           "Return device/format/layout metadata dict for an LMFlowGpuBuffer packet, or None.")
      .def("as_int", &Packet::as_int, "Read the int payload; None on type mismatch.")
      .def("set_metadata", &Packet::set_metadata, py::arg("key"), py::arg("value"))
      .def("metadata", &Packet::metadata, py::arg("key"))
      .def("has_metadata", &Packet::has_metadata, py::arg("key"))
      .def("remove_metadata", &Packet::remove_metadata, py::arg("key"))
      .def("metadata_keys", &Packet::metadata_keys)
      .def("as_float", &Packet::as_float, "Read the float payload; None on type mismatch.")
      .def("as_bool", &Packet::as_bool, "Read the bool payload; None on type mismatch.")
      .def("as_str", &Packet::as_str, "Read the str payload; None on type mismatch.")
      .def("as_bytes", &Packet::as_bytes, "Read the bytes payload; None on type mismatch.")
      .def(
          "as_numpy", [](const py::object& self) { return self.cast<Packet&>().as_numpy(self); },
          "Read-only numpy view (zero-copy); retains the underlying buffer")
      .def(
          "make_mutable",
          [](const py::object& self) { return self.cast<Packet&>().make_mutable(self); },
          "Writable numpy view (copy-on-write: zero-copy when exclusively owned)")
      .def(
          "__dlpack__",
          &Packet::dlpack,
          py::kw_only(),
          py::arg("stream") = py::none(),
          py::arg("max_version") = py::none(),
          py::arg("dl_device") = py::none(),
          py::arg("copy") = py::none(),
          "Export an LMFlowBuffer or host-accessible LMFlowGpuBuffer via the DLPack protocol.")
      .def("__dlpack_device__", &Packet::dlpack_device,
           "Return the DLPack (device_type, device_id) tuple for this packet.")
      .def("__repr__", &Packet::repr)
      .def_static("from_int", &Packet::from_int, py::arg("value"), py::arg("ts") = LMFLOW_TS_UNSET,
                  "Make a packet from an int.")
      .def_static("from_float", &Packet::from_float, py::arg("value"),
                  py::arg("ts") = LMFLOW_TS_UNSET, "Make a packet from a float.")
      .def_static("from_bool", &Packet::from_bool, py::arg("value"),
                  py::arg("ts") = LMFLOW_TS_UNSET, "Make a packet from a bool.")
      .def_static("from_str", &Packet::from_str, py::arg("value"), py::arg("ts") = LMFLOW_TS_UNSET,
                  "Make a packet from a str.")
      .def_static("from_bytes", &Packet::from_bytes, py::arg("value"),
                  py::arg("ts") = LMFLOW_TS_UNSET, "Make a packet from bytes.")
      .def_static("from_numpy", &Packet::from_numpy, py::arg("array"),
                  py::arg("ts") = LMFLOW_TS_UNSET,
                  "Adopt a numpy array without copying; it stays read-only until the final packet "
                  "reference is released")
      .def_static("from_dlpack", &Packet::from_dlpack, py::arg("obj"),
                  py::arg("ts") = LMFLOW_TS_UNSET,
                  "Adopt a DLPack tensor (or DLPack capsule) as a zero-copy LMFlowBuffer packet.")
      .def_static("from_dlpack_gpu", &Packet::from_dlpack_gpu, py::arg("obj"),
                  py::arg("ts") = LMFLOW_TS_UNSET,
                  "Adopt a contiguous host-accessible DLPack tensor as a zero-copy LMFlowGpuBuffer packet.");

  py::class_<Contract>(
      m, "Contract",
      "Kernel port contract; declare port types and required side packets in get_contract(c).")
      .def_property_readonly("num_inputs", &Contract::num_inputs)
      .def_property_readonly("num_outputs", &Contract::num_outputs)
      .def("input_id", &Contract::input_id, py::arg("tag"), py::arg("index") = 0)
      .def("output_id", &Contract::output_id, py::arg("tag"), py::arg("index") = 0)
      .def("input_name", &Contract::input_name)
      .def("output_name", &Contract::output_name)
      .def("input_set_any", &Contract::input_set_any, "Declare an input port accepts any type.")
      .def("output_set_any", &Contract::output_set_any, "Declare an output port emits any type.")
      .def("input_set_type", &Contract::input_set_type, "Declare an input port's type constraint.")
      .def("output_set_type", &Contract::output_set_type, "Declare an output port's type.")
      .def("require_side_packet", &Contract::require_side_packet,
           "Declare a required side-packet name.");

  py::class_<Context>(
      m, "Context",
      "Per-invocation context for a kernel lifecycle callback: read inputs and options, write outputs.")
      .def_property_readonly("num_inputs", &Context::num_inputs)
      .def_property_readonly("num_outputs", &Context::num_outputs)
      .def_property_readonly("node_name", &Context::node_name)
      .def_property_readonly("kernel_name", &Context::kernel_name)
      .def_property_readonly("termination_kind", &Context::termination_kind, "Immutable termination for end_run (see TerminationKind).")
      .def_property_readonly("input_timestamp", &Context::input_timestamp,
                             "The aligned timestamp of this invocation.")
      .def("input_id", &Context::input_id, py::arg("tag"), py::arg("index") = 0)
      .def("output_id", &Context::output_id, py::arg("tag"), py::arg("index") = 0)
      .def("input_index", &Context::input_index)
      .def("input_name", &Context::input_name)
      .def("output_name", &Context::output_name)
      .def("input_is_empty", &Context::input_is_empty, "Whether this input port has no packet this round.")
      .def("input_is_done", &Context::input_is_done, "Whether this input port is closed and drained.")
      .def("input", &Context::input, py::arg("index"), "Return a retained input packet at index (item zero under `batch`; does not take it).")
      .def("input_count", &Context::input_count, py::arg("index"),
           "Number of packets at this input port this call (1 normally; the batch size under the `batch` policy).")
      .def("input_at", &Context::input_at, py::arg("index"), py::arg("k"),
           "Return a retained k-th packet at this input port (iterate a batch together with input_count).")
      .def("take_input", &Context::take_input, py::arg("index"),
           "Take the input packet at index (item zero under `batch`; enables zero-copy rewrite).")
      .def("take_input_at", &Context::take_input_at, py::arg("index"), py::arg("k"),
           "Take the k-th input packet (removes it from a batch while preserving remaining order).")
      .def("emit", &Context::emit, py::arg("index"), py::arg("value"), py::arg("ts") = std::nullopt,
           "Emit a packet on output port index (defaults to the input timestamp).")
      .def("forward", &Context::forward, py::arg("in_index"), py::arg("out_index"),
           "Zero-copy forward an input packet to an output port (item zero under `batch`).")
      .def("forward_at", &Context::forward_at, py::arg("in_index"), py::arg("k"), py::arg("out_index"),
           "Zero-copy forward the k-th input packet to an output port.")
      .def("set_next_timestamp_bound", &Context::set_next_timestamp_bound)
      .def("new_buffer", &Context::new_buffer, py::arg("shape"), py::arg("dtype"),
           "Engine-side buffer allocation; returns (packet, writable numpy view) (zero-copy).")
      .def("has_option", &Context::has_option)
      .def("option_int", &Context::option_int, py::arg("key"), py::arg("default") = 0,
           "Read an int node option.")
      .def("option_float", &Context::option_float, py::arg("key"), py::arg("default") = 0.0,
           "Read a float node option.")
      .def("option_bool", &Context::option_bool, py::arg("key"), py::arg("default") = false,
           "Read a bool node option.")
      .def("option_str", &Context::option_str, py::arg("key"), py::arg("default") = "",
           "Read a str node option.")
      .def("option_int_array", &Context::option_int_array)
      .def("option_float_array", &Context::option_float_array)
      .def("options_json", &Context::options_json, "The whole options block as a raw JSON string.")
      .def("options_version", &Context::options_version,
           "Monotonically increasing active options version (0 for initial YAML options).")
      .def("require_option_int", &Context::require_option_int)
      .def("require_option_float", &Context::require_option_float)
      .def("require_option_str", &Context::require_option_str)
      .def("has_side_packet", &Context::has_side_packet)
      .def("side_packet", &Context::side_packet, "Get a retained side packet (constant input).")
      .def("log", &Context::log, py::arg("level"), py::arg("msg"), "Write an engine log line.")
      .def("set_error", &Context::set_error, "Mark this invocation as failed, with a reason.")
      .def("source_done", &Context::source_done,
           "Source kernel (0 inputs): signal it has produced all its data -- the engine stops "
           "invoking it and closes its outputs, ending the graph.")
      .def("source_yield", &Context::source_yield, py::arg("delay_seconds") = 0.0,
           "Source kernel (0 inputs): release the worker and retry after the delay.")
      .def("continue_streaming", &Context::continue_streaming,
           "Request cooperative streaming continuation: flush staged outputs now and invoke process() again on the same input slot (requires non-source node with max_in_flight == 1).")
      .def("continuation_step", &Context::continuation_step,
           "Return the 0-based continuation step counter for the active input.")
      .def("counter_add", &Context::counter_add, py::arg("name"), py::arg("delta") = 1,
           "Add to a self-reported counter (for diagnostics).");

  py::class_<Input>(m, "Input",
                    "Graph input-port handle (avoids per-packet name lookup on the hot path).")
      .def("send", &Input::send, py::arg("value"), py::arg("ts") = std::nullopt,
           "Send a packet (blocking: waits at the watermark). ts defaults to auto-increment; "
           "releases the GIL while waiting.")
      .def("try_send", &Input::try_send, py::arg("value"), py::arg("ts") = std::nullopt,
           "Non-blocking send; raises at the watermark instead of blocking.")
      .def("close", &Input::close, "Close this input port.");

  py::class_<Poller>(m, "Poller",
                     "Pull-mode output handle; iterable directly (stops when the graph ends).")
      .def("next", &Poller::next, py::arg("timeout") = std::nullopt,
           "Get the next output packet; None on normal completion, raises on cancellation or graph "
            "failure, and raises TimeoutError on timeout. "
           "Releases the GIL while waiting.")
      .def("try_next", &Poller::try_next,
           "Non-blocking get; returns None if empty or normally closed, raises on cancellation "
            "or graph failure.")
      .def("close", &Poller::close,
           "Idempotently release this local subscription. Later next/try_next calls return None. "
           "An in-flight native next keeps its handle alive until it returns; use next(timeout=...) "
           "when bounded waiting is required.");

  py::class_<KernelRunner>(m, "KernelRunner",
                           "Single-kernel test harness; does not create a Graph.")
      .def(py::init<const std::string&, std::size_t, std::size_t, const py::object&,
                    const py::dict&>(),
           py::arg("kernel"), py::arg("input_ports") = 1,
           py::arg("output_ports") = 1, py::arg("options") = py::none(),
           py::arg("side_packets") = py::dict())
       .def("initialize", &KernelRunner::initialize)
       .def("begin_run", &KernelRunner::begin_run)
      .def("update_options", &KernelRunner::update_options, py::arg("options"),
           py::arg("mode") = py::int_(static_cast<uint32_t>(LMFLOW_OPTIONS_MERGE_PATCH)),
           "Update kernel options (merge-patch or replace); invokes on_options_updated after initialize.")
      .def("options_version", &KernelRunner::options_version,
           "Return the active options version for this runner.")
      .def("__enter__", &KernelRunner::enter, py::return_value_policy::reference_internal)
      .def("__exit__", &KernelRunner::exit)
      .def("add_input", &KernelRunner::add_input, py::arg("port"), py::arg("value"),
           py::arg("ts") = std::nullopt)
      .def("process", &KernelRunner::process, py::arg("timestamp"))
      .def("wants_continue", &KernelRunner::wants_continue)
      .def("continue_process", &KernelRunner::continue_process)
      .def("try_next", &KernelRunner::try_next, py::arg("port") = 0)
      .def("end_run", &KernelRunner::end_run, py::arg("kind") = static_cast<uint32_t>(LMFLOW_TERMINATION_KIND_NORMAL),
             py::arg("error") = nullptr)
       .def("shutdown", &KernelRunner::shutdown)
       .def("cleanup_report_json", &KernelRunner::cleanup_report_json)
       .def("termination", &KernelRunner::termination);

  py::class_<Graph>(m, "Graph")
      .def(py::init<>())
      .def("init_from_yaml", &Graph::init_from_yaml)
      .def("init_from_yaml_file", &Graph::init_from_yaml_file)
      .def("set_side_packet", &Graph::set_side_packet)
      .def("update_node_options", &Graph::update_node_options, py::arg("node"),
           py::arg("options_json"), py::arg("mode") = static_cast<uint32_t>(LMFLOW_OPTIONS_MERGE_PATCH),
           py::arg("effective_ts") = std::nullopt)
      .def("node_options_json", &Graph::node_options_json, py::arg("node"))
      .def("add_poller", &Graph::add_poller, py::arg("port"),
           py::arg("observe_timestamp_bounds") = false)
      .def("observe", &Graph::observe, py::arg("port"), py::arg("fn"),
           py::arg("observe_timestamp_bounds") = false)
      .def("start", &Graph::start)
      .def("reset", &Graph::reset)
      .def("input", &Graph::input)
      .def("close_input", &Graph::close_input)
      .def("close_all_inputs", &Graph::close_all_inputs)
      .def("cancel", &Graph::cancel)
      .def("pause", &Graph::pause)
      .def("resume", &Graph::resume)
      .def("wait_done", &Graph::wait_done, py::arg("timeout") = std::nullopt)
      .def("wait_until_idle", &Graph::wait_until_idle, py::arg("timeout") = std::nullopt)
      .def("pump_step", &Graph::pump_step)
      .def("pump_steps", &Graph::pump_steps, py::arg("max_steps"),
           "Run at most max_steps delegated host callbacks or close-progress steps. "
           "Process and Close share one serial token; the budget bounds callback count, "
           "not wall-clock time or thread-pool work.")
      .def("set_wakeup_callback", &Graph::set_wakeup_callback, py::arg("callback"),
           "Install a thread-safe event-loop wakeup callback; pass None to remove it.\n\n"
           "There is only ONE slot per graph: installing again replaces the previous callback, "
           "and the notification is graph-global (\"something progressed\"), not per-port. "
           "Graph.run_async() owns this slot today. Anything else that needs waking -- an async "
           "output iterator, an async send that waits for queue space -- must go through a shared "
           "dispatcher that owns the slot and broadcasts to its waiters; calling this a second "
           "time silently displaces run_async()'s callback and the graph quietly stops advancing."
           "\n\n"
           "Before building that dispatcher, check whether you need this slot at all: to consume "
           "output, use Graph.observe(), which already supports several subscribers per port and "
           "is a separate mechanism that does not touch this slot. The trade is its own "
           "constraints -- register before start(), cannot be removed afterwards, and the callback "
           "runs inline on the dispatching worker thread with a retained packet. Reserve this slot "
           "for what has no dedicated subscription API: waiting for the run to finish, or for an "
           "input queue to drain.")
      .def("new_buffer", &Graph::new_buffer, py::arg("shape"), py::arg("dtype"))
      .def_property_readonly("state", &Graph::state)
      .def("node_count", &Graph::node_count)
      .def("node_input_port_count", &Graph::node_input_port_count, py::arg("node"))
      .def("node_stats", &Graph::node_stats, py::arg("node"))
      .def("input_queue_stats", &Graph::input_queue_stats, py::arg("node"), py::arg("port"))
      .def("to_dot_view", &Graph::to_dot_view, py::arg("view"))
      .def("to_chrome_trace", &Graph::to_chrome_trace)
      .def("last_error", &Graph::last_error)
      .def("dropped_count", &Graph::dropped_count)
      .def("counter_value", &Graph::counter_value)
      .def("_in_callback", &Graph::in_callback)
      .def("close", &Graph::close,
           "Stop the graph and release resources. Raises RuntimeError when called from a "
           "Python kernel callback, because close must wait for that callback to return.");
}
