#include <jni.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "lmflow/flow.h"
#include "lmflow/flow_platform_log.hpp"

namespace {

JavaVM* g_vm = nullptr;
jclass g_exc_cls = nullptr;
jmethodID g_exc_ctor = nullptr;
jclass g_node_stats_cls = nullptr;
jmethodID g_node_stats_ctor = nullptr;
jclass g_node_options_cls = nullptr;
jmethodID g_node_options_ctor = nullptr;
jclass g_plugin_info_cls = nullptr;
jmethodID g_plugin_info_ctor = nullptr;
jclass g_buffer_data_cls = nullptr;
jmethodID g_buffer_data_ctor = nullptr;
jclass g_string_cls = nullptr;
jmethodID g_string_utf8_ctor = nullptr;
jclass g_charset_cls = nullptr;
jobject g_utf8_charset = nullptr;
jclass g_long_cls = nullptr;
jmethodID g_long_value_of = nullptr;
jclass g_double_cls = nullptr;
jmethodID g_double_value_of = nullptr;
jclass g_bool_cls = nullptr;
jmethodID g_bool_value_of = nullptr;
jmethodID g_packet_observer_on_packet = nullptr;
jmethodID g_log_callback_on_log = nullptr;

std::mutex g_log_mu;
jobject g_log_cb_ref = nullptr;

// Detaches native worker threads automatically when they exit so attaching
// happens at most once per Rust worker thread (zero per-packet attach cost).
struct ThreadJniDetacher {
  JavaVM* vm = nullptr;
  ~ThreadJniDetacher() {
    if (vm != nullptr) {
      vm->DetachCurrentThread();
    }
  }
};

JNIEnv* GetOrAttachEnv() {
  if (g_vm == nullptr) return nullptr;
  JNIEnv* env = nullptr;
  jint rc = g_vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
  if (rc == JNI_OK && env != nullptr) {
    return env;
  }
  if (rc == JNI_EDETACHED) {
    if (g_vm->AttachCurrentThreadAsDaemon(&env, nullptr) == JNI_OK && env != nullptr) {
      thread_local ThreadJniDetacher detacher;
      detacher.vm = g_vm;
      return env;
    }
  }
  return nullptr;
}

// Standard UTF-8 -> jstring conversion that safely handles 4-byte UTF-8
// characters (emoji, CJK Ext-B) without triggering ART CheckJNI Modified-UTF-8 aborts.
jstring Utf8ToJString(JNIEnv* env, const char* data, size_t len) {
  if (data == nullptr || len == 0) {
    return env->NewStringUTF("");
  }
  bool ascii_only = true;
  for (size_t i = 0; i < len; ++i) {
    unsigned char c = static_cast<unsigned char>(data[i]);
    if (c == 0 || c >= 0x80) {
      ascii_only = false;
      break;
    }
  }
  if (ascii_only && data[len] == '\0') {
    return env->NewStringUTF(data);
  }
  if (len > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
    len = static_cast<size_t>(std::numeric_limits<jsize>::max());
  }
  jbyteArray bytes = env->NewByteArray(static_cast<jsize>(len));
  if (bytes == nullptr) return nullptr;
  env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte*>(data));
  jstring result = static_cast<jstring>(
      env->NewObject(g_string_cls, g_string_utf8_ctor, bytes, g_utf8_charset));
  env->DeleteLocalRef(bytes);
  return result;
}

jstring CStrToJString(JNIEnv* env, const char* s) {
  if (s == nullptr) return env->NewStringUTF("");
  return Utf8ToJString(env, s, std::strlen(s));
}

// Standard UTF-8 extraction from jstring (handles surrogate pairs properly via String.getBytes(UTF_8)).
std::string JStringToUtf8(JNIEnv* env, jstring jstr) {
  if (jstr == nullptr) return {};
  static jmethodID get_bytes_mid = env->GetMethodID(
      g_string_cls, "getBytes", "(Ljava/nio/charset/Charset;)[B");
  jbyteArray arr = static_cast<jbyteArray>(env->CallObjectMethod(jstr, get_bytes_mid, g_utf8_charset));
  if (env->ExceptionCheck() || arr == nullptr) {
    env->ExceptionClear();
    return {};
  }
  jsize n = env->GetArrayLength(arr);
  std::string out(static_cast<size_t>(n), '\0');
  if (n > 0) {
    env->GetByteArrayRegion(arr, 0, n, reinterpret_cast<jbyte*>(out.data()));
  }
  env->DeleteLocalRef(arr);
  return out;
}

void ThrowLmFlowException(JNIEnv* env, int32_t status, const char* fallback) {
  const char* err = lmflow_last_error();
  const char* msg = (err != nullptr && err[0] != '\0') ? err : (fallback ? fallback : "lmflow error");
  jstring jmsg = CStrToJString(env, msg);
  jthrowable exc = static_cast<jthrowable>(
      env->NewObject(g_exc_cls, g_exc_ctor, static_cast<jint>(status), jmsg));
  env->DeleteLocalRef(jmsg);
  if (exc != nullptr) {
    env->Throw(exc);
    env->DeleteLocalRef(exc);
  }
}

jlong BoxPacket(LMFlowPacket pkt) {
  auto* box = new LMFlowPacket(pkt);
  return reinterpret_cast<jlong>(box);
}

LMFlowPacket* UnboxPacket(jlong handle) {
  return reinterpret_cast<LMFlowPacket*>(handle);
}

LMFlowPacket TakeBoxedPacket(jlong handle) {
  LMFlowPacket* box = UnboxPacket(handle);
  if (box == nullptr) {
    return LMFlowPacket{};
  }
  LMFlowPacket pkt = *box;
  delete box;
  return pkt;
}

struct JniGraphHolder {
  LMFlowGraph* graph = nullptr;
  std::mutex observer_mu;
  std::vector<jobject> observer_refs;
};

JniGraphHolder* AsGraph(jlong handle) {
  return reinterpret_cast<JniGraphHolder*>(handle);
}

void JniObserverTrampoline(void* user, LMFlowPacket borrowed_pkt) {
  jobject cb = reinterpret_cast<jobject>(user);
  if (cb == nullptr) return;
  JNIEnv* env = GetOrAttachEnv();
  if (env == nullptr) return;
  // C ABI contract: observer pkt is borrowed; clone (zero-copy Arc bump) so Kotlin owns it.
  LMFlowPacket owned = lmflow_packet_clone(&borrowed_pkt);
  jlong handle = BoxPacket(owned);
  env->CallVoidMethod(cb, g_packet_observer_on_packet, handle);
  if (env->ExceptionCheck()) {
    env->ExceptionDescribe();
    env->ExceptionClear();
  }
}

void JniLogTrampoline(void* /*user*/, LMFlowLogLevel level, const char* msg) {
  jobject cb_local = nullptr;
  JNIEnv* env = GetOrAttachEnv();
  if (env == nullptr) return;
  {
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (g_log_cb_ref != nullptr) {
      cb_local = env->NewLocalRef(g_log_cb_ref);
    }
  }
  if (cb_local == nullptr) return;
  jstring jmsg = CStrToJString(env, msg ? msg : "");
  env->CallVoidMethod(cb_local, g_log_callback_on_log, static_cast<jint>(level), jmsg);
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
  }
  env->DeleteLocalRef(jmsg);
  env->DeleteLocalRef(cb_local);
}

bool ComputeContiguousBytes(const LMFlowBuffer& buf, size_t* out_bytes, bool* out_contiguous) {
  size_t elem = lmflow_dtype_size(buf.dtype);
  if (elem == 0 || buf.ndim <= 0 || buf.ndim > LMFLOW_MAX_DIMS) return false;
  size_t total_elems = 1;
  for (int32_t i = 0; i < buf.ndim; ++i) {
    if (buf.shape[i] < 0) return false;
    size_t dim = static_cast<size_t>(buf.shape[i]);
    if (dim != 0 && total_elems > std::numeric_limits<size_t>::max() / dim) return false;
    total_elems *= dim;
  }
  if (total_elems > std::numeric_limits<size_t>::max() / elem) return false;
  *out_bytes = total_elems * elem;
  int64_t expected = static_cast<int64_t>(elem);
  bool contig = true;
  for (int32_t i = buf.ndim - 1; i >= 0; --i) {
    if (buf.shape[i] > 1 && buf.strides[i] != expected) {
      contig = false;
      break;
    }
    expected *= (buf.shape[i] > 0 ? buf.shape[i] : 1);
  }
  *out_contiguous = contig;
  return true;
}

void CopyStridedToContiguous(const uint8_t* src, const LMFlowBuffer& buf, size_t elem_size,
                             int32_t dim, uint8_t** dst) {
  int64_t count = buf.shape[dim];
  int64_t stride = buf.strides[dim];
  if (dim == buf.ndim - 1) {
    if (stride == static_cast<int64_t>(elem_size)) {
      size_t row_bytes = static_cast<size_t>(count) * elem_size;
      std::memcpy(*dst, src, row_bytes);
      *dst += row_bytes;
    } else {
      for (int64_t i = 0; i < count; ++i) {
        std::memcpy(*dst, src + i * stride, elem_size);
        *dst += elem_size;
      }
    }
    return;
  }
  for (int64_t i = 0; i < count; ++i) {
    CopyStridedToContiguous(src + i * stride, buf, elem_size, dim + 1, dst);
  }
}

jobjectArray MakeStringArray(JNIEnv* env, const std::vector<std::string>& items) {
  jobjectArray arr = env->NewObjectArray(
      static_cast<jsize>(items.size()), g_string_cls, nullptr);
  if (arr == nullptr) return nullptr;
  for (size_t i = 0; i < items.size(); ++i) {
    jstring s = Utf8ToJString(env, items[i].data(), items[i].size());
    env->SetObjectArrayElement(arr, static_cast<jsize>(i), s);
    env->DeleteLocalRef(s);
  }
  return arr;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* /*reserved*/) {
  g_vm = vm;
  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK || env == nullptr) {
    return JNI_ERR;
  }

  auto load_global_class = [&](const char* name) -> jclass {
    jclass local = env->FindClass(name);
    if (local == nullptr) return nullptr;
    jclass global = static_cast<jclass>(env->NewGlobalRef(local));
    env->DeleteLocalRef(local);
    return global;
  };

  g_exc_cls = load_global_class("dev/lmflow/LmFlowException");
  g_node_stats_cls = load_global_class("dev/lmflow/NodeStats");
  g_node_options_cls = load_global_class("dev/lmflow/NodeOptions");
  g_plugin_info_cls = load_global_class("dev/lmflow/PluginInfo");
  g_buffer_data_cls = load_global_class("dev/lmflow/BufferData");
  g_string_cls = load_global_class("java/lang/String");
  g_charset_cls = load_global_class("java/nio/charset/StandardCharsets");
  g_long_cls = load_global_class("java/lang/Long");
  g_double_cls = load_global_class("java/lang/Double");
  g_bool_cls = load_global_class("java/lang/Boolean");
  jclass obs_cls = env->FindClass("dev/lmflow/PacketObserver");
  jclass log_cls = env->FindClass("dev/lmflow/LogCallback");
  if (!g_exc_cls || !g_node_stats_cls || !g_node_options_cls || !g_plugin_info_cls ||
      !g_buffer_data_cls || !g_string_cls || !g_charset_cls || !g_long_cls || !g_double_cls ||
      !g_bool_cls || !obs_cls || !log_cls) {
    return JNI_ERR;
  }

  g_exc_ctor = env->GetMethodID(g_exc_cls, "<init>", "(ILjava/lang/String;)V");
  g_node_stats_ctor = env->GetMethodID(
      g_node_stats_cls, "<init>",
      "(Ljava/lang/String;Ljava/lang/String;ZJJJJJJJJJ)V");
  g_node_options_ctor = env->GetMethodID(
      g_node_options_cls, "<init>", "(Ljava/lang/String;J)V");
  g_plugin_info_ctor = env->GetMethodID(g_plugin_info_cls, "<init>", "(II)V");
  g_buffer_data_ctor = env->GetMethodID(g_buffer_data_cls, "<init>", "([B[JI)V");
  g_string_utf8_ctor = env->GetMethodID(
      g_string_cls, "<init>", "([BLjava/nio/charset/Charset;)V");
  jfieldID utf8_fid = env->GetStaticFieldID(
      g_charset_cls, "UTF_8", "Ljava/nio/charset/Charset;");
  jobject utf8_local = env->GetStaticObjectField(g_charset_cls, utf8_fid);
  g_utf8_charset = env->NewGlobalRef(utf8_local);
  env->DeleteLocalRef(utf8_local);

  g_long_value_of = env->GetStaticMethodID(g_long_cls, "valueOf", "(J)Ljava/lang/Long;");
  g_double_value_of = env->GetStaticMethodID(g_double_cls, "valueOf", "(D)Ljava/lang/Double;");
  g_bool_value_of = env->GetStaticMethodID(g_bool_cls, "valueOf", "(Z)Ljava/lang/Boolean;");
  g_packet_observer_on_packet = env->GetMethodID(obs_cls, "onNativePacket", "(J)V");
  g_log_callback_on_log = env->GetMethodID(log_cls, "onLog", "(ILjava/lang/String;)V");
  env->DeleteLocalRef(obs_cls);
  env->DeleteLocalRef(log_cls);

  if (!g_exc_ctor || !g_node_stats_ctor || !g_node_options_ctor || !g_plugin_info_ctor ||
      !g_buffer_data_ctor || !g_string_utf8_ctor ||
      !g_utf8_charset || !g_long_value_of || !g_double_value_of || !g_bool_value_of ||
      !g_packet_observer_on_packet || !g_log_callback_on_log) {
    return JNI_ERR;
  }
  return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* /*reserved*/) {
  lmflow_set_log_callback(nullptr, nullptr);
  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK && env != nullptr) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (g_log_cb_ref != nullptr) {
      env->DeleteGlobalRef(g_log_cb_ref);
      g_log_cb_ref = nullptr;
    }
  }
}

// ---- Global / Runtime ----

JNIEXPORT jint JNICALL Java_dev_lmflow_NativeBridge_abiVersion(JNIEnv* /*env*/, jobject /*thiz*/) {
  return static_cast<jint>(lmflow_abi_version());
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_installPlatformLogSink(
    JNIEnv* /*env*/, jobject /*thiz*/) {
  {
    std::lock_guard<std::mutex> lk(g_log_mu);
    lmflow::InstallPlatformLogSink();
    if (g_log_cb_ref != nullptr) {
      if (JNIEnv* env = GetOrAttachEnv()) {
        env->DeleteGlobalRef(g_log_cb_ref);
      }
      g_log_cb_ref = nullptr;
    }
  }
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_setLogCallback(
    JNIEnv* env, jobject /*thiz*/, jobject callback) {
  std::lock_guard<std::mutex> lk(g_log_mu);
  jobject old_ref = g_log_cb_ref;
  if (callback == nullptr) {
    g_log_cb_ref = nullptr;
    lmflow_set_log_callback(nullptr, nullptr);
  } else {
    g_log_cb_ref = env->NewGlobalRef(callback);
    lmflow_set_log_callback(&JniLogTrampoline, nullptr);
  }
  if (old_ref != nullptr) {
    env->DeleteGlobalRef(old_ref);
  }
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_typeId(
    JNIEnv* env, jobject /*thiz*/, jstring jname) {
  std::string name = JStringToUtf8(env, jname);
  uint64_t tid = lmflow_type_id(name.c_str());
  if (tid == 0) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "invalid type name");
    return 0;
  }
  return static_cast<jlong>(tid);
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_typeName(
    JNIEnv* env, jobject /*thiz*/, jlong type_id) {
  return CStrToJString(env, lmflow_type_name(static_cast<uint64_t>(type_id)));
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_loadPlugin(
    JNIEnv* env, jobject /*thiz*/, jstring jpath) {
  std::string path = JStringToUtf8(env, jpath);
  LMFlowStatus st = lmflow_load_plugin(jpath != nullptr ? path.c_str() : nullptr);
  if (st != LMFLOW_OK) {
    ThrowLmFlowException(env, st, "loadPlugin failed");
  }
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_verifyPlugin(
    JNIEnv* env, jobject /*thiz*/, jstring jpath) {
  std::string path = JStringToUtf8(env, jpath);
  uint32_t plugin_abi = 0;
  uint32_t core_abi = 0;
  LMFlowStatus st = lmflow_verify_plugin(
      jpath != nullptr ? path.c_str() : nullptr, &plugin_abi, &core_abi);
  if (st != LMFLOW_OK) {
    ThrowLmFlowException(env, st, "verifyPlugin failed");
    return nullptr;
  }
  return env->NewObject(
      g_plugin_info_cls, g_plugin_info_ctor,
      static_cast<jint>(plugin_abi), static_cast<jint>(core_abi));
}

// ---- Packet ----

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetFromI64(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong value, jlong ts) {
  return BoxPacket(lmflow_packet_from_i64(static_cast<int64_t>(value), static_cast<int64_t>(ts)));
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetFromF64(
    JNIEnv* /*env*/, jobject /*thiz*/, jdouble value, jlong ts) {
  return BoxPacket(lmflow_packet_from_f64(static_cast<double>(value), static_cast<int64_t>(ts)));
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetFromBool(
    JNIEnv* /*env*/, jobject /*thiz*/, jboolean value, jlong ts) {
  return BoxPacket(lmflow_packet_from_bool(value == JNI_TRUE, static_cast<int64_t>(ts)));
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetFromString(
    JNIEnv* env, jobject /*thiz*/, jstring jval, jlong ts) {
  std::string utf8 = JStringToUtf8(env, jval);
  LMFlowPacket pkt = lmflow_packet_from_str(utf8.c_str(), static_cast<int64_t>(ts));
  if (pkt.payload == nullptr && pkt.owner == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "failed to create string packet");
    return 0;
  }
  return BoxPacket(pkt);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetFromBytes(
    JNIEnv* env, jobject /*thiz*/, jbyteArray jdata, jlong ts) {
  if (jdata == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "bytes array is null");
    return 0;
  }
  jsize len = env->GetArrayLength(jdata);
  std::vector<uint8_t> tmp(static_cast<size_t>(len));
  if (len > 0) {
    env->GetByteArrayRegion(jdata, 0, len, reinterpret_cast<jbyte*>(tmp.data()));
  }
  LMFlowPacket pkt = lmflow_packet_from_bytes(
      tmp.empty() ? reinterpret_cast<const void*>("") : tmp.data(),
      tmp.size(), static_cast<int64_t>(ts));
  return BoxPacket(pkt);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetFromBuffer(
    JNIEnv* env, jobject /*thiz*/, jbyteArray jdata, jlongArray jshape, jint dtype, jlong ts) {
  if (jdata == nullptr || jshape == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "buffer data or shape is null");
    return 0;
  }
  jsize ndim = env->GetArrayLength(jshape);
  if (ndim <= 0 || ndim > LMFLOW_MAX_DIMS) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "invalid buffer ndim");
    return 0;
  }
  int64_t shape[LMFLOW_MAX_DIMS] = {};
  static_assert(sizeof(jlong) == sizeof(int64_t), "jlong must be 64-bit");
  env->GetLongArrayRegion(jshape, 0, ndim, reinterpret_cast<jlong*>(shape));

  size_t elem = lmflow_dtype_size(static_cast<int32_t>(dtype));
  if (elem == 0) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "unknown dtype");
    return 0;
  }
  size_t expected_bytes = elem;
  for (jsize i = 0; i < ndim; ++i) {
    if (shape[i] < 0) {
      ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "negative shape dimension");
      return 0;
    }
    size_t d = static_cast<size_t>(shape[i]);
    if (d != 0 && expected_bytes > std::numeric_limits<size_t>::max() / d) {
      ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "buffer byte size overflow");
      return 0;
    }
    expected_bytes *= d;
  }
  jsize actual_bytes = env->GetArrayLength(jdata);
  if (static_cast<size_t>(actual_bytes) != expected_bytes) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "buffer byte length does not match shape * dtype");
    return 0;
  }

  LMFlowBuffer view{};
  LMFlowPacket pkt = lmflow_packet_new_buffer(
      static_cast<int32_t>(ndim), shape, static_cast<int32_t>(dtype),
      static_cast<int64_t>(ts), &view);
  if (pkt.payload == nullptr && pkt.owner == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "lmflow_packet_new_buffer failed");
    return 0;
  }
  if (actual_bytes > 0 && view.data != nullptr) {
    env->GetByteArrayRegion(jdata, 0, actual_bytes, reinterpret_cast<jbyte*>(view.data));
  }
  return BoxPacket(pkt);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetClone(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "packet is closed");
    return 0;
  }
  return BoxPacket(lmflow_packet_clone(pkt));
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_packetDrop(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt != nullptr) {
    lmflow_packet_drop(pkt);
    delete pkt;
  }
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetTimestamp(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "packet is closed");
    return 0;
  }
  return static_cast<jlong>(pkt->timestamp);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetTypeId(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "packet is closed");
    return 0;
  }
  return static_cast<jlong>(pkt->type_id);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_packetAsI64(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  int64_t val = 0;
  if (pkt == nullptr || !lmflow_packet_as_i64(pkt, &val)) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "packet is not an i64");
    return 0;
  }
  return static_cast<jlong>(val);
}

JNIEXPORT jdouble JNICALL Java_dev_lmflow_NativeBridge_packetAsF64(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  double val = 0.0;
  if (pkt == nullptr || !lmflow_packet_as_f64(pkt, &val)) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "packet is not an f64");
    return 0.0;
  }
  return static_cast<jdouble>(val);
}

JNIEXPORT jboolean JNICALL Java_dev_lmflow_NativeBridge_packetAsBool(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  bool val = false;
  if (pkt == nullptr || !lmflow_packet_as_bool(pkt, &val)) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "packet is not a bool");
    return JNI_FALSE;
  }
  return val ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_packetAsString(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  const char* str = nullptr;
  if (pkt == nullptr || !lmflow_packet_as_str(pkt, &str)) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "packet is not a string");
    return nullptr;
  }
  return CStrToJString(env, str);
}

JNIEXPORT jbyteArray JNICALL Java_dev_lmflow_NativeBridge_packetAsBytes(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  const void* ptr = nullptr;
  size_t len = 0;
  if (pkt == nullptr || !lmflow_packet_as_bytes(pkt, &ptr, &len)) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "packet is not bytes");
    return nullptr;
  }
  if (len > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "bytes packet exceeds jsize limit");
    return nullptr;
  }
  jbyteArray out = env->NewByteArray(static_cast<jsize>(len));
  if (out != nullptr && len > 0 && ptr != nullptr) {
    env->SetByteArrayRegion(out, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte*>(ptr));
  }
  return out;
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_packetAsBuffer(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  LMFlowBuffer buf{};
  if (pkt == nullptr || !lmflow_packet_as_buffer(pkt, &buf)) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "packet is not a buffer");
    return nullptr;
  }
  size_t total_bytes = 0;
  bool contiguous = false;
  if (!ComputeContiguousBytes(buf, &total_bytes, &contiguous) ||
      total_bytes > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "invalid or oversized buffer layout");
    return nullptr;
  }
  jbyteArray data_arr = env->NewByteArray(static_cast<jsize>(total_bytes));
  if (data_arr == nullptr) return nullptr;
  if (total_bytes > 0 && buf.data != nullptr) {
    if (contiguous) {
      env->SetByteArrayRegion(
          data_arr, 0, static_cast<jsize>(total_bytes),
          reinterpret_cast<const jbyte*>(buf.data));
    } else {
      std::vector<uint8_t> packed(total_bytes);
      uint8_t* dst = packed.data();
      CopyStridedToContiguous(
          static_cast<const uint8_t*>(buf.data), buf, lmflow_dtype_size(buf.dtype), 0, &dst);
      env->SetByteArrayRegion(
          data_arr, 0, static_cast<jsize>(total_bytes),
          reinterpret_cast<const jbyte*>(packed.data()));
    }
  }
  jlongArray shape_arr = env->NewLongArray(static_cast<jsize>(buf.ndim));
  if (shape_arr == nullptr) {
    env->DeleteLocalRef(data_arr);
    return nullptr;
  }
  env->SetLongArrayRegion(
      shape_arr, 0, static_cast<jsize>(buf.ndim),
      reinterpret_cast<const jlong*>(buf.shape));
  jobject result = env->NewObject(
      g_buffer_data_cls, g_buffer_data_ctor, data_arr, shape_arr, static_cast<jint>(buf.dtype));
  env->DeleteLocalRef(data_arr);
  env->DeleteLocalRef(shape_arr);
  return result;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_packetSetMetadataStr(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey, jstring jval) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  std::string key = JStringToUtf8(env, jkey);
  std::string val = JStringToUtf8(env, jval);
  LMFlowStatus st = pkt ? lmflow_packet_set_metadata_str(pkt, key.c_str(), val.c_str()) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "set metadata string failed");
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_packetSetMetadataI64(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey, jlong val) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  std::string key = JStringToUtf8(env, jkey);
  LMFlowStatus st = pkt ? lmflow_packet_set_metadata_i64(pkt, key.c_str(), static_cast<int64_t>(val)) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "set metadata i64 failed");
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_packetSetMetadataF64(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey, jdouble val) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  std::string key = JStringToUtf8(env, jkey);
  LMFlowStatus st = pkt ? lmflow_packet_set_metadata_f64(pkt, key.c_str(), static_cast<double>(val)) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "set metadata f64 failed");
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_packetSetMetadataBool(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey, jboolean val) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  std::string key = JStringToUtf8(env, jkey);
  LMFlowStatus st = pkt ? lmflow_packet_set_metadata_bool(pkt, key.c_str(), val == JNI_TRUE) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "set metadata bool failed");
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_packetMetadataStr(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) return nullptr;
  std::string key = JStringToUtf8(env, jkey);
  const char* out = nullptr;
  if (!lmflow_packet_metadata_str(pkt, key.c_str(), &out)) return nullptr;
  return CStrToJString(env, out);
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_packetMetadataI64(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) return nullptr;
  std::string key = JStringToUtf8(env, jkey);
  int64_t out = 0;
  if (!lmflow_packet_metadata_i64(pkt, key.c_str(), &out)) return nullptr;
  return env->CallStaticObjectMethod(g_long_cls, g_long_value_of, static_cast<jlong>(out));
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_packetMetadataF64(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) return nullptr;
  std::string key = JStringToUtf8(env, jkey);
  double out = 0.0;
  if (!lmflow_packet_metadata_f64(pkt, key.c_str(), &out)) return nullptr;
  return env->CallStaticObjectMethod(g_double_cls, g_double_value_of, static_cast<jdouble>(out));
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_packetMetadataBool(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jkey) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) return nullptr;
  std::string key = JStringToUtf8(env, jkey);
  bool out = false;
  if (!lmflow_packet_metadata_bool(pkt, key.c_str(), &out)) return nullptr;
  return env->CallStaticObjectMethod(g_bool_cls, g_bool_value_of, out ? JNI_TRUE : JNI_FALSE);
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_packetDebugString(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  LMFlowPacket* pkt = UnboxPacket(handle);
  if (pkt == nullptr) return env->NewStringUTF("Packet{closed}");
  return CStrToJString(env, lmflow_packet_debug_string(pkt));
}

// ---- Graph ----

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphFromYaml(
    JNIEnv* env, jobject /*thiz*/, jstring jyaml) {
  std::string yaml = JStringToUtf8(env, jyaml);
  LMFlowGraph* g = lmflow_graph_new();
  if (g == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_KERNEL, "lmflow_graph_new failed");
    return 0;
  }
  LMFlowStatus st = lmflow_graph_init_from_yaml(g, yaml.c_str());
  if (st != LMFLOW_OK) {
    ThrowLmFlowException(env, st, "lmflow_graph_init_from_yaml failed");
    lmflow_graph_free(g);
    return 0;
  }
  auto* holder = new JniGraphHolder();
  holder->graph = g;
  return reinterpret_cast<jlong>(holder);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphFromYamlFile(
    JNIEnv* env, jobject /*thiz*/, jstring jpath) {
  std::string path = JStringToUtf8(env, jpath);
  LMFlowGraph* g = lmflow_graph_new();
  if (g == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_KERNEL, "lmflow_graph_new failed");
    return 0;
  }
  LMFlowStatus st = lmflow_graph_init_from_yaml_file(g, path.c_str());
  if (st != LMFLOW_OK) {
    ThrowLmFlowException(env, st, "lmflow_graph_init_from_yaml_file failed");
    lmflow_graph_free(g);
    return 0;
  }
  auto* holder = new JniGraphHolder();
  holder->graph = g;
  return reinterpret_cast<jlong>(holder);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphFree(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* holder = AsGraph(handle);
  if (holder == nullptr) return;
  // C ABI guarantee: lmflow_graph_free stops & joins all observer callbacks before returning.
  lmflow_graph_free(holder->graph);
  {
    std::lock_guard<std::mutex> lk(holder->observer_mu);
    for (jobject ref : holder->observer_refs) {
      env->DeleteGlobalRef(ref);
    }
    holder->observer_refs.clear();
  }
  delete holder;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphStart(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_start(h->graph) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "graph start failed");
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphReset(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_reset(h->graph) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "graph reset failed");
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphUpdateNodeOptions(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jnode, jstring jjson,
    jint mode, jlong effective_ts) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "graph is closed");
    return 0;
  }
  std::string node = JStringToUtf8(env, jnode);
  std::string json = JStringToUtf8(env, jjson);
  uint64_t version = 0;
  LMFlowStatus st = lmflow_graph_update_node_options_ex(
      h->graph,
      jnode != nullptr ? node.c_str() : nullptr,
      jjson != nullptr ? json.c_str() : nullptr,
      static_cast<uint32_t>(mode),
      static_cast<int64_t>(effective_ts),
      &version);
  if (st != LMFLOW_OK) {
    ThrowLmFlowException(env, st, "updateNodeOptions failed");
    return 0;
  }
  return static_cast<jlong>(version);
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_graphNodeOptions(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jnode) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "graph is closed");
    return nullptr;
  }
  std::string node = JStringToUtf8(env, jnode);
  const char* json_ptr = nullptr;
  uint64_t version = 0;
  LMFlowStatus st = lmflow_graph_node_options_json(
      h->graph, jnode != nullptr ? node.c_str() : nullptr, &json_ptr, &version);
  if (st != LMFLOW_OK) {
    ThrowLmFlowException(env, st, "nodeOptions failed");
    return nullptr;
  }
  jstring jjson = CStrToJString(env, json_ptr != nullptr ? json_ptr : "{}");
  jobject obj = env->NewObject(
      g_node_options_cls, g_node_options_ctor, jjson, static_cast<jlong>(version));
  env->DeleteLocalRef(jjson);
  return obj;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphPause(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  if (JniGraphHolder* h = AsGraph(handle)) lmflow_graph_pause(h->graph);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphResume(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  if (JniGraphHolder* h = AsGraph(handle)) lmflow_graph_resume(h->graph);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphCancel(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  if (JniGraphHolder* h = AsGraph(handle)) lmflow_graph_cancel(h->graph);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphShutdown(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_shutdown(h->graph) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "graph shutdown failed");
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphWaitDone(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_wait_done(h->graph) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "graph waitDone failed");
}

JNIEXPORT jboolean JNICALL Java_dev_lmflow_NativeBridge_graphWaitDoneTimeout(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jlong timeout_ms) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_wait_done_timeout(h->graph, static_cast<int64_t>(timeout_ms)) : LMFLOW_ERR_STATE;
  if (st == LMFLOW_OK) return JNI_TRUE;
  if (st == LMFLOW_ERR_TIMEOUT) return JNI_FALSE;
  ThrowLmFlowException(env, st, "graph waitDoneTimeout failed");
  return JNI_FALSE;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphWaitIdle(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_wait_until_idle(h->graph) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "graph waitUntilIdle failed");
}

JNIEXPORT jboolean JNICALL Java_dev_lmflow_NativeBridge_graphWaitIdleTimeout(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jlong timeout_ms) {
  JniGraphHolder* h = AsGraph(handle);
  LMFlowStatus st = h ? lmflow_graph_wait_until_idle_timeout(h->graph, static_cast<int64_t>(timeout_ms)) : LMFLOW_ERR_STATE;
  if (st == LMFLOW_OK) return JNI_TRUE;
  if (st == LMFLOW_ERR_TIMEOUT) return JNI_FALSE;
  ThrowLmFlowException(env, st, "graph waitUntilIdleTimeout failed");
  return JNI_FALSE;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphCloseInput(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jport) {
  JniGraphHolder* h = AsGraph(handle);
  std::string port = JStringToUtf8(env, jport);
  LMFlowStatus st = h ? lmflow_graph_close_input(h->graph, port.c_str()) : LMFLOW_ERR_STATE;
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "close input failed");
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphCloseAllInputs(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  if (JniGraphHolder* h = AsGraph(handle)) lmflow_graph_close_all_inputs(h->graph);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphSetSidePacket(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jname, jlong pkt_handle) {
  LMFlowPacket pkt = TakeBoxedPacket(pkt_handle);
  JniGraphHolder* h = AsGraph(handle);
  std::string name = JStringToUtf8(env, jname);
  if (h == nullptr) {
    lmflow_packet_drop(&pkt);
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "graph is closed");
    return;
  }
  LMFlowStatus st = lmflow_graph_set_side_packet(h->graph, name.c_str(), pkt);
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "setSidePacket failed");
}

JNIEXPORT jint JNICALL Java_dev_lmflow_NativeBridge_graphState(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) return static_cast<jint>(LMFLOW_STATE_TERMINATED);
  return static_cast<jint>(lmflow_graph_state(h->graph));
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphTotalQueued(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) return 0;
  return static_cast<jlong>(lmflow_graph_total_queued(h->graph));
}

JNIEXPORT jobjectArray JNICALL Java_dev_lmflow_NativeBridge_graphInputPorts(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  std::vector<std::string> out;
  if (JniGraphHolder* h = AsGraph(handle)) {
    size_t n = lmflow_graph_num_input_ports(h->graph);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const char* s = lmflow_graph_input_port_name(h->graph, i);
      out.emplace_back(s ? s : "");
    }
  }
  return MakeStringArray(env, out);
}

JNIEXPORT jobjectArray JNICALL Java_dev_lmflow_NativeBridge_graphOutputPorts(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  std::vector<std::string> out;
  if (JniGraphHolder* h = AsGraph(handle)) {
    size_t n = lmflow_graph_num_output_ports(h->graph);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const char* s = lmflow_graph_output_port_name(h->graph, i);
      out.emplace_back(s ? s : "");
    }
  }
  return MakeStringArray(env, out);
}

JNIEXPORT jobjectArray JNICALL Java_dev_lmflow_NativeBridge_graphNodeNames(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  std::vector<std::string> out;
  if (JniGraphHolder* h = AsGraph(handle)) {
    size_t n = lmflow_graph_num_nodes(h->graph);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const char* s = lmflow_graph_node_name(h->graph, i);
      out.emplace_back(s ? s : "");
    }
  }
  return MakeStringArray(env, out);
}

JNIEXPORT jobject JNICALL Java_dev_lmflow_NativeBridge_graphNodeStats(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jint node_idx) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr || node_idx < 0) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "invalid graph or node index");
    return nullptr;
  }
  LMFlowNodeStats st{};
  st.struct_size = sizeof(st);
  if (!lmflow_graph_node_stats(h->graph, static_cast<size_t>(node_idx), &st)) {
    ThrowLmFlowException(env, LMFLOW_ERR_NOT_FOUND, "node stats unavailable");
    return nullptr;
  }
  jstring jnode = CStrToJString(env, st.node_name);
  jstring jkernel = CStrToJString(env, st.kernel_name);
  jobject obj = env->NewObject(
      g_node_stats_cls, g_node_stats_ctor,
      jnode, jkernel, st.running ? JNI_TRUE : JNI_FALSE,
      static_cast<jlong>(st.running_for_us),
      static_cast<jlong>(st.processed),
      static_cast<jlong>(st.errors),
      static_cast<jlong>(st.total_process_us),
      static_cast<jlong>(st.max_process_us),
      static_cast<jlong>(st.packets_in),
      static_cast<jlong>(st.packets_out),
      static_cast<jlong>(st.peak_queue_depth),
      static_cast<jlong>(st.queued));
  env->DeleteLocalRef(jnode);
  env->DeleteLocalRef(jkernel);
  return obj;
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphCounterValue(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jname) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) return 0;
  std::string name = JStringToUtf8(env, jname);
  return static_cast<jlong>(lmflow_graph_counter_value(h->graph, name.c_str()));
}

JNIEXPORT jobjectArray JNICALL Java_dev_lmflow_NativeBridge_graphCounterNames(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  std::vector<std::string> out;
  if (JniGraphHolder* h = AsGraph(handle)) {
    size_t n = lmflow_graph_counter_count(h->graph);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const char* s = lmflow_graph_counter_name(h->graph, i);
      out.emplace_back(s ? s : "");
    }
  }
  return MakeStringArray(env, out);
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_graphDump(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) return env->NewStringUTF("");
  return CStrToJString(env, lmflow_graph_dump(h->graph));
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_graphToDot(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jint view) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) return env->NewStringUTF("");
  return CStrToJString(env, lmflow_graph_to_dot_view(h->graph, static_cast<LMFlowDotView>(view)));
}

JNIEXPORT jstring JNICALL Java_dev_lmflow_NativeBridge_graphToChromeTrace(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) return env->NewStringUTF("");
  return CStrToJString(env, lmflow_graph_to_chrome_trace(h->graph));
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_graphObserve(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jport, jobject observer) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr || observer == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_INVALID_ARG, "graph is closed or observer is null");
    return;
  }
  std::string port = JStringToUtf8(env, jport);
  jobject cb_ref = env->NewGlobalRef(observer);
  LMFlowStatus st = lmflow_graph_observe(h->graph, port.c_str(), &JniObserverTrampoline, cb_ref);
  if (st != LMFLOW_OK) {
    env->DeleteGlobalRef(cb_ref);
    ThrowLmFlowException(env, st, "graph observe failed");
    return;
  }
  std::lock_guard<std::mutex> lk(h->observer_mu);
  h->observer_refs.push_back(cb_ref);
}

// ---- Input ----

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphInputOpen(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jport) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "graph is closed");
    return 0;
  }
  std::string port = JStringToUtf8(env, jport);
  LMFlowInput* in = lmflow_graph_input(h->graph, port.c_str());
  if (in == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_NOT_FOUND, "input port not found");
    return 0;
  }
  return reinterpret_cast<jlong>(in);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_inputSend(
    JNIEnv* env, jobject /*thiz*/, jlong in_handle, jlong pkt_handle) {
  LMFlowPacket pkt = TakeBoxedPacket(pkt_handle);
  LMFlowInput* in = reinterpret_cast<LMFlowInput*>(in_handle);
  if (in == nullptr) {
    lmflow_packet_drop(&pkt);
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "input handle is closed");
    return;
  }
  LMFlowStatus st = lmflow_input_send(in, pkt);
  if (st != LMFLOW_OK) ThrowLmFlowException(env, st, "input send failed");
}

JNIEXPORT jboolean JNICALL Java_dev_lmflow_NativeBridge_inputTrySend(
    JNIEnv* env, jobject /*thiz*/, jlong in_handle, jlong pkt_handle) {
  LMFlowPacket pkt = TakeBoxedPacket(pkt_handle);
  LMFlowInput* in = reinterpret_cast<LMFlowInput*>(in_handle);
  if (in == nullptr) {
    lmflow_packet_drop(&pkt);
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "input handle is closed");
    return JNI_FALSE;
  }
  LMFlowStatus st = lmflow_input_try_send(in, pkt);
  if (st == LMFLOW_OK) return JNI_TRUE;
  if (st == LMFLOW_ERR_WOULD_BLOCK) return JNI_FALSE;
  ThrowLmFlowException(env, st, "input trySend failed");
  return JNI_FALSE;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_inputClose(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong in_handle) {
  if (auto* in = reinterpret_cast<LMFlowInput*>(in_handle)) lmflow_input_close(in);
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_inputFree(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong in_handle) {
  if (auto* in = reinterpret_cast<LMFlowInput*>(in_handle)) lmflow_input_free(in);
}

// ---- Poller ----

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_graphAddPoller(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring jport, jint capacity, jint overflow_policy) {
  JniGraphHolder* h = AsGraph(handle);
  if (h == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "graph is closed");
    return 0;
  }
  std::string port = JStringToUtf8(env, jport);
  LMFlowPoller* poller = (capacity > 0)
      ? lmflow_graph_add_poller_bounded(
            h->graph, port.c_str(), static_cast<size_t>(capacity), static_cast<int>(overflow_policy))
      : lmflow_graph_add_poller(h->graph, port.c_str());
  if (poller == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_NOT_FOUND, "add poller failed");
    return 0;
  }
  return reinterpret_cast<jlong>(poller);
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_pollerNext(
    JNIEnv* env, jobject /*thiz*/, jlong poller_handle) {
  auto* poller = reinterpret_cast<LMFlowPoller*>(poller_handle);
  if (poller == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "poller is closed");
    return 0;
  }
  LMFlowPacket pkt{};
  LMFlowStatus st = lmflow_poller_next_status(poller, &pkt);
  if (st == LMFLOW_OK) return BoxPacket(pkt);
  if (st == LMFLOW_ERR_CLOSED || st == LMFLOW_ERR_CANCELLED) return 0;
  ThrowLmFlowException(env, st, "poller next failed");
  return 0;
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_pollerTryNext(
    JNIEnv* env, jobject /*thiz*/, jlong poller_handle) {
  auto* poller = reinterpret_cast<LMFlowPoller*>(poller_handle);
  if (poller == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "poller is closed");
    return 0;
  }
  LMFlowPacket pkt{};
  LMFlowStatus st = lmflow_poller_try_next_status(poller, &pkt);
  if (st == LMFLOW_OK) return BoxPacket(pkt);
  if (st == LMFLOW_ERR_WOULD_BLOCK || st == LMFLOW_ERR_CLOSED || st == LMFLOW_ERR_CANCELLED) return 0;
  ThrowLmFlowException(env, st, "poller tryNext failed");
  return 0;
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_pollerNextTimeout(
    JNIEnv* env, jobject /*thiz*/, jlong poller_handle, jlong timeout_ms) {
  auto* poller = reinterpret_cast<LMFlowPoller*>(poller_handle);
  if (poller == nullptr) {
    ThrowLmFlowException(env, LMFLOW_ERR_STATE, "poller is closed");
    return 0;
  }
  LMFlowPacket pkt{};
  LMFlowStatus st = lmflow_poller_next_timeout(poller, &pkt, static_cast<int64_t>(timeout_ms));
  if (st == LMFLOW_OK) return BoxPacket(pkt);
  if (st == LMFLOW_ERR_TIMEOUT || st == LMFLOW_ERR_CLOSED || st == LMFLOW_ERR_CANCELLED) return 0;
  ThrowLmFlowException(env, st, "poller nextTimeout failed");
  return 0;
}

JNIEXPORT jlong JNICALL Java_dev_lmflow_NativeBridge_pollerDroppedCount(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong poller_handle) {
  auto* poller = reinterpret_cast<LMFlowPoller*>(poller_handle);
  return poller ? static_cast<jlong>(lmflow_poller_dropped_count(poller)) : 0;
}

JNIEXPORT void JNICALL Java_dev_lmflow_NativeBridge_pollerFree(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong poller_handle) {
  if (auto* poller = reinterpret_cast<LMFlowPoller*>(poller_handle)) lmflow_poller_free(poller);
}

}  // extern "C"
