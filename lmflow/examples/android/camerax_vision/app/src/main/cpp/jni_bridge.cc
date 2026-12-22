#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>
#include <pthread.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

#include <lmflow/flow.hpp>
#include <lmflow/flow_platform_log.hpp>

#include "vision_engine.hpp"
#include "vision_kernel.hpp"

namespace {

constexpr const char* kLogTag = "LMFlowCameraX";

JavaVM* g_jvm = nullptr;
pthread_key_t g_detach_key;
bool g_detach_key_ready = false;
std::atomic<jmethodID> g_image_proxy_close_method{nullptr};

void DetachJvmOnThreadExit(void* marker) {
  if (marker != nullptr && g_jvm != nullptr) {
    g_jvm->DetachCurrentThread();
  }
}

// Attaches native worker threads to ART at most once per worker thread lifetime
// and automatically detaches them on thread exit via pthread_key_t.
JNIEnv* GetOrAttachJniEnv() {
  if (!g_jvm) return nullptr;
  JNIEnv* env = nullptr;
  const jint res = g_jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
  if (res == JNI_OK) {
    return env;
  }
  if (res == JNI_EDETACHED) {
    if (g_jvm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
      __android_log_print(ANDROID_LOG_ERROR, kLogTag, "Failed to attach worker thread to JVM");
      return nullptr;
    }
    if (g_detach_key_ready) {
      pthread_setspecific(g_detach_key, reinterpret_cast<void*>(1));
    }
    return env;
  }
  return nullptr;
}

struct ImageProxyLease {
  jobject proxy_global_ref = nullptr;
  jmethodID close_method = nullptr;
  std::shared_ptr<std::atomic<int64_t>> active_leases;
};

// Invoked by LMFlow on any worker or host thread when the last shared Packet
// referencing this CameraX ImageProxy DirectByteBuffer is dropped.
extern "C" void ReleaseImageProxyLease(void* user_data) {
  std::unique_ptr<ImageProxyLease> lease(static_cast<ImageProxyLease*>(user_data));
  if (!lease) return;

  if (lease->active_leases) {
    lease->active_leases->fetch_sub(1, std::memory_order_acq_rel);
  }

  JNIEnv* env = GetOrAttachJniEnv();
  if (!env || !lease->proxy_global_ref) return;

  if (lease->close_method) {
    env->CallVoidMethod(lease->proxy_global_ref, lease->close_method);
    if (env->ExceptionCheck()) {
      env->ExceptionDescribe();
      env->ExceptionClear();
    }
  }
  env->DeleteGlobalRef(lease->proxy_global_ref);
}

bool ValidateRgbaBufferLayout(
    jlong capacity, jint pos, jint limit,
    jint width, jint height, jint row_stride, jint pixel_stride) {
  if (capacity <= 0 || pos < 0 || limit < pos || limit > capacity) return false;
  if (width <= 0 || height <= 0 || pixel_stride < 4) return false;
  if (row_stride < static_cast<int64_t>(width) * static_cast<int64_t>(pixel_stride)) {
    return false;
  }
  const int64_t available = static_cast<int64_t>(limit) - static_cast<int64_t>(pos);
  const int64_t last_row_offset =
      static_cast<int64_t>(height - 1) * static_cast<int64_t>(row_stride);
  const int64_t last_col_offset =
      static_cast<int64_t>(width - 1) * static_cast<int64_t>(pixel_stride);
  if (last_row_offset < 0 || last_col_offset < 0) return false;
  if (last_row_offset > available - 4) return false;
  if (last_col_offset > available - 4 - last_row_offset) return false;
  return true;
}

bool CopyOverlayToBitmap(JNIEnv* env, jobject bitmap, const lmflow::Packet& pkt) {
  if (!bitmap || pkt.IsEmpty()) return false;

  LMFlowBuffer buf{};
  if (!pkt.AsBuffer(&buf) || buf.device != LMFLOW_DEVICE_CPU ||
      buf.dtype != LMFLOW_DTYPE_U8 || buf.ndim != 3 || buf.shape[2] != 4 ||
      buf.data == nullptr) {
    return false;
  }

  AndroidBitmapInfo info{};
  if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
    return false;
  }
  if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
      static_cast<int64_t>(info.width) != buf.shape[1] ||
      static_cast<int64_t>(info.height) != buf.shape[0]) {
    return false;
  }

  void* dst_pixels = nullptr;
  if (AndroidBitmap_lockPixels(env, bitmap, &dst_pixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
      !dst_pixels) {
    return false;
  }

  const auto* src = static_cast<const uint8_t*>(buf.data);
  auto* dst = static_cast<uint8_t*>(dst_pixels);
  const size_t row_bytes = static_cast<size_t>(info.width) * 4u;
  if (static_cast<uint64_t>(buf.strides[0]) == row_bytes &&
      static_cast<uint64_t>(info.stride) == row_bytes) {
    std::memcpy(dst, src, row_bytes * static_cast<size_t>(info.height));
  } else {
    for (uint32_t y = 0; y < info.height; ++y) {
      std::memcpy(
          dst + static_cast<size_t>(y) * static_cast<size_t>(info.stride),
          src + static_cast<size_t>(y) * static_cast<size_t>(buf.strides[0]),
          row_bytes);
    }
  }

  AndroidBitmap_unlockPixels(env, bitmap);
  return true;
}

lmflow_camerax::VisionEngine* FromHandle(jlong handle) {
  return reinterpret_cast<lmflow_camerax::VisionEngine*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  g_jvm = vm;
  if (pthread_key_create(&g_detach_key, DetachJvmOnThreadExit) == 0) {
    g_detach_key_ready = true;
  }

  // Bridge LMFlow Rust scheduler + C++ kernel logs straight to Android logcat.
  lmflow::InstallPlatformLogSink();
  lmflow_camerax::RegisterCameraVisionKernels();

  __android_log_print(
      ANDROID_LOG_INFO, kLogTag,
      "Loaded LMFlow CameraX JNI bridge (Core ABI v%u)",
      lmflow_kernel_abi_version());
  return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativeCreate(
    JNIEnv* env, jobject, jstring yaml_str, jclass image_proxy_class) {
  if (!yaml_str || !image_proxy_class) return 0;

  if (g_image_proxy_close_method.load(std::memory_order_acquire) == nullptr) {
    jmethodID close_mid = env->GetMethodID(image_proxy_class, "close", "()V");
    if (!close_mid) {
      if (env->ExceptionCheck()) env->ExceptionClear();
      __android_log_print(ANDROID_LOG_ERROR, kLogTag, "Unable to resolve ImageProxy.close()");
      return 0;
    }
    g_image_proxy_close_method.store(close_mid, std::memory_order_release);
  }

  const char* yaml_utf = env->GetStringUTFChars(yaml_str, nullptr);
  if (!yaml_utf) return 0;
  std::string yaml(yaml_utf);
  env->ReleaseStringUTFChars(yaml_str, yaml_utf);

  std::string error;
  auto engine = lmflow_camerax::VisionEngine::Create(yaml, &error);
  if (!engine) {
    __android_log_print(
        ANDROID_LOG_ERROR, kLogTag, "VisionEngine::Create failed: %s", error.c_str());
    return 0;
  }
  return reinterpret_cast<jlong>(engine.release());
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativeSubmitFrame(
    JNIEnv* env, jobject, jlong handle,
    jobject image_proxy, jobject direct_buffer,
    jint buffer_pos, jint buffer_limit,
    jint width, jint height, jint row_stride, jint pixel_stride,
    jlong timestamp_us) {
  auto* engine = FromHandle(handle);
  if (!engine || !image_proxy || !direct_buffer) {
    return static_cast<jint>(lmflow_camerax::SubmitStatus::kNotAdopted);
  }
  if (!engine->IsRunning()) {
    return static_cast<jint>(lmflow_camerax::SubmitStatus::kNotAdopted);
  }

  auto* base = static_cast<uint8_t*>(env->GetDirectBufferAddress(direct_buffer));
  const jlong capacity = env->GetDirectBufferCapacity(direct_buffer);
  if (!base || !ValidateRgbaBufferLayout(
                   capacity, buffer_pos, buffer_limit,
                   width, height, row_stride, pixel_stride)) {
    return static_cast<jint>(lmflow_camerax::SubmitStatus::kNotAdopted);
  }

  jmethodID close_mid = g_image_proxy_close_method.load(std::memory_order_acquire);
  if (!close_mid) {
    return static_cast<jint>(lmflow_camerax::SubmitStatus::kNotAdopted);
  }

  jobject global_proxy = env->NewGlobalRef(image_proxy);
  if (!global_proxy) {
    return static_cast<jint>(lmflow_camerax::SubmitStatus::kNotAdopted);
  }

  auto lease = std::make_unique<ImageProxyLease>();
  lease->proxy_global_ref = global_proxy;
  lease->close_method = close_mid;
  lease->active_leases = engine->active_leases();
  lease->active_leases->fetch_add(1, std::memory_order_acq_rel);

  LMFlowBuffer buf{};
  buf.data = base + buffer_pos;
  buf.ndim = 3;
  buf.shape[0] = height;
  buf.shape[1] = width;
  buf.shape[2] = 4;
  buf.strides[0] = row_stride;
  buf.strides[1] = pixel_stride;
  buf.strides[2] = 1;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  buf.reserved[0] = 0;
  buf.reserved[1] = 0;

  ImageProxyLease* raw_lease = lease.release();
  const auto status = engine->SubmitZeroCopyFrame(
      buf, static_cast<int64_t>(timestamp_us), ReleaseImageProxyLease, raw_lease);

  if (status == lmflow_camerax::SubmitStatus::kNotAdopted) {
    // Packet adoption failed before ownership transfer: unwind lease immediately.
    raw_lease->active_leases->fetch_sub(1, std::memory_order_acq_rel);
    env->DeleteGlobalRef(raw_lease->proxy_global_ref);
    delete raw_lease;
  }
  return static_cast<jint>(status);
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativePollFrame(
    JNIEnv* env, jobject, jlong handle, jobject overlay_bitmap) {
  auto* engine = FromHandle(handle);
  if (!engine) return nullptr;

  lmflow_camerax::PolledFrame frame = engine->PollLatest();
  if (frame.has_overlay && overlay_bitmap != nullptr) {
    frame.has_overlay = CopyOverlayToBitmap(env, overlay_bitmap, frame.overlay_packet);
  }
  const std::string telemetry = lmflow_camerax::VisionEngine::BuildTelemetryJson(frame);
  return env->NewStringUTF(telemetry.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativePause(
    JNIEnv*, jobject, jlong handle) {
  auto* engine = FromHandle(handle);
  if (!engine) return JNI_FALSE;
  return engine->Pause(2000) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativeResume(
    JNIEnv*, jobject, jlong handle) {
  auto* engine = FromHandle(handle);
  if (!engine) return JNI_FALSE;
  std::string err;
  if (!engine->Resume(&err)) {
    __android_log_print(
        ANDROID_LOG_ERROR, kLogTag, "VisionEngine::Resume failed: %s", err.c_str());
    return JNI_FALSE;
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativeUpdateNodeOptions(
    JNIEnv* env, jobject, jlong handle,
    jstring node_name_str, jstring options_json_str,
    jint mode, jlong effective_ts) {
  auto* engine = FromHandle(handle);
  if (!engine || !node_name_str || !options_json_str) return 0;

  const char* node_utf = env->GetStringUTFChars(node_name_str, nullptr);
  if (!node_utf) return 0;
  std::string node_name(node_utf);
  env->ReleaseStringUTFChars(node_name_str, node_utf);

  const char* json_utf = env->GetStringUTFChars(options_json_str, nullptr);
  if (!json_utf) return 0;
  std::string options_json(json_utf);
  env->ReleaseStringUTFChars(options_json_str, json_utf);

  uint64_t version = 0;
  std::string err;
  if (!engine->UpdateNodeOptions(
          node_name, options_json,
          static_cast<uint32_t>(mode),
          static_cast<int64_t>(effective_ts),
          &version, &err)) {
    __android_log_print(
        ANDROID_LOG_WARN, kLogTag,
        "VisionEngine::UpdateNodeOptions(%s) failed: %s",
        node_name.c_str(), err.c_str());
    return 0;
  }
  return static_cast<jlong>(version);
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativeNodeOptionsJson(
    JNIEnv* env, jobject, jlong handle, jstring node_name_str) {
  auto* engine = FromHandle(handle);
  if (!engine || !node_name_str) return nullptr;

  const char* node_utf = env->GetStringUTFChars(node_name_str, nullptr);
  if (!node_utf) return nullptr;
  std::string node_name(node_utf);
  env->ReleaseStringUTFChars(node_name_str, node_utf);

  std::string json;
  if (!engine->NodeOptionsJson(node_name, &json)) {
    return nullptr;
  }
  return env->NewStringUTF(json.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_dev_lmflow_camerax_LmFlowVisionEngine_nativeDestroy(
    JNIEnv*, jobject, jlong handle) {
  delete FromHandle(handle);
}
