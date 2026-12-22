/*
 * lmflow/gpu_buffer.h — Cross-plugin zero-copy device buffer & hardware frame ABI.
 *
 * Additive on Core ABI v6 / Plugin ABI v3.
 *
 * Design principles:
 * - Zero dependency on Vulkan, OpenCL, Android NDK, CoreVideo, or FFmpeg headers:
 *   all native handles are carried as opaque pointers / uint64_t handles / POSIX FDs.
 * - Registered under the stable type name "lmflow.gpu.Buffer" via
 *   lmflow_register_type_descriptor (Core ABI v6). Multiple independent plugins
 *   register the identical (type_id, name, sizeof, alignof) idempotently and pass
 *   LMFlowGpuBuffer packets across plugin boundaries without copying pixel or tensor
 *   memory back to host RAM.
 * - Ownership: the producer attaches a refcounted owner_ctx + drop_fn to the
 *   LMFlowPacket. Downstream consumers receive a const LMFlowGpuBuffer* that stays
 *   valid for the lifetime of their LMFlowPacket reference (including fan-out).
 * - Synchronization: the producer populates sync. Consumers on the same GPU API
 *   consume the native sync handle (VkSemaphore timeline, cl_event, or sync_fd) on
 *   the GPU queue without stalling the host. Cross-API or CPU consumers call
 *   lmflow_gpu_buffer_wait(), which invokes sync.wait_fn (or polls sync_fd) without
 *   requiring the consumer to link the producer's GPU runtime.
 */

#ifndef LMFLOW_GPU_BUFFER_H
#define LMFLOW_GPU_BUFFER_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "lmflow/flow.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Contract version of LMFlowGpuBuffer. Checked via struct_size and version. */
#define LMFLOW_GPU_BUFFER_ABI_VERSION 1u

/* Canonical packet type name registered via lmflow_register_type_descriptor(). */
#define LMFLOW_GPU_BUFFER_TYPE_NAME "lmflow.gpu.Buffer"

/* Maximum number of planes (e.g., 1 for packed/tensor, 2 for NV12, 3 for I420). */
#define LMFLOW_GPU_MAX_PLANES 4u

/* Maximum number of tensor dimensions (matches LMFLOW_MAX_NDIM = 4). */
#define LMFLOW_GPU_MAX_NDIM 4u

/* Vulkan / GPU device UUID length in bytes (matches VK_UUID_SIZE = 16). */
#define LMFLOW_GPU_UUID_SIZE 16u

/* External memory handle type bitmask (aligned with VkExternalMemoryHandleTypeFlagBits). */
#define LMFLOW_GPU_EXT_MEM_OPAQUE_FD_BIT 0x00000001u
#define LMFLOW_GPU_EXT_MEM_DMA_BUF_BIT   0x00000200u
#define LMFLOW_GPU_EXT_MEM_AHB_BIT       0x00000400u

/* Native backing handle kind. */
typedef enum LMFlowGpuHandleKind {
  LMFLOW_GPU_HANDLE_NONE = 0,
  LMFLOW_GPU_HANDLE_VK_BUFFER = 1,
  LMFLOW_GPU_HANDLE_VK_IMAGE = 2,
  LMFLOW_GPU_HANDLE_AHARDWAREBUFFER = 3,
  LMFLOW_GPU_HANDLE_DMABUF = 4,
  LMFLOW_GPU_HANDLE_IOSURFACE = 5,
  LMFLOW_GPU_HANDLE_OPENCL_MEM = 6,
  LMFLOW_GPU_HANDLE_HOST_BUFFER = 7,
} LMFlowGpuHandleKind;

/* Memory residency / host-access classification. */
typedef enum LMFlowGpuMemorySpace {
  LMFLOW_GPU_MEMORY_UNKNOWN = 0,
  LMFLOW_GPU_MEMORY_DEVICE_LOCAL = 1,
  LMFLOW_GPU_MEMORY_UNIFIED = 2,
  LMFLOW_GPU_MEMORY_HOST_PINNED = 3,
} LMFlowGpuMemorySpace;

/* Synchronization primitive kind for producer -> consumer ordering. */
typedef enum LMFlowGpuSyncKind {
  LMFLOW_GPU_SYNC_NONE = 0,
  LMFLOW_GPU_SYNC_VK_TIMELINE = 1,
  LMFLOW_GPU_SYNC_FD = 2,
  LMFLOW_GPU_SYNC_OPENCL_EVENT = 3,
  LMFLOW_GPU_SYNC_CALLBACK = 4,
} LMFlowGpuSyncKind;

/* Pixel / tensor payload format. */
typedef enum LMFlowGpuFormat {
  LMFLOW_GPU_FORMAT_UNKNOWN = 0,
  LMFLOW_GPU_FORMAT_TENSOR = 1,
  LMFLOW_GPU_FORMAT_R8 = 2,
  LMFLOW_GPU_FORMAT_RGB8 = 3,
  LMFLOW_GPU_FORMAT_RGBA8 = 4,
  LMFLOW_GPU_FORMAT_BGR8 = 5,
  LMFLOW_GPU_FORMAT_BGRA8 = 6,
  LMFLOW_GPU_FORMAT_NV12 = 7,
  LMFLOW_GPU_FORMAT_NV21 = 8,
  LMFLOW_GPU_FORMAT_I420 = 9,
  LMFLOW_GPU_FORMAT_RGB_F32 = 10,
  LMFLOW_GPU_FORMAT_RGB_F16 = 11,
} LMFlowGpuFormat;

/* Memory layout for tensors and images. */
typedef enum LMFlowGpuLayout {
  LMFLOW_GPU_LAYOUT_UNKNOWN = 0,
  LMFLOW_GPU_LAYOUT_LINEAR = 1,
  LMFLOW_GPU_LAYOUT_NHWC = 2,
  LMFLOW_GPU_LAYOUT_NCHW = 3,
  LMFLOW_GPU_LAYOUT_OPTIMAL = 4,
} LMFlowGpuLayout;

/* Feature / capability bitflags on LMFlowGpuBuffer::flags. */
#define LMFLOW_GPU_FLAG_NONE            0u
#define LMFLOW_GPU_FLAG_HOST_VISIBLE    (1u << 0)
#define LMFLOW_GPU_FLAG_HOST_COHERENT   (1u << 1)
#define LMFLOW_GPU_FLAG_HOST_CACHED     (1u << 2)
#define LMFLOW_GPU_FLAG_READONLY        (1u << 3)
#define LMFLOW_GPU_FLAG_EXPORTABLE_FD   (1u << 4)
#define LMFLOW_GPU_FLAG_EXPORTABLE_AHB  (1u << 5)

/* Optional host-wait callback for synchronization. */
typedef int (*LMFlowGpuSyncWaitFn)(void* sync_ctx, uint64_t timeout_ns);

/* Optional host mapping callbacks for host-visible or mappable buffers. */
typedef int (*LMFlowGpuHostMapFn)(void* owner_ctx, void** out_ptr, size_t* out_bytes);
typedef void (*LMFlowGpuHostUnmapFn)(void* owner_ctx, void* mapped_ptr);

/*
 * Optional external memory FD exporter (e.g., vkGetMemoryFdKHR or dup(dmabuf_fd)).
 * On LMFLOW_OK, *out_fd receives a newly owned POSIX file descriptor that the
 * caller must close (or transfer ownership to vkAllocateMemory import).
 * handle_type is one of LMFLOW_GPU_EXT_MEM_*_BIT (0 lets producer pick default).
 */
typedef int (*LMFlowGpuExportFdFn)(void* owner_ctx, uint32_t handle_type, int* out_fd);

/* Per-plane geometry descriptor. */
typedef struct LMFlowGpuPlane {
  uint64_t offset;
  uint32_t stride;
  uint32_t height;
  uint64_t modifier;
} LMFlowGpuPlane;

/* Synchronization descriptor. */
typedef struct LMFlowGpuSync {
  uint32_t kind;      /* LMFlowGpuSyncKind */
  uint32_t reserved;
  /*
   * Optional host-side wait callback. Producers SHOULD populate this whenever
   * kind != LMFLOW_GPU_SYNC_NONE so consumers that do not link the producer's
   * GPU runtime (e.g., CPU fallback or another inference backend) can synchronize
   * safely via lmflow_gpu_buffer_wait().
   */
  LMFlowGpuSyncWaitFn wait_fn;
  void* sync_ctx;
  union {
    struct {
      void* device;          /* VkDevice */
      uint64_t semaphore;    /* VkSemaphore (non-dispatchable handle as uint64_t) */
      uint64_t value;        /* timeline counter value to wait for */
    } vk_timeline;
    struct {
      int fd;                /* Linux/Android sync_file fd (-1 if already signaled) */
      int reserved_fd;
    } sync_fd;
    struct {
      void* event;           /* cl_event */
    } opencl_event;
    uint64_t raw[4];
  } native;
} LMFlowGpuSync;

/* Vulkan VkBuffer backing descriptor. */
typedef struct LMFlowGpuVkBufferHandle {
  void* device;                  /* VkDevice */
  void* physical_device;         /* VkPhysicalDevice */
  void* queue;                   /* VkQueue */
  uint32_t queue_family_index;
  uint32_t memory_type_index;
  uint64_t buffer;               /* VkBuffer */
  uint64_t memory;               /* VkDeviceMemory */
  uint64_t offset;               /* byte offset within memory */
  uint64_t size;                 /* usable payload size in bytes */
  uint64_t allocation_size;      /* VkMemoryAllocateInfo::allocationSize (required for FD import) */
  uint32_t usage;                /* VkBufferUsageFlags */
  uint32_t memory_property_flags;/* VkMemoryPropertyFlags */
  uint32_t external_handle_types;/* bitmask of LMFLOW_GPU_EXT_MEM_*_BIT */
  uint32_t has_device_uuid;      /* non-zero if device_uuid is populated */
  uint8_t device_uuid[LMFLOW_GPU_UUID_SIZE];
} LMFlowGpuVkBufferHandle;

/* Vulkan VkImage backing descriptor. */
typedef struct LMFlowGpuVkImageHandle {
  void* device;                  /* VkDevice */
  void* physical_device;         /* VkPhysicalDevice */
  void* queue;                   /* VkQueue */
  uint32_t queue_family_index;
  uint32_t vk_format;            /* VkFormat */
  uint64_t image;                /* VkImage */
  uint64_t image_view;           /* VkImageView (optional, 0 if none) */
  uint64_t memory;               /* VkDeviceMemory (optional, 0 if implicit) */
  uint64_t offset;
  uint64_t allocation_size;
  uint32_t image_layout;         /* VkImageLayout */
  uint32_t usage;                /* VkImageUsageFlags */
  uint32_t external_handle_types;
  uint32_t has_device_uuid;
  uint8_t device_uuid[LMFLOW_GPU_UUID_SIZE];
} LMFlowGpuVkImageHandle;

/* Android AHardwareBuffer backing descriptor. */
typedef struct LMFlowGpuAhbHandle {
  void* ptr;                     /* AHardwareBuffer* (owned by producer packet) */
  uint32_t ahb_format;           /* AHARDWAREBUFFER_FORMAT_* */
  uint32_t stride_pixels;        /* AHardwareBuffer_Desc::stride */
  uint64_t usage;                /* AHARDWAREBUFFER_USAGE_* */
} LMFlowGpuAhbHandle;

/* Linux DMABUF / DRM PRIME backing descriptor. */
typedef struct LMFlowGpuDmabufHandle {
  int fd;                        /* primary dma-buf fd (owned by producer packet) */
  int plane_fds[LMFLOW_GPU_MAX_PLANES]; /* optional per-plane fds (-1 if unused) */
  uint32_t drm_fourcc;           /* DRM_FORMAT_* */
  uint32_t reserved;
} LMFlowGpuDmabufHandle;

/* Apple IOSurface backing descriptor. */
typedef struct LMFlowGpuIosurfaceHandle {
  void* ptr;                     /* IOSurfaceRef (retained by producer packet) */
  uint32_t pixel_format;         /* OSType / CVPixelFormatType */
  uint32_t reserved;
} LMFlowGpuIosurfaceHandle;

/* OpenCL cl_mem backing descriptor. */
typedef struct LMFlowGpuOpenclHandle {
  void* context;                 /* cl_context */
  void* command_queue;           /* cl_command_queue (optional) */
  void* mem;                     /* cl_mem */
  uint64_t offset;
  uint64_t size;
} LMFlowGpuOpenclHandle;

/* Host-pinned / zero-copy host buffer descriptor. */
typedef struct LMFlowGpuHostHandle {
  void* ptr;
  uint64_t size;
} LMFlowGpuHostHandle;

/*
 * Cross-plugin device buffer / hardware frame packet payload.
 * Stored as the custom payload of an LMFlowPacket whose type_id is
 * lmflow_type_id(LMFLOW_GPU_BUFFER_TYPE_NAME).
 */
typedef struct LMFlowGpuBuffer {
  uint32_t struct_size;          /* must be sizeof(LMFlowGpuBuffer) */
  uint32_t version;              /* must be LMFLOW_GPU_BUFFER_ABI_VERSION */
  uint32_t handle_kind;          /* LMFlowGpuHandleKind */
  uint32_t memory_space;         /* LMFlowGpuMemorySpace */
  uint32_t format;               /* LMFlowGpuFormat */
  uint32_t layout;               /* LMFlowGpuLayout */
  uint32_t flags;                /* LMFLOW_GPU_FLAG_* bitmask */
  int32_t dtype;                 /* LMFlowDType (e.g. LMFLOW_DTYPE_U8, F32, F16) */

  uint32_t width;                /* image width in pixels (0 if pure tensor) */
  uint32_t height;               /* image height in pixels (0 if pure tensor) */
  uint32_t channels;             /* channel count (0 if unknown) */
  uint32_t ndim;                 /* tensor rank (0..LMFLOW_GPU_MAX_NDIM) */
  int64_t tensor_shape[LMFLOW_GPU_MAX_NDIM];

  uint64_t byte_size;            /* total payload bytes */
  uint32_t plane_count;          /* 0..LMFLOW_GPU_MAX_PLANES */
  uint32_t reserved0;
  LMFlowGpuPlane planes[LMFLOW_GPU_MAX_PLANES];

  /* Optional direct host pointer (valid if non-NULL after sync wait). */
  void* host_ptr;
  /* Optional dynamic host map/unmap hooks (e.g., vkMapMemory / clEnqueueMapBuffer). */
  LMFlowGpuHostMapFn host_map;
  LMFlowGpuHostUnmapFn host_unmap;
  /* Optional fresh POSIX FD exporter for cross-device / cross-API zero-copy import. */
  LMFlowGpuExportFdFn export_memory_fd;

  /* Producer-private context passed to host_map, host_unmap, export_memory_fd. */
  void* owner_ctx;

  /* Synchronization metadata. */
  LMFlowGpuSync sync;

  /* Backing native handle. */
  union {
    LMFlowGpuVkBufferHandle vk_buffer;
    LMFlowGpuVkImageHandle vk_image;
    LMFlowGpuAhbHandle ahb;
    LMFlowGpuDmabufHandle dmabuf;
    LMFlowGpuIosurfaceHandle iosurface;
    LMFlowGpuOpenclHandle opencl_mem;
    LMFlowGpuHostHandle host_buffer;
    uint64_t raw[16];
  } handle;
} LMFlowGpuBuffer;

/* Zero-initialize a descriptor with struct_size and version populated. */
static inline void lmflow_gpu_buffer_init(LMFlowGpuBuffer* buf) {
  if (!buf) return;
  memset(buf, 0, sizeof(*buf));
  buf->struct_size = (uint32_t)sizeof(LMFlowGpuBuffer);
  buf->version = LMFLOW_GPU_BUFFER_ABI_VERSION;
  buf->sync.native.sync_fd.fd = -1;
}

/* Compute the deterministic FNV-1a type ID for "lmflow.gpu.Buffer". */
static inline uint64_t lmflow_gpu_buffer_type_id(void) {
  return lmflow_type_id(LMFLOW_GPU_BUFFER_TYPE_NAME);
}

/*
 * Register "lmflow.gpu.Buffer" in the runtime type registry (idempotent across
 * all plugins in the same process). Returns LMFLOW_OK on success.
 */
static inline int lmflow_gpu_buffer_register_type(void) {
#ifdef __cplusplus
  const size_t alignment = alignof(LMFlowGpuBuffer);
#else
  const size_t alignment = _Alignof(LMFlowGpuBuffer);
#endif
  return lmflow_register_type_descriptor(
      lmflow_gpu_buffer_type_id(),
      LMFLOW_GPU_BUFFER_TYPE_NAME,
      sizeof(LMFlowGpuBuffer),
      alignment);
}

/* Validate basic ABI and structural invariants of a descriptor. */
static inline int lmflow_gpu_buffer_validate(const LMFlowGpuBuffer* buf) {
  if (!buf) return LMFLOW_ERR_INVALID_ARG;
  if (buf->struct_size != (uint32_t)sizeof(LMFlowGpuBuffer)) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (buf->version != LMFLOW_GPU_BUFFER_ABI_VERSION) {
    return LMFLOW_ERR_UNSUPPORTED;
  }
  if (buf->ndim > LMFLOW_GPU_MAX_NDIM || buf->plane_count > LMFLOW_GPU_MAX_PLANES) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (buf->handle_kind == LMFLOW_GPU_HANDLE_NONE) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (buf->handle_kind == LMFLOW_GPU_HANDLE_DMABUF && buf->handle.dmabuf.fd < 0) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (buf->handle_kind == LMFLOW_GPU_HANDLE_AHARDWAREBUFFER && !buf->handle.ahb.ptr) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (buf->handle_kind == LMFLOW_GPU_HANDLE_IOSURFACE && !buf->handle.iosurface.ptr) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  return LMFLOW_OK;
}

/*
 * Export a fresh POSIX file descriptor referencing the underlying memory.
 * Caller takes ownership of *out_fd and must close it (or pass it to an API
 * that consumes ownership such as VkImportMemoryFdInfoKHR).
 */
static inline int lmflow_gpu_buffer_export_fd(const LMFlowGpuBuffer* buf,
                                              uint32_t handle_type,
                                              int* out_fd) {
  if (!buf || !out_fd) return LMFLOW_ERR_INVALID_ARG;
  *out_fd = -1;
  if (buf->export_memory_fd) {
    return buf->export_memory_fd(buf->owner_ctx, handle_type, out_fd);
  }
  return LMFLOW_ERR_UNSUPPORTED;
}

/*
 * Wait on the buffer's synchronization primitive on the host.
 * - LMFLOW_GPU_SYNC_NONE: immediate LMFLOW_OK.
 * - If sync.wait_fn is provided: invokes sync.wait_fn(sync.sync_ctx, timeout_ns)
 *   for any sync kind (including VK_TIMELINE, OPENCL_EVENT, SYNC_FD, CALLBACK).
 * - Otherwise for VK_TIMELINE / OPENCL_EVENT without wait_fn: returns
 *   LMFLOW_ERR_UNSUPPORTED so callers know a native GPU wait is required.
 */
static inline int lmflow_gpu_buffer_wait(const LMFlowGpuBuffer* buf, uint64_t timeout_ns) {
  if (!buf) return LMFLOW_ERR_INVALID_ARG;
  if (buf->sync.kind == LMFLOW_GPU_SYNC_NONE) return LMFLOW_OK;
  if (buf->sync.wait_fn) {
    return buf->sync.wait_fn(buf->sync.sync_ctx, timeout_ns);
  }
  if (buf->sync.kind == LMFLOW_GPU_SYNC_FD && buf->sync.native.sync_fd.fd < 0) {
    return LMFLOW_OK;
  }
  return LMFLOW_ERR_UNSUPPORTED;
}

/*
 * Wrap a heap-allocated LMFlowGpuBuffer in a custom LMFlowPacket value.
 * buf must stay valid until drop_fn(buf) is invoked by the runtime.
 * Returns a zero-initialized (empty) LMFlowPacket on validation/registration failure.
 */
static inline LMFlowPacket lmflow_gpu_buffer_make_packet(
    LMFlowGpuBuffer* buf,
    int64_t timestamp,
    void (*drop_fn)(void*)) {
  LMFlowPacket empty;
  memset(&empty, 0, sizeof(empty));
  empty.timestamp = LMFLOW_TS_UNSET;
  if (lmflow_gpu_buffer_validate(buf) != LMFLOW_OK || !drop_fn) {
    return empty;
  }
  if (lmflow_gpu_buffer_register_type() != LMFLOW_OK) {
    return empty;
  }
  LMFlowPacket pkt;
  pkt.payload = buf;
  pkt.type_id = lmflow_gpu_buffer_type_id();
  pkt.timestamp = timestamp;
  pkt.owner = NULL;
  pkt.drop_fn = drop_fn;
  return pkt;
}

/*
 * Borrow the immutable LMFlowGpuBuffer from an LMFlowPacket.
 * Returns NULL if pkt is NULL or does not carry a valid LMFlowGpuBuffer.
 */
static inline const LMFlowGpuBuffer* lmflow_gpu_buffer_from_packet(const LMFlowPacket* pkt) {
  if (!pkt || !pkt->payload) return NULL;
  if (pkt->type_id != lmflow_gpu_buffer_type_id()) {
    return NULL;
  }
  const LMFlowGpuBuffer* buf = (const LMFlowGpuBuffer*)pkt->payload;
  if (lmflow_gpu_buffer_validate(buf) != LMFLOW_OK) {
    return NULL;
  }
  return buf;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* LMFLOW_GPU_BUFFER_H */
