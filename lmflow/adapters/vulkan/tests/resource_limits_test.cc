// Deterministic regressions for storage-buffer range validation (#433) and scalable
// descriptor-pool lifetime management (#435). GNU ld --wrap observes the exact Vulkan
// calls so rejection ordering and timeline-delayed pool retirement are testable without
// relying on driver-specific allocation failures.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "lmflow/vulkan.hpp"
#include "scale_spv.h"

#define CHECK(condition)                                                                   \
  do {                                                                                     \
    if (!(condition)) {                                                                    \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); \
      return EXIT_FAILURE;                                                                 \
    }                                                                                      \
  } while (false)

namespace {

struct Counts {
  int buffer_create = 0;
  int descriptor_alloc = 0;
  int descriptor_update = 0;
  int dispatch = 0;
  int submit = 0;
};

Counts g_counts;
thread_local long long g_descriptor_fail_countdown = -1;
thread_local VkResult g_descriptor_fail_result = VK_ERROR_OUT_OF_POOL_MEMORY;
thread_local bool g_override_semaphore_value = false;
thread_local uint64_t g_semaphore_value = 0;

void ResetCounts() { g_counts = Counts{}; }

int CheckNoDispatchWork() {
  CHECK(g_counts.buffer_create == 0);
  CHECK(g_counts.descriptor_alloc == 0);
  CHECK(g_counts.descriptor_update == 0);
  CHECK(g_counts.dispatch == 0);
  CHECK(g_counts.submit == 0);
  return EXIT_SUCCESS;
}

template <typename F>
bool RejectsInvalidArgument(F&& fn, std::string* message) {
  try {
    fn();
  } catch (const std::invalid_argument& error) {
    if (message) *message = error.what();
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

void CleanupImage(const std::shared_ptr<lmflow::vk::Context>& context, lmflow::vk::Image* image) {
  const uint64_t ready = image->ready();
  *image = lmflow::vk::Image{};
  context->WaitTimeline(ready);
  std::lock_guard<std::mutex> guard(context->submit_mutex());
  context->ReclaimCompletedLocked();
}

struct ScaleParams {
  float factor;
  uint32_t count;
};

int TestStorageBufferRange(const std::shared_ptr<lmflow::vk::Context>& context) {
  constexpr size_t words = sizeof(kScaleSpv) / sizeof(kScaleSpv[0]);

  // Exactly at the overridden limit must allocate and dispatch normally.
  {
    lmflow::vk::detail::ScopedStorageBufferRangeLimitForTest limit(64);
    const int64_t shape[1] = {16};
    ResetCounts();
    lmflow::vk::Image input = lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, shape);
    CHECK(input.valid());
    CHECK(g_counts.buffer_create == 1);
    const ScaleParams params{1.0f, 16};
    lmflow::vk::Image output =
        lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params, sizeof(params));
    CHECK(output.valid());
    CHECK(g_counts.descriptor_alloc == 1);
    CHECK(g_counts.descriptor_update == 1);
    CHECK(g_counts.dispatch == 1);
    CHECK(g_counts.submit == 1);
    CleanupImage(context, &output);
    CleanupImage(context, &input);
  }

  // One byte over and one whole element over must fail before any Vulkan allocation.
  {
    lmflow::vk::detail::ScopedStorageBufferRangeLimitForTest limit(64);
    const int64_t byte_over_shape[1] = {65};
    ResetCounts();
    std::string error;
    CHECK(RejectsInvalidArgument(
        [&] { (void)lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_U8, 1, byte_over_shape); },
        &error));
    CHECK(error.find("maxStorageBufferRange") != std::string::npos);
    CHECK(CheckNoDispatchWork() == EXIT_SUCCESS);

    const int64_t element_over_shape[1] = {17};
    ResetCounts();
    CHECK(RejectsInvalidArgument(
        [&] {
          (void)lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, element_over_shape);
        },
        &error));
    CHECK(error.find("maxStorageBufferRange") != std::string::npos);
    CHECK(CheckNoDispatchWork() == EXIT_SUCCESS);
  }

  // An oversized input must be rejected before Enqueue allocates its output.
  {
    lmflow::vk::Image input;
    {
      lmflow::vk::detail::ScopedStorageBufferRangeLimitForTest allow(68);
      const int64_t shape[1] = {17};
      input = lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, shape);
    }
    {
      lmflow::vk::detail::ScopedStorageBufferRangeLimitForTest deny(64);
      constexpr size_t words = sizeof(kScaleSpv) / sizeof(kScaleSpv[0]);
      const ScaleParams params{1.0f, 17};
      ResetCounts();
      std::string error;
      CHECK(RejectsInvalidArgument(
          [&] {
            (void)lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params,
                                           sizeof(params));
          },
          &error));
      CHECK(error.find("maxStorageBufferRange") != std::string::npos);
      CHECK(CheckNoDispatchWork() == EXIT_SUCCESS);
    }
    CleanupImage(context, &input);
  }

  // An oversized requested output must fail before descriptor allocation/update/dispatch.
  {
    lmflow::vk::Image input;
    {
      lmflow::vk::detail::ScopedStorageBufferRangeLimitForTest allow(64);
      const int64_t shape[1] = {16};
      input = lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, shape);
    }
    {
      lmflow::vk::detail::ScopedStorageBufferRangeLimitForTest deny(64);
      constexpr size_t words = sizeof(kScaleSpv) / sizeof(kScaleSpv[0]);
      const int64_t output_shape[1] = {17};
      lmflow::vk::DispatchSpec spec;
      spec.ndim = 1;
      spec.shape = output_shape;
      const ScaleParams params{1.0f, 17};
      ResetCounts();
      std::string error;
      CHECK(RejectsInvalidArgument(
          [&] {
            (void)lmflow::vk::Enqueue(input, spec, kScaleSpv, words, "main", &params,
                                      sizeof(params));
          },
          &error));
      CHECK(error.find("maxStorageBufferRange") != std::string::npos);
      CHECK(CheckNoDispatchWork() == EXIT_SUCCESS);
    }
    CleanupImage(context, &input);
  }

  CHECK(lmflow::vk::detail::EffectiveStorageBufferRangeLimit(123) == 123);
  return EXIT_SUCCESS;
}

int TestDescriptorPoolExactCapacityReusesPool(
    const std::shared_ptr<lmflow::vk::Context>& context) {
  constexpr size_t words = sizeof(kScaleSpv) / sizeof(kScaleSpv[0]);
  const auto initial = context->descriptor_pool_stats();
  CHECK(initial.pools == 1);
  CHECK(initial.retired_pools == 0);
  CHECK(initial.in_use == 0);
  const size_t kExactCapacity = static_cast<size_t>(initial.capacity);
  CHECK(kExactCapacity == 1024);

  const int64_t shape[1] = {1};
  lmflow::vk::Image input = lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, shape);
  const ScaleParams params{1.0f, 1};

  for (int round = 0; round < 2; ++round) {
    std::vector<lmflow::vk::Image> outputs;
    outputs.reserve(kExactCapacity);
    for (size_t i = 0; i < kExactCapacity; ++i) {
      outputs.emplace_back(
          lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params, sizeof(params)));
    }
    auto stats = context->descriptor_pool_stats();
    CHECK(stats.pools == 1);
    CHECK(stats.retired_pools == 0);
    CHECK(stats.in_use == kExactCapacity);
    CHECK(stats.capacity == initial.capacity);

    const uint64_t last_ready = outputs.back().ready();
    outputs.clear();
    context->WaitTimeline(last_ready);
    {
      std::lock_guard<std::mutex> guard(context->submit_mutex());
      context->ReclaimCompletedLocked();
    }
    stats = context->descriptor_pool_stats();
    CHECK(stats.pools == 1);
    CHECK(stats.retired_pools == 0);
    CHECK(stats.in_use == 0);
    CHECK(stats.capacity == initial.capacity);
  }

  CleanupImage(context, &input);
  return EXIT_SUCCESS;
}

int TestDescriptorPoolGrowth(const std::shared_ptr<lmflow::vk::Context>& context) {
  constexpr size_t words = sizeof(kScaleSpv) / sizeof(kScaleSpv[0]);
  constexpr size_t kHeldOutputs = 1025;
  const int64_t shape[1] = {1};
  lmflow::vk::Image input = lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, shape);
  const ScaleParams params{1.0f, 1};

  std::vector<lmflow::vk::Image> outputs;
  outputs.reserve(kHeldOutputs);
  for (size_t i = 0; i < kHeldOutputs; ++i) {
    outputs.emplace_back(
        lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params, sizeof(params)));
  }

  auto stats = context->descriptor_pool_stats();
  CHECK(stats.pools >= 2);
  CHECK(stats.retired_pools >= 1);
  CHECK(stats.in_use == kHeldOutputs);
  CHECK(stats.capacity >= kHeldOutputs);
  const uint64_t last_ready = outputs.back().ready();

  // Reset every output while the wrapped timeline still reports zero. Neither the
  // full retired pool nor any of its in-flight descriptor sets may be released yet.
  g_override_semaphore_value = true;
  g_semaphore_value = 0;
  for (auto& output : outputs) output = lmflow::vk::Image{};
  stats = context->descriptor_pool_stats();
  CHECK(stats.pools >= 2);
  CHECK(stats.retired_pools >= 1);
  CHECK(stats.in_use == kHeldOutputs);

  g_override_semaphore_value = false;
  context->WaitTimeline(last_ready);
  context->ReclaimCompletedLocked();
  stats = context->descriptor_pool_stats();
  CHECK(stats.pools == 1);
  CHECK(stats.retired_pools == 0);
  CHECK(stats.in_use == 0);

  // The surviving active pool remains usable after the old pool is destroyed.
  ResetCounts();
  lmflow::vk::Image recovered =
      lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params, sizeof(params));
  CHECK(g_counts.descriptor_alloc == 1);
  CHECK(g_counts.descriptor_update == 1);
  CHECK(g_counts.dispatch == 1);
  CHECK(g_counts.submit == 1);
  CleanupImage(context, &recovered);
  CleanupImage(context, &input);
  return EXIT_SUCCESS;
}

int TestDescriptorPoolExhaustion(const std::shared_ptr<lmflow::vk::Context>& context,
                                 VkResult injected_result) {
  constexpr size_t words = sizeof(kScaleSpv) / sizeof(kScaleSpv[0]);
  const int64_t shape[1] = {1};
  lmflow::vk::Image input = lmflow::vk::Image::Allocate(context, LMFLOW_DTYPE_F32, 1, shape);
  const ScaleParams params{1.0f, 1};

  ResetCounts();
  g_descriptor_fail_countdown = 1;
  g_descriptor_fail_result = injected_result;
  lmflow::vk::Image output =
      lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params, sizeof(params));
  CHECK(g_counts.descriptor_alloc == 1);
  CHECK(g_counts.descriptor_update == 1);
  CHECK(g_counts.dispatch == 1);
  CHECK(g_counts.submit == 1);

  auto stats = context->descriptor_pool_stats();
  CHECK(stats.pools >= 2);
  CHECK(stats.retired_pools >= 1);
  CHECK(stats.in_use == 1);
  const uint64_t ready = output.ready();

  g_override_semaphore_value = true;
  g_semaphore_value = 0;
  output = lmflow::vk::Image{};
  stats = context->descriptor_pool_stats();
  // The failed pool never owned a set, so it is safe to destroy immediately. The
  // replacement pool still owns the in-flight set and must remain alive.
  CHECK(stats.pools == 1);
  CHECK(stats.retired_pools == 0);
  CHECK(stats.in_use == 1);

  g_override_semaphore_value = false;
  context->WaitTimeline(ready);
  context->ReclaimCompletedLocked();
  stats = context->descriptor_pool_stats();
  CHECK(stats.pools == 1);
  CHECK(stats.retired_pools == 0);
  CHECK(stats.in_use == 0);

  lmflow::vk::Image recovered =
      lmflow::vk::EnqueueUnary(input, kScaleSpv, words, "main", &params, sizeof(params));
  CHECK(recovered.valid());
  CleanupImage(context, &recovered);
  CleanupImage(context, &input);
  return EXIT_SUCCESS;
}

}  // namespace

extern "C" {

VKAPI_ATTR VkResult VKAPI_CALL __real_vkCreateBuffer(VkDevice device,
                                                     const VkBufferCreateInfo* create_info,
                                                     const VkAllocationCallbacks* allocator,
                                                     VkBuffer* buffer);
VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateBuffer(VkDevice device,
                                                     const VkBufferCreateInfo* create_info,
                                                     const VkAllocationCallbacks* allocator,
                                                     VkBuffer* buffer) {
  ++g_counts.buffer_create;
  return __real_vkCreateBuffer(device, create_info, allocator, buffer);
}

VKAPI_ATTR VkResult VKAPI_CALL
__real_vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* allocate_info,
                                VkDescriptorSet* descriptor_sets);
VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* allocate_info,
                                VkDescriptorSet* descriptor_sets) {
  if (g_descriptor_fail_countdown > 0) --g_descriptor_fail_countdown;
  if (g_descriptor_fail_countdown == 0) {
    g_descriptor_fail_countdown = -1;
    return g_descriptor_fail_result;
  }
  ++g_counts.descriptor_alloc;
  return __real_vkAllocateDescriptorSets(device, allocate_info, descriptor_sets);
}

VKAPI_ATTR void VKAPI_CALL __real_vkUpdateDescriptorSets(
    VkDevice device, uint32_t descriptor_write_count, const VkWriteDescriptorSet* descriptor_writes,
    uint32_t descriptor_copy_count, const VkCopyDescriptorSet* descriptor_copies);
VKAPI_ATTR void VKAPI_CALL __wrap_vkUpdateDescriptorSets(
    VkDevice device, uint32_t descriptor_write_count, const VkWriteDescriptorSet* descriptor_writes,
    uint32_t descriptor_copy_count, const VkCopyDescriptorSet* descriptor_copies) {
  ++g_counts.descriptor_update;
  __real_vkUpdateDescriptorSets(device, descriptor_write_count, descriptor_writes,
                                descriptor_copy_count, descriptor_copies);
}

VKAPI_ATTR void VKAPI_CALL __real_vkCmdDispatch(VkCommandBuffer command_buffer,
                                                uint32_t group_count_x, uint32_t group_count_y,
                                                uint32_t group_count_z);
VKAPI_ATTR void VKAPI_CALL __wrap_vkCmdDispatch(VkCommandBuffer command_buffer,
                                                uint32_t group_count_x, uint32_t group_count_y,
                                                uint32_t group_count_z) {
  ++g_counts.dispatch;
  __real_vkCmdDispatch(command_buffer, group_count_x, group_count_y, group_count_z);
}

VKAPI_ATTR VkResult VKAPI_CALL __real_vkQueueSubmit(VkQueue queue, uint32_t submit_count,
                                                    const VkSubmitInfo* p_submits, VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkQueueSubmit(VkQueue queue, uint32_t submit_count,
                                                    const VkSubmitInfo* p_submits, VkFence fence) {
  ++g_counts.submit;
  return __real_vkQueueSubmit(queue, submit_count, p_submits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL __real_vkGetSemaphoreCounterValue(VkDevice device,
                                                                 VkSemaphore semaphore,
                                                                 uint64_t* p_value);
VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkGetSemaphoreCounterValue(VkDevice device,
                                                                 VkSemaphore semaphore,
                                                                 uint64_t* p_value) {
  if (g_override_semaphore_value) {
    *p_value = g_semaphore_value;
    return VK_SUCCESS;
  }
  return __real_vkGetSemaphoreCounterValue(device, semaphore, p_value);
}

}  // extern "C"

int main() {
  try {
    lmflow::vk::Context::Shared();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "skipping: no usable Vulkan device (%s)\n", error.what());
    return 77;
  }

  const std::shared_ptr<lmflow::vk::Context>& context = lmflow::vk::Context::Shared();
  CHECK(TestStorageBufferRange(context) == EXIT_SUCCESS);
  CHECK(TestDescriptorPoolExactCapacityReusesPool(context) == EXIT_SUCCESS);
  CHECK(TestDescriptorPoolGrowth(context) == EXIT_SUCCESS);
  CHECK(TestDescriptorPoolExhaustion(context, VK_ERROR_OUT_OF_POOL_MEMORY) == EXIT_SUCCESS);
  CHECK(TestDescriptorPoolExhaustion(context, VK_ERROR_FRAGMENTED_POOL) == EXIT_SUCCESS);
  std::puts("vulkan resource limit and descriptor pool tests passed");
  return EXIT_SUCCESS;
}
