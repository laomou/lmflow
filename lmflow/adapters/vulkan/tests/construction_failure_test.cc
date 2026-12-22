// Deterministic Vulkan Context partial-construction failure regressions.
//
// The adapter is header-only, so GNU ld's --wrap lets this test provide a fake
// Vulkan ABI and inject failures without requiring a GPU or changing production
// code. Each case verifies that every successfully created handle is destroyed
// in reverse order before the instance is released.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <vector>

#include "lmflow/vulkan.hpp"

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,  \
                   #condition);                                                \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  } while (false)

namespace {

enum class FailPoint {
  kNone,
  kCreateDevice,
  kCreateSemaphore,
  kCreateCommandPool,
  kCreateDescriptorPool,
  kMissingCounterValueEntryPoint,
  kMissingWaitSemaphoresEntryPoint,
  kDeviceWaitIdle,
};

enum class Event {
  kCreateInstance,
  kDestroyInstance,
  kCreateDevice,
  kDestroyDevice,
  kDeviceWaitIdle,
  kCreateSemaphore,
  kDestroySemaphore,
  kCreateCommandPool,
  kDestroyCommandPool,
  kCreateDescriptorPool,
  kDestroyDescriptorPool,
  kCreateShaderModule,
  kDestroyShaderModule,
  kCreateDescriptorSetLayout,
  kDestroyDescriptorSetLayout,
  kCreatePipelineLayout,
  kDestroyPipelineLayout,
  kCreatePipeline,
  kDestroyPipeline,
};

struct Counts {
  int instance_create = 0;
  int instance_destroy = 0;
  int device_create_calls = 0;
  int device_create = 0;
  int device_destroy = 0;
  int device_wait_idle = 0;
  int semaphore_create_calls = 0;
  int semaphore_create = 0;
  int semaphore_destroy = 0;
  int command_pool_create_calls = 0;
  int command_pool_create = 0;
  int command_pool_destroy = 0;
  int descriptor_pool_create_calls = 0;
  int descriptor_pool_create = 0;
  int descriptor_pool_destroy = 0;
  int shader_module_create = 0;
  int shader_module_destroy = 0;
  int descriptor_set_layout_create = 0;
  int descriptor_set_layout_destroy = 0;
  int pipeline_layout_create = 0;
  int pipeline_layout_destroy = 0;
  int pipeline_create = 0;
  int pipeline_destroy = 0;
  int proc_addr_calls = 0;
};

FailPoint g_fail = FailPoint::kNone;
Counts g_counts;
std::vector<Event> g_events;

constexpr uintptr_t kFakeInstance = 1;
constexpr uintptr_t kFakePhysicalDevice = 2;
constexpr uintptr_t kFakeDevice = 3;
constexpr uintptr_t kFakeQueue = 4;
constexpr uintptr_t kFakeSemaphore = 5;
constexpr uintptr_t kFakeCommandPool = 6;
constexpr uintptr_t kFakeDescriptorPool = 7;
constexpr uintptr_t kFakeProcAddr = 8;
uintptr_t g_next_shader_module = 100;
uintptr_t g_next_descriptor_set_layout = 200;
uintptr_t g_next_pipeline_layout = 300;
uintptr_t g_next_pipeline = 400;

template <typename T> T FakeHandle(uintptr_t &next) {
  return reinterpret_cast<T>(new uintptr_t(next++));
}

VkInstance FakeInstance() { return reinterpret_cast<VkInstance>(kFakeInstance); }
VkPhysicalDevice FakePhysicalDevice() {
  return reinterpret_cast<VkPhysicalDevice>(kFakePhysicalDevice);
}
VkDevice FakeDevice() { return reinterpret_cast<VkDevice>(kFakeDevice); }
VkQueue FakeQueue() { return reinterpret_cast<VkQueue>(kFakeQueue); }
VkSemaphore FakeSemaphore() {
  return reinterpret_cast<VkSemaphore>(kFakeSemaphore);
}
VkCommandPool FakeCommandPool() {
  return reinterpret_cast<VkCommandPool>(kFakeCommandPool);
}
VkDescriptorPool FakeDescriptorPool() {
  return reinterpret_cast<VkDescriptorPool>(kFakeDescriptorPool);
}
VkShaderModule FakeShaderModule() {
  return FakeHandle<VkShaderModule>(g_next_shader_module);
}
VkDescriptorSetLayout FakeDescriptorSetLayout() {
  return FakeHandle<VkDescriptorSetLayout>(g_next_descriptor_set_layout);
}
VkPipelineLayout FakePipelineLayout() {
  return FakeHandle<VkPipelineLayout>(g_next_pipeline_layout);
}
VkPipeline FakePipeline() {
  return FakeHandle<VkPipeline>(g_next_pipeline);
}

void Record(Event event) {
  g_events.push_back(event);
  switch (event) {
    case Event::kCreateInstance:
      ++g_counts.instance_create;
      break;
    case Event::kDestroyInstance:
      ++g_counts.instance_destroy;
      break;
    case Event::kCreateDevice:
      ++g_counts.device_create;
      break;
    case Event::kDestroyDevice:
      ++g_counts.device_destroy;
      break;
    case Event::kDeviceWaitIdle:
      ++g_counts.device_wait_idle;
      break;
    case Event::kCreateSemaphore:
      ++g_counts.semaphore_create;
      break;
    case Event::kDestroySemaphore:
      ++g_counts.semaphore_destroy;
      break;
    case Event::kCreateCommandPool:
      ++g_counts.command_pool_create;
      break;
    case Event::kDestroyCommandPool:
      ++g_counts.command_pool_destroy;
      break;
    case Event::kCreateDescriptorPool:
      ++g_counts.descriptor_pool_create;
      break;
    case Event::kDestroyDescriptorPool:
      ++g_counts.descriptor_pool_destroy;
      break;
    case Event::kCreateShaderModule:
      ++g_counts.shader_module_create;
      break;
    case Event::kDestroyShaderModule:
      ++g_counts.shader_module_destroy;
      break;
    case Event::kCreateDescriptorSetLayout:
      ++g_counts.descriptor_set_layout_create;
      break;
    case Event::kDestroyDescriptorSetLayout:
      ++g_counts.descriptor_set_layout_destroy;
      break;
    case Event::kCreatePipelineLayout:
      ++g_counts.pipeline_layout_create;
      break;
    case Event::kDestroyPipelineLayout:
      ++g_counts.pipeline_layout_destroy;
      break;
    case Event::kCreatePipeline:
      ++g_counts.pipeline_create;
      break;
    case Event::kDestroyPipeline:
      ++g_counts.pipeline_destroy;
      break;
  }
}

void Reset() {
  g_counts = Counts{};
  g_events.clear();
}

const char *EventName(Event event) {
  switch (event) {
    case Event::kCreateInstance:
      return "vkCreateInstance";
    case Event::kDestroyInstance:
      return "vkDestroyInstance";
    case Event::kCreateDevice:
      return "vkCreateDevice";
    case Event::kDestroyDevice:
      return "vkDestroyDevice";
    case Event::kDeviceWaitIdle:
      return "vkDeviceWaitIdle";
    case Event::kCreateSemaphore:
      return "vkCreateSemaphore";
    case Event::kDestroySemaphore:
      return "vkDestroySemaphore";
    case Event::kCreateCommandPool:
      return "vkCreateCommandPool";
    case Event::kDestroyCommandPool:
      return "vkDestroyCommandPool";
    case Event::kCreateDescriptorPool:
      return "vkCreateDescriptorPool";
    case Event::kDestroyDescriptorPool:
      return "vkDestroyDescriptorPool";
    case Event::kCreateShaderModule:
      return "vkCreateShaderModule";
    case Event::kDestroyShaderModule:
      return "vkDestroyShaderModule";
    case Event::kCreateDescriptorSetLayout:
      return "vkCreateDescriptorSetLayout";
    case Event::kDestroyDescriptorSetLayout:
      return "vkDestroyDescriptorSetLayout";
    case Event::kCreatePipelineLayout:
      return "vkCreatePipelineLayout";
    case Event::kDestroyPipelineLayout:
      return "vkDestroyPipelineLayout";
    case Event::kCreatePipeline:
      return "vkCreateComputePipelines";
    case Event::kDestroyPipeline:
      return "vkDestroyPipeline";
  }
  return "unknown";
}

int ExpectEvents(std::initializer_list<Event> expected) {
  const std::vector<Event> expected_events(expected);
  if (g_events == expected_events) return EXIT_SUCCESS;

  std::fprintf(stderr, "Vulkan construction event order mismatch:\n  expected:");
  for (Event event : expected_events)
    std::fprintf(stderr, " %s", EventName(event));
  std::fprintf(stderr, "\n  actual:  ");
  for (Event event : g_events)
    std::fprintf(stderr, " %s", EventName(event));
  std::fputc('\n', stderr);
  return EXIT_FAILURE;
}

template <typename F> bool Throws(F &&fn) {
  try {
    fn();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

} // namespace

extern "C" {

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateInstance(const VkInstanceCreateInfo *create_info,
                        const VkAllocationCallbacks *allocator,
                        VkInstance *instance) {
  (void)create_info;
  (void)allocator;
  *instance = FakeInstance();
  Record(Event::kCreateInstance);
  return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkEnumeratePhysicalDevices(VkInstance instance,
                                  uint32_t *physical_device_count,
                                  VkPhysicalDevice *physical_devices) {
  (void)instance;
  if (!physical_devices) {
    *physical_device_count = 1;
    return VK_SUCCESS;
  }
  physical_devices[0] = FakePhysicalDevice();
  *physical_device_count = 1;
  return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physical_device,
                                            const char *layer_name,
                                            uint32_t *property_count,
                                            VkExtensionProperties *properties) {
  (void)physical_device;
  (void)layer_name;
  (void)properties;
  if (property_count) *property_count = 0;
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkGetPhysicalDeviceProperties(VkPhysicalDevice physical_device,
                                     VkPhysicalDeviceProperties *properties) {
  (void)physical_device;
  *properties = VkPhysicalDeviceProperties{};
  properties->apiVersion = VK_API_VERSION_1_2;
  properties->deviceType = VK_PHYSICAL_DEVICE_TYPE_CPU;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice physical_device, uint32_t *queue_family_property_count,
    VkQueueFamilyProperties *queue_family_properties) {
  (void)physical_device;
  if (!queue_family_properties) {
    *queue_family_property_count = 1;
    return;
  }
  queue_family_properties[0] = VkQueueFamilyProperties{};
  queue_family_properties[0].queueFlags = VK_QUEUE_COMPUTE_BIT;
  queue_family_properties[0].queueCount = 1;
  *queue_family_property_count = 1;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkGetPhysicalDeviceFeatures2(VkPhysicalDevice physical_device,
                                    VkPhysicalDeviceFeatures2 *features) {
  (void)physical_device;
  auto *timeline = static_cast<VkPhysicalDeviceTimelineSemaphoreFeatures *>(
      features->pNext);
  if (timeline &&
      timeline->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
    timeline->timelineSemaphore = VK_TRUE;
  }
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physical_device,
    VkPhysicalDeviceMemoryProperties *memory_properties) {
  (void)physical_device;
  *memory_properties = VkPhysicalDeviceMemoryProperties{};
  memory_properties->memoryTypeCount = 1;
  memory_properties->memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  memory_properties->memoryHeapCount = 1;
  memory_properties->memoryHeaps[0].size = uint64_t{1} << 30;
  memory_properties->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateDevice(VkPhysicalDevice physical_device,
                      const VkDeviceCreateInfo *create_info,
                      const VkAllocationCallbacks *allocator, VkDevice *device) {
  (void)physical_device;
  (void)create_info;
  (void)allocator;
  ++g_counts.device_create_calls;
  if (g_fail == FailPoint::kCreateDevice) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  *device = FakeDevice();
  Record(Event::kCreateDevice);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyDevice(VkDevice device,
                       const VkAllocationCallbacks *allocator) {
  (void)device;
  (void)allocator;
  Record(Event::kDestroyDevice);
}

VKAPI_ATTR void VKAPI_CALL __wrap_vkGetDeviceQueue(VkDevice device,
                                                  uint32_t queue_family_index,
                                                  uint32_t queue_index,
                                                  VkQueue *queue) {
  (void)device;
  (void)queue_family_index;
  (void)queue_index;
  *queue = FakeQueue();
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
__wrap_vkGetDeviceProcAddr(VkDevice device, const char *name) {
  (void)device;
  ++g_counts.proc_addr_calls;
  if (g_fail == FailPoint::kMissingCounterValueEntryPoint &&
      std::strcmp(name, "vkGetSemaphoreCounterValue") == 0) {
    return nullptr;
  }
  if (g_fail == FailPoint::kMissingWaitSemaphoresEntryPoint &&
      std::strcmp(name, "vkWaitSemaphores") == 0) {
    return nullptr;
  }
  return reinterpret_cast<PFN_vkVoidFunction>(kFakeProcAddr);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkDeviceWaitIdle(VkDevice device) {
  (void)device;
  Record(Event::kDeviceWaitIdle);
  return g_fail == FailPoint::kDeviceWaitIdle ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateSemaphore(VkDevice device,
                         const VkSemaphoreCreateInfo *create_info,
                         const VkAllocationCallbacks *allocator,
                         VkSemaphore *semaphore) {
  (void)device;
  (void)create_info;
  (void)allocator;
  ++g_counts.semaphore_create_calls;
  if (g_fail == FailPoint::kCreateSemaphore) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  *semaphore = FakeSemaphore();
  Record(Event::kCreateSemaphore);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroySemaphore(VkDevice device, VkSemaphore semaphore,
                          const VkAllocationCallbacks *allocator) {
  (void)device;
  (void)semaphore;
  (void)allocator;
  Record(Event::kDestroySemaphore);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateCommandPool(VkDevice device,
                           const VkCommandPoolCreateInfo *create_info,
                           const VkAllocationCallbacks *allocator,
                           VkCommandPool *command_pool) {
  (void)device;
  (void)create_info;
  (void)allocator;
  ++g_counts.command_pool_create_calls;
  if (g_fail == FailPoint::kCreateCommandPool)
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  *command_pool = FakeCommandPool();
  Record(Event::kCreateCommandPool);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyCommandPool(VkDevice device, VkCommandPool command_pool,
                            const VkAllocationCallbacks *allocator) {
  (void)device;
  (void)command_pool;
  (void)allocator;
  Record(Event::kDestroyCommandPool);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateDescriptorPool(VkDevice device,
                              const VkDescriptorPoolCreateInfo *create_info,
                              const VkAllocationCallbacks *allocator,
                              VkDescriptorPool *descriptor_pool) {
  (void)device;
  (void)create_info;
  (void)allocator;
  ++g_counts.descriptor_pool_create_calls;
  if (g_fail == FailPoint::kCreateDescriptorPool)
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  *descriptor_pool = FakeDescriptorPool();
  Record(Event::kCreateDescriptorPool);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyDescriptorPool(VkDevice device,
                               VkDescriptorPool descriptor_pool,
                               const VkAllocationCallbacks *allocator) {
  (void)device;
  (void)descriptor_pool;
  (void)allocator;
  Record(Event::kDestroyDescriptorPool);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo *,
                            const VkAllocationCallbacks *,
                            VkShaderModule *shader_module) {
  *shader_module = FakeShaderModule();
  Record(Event::kCreateShaderModule);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyShaderModule(VkDevice, VkShaderModule shader_module,
                             const VkAllocationCallbacks *) {
  delete reinterpret_cast<uintptr_t *>(shader_module);
  Record(Event::kDestroyShaderModule);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateDescriptorSetLayout(VkDevice,
                                   const VkDescriptorSetLayoutCreateInfo *,
                                   const VkAllocationCallbacks *,
                                   VkDescriptorSetLayout *set_layout) {
  *set_layout = FakeDescriptorSetLayout();
  Record(Event::kCreateDescriptorSetLayout);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout set_layout,
                                    const VkAllocationCallbacks *) {
  delete reinterpret_cast<uintptr_t *>(set_layout);
  Record(Event::kDestroyDescriptorSetLayout);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo *,
                              const VkAllocationCallbacks *,
                              VkPipelineLayout *pipeline_layout) {
  *pipeline_layout = FakePipelineLayout();
  Record(Event::kCreatePipelineLayout);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyPipelineLayout(VkDevice, VkPipelineLayout pipeline_layout,
                               const VkAllocationCallbacks *) {
  delete reinterpret_cast<uintptr_t *>(pipeline_layout);
  Record(Event::kDestroyPipelineLayout);
}

VKAPI_ATTR VkResult VKAPI_CALL
__wrap_vkCreateComputePipelines(VkDevice, VkPipelineCache, uint32_t,
                                const VkComputePipelineCreateInfo *,
                                const VkAllocationCallbacks *,
                                VkPipeline *pipeline) {
  *pipeline = FakePipeline();
  Record(Event::kCreatePipeline);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyPipeline(VkDevice, VkPipeline pipeline,
                         const VkAllocationCallbacks *) {
  delete reinterpret_cast<uintptr_t *>(pipeline);
  Record(Event::kDestroyPipeline);
}

VKAPI_ATTR void VKAPI_CALL
__wrap_vkDestroyInstance(VkInstance instance,
                         const VkAllocationCallbacks *allocator) {
  (void)instance;
  (void)allocator;
  Record(Event::kDestroyInstance);
}

} // extern "C"

namespace {

int TestCreateDeviceFailure() {
  Reset();
  g_fail = FailPoint::kCreateDevice;
  const bool threw = Throws([] { lmflow::vk::Context::Shared(); });
  g_fail = FailPoint::kNone;
  CHECK(threw);
  CHECK(g_counts.instance_create == 1);
  CHECK(g_counts.device_create_calls == 1);
  CHECK(g_counts.device_create == 0);
  CHECK(g_counts.device_destroy == 0);
  CHECK(g_counts.instance_destroy == 1);
  CHECK(ExpectEvents({Event::kCreateInstance, Event::kDestroyInstance}) ==
        EXIT_SUCCESS);
  std::puts("vkCreateDevice failure cleanup: ok");
  return EXIT_SUCCESS;
}

int TestCreateSemaphoreFailure() {
  Reset();
  g_fail = FailPoint::kCreateSemaphore;
  const bool threw = Throws([] { lmflow::vk::Context::Shared(); });
  g_fail = FailPoint::kNone;
  CHECK(threw);
  CHECK(g_counts.instance_create == 1);
  CHECK(g_counts.device_create_calls == 1);
  CHECK(g_counts.device_create == 1);
  CHECK(g_counts.device_wait_idle == 1);
  CHECK(g_counts.device_destroy == 1);
  CHECK(g_counts.semaphore_create_calls == 1);
  CHECK(g_counts.semaphore_create == 0);
  CHECK(g_counts.semaphore_destroy == 0);
  CHECK(g_counts.command_pool_create_calls == 0);
  CHECK(g_counts.descriptor_pool_create_calls == 0);
  CHECK(g_counts.instance_destroy == 1);
  CHECK(ExpectEvents({Event::kCreateInstance, Event::kCreateDevice,
                      Event::kDeviceWaitIdle, Event::kDestroyDevice,
                      Event::kDestroyInstance}) == EXIT_SUCCESS);
  std::puts("vkCreateSemaphore failure cleanup: ok");
  return EXIT_SUCCESS;
}

int TestCreateCommandPoolFailure() {
  Reset();
  g_fail = FailPoint::kCreateCommandPool;
  const bool threw = Throws([] { lmflow::vk::Context::Shared(); });
  g_fail = FailPoint::kNone;
  CHECK(threw);
  CHECK(g_counts.instance_create == 1);
  CHECK(g_counts.device_create == 1);
  CHECK(g_counts.device_wait_idle == 1);
  CHECK(g_counts.device_destroy == 1);
  CHECK(g_counts.semaphore_create_calls == 1);
  CHECK(g_counts.semaphore_create == 1);
  CHECK(g_counts.semaphore_destroy == 1);
  CHECK(g_counts.command_pool_create_calls == 1);
  CHECK(g_counts.command_pool_create == 0);
  CHECK(g_counts.command_pool_destroy == 0);
  CHECK(g_counts.descriptor_pool_create_calls == 0);
  CHECK(g_counts.instance_destroy == 1);
  CHECK(ExpectEvents({Event::kCreateInstance, Event::kCreateDevice,
                      Event::kCreateSemaphore, Event::kDeviceWaitIdle,
                      Event::kDestroySemaphore, Event::kDestroyDevice,
                      Event::kDestroyInstance}) == EXIT_SUCCESS);
  std::puts("vkCreateCommandPool failure cleanup: ok");
  return EXIT_SUCCESS;
}

int TestCreateDescriptorPoolFailure() {
  Reset();
  g_fail = FailPoint::kCreateDescriptorPool;
  const bool threw = Throws([] { lmflow::vk::Context::Shared(); });
  g_fail = FailPoint::kNone;
  CHECK(threw);
  CHECK(g_counts.instance_create == 1);
  CHECK(g_counts.device_create == 1);
  CHECK(g_counts.device_wait_idle == 1);
  CHECK(g_counts.device_destroy == 1);
  CHECK(g_counts.semaphore_create == 1);
  CHECK(g_counts.semaphore_destroy == 1);
  CHECK(g_counts.command_pool_create_calls == 1);
  CHECK(g_counts.command_pool_create == 1);
  CHECK(g_counts.command_pool_destroy == 1);
  CHECK(g_counts.descriptor_pool_create_calls == 1);
  CHECK(g_counts.descriptor_pool_create == 0);
  CHECK(g_counts.descriptor_pool_destroy == 0);
  CHECK(g_counts.instance_destroy == 1);
  CHECK(ExpectEvents({Event::kCreateInstance, Event::kCreateDevice,
                      Event::kCreateSemaphore, Event::kCreateCommandPool,
                      Event::kDeviceWaitIdle, Event::kDestroyCommandPool,
                      Event::kDestroySemaphore, Event::kDestroyDevice,
                      Event::kDestroyInstance}) == EXIT_SUCCESS);
  std::puts("vkCreateDescriptorPool failure cleanup: ok");
  return EXIT_SUCCESS;
}

int TestProgramCacheClearWaitsForDeviceAndCanRecover() {
  Reset();
  g_fail = FailPoint::kNone;
  const auto &context = lmflow::vk::Context::Shared();
  Reset();

  const uint32_t spirv[] = {0x07230203, 0x00010000, 0};
  constexpr int kPrograms = 24;
  for (int i = 0; i < kPrograms; ++i) {
    char entry[32];
    std::snprintf(entry, sizeof entry, "cache_clear_%d", i);
    static_cast<void>(context->ProgramFor(spirv, 3, entry, 0));
  }
  const auto before = context->program_cache_stats();
  CHECK(before.programs == kPrograms);
  CHECK(before.key_bytes > 0);

  char first_entry[32];
  std::snprintf(first_entry, sizeof first_entry, "cache_clear_%d", 0);
  const VkPipeline first_pipeline =
      context->ProgramFor(spirv, 3, first_entry, 0).pipeline;
  const int creates_before_lookup = g_counts.pipeline_create;
  CHECK(context->ProgramFor(spirv, 3, first_entry, 0).pipeline ==
        first_pipeline);
  CHECK(g_counts.pipeline_create == creates_before_lookup);

  Reset();
  const auto cleared = context->ClearProgramCache();
  CHECK(cleared.programs == kPrograms);
  CHECK(cleared.key_bytes == before.key_bytes);
  CHECK(context->program_cache_stats().programs == 0);
  CHECK(context->program_cache_stats().key_bytes == 0);
  CHECK(g_counts.device_wait_idle == 1);
  CHECK(g_counts.pipeline_destroy == kPrograms);
  CHECK(g_counts.pipeline_layout_destroy == kPrograms);
  CHECK(g_counts.descriptor_set_layout_destroy == kPrograms);
  CHECK(g_counts.shader_module_destroy == kPrograms);
  CHECK(!g_events.empty());
  CHECK(g_events.front() == Event::kDeviceWaitIdle);
  for (size_t i = 1; i < g_events.size(); ++i) {
    CHECK(g_events[i] == Event::kDestroyPipeline ||
          g_events[i] == Event::kDestroyPipelineLayout ||
          g_events[i] == Event::kDestroyDescriptorSetLayout ||
          g_events[i] == Event::kDestroyShaderModule);
  }

  // A failed device wait preserves the cache and permits a later retry.
  static_cast<void>(context->ProgramFor(spirv, 3, "cache_clear_retry", 0));
  const auto retained = context->program_cache_stats();
  Reset();
  g_fail = FailPoint::kDeviceWaitIdle;
  const bool threw = Throws([&] { static_cast<void>(context->ClearProgramCache()); });
  g_fail = FailPoint::kNone;
  CHECK(threw);
  CHECK(context->program_cache_stats().programs == retained.programs);
  CHECK(context->program_cache_stats().key_bytes == retained.key_bytes);
  CHECK(g_counts.device_wait_idle == 1);
  CHECK(g_counts.pipeline_destroy == 0);
  CHECK(g_counts.pipeline_layout_destroy == 0);
  CHECK(g_counts.descriptor_set_layout_destroy == 0);
  CHECK(g_counts.shader_module_destroy == 0);
  CHECK(ExpectEvents({Event::kDeviceWaitIdle}) == EXIT_SUCCESS);

  Reset();
  const auto retried = context->ClearProgramCache();
  CHECK(retried.programs == 1 && retried.key_bytes > 0);
  CHECK(g_counts.device_wait_idle == 1);
  CHECK(g_counts.pipeline_destroy == 1);
  CHECK(g_counts.pipeline_layout_destroy == 1);
  CHECK(g_counts.descriptor_set_layout_destroy == 1);
  CHECK(g_counts.shader_module_destroy == 1);

  Reset();
  const VkPipeline replacement =
      context->ProgramFor(spirv, 3, "cache_clear_retry", 0).pipeline;
  CHECK(replacement != VK_NULL_HANDLE);
  CHECK(g_counts.shader_module_create == 1);
  CHECK(g_counts.descriptor_set_layout_create == 1);
  CHECK(g_counts.pipeline_layout_create == 1);
  CHECK(g_counts.pipeline_create == 1);
  static_cast<void>(context->ClearProgramCache());
  std::puts("program cache clear waits for device and recovers: ok");
  return EXIT_SUCCESS;
}

int TestMissingTimelineEntryPoint(FailPoint fail, const char *name,
                                  int expected_proc_addr_calls) {
  Reset();
  g_fail = fail;
  const bool threw = Throws([] { lmflow::vk::Context::Shared(); });
  g_fail = FailPoint::kNone;
  CHECK(threw);
  CHECK(g_counts.instance_create == 1);
  CHECK(g_counts.device_create == 1);
  CHECK(g_counts.device_destroy == 1);
  CHECK(g_counts.device_wait_idle == 0);
  CHECK(g_counts.proc_addr_calls == expected_proc_addr_calls);
  CHECK(g_counts.semaphore_create_calls == 0);
  CHECK(g_counts.command_pool_create_calls == 0);
  CHECK(g_counts.descriptor_pool_create_calls == 0);
  CHECK(g_counts.instance_destroy == 1);
  CHECK(ExpectEvents({Event::kCreateInstance, Event::kCreateDevice,
                      Event::kDestroyDevice, Event::kDestroyInstance}) ==
        EXIT_SUCCESS);
  std::printf("%s failure cleanup: ok\n", name);
  return EXIT_SUCCESS;
}

} // namespace

int main() {
  CHECK(TestCreateDeviceFailure() == EXIT_SUCCESS);
  CHECK(TestCreateSemaphoreFailure() == EXIT_SUCCESS);
  CHECK(TestCreateCommandPoolFailure() == EXIT_SUCCESS);
  CHECK(TestCreateDescriptorPoolFailure() == EXIT_SUCCESS);
  CHECK(TestMissingTimelineEntryPoint(
            FailPoint::kMissingCounterValueEntryPoint,
            "missing vkGetSemaphoreCounterValue", 1) == EXIT_SUCCESS);
  CHECK(TestMissingTimelineEntryPoint(FailPoint::kMissingWaitSemaphoresEntryPoint,
                                      "missing vkWaitSemaphores", 2) ==
        EXIT_SUCCESS);
  CHECK(TestProgramCacheClearWaitsForDeviceAndCanRecover() == EXIT_SUCCESS);
  std::puts("vulkan construction and program cache cleanup: ok");
  return EXIT_SUCCESS;
}
