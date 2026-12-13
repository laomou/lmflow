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
  return VK_SUCCESS;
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
  std::puts("vulkan partial construction failure cleanup: ok");
  return EXIT_SUCCESS;
}
