#include "lmflow/flow.h"
#include "lmflow/plugin.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* This file is compiled as C, not C++. It exercises the public headers and the
 * real native callback ABI instead of reinterpreting Rust vtables in a test. */

static LMFlowKernelVTable fixture;
static int64_t fixture_events[64];
static size_t fixture_event_count;
static int fixture_initialized;
static int fixture_shutdown;
static int fixture_destroyed;
static int64_t fixture_process_call_timestamp;
static int64_t fixture_process_input_timestamp;

static void event(int64_t code) {
  if (fixture_event_count < sizeof(fixture_events) / sizeof(fixture_events[0])) {
    fixture_events[fixture_event_count++] = code;
  }
}

static void *fixture_create(void *factory) {
  (void)factory;
  fixture_initialized = 0;
  fixture_shutdown = 0;
  fixture_destroyed = 0;
  fixture_event_count = 0;
  fixture_process_call_timestamp = LMFLOW_TS_UNSET;
  fixture_process_input_timestamp = LMFLOW_TS_UNSET;
  return calloc(1, sizeof(int));
}

static void fixture_get_contract(void *factory, LMFlowContract *contract) {
  (void)factory;
  lmflow_contract_output_set_type(contract, 0, LMFLOW_TYPE_I64);
}

static LMFlowStatus fixture_initialize(void *self, LMFlowContext *ctx) {
  (void)self;
  ++fixture_initialized;
  event(1);
  lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(11, LMFLOW_TS_UNSET));
  return LMFLOW_OK;
}

static LMFlowStatus fixture_begin(void *self, LMFlowContext *ctx) {
  (void)self;
  event(2);
  lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(12, LMFLOW_TS_UNSET));
  return LMFLOW_OK;
}

static LMFlowStatus fixture_process(void *self, LMFlowContext *ctx) {
  (void)self;
  fixture_process_call_timestamp = lmflow_ctx_input_timestamp(ctx);
  fixture_process_input_timestamp = lmflow_ctx_input(ctx, 0).timestamp;
  event(3);
  lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(13, LMFLOW_TS_UNSET));
  lmflow_ctx_source_done(ctx);
  return LMFLOW_OK;
}

static LMFlowStatus fixture_end(void *self, LMFlowContext *ctx, uint32_t kind,
                                const char *error) {
  (void)self;
  event(4);
  lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(15, LMFLOW_TS_POST_STREAM));
  if (kind == LMFLOW_TERMINATION_ERROR) {
    if (error == NULL || strcmp(error, "primary failure") != 0) return LMFLOW_ERR_KERNEL;
  } else if (error != NULL) {
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static LMFlowStatus fixture_shutdown_cb(void *self, LMFlowContext *ctx) {
  (void)self;
  ++fixture_shutdown;
  event(5);
  /* Shutdown output is legal to stage but must be discarded by the host. */
  lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(14, LMFLOW_TS_UNSET));
  lmflow_ctx_set_error(ctx, "shutdown failed");
  return LMFLOW_ERR_KERNEL;
}

static void fixture_destroy(void *self) {
  ++fixture_destroyed;
  event(6);
  free(self);
}

LMFlowStatus lmflow_c_fixture_register(const char *name) {
  fixture.create = fixture_create;
  fixture.get_contract = fixture_get_contract;
  fixture.initialize = fixture_initialize;
  fixture.begin_run = fixture_begin;
  fixture.process = fixture_process;
  fixture.end_run = fixture_end;
  fixture.shutdown = fixture_shutdown_cb;
  fixture.destroy = fixture_destroy;
  return lmflow_register_kernel_with_language(
      name, &fixture, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}

void lmflow_c_fixture_events(int64_t *out, size_t capacity, size_t *count) {
  size_t n = fixture_event_count < capacity ? fixture_event_count : capacity;
  if (out != NULL) memcpy(out, fixture_events, n * sizeof(fixture_events[0]));
  *count = n;
}

void lmflow_c_fixture_process_timestamps(int64_t *call_timestamp,
                                            int64_t *input_timestamp) {
  *call_timestamp = fixture_process_call_timestamp;
  *input_timestamp = fixture_process_input_timestamp;
}

int lmflow_c_fixture_instance_counts(int *initialized, int *shutdown, int *destroyed) {
  *initialized = fixture_initialized;
  *shutdown = fixture_shutdown;
  *destroyed = fixture_destroyed;
  return (int)fixture_event_count;
}

LMFlowStatus lmflow_c_fixture_self_test(void) {
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket packet = {0};
  uint32_t kind = 99;
  const char *error = NULL;
  const char *report;
  int64_t value = 0;
  int initialized = 0, shutdown_count = 0, destroyed = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(lmflow_c_fixture_register("c-fixture-self-test") == LMFLOW_OK);
  runner = lmflow_kernel_runner_new("c-fixture-self-test", 0, 1);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_begin_run(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_begin_run(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_OK);

  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 11);
  lmflow_packet_drop(&packet);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 12);
  lmflow_packet_drop(&packet);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 13);
  lmflow_packet_drop(&packet);

  CHECK(lmflow_kernel_runner_end_run(
            runner, LMFLOW_TERMINATION_ERROR, "primary failure") == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_termination(runner, &kind, &error) == LMFLOW_OK);
  CHECK(kind == LMFLOW_TERMINATION_ERROR);
  CHECK(error != NULL && strcmp(error, "primary failure") == 0);
  /* A later attempt cannot rewrite the immutable termination. */
  CHECK(lmflow_kernel_runner_end_run(runner, LMFLOW_TERMINATION_NORMAL, NULL) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_termination(runner, &kind, &error) == LMFLOW_OK);
  CHECK(kind == LMFLOW_TERMINATION_ERROR);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 15);
  lmflow_packet_drop(&packet);

  CHECK(lmflow_kernel_runner_begin_run(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_termination(runner, &kind, &error) == LMFLOW_ERR_WOULD_BLOCK);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 12);
  lmflow_packet_drop(&packet);
  CHECK(lmflow_kernel_runner_end_run(runner, LMFLOW_TERMINATION_CANCELLED, NULL) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_termination(runner, &kind, &error) == LMFLOW_OK);
  CHECK(kind == LMFLOW_TERMINATION_CANCELLED);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 15);
  lmflow_packet_drop(&packet);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_ERR_KERNEL);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_ERR_KERNEL);
  report = lmflow_kernel_runner_cleanup_report_json(runner);
  CHECK(report != NULL && strstr(report, "\"phase\":\"shutdown\"") != NULL);
  CHECK(strstr(report, "shutdown failed") != NULL);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_ERR_WOULD_BLOCK);
  lmflow_kernel_runner_free(runner);
  CHECK(lmflow_c_fixture_instance_counts(&initialized, &shutdown_count, &destroyed) == 8);
  CHECK(initialized == 1 && shutdown_count == 1 && destroyed == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

/* Packet drop must detach and clear the caller's struct before invoking either
 * an external drop_fn or the final adopted-buffer release_fn.  The callbacks
 * below only reenter after observing an empty packet so a regression fails with
 * a normal assertion instead of cascading into a double free. */
static int packet_is_empty(const LMFlowPacket *packet) {
  return packet->payload == NULL && packet->type_id == 0 &&
         packet->timestamp == LMFLOW_TS_UNSET && packet->owner == NULL &&
         packet->drop_fn == NULL;
}

typedef struct {
  LMFlowPacket *packet;
  LMFlowKernelRunner *runner;
  int calls;
  int saw_empty;
  int reentered;
  int runner_reentered;
  LMFlowStatus runner_status;
  int stage_input;
  int stage_reentered;
  LMFlowStatus stage_status;
  int trigger_error;
  LMFlowStatus error_status;
  LMFlowPacket staged;
  unsigned char bytes[4];
} ExternalDropState;

static ExternalDropState *external_drop_state;

static void external_drop_reentered(ExternalDropState *state) {
  ++state->calls;
  state->saw_empty = state->packet != NULL && packet_is_empty(state->packet);
  if (state->saw_empty) {
    state->reentered = 1;
    lmflow_packet_drop(state->packet);
  }
  if (state->runner != NULL) {
    uint32_t kind = 99;
    const char *error = NULL;
    state->runner_status = lmflow_kernel_runner_termination(
        state->runner, &kind, &error);
    state->runner_reentered = 1;
  }
  if (state->stage_input) {
    state->staged = lmflow_packet_from_i64(9, LMFLOW_TS_UNSET);
    state->stage_status = lmflow_kernel_runner_add_input(
        state->runner, 0, state->staged);
    state->stage_reentered = 1;
  }
  if (state->trigger_error && state->runner != NULL) {
    /* Trigger an unrelated FFI error inside the release callback to verify
     * failing outer runner calls preserve their own last_error message. */
    state->error_status =
        lmflow_kernel_runner_set_options_json(state->runner, "{not-json");
  }
}

static void external_drop_reentrant(void *payload) {
  external_drop_reentered(external_drop_state);
  free(payload);
}

static void process_adopted_release(void *user_data) {
  external_drop_reentered((ExternalDropState *)user_data);
}

LMFlowStatus lmflow_c_fixture_packet_drop_external_reentrant_test(void) {
  LMFlowPacket packet;
  ExternalDropState state = {0};
  int *payload = malloc(sizeof(*payload));

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(payload != NULL);
  *payload = 42;
  state.packet = &packet;
  external_drop_state = &state;
  packet.payload = payload;
  packet.type_id = 42;
  packet.timestamp = 123;
  packet.owner = NULL;
  packet.drop_fn = external_drop_reentrant;

  lmflow_packet_drop(&packet);
  external_drop_state = NULL;

  CHECK(state.calls == 1);
  CHECK(state.saw_empty);
  CHECK(state.reentered);
  CHECK(packet_is_empty(&packet));
  lmflow_packet_drop(&packet);
  CHECK(state.calls == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  external_drop_state = NULL;
  if (payload != NULL && state.calls == 0) free(payload);
  return LMFLOW_ERR_KERNEL;
}

typedef struct {
  LMFlowPacket *packet;
  int calls;
  int saw_empty;
  int reentered;
  unsigned char bytes[4];
} AdoptedReleaseState;

static void adopted_release_reentrant(void *user_data) {
  AdoptedReleaseState *state = (AdoptedReleaseState *)user_data;
  ++state->calls;
  state->saw_empty = packet_is_empty(state->packet);
  if (state->saw_empty) {
    state->reentered = 1;
    lmflow_packet_drop(state->packet);
  }
}

LMFlowStatus lmflow_c_fixture_packet_drop_adopted_reentrant_test(void) {
  LMFlowPacket packet;
  LMFlowBuffer buffer = {0};
  AdoptedReleaseState state = {0};

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  state.packet = &packet;
  buffer.data = state.bytes;
  buffer.ndim = 1;
  buffer.shape[0] = 4;
  buffer.strides[0] = 1;
  buffer.dtype = LMFLOW_DTYPE_U8;
  buffer.device = LMFLOW_DEVICE_CPU;
  packet = lmflow_packet_adopt_buffer(&buffer, 123, adopted_release_reentrant, &state);
  CHECK(packet.owner != NULL);

  lmflow_packet_drop(&packet);

  CHECK(state.calls == 1);
  CHECK(state.saw_empty);
  CHECK(state.reentered);
  CHECK(packet_is_empty(&packet));
  lmflow_packet_drop(&packet);
  CHECK(state.calls == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  return LMFLOW_ERR_KERNEL;
}

static int last_error_contains(const char *needle) {
  const char *error = lmflow_last_error();
  return error != NULL && strstr(error, needle) != NULL;
}

LMFlowStatus lmflow_c_fixture_packet_accessor_null_test(void) {
  LMFlowPacket packet = lmflow_packet_from_bytes("abc", 3, 0);
  const void *data = (const void *)1;
  size_t len = 99;
  int64_t integer = 77;
  double real = 1.25;
  bool boolean = true;
  const char *text = (const char *)1;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(!lmflow_packet_as_bytes(NULL, &data, &len));
  CHECK(data == (const void *)1 && len == 99);
  CHECK(last_error_contains("pkt is null"));
  CHECK(!lmflow_packet_as_bytes(&packet, NULL, &len));
  CHECK(len == 99 && last_error_contains("non-null"));
  CHECK(!lmflow_packet_as_bytes(&packet, &data, NULL));
  CHECK(data == (const void *)1 && last_error_contains("non-null"));

  LMFlowBuffer buffer;
  memset(&buffer, 0, sizeof(buffer));
  buffer.data = (void *)0x1234;
  const int64_t shape[LMFLOW_MAX_DIMS] = {3, 5, 7, 11, 13, 17, 19, 23};
  const int64_t strides[LMFLOW_MAX_DIMS] = {2, 3, 5, 7, 11, 13, 17, 19};
  memcpy(buffer.shape, shape, sizeof(shape));
  memcpy(buffer.strides, strides, sizeof(strides));
  buffer.ndim = LMFLOW_MAX_DIMS;
  buffer.dtype = LMFLOW_DTYPE_F32;
  buffer.flags = 0xabcd;
  buffer.device = 9;
  buffer.reserved[0] = 29;
  buffer.reserved[1] = 31;
  LMFlowBuffer original = buffer;

  CHECK(!lmflow_packet_as_buffer(NULL, &buffer));
  CHECK(last_error_contains("lmflow_packet_as_buffer: pkt is null"));
  CHECK(memcmp(&buffer, &original, sizeof(buffer)) == 0);
  CHECK(!lmflow_packet_as_buffer(&packet, NULL));
  CHECK(last_error_contains("lmflow_packet_as_buffer: out is null"));
  CHECK(memcmp(&buffer, &original, sizeof(buffer)) == 0);

  CHECK(!lmflow_packet_as_i64(NULL, &integer));
  CHECK(integer == 77 && last_error_contains("pkt is null"));
  CHECK(!lmflow_packet_as_i64(&packet, NULL));
  CHECK(last_error_contains("out is null"));
  CHECK(!lmflow_packet_as_f64(NULL, &real));
  CHECK(real == 1.25 && last_error_contains("pkt is null"));
  CHECK(!lmflow_packet_as_f64(&packet, NULL));
  CHECK(last_error_contains("out is null"));
  CHECK(!lmflow_packet_as_bool(NULL, &boolean));
  CHECK(boolean && last_error_contains("pkt is null"));
  CHECK(!lmflow_packet_as_bool(&packet, NULL));
  CHECK(last_error_contains("out is null"));
  CHECK(!lmflow_packet_as_str(NULL, &text));
  CHECK(text == (const char *)1 && last_error_contains("pkt is null"));
  CHECK(!lmflow_packet_as_str(&packet, NULL));
  CHECK(last_error_contains("out is null"));

  CHECK(lmflow_packet_as_bytes(&packet, &data, &len));
  CHECK(len == 3 && memcmp(data, "abc", 3) == 0);
  lmflow_packet_drop(&packet);
#undef CHECK
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&packet);
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_packet_as_buffer_failure_test(void) {
  LMFlowPacket empty = {0};
  LMFlowPacket non_buffer = lmflow_packet_from_i64(7, 0);
  LMFlowBuffer buffer;
  memset(&buffer, 0, sizeof(buffer));
  buffer.data = (void *)0x1234;
  const int64_t shape[LMFLOW_MAX_DIMS] = {3, 5, 7, 11, 13, 17, 19, 23};
  const int64_t strides[LMFLOW_MAX_DIMS] = {2, 3, 5, 7, 11, 13, 17, 19};
  memcpy(buffer.shape, shape, sizeof(shape));
  memcpy(buffer.strides, strides, sizeof(strides));
  buffer.ndim = LMFLOW_MAX_DIMS;
  buffer.dtype = LMFLOW_DTYPE_F32;
  buffer.flags = 0xabcd;
  buffer.device = 9;
  buffer.reserved[0] = 29;
  buffer.reserved[1] = 31;
  LMFlowBuffer original = buffer;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(empty.owner == NULL);
  CHECK(non_buffer.owner != NULL);

  CHECK(!lmflow_packet_as_buffer(NULL, &buffer));
  CHECK(last_error_contains("lmflow_packet_as_buffer: pkt is null"));
  CHECK(memcmp(&buffer, &original, sizeof(buffer)) == 0);

  CHECK(!lmflow_packet_as_buffer(&empty, &buffer));
  CHECK(last_error_contains("lmflow_packet_as_buffer: packet is empty"));
  CHECK(memcmp(&buffer, &original, sizeof(buffer)) == 0);

  CHECK(!lmflow_packet_as_buffer(&non_buffer, &buffer));
  CHECK(last_error_contains("lmflow_packet_as_buffer: packet payload is not a BUFFER"));
  CHECK(memcmp(&buffer, &original, sizeof(buffer)) == 0);

  lmflow_packet_drop(&non_buffer);
#undef CHECK
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&non_buffer);
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_packet_mutable_bytes_null_test(void) {
  const unsigned char bytes[3] = {1, 2, 3};
  LMFlowPacket packet = lmflow_packet_from_bytes(bytes, sizeof(bytes), 0);
  LMFlowPacket shared = lmflow_packet_clone(&packet);
  void *original_payload = packet.payload;
  void *shared_payload = shared.payload;
  void *data = (void *)1;
  size_t len = 99;
  const void *readback = NULL;
  size_t readback_len = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(shared.owner != NULL);
  CHECK(lmflow_packet_make_mutable_bytes(&shared, NULL, &len) ==
        LMFLOW_ERR_INVALID_ARG);
  CHECK(len == 99 && last_error_contains("non-null"));
  CHECK(shared.owner != NULL && shared.payload == shared_payload);
  CHECK(lmflow_packet_make_mutable_bytes(&shared, &data, NULL) ==
        LMFLOW_ERR_INVALID_ARG);
  CHECK(data == (void *)1 && last_error_contains("non-null"));
  CHECK(shared.owner != NULL && shared.payload == shared_payload);
  CHECK(lmflow_packet_make_mutable_bytes(&shared, NULL, NULL) ==
        LMFLOW_ERR_INVALID_ARG);
  CHECK(shared.owner != NULL && shared.payload == shared_payload);
  CHECK(lmflow_packet_as_bytes(&shared, &readback, &readback_len));
  CHECK(readback_len == sizeof(bytes) &&
        memcmp(readback, bytes, sizeof(bytes)) == 0);

  CHECK(lmflow_packet_make_mutable_bytes(&shared, &data, &len) == LMFLOW_OK);
  CHECK(len == sizeof(bytes));
  ((unsigned char *)data)[0] = 9;
  CHECK(lmflow_packet_as_bytes(&packet, &readback, &readback_len));
  CHECK(readback_len == sizeof(bytes) &&
        memcmp(readback, bytes, sizeof(bytes)) == 0);
  CHECK(((const unsigned char *)readback)[0] == 1);
  CHECK(packet.payload == original_payload);

  lmflow_packet_drop(&shared);
  lmflow_packet_drop(&packet);
#undef CHECK
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&shared);
  lmflow_packet_drop(&packet);
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_packet_mutable_buffer_reentrant_test(void) {
  LMFlowPacket packet = {0};
  LMFlowPacket scalar = lmflow_packet_from_i64(42, 7);
  LMFlowBuffer buffer = {0};
  LMFlowBuffer out = {0};
  AdoptedReleaseState state = {0};
  void *data = NULL;
  size_t len = 0;
  int64_t value = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  state.packet = &packet;
  buffer.data = state.bytes;
  buffer.ndim = 1;
  buffer.shape[0] = 4;
  buffer.strides[0] = 1;
  buffer.dtype = LMFLOW_DTYPE_U8;
  buffer.device = LMFLOW_DEVICE_CPU;
  buffer.flags = LMFLOW_BUF_FLAG_READONLY;
  packet = lmflow_packet_adopt_buffer(&buffer, 123, adopted_release_reentrant, &state);
  CHECK(packet.owner != NULL);
  CHECK(lmflow_packet_make_mutable_buffer(&packet, &out) == LMFLOW_OK);
  CHECK(state.calls == 1 && state.saw_empty && state.reentered);
  CHECK(packet.owner != NULL && !packet_is_empty(&packet));
  CHECK(out.data != state.bytes && (out.flags & LMFLOW_BUF_FLAG_READONLY) == 0);
  ((unsigned char *)out.data)[0] = 9;
  lmflow_packet_drop(&packet);
  CHECK(state.calls == 1);

  CHECK(lmflow_packet_make_mutable_buffer(&scalar, &out) ==
        LMFLOW_ERR_INVALID_ARG);
  CHECK(scalar.owner != NULL);
  CHECK(lmflow_packet_as_i64(&scalar, &value) && value == 42);
  CHECK(last_error_contains("not an LMFlowBuffer"));
  CHECK(lmflow_packet_make_mutable_bytes(&scalar, &data, &len) ==
        LMFLOW_ERR_INVALID_ARG);
  CHECK(scalar.owner != NULL && data == NULL && len == 0);
  CHECK(lmflow_packet_as_i64(&scalar, &value) && value == 42);
  lmflow_packet_drop(&scalar);
#undef CHECK
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&packet);
  lmflow_packet_drop(&scalar);
  return LMFLOW_ERR_KERNEL;
}

typedef struct {
  LMFlowPacket *packet;
  int first_calls;
  int first_saw_empty;
  int second_calls;
  int second_saw_empty;
  int second_reentered;
  void *nested_payload;
  unsigned char bytes[4];
} NestedAdoptedReleaseState;

static NestedAdoptedReleaseState *nested_adopted_release_state;

static void nested_external_drop_reentrant(void *payload) {
  NestedAdoptedReleaseState *state = nested_adopted_release_state;
  ++state->second_calls;
  state->second_saw_empty = packet_is_empty(state->packet);
  state->second_reentered = 1;
  lmflow_packet_drop(state->packet);
  state->nested_payload = NULL;
  free(payload);
}

static void adopted_release_writes_nested_packet(void *user_data) {
  NestedAdoptedReleaseState *state = (NestedAdoptedReleaseState *)user_data;
  ++state->first_calls;
  state->first_saw_empty = packet_is_empty(state->packet);
  state->packet->payload = state->nested_payload;
  state->packet->type_id = 42;
  state->packet->timestamp = 456;
  state->packet->owner = NULL;
  state->packet->drop_fn = nested_external_drop_reentrant;
}

LMFlowStatus lmflow_c_fixture_packet_mutable_buffer_nested_reentrant_test(void) {
  LMFlowPacket packet = {0};
  LMFlowBuffer buffer = {0};
  LMFlowBuffer out = {0};
  LMFlowBuffer check = {0};
  NestedAdoptedReleaseState state = {0};
  unsigned char *writable;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  state.packet = &packet;
  state.nested_payload = malloc(4);
  CHECK(state.nested_payload != NULL);
  nested_adopted_release_state = &state;
  buffer.data = state.bytes;
  buffer.ndim = 1;
  buffer.shape[0] = 4;
  buffer.strides[0] = 1;
  buffer.dtype = LMFLOW_DTYPE_U8;
  buffer.device = LMFLOW_DEVICE_CPU;
  buffer.flags = LMFLOW_BUF_FLAG_READONLY;
  packet = lmflow_packet_adopt_buffer(
      &buffer, 123, adopted_release_writes_nested_packet, &state);
  CHECK(packet.owner != NULL);
  CHECK(lmflow_packet_make_mutable_buffer(&packet, &out) == LMFLOW_OK);
  CHECK(state.first_calls == 1 && state.first_saw_empty);
  CHECK(state.second_calls == 1 && state.second_saw_empty && state.second_reentered);
  CHECK(packet.owner != NULL && !packet_is_empty(&packet));
  CHECK(out.data != state.bytes && (out.flags & LMFLOW_BUF_FLAG_READONLY) == 0);
  CHECK(lmflow_packet_as_buffer(&packet, &check));
  CHECK(check.data == out.data);
  writable = (unsigned char *)out.data;
  writable[0] = 9;
  CHECK(writable[0] == 9);
  lmflow_packet_drop(&packet);
  CHECK(packet_is_empty(&packet));
  CHECK(state.first_calls == 1 && state.second_calls == 1);
  nested_adopted_release_state = NULL;
#undef CHECK
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&packet);
  nested_adopted_release_state = NULL;
  free(state.nested_payload);
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_packet_clone_empty_test(void) {
  LMFlowPacket empty = {0};
  LMFlowPacket clone;
  int foreign_payload = 0;
  LMFlowPacket foreign = {0};

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  empty.timestamp = 123;
  clone = lmflow_packet_clone(&empty);
  CHECK(clone.timestamp == 123 && clone.payload == NULL &&
        clone.owner == NULL && clone.drop_fn == NULL);
  lmflow_packet_drop(&clone);
  CHECK(packet_is_empty(&clone));

  foreign.payload = &foreign_payload;
  foreign.type_id = LMFLOW_TYPE_I64;
  foreign.timestamp = 456;
  clone = lmflow_packet_clone(&foreign);
  CHECK(packet_is_empty(&clone));
  CHECK(last_error_contains("structurally empty"));
  CHECK(foreign.payload == &foreign_payload && foreign.timestamp == 456);
#undef CHECK
  return LMFLOW_OK;

fail:
  return LMFLOW_ERR_KERNEL;
}

static void make_external_packet(LMFlowPacket *packet, ExternalDropState *state,
                                 int value) {
  int *payload = malloc(sizeof(*payload));
  state->packet = NULL;
  if (payload == NULL) {
    *packet = lmflow_packet_from_i64(0, LMFLOW_TS_UNSET);
    return;
  }
  *payload = value;
  packet->payload = payload;
  packet->type_id = 42;
  packet->timestamp = LMFLOW_TS_UNSET;
  packet->owner = NULL;
  packet->drop_fn = external_drop_reentrant;
  state->packet = packet;
}

LMFlowStatus lmflow_c_fixture_runner_side_packet_reentrant_test(void) {
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket old = {0};
  LMFlowPacket replacement = {0};
  ExternalDropState state = {0};
  int old_transferred = 0;
  int replacement_transferred = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  {
    const char *custom_name = "lmflow.c_fixture.SidePacketReentrantType";
    uint64_t custom_id = lmflow_type_id(custom_name);
    CHECK(custom_id >= 16);
    CHECK(lmflow_register_type_descriptor(custom_id, custom_name, sizeof(int),
                                          sizeof(int)) == LMFLOW_OK);
    external_drop_state = &state;
    CHECK(lmflow_c_fixture_register("c-fixture-side-reentrant") == LMFLOW_OK);
    runner = lmflow_kernel_runner_new("c-fixture-side-reentrant", 0, 1);
    CHECK(runner != NULL);
    make_external_packet(&old, &state, 1);
    old.type_id = custom_id;
    old.timestamp = 0;
    state.packet = NULL;
    state.runner = runner;
    CHECK(lmflow_kernel_runner_set_side_packet(runner, "replace", old) == LMFLOW_OK);
  }
  old_transferred = 1;
  replacement = lmflow_packet_from_i64(2, 0);
  CHECK(lmflow_kernel_runner_set_side_packet(runner, "replace", replacement) ==
        LMFLOW_OK);
  replacement_transferred = 1;
  CHECK(state.calls == 1 && state.runner_reentered);
  CHECK(state.runner_status == LMFLOW_ERR_WOULD_BLOCK);

  lmflow_kernel_runner_free(runner);
  runner = NULL;
  external_drop_state = NULL;
#undef CHECK
  return LMFLOW_OK;

fail:
  if (!old_transferred) lmflow_packet_drop(&old);
  if (!replacement_transferred) lmflow_packet_drop(&replacement);
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  external_drop_state = NULL;
  return LMFLOW_ERR_KERNEL;
}

typedef struct {
  LMFlowKernelRunner *runner;
  int calls;
  int reentered;
  LMFlowStatus query_status;
  LMFlowStatus mutate_status;
  LMFlowStatus error_status;
  int mutate_side_packet;
  unsigned char bytes[4];
} SidePacketReentryState;

static void side_packet_reentry_invoke(SidePacketReentryState *state) {
  uint32_t kind = 99;
  const char *error = NULL;
  ++state->calls;
  if (state->runner != NULL) {
    state->query_status =
        lmflow_kernel_runner_termination(state->runner, &kind, &error);
    if (state->mutate_side_packet) {
      state->mutate_status = lmflow_kernel_runner_set_side_packet(
          state->runner, "reentered", lmflow_packet_from_i64(77, 0));
    }
    /* Trigger an unrelated FFI error inside the callback to verify the outer
     * rejected set_side_packet call still reports its own diagnostic. */
    state->error_status =
        lmflow_kernel_runner_set_options_json(state->runner, "{not-json");
    state->reentered = 1;
  }
}

static void side_packet_external_drop(void *payload) {
  SidePacketReentryState *state = (SidePacketReentryState *)payload;
  side_packet_reentry_invoke(state);
}

static void side_packet_adopted_release(void *user_data) {
  SidePacketReentryState *state = (SidePacketReentryState *)user_data;
  side_packet_reentry_invoke(state);
}

static LMFlowStatus rejected_side_packet_allows_reentry(
    LMFlowKernelRunner *runner, const char *name, int adopted,
    int mutate_side_packet, LMFlowStatus expected_status,
    const char *expected_error, LMFlowStatus expected_error_status) {
  LMFlowPacket packet = {0};
  LMFlowBuffer buffer = {0};
  SidePacketReentryState state = {0};

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  state.runner = runner;
  state.mutate_side_packet = mutate_side_packet;
  if (adopted) {
    buffer.data = state.bytes;
    buffer.ndim = 1;
    buffer.shape[0] = 4;
    buffer.strides[0] = 1;
    buffer.dtype = LMFLOW_DTYPE_U8;
    buffer.device = LMFLOW_DEVICE_CPU;
    packet = lmflow_packet_adopt_buffer(
        &buffer, 0, side_packet_adopted_release, &state);
    CHECK(packet.owner != NULL);
  } else {
    packet.payload = &state;
    packet.type_id = 42;
    packet.timestamp = LMFLOW_TS_UNSET;
    packet.owner = NULL;
    packet.drop_fn = side_packet_external_drop;
  }

  /* The packet is passed by value, so the caller's struct remains stale after
   * ownership transfers. */
  CHECK(lmflow_kernel_runner_set_side_packet(runner, name, packet) ==
        expected_status);
  packet = (LMFlowPacket){0};
  CHECK(last_error_contains(expected_error));
  CHECK(state.calls == 1);
  CHECK(state.reentered);
  CHECK(state.query_status == LMFLOW_ERR_WOULD_BLOCK);
  if (mutate_side_packet) {
    CHECK(state.mutate_status == LMFLOW_OK);
  }
  CHECK(state.error_status == expected_error_status);
#undef CHECK
  return LMFLOW_OK;

fail:
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_runner_rejected_side_packet_reentrant_test(void) {
  LMFlowKernelRunner *runner = NULL;
  const char *invalid_names[] = {NULL, "\xC3\x28"};
  size_t index;
  int adopted;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(lmflow_c_fixture_register("c-fixture-rejected-side-reentrant") ==
        LMFLOW_OK);
  runner = lmflow_kernel_runner_new("c-fixture-rejected-side-reentrant", 0, 1);
  CHECK(runner != NULL);

  for (adopted = 0; adopted <= 1; ++adopted) {
    for (index = 0; index < sizeof(invalid_names) / sizeof(invalid_names[0]);
         ++index) {
      CHECK(rejected_side_packet_allows_reentry(
                runner, invalid_names[index], adopted, 1,
                LMFLOW_ERR_INVALID_ARG,
                "side packet name is null or invalid UTF-8",
                LMFLOW_ERR_INVALID_ARG) == LMFLOW_OK);
    }
  }

  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  for (adopted = 0; adopted <= 1; ++adopted) {
    CHECK(rejected_side_packet_allows_reentry(
              runner, "post-init", adopted, 0, LMFLOW_ERR_STATE,
              "side packets must be set before initialize",
              LMFLOW_ERR_STATE) == LMFLOW_OK);
  }

  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_ERR_KERNEL);
  for (adopted = 0; adopted <= 1; ++adopted) {
    CHECK(rejected_side_packet_allows_reentry(
              runner, "post-shutdown", adopted, 0, LMFLOW_ERR_STATE,
              "kernel runner is shut down", LMFLOW_ERR_STATE) == LMFLOW_OK);
  }

  lmflow_kernel_runner_free(runner);
#undef CHECK
  return LMFLOW_OK;

fail:
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

static uint64_t side_validation_custom_type_id;

static void side_validation_get_contract(void *factory, LMFlowContract *c) {
  (void)factory;
  lmflow_contract_require_side_packet(c, "req");
  lmflow_contract_output_set_type(c, 0, LMFLOW_TYPE_I64);
}

static LMFlowStatus side_validation_check_ctx(LMFlowContext *ctx,
                                              int emit_output) {
  LMFlowPacket p = lmflow_ctx_side_packet(ctx, "req");
  int64_t v = 0;
  double d = 0.0;
  bool b = false;
  const char *s = NULL;
  const void *bytes_ptr = NULL;
  size_t bytes_len = 0;
  LMFlowBuffer buf = {0};
  if (p.type_id != LMFLOW_TYPE_I64 || !lmflow_packet_as_i64(&p, &v) ||
      v != 101) {
    lmflow_ctx_set_error(ctx, "req side packet missing or corrupted");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "none");
  if (p.type_id != LMFLOW_TYPE_NONE) {
    lmflow_ctx_set_error(ctx, "none side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "f64");
  if (p.type_id != LMFLOW_TYPE_F64 || !lmflow_packet_as_f64(&p, &d) ||
      d != 2.5) {
    lmflow_ctx_set_error(ctx, "f64 side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "bool");
  if (p.type_id != LMFLOW_TYPE_BOOL || !lmflow_packet_as_bool(&p, &b) || !b) {
    lmflow_ctx_set_error(ctx, "bool side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "bytes");
  if (p.type_id != LMFLOW_TYPE_BYTES ||
      !lmflow_packet_as_bytes(&p, &bytes_ptr, &bytes_len) || bytes_len != 3) {
    lmflow_ctx_set_error(ctx, "bytes side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "str");
  if (p.type_id != LMFLOW_TYPE_STR || !lmflow_packet_as_str(&p, &s) ||
      strcmp(s, "ok") != 0) {
    lmflow_ctx_set_error(ctx, "str side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "buffer");
  if (p.type_id != LMFLOW_TYPE_BUFFER || !lmflow_packet_as_buffer(&p, &buf) ||
      buf.ndim != 1) {
    lmflow_ctx_set_error(ctx, "buffer side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  p = lmflow_ctx_side_packet(ctx, "custom");
  if (p.type_id != side_validation_custom_type_id) {
    lmflow_ctx_set_error(ctx, "custom side packet missing");
    return LMFLOW_ERR_KERNEL;
  }
  if (emit_output) {
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(v, LMFLOW_TS_UNSET));
  }
  return LMFLOW_OK;
}

static LMFlowStatus side_validation_initialize(void *self, LMFlowContext *ctx) {
  (void)self;
  return side_validation_check_ctx(ctx, 0);
}

static LMFlowStatus side_validation_begin_run(void *self, LMFlowContext *ctx) {
  (void)self;
  return side_validation_check_ctx(ctx, 0);
}

static LMFlowStatus side_validation_process(void *self, LMFlowContext *ctx) {
  (void)self;
  return side_validation_check_ctx(ctx, 1);
}

static LMFlowKernelVTable side_validation_vtable = {
    NULL,
    side_validation_get_contract,
    side_validation_initialize,
    side_validation_begin_run,
    side_validation_process,
    NULL,
    NULL,
    NULL,
};

static int side_validation_custom_drops;
static void side_validation_custom_drop(void *payload) {
  (void)payload;
  ++side_validation_custom_drops;
}

LMFlowStatus lmflow_c_fixture_runner_side_packet_type_validation_test(void) {
  static int registered = 0;
  const char *custom_name = "lmflow.c_fixture.RunnerValidCustomSidePacket";
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket out = {0};
  LMFlowBuffer buffer = {0};
  unsigned char raw_buf[4] = {1, 2, 3, 4};
  int custom_payload = 55;
  int64_t out_val = 0;
  const struct {
    uint64_t type_id;
    const char *diag;
  } invalid_cases[] = {
      {LMFLOW_TYPE_HOST_OBJECT, "HOST_OBJECT"},
      {8, "reserved"},
      {15, "reserved"},
      {0xdeadbeefULL, "unregistered custom type id"},
  };
  size_t i;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  if (!registered) {
    side_validation_custom_type_id = lmflow_type_id(custom_name);
    CHECK(side_validation_custom_type_id >= 16);
    CHECK(lmflow_register_type_descriptor(side_validation_custom_type_id,
                                          custom_name, sizeof(int),
                                          sizeof(int)) == LMFLOW_OK);
    CHECK(lmflow_register_kernel("c-fixture-side-type-validation",
                                 &side_validation_vtable, NULL) == LMFLOW_OK);
    registered = 1;
  }

  side_validation_custom_drops = 0;
  runner = lmflow_kernel_runner_new("c-fixture-side-type-validation", 0, 1);
  CHECK(runner != NULL);

  /* Reject HOST_OBJECT, reserved IDs, and unregistered custom IDs before storing.
   * Each rejected packet's drop_fn must run once after the runner borrow ends. */
  for (i = 0; i < sizeof(invalid_cases) / sizeof(invalid_cases[0]); ++i) {
    SidePacketReentryState state = {0};
    LMFlowPacket bad = {0};
    state.runner = runner;
    state.mutate_side_packet = 1;
    bad.payload = &state;
    bad.type_id = invalid_cases[i].type_id;
    bad.timestamp = LMFLOW_TS_UNSET;
    bad.owner = NULL;
    bad.drop_fn = side_packet_external_drop;

    CHECK(lmflow_kernel_runner_set_side_packet(runner, "req", bad) ==
          LMFLOW_ERR_INVALID_ARG);
    CHECK(last_error_contains("side packet `req`"));
    CHECK(last_error_contains(invalid_cases[i].diag));
    CHECK(state.calls == 1);
    CHECK(state.reentered);
    CHECK(state.query_status == LMFLOW_ERR_WOULD_BLOCK);
    CHECK(state.mutate_status == LMFLOW_OK);
    CHECK(state.error_status == LMFLOW_ERR_INVALID_ARG);
  }

  /* Rejected side packets must never satisfy required side-packet validation. */
  CHECK(lmflow_kernel_runner_initialize(runner) != LMFLOW_OK);
  CHECK(last_error_contains("req"));

  /* Populate valid side packets, then confirm an invalid overwrite preserves "req". */
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "req", lmflow_packet_from_i64(101, LMFLOW_TS_UNSET)) ==
        LMFLOW_OK);
  {
    SidePacketReentryState state = {0};
    LMFlowPacket bad = {0};
    state.runner = runner;
    state.mutate_side_packet = 0;
    bad.payload = &state;
    bad.type_id = LMFLOW_TYPE_HOST_OBJECT;
    bad.timestamp = LMFLOW_TS_UNSET;
    bad.drop_fn = side_packet_external_drop;
    CHECK(lmflow_kernel_runner_set_side_packet(runner, "req", bad) ==
          LMFLOW_ERR_INVALID_ARG);
    CHECK(state.calls == 1 && state.reentered);
  }

  /* Accept NONE (empty), all built-in types, and a registered custom type. */
  {
    LMFlowPacket empty = {0};
    empty.type_id = LMFLOW_TYPE_NONE;
    empty.timestamp = LMFLOW_TS_UNSET;
    CHECK(lmflow_kernel_runner_set_side_packet(runner, "none", empty) ==
          LMFLOW_OK);
  }
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "f64", lmflow_packet_from_f64(2.5, LMFLOW_TS_UNSET)) ==
        LMFLOW_OK);
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "bool", lmflow_packet_from_bool(true, LMFLOW_TS_UNSET)) ==
        LMFLOW_OK);
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "bytes", lmflow_packet_from_bytes("xyz", 3, LMFLOW_TS_UNSET)) ==
        LMFLOW_OK);
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "str", lmflow_packet_from_str("ok", LMFLOW_TS_UNSET)) ==
        LMFLOW_OK);
  buffer.data = raw_buf;
  buffer.ndim = 1;
  buffer.shape[0] = 4;
  buffer.strides[0] = 1;
  buffer.dtype = LMFLOW_DTYPE_U8;
  buffer.device = LMFLOW_DEVICE_CPU;
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "buffer",
            lmflow_packet_from_buffer(&buffer, LMFLOW_TS_UNSET)) == LMFLOW_OK);
  {
    LMFlowPacket custom = {0};
    custom.payload = &custom_payload;
    custom.type_id = side_validation_custom_type_id;
    custom.timestamp = LMFLOW_TS_UNSET;
    custom.drop_fn = side_validation_custom_drop;
    CHECK(lmflow_kernel_runner_set_side_packet(runner, "custom", custom) ==
          LMFLOW_OK);
  }

  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_begin_run(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &out) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&out, &out_val) && out_val == 101);
  lmflow_packet_drop(&out);
  CHECK(lmflow_kernel_runner_end_run(runner, LMFLOW_TERMINATION_NORMAL, NULL) ==
        LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_OK);
  lmflow_kernel_runner_free(runner);
  runner = NULL;
  CHECK(side_validation_custom_drops == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&out);
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_runner_pending_and_post_shutdown_test(void) {
  LMFlowKernelRunner *runner = NULL;
  ExternalDropState state = {0};
  LMFlowPacket packet = {0};

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  external_drop_state = &state;
  CHECK(lmflow_c_fixture_register("c-fixture-pending-shutdown") == LMFLOW_OK);
  runner = lmflow_kernel_runner_new("c-fixture-pending-shutdown", 1, 1);
  CHECK(runner != NULL);
  make_external_packet(&packet, &state, 1);
  CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_OK);
  CHECK(state.calls == 1);
  lmflow_kernel_runner_free(runner);
  runner = NULL;

  CHECK(lmflow_c_fixture_register("c-fixture-post-shutdown") == LMFLOW_OK);
  runner = lmflow_kernel_runner_new("c-fixture-post-shutdown", 1, 1);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_ERR_KERNEL);

  memset(&state, 0, sizeof(state));
  make_external_packet(&packet, &state, 2);
  CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_ERR_STATE);
  CHECK(state.calls == 1);
  memset(&state, 0, sizeof(state));
  make_external_packet(&packet, &state, 3);
  CHECK(lmflow_kernel_runner_set_side_packet(runner, "late", packet) ==
        LMFLOW_ERR_STATE);
  CHECK(state.calls == 1);
  CHECK(lmflow_kernel_runner_set_options_json(runner, "{}") == LMFLOW_ERR_STATE);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_ERR_KERNEL);

  lmflow_kernel_runner_free(runner);
  runner = NULL;
  external_drop_state = NULL;
#undef CHECK
  return LMFLOW_OK;

fail:
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  external_drop_state = NULL;
  return LMFLOW_ERR_KERNEL;
}

static uint64_t process_release_contract_type = LMFLOW_TYPE_I64;
static uint64_t process_release_output_type = LMFLOW_TYPE_NONE;
static int process_release_require_side;
static int process_release_fail_init;
static int process_release_take_and_emit;
static int process_release_process_calls;
static int process_release_fail_process;

static void *process_release_create(void *factory) {
  (void)factory;
  return calloc(1, sizeof(int));
}

static void process_release_get_contract(void *factory, LMFlowContract *contract) {
  (void)factory;
  lmflow_contract_input_set_type(contract, 0, process_release_contract_type);
  if (lmflow_contract_num_outputs(contract) > 0 &&
      process_release_output_type != LMFLOW_TYPE_NONE) {
    lmflow_contract_output_set_type(contract, 0, process_release_output_type);
  }
  if (process_release_require_side) {
    lmflow_contract_require_side_packet(contract, "required-side");
  }
}

static LMFlowStatus process_release_init(void *self, LMFlowContext *ctx) {
  (void)self;
  if (process_release_fail_init) {
    lmflow_ctx_set_error(ctx, "process release init failed");
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static LMFlowStatus process_release_begin(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_OK;
}

static LMFlowStatus process_release_process(void *self, LMFlowContext *ctx) {
  (void)self;
  ++process_release_process_calls;
  if (process_release_take_and_emit) {
    LMFlowPacket taken = lmflow_ctx_take_input(ctx, 0);
    lmflow_ctx_emit(ctx, 0, taken);
  }
  if (process_release_fail_process) {
    lmflow_ctx_set_error(ctx, "process release fixture failed");
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static LMFlowStatus process_release_shutdown(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_OK;
}

static void process_release_destroy(void *self) { free(self); }

typedef enum {
  PROCESS_RELEASE_CALL_TIMESTAMP,
  PROCESS_RELEASE_PACKET_TIMESTAMP,
  PROCESS_RELEASE_FOREIGN_TYPE,
  PROCESS_RELEASE_CONTRACT,
  PROCESS_RELEASE_MISSING_SIDE_PACKET,
  PROCESS_RELEASE_INIT_FAILURE,
  PROCESS_RELEASE_SUCCESS,
  PROCESS_RELEASE_PROCESS_FAILURE,
  PROCESS_RELEASE_TAKE_EMIT_FAILURE,
  PROCESS_RELEASE_TAKE_EMIT_OUTPUT_CONTRACT,
  PROCESS_RELEASE_END_RUN,
  PROCESS_RELEASE_SHUTDOWN
} ProcessReleaseMode;

static LMFlowStatus run_process_release_case(int adopted,
                                               ProcessReleaseMode mode) {
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket packet = {0};
  LMFlowBuffer buffer = {0};
  ExternalDropState state = {0};
  LMFlowStatus expected = LMFLOW_OK;
  LMFlowStatus expected_runner_status = LMFLOW_ERR_WOULD_BLOCK;
  LMFlowStatus expected_stage_status = LMFLOW_OK;
  const char *expected_error = NULL;
  int expected_process_calls = 1;
  int verify_staged_persisted = 1;
  size_t output_ports = 0;
  int transferred = 0;
  int64_t call_timestamp = 0;
  int64_t packet_timestamp = 0;
  LMFlowStatus status = LMFLOW_OK;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  process_release_contract_type =
      adopted ? LMFLOW_TYPE_BUFFER : LMFLOW_TYPE_I64;
  process_release_output_type = LMFLOW_TYPE_NONE;
  process_release_require_side = 0;
  process_release_fail_init = 0;
  process_release_take_and_emit = 0;
  process_release_process_calls = 0;
  process_release_fail_process = 0;
  switch (mode) {
    case PROCESS_RELEASE_CALL_TIMESTAMP:
      call_timestamp = LMFLOW_TS_UNSET;
      expected = LMFLOW_ERR_INVALID_ARG;
      expected_error = "process timestamp";
      expected_process_calls = 0;
      break;
    case PROCESS_RELEASE_PACKET_TIMESTAMP:
      packet_timestamp = LMFLOW_TS_UNSTARTED;
      expected = LMFLOW_ERR_INVALID_ARG;
      expected_error = "input port 0 timestamp";
      expected_process_calls = 0;
      break;
    case PROCESS_RELEASE_FOREIGN_TYPE:
      expected = LMFLOW_ERR_INVALID_ARG;
      expected_error = "invalid type";
      expected_process_calls = 0;
      break;
    case PROCESS_RELEASE_CONTRACT:
      process_release_contract_type = LMFLOW_TYPE_STR;
      expected = LMFLOW_ERR_INVALID_ARG;
      expected_error = "type mismatch";
      expected_process_calls = 0;
      break;
    case PROCESS_RELEASE_MISSING_SIDE_PACKET:
      process_release_require_side = 1;
      expected = LMFLOW_ERR_INVALID_ARG;
      expected_error = "missing required side packet";
      expected_process_calls = 0;
      break;
    case PROCESS_RELEASE_INIT_FAILURE:
      process_release_fail_init = 1;
      expected = LMFLOW_ERR_KERNEL;
      expected_error = "process release init failed";
      expected_stage_status = LMFLOW_ERR_STATE;
      expected_process_calls = 0;
      verify_staged_persisted = 0;
      break;
    case PROCESS_RELEASE_SUCCESS:
      break;
    case PROCESS_RELEASE_PROCESS_FAILURE:
      process_release_fail_process = 1;
      expected = LMFLOW_ERR_KERNEL;
      expected_error = "process release fixture failed";
      break;
    case PROCESS_RELEASE_TAKE_EMIT_FAILURE:
      output_ports = 1;
      process_release_take_and_emit = 1;
      process_release_fail_process = 1;
      expected = LMFLOW_ERR_KERNEL;
      expected_error = "process release fixture failed";
      break;
    case PROCESS_RELEASE_TAKE_EMIT_OUTPUT_CONTRACT:
      output_ports = 1;
      process_release_output_type = LMFLOW_TYPE_STR;
      process_release_take_and_emit = 1;
      expected = LMFLOW_ERR_KERNEL;
      expected_error = "output port";
      break;
    case PROCESS_RELEASE_END_RUN:
      expected_runner_status = LMFLOW_OK;
      expected_process_calls = 0;
      break;
    case PROCESS_RELEASE_SHUTDOWN:
      expected_stage_status = LMFLOW_ERR_STATE;
      expected_process_calls = 0;
      verify_staged_persisted = 0;
      break;
  }

  runner = lmflow_kernel_runner_new("c-fixture-process-release", 1, output_ports);
  CHECK(runner != NULL);
  memset(&state, 0, sizeof(state));
  state.runner = runner;
  state.stage_input = 1;
  state.trigger_error = 1;
  if (adopted) {
    buffer.data = state.bytes;
    buffer.ndim = 1;
    buffer.shape[0] = 4;
    buffer.strides[0] = 1;
    buffer.dtype = LMFLOW_DTYPE_U8;
    buffer.device = LMFLOW_DEVICE_CPU;
    packet = lmflow_packet_adopt_buffer(
        &buffer, packet_timestamp, process_adopted_release, &state);
    CHECK(packet.owner != NULL);
  } else {
    make_external_packet(&packet, &state, 7);
    packet.timestamp = packet_timestamp;
    packet.type_id = mode == PROCESS_RELEASE_FOREIGN_TYPE
                         ? 42
                         : LMFLOW_TYPE_I64;
    external_drop_state = &state;
  }
  state.packet = NULL;
  CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
  transferred = 1;
  if (mode == PROCESS_RELEASE_END_RUN) {
    status = lmflow_kernel_runner_end_run(runner, LMFLOW_TERMINATION_NORMAL, NULL);
  } else if (mode == PROCESS_RELEASE_SHUTDOWN) {
    status = lmflow_kernel_runner_shutdown(runner);
  } else {
    status = lmflow_kernel_runner_process(runner, call_timestamp);
  }
  CHECK(status == expected);
  if (expected_error != NULL) {
    CHECK(last_error_contains(expected_error));
  }
  CHECK(state.calls == 1);
  CHECK(state.runner_reentered);
  CHECK(state.runner_status == expected_runner_status);
  CHECK(state.stage_reentered);
  if (state.stage_status != expected_stage_status) {
    fprintf(stderr, "C fixture failed at line %d: stage status %d (want %d): %s\n",
            __LINE__, (int)state.stage_status, (int)expected_stage_status,
            lmflow_last_error());
    goto fail;
  }
  CHECK(state.error_status != LMFLOW_OK);
  CHECK(process_release_process_calls == expected_process_calls);
  if (verify_staged_persisted) {
    LMFlowPacket extra = lmflow_packet_from_i64(11, 0);
    CHECK(lmflow_kernel_runner_add_input(runner, 0, extra) == LMFLOW_ERR_STATE);
    CHECK(last_error_contains("already has a packet"));
  }

  state.stage_input = 0;
  state.trigger_error = 0;
  state.runner = NULL;
  lmflow_kernel_runner_free(runner);
  runner = NULL;
  external_drop_state = NULL;
  CHECK(state.calls == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  state.stage_input = 0;
  state.trigger_error = 0;
  state.runner = NULL;
  if (!transferred) lmflow_packet_drop(&packet);
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  external_drop_state = NULL;
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_runner_process_input_reentrant_test(void) {
  LMFlowKernelVTable table = {process_release_create, process_release_get_contract,
                              process_release_init, process_release_begin,
                              process_release_process, NULL,
                              process_release_shutdown, process_release_destroy};

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  return LMFLOW_ERR_KERNEL; } } while (0)

  CHECK(lmflow_register_kernel_with_language(
            "c-fixture-process-release", &table, NULL, LMFLOW_KERNEL_LANGUAGE_C) ==
        LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_CALL_TIMESTAMP) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_PACKET_TIMESTAMP) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_FOREIGN_TYPE) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_CONTRACT) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_MISSING_SIDE_PACKET) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_INIT_FAILURE) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_SUCCESS) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_PROCESS_FAILURE) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_TAKE_EMIT_FAILURE) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_TAKE_EMIT_OUTPUT_CONTRACT) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_END_RUN) == LMFLOW_OK);
  CHECK(run_process_release_case(0, PROCESS_RELEASE_SHUTDOWN) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_CALL_TIMESTAMP) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_PACKET_TIMESTAMP) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_CONTRACT) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_MISSING_SIDE_PACKET) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_INIT_FAILURE) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_SUCCESS) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_PROCESS_FAILURE) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_TAKE_EMIT_FAILURE) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_TAKE_EMIT_OUTPUT_CONTRACT) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_END_RUN) == LMFLOW_OK);
  CHECK(run_process_release_case(1, PROCESS_RELEASE_SHUTDOWN) == LMFLOW_OK);
#undef CHECK
  return LMFLOW_OK;
}

static int fixture_events_contain(int64_t code) {
  int64_t events[64];
  size_t count = 0;
  size_t i;
  lmflow_c_fixture_events(events, 64, &count);
  for (i = 0; i < count; ++i) {
    if (events[i] == code) return 1;
  }
  return 0;
}

LMFlowStatus lmflow_c_fixture_runner_timestamp_test(void) {
  const int64_t invalid_calls[] = {
      LMFLOW_TS_UNSET, LMFLOW_TS_UNSTARTED, LMFLOW_TS_ONE_OVER_POST_STREAM,
      LMFLOW_TS_DONE};
  const int64_t invalid_packets[] = {
      LMFLOW_TS_UNSTARTED, LMFLOW_TS_ONE_OVER_POST_STREAM, LMFLOW_TS_DONE};
  const int64_t valid_calls[] = {
      LMFLOW_TS_PRE_STREAM, LMFLOW_TS_MIN, 0, LMFLOW_TS_MAX, LMFLOW_TS_POST_STREAM};
  size_t i;
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket packet;
  int64_t call_timestamp = 0;
  int64_t input_timestamp = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(lmflow_c_fixture_register("c-fixture-timestamps") == LMFLOW_OK);
  for (i = 0; i < sizeof(invalid_calls) / sizeof(invalid_calls[0]); ++i) {
    runner = lmflow_kernel_runner_new("c-fixture-timestamps", 1, 1);
    CHECK(runner != NULL);
    packet = lmflow_packet_from_i64(1, LMFLOW_TS_UNSET);
    CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
    CHECK(lmflow_kernel_runner_process(runner, invalid_calls[i]) ==
          LMFLOW_ERR_INVALID_ARG);
    CHECK(!fixture_events_contain(3));
    lmflow_kernel_runner_free(runner);
    runner = NULL;
  }

  for (i = 0; i < sizeof(invalid_packets) / sizeof(invalid_packets[0]); ++i) {
    runner = lmflow_kernel_runner_new("c-fixture-timestamps", 1, 1);
    CHECK(runner != NULL);
    packet = lmflow_packet_from_i64(1, invalid_packets[i]);
    CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
    CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_ERR_INVALID_ARG);
    CHECK(!fixture_events_contain(3));
    lmflow_kernel_runner_free(runner);
    runner = NULL;
  }

  runner = lmflow_kernel_runner_new("c-fixture-timestamps", 1, 1);
  CHECK(runner != NULL);
  packet = (LMFlowPacket){0};
  packet.timestamp = LMFLOW_TS_UNSTARTED;
  CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_ERR_INVALID_ARG);
  CHECK(!fixture_events_contain(3));
  lmflow_kernel_runner_free(runner);
  runner = NULL;

  for (i = 0; i < sizeof(valid_calls) / sizeof(valid_calls[0]); ++i) {
    runner = lmflow_kernel_runner_new("c-fixture-timestamps", 1, 1);
    CHECK(runner != NULL);
    packet = lmflow_packet_from_i64(1, LMFLOW_TS_UNSET);
    CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
    CHECK(lmflow_kernel_runner_process(runner, valid_calls[i]) == LMFLOW_OK);
    lmflow_c_fixture_process_timestamps(&call_timestamp, &input_timestamp);
    CHECK(call_timestamp == valid_calls[i]);
    CHECK(input_timestamp == valid_calls[i]);
    lmflow_kernel_runner_free(runner);
    runner = NULL;
  }

  runner = lmflow_kernel_runner_new("c-fixture-timestamps", 1, 1);
  CHECK(runner != NULL);
  packet = lmflow_packet_from_i64(1, LMFLOW_TS_POST_STREAM);
  CHECK(lmflow_kernel_runner_add_input(runner, 0, packet) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_process(runner, LMFLOW_TS_PRE_STREAM) == LMFLOW_OK);
  lmflow_c_fixture_process_timestamps(&call_timestamp, &input_timestamp);
  CHECK(call_timestamp == LMFLOW_TS_PRE_STREAM);
  CHECK(input_timestamp == LMFLOW_TS_POST_STREAM);
  lmflow_kernel_runner_free(runner);
  runner = NULL;
#undef CHECK
  return LMFLOW_OK;

fail:
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

static LMFlowKernelVTable bound_fixture;
static int64_t fixture_bound_value;
static int fixture_bound_emit_data;
static char fixture_bound_error[512];

static void *bound_create(void *factory) {
  (void)factory;
  fixture_bound_error[0] = '\0';
  return calloc(1, sizeof(int));
}

static void bound_get_contract(void *factory, LMFlowContract *contract) {
  (void)factory;
  lmflow_contract_output_set_type(contract, 0, LMFLOW_TYPE_I64);
}

static LMFlowStatus bound_process(void *self, LMFlowContext *ctx) {
  (void)self;
  if (fixture_bound_emit_data) {
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(1, 20));
  }
  lmflow_ctx_set_next_ts_bound(ctx, 0, fixture_bound_value);
  snprintf(fixture_bound_error, sizeof(fixture_bound_error), "%s",
           lmflow_last_error());
  return LMFLOW_OK;
}

static void bound_destroy(void *self) {
  free(self);
}

LMFlowStatus lmflow_c_fixture_runner_bound_test(void) {
  const int64_t invalid_bounds[] = {
      LMFLOW_TS_UNSET, LMFLOW_TS_UNSTARTED, LMFLOW_TS_DONE};
  const int64_t valid_bounds[] = {
      LMFLOW_TS_PRE_STREAM, LMFLOW_TS_MIN, 10, LMFLOW_TS_MAX,
      LMFLOW_TS_POST_STREAM, LMFLOW_TS_ONE_OVER_POST_STREAM};
  size_t i;
  LMFlowKernelRunner *runner = NULL;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s (bound error: %s)\n", \
          __LINE__, #expr, lmflow_last_error(), fixture_bound_error); \
  goto fail; } } while (0)

  bound_fixture.create = bound_create;
  bound_fixture.get_contract = bound_get_contract;
  bound_fixture.process = bound_process;
  bound_fixture.destroy = bound_destroy;
  CHECK(lmflow_register_kernel_with_language(
            "c-fixture-bounds", &bound_fixture, NULL, LMFLOW_KERNEL_LANGUAGE_C) ==
        LMFLOW_OK);

  fixture_bound_emit_data = 0;
  for (i = 0; i < sizeof(invalid_bounds) / sizeof(invalid_bounds[0]); ++i) {
    fixture_bound_value = invalid_bounds[i];
    runner = lmflow_kernel_runner_new("c-fixture-bounds", 0, 1);
    CHECK(runner != NULL);
    CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_ERR_KERNEL);
    CHECK(strstr(fixture_bound_error, "invalid bound") != NULL);
    lmflow_kernel_runner_free(runner);
    runner = NULL;
  }

  for (i = 0; i < sizeof(valid_bounds) / sizeof(valid_bounds[0]); ++i) {
    fixture_bound_value = valid_bounds[i];
    runner = lmflow_kernel_runner_new("c-fixture-bounds", 0, 1);
    CHECK(runner != NULL);
    CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_OK);
    lmflow_kernel_runner_free(runner);
    runner = NULL;
  }

  fixture_bound_emit_data = 1;
  fixture_bound_value = 10;
  runner = lmflow_kernel_runner_new("c-fixture-bounds", 0, 1);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_process(runner, 0) == LMFLOW_ERR_KERNEL);
  CHECK(strstr(fixture_bound_error, "precedes last emitted packet timestamp 20") !=
        NULL);
#undef CHECK
  lmflow_kernel_runner_free(runner);
  return LMFLOW_OK;

fail:
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

static int lifecycle_initializes;
static int lifecycle_shutdowns;
static int lifecycle_destroys;
static int lifecycle_fail_initialize;

static void *lifecycle_create(void *factory) {
  (void)factory;
  lifecycle_initializes = 0;
  lifecycle_shutdowns = 0;
  lifecycle_destroys = 0;
  return calloc(1, sizeof(int));
}

static void lifecycle_get_contract(void *factory, LMFlowContract *contract) {
  (void)factory;
  lmflow_contract_require_side_packet(contract, "required");
}

static LMFlowStatus lifecycle_initialize(void *self, LMFlowContext *ctx) {
  (void)self;
  ++lifecycle_initializes;
  if (lifecycle_fail_initialize) {
    lmflow_ctx_set_error(ctx, "lifecycle initialize failed");
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static LMFlowStatus lifecycle_process(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_OK;
}

static LMFlowStatus lifecycle_shutdown(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  ++lifecycle_shutdowns;
  return LMFLOW_OK;
}

static void lifecycle_destroy(void *self) {
  ++lifecycle_destroys;
  free(self);
}

LMFlowStatus lmflow_c_fixture_register_lifecycle(const char *name,
                                                 int fail_initialize) {
  LMFlowKernelVTable table = {lifecycle_create, lifecycle_get_contract,
                              lifecycle_initialize, NULL, lifecycle_process,
                              NULL, lifecycle_shutdown, lifecycle_destroy};
  lifecycle_fail_initialize = fail_initialize;
  return lmflow_register_kernel_with_language(
      name, &table, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}

void lmflow_c_fixture_lifecycle_counts(int *initializes, int *shutdowns,
                                       int *destroys) {
  *initializes = lifecycle_initializes;
  *shutdowns = lifecycle_shutdowns;
  *destroys = lifecycle_destroys;
}

LMFlowStatus lmflow_c_fixture_runner_lifecycle_test(void) {
  LMFlowKernelRunner *runner = NULL;
  int initializes = 0;
  int shutdowns = 0;
  int destroys = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(lmflow_c_fixture_register_lifecycle("c-fixture-lifecycle-skipped", 0) ==
        LMFLOW_OK);
  runner = lmflow_kernel_runner_new("c-fixture-lifecycle-skipped", 0, 0);
  CHECK(runner != NULL);
  lmflow_kernel_runner_free(runner);
  runner = NULL;
  lmflow_c_fixture_lifecycle_counts(&initializes, &shutdowns, &destroys);
  CHECK(initializes == 0 && shutdowns == 0 && destroys == 1);

  runner = lmflow_kernel_runner_new("c-fixture-lifecycle-skipped", 0, 0);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_ERR_INVALID_ARG);
  lmflow_kernel_runner_free(runner);
  runner = NULL;
  lmflow_c_fixture_lifecycle_counts(&initializes, &shutdowns, &destroys);
  CHECK(initializes == 0 && shutdowns == 0 && destroys == 1);

  runner = lmflow_kernel_runner_new("c-fixture-lifecycle-skipped", 0, 0);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "required", lmflow_packet_from_i64(1, 0)) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_OK);
  lmflow_kernel_runner_free(runner);
  runner = NULL;
  lmflow_c_fixture_lifecycle_counts(&initializes, &shutdowns, &destroys);
  CHECK(initializes == 1 && shutdowns == 1 && destroys == 1);

  CHECK(lmflow_c_fixture_register_lifecycle("c-fixture-lifecycle-failed", 1) ==
        LMFLOW_OK);
  runner = lmflow_kernel_runner_new("c-fixture-lifecycle-failed", 0, 0);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_set_side_packet(
            runner, "required", lmflow_packet_from_i64(1, 0)) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_ERR_KERNEL);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_OK);
  lmflow_kernel_runner_free(runner);
  runner = NULL;
  lmflow_c_fixture_lifecycle_counts(&initializes, &shutdowns, &destroys);
  CHECK(initializes == 1 && shutdowns == 1 && destroys == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

/* Mat mutable-buffer acquisition detaches the Rust value before CoW can
 * synchronously invoke an adopted-buffer release callback.  The callback below
 * reenters every Mat entry point, including free, to prove the handle remains
 * owned and usable throughout the mutation. */
typedef struct {
  LMFlowMat *mat;
  int calls;
  int reenter;
  int free_only;
  int clone_rejected;
  int view_status;
  int mutable_status;
  int packet_empty;
  unsigned char bytes[12];
} MatReleaseState;

static void mat_release_reentrant(void *user_data) {
  MatReleaseState *state = (MatReleaseState *)user_data;
  ++state->calls;
  if (!state->reenter) return;
  state->reenter = 0;

  if (state->free_only) {
    lmflow_mat_free(state->mat);
    return;
  }

  /* Free must not destroy the slot while the outer mutation guard still needs
   * it.  The other operations must fail safely instead of observing a dangling
   * or partially moved Mat. */
  lmflow_mat_free(state->mat);
  LMFlowMat *clone = lmflow_mat_clone(state->mat);
  state->clone_rejected = clone == NULL;
  if (clone != NULL) lmflow_mat_free(clone);

  LMFlowBuffer view;
  state->view_status = lmflow_mat_as_buffer(state->mat, &view);
  LMFlowBuffer mutable_view;
  state->mutable_status = lmflow_mat_make_mutable_buffer(state->mat, &mutable_view);
  LMFlowPacket packet = lmflow_mat_to_packet(state->mat);
  state->packet_empty = packet_is_empty(&packet);
  if (packet.owner != NULL) lmflow_packet_drop(&packet);
}

static LMFlowMat *make_adopted_readonly_mat(MatReleaseState *state) {
  LMFlowBuffer buffer = {0};
  LMFlowPacket packet;
  for (size_t i = 0; i < sizeof(state->bytes); ++i)
    state->bytes[i] = (unsigned char)(i + 1);

  buffer.data = state->bytes;
  buffer.ndim = 3;
  buffer.shape[0] = 2;
  buffer.shape[1] = 3;
  buffer.shape[2] = 2;
  buffer.strides[0] = 6;
  buffer.strides[1] = 2;
  buffer.strides[2] = 1;
  buffer.dtype = LMFLOW_DTYPE_U8;
  buffer.flags = LMFLOW_BUF_FLAG_READONLY;
  buffer.device = LMFLOW_DEVICE_CPU;
  packet = lmflow_packet_adopt_buffer(&buffer, 123, mat_release_reentrant, state);
  if (packet.owner == NULL) return NULL;
  LMFlowMat *mat = lmflow_mat_from_packet(&packet);
  if (mat == NULL) lmflow_packet_drop(&packet);
  return mat;
}

LMFlowStatus lmflow_c_fixture_mat_cow_reentrant_test(void) {
  MatReleaseState state = {0};
  LMFlowMat *mat = make_adopted_readonly_mat(&state);

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(mat != NULL);
  state.mat = mat;
  state.reenter = 1;
  LMFlowBuffer out;
  memset(&out, 0xa5, sizeof(out));
  CHECK(lmflow_mat_make_mutable_buffer(mat, &out) == LMFLOW_OK);
  CHECK((out.flags & LMFLOW_BUF_FLAG_READONLY) == 0);
  CHECK(out.data != state.bytes);
  CHECK(out.ndim == 3 && out.shape[0] == 2 && out.shape[1] == 3 &&
        out.shape[2] == 2);
  CHECK(state.calls == 1);
  CHECK(state.reenter == 0);
  CHECK(state.clone_rejected);
  CHECK(state.view_status == LMFLOW_ERR_STATE);
  CHECK(state.mutable_status == LMFLOW_ERR_STATE);
  CHECK(state.packet_empty);

  ((unsigned char *)out.data)[0] = 99;
  CHECK(state.bytes[0] == 1);
  LMFlowBuffer view;
  CHECK(lmflow_mat_as_buffer(mat, &view) == LMFLOW_OK);
  CHECK(view.data == out.data);
  CHECK((view.flags & LMFLOW_BUF_FLAG_READONLY) != 0);
  LMFlowMat *clone = lmflow_mat_clone(mat);
  CHECK(clone != NULL);
  lmflow_mat_free(clone);
  lmflow_mat_free(mat);
  mat = NULL;
  CHECK(state.calls == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  if (mat != NULL) lmflow_mat_free(mat);
  return LMFLOW_ERR_KERNEL;
}

LMFlowStatus lmflow_c_fixture_mat_cow_reentrant_free_noop_test(void) {
  MatReleaseState state = {0};
  LMFlowMat *mat = make_adopted_readonly_mat(&state);

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(mat != NULL);
  state.mat = mat;
  state.reenter = 1;
  state.free_only = 1;
  LMFlowBuffer out;
  memset(&out, 0xa5, sizeof(out));
  CHECK(lmflow_mat_make_mutable_buffer(mat, &out) == LMFLOW_OK);
  CHECK(state.calls == 1);
  CHECK(state.reenter == 0);
  CHECK(out.data != state.bytes);
  CHECK((out.flags & LMFLOW_BUF_FLAG_READONLY) == 0);

  /* The reentrant free was ignored, not deferred: the same handle is still
   * usable after the outer mutation returns and must be freed explicitly. */
  LMFlowBuffer view;
  CHECK(lmflow_mat_as_buffer(mat, &view) == LMFLOW_OK);
  CHECK(view.data == out.data);
  lmflow_mat_free(mat);
  mat = NULL;
  CHECK(state.calls == 1);
#undef CHECK
  return LMFLOW_OK;

fail:
  state.reenter = 0;
  if (mat != NULL) lmflow_mat_free(mat);
  return LMFLOW_ERR_KERNEL;
}

/* Failure fixture: node names select deterministic Initialize/BeginRun failures.
 * Every attempted cleanup callback also fails so the host must preserve all
 * failures without stopping best-effort cleanup or replacing the primary error. */
static int64_t failure_events[64];
static size_t failure_event_count;
static int failure_fail_initialize = 1;

static void failure_event(int64_t code) {
  if (failure_event_count < sizeof(failure_events) / sizeof(failure_events[0])) {
    failure_events[failure_event_count++] = code;
  }
}

static int failure_node_code(LMFlowContext *ctx, int64_t offset) {
  const char *name = lmflow_ctx_node_name(ctx);
  if (name != NULL && strcmp(name, "first") == 0) return (int)(offset + 1);
  if (name != NULL && strcmp(name, "broken") == 0) return (int)(offset + 2);
  if (name != NULL && strcmp(name, "never") == 0) return (int)(offset + 3);
  return 0;
}

static void *failure_create(void *factory) {
  (void)factory;
  failure_event_count = 0;
  return calloc(1, sizeof(int));
}

static void failure_get_contract(void *factory, LMFlowContract *contract) {
  (void)factory;
  (void)contract;
}

static LMFlowStatus failure_initialize(void *self, LMFlowContext *ctx) {
  (void)self;
  failure_event(failure_node_code(ctx, 0));
  if (failure_fail_initialize && strcmp(lmflow_ctx_node_name(ctx), "broken") == 0) {
    lmflow_ctx_set_error(ctx, "C initialize failed");
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static LMFlowStatus failure_begin(void *self, LMFlowContext *ctx) {
  (void)self;
  failure_event(failure_node_code(ctx, 10));
  if (strcmp(lmflow_ctx_node_name(ctx), "broken") == 0) {
    lmflow_ctx_set_error(ctx, "C begin failed");
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static LMFlowStatus failure_process(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_ERR_KERNEL;
}

static LMFlowStatus failure_end(void *self, LMFlowContext *ctx, uint32_t kind,
                                const char *error) {
  (void)self;
  failure_event(failure_node_code(ctx, 20));
  if (kind != LMFLOW_TERMINATION_ERROR || error == NULL ||
      strstr(error, "begin failed") == NULL) {
    return LMFLOW_ERR_KERNEL;
  }
  lmflow_ctx_set_error(ctx, "C end cleanup failed");
  return LMFLOW_ERR_KERNEL;
}

static LMFlowStatus failure_shutdown(void *self, LMFlowContext *ctx) {
  (void)self;
  failure_event(failure_node_code(ctx, 30));
  lmflow_ctx_set_error(ctx, "C shutdown cleanup failed");
  return LMFLOW_ERR_KERNEL;
}

static void failure_destroy(void *self) { free(self); }

LMFlowStatus lmflow_c_fixture_register_failure(const char *name, int fail_initialize) {
  failure_fail_initialize = fail_initialize;
  LMFlowKernelVTable table = {
      failure_create, failure_get_contract, failure_initialize, failure_begin,
      failure_process, failure_end, failure_shutdown, failure_destroy};
  return lmflow_register_kernel_with_language(
      name, &table, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}

void lmflow_c_fixture_failure_events(int64_t *out, size_t capacity, size_t *count) {
  size_t n = failure_event_count < capacity ? failure_event_count : capacity;
  if (out != NULL) memcpy(out, failure_events, n * sizeof(failure_events[0]));
  *count = n;
}

static int check_layout_error(const char *name, size_t size, size_t align) {
  const char *error = lmflow_last_error();
  char expected[64];
  if (error == NULL) return 1;
  snprintf(expected, sizeof(expected), "size=%zu", size);
  if (strstr(error, name) == NULL || strstr(error, expected) == NULL) return 1;
  snprintf(expected, sizeof(expected), "align=%zu", align);
  if (strstr(error, expected) == NULL) return 1;
  return strstr(error, "multiple of alignment") == NULL;
}

static LMFlowStatus layout_test_process(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_OK;
}

int lmflow_c_fixture_type_layout_validation_test(void) {
  const char *single_names[2] = {
      "lmflow.test.CImpossibleLayoutNine", "lmflow.test.CImpossibleLayoutOne"};
  const size_t single_sizes[2] = {9, 1};
  LMFlowKernelVTable table = {
      NULL, NULL, NULL, NULL, layout_test_process, NULL, NULL, NULL};
  LMFlowKernelRegistration kernel = {
      "__c_plugin_invalid_layout_test__", &table, NULL, LMFLOW_KERNEL_LANGUAGE_C};
  const char *valid_name = "lmflow.test.CPluginBatchLayoutValid";
  const char *invalid_name = "lmflow.test.CPluginBatchLayoutInvalid";
  uint64_t valid_id = lmflow_type_id(valid_name);
  uint64_t invalid_id = lmflow_type_id(invalid_name);
  LMFlowTypeRegistration types[2] = {
      {valid_id, valid_name, 8, 8}, {invalid_id, invalid_name, 9, 8}};

  if (valid_id < 16 || invalid_id < 16) return 1;
  for (size_t i = 0; i < 2; ++i) {
    uint64_t id = lmflow_type_id(single_names[i]);
    if (id < 16) return 1;
    if (lmflow_register_type_descriptor(id, single_names[i], single_sizes[i], 8) !=
        LMFLOW_ERR_INVALID_ARG) return 1;
    if (check_layout_error(single_names[i], single_sizes[i], 8) != 0) return 1;
    if (lmflow_type_size(id) != 0 || lmflow_type_align(id) != 0) return 1;
    if (lmflow_register_type_descriptor(id, single_names[i], 16, 8) != LMFLOW_OK) return 1;
    if (lmflow_type_size(id) != 16 || lmflow_type_align(id) != 8) return 1;
  }

  if (lmflow_register_plugin_batch(&kernel, 1, types, 2) != LMFLOW_ERR_INVALID_ARG) return 1;
  if (check_layout_error(invalid_name, 9, 8) != 0) return 1;
  if (lmflow_type_size(valid_id) != 0 || lmflow_type_align(valid_id) != 0 ||
      lmflow_type_size(invalid_id) != 0 || lmflow_type_align(invalid_id) != 0) return 1;
  LMFlowKernelRunner *runner = lmflow_kernel_runner_new(kernel.name, 0, 0);
  if (runner != NULL) {
    lmflow_kernel_runner_free(runner);
    return 1;
  }

  types[1].size = 16;
  if (lmflow_register_plugin_batch(&kernel, 1, types, 2) != LMFLOW_OK) return 1;
  if (lmflow_type_size(valid_id) != 8 || lmflow_type_align(valid_id) != 8 ||
      lmflow_type_size(invalid_id) != 16 || lmflow_type_align(invalid_id) != 8) return 1;
  runner = lmflow_kernel_runner_new(kernel.name, 0, 0);
  if (runner == NULL) return 1;
  lmflow_kernel_runner_free(runner);
  return 0;
}

/* Borrowed input handles stay callback-scoped: clone before transferring ownership. */
static LMFlowStatus borrowed_clone_process(void *self, LMFlowContext *ctx) {
  LMFlowPacket borrowed;
  LMFlowPacket cloned;
  int64_t before = 0;
  int64_t after = 0;
  (void)self;

  borrowed = lmflow_ctx_input(ctx, 0);
  if (borrowed.owner == NULL || borrowed.payload == NULL ||
      !lmflow_packet_as_i64(&borrowed, &before) || before != 42 ||
      borrowed.timestamp != 7) {
    lmflow_ctx_set_error(ctx, "borrowed input was not readable before clone");
    return LMFLOW_ERR_KERNEL;
  }
  cloned = lmflow_packet_clone(&borrowed);
  if (cloned.owner == NULL) {
    lmflow_ctx_set_error(ctx, "borrowed input clone did not acquire ownership");
    return LMFLOW_ERR_KERNEL;
  }
  lmflow_ctx_emit(ctx, 0, cloned);

  /* Emitting the owned clone must not invalidate the original borrowed handle. */
  if (borrowed.owner == NULL || borrowed.payload == NULL ||
      !lmflow_packet_as_i64(&borrowed, &after) || after != before ||
      borrowed.timestamp != 7) {
    lmflow_ctx_set_error(ctx, "borrowed input changed after clone transfer");
    return LMFLOW_ERR_KERNEL;
  }
  return LMFLOW_OK;
}

static void borrowed_clone_get_contract(void *factory, LMFlowContract *contract) {
  (void)factory;
  lmflow_contract_input_set_type(contract, 0, LMFLOW_TYPE_I64);
  lmflow_contract_output_set_type(contract, 0, LMFLOW_TYPE_I64);
}

static LMFlowKernelVTable borrowed_clone_kernel = {
    NULL, borrowed_clone_get_contract, NULL, NULL,
    borrowed_clone_process, NULL, NULL, NULL};

LMFlowStatus lmflow_c_fixture_borrowed_packet_clone_test(void) {
  static const char *name = "c-fixture-borrowed-packet-clone";
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket packet = {0};
  int64_t value = 0;

#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "C fixture failed at line %d: %s: %s\n", __LINE__, #expr, \
          lmflow_last_error()); \
  goto fail; } } while (0)

  CHECK(lmflow_register_kernel_with_language(
            name, &borrowed_clone_kernel, NULL, LMFLOW_KERNEL_LANGUAGE_C) == LMFLOW_OK);
  runner = lmflow_kernel_runner_new(name, 1, 1);
  CHECK(runner != NULL);
  CHECK(lmflow_kernel_runner_initialize(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_begin_run(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_add_input(
            runner, 0, lmflow_packet_from_i64(42, 7)) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_process(runner, 7) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 42 &&
        packet.timestamp == 7 && packet.owner != NULL);
  lmflow_packet_drop(&packet);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) ==
        LMFLOW_ERR_WOULD_BLOCK);
  CHECK(lmflow_kernel_runner_end_run(
            runner, LMFLOW_TERMINATION_KIND_NORMAL, NULL) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown(runner) == LMFLOW_OK);
#undef CHECK
  lmflow_kernel_runner_free(runner);
  return LMFLOW_OK;

fail:
  lmflow_packet_drop(&packet);
  if (runner != NULL) lmflow_kernel_runner_free(runner);
  return LMFLOW_ERR_KERNEL;
}

uint32_t lmflow_c_fixture_table_size(void) { return (uint32_t)sizeof(LMFlowKernelVTable); }
uint32_t lmflow_c_fixture_registration_size(void) { return (uint32_t)sizeof(LMFlowKernelRegistration); }
uint32_t lmflow_c_fixture_api_size(void) { return (uint32_t)sizeof(LMFlowKernelPluginApi); }

static LMFlowStatus fixture_noop_process(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_OK;
}

/* A real ABI-3 plugin: both staged registrations must become visible atomically. */
static LMFlowKernelVTable fixture_plugin = {
    NULL, NULL, NULL, NULL, fixture_noop_process, NULL, NULL, NULL};

uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }
uint32_t lmflow_kernel_plugin_core_abi_version(void) { return LMFLOW_ABI_VERSION; }

LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  if (api == NULL || api->struct_size < sizeof(LMFlowKernelPluginApi) ||
      api->abi_version != LMFLOW_KERNEL_PLUGIN_ABI_VERSION ||
      api->register_kernel == NULL || api->core_abi_version == NULL ||
      api->core_abi_version() != LMFLOW_ABI_VERSION) {
    if (api != NULL && api->set_error != NULL) api->set_error("C fixture: incompatible host API");
    return LMFLOW_ERR_UNSUPPORTED;
  }
  if (api->register_kernel("c-fixture-plugin-a", &fixture_plugin, NULL,
                           LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  if (api->register_kernel("c-fixture-plugin-b", &fixture_plugin, NULL,
                           LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_OK;
}
