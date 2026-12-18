#include "lmflow/flow.h"
#include "lmflow/plugin.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* This file is compiled as C, not C++. It exercises the public headers and the
 * real native callback ABI instead of reinterpreting Rust vtables in a test. */

static LMFlowKernelV5Table fixture_v5;
static int64_t fixture_events[64];
static size_t fixture_event_count;
static int fixture_initialized;
static int fixture_shutdown;
static int fixture_destroyed;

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
  event(3);
  lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(13, LMFLOW_TS_UNSET));
  lmflow_ctx_source_done(ctx);
  return LMFLOW_OK;
}

static LMFlowStatus fixture_end(void *self, LMFlowContext *ctx, uint32_t kind,
                                const char *error) {
  (void)self;
  (void)ctx;
  event(4);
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
  fixture_v5.create = fixture_create;
  fixture_v5.get_contract = fixture_get_contract;
  fixture_v5.initialize = fixture_initialize;
  fixture_v5.begin_run = fixture_begin;
  fixture_v5.process = fixture_process;
  fixture_v5.end_run = fixture_end;
  fixture_v5.shutdown = fixture_shutdown_cb;
  fixture_v5.destroy = fixture_destroy;
  return lmflow_register_kernel_v5_with_language(
      name, &fixture_v5, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}

void lmflow_c_fixture_events(int64_t *out, size_t capacity, size_t *count) {
  size_t n = fixture_event_count < capacity ? fixture_event_count : capacity;
  if (out != NULL) memcpy(out, fixture_events, n * sizeof(fixture_events[0]));
  *count = n;
}

int lmflow_c_fixture_instance_counts(int *initialized, int *shutdown, int *destroyed) {
  *initialized = fixture_initialized;
  *shutdown = fixture_shutdown;
  *destroyed = fixture_destroyed;
  return (int)fixture_event_count;
}

LMFlowStatus lmflow_c_fixture_self_test(void) {
  LMFlowKernelRunner *runner = NULL;
  LMFlowPacket packet;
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
  CHECK(lmflow_kernel_runner_initialize_v5(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_initialize_v5(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_begin_run_v5(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_begin_run_v5(runner) == LMFLOW_OK);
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

  CHECK(lmflow_kernel_runner_end_run_v5(
            runner, LMFLOW_TERMINATION_ERROR, "primary failure") == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_termination_v5(runner, &kind, &error) == LMFLOW_OK);
  CHECK(kind == LMFLOW_TERMINATION_ERROR);
  CHECK(error != NULL && strcmp(error, "primary failure") == 0);
  /* A later attempt cannot rewrite the immutable termination. */
  CHECK(lmflow_kernel_runner_end_run_v5(runner, LMFLOW_TERMINATION_NORMAL, NULL) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_termination_v5(runner, &kind, &error) == LMFLOW_OK);
  CHECK(kind == LMFLOW_TERMINATION_ERROR);

  CHECK(lmflow_kernel_runner_begin_run_v5(runner) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_try_next(runner, 0, &packet) == LMFLOW_OK);
  CHECK(lmflow_packet_as_i64(&packet, &value) && value == 12);
  lmflow_packet_drop(&packet);
  CHECK(lmflow_kernel_runner_end_run_v5(runner, LMFLOW_TERMINATION_CANCELLED, NULL) == LMFLOW_OK);
  CHECK(lmflow_kernel_runner_shutdown_v5(runner) == LMFLOW_ERR_KERNEL);
  CHECK(lmflow_kernel_runner_shutdown_v5(runner) == LMFLOW_ERR_KERNEL);
  report = lmflow_kernel_runner_cleanup_report_json_v5(runner);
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
  LMFlowKernelV5Table table = {
      failure_create, failure_get_contract, failure_initialize, failure_begin,
      failure_process, failure_end, failure_shutdown, failure_destroy};
  return lmflow_register_kernel_v5_with_language(
      name, &table, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}

void lmflow_c_fixture_failure_events(int64_t *out, size_t capacity, size_t *count) {
  size_t n = failure_event_count < capacity ? failure_event_count : capacity;
  if (out != NULL) memcpy(out, failure_events, n * sizeof(failure_events[0]));
  *count = n;
}

uint32_t lmflow_c_fixture_v5_table_size(void) { return (uint32_t)sizeof(LMFlowKernelV5Table); }
uint32_t lmflow_c_fixture_v5_registration_size(void) { return (uint32_t)sizeof(LMFlowKernelV5Registration); }
uint32_t lmflow_c_fixture_v3_api_size(void) { return (uint32_t)sizeof(LMFlowKernelPluginApiV3); }

static LMFlowStatus fixture_noop_process(void *self, LMFlowContext *ctx) {
  (void)self;
  (void)ctx;
  return LMFLOW_OK;
}

/* A real mixed v2-prefix/v5 plugin: both staged registrations must become visible. */
static LMFlowKernelVTable fixture_v4 = {
    NULL, NULL, NULL, fixture_noop_process, NULL, NULL};
static LMFlowKernelV5Table fixture_plugin_v5 = {
    NULL, NULL, NULL, NULL, fixture_noop_process, NULL, NULL, NULL};

uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION_V5; }

LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *legacy_api) {
  /* ABI 3 deliberately preserves the v2 declaration/prefix. The loader has
   * negotiated version 3 before casting to the extended view. */
  const LMFlowKernelPluginApiV3 *api = (const LMFlowKernelPluginApiV3 *)legacy_api;
  if (api == NULL || api->struct_size < sizeof(LMFlowKernelPluginApiV3) ||
      api->abi_version != LMFLOW_KERNEL_PLUGIN_ABI_VERSION_V5 ||
      api->register_kernel == NULL || api->register_kernel_v5 == NULL ||
      api->core_abi_v5 == NULL || api->core_abi_v5() != LMFLOW_KERNEL_ABI_VERSION_V5) {
    if (api != NULL && api->set_error != NULL) api->set_error("C fixture: incompatible host API");
    return LMFLOW_ERR_UNSUPPORTED;
  }
  if (api->register_kernel("c-fixture-plugin-v4", &fixture_v4, NULL,
                           LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  if (api->register_kernel_v5("c-fixture-plugin-v5", &fixture_plugin_v5, NULL,
                              LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_OK;
}
