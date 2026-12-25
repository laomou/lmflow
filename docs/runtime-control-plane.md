# Zero-Downtime Runtime Control Plane (Live Options Updates)

LMFlow supports updating node options—such as detection confidence thresholds,
crop/ROI geometry, active `route` rules, or RTSP polling parameters—on a
running graph **without tearing down, pausing, or rebuilding the graph** and
with **zero dropped frames**.

---

## Additive ABI Contract (Core ABI v6 / Plugin ABI v3)

All control-plane APIs are strictly additive extensions to **Core ABI v6**
(`LMFLOW_ABI_VERSION == 6`) and **Plugin ABI v3**
(`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3`). `LMFlowKernelVTable` remains
unchanged (64 bytes), and plugins compiled against v0.5–v0.7 headers remain
binary-compatible without recompilation.

### Core C ABI (`lmflow/flow.h`)

- **Kernel hook registration:**
  - `typedef LMFlowStatus (*LMFlowOnOptionsUpdatedFn)(void* self, LMFlowContext* cc);`
  - `LMFlowKernelHooks { uint32_t struct_size; LMFlowOnOptionsUpdatedFn on_options_updated; }`
  - `lmflow_register_kernel_hooks(const char* name, const LMFlowKernelHooks* hooks)`
  - `lmflow_register_plugin_batch_with_hooks(kernels, kcnt, types, tcnt, hooks, hcnt)`
- **Context inspection:**
  - `uint64_t lmflow_ctx_options_version(const LMFlowContext* ctx)` — returns the
    monotonically increasing options revision active for the current callback
    (starts at `0` at graph initialization).
- **Graph control plane:**
  - `LMFLOW_OPTIONS_MERGE_PATCH` (`0`, RFC 7396 recursive JSON object merge; `null` deletes a key)
  - `LMFLOW_OPTIONS_REPLACE` (`1`, full replacement of the node's options object)
  - `lmflow_graph_update_node_options(g, node, json)`
  - `lmflow_graph_update_node_options_ex(g, node, json, mode, effective_ts, version_out)`
  - `lmflow_graph_node_options_json(g, node, json_out, version_out)`
- **Single-kernel test harness:**
  - `lmflow_kernel_runner_update_options_json(r, json, mode, version_out)`
  - `lmflow_kernel_runner_options_version(r)`

### Plugin ABI v3 (`lmflow/plugin.h` & `lmflow/plugin.hpp`)

- `LMFlowKernelPluginApi` appends `register_kernel_hooks` at offset `40`
  after `core_abi_version` (total size `48` bytes; base v3 size is
  `LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE == 40`).
- `lmflow/plugin.hpp` checks `api->struct_size >= LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE`,
  copies `min(api->struct_size, sizeof(LMFlowKernelPluginApi))` into a zero-initialized
  struct, and invokes `register_kernel_hooks` only when non-`NULL`, preserving
  bidirectional binary compatibility with v0.5–v0.7 hosts and plugins.

---

## Thread Safety, Timestamp Determinism, and Rollback Semantics

1. **Non-blocking host update with synchronous validation:**
   Calling `update_node_options` / `update_node_options_ex` never blocks on worker
   threads and never holds any engine lock across kernel callbacks (invariant R1).
   It synchronously validates:
   - Graph state is not `Terminated` (`LMFLOW_ERR_STATE`).
   - Target node exists (`LMFLOW_ERR_NOT_FOUND`). Block stages are addressed via
     `"<block>/<stage>"` or `"<block>/block[i]"`.
   - Payload is a valid JSON object (`LMFLOW_ERR_INVALID_ARG`).
   - `effective_ts` is either `LMFLOW_TS_UNSET` (immediate on next claimed invocation)
     or a valid in-stream timestamp strictly greater than the node's last claimed
     invocation timestamp (`LMFLOW_ERR_STATE` if stale).
   - For `type: route` nodes, the resulting `RouteConfig` is validated against the
     node's declared output ports and metadata predicates synchronously before
     enqueueing.
2. **Deterministic cutover at claim boundaries:**
   - Pending updates are applied at `try_claim` time: immediate updates take effect
     on the next claimed invocation; scheduled updates take effect on the first
     invocation whose `input_ts >= effective_ts`.
   - Kernels without an `on_options_updated` hook receive the updated `Arc<Options>`
     automatically on the next `Process` invocation (reading `cc.option_*()` on
     each call observes new values immediately; `const char*` pointers returned by
     `lmflow_ctx_option_str` remain valid for the entire callback).
3. **Exclusive hook serialization for `max_in_flight > 1`:**
   - When a node with an `on_options_updated` hook has a due update, the scheduler
     drains in-flight `Process` slots (`in_flight == 0`) before executing the hook on
     a worker thread with **zero engine locks held**, preventing any concurrent
     overlap between `on_options_updated` and `Process`.
   - Inside `on_options_updated`, calling `emit` or `set_next_bound` is rejected
     with `LMFLOW_ERR_STATE`.
4. **Atomic rollback on hook failure (zero dropped frames):**
   - If `on_options_updated` returns a non-OK status (or raises a Python exception),
     the engine logs a `WARN` diagnostic, rolls the node's active options and
     `options_version` back to the last committed revision, and continues processing
     the current invocation without dropping the frame or failing the graph.
5. **Lock-free `route` live rule switching:**
   - `route` nodes snapshot an immutable `Arc<RouteGeneration>` per invocation so
     even `max_in_flight > 1` routers switch rules deterministically at `effective_ts`
     with zero data races.
6. **Multi-run persistence (`Graph::reset()`):**
   - Committed live options and `options_version` persist across `Graph::reset()`;
     any unapplied pending updates (immediate or scheduled) and `last_claimed_ts`
     from the ended run are cleared.

---

## Language Usage

### C++ (`lmflow/flow.hpp`)

Override `OnOptionsUpdated(Context& cc)` on any `lmflow::Kernel` subclass.
`LMFLOW_REGISTER_KERNEL` / `RegisterKernel<T>` automatically detects the
override at compile time and registers `LMFlowKernelHooks` (both static and
Plugin ABI v3 builds):

```cpp
class DetectorKernel final : public lmflow::Kernel {
 public:
  lmflow::Status BeginRun(lmflow::Context& cc) override { return Load(cc); }
  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override { return Load(cc); }
  lmflow::Status Process(lmflow::Context& cc) override { /* uses threshold_ */ }
 private:
  lmflow::Status Load(lmflow::Context& cc) {
    double t = cc.OptionF64("confidence_threshold", 0.5);
    if (t < 0.0 || t > 1.0) return cc.Fail("confidence_threshold out of range");
    threshold_ = t;
    return lmflow::Status::Ok();
  }
  double threshold_ = 0.5;
};

// Host thread (while graph is running):
g.update_node_options("detect", R"({"confidence_threshold": 0.75})");
g.update_node_options_ex("crop", R"({"x": 64, "y": 64, "width": 320, "height": 320})",
                         LMFLOW_OPTIONS_MERGE_PATCH, /*effective_ts=*/120);
```

### Rust (`lmflow-core`)

Implement `Kernel::on_options_updated(&mut self, cc: &mut KernelCtx<'_>)` and
call `graph.update_node_options(node, json)` or
`graph.update_node_options_ex(node, json, mode, effective_ts)`.

### Python (`lmflow`)

Implement `def on_options_updated(self, cc: Context) -> None:` on an
`@lmflow.kernel` class, and update from host code:

```python
ver = graph.update_node_options("detect", {"confidence_threshold": 0.8}, effective_ts=42)
current_json = graph.node_options_json("detect")
current_ver = graph.node_options_version("detect")
```

---

## Live-Updatable Built-in Kernels & Verified Pipelines

- **Built-in C++ kernels with `OnOptionsUpdated`:** `CropKernel`, `ResizeKernel`,
  `FilterKernel`, `ClampKernel`, `ScaleKernel`, `AffineKernel`.
- **Built-in `type: route` nodes:** live `mode`, `unmatched`, and `routes` updates.
- **Android CameraX Vision (`lmflow/examples/android/camerax_vision`):**
  `CameraVisionKernel` (`edge_threshold`, `overlay_alpha`, `enable_overlay`),
  `ResizeKernel` dimensions, `VisionEngine::UpdateNodeOptions`, and Kotlin JNI
  `LmFlowVisionEngine.updateNodeOptions(...) / nodeOptionsJson(...)` verified with
  zero dropped frames and zero buffer-lease leaks.
- **Desktop RTSP Plugin (`plugins/lmflow-rtsp`):**
  `RtspSourceKernel` supports live updates to `poll_interval_ms`, `io_timeout_ms`,
  `reconnect_delay_ms`, `max_retries`, `max_frames`, and `depacketize` without
  disconnecting the live RTSP session, while rejecting structural `url` / `transport`
  / `media_type` changes via atomic rollback.

---

## Opt-In Web Inspector Live Control Panel (`lmflow run --ui-control`)

By default, `lmflow run --ui` starts a **strictly read-only** embedded inspector
(all mutating HTTP methods return `405 Method Not Allowed` and control endpoints
return `403 Forbidden`). Pass `--ui-control` to opt into the interactive live
control panel in the same zero-CDN Web UI:

```bash
# Loopback-only live control (defaults bind address to 127.0.0.1:8080)
lmflow run pipeline.yaml --ui 127.0.0.1:8080 --ui-control

# Non-loopback bind requires a Bearer token (via flag or LMFLOW_UI_CONTROL_TOKEN)
LMFLOW_UI_CONTROL_TOKEN="replace-with-random-secret" \
  lmflow run pipeline.yaml --ui 0.0.0.0:8080 --ui-control
```

### Security Defaults

- **Read-only by default:** `--ui-control` is strictly opt-in.
- **Non-loopback fail-fast:** Binding `--ui-control` to any non-loopback
  address without `--ui-control-token` / `LMFLOW_UI_CONTROL_TOKEN` fails at
  startup before launching graph worker threads.
- **Origin / DNS-rebinding guard:** `POST` requests carrying a cross-origin
  `Origin` header (or an unauthenticated loopback `POST` with a mismatched
  `Host`/`Origin` host) are rejected with `403 Forbidden`.
- **Constant-time Bearer check:** When a token is configured, `GET` and `POST`
  on `/api/nodes/<name>/options` require `Authorization: Bearer <token>`
  (returning `401 Unauthorized` otherwise).

### Control HTTP API

- `GET /api/nodes/<name>/options` — returns the target node's active options
  JSON, `version`, `pending_updates`, `applied_updates`, `rejected_updates`,
  `last_rejected_version`, `last_rejection_error`, and `block_stages` /
  `route` metadata. Block stages use URL-encoded `%2F`
  (e.g. `/api/nodes/prep%2Fresize/options`).
- `POST /api/nodes/<name>/options` — accepts
  `{"options": { ... }, "mode": "merge_patch" | "replace", "effective_ts": <i64|null>, "wait_ms": <0..5000>}`.
  - Synchronous validation failures (malformed JSON, invalid route config, unknown
    node, stale `effective_ts`) return `400` / `404` / `409`.
  - When `wait_ms` is positive (default `350` ms in the UI), the endpoint
    short-polls until the worker thread applies or rolls back the update:
    `200 OK` (`status: "applied"`), `202 Accepted` (`status: "pending"` for
    future `effective_ts` or idle nodes), or `422 Unprocessable Entity`
    (`status: "rolled_back"` with `last_rejection_error` populated from the
    kernel's `OnOptionsUpdated` failure).

---

## Built-In Live Media & Text Preview (`--ui-preview` / `--ui-keep-open`)

When a graph uses official media, text, or audio kernels, `lmflow run <graph.yaml> --ui`
automatically surfaces a collapsible **Live Preview** strip above the DAG in the same
zero-CDN Web UI—no external dashboard server or YAML changes required.

### Auto-Discovered Kernels

| Modality | Supported Kernels | Preview Endpoint |
| --- | --- | --- |
| Live video (MJPEG) | `MjpegHttpSink` (loopback only) | `GET /api/preview/<node>/stream`, `/frame` |
| Still / updated image | `ImageRead` (source mode), `ImageWrite` | `GET /api/preview/<node>/frame` |
| Streaming / JSONL text | `TextStreamSink`, `TranscriptSink`, `OnnxJsonSink` | `GET /api/preview/<node>/text` |
| WAV audio (Range 206) | `WavAudioSink`, `WavAudioSource`, `AudioPlaybackSink` (`wav`), `AudioCaptureSource` (`wav`) | `GET /api/preview/<node>/audio` |

### CLI Flags & Security Defaults

```bash
# Loopback bind: live preview is enabled automatically when supported nodes exist
lmflow run multimodal.yaml --ui 127.0.0.1:8080 --ui-keep-open

# Explicitly disable preview endpoints even on loopback
lmflow run multimodal.yaml --ui 127.0.0.1:8080 --no-ui-preview

# Non-loopback bind: preview is OFF by default; pass --ui-preview to opt in
lmflow run multimodal.yaml --ui 0.0.0.0:8080 --ui-preview
```

- **Strictly read-only:** Preview endpoints only accept `GET` and `HEAD` (even when
  `--ui-control` is enabled, `POST` returns `405 Method Not Allowed`).
- **Allowlist-only & no path leakage:** Only nodes explicitly declared in the loaded
  graph are exposed via opaque node-scoped URLs; `/api/snapshot` never exposes local
  filesystem paths or internal host/port strings.
- **SSRF & resource bounds:** `MjpegHttpSink` relays strictly require loopback hosts
  and cap concurrent relay streams (`8`) with bounded response sizes.
- **Keep-open post-run inspection (`--ui-keep-open`):** Captures final MJPEG frames
  before shutdown and keeps the Web UI running after finite graphs terminate (serving
  final DAG metrics, text outputs, and playable WAV audio) until Ctrl-C.
