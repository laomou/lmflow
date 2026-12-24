# lmflow-jsonl

In-repo C++17 LMFlow kernel plugin (`plugins/lmflow-jsonl/`) for JSONL / NDJSON input and output. It builds via `find_package(lmflow CONFIG REQUIRED)` and `lmflow_add_plugin()` against an installed or prebuilt LMFlow `v0.5.1+` native SDK (Core ABI v6 / Plugin ABI v3) with zero Core ABI changes.

## Kernels

### `JsonlSource`

Reads one UTF-8 JSON object per line from a file and emits each line unchanged as a `Str` packet.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `path` | string | required | Input JSONL/NDJSON path. |
| `timestamp_field` | string | `""` | Top-level field containing a non-negative integer microsecond timestamp. Empty or omitted uses sequential indices starting at zero. |
| `on_error` | string | `"fail"` | `fail` stops on invalid records; `skip` logs a warning and skips them without advancing the timestamp watermark. |

The parser requires a top-level JSON object and validates nested values, escapes, numbers, Unicode escapes, and strict RFC 3629 UTF-8 byte sequences. Trailing CRLF line endings are accepted; blank lines and mid-line bare CR/LF are rejected. When `timestamp_field` is set, the field must exist exactly once, contain an integer within `[0, LMFLOW_TS_MAX]`, and be **strictly increasing** across emitted records (matching LMFlow's stream timestamp-bound rule). Under `on_error: skip`, malformed JSON/UTF-8 lines, missing or out-of-range timestamps, and non-increasing timestamps are all logged and skipped consistently.

`BeginRun` reopens the file and resets sequential timestamps and counters. EOF calls `SourceDone`; `EndRun` and `Shutdown` close the stream. Counters: `lines_read`, `lines_emitted`, `lines_skipped`.

### `JsonlSink`

Consumes single-line `Str` packets and writes one NDJSON line per packet.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `path` | string | required | Output JSONL/NDJSON file path. |
| `flush_each` | bool | `false` | Flush after every line. |
| `validate_json` | bool | `false` | When `true`, validates that each incoming `Str` is a valid single-line UTF-8 JSON object before writing. |

`JsonlSink` always rejects inputs containing embedded `\r` or `\n` so NDJSON line framing cannot be corrupted. By default (`validate_json: false`), it writes pre-serialized single-line `Str` payloads without re-parsing JSON; set `validate_json: true` when consuming untrusted upstream strings. `BeginRun` truncates the output file. `EndRun` and `Shutdown` flush and close it; shutdown is idempotent. Counter: `lines_written`.

## Build and test

Install an SDK from this repository (`cmake --install <build-dir> --prefix <sdk-dir>`) or unpack a release archive from [LMFlow Releases](https://github.com/lmflow-ai/lmflow/releases):

```bash
cmake -S plugins/lmflow-jsonl -B build-jsonl \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/path/to/lmflow-sdk"
cmake --build build-jsonl --parallel
ctest --test-dir build-jsonl --output-on-failure
```

CTest runs:

1. `jsonl_kernel_test` — `lmflow::KernelRunner` and end-to-end `LMFlowGraph` tests for parsing, RFC 3629 UTF-8 validation, strict monotonic timestamps, `on_error` fail/skip policy, EOF, `reset()` semantics, sink framing/JSON validation/flushing/truncation, counters, and option/type errors.
2. `jsonl_cli_smoke` — verifies `lmflow kernels --json --contracts`, runs the sample graph with `check-config` and `run`, and checks output bytes, counters, trace, and diagnostic files.

The CLI smoke test is added when the SDK provides `lmflow::cli` and Python 3 is available. In repository CI, root `.github/workflows/ci.yml` builds and runs CTest for every `plugins/*/` plugin on Linux; the scheduled `.github/workflows/macos-ci.yml` performs the equivalent macOS verification against the freshly installed SDK.

## Run the sample graph

```bash
export LMFLOW_KERNEL_PATH="$PWD/build-jsonl"

/path/to/lmflow-sdk/bin/lmflow kernels --json --contracts

/path/to/lmflow-sdk/bin/lmflow run plugins/lmflow-jsonl/examples/pipeline.yaml \
  --trace build-jsonl/pipeline.trace.json \
  --diag-dot build-jsonl/pipeline.diag.dot \
  -- \
  input_path="$PWD/plugins/lmflow-jsonl/examples/input.jsonl" \
  output_path="$PWD/build-jsonl/output.jsonl"
```

The sample wires `JsonlSource -> JsonlSink` using implicit same-name edges and task parameters for file paths.

## Project layout

| Path | Purpose |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | `find_package(lmflow)` + `lmflow_add_plugin()` + CTest wiring |
| [`plugin.yaml`](plugin.yaml) | ABI versions, kernel contracts, options, and counters |
| [`src/jsonl_kernel.hpp`](src/jsonl_kernel.hpp) | Parser and both kernel implementations |
| [`src/plugin.cc`](src/plugin.cc) | Plugin registration and required ABI entry points |
| [`tests/jsonl_kernel_test.cc`](tests/jsonl_kernel_test.cc) | `KernelRunner` and `Graph` unit/integration tests |
| [`tests/cli_smoke.py`](tests/cli_smoke.py) | CLI contract and pipeline smoke test |
| [`examples/pipeline.yaml`](examples/pipeline.yaml) | Runnable source-to-sink graph |

## License

Apache-2.0 — see the repository root [`LICENSE`](../../LICENSE).
