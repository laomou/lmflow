# lmflow-jsonl

Out-of-tree C++17 LMFlow kernel plugin for JSONL / NDJSON input and output. It builds against a prebuilt LMFlow `v0.5.1+` native SDK (Core ABI v6 / Plugin ABI v3) and does not require cloning or modifying the LMFlow monorepo.

## Kernels

### `JsonlSource`

Reads one JSON object per line from a file and emits each line unchanged as a `Str` packet.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `path` | string | required | Input JSONL/NDJSON path. |
| `timestamp_field` | string | `""` | Top-level field containing a non-negative integer microsecond timestamp. Empty or omitted uses sequential indices starting at zero. |
| `on_error` | string | `"fail"` | `fail` stops on malformed input; `skip` logs and skips malformed lines. |

The parser requires a top-level JSON object and validates nested values, escapes, numbers, and Unicode. CRLF input is accepted. Blank lines are malformed. When `timestamp_field` is set, the field must exist exactly once and contain an integer that fits in `int64_t`; timestamps must be monotonic non-decreasing and within LMFlow's legal timestamp range.

`BeginRun` reopens the file and resets sequential timestamps and counters. EOF calls `SourceDone`; `EndRun` and `Shutdown` close the stream. Counters: `lines_read`, `lines_emitted`, `lines_skipped`.

### `JsonlSink`

Consumes `Str` packets and writes one NDJSON line per packet.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `path` | string | required | Output JSONL/NDJSON path. |
| `flush_each` | bool | `false` | Flush after every line. |

`BeginRun` truncates the output file. `EndRun` and `Shutdown` flush and close it; shutdown is idempotent. Counter: `lines_written`.

## Build and test

Download a native SDK archive from [LMFlow Releases](https://github.com/laomou/lmflow/releases), or install one from an existing LMFlow build with `cmake --install <build-dir> --prefix <sdk-dir>`.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/sdk"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CTest runs:

1. `jsonl_kernel_test` — standalone `lmflow::KernelRunner` tests for parsing, timestamps, malformed-line policy, EOF, reset semantics, sink flushing/truncation, option validation, and payload type errors.
2. `jsonl_cli_smoke` — verifies `lmflow kernels --json --contracts`, runs the sample graph with `check-config` and `run`, and checks output, trace, and diagnostic files.

The CLI smoke test is added when the SDK provides `lmflow::cli` and Python 3 is available.

## Run the sample graph

```bash
export LMFLOW_KERNEL_PATH="$PWD/build"

./sdk/bin/lmflow kernels --json --contracts

./sdk/bin/lmflow run examples/pipeline.yaml \
  --trace build/pipeline.trace.json \
  --diag-dot build/pipeline.diag.dot \
  -- \
  input_path="$PWD/examples/input.jsonl" \
  output_path="$PWD/build/output.jsonl"
```

The sample wires `JsonlSource -> JsonlSink` using implicit same-name edges and task parameters for file paths.

## Project layout

| Path | Purpose |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | `find_package(lmflow)` + `lmflow_add_plugin()` + CTest wiring |
| [`plugin.yaml`](plugin.yaml) | ABI versions, kernel contracts, options, and counters |
| [`src/jsonl_kernel.hpp`](src/jsonl_kernel.hpp) | Parser and both kernel implementations |
| [`src/plugin.cc`](src/plugin.cc) | Plugin registration and required ABI entry points |
| [`tests/jsonl_kernel_test.cc`](tests/jsonl_kernel_test.cc) | KernelRunner unit tests |
| [`tests/cli_smoke.py`](tests/cli_smoke.py) | CLI contract and pipeline smoke test |
| [`examples/pipeline.yaml`](examples/pipeline.yaml) | Runnable source-to-sink graph |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Linux x86_64 and macOS arm64 CI |

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
