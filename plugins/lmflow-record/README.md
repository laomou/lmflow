# lmflow-record

Deterministic multi-port packet recording, offline replay, and golden-output diff harness for LMFlow (Plugin ABI v3 / Core ABI v6).

## Features

- **Compact, self-describing `.lmrec` v1 binary container** (`LMREC01` header + port table + per-record IEEE 802.3 CRC32 framing + `EOS1` trailer).
- **Full packet fidelity**: captures and restores exact monotonic timestamps, sorted typed packet metadata (`i64`, `f64`, `bool`, `str`), all built-in types (`Bytes`, `I64`, `F64`, `Bool`, `Str`, strided/dense `LMFlowBuffer` across all 9 dtypes), and registered custom C++ structs (`type_id >= 16`, verified against `lmflow_type_size` / `lmflow_type_align` / `lmflow_type_id`).
- **`PacketRecorder` (multi-port sink)**: attach via zero-copy fan-out to any 1..N edges in a live graph.
- **`PacketReplayer` (multi-port source)**: replays recordings either at `pace: full_speed` (deterministic CI regression runs) or `pace: realtime` with configurable `speed` multiplier (cooperative `SourceYield` pacing), `port_map: name | index | name_or_index`, and `start_ts` / `end_ts` incident window slicing.
- **`lmflow-record-diff` golden-test harness**: inspects `.lmrec` recordings and compares golden vs actual recordings bit-exactly or with configurable `--float-atol` / `--float-rtol` and `--ignore-metadata-key` filters (JSON output + CI-friendly exit codes `0` match / `1` mismatch / `2` error).

## Build & Test against Installed LMFlow SDK

```bash
cmake -S plugins/lmflow-record -B plugins/lmflow-record/build -DCMAKE_PREFIX_PATH=/path/to/lmflow-sdk
cmake --build plugins/lmflow-record/build --parallel
ctest --test-dir plugins/lmflow-record/build --output-on-failure
```

## CLI Workflow

```bash
# Record live streams
LMFLOW_KERNEL_PATH=plugins/lmflow-record/build \
  lmflow run plugins/lmflow-record/examples/record_pipeline.yaml \
  -- input_path=input.txt recording_path=session.lmrec

# Inspect recorded session
plugins/lmflow-record/build/lmflow-record-diff inspect session.lmrec --json

# Replay deterministically & compare against golden output
LMFLOW_KERNEL_PATH=plugins/lmflow-record/build \
  lmflow run plugins/lmflow-record/examples/replay_pipeline.yaml \
  -- recording_path=session.lmrec replayed_recording_path=actual.lmrec output_path=out.txt

plugins/lmflow-record/build/lmflow-record-diff compare session.lmrec actual.lmrec --json
```
