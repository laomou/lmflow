# Rust and Python kernel authoring

## Rust `Kernel` trait

Implement `lmflow::Kernel` (`Default + 'static`, plus `Send` for graph
registration), register before `Graph::from_yaml`, and test with
`lmflow::KernelRunner` and `lmflow::probe_kernel_contract`.

```rust
use lmflow::lifecycle::RunTermination;
use lmflow::packet::type_id;
use lmflow::{
    probe_kernel_contract, register_kernel, ContractProbeStatus, Kernel,
    KernelContract, KernelCtx, KernelRunner, Packet, Timestamp,
};

#[derive(Default)]
struct RunningGain {
    factor: i64,
    sum: i64,
}

impl Kernel for RunningGain {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::I64);
        c.output_type(0, type_id::I64);
        c.require_side_packet("bias");
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        self.factor = cc.option_i64("factor", 1);
        Ok(())
    }

    fn begin_run(&mut self, _cc: &mut KernelCtx) -> lmflow::Result<()> {
        self.sum = 0;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        let v = cc
            .input(0)
            .and_then(Packet::as_i64)
            .ok_or_else(|| cc.fail("input 0 must be I64"))?;
        let bias = cc
            .side_packet("bias")
            .and_then(Packet::as_i64)
            .ok_or_else(|| cc.fail("side packet bias must be I64"))?;
        let out = v * self.factor + bias;
        self.sum += out;
        cc.emit(0, Packet::from_i64(out))
    }

    fn end_run(&mut self, cc: &mut KernelCtx, term: RunTermination) -> lmflow::Result<()> {
        if matches!(term, RunTermination::Normal) {
            cc.emit(0, Packet::from_i64(self.sum).at(Timestamp::post_stream()))?;
        }
        Ok(())
    }
}
```

### Rust `KernelContract` and `KernelCtx` highlights

- **Contract:** `num_inputs()`, `num_outputs()`, `input_id(tag, idx)`,
  `output_id(tag, idx)`, `input_type(i, type_id)`, `output_type(i, type_id)`,
  `input_any(i)`, `output_any(i)`, `require_side_packet(name)`, `set_error(msg)`.
- **Context:** `input(i)`, `input_count(i)`, `input_at(i, k)`,
  `take_input(i)`, `take_input_at(i, k)`, `input_timestamp()`,
  `input_is_done(i)`, `emit(o, pkt)`, `forward(i, o)`, `forward_at(i, k, o)`,
  `set_next_bound(o, ts)`, `source_done()`, `source_yield(delay)`,
  `continue_streaming()`, `continuation_step()`,
  `option_i64/f64/bool/str`, `has_option`, `side_packet`, `has_side_packet`,
  `counter_add`, `log_enabled` + `log`, `fail(msg)`.
- **Concurrency:** Rust `Kernel` callbacks take `&mut self`; the engine
  serializes them and rejects `max_in_flight > 1`.

### Rust `KernelRunner` + static contract probe test loop

```rust
register_kernel::<RunningGain>("RunningGain")?;

let info = probe_kernel_contract("RunningGain")?;
assert_eq!(info.status, ContractProbeStatus::Declared);
assert_eq!(info.required_side_packets, vec!["bias"]);

let mut runner = KernelRunner::new("RunningGain", 1, 1)?;
runner.set_options_json(r#"{"factor": 3}"#)?;
runner.set_side_packet("bias", Packet::from_i64(1))?;
runner.initialize()?;
runner.begin_run()?;
runner.process(vec![Some(Packet::from_i64(10))], Timestamp::from_raw(0))?;
assert_eq!(runner.try_output(0)?.unwrap().as_i64(), Some(31));
runner.end_run(RunTermination::Normal)?;
assert_eq!(runner.try_output(0)?.unwrap().as_i64(), Some(31));
runner.shutdown()?;
```

Run Rust checks with:

```bash
cargo fmt --manifest-path lmflow/core/Cargo.toml -- --check
cargo clippy --manifest-path lmflow/core/Cargo.toml --locked --all-targets -- -D warnings
cargo test --manifest-path lmflow/core/Cargo.toml --locked
```

## Python `@lmflow.kernel`

Subclass `lmflow.Kernel` and decorate with `@lmflow.kernel("Name")`.
Registration runs when the decorator executes (at import time), before
`lmflow.Graph.from_yaml`; duplicate names raise an error.

```python
import numpy as np
import lmflow

# Built-in Core ABI v6 type IDs: 1=I64, 2=F64, 3=Bool, 4=Str, 5=Bytes, 6=Buffer
TYPE_BUFFER = 6

@lmflow.kernel("PyGain")
class PyGain(lmflow.Kernel):
    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_type(0, TYPE_BUFFER)
        c.output_set_type(0, TYPE_BUFFER)
        c.require_side_packet("gain")

    def initialize(self, cc: lmflow.Context) -> None:
        self.bias = cc.option_float("bias", 0.0)

    def begin_run(self, cc: lmflow.Context) -> None:
        self.frames = 0

    def process(self, cc: lmflow.Context) -> None:
        gain = cc.side_packet("gain").as_float()
        arr = cc.input(0).as_numpy()
        pkt, out = cc.new_buffer(arr.shape, arr.dtype)
        np.multiply(arr, gain, out=out)
        out += self.bias
        self.frames += 1
        cc.emit(0, pkt)

    def end_run(self, cc: lmflow.Context) -> None:
        if cc.termination_kind == lmflow.TerminationKind.NORMAL:
            cc.counter_add("PyGain.frames", self.frames)
```

### Python `KernelRunner` unit-test loop

```python
with lmflow.KernelRunner(
    "PyGain",
    input_ports=1,
    output_ports=1,
    options={"bias": 1.0},
    side_packets={"gain": 2.0},
) as runner:
    runner.initialize()
    runner.begin_run()
    runner.add_input(0, np.array([1.0, 2.0], dtype=np.float32))
    runner.process(0)
    out = runner.try_next(0)
    assert out is not None
    assert np.allclose(out.as_numpy(), [3.0, 5.0])
    runner.end_run(lmflow.TerminationKind.NORMAL)
    runner.shutdown()
```

### Python authoring guardrails

- **GIL & executors:** default executor threads contend on the GIL for Python
  kernels. Assign Python nodes to a `DelegatingExecutor` so they execute on the
  host thread without blocking C++ `ThreadPoolExecutor` workers:

  ```yaml
  executors:
    - { name: host, type: DelegatingExecutor }
    - { name: cpu, type: ThreadPoolExecutor, num_threads: 4 }
  nodes:
    - { name: pre, kernel: PyGain, executor: host, input_ports: [in], output_ports: [mid] }
    - { name: post, kernel: ClampKernel, executor: cpu, input_ports: [mid], output_ports: [out] }
  ```

- **Zero-copy NumPy ownership:** passing an `ndarray` to `send`, `emit`, or
  `Packet.from_numpy` is zero-copy and marks the array read-only while any
  `Packet` holds it; avoid mutating it via another alias. For in-place mutation
  inside `process`, call `pkt = cc.take_input(0)` then `buf = pkt.make_mutable()`.
- **Single-transfer semantics:** passing an owned `Packet` to `send`, `emit`,
  or `KernelRunner.add_input` transfers it once; reusing the empty wrapper
  raises `ValueError`.
- **Contract type IDs in Python:** `lmflow.type_id("myproj.Type")` computes
  the FNV-1a custom type ID for a **registered custom C++ type** declared via
  `LMFLOW_DECLARE_TYPE_NAME`; passing a built-in name like `"Buffer"` returns
  an unregistered custom hash. For built-in types in `get_contract`, pass the
  Core ABI v6 integer IDs (`1` I64, `2` F64, `3` Bool, `4` Str, `5` Bytes,
  `6` Buffer) or call `input_set_any` / `output_set_any`.
- **Cross-language types:** exchange built-in types (`int`, `float`, `bool`,
  `str`, `bytes`) and numeric NumPy `Buffer` arrays with C++ kernels. Serialize
  structured metadata as JSON strings or node `options`.
- **Loading out-of-tree C++ plugins in Python:** call
  `lmflow.load_plugin("/path/to/libmy_plugin.so")` (`.dylib` on macOS, `.dll`
  on Windows) before `lmflow.Graph.from_yaml(...)`. On Linux and macOS, the
  same `lmflow_add_plugin()` binary runs unchanged under both CLI and Python;
  reloading the same canonical path is an idempotent no-op.
- **Graph teardown:** always use `with lmflow.Graph.from_yaml(...) as g:` or
  explicit `g.close()` before interpreter shutdown.
