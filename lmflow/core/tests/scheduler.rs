mod common;

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

use lmflow::ffi::{
    lmflow_ctx_continuation_step, lmflow_ctx_emit, lmflow_ctx_input_timestamp,
    lmflow_ctx_request_continue, lmflow_kernel_runner_add_input, lmflow_kernel_runner_begin_run,
    lmflow_kernel_runner_continue_process, lmflow_kernel_runner_end_run, lmflow_kernel_runner_free,
    lmflow_kernel_runner_initialize, lmflow_kernel_runner_new, lmflow_kernel_runner_process,
    lmflow_kernel_runner_set_options_json, lmflow_kernel_runner_shutdown,
    lmflow_kernel_runner_try_next, lmflow_kernel_runner_wants_continue, lmflow_packet_as_str,
    lmflow_packet_drop, lmflow_packet_from_i64, lmflow_packet_from_str, lmflow_register_kernel,
    LMFlowContext, LMFlowContract, LMFlowKernelVTable, LMFlowPacket,
};
use lmflow::{
    register_kernel, Error, Graph, Kernel, KernelContract, KernelCtx, KernelRunner, MetadataValue,
    Packet, Timestamp,
};

const TYPE_I64: u64 = lmflow::packet::type_id::I64;
const TYPE_STR: u64 = lmflow::packet::type_id::STR;

// ---------------------------------------------------------------------------
// Test kernels
// ---------------------------------------------------------------------------

#[derive(Default)]
struct StickyJoinKernel;

impl Kernel for StickyJoinKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_I64);
        c.input_type(1, TYPE_I64);
        c.output_type(0, TYPE_STR);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let count = ctx.input_count(0);
        let sticky = ctx.input(1).and_then(|p| p.as_i64());
        let mut parts = Vec::with_capacity(count);
        for k in 0..count {
            let v = ctx.input_at(0, k).and_then(|p| p.as_i64()).unwrap();
            parts.push(v.to_string());
        }
        let sticky_s = sticky
            .map(|v| v.to_string())
            .unwrap_or_else(|| "none".to_string());
        let out = format!("{}|{}", parts.join(","), sticky_s);
        ctx.emit(0, Packet::from_string(&out).at(ctx.input_timestamp()))
    }
}

#[derive(Default)]
struct SyncSetStickyKernel;

impl Kernel for SyncSetStickyKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_I64);
        c.input_type(1, TYPE_I64);
        c.input_type(2, TYPE_I64);
        c.output_type(0, TYPE_STR);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let a = ctx.input(0).and_then(|p| p.as_i64());
        let b = ctx.input(1).and_then(|p| p.as_i64());
        let sticky = ctx.input(2).and_then(|p| p.as_i64());
        let s = format!(
            "a={}|b={}|s={}",
            a.map_or("none".into(), |v| v.to_string()),
            b.map_or("none".into(), |v| v.to_string()),
            sticky.map_or("none".into(), |v| v.to_string()),
        );
        ctx.emit(0, Packet::from_string(&s).at(ctx.input_timestamp()))
    }
}

#[derive(Default)]
struct BatchSummaryKernel;

impl Kernel for BatchSummaryKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_I64);
        c.output_type(0, TYPE_STR);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let n = ctx.input_count(0);
        let mut vals = Vec::with_capacity(n);
        for k in 0..n {
            vals.push(
                ctx.input_at(0, k)
                    .and_then(|p| p.as_i64())
                    .unwrap()
                    .to_string(),
            );
        }
        ctx.emit(
            0,
            Packet::from_string(&format!("{n}:{}", vals.join(","))).at(ctx.input_timestamp()),
        )
    }
}

#[derive(Default)]
struct PairBatchKernel;

impl Kernel for PairBatchKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_I64);
        c.input_type(1, TYPE_I64);
        c.output_type(0, TYPE_STR);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let n = ctx.input_count(0);
        let mut pairs = Vec::with_capacity(n);
        for k in 0..n {
            let a = ctx.input_at(0, k).and_then(|p| p.as_i64()).unwrap();
            let b = ctx.input_at(1, k).and_then(|p| p.as_i64()).unwrap();
            pairs.push(format!("{a}+{b}"));
        }
        ctx.emit(
            0,
            Packet::from_string(&format!("{n}:{}", pairs.join(","))).at(ctx.input_timestamp()),
        )
    }
}

#[derive(Default)]
struct TokenStreamKernel {
    tokens_per_prompt: u64,
    last_emitted_ts: Option<i64>,
    sleep_ms: u64,
}

impl Kernel for TokenStreamKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_STR);
        c.output_type(0, TYPE_STR);
    }

    fn initialize(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        self.tokens_per_prompt = ctx.option_i64("tokens", 4).max(1) as u64;
        self.sleep_ms = ctx.option_i64("sleep_ms", 0).max(0) as u64;
        Ok(())
    }

    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> lmflow::Result<()> {
        self.last_emitted_ts = None;
        Ok(())
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        if self.sleep_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.sleep_ms));
        }
        let step = ctx.continuation_step();
        let prompt = ctx
            .input(0)
            .and_then(|p| p.as_str())
            .ok_or_else(|| Error::Kernel("missing prompt input".into()))?
            .to_string();
        let req_ts = ctx.input_timestamp().0;
        let out_ts = match self.last_emitted_ts {
            Some(prev) => req_ts.max(prev + 1),
            None => req_ts,
        };
        self.last_emitted_ts = Some(out_ts);

        let is_final = step + 1 >= self.tokens_per_prompt;
        let mut pkt = Packet::from_string(&format!("{prompt}#t{step}")).at(Timestamp(out_ts));
        pkt.set_metadata("llama.request_ts", req_ts.to_string());
        pkt.set_metadata("llama.token_index", step.to_string());
        pkt.set_metadata("llama.is_final", if is_final { "true" } else { "false" });
        ctx.emit(0, pkt)?;
        if !is_final {
            ctx.continue_streaming();
        }
        Ok(())
    }
}

#[derive(Default)]
struct HandshakeStreamKernel {
    last_ts: Option<i64>,
}

static STEP0_OBSERVED: AtomicBool = AtomicBool::new(false);
static STEP1_SAW_OBSERVED: AtomicBool = AtomicBool::new(false);
static STEP1_ENTERED: AtomicBool = AtomicBool::new(false);

impl Kernel for HandshakeStreamKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_STR);
        c.output_type(0, TYPE_STR);
    }

    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> lmflow::Result<()> {
        self.last_ts = None;
        Ok(())
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let step = ctx.continuation_step();
        let prompt = ctx.input(0).and_then(|p| p.as_str()).unwrap().to_string();
        if step == 1 {
            STEP1_ENTERED.store(true, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(2);
            while !STEP0_OBSERVED.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            STEP1_SAW_OBSERVED.store(STEP0_OBSERVED.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        let ts = match self.last_ts {
            Some(prev) => ctx.input_timestamp().0.max(prev + 1),
            None => ctx.input_timestamp().0,
        };
        self.last_ts = Some(ts);
        ctx.emit(
            0,
            Packet::from_string(&format!("{prompt}:{step}")).at(Timestamp(ts)),
        )?;
        if step < 2 {
            ctx.continue_streaming();
        }
        Ok(())
    }
}

#[derive(Default)]
struct SlowStrPassKernel;

impl Kernel for SlowStrPassKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_STR);
        c.output_type(0, TYPE_STR);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        std::thread::sleep(Duration::from_millis(12));
        ctx.forward(0, 0)
    }
}

#[derive(Default)]
struct BadSourceContinueKernel;

impl Kernel for BadSourceContinueKernel {
    fn get_contract(c: &mut KernelContract) {
        c.output_type(0, TYPE_I64);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        ctx.emit(0, Packet::from_i64(1).at(Timestamp(0)))?;
        ctx.continue_streaming();
        Ok(())
    }
}

#[derive(Default)]
struct EndlessContinueKernel;

static ENDLESS_STEPS: AtomicUsize = AtomicUsize::new(0);

impl Kernel for EndlessContinueKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_type(0, TYPE_I64);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let step = ctx.continuation_step();
        ENDLESS_STEPS.fetch_add(1, Ordering::SeqCst);
        let ts = ctx.input_timestamp().0 + step as i64;
        ctx.emit(0, Packet::from_i64(step as i64).at(Timestamp(ts)))?;
        std::thread::sleep(Duration::from_millis(8));
        ctx.continue_streaming();
        Ok(())
    }
}

#[derive(Default)]
struct MultimodalPromptKernel;

impl Kernel for MultimodalPromptKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, TYPE_STR);
        c.input_type(1, TYPE_STR);
        c.output_type(0, TYPE_STR);
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> lmflow::Result<()> {
        let n = ctx.input_count(0);
        let mut chunks = Vec::with_capacity(n);
        for k in 0..n {
            chunks.push(ctx.input_at(0, k).and_then(|p| p.as_str()).unwrap());
        }
        let scene = ctx.input(1).and_then(|p| p.as_str()).unwrap_or("unknown");
        ctx.emit(
            0,
            Packet::from_string(&format!("[{scene}] {}", chunks.join(" ")))
                .at(ctx.input_timestamp()),
        )
    }
}

unsafe extern "C" fn raw_continue_get_contract(_ud: *mut c_void, c: *mut LMFlowContract) {
    lmflow::ffi::lmflow_contract_input_set_any(c, 0);
    lmflow::ffi::lmflow_contract_output_set_any(c, 0);
}

unsafe extern "C" fn raw_continue_process(_s: *mut c_void, c: *mut LMFlowContext) -> i32 {
    let step = lmflow_ctx_continuation_step(c);
    let ts = lmflow_ctx_input_timestamp(c) + step as i64;
    let pkt = lmflow_packet_from_i64(step as i64, ts);
    lmflow_ctx_emit(c, 0, pkt);
    if step == 0 {
        lmflow_ctx_request_continue(c);
    }
    0
}

fn meta_str(pkt: &Packet, key: &str) -> Option<String> {
    match pkt.metadata_value(key) {
        Some(MetadataValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn register_v2_kernels() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        common::register_test_kernels();
        register_kernel::<StickyJoinKernel>("V2StickyJoin").unwrap();
        register_kernel::<SyncSetStickyKernel>("V2SyncSetSticky").unwrap();
        register_kernel::<BatchSummaryKernel>("V2BatchSummary").unwrap();
        register_kernel::<PairBatchKernel>("V2PairBatch").unwrap();
        register_kernel::<TokenStreamKernel>("V2TokenStream").unwrap();
        register_kernel::<HandshakeStreamKernel>("V2HandshakeStream").unwrap();
        register_kernel::<SlowStrPassKernel>("V2SlowStrPass").unwrap();
        register_kernel::<BadSourceContinueKernel>("V2BadSourceContinue").unwrap();
        register_kernel::<EndlessContinueKernel>("V2EndlessContinue").unwrap();
        register_kernel::<MultimodalPromptKernel>("V2MultimodalPrompt").unwrap();
        let name = CString::new("V2RawContinue").unwrap();
        let vt = LMFlowKernelVTable {
            create: None,
            get_contract: Some(raw_continue_get_contract),
            initialize: None,
            begin_run: None,
            process: Some(raw_continue_process),
            end_run: None,
            shutdown: None,
            destroy: None,
        };
        unsafe {
            assert_eq!(
                lmflow_register_kernel(name.as_ptr(), &vt, std::ptr::null_mut()),
                0
            );
        }
    });
}

// ===========================================================================
// 1. sticky_inputs tests
// ===========================================================================

#[test]
fn sticky_input_multi_rate_fusion_non_consuming_overwrite_and_close_order() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs: [scene]
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    let driving = g.input("driving").unwrap();
    let scene = g.input("scene").unwrap();

    scene.send(Packet::from_i64(100).at(Timestamp(0))).unwrap();
    for ts in 1..=3 {
        driving
            .send(Packet::from_i64(ts).at(Timestamp(ts)))
            .unwrap();
        let pkt = out.next().unwrap();
        assert_eq!(pkt.as_str(), Some(format!("{ts}|100").as_str()));
    }

    scene.send(Packet::from_i64(200).at(Timestamp(10))).unwrap();
    scene.send(Packet::from_i64(300).at(Timestamp(20))).unwrap();
    driving.send(Packet::from_i64(4).at(Timestamp(4))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("4|300"));

    // Close sticky stream FIRST: cached value must persist for subsequent driving packets.
    g.close_input("scene").unwrap();
    driving.send(Packet::from_i64(5).at(Timestamp(5))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("5|300"));

    g.close_input("driving").unwrap();
    assert!(out.next().is_none());
    g.wait_done().unwrap();
    assert_eq!(g.dropped_count("scene"), Some(0));
}

#[test]
fn sticky_input_absent_initially_does_not_block_and_resets_cleanly() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs: [scene]
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    let driving = g.input("driving").unwrap();
    let scene = g.input("scene").unwrap();

    driving.send(Packet::from_i64(1).at(Timestamp(1))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("1|none"));

    scene.send(Packet::from_i64(42).at(Timestamp(1))).unwrap();
    driving.send(Packet::from_i64(2).at(Timestamp(2))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("2|42"));

    g.close_all_inputs();
    assert!(out.next().is_none());
    g.wait_done().unwrap();

    g.reset().unwrap();
    g.start().unwrap();
    let driving = g.input("driving").unwrap();
    driving.send(Packet::from_i64(9).at(Timestamp(1))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("9|none"));
    g.close_all_inputs();
    assert!(out.next().is_none());
    g.wait_done().unwrap();
}

#[test]
fn sticky_input_require_initial_waits_until_populated() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs:
      - port: scene
        require_initial: true
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    let driving = g.input("driving").unwrap();
    let scene = g.input("scene").unwrap();

    driving.send(Packet::from_i64(7).at(Timestamp(1))).unwrap();
    std::thread::sleep(Duration::from_millis(40));
    assert!(out.try_next().is_none());

    scene.send(Packet::from_i64(99).at(Timestamp(0))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("7|99"));

    driving.send(Packet::from_i64(8).at(Timestamp(2))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("8|99"));

    g.close_all_inputs();
    assert!(out.next().is_none());
    g.wait_done().unwrap();
}

#[test]
fn sticky_input_require_initial_errors_if_closed_empty_while_driving_waits() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs:
      - port: scene
        require_initial: true
"#,
    )
    .unwrap();

    let _out = g.add_poller("out").unwrap();
    g.start().unwrap();
    g.input("driving")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(1)))
        .unwrap();
    g.close_input("scene").unwrap();
    let err = g.wait_done().unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("require_initial") && msg.contains("closed before delivering"),
        "unexpected error: {msg}"
    );
}

#[test]
fn sticky_input_require_initial_closes_cleanly_when_no_driving_packets_sent() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs:
      - port: scene
        require_initial: true
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    g.close_input("scene").unwrap();
    g.close_input("driving").unwrap();
    assert!(out.next().is_none());
    g.wait_done().unwrap();
}

#[test]
fn sticky_input_composes_with_batch_and_sync_set_and_subgraphs_and_dot() {
    register_v2_kernels();

    let g_batch = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs: [scene]
    input_policy: { type: batch, capacity: 2 }
"#,
    )
    .unwrap();
    let dot = g_batch.to_dot();
    assert!(
        dot.contains("style=dotted") && dot.contains("#0e7490"),
        "DOT missing sticky style: {dot}"
    );

    let out = g_batch.add_poller("out").unwrap();
    g_batch.start().unwrap();
    g_batch
        .input("scene")
        .unwrap()
        .send(Packet::from_i64(55).at(Timestamp(0)))
        .unwrap();
    g_batch
        .input("driving")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(1)))
        .unwrap();
    g_batch
        .input("driving")
        .unwrap()
        .send(Packet::from_i64(2).at(Timestamp(2)))
        .unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("1,2|55"));
    g_batch.close_all_inputs();
    g_batch.wait_done().unwrap();

    let g_ss = Graph::from_yaml(
        r#"
input_ports: [a, b, scene]
output_ports: [out]
nodes:
  - name: fuse
    kernel: V2SyncSetSticky
    input_ports: [a, b, scene]
    output_ports: [out]
    sticky_inputs: [scene]
    input_policy:
      type: sync_set
      sets: [[a], [b]]
"#,
    )
    .unwrap();
    let out = g_ss.add_poller("out").unwrap();
    g_ss.start().unwrap();
    g_ss.input("scene")
        .unwrap()
        .send(Packet::from_i64(77).at(Timestamp(0)))
        .unwrap();
    g_ss.input("a")
        .unwrap()
        .send(Packet::from_i64(10).at(Timestamp(1)))
        .unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("a=10|b=none|s=77"));
    g_ss.input("b")
        .unwrap()
        .send(Packet::from_i64(20).at(Timestamp(2)))
        .unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("a=none|b=20|s=77"));
    g_ss.close_all_inputs();
    g_ss.wait_done().unwrap();

    let g_sub = Graph::from_yaml(
        r#"
subgraphs:
  FuseSub:
    input_ports: [d, s]
    output_ports: [o]
    nodes:
      - name: inner
        kernel: V2StickyJoin
        input_ports: [d, s]
        output_ports: [o]
        sticky_inputs: [s]
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: wrapped
    type: FuseSub
    input_ports: [driving, scene]
    output_ports: [out]
"#,
    )
    .unwrap();
    let out = g_sub.add_poller("out").unwrap();
    g_sub.start().unwrap();
    g_sub
        .input("scene")
        .unwrap()
        .send(Packet::from_i64(88).at(Timestamp(0)))
        .unwrap();
    g_sub
        .input("driving")
        .unwrap()
        .send(Packet::from_i64(3).at(Timestamp(1)))
        .unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("3|88"));
    g_sub.close_all_inputs();
    g_sub.wait_done().unwrap();
}

#[test]
fn sticky_input_validation_rejects_cycles_overlaps_and_invalid_configs() {
    register_v2_kernels();

    let err = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: loop_node
    kernel: V2StickyJoin
    input_ports: [in, out]
    output_ports: [out]
    sticky_inputs: [out]
"#,
    )
    .err()
    .unwrap();
    assert!(
        err.to_string().contains("cycle"),
        "expected cycle error: {err}"
    );

    let err = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: n
    kernel: V2StickyJoin
    input_ports: [in, out]
    output_ports: [out]
    back_edges: [out]
    sticky_inputs: [out]
"#,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("back_edge"), "unexpected: {err}");

    let err = Graph::from_yaml(
        r#"
input_ports: [a]
output_ports: [out]
nodes:
  - name: n
    kernel: PassThrough
    input_ports: [a]
    output_ports: [out]
    sticky_inputs: [a]
"#,
    )
    .err()
    .unwrap();
    assert!(
        err.to_string().contains("driving input"),
        "unexpected: {err}"
    );

    let err = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: n
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs: [scene]
    input_queues:
      ports:
        scene: { packets: 4 }
"#,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("sticky"), "unexpected: {err}");

    let err = Graph::from_yaml(
        r#"
input_ports: [a, b, scene]
output_ports: [out]
nodes:
  - name: n
    kernel: V2SyncSetSticky
    input_ports: [a, b, scene]
    output_ports: [out]
    sticky_inputs: [scene]
    input_policy:
      type: sync_set
      sets: [[a, scene], [b]]
"#,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("sticky"), "unexpected: {err}");

    let err = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: n
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs: [scene, { port: scene, require_initial: true }]
"#,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("duplicate"), "unexpected: {err}");

    let err = Graph::from_yaml(
        r#"
input_ports: [driving, scene]
output_ports: [out]
nodes:
  - name: n
    kernel: V2StickyJoin
    input_ports: [driving, scene]
    output_ports: [out]
    sticky_inputs: [nope]
"#,
    )
    .err()
    .unwrap();
    assert!(
        err.to_string()
            .contains("not one of this node's input ports"),
        "unexpected: {err}"
    );
}

// ===========================================================================
// 2. Batch { size, max_wait_ms } tests
// ===========================================================================

#[test]
fn batch_max_wait_flushes_partial_batch_before_close_and_cancels_timer_on_full_batch() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: b
    kernel: V2BatchSummary
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: batch, capacity: 4, max_wait_ms: 40 }
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    let inp = g.input("in").unwrap();

    let t0 = Instant::now();
    inp.send(Packet::from_i64(10).at(Timestamp(1))).unwrap();
    inp.send(Packet::from_i64(20).at(Timestamp(2))).unwrap();
    let pkt = out.next().unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(pkt.as_str(), Some("2:10,20"));
    assert!(
        elapsed >= Duration::from_millis(25) && elapsed < Duration::from_secs(2),
        "partial flush elapsed unexpectedly: {elapsed:?}"
    );

    let t1 = Instant::now();
    for i in 1..=4 {
        inp.send(Packet::from_i64(i * 100).at(Timestamp(10 + i)))
            .unwrap();
    }
    let full = out.next().unwrap();
    assert_eq!(full.as_str(), Some("4:100,200,300,400"));
    assert!(t1.elapsed() < Duration::from_secs(1));

    g.close_all_inputs();
    assert!(out.next().is_none());
    g.wait_done().unwrap();
}

#[test]
fn batch_max_wait_deadline_anchored_to_first_tuple_not_extended() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: b
    kernel: V2BatchSummary
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: batch, capacity: 10, max_wait_ms: 500 }
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    let inp = g.input("in").unwrap();

    let t0 = Instant::now();
    inp.send(Packet::from_i64(1).at(Timestamp(1))).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    inp.send(Packet::from_i64(2).at(Timestamp(2))).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    inp.send(Packet::from_i64(3).at(Timestamp(3))).unwrap();
    let after_third = Instant::now();

    let pkt = out.next().unwrap();
    let elapsed = t0.elapsed();
    let since_third = after_third.elapsed();
    assert_eq!(pkt.as_str(), Some("3:1,2,3"));
    assert!(
        elapsed >= Duration::from_millis(450),
        "flushed too early: {elapsed:?}"
    );
    assert!(
        since_third < Duration::from_millis(450),
        "deadline appears to have been extended by later arrivals: since_third={since_third:?}, total={elapsed:?}"
    );

    g.close_all_inputs();
    g.wait_done().unwrap();
}

#[test]
fn batch_max_wait_multi_input_arms_only_after_aligned_tuple() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [a, b]
output_ports: [out]
nodes:
  - name: pb
    kernel: V2PairBatch
    input_ports: [a, b]
    output_ports: [out]
    input_policy: { type: batch, capacity: 4, max_wait_ms: 40 }
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    let a = g.input("a").unwrap();
    let b = g.input("b").unwrap();

    a.send(Packet::from_i64(1).at(Timestamp(10))).unwrap();
    std::thread::sleep(Duration::from_millis(80));
    assert!(out.try_next().is_none());

    b.send(Packet::from_i64(2).at(Timestamp(10))).unwrap();
    assert_eq!(out.next().unwrap().as_str(), Some("1:1+2"));

    g.close_all_inputs();
    g.wait_done().unwrap();
}

#[test]
fn batch_max_wait_cancels_long_timer_on_close_and_resets_cleanly() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: b
    kernel: V2BatchSummary
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: batch, capacity: 8, max_wait_ms: 60000 }
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();

    let t0 = Instant::now();
    g.input("in")
        .unwrap()
        .send(Packet::from_i64(5).at(Timestamp(1)))
        .unwrap();
    std::thread::sleep(Duration::from_millis(20));
    g.close_all_inputs();
    assert_eq!(out.next().unwrap().as_str(), Some("1:5"));
    assert!(out.next().is_none());
    g.wait_done().unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "stale 60s WakeBatch timer stalled wait_done: {:?}",
        t0.elapsed()
    );

    g.reset().unwrap();
    g.start().unwrap();
    g.input("in")
        .unwrap()
        .send(Packet::from_i64(6).at(Timestamp(1)))
        .unwrap();
    g.close_all_inputs();
    assert_eq!(out.next().unwrap().as_str(), Some("1:6"));
    g.wait_done().unwrap();
}

#[test]
fn batch_max_wait_rejects_non_batch_and_delegating_executor() {
    register_v2_kernels();

    let err = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: p
    kernel: PassThrough
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: sync, max_wait_ms: 50 }
"#,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("max_wait_ms"), "unexpected: {err}");

    let err = Graph::from_yaml(
        r#"
executors:
  - name: inline
    type: DelegatingExecutor
input_ports: [in]
output_ports: [out]
nodes:
  - name: b
    kernel: V2BatchSummary
    executor: inline
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: batch, capacity: 4, max_wait_ms: 25 }
"#,
    )
    .err()
    .unwrap();
    let msg = err.to_string();
    assert!(
        msg.contains("DelegatingExecutor") && msg.contains("max_wait_ms"),
        "unexpected error: {msg}"
    );
}

// ===========================================================================
// 3. continue_streaming tests
// ===========================================================================

#[test]
fn continue_streaming_emits_1_to_n_with_monotonic_ts_metadata_and_reset() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
input_ports: [prompt]
output_ports: [tokens]
nodes:
  - name: gen
    kernel: V2TokenStream
    input_ports: [prompt]
    output_ports: [tokens]
    options: { tokens: 4 }
"#,
    )
    .unwrap();

    let out = g.add_poller("tokens").unwrap();
    g.start().unwrap();
    let prompt = g.input("prompt").unwrap();

    prompt
        .send(Packet::from_string("hi").at(Timestamp(100)))
        .unwrap();
    prompt
        .send(Packet::from_string("go").at(Timestamp(101)))
        .unwrap();
    g.close_all_inputs();

    let mut items = Vec::new();
    while let Some(pkt) = out.next() {
        items.push((
            pkt.as_str().unwrap().to_string(),
            pkt.timestamp().0,
            meta_str(&pkt, "llama.request_ts"),
            meta_str(&pkt, "llama.token_index"),
            meta_str(&pkt, "llama.is_final"),
        ));
    }
    g.wait_done().unwrap();

    assert_eq!(items.len(), 8);
    assert_eq!(
        items[0],
        (
            "hi#t0".into(),
            100,
            Some("100".into()),
            Some("0".into()),
            Some("false".into())
        )
    );
    assert_eq!(
        items[1],
        (
            "hi#t1".into(),
            101,
            Some("100".into()),
            Some("1".into()),
            Some("false".into())
        )
    );
    assert_eq!(
        items[2],
        (
            "hi#t2".into(),
            102,
            Some("100".into()),
            Some("2".into()),
            Some("false".into())
        )
    );
    assert_eq!(
        items[3],
        (
            "hi#t3".into(),
            103,
            Some("100".into()),
            Some("3".into()),
            Some("true".into())
        )
    );
    assert_eq!(
        items[4],
        (
            "go#t0".into(),
            104,
            Some("101".into()),
            Some("0".into()),
            Some("false".into())
        )
    );
    assert_eq!(
        items[7],
        (
            "go#t3".into(),
            107,
            Some("101".into()),
            Some("3".into()),
            Some("true".into())
        )
    );

    g.reset().unwrap();
    g.start().unwrap();
    g.input("prompt")
        .unwrap()
        .send(Packet::from_string("again").at(Timestamp(5)))
        .unwrap();
    g.close_all_inputs();
    let mut r2 = Vec::new();
    while let Some(pkt) = out.next() {
        r2.push((pkt.as_str().unwrap().to_string(), pkt.timestamp().0));
    }
    g.wait_done().unwrap();
    assert_eq!(
        r2,
        vec![
            ("again#t0".into(), 5),
            ("again#t1".into(), 6),
            ("again#t2".into(), 7),
            ("again#t3".into(), 8),
        ]
    );
}

#[test]
fn continue_streaming_flushes_step_0_to_downstream_before_step_1_runs() {
    register_v2_kernels();
    STEP0_OBSERVED.store(false, Ordering::SeqCst);
    STEP1_SAW_OBSERVED.store(false, Ordering::SeqCst);
    STEP1_ENTERED.store(false, Ordering::SeqCst);

    let g = Graph::from_yaml(
        r#"
executors:
  - name: pool
    type: ThreadPoolExecutor
    num_threads: 2
input_ports: [prompt]
output_ports: [tokens]
nodes:
  - name: gen
    kernel: V2HandshakeStream
    executor: pool
    input_ports: [prompt]
    output_ports: [tokens]
"#,
    )
    .unwrap();

    let observed = Arc::new(Mutex::new(Vec::<String>::new()));
    let obs_clone = Arc::clone(&observed);
    g.observe("tokens", move |pkt| {
        let s = pkt.as_str().unwrap().to_string();
        if s.ends_with(":0") {
            STEP0_OBSERVED.store(true, Ordering::SeqCst);
        }
        obs_clone.lock().unwrap().push(s);
    })
    .unwrap();

    g.start().unwrap();
    g.input("prompt")
        .unwrap()
        .send(Packet::from_string("p").at(Timestamp(10)))
        .unwrap();
    g.close_all_inputs();
    g.wait_done().unwrap();

    assert!(STEP1_ENTERED.load(Ordering::SeqCst));
    assert!(
        STEP1_SAW_OBSERVED.load(Ordering::SeqCst),
        "step 0 output was NOT flushed downstream before step 1 ran"
    );
    assert_eq!(*observed.lock().unwrap(), vec!["p:0", "p:1", "p:2"]);
}

#[test]
fn continue_streaming_survives_tight_downstream_backpressure() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
executors:
  - name: pool
    type: ThreadPoolExecutor
    num_threads: 2
input_ports: [prompt]
output_ports: [out]
nodes:
  - name: gen
    kernel: V2TokenStream
    executor: pool
    input_ports: [prompt]
    output_ports: [tok]
    options: { tokens: 6 }
  - name: slow
    kernel: V2SlowStrPass
    executor: pool
    input_ports: [tok]
    output_ports: [out]
    input_queues: { packets: 1 }
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();
    g.input("prompt")
        .unwrap()
        .send(Packet::from_string("bp").at(Timestamp(1)))
        .unwrap();
    g.close_all_inputs();

    let mut got = Vec::new();
    while let Some(pkt) = out.next() {
        got.push(pkt.as_str().unwrap().to_string());
    }
    g.wait_done().unwrap();
    assert_eq!(
        got,
        vec!["bp#t0", "bp#t1", "bp#t2", "bp#t3", "bp#t4", "bp#t5"]
    );
}

#[test]
fn continue_streaming_pause_resume_and_cancel_releases_retained_input() {
    register_v2_kernels();
    ENDLESS_STEPS.store(0, Ordering::SeqCst);

    let g = Graph::from_yaml(
        r#"
input_ports: [in]
output_ports: [out]
nodes:
  - name: endless
    kernel: V2EndlessContinue
    input_ports: [in]
    output_ports: [out]
"#,
    )
    .unwrap();

    let out = g.add_poller("out").unwrap();
    g.start().unwrap();

    let drop_flag = Arc::new(AtomicBool::new(false));
    struct DropGuard(Arc<AtomicBool>);
    impl Drop for DropGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let pkt = Packet::new(DropGuard(Arc::clone(&drop_flag))).at(Timestamp(1));
    g.input("in").unwrap().send(pkt).unwrap();

    let first = out.next().unwrap().as_i64().unwrap();
    assert_eq!(first, 0);
    g.pause();
    std::thread::sleep(Duration::from_millis(35));
    let paused_steps = ENDLESS_STEPS.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(
        ENDLESS_STEPS.load(Ordering::SeqCst),
        paused_steps,
        "continuation kept running while graph was paused"
    );

    g.resume();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ENDLESS_STEPS.load(Ordering::SeqCst) <= paused_steps && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(ENDLESS_STEPS.load(Ordering::SeqCst) > paused_steps);

    g.cancel();
    let err = g.wait_done().unwrap_err();
    assert!(
        matches!(err, Error::Cancelled),
        "expected Cancelled, got: {err:?}"
    );
    assert!(
        drop_flag.load(Ordering::SeqCst),
        "retained continuation input was NOT dropped on cancel"
    );
}

#[test]
fn continue_streaming_rejects_source_max_in_flight_gt_1_and_manual_block() {
    register_v2_kernels();

    let g_src = Graph::from_yaml(
        r#"
output_ports: [out]
nodes:
  - name: bad_src
    kernel: V2BadSourceContinue
    output_ports: [out]
"#,
    )
    .unwrap();
    let _out = g_src.add_poller("out").unwrap();
    g_src.start().unwrap();
    let err = g_src.wait_done().unwrap_err();
    assert!(
        err.to_string().contains("source"),
        "expected source rejection: {err}"
    );

    let g_par = Graph::from_yaml(
        r#"
executors:
  - name: pool
    type: ThreadPoolExecutor
    num_threads: 2
input_ports: [in]
output_ports: [out]
nodes:
  - name: par
    kernel: V2RawContinue
    executor: pool
    max_in_flight: 2
    input_ports: [in]
    output_ports: [out]
"#,
    )
    .unwrap();
    let _out = g_par.add_poller("out").unwrap();
    g_par.start().unwrap();
    g_par
        .input("in")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(1)))
        .unwrap();
    let err = g_par.wait_done().unwrap_err();
    assert!(
        err.to_string().contains("max_in_flight == 1"),
        "expected max_in_flight rejection: {err}"
    );

    let g_blk = Graph::from_yaml(
        r#"
input_ports: [prompt]
output_ports: [tokens]
nodes:
  - name: blk
    input_ports: [prompt]
    output_ports: [tokens]
    block:
      - name: gen
        kernel: V2TokenStream
        input_ports: [prompt]
        output_ports: [tokens]
        options: { tokens: 2 }
"#,
    )
    .unwrap();
    let _out = g_blk.add_poller("tokens").unwrap();
    g_blk.start().unwrap();
    g_blk
        .input("prompt")
        .unwrap()
        .send(Packet::from_string("hi").at(Timestamp(1)))
        .unwrap();
    let err = g_blk.wait_done().unwrap_err();
    assert!(
        err.to_string().contains("manual block"),
        "expected manual block rejection: {err}"
    );
}

#[test]
fn kernel_runner_supports_continue_streaming_rust_and_c_abi() {
    register_v2_kernels();

    // Rust KernelRunner
    let mut runner = KernelRunner::new("V2TokenStream", 1, 1).unwrap();
    runner.set_options_json(r#"{"tokens": 3}"#).unwrap();
    runner.initialize().unwrap();
    runner.begin_run().unwrap();

    assert!(!runner.wants_continue());
    assert!(matches!(runner.continue_process(), Err(Error::State(_))));

    runner
        .process(vec![Some(Packet::from_string("hello"))], Timestamp(10))
        .unwrap();
    let mut tokens = Vec::new();
    tokens.push(
        runner
            .try_output(0)
            .unwrap()
            .unwrap()
            .as_str()
            .unwrap()
            .to_string(),
    );
    while runner.wants_continue() {
        runner.continue_process().unwrap();
        tokens.push(
            runner
                .try_output(0)
                .unwrap()
                .unwrap()
                .as_str()
                .unwrap()
                .to_string(),
        );
    }
    assert_eq!(tokens, vec!["hello#t0", "hello#t1", "hello#t2"]);
    assert!(matches!(runner.continue_process(), Err(Error::State(_))));
    runner.end_run(lmflow::RunTermination::Normal).unwrap();
    runner.shutdown().unwrap();

    // C ABI KernelRunner
    unsafe {
        let name = CString::new("V2TokenStream").unwrap();
        let opts = CString::new(r#"{"tokens": 2}"#).unwrap();
        let r = lmflow_kernel_runner_new(name.as_ptr(), 1, 1);
        assert!(!r.is_null());
        assert_eq!(lmflow_kernel_runner_set_options_json(r, opts.as_ptr()), 0);
        assert_eq!(lmflow_kernel_runner_initialize(r), 0);
        assert_eq!(lmflow_kernel_runner_begin_run(r), 0);
        assert!(!lmflow_kernel_runner_wants_continue(r));
        assert_ne!(lmflow_kernel_runner_continue_process(r), 0);

        let s = CString::new("cabi").unwrap();
        let pkt = lmflow_packet_from_str(s.as_ptr(), 20);
        assert_eq!(lmflow_kernel_runner_add_input(r, 0, pkt), 0);
        assert_eq!(lmflow_kernel_runner_process(r, 20), 0);
        assert!(lmflow_kernel_runner_wants_continue(r));

        let mut out_pkt: LMFlowPacket = std::mem::zeroed();
        assert_eq!(lmflow_kernel_runner_try_next(r, 0, &mut out_pkt), 0);
        let mut ptr: *const c_char = std::ptr::null();
        assert!(lmflow_packet_as_str(&out_pkt, &mut ptr));
        assert_eq!(CStr::from_ptr(ptr).to_str().unwrap(), "cabi#t0");
        lmflow_packet_drop(&mut out_pkt);

        assert_eq!(lmflow_kernel_runner_continue_process(r), 0);
        assert!(!lmflow_kernel_runner_wants_continue(r));
        let mut out_pkt2: LMFlowPacket = std::mem::zeroed();
        assert_eq!(lmflow_kernel_runner_try_next(r, 0, &mut out_pkt2), 0);
        assert!(lmflow_packet_as_str(&out_pkt2, &mut ptr));
        assert_eq!(CStr::from_ptr(ptr).to_str().unwrap(), "cabi#t1");
        lmflow_packet_drop(&mut out_pkt2);

        assert_eq!(lmflow_kernel_runner_end_run(r, 0, std::ptr::null()), 0);
        assert_eq!(lmflow_kernel_runner_shutdown(r), 0);
        lmflow_kernel_runner_free(r);
    }
}

// ===========================================================================
// 4. End-to-End Composition: sticky_inputs + Batch max_wait_ms + continue_streaming
// ===========================================================================

#[test]
fn multimodal_see_hear_think_mini_pipeline_e2e() {
    register_v2_kernels();
    let g = Graph::from_yaml(
        r#"
executors:
  - name: pool
    type: ThreadPoolExecutor
    num_threads: 3
input_ports: [audio_text, vision_scene]
output_ports: [llm_tokens]
nodes:
  - name: prompt_builder
    kernel: V2MultimodalPrompt
    executor: pool
    input_ports: [audio_text, vision_scene]
    output_ports: [prompt]
    sticky_inputs:
      - port: vision_scene
        require_initial: true
    input_policy: { type: batch, capacity: 4, max_wait_ms: 40 }
  - name: llm
    kernel: V2TokenStream
    executor: pool
    input_ports: [prompt]
    output_ports: [llm_tokens]
    options: { tokens: 3 }
"#,
    )
    .unwrap();

    let out = g.add_poller("llm_tokens").unwrap();
    g.start().unwrap();
    let vision = g.input("vision_scene").unwrap();
    let audio = g.input("audio_text").unwrap();

    vision
        .send(Packet::from_string("person,cup").at(Timestamp(0)))
        .unwrap();
    audio
        .send(Packet::from_string("what is").at(Timestamp(10)))
        .unwrap();
    audio
        .send(Packet::from_string("on table").at(Timestamp(11)))
        .unwrap();

    let mut turn1 = Vec::new();
    for _ in 0..3 {
        turn1.push(out.next().unwrap().as_str().unwrap().to_string());
    }
    assert_eq!(
        turn1,
        vec![
            "[person,cup] what is on table#t0",
            "[person,cup] what is on table#t1",
            "[person,cup] what is on table#t2",
        ]
    );

    vision
        .send(Packet::from_string("cat,laptop").at(Timestamp(50)))
        .unwrap();
    audio
        .send(Packet::from_string("now?").at(Timestamp(60)))
        .unwrap();

    let mut turn2 = Vec::new();
    for _ in 0..3 {
        turn2.push(out.next().unwrap().as_str().unwrap().to_string());
    }
    assert_eq!(
        turn2,
        vec![
            "[cat,laptop] now?#t0",
            "[cat,laptop] now?#t1",
            "[cat,laptop] now?#t2",
        ]
    );

    g.close_all_inputs();
    assert!(out.next().is_none());
    g.wait_done().unwrap();
}
