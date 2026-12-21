//! Regression tests for BlockRuntime reset rollback, forced-termination EndRun
//! output discarding, and downstream EndRun failure attribution.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, Once};
use std::time::Duration;

use lmflow::{
    register_kernel, Error, Graph, Kernel, KernelContract, KernelCtx, Packet, Result,
    RunTermination, Timestamp,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());
static BLOCK_EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static FAIL_S2_RUN: AtomicUsize = AtomicUsize::new(0);
static S2_BEGIN_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
static FAIL_DOWNSTREAM_ON_END_RUN: AtomicBool = AtomicBool::new(false);

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
struct EmitOnEndRunStage {
    name: String,
}
impl Kernel for EmitOnEndRunStage {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.name = ctx.node_name().to_string();
        Ok(())
    }
    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:begin", self.name));
        Ok(())
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:process", self.name));
        let p = ctx.take_input(0);
        ctx.emit(0, p)
    }
    fn end_run(&mut self, ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:end", self.name));
        ctx.emit(0, Packet::from_i64(999).at(Timestamp(100)))?;
        Ok(())
    }
}

#[derive(Default)]
struct MiddleStage {
    name: String,
}
impl Kernel for MiddleStage {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.name = ctx.node_name().to_string();
        Ok(())
    }
    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:begin", self.name));
        Ok(())
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:process", self.name));
        let p = ctx.take_input(0);
        ctx.emit(0, p)
    }
    fn end_run(&mut self, _ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:end", self.name));
        Ok(())
    }
}

#[derive(Default)]
struct ConditionalTailStage {
    name: String,
}
impl Kernel for ConditionalTailStage {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.name = ctx.node_name().to_string();
        Ok(())
    }
    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        let attempt = S2_BEGIN_ATTEMPTS.fetch_add(1, Ordering::SeqCst) + 1;
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:begin:{attempt}", self.name));
        if FAIL_S2_RUN.load(Ordering::SeqCst) == attempt {
            return Err(Error::Kernel(format!(
                "tail begin_run failed on attempt {attempt}"
            )));
        }
        Ok(())
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let val = ctx.input(0).and_then(Packet::as_i64).unwrap_or(-1);
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:process:{val}", self.name));
        if FAIL_DOWNSTREAM_ON_END_RUN.load(Ordering::SeqCst) && val == 999 {
            return Err(Error::Kernel("tail rejected end_run flush packet".into()));
        }
        let p = ctx.take_input(0);
        ctx.emit(0, p)
    }
    fn end_run(&mut self, _ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        BLOCK_EVENTS
            .lock()
            .unwrap()
            .push(format!("{}:end", self.name));
        Ok(())
    }
}

fn register_block_regression_kernels() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<EmitOnEndRunStage>("BlockRegEmitOnEndRun").unwrap();
        register_kernel::<MiddleStage>("BlockRegMiddle").unwrap();
        register_kernel::<ConditionalTailStage>("BlockRegTail").unwrap();
    });
}

#[test]
fn block_reset_begin_run_failure_rolls_back_all_attempted_stages_in_reverse() {
    let _g = lock();
    register_block_regression_kernels();
    BLOCK_EVENTS.lock().unwrap().clear();
    S2_BEGIN_ATTEMPTS.store(0, Ordering::SeqCst);
    FAIL_S2_RUN.store(2, Ordering::SeqCst);
    FAIL_DOWNSTREAM_ON_END_RUN.store(false, Ordering::SeqCst);

    let g = Graph::from_yaml(
        r#"
executors:
  - {name: host, type: DelegatingExecutor}
nodes:
  - name: blk
    executor: host
    input_ports: [in]
    output_ports: [out]
    block:
      - {name: s0, kernel: BlockRegEmitOnEndRun, input_ports: [in], output_ports: [t0]}
      - {name: s1, kernel: BlockRegMiddle, input_ports: [t0], output_ports: [t1]}
      - {name: s2, kernel: BlockRegTail, input_ports: [t1], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = g.add_poller("out").unwrap();

    // Run 1 succeeds cleanly; all stage.run_ended become true.
    g.start().unwrap();
    g.close_all_inputs();
    g.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(poller.next().unwrap().as_i64(), Some(999));

    // Reset and start Run 2 where s2::begin_run fails.
    BLOCK_EVENTS.lock().unwrap().clear();
    g.reset().unwrap();
    let err = g.start().expect_err("Run 2 s2::begin_run must fail");
    assert!(err
        .to_string()
        .contains("tail begin_run failed on attempt 2"));

    let events = BLOCK_EVENTS.lock().unwrap().clone();
    assert_eq!(
        events,
        vec![
            "blk/s0:begin",
            "blk/s1:begin",
            "blk/s2:begin:2",
            "blk/s2:end",
            "blk/s1:end",
            "blk/s0:end",
        ],
        "Run 2 rollback must run EndRun in reverse including the failing stage and never feed failed s2::process"
    );
}

#[test]
fn block_forced_termination_discards_end_run_outputs() {
    let _g = lock();
    register_block_regression_kernels();
    BLOCK_EVENTS.lock().unwrap().clear();
    S2_BEGIN_ATTEMPTS.store(0, Ordering::SeqCst);
    FAIL_S2_RUN.store(0, Ordering::SeqCst);
    FAIL_DOWNSTREAM_ON_END_RUN.store(false, Ordering::SeqCst);

    let g = Graph::from_yaml(
        r#"
executors:
  - {name: host, type: DelegatingExecutor}
nodes:
  - name: blk
    executor: host
    input_ports: [in]
    output_ports: [out]
    block:
      - {name: s0, kernel: BlockRegEmitOnEndRun, input_ports: [in], output_ports: [t0]}
      - {name: s2, kernel: BlockRegTail, input_ports: [t0], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = g.add_poller("out").unwrap();

    g.start().unwrap();
    g.cancel();
    let err = g
        .wait_done_timeout(Duration::from_secs(2))
        .expect_err("cancelled graph must return Cancelled");
    assert!(matches!(err, Error::Cancelled));

    // Downstream s2 must NOT have processed s0's EndRun output, and output poller must receive nothing.
    assert!(
        poller.next().is_none(),
        "forced termination must discard block EndRun output"
    );
    let events = BLOCK_EVENTS.lock().unwrap().clone();
    assert!(
        !events.iter().any(|e| e.contains("process:999")),
        "downstream stage must not process upstream EndRun output on forced termination: {events:?}"
    );
    assert!(events.contains(&"blk/s0:end".to_string()));
    assert!(events.contains(&"blk/s2:end".to_string()));
}

#[test]
fn block_normal_end_run_downstream_process_error_attributes_failing_stage() {
    let _g = lock();
    register_block_regression_kernels();
    BLOCK_EVENTS.lock().unwrap().clear();
    S2_BEGIN_ATTEMPTS.store(0, Ordering::SeqCst);
    FAIL_S2_RUN.store(0, Ordering::SeqCst);
    FAIL_DOWNSTREAM_ON_END_RUN.store(true, Ordering::SeqCst);

    let g = Graph::from_yaml(
        r#"
executors:
  - {name: host, type: DelegatingExecutor}
nodes:
  - name: blk
    executor: host
    input_ports: [in]
    output_ports: [out]
    block:
      - {name: s0, kernel: BlockRegEmitOnEndRun, input_ports: [in], output_ports: [t0]}
      - {name: s2, kernel: BlockRegTail, input_ports: [t0], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();

    g.start().unwrap();
    g.close_all_inputs();
    g.wait_done_timeout(Duration::from_secs(2)).unwrap();

    let report = g.cleanup_report();
    assert_eq!(
        report.failures.len(),
        1,
        "expected 1 cleanup failure: {report:?}"
    );
    let failure = &report.failures[0];
    assert_eq!(
        failure.node.as_deref(),
        Some("blk/s2"),
        "downstream Process error during EndRun must be attributed to failing stage blk/s2, not upstream blk/s0"
    );
    assert_eq!(failure.kernel, "BlockRegTail");
    assert!(failure
        .error
        .to_string()
        .contains("tail rejected end_run flush packet"));
}
