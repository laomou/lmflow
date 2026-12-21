//! Regression tests for graph lifecycle, normal-close cancellation,
//! teardown ordering, and thread-pool close advancement.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, Once};
use std::time::{Duration, Instant};

use lmflow::{
    register_kernel, Error, Graph, Kernel, KernelContract, KernelCtx, Packet, Result,
    RunTermination, Timestamp,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());
static FINITE_CLOSED: AtomicBool = AtomicBool::new(false);
static FAST_CLOSED_TX: Mutex<Option<mpsc::Sender<()>>> = Mutex::new(None);
static SLOW_ENTERED_TX: Mutex<Option<mpsc::Sender<()>>> = Mutex::new(None);
static SLOW_RELEASE_RX: Mutex<Option<mpsc::Receiver<()>>> = Mutex::new(None);
static SLOW_PROCESSED: AtomicUsize = AtomicUsize::new(0);
static LIFECYCLE_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// --- #1: Normal-close cancellation regression kernels ---

#[derive(Default)]
struct FiniteSource;
impl Kernel for FiniteSource {
    fn get_contract(c: &mut KernelContract) {
        c.output_any(0);
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        ctx.emit(0, Packet::from_i64(1).at(Timestamp(1)))?;
        ctx.source_done();
        Ok(())
    }
    fn end_run(&mut self, _ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        FINITE_CLOSED.store(true, Ordering::Release);
        Ok(())
    }
}

#[derive(Default)]
struct InfiniteSource {
    ts: i64,
}
impl Kernel for InfiniteSource {
    fn get_contract(c: &mut KernelContract) {
        c.output_any(0);
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.ts += 1;
        ctx.emit(0, Packet::from_i64(self.ts).at(Timestamp(self.ts)))?;
        ctx.source_yield(Duration::from_millis(5));
        Ok(())
    }
}

#[derive(Default)]
struct FastStage;
impl Kernel for FastStage {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let p = ctx.take_input(0);
        ctx.emit(0, p)
    }
    fn end_run(&mut self, _ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        if let Some(tx) = FAST_CLOSED_TX.lock().unwrap().take() {
            let _ = tx.send(());
        }
        Ok(())
    }
}

#[derive(Default)]
struct GatedSlowStage;
impl Kernel for GatedSlowStage {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        SLOW_PROCESSED.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = SLOW_ENTERED_TX.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let rx = SLOW_RELEASE_RX.lock().unwrap().take();
        if let Some(rx) = rx {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
        let p = ctx.take_input(0);
        ctx.emit(0, p)
    }
}

// --- #4: Teardown & lifecycle ordering regression kernels ---

#[derive(Default)]
struct LifecycleRecorder {
    name: String,
}
impl Kernel for LifecycleRecorder {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.name = ctx.node_name().to_string();
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:init", self.name));
        Ok(())
    }
    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:begin", self.name));
        Ok(())
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let p = ctx.take_input(0);
        ctx.emit(0, p)
    }
    fn end_run(&mut self, _ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:end", self.name));
        Ok(())
    }
    fn shutdown(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:shutdown", self.name));
        Ok(())
    }
}

#[derive(Default)]
struct TwoInputRecorder {
    name: String,
}
impl Kernel for TwoInputRecorder {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.input_any(1);
        c.output_any(0);
    }
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.name = ctx.node_name().to_string();
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:init", self.name));
        Ok(())
    }
    fn begin_run(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:begin", self.name));
        Ok(())
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let a = ctx.take_input(0);
        ctx.emit(0, a)
    }
    fn end_run(&mut self, _ctx: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:end", self.name));
        Ok(())
    }
    fn shutdown(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        LIFECYCLE_LOG
            .lock()
            .unwrap()
            .push(format!("{}:shutdown", self.name));
        Ok(())
    }
}

#[derive(Default)]
struct SplitBurstProducer;
impl Kernel for SplitBurstProducer {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
        c.output_any(1);
    }
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let _ = ctx.take_input(0);
        // Emit 3 packets on port 0 (timestamps 1, 2, 3) and 1 packet on port 1 at timestamp 10.
        // With capacity 1 on port 0 and Sync alignment at downstream join, port 0 stalls permanently.
        ctx.emit(0, Packet::from_i64(1).at(Timestamp(1)))?;
        ctx.emit(0, Packet::from_i64(2).at(Timestamp(2)))?;
        ctx.emit(0, Packet::from_i64(3).at(Timestamp(3)))?;
        ctx.emit(1, Packet::from_i64(10).at(Timestamp(10)))?;
        Ok(())
    }
}

fn register_regression_kernels() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<FiniteSource>("RegFiniteSource").unwrap();
        register_kernel::<InfiniteSource>("RegInfiniteSource").unwrap();
        register_kernel::<FastStage>("RegFastStage").unwrap();
        register_kernel::<GatedSlowStage>("RegGatedSlowStage").unwrap();
        register_kernel::<LifecycleRecorder>("RegLifecycleRecorder").unwrap();
        register_kernel::<TwoInputRecorder>("RegTwoInputRecorder").unwrap();
        register_kernel::<SplitBurstProducer>("RegSplitBurstProducer").unwrap();
    });
}

#[test]
fn multi_source_graph_remains_cancellable_after_one_source_closes() {
    let _guard = test_lock();
    register_regression_kernels();
    let yaml = r#"
executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 2}
nodes:
  - {name: finite, kernel: RegFiniteSource, executor: cpu, output_ports: [a]}
  - {name: infinite, kernel: RegInfiniteSource, executor: cpu, output_ports: [b]}
output_ports: [a, b]
"#;

    // Part 1: explicit cancel() + wait_done_timeout() after finite source closes.
    {
        FINITE_CLOSED.store(false, Ordering::Release);
        let g = Graph::from_yaml(yaml).unwrap();
        g.start().unwrap();

        let deadline = Instant::now() + Duration::from_secs(3);
        while !FINITE_CLOSED.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "finite source never closed");
            std::thread::sleep(Duration::from_millis(5));
        }

        g.cancel();
        let err = g
            .wait_done_timeout(Duration::from_secs(3))
            .expect_err("cancelled multi-source graph must report Cancelled");
        assert!(matches!(err, Error::Cancelled), "unexpected error: {err:?}");
        assert_eq!(g.termination(), Some(RunTermination::Cancelled));
    }

    // Part 2: dropping the graph after finite source closes must not hang.
    {
        FINITE_CLOSED.store(false, Ordering::Release);
        let g = Graph::from_yaml(yaml).unwrap();
        g.start().unwrap();

        let deadline = Instant::now() + Duration::from_secs(3);
        while !FINITE_CLOSED.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "finite source never closed");
            std::thread::sleep(Duration::from_millis(5));
        }

        let start = Instant::now();
        drop(g);
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "dropping graph after one source closed took too long: {:?}",
            start.elapsed()
        );
    }
}

#[test]
fn pipeline_remains_cancellable_after_upstream_closes_while_downstream_still_runs() {
    let _guard = test_lock();
    register_regression_kernels();
    let yaml = r#"
executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 2}
nodes:
  - {name: fast, kernel: RegFastStage, executor: cpu, input_ports: [in], output_ports: [mid]}
  - {name: slow, kernel: RegGatedSlowStage, executor: cpu, input_ports: [mid], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#;

    let (fast_closed_tx, fast_closed_rx) = mpsc::channel();
    let (slow_entered_tx, slow_entered_rx) = mpsc::channel();
    let (slow_release_tx, slow_release_rx) = mpsc::channel();
    *FAST_CLOSED_TX.lock().unwrap() = Some(fast_closed_tx);
    *SLOW_ENTERED_TX.lock().unwrap() = Some(slow_entered_tx);
    *SLOW_RELEASE_RX.lock().unwrap() = Some(slow_release_rx);
    SLOW_PROCESSED.store(0, Ordering::SeqCst);

    let g = Graph::from_yaml(yaml).unwrap();
    let input = g.input("in").unwrap();
    g.start().unwrap();
    input.send(Packet::from_i64(1).at(Timestamp(1))).unwrap();
    input.send(Packet::from_i64(2).at(Timestamp(2))).unwrap();
    g.close_all_inputs();

    slow_entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("slow must enter process on packet 1");
    fast_closed_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("fast must complete EndRun while slow is still running");

    g.cancel();
    let _ = slow_release_tx.send(());

    let err = g
        .wait_done_timeout(Duration::from_secs(3))
        .expect_err("cancel while downstream still has work must win");
    assert!(matches!(err, Error::Cancelled), "unexpected error: {err:?}");
    assert_eq!(g.termination(), Some(RunTermination::Cancelled));
    assert_eq!(
        SLOW_PROCESSED.load(Ordering::SeqCst),
        1,
        "downstream must not process queued packet 2 after cancel"
    );
}

#[test]
fn dropping_unstarted_and_reset_graphs_does_not_stall_on_wait_done() {
    let _guard = test_lock();
    register_regression_kernels();
    let yaml = r#"
executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 1}
nodes:
  - {name: p, kernel: RegLifecycleRecorder, executor: cpu, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#;

    let start = Instant::now();
    // 10 unstarted graphs: previously stalled >= 50ms each (>= 500ms total).
    for _ in 0..10 {
        LIFECYCLE_LOG.lock().unwrap().clear();
        let g = Graph::from_yaml(yaml).unwrap();
        drop(g);
        assert!(
            LIFECYCLE_LOG.lock().unwrap().is_empty(),
            "unstarted graph must not invoke kernel callbacks"
        );
    }

    // 10 reset graphs: previously stalled >= 50ms each (>= 500ms total).
    for _ in 0..10 {
        LIFECYCLE_LOG.lock().unwrap().clear();
        let g = Graph::from_yaml(yaml).unwrap();
        g.start().unwrap();
        g.close_all_inputs();
        g.wait_done_timeout(Duration::from_secs(2)).unwrap();
        g.reset().unwrap();
        drop(g);
        let events = LIFECYCLE_LOG.lock().unwrap().clone();
        assert_eq!(
            events,
            vec!["p:init", "p:begin", "p:end", "p:shutdown"],
            "reset graph drop must run shutdown without extra EndRun"
        );
    }

    assert!(
        start.elapsed() < Duration::from_millis(800),
        "dropping 20 unstarted/reset graphs stalled: {:?}",
        start.elapsed()
    );
}

#[test]
fn shutdown_and_teardown_run_end_run_before_shutdown_when_wait_done_fails_early() {
    let _guard = test_lock();
    register_regression_kernels();
    let yaml = r#"
executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 2}
nodes:
  - name: prod
    kernel: RegSplitBurstProducer
    executor: cpu
    input_ports: [in]
    output_ports: [a, b]
  - name: join
    kernel: RegTwoInputRecorder
    executor: cpu
    input_ports: [a, b]
    output_ports: [out]
    input_queues: { packets: 1 }
input_ports: [in]
output_ports: [out]
"#;

    for explicit_shutdown in [true, false] {
        LIFECYCLE_LOG.lock().unwrap().clear();
        let g = Graph::from_yaml(yaml).unwrap();
        let retained_input = g.input("in").unwrap();
        g.start().unwrap();
        retained_input
            .send(Packet::from_i64(1).at(Timestamp(1)))
            .unwrap();
        g.close_all_inputs();

        // Wait until the bounded queue stalls so wait_done inside shutdown/teardown would fail early.
        let stall_err = g
            .wait_done_timeout(Duration::from_secs(3))
            .expect_err("impossible alignment with capacity 1 must stall");
        assert!(
            matches!(stall_err, Error::Kernel(_)),
            "expected stall error, got {stall_err:?}"
        );

        if explicit_shutdown {
            let report = g.shutdown().unwrap();
            assert!(report.is_empty(), "unexpected cleanup failures: {report:?}");
            drop(g);
        } else {
            drop(g);
        }
        // Dropping the last retained Input handle afterwards must not invoke EndRun again.
        drop(retained_input);

        let events = LIFECYCLE_LOG.lock().unwrap().clone();
        assert_eq!(
            events,
            vec!["join:init", "join:begin", "join:end", "join:shutdown"],
            "explicit_shutdown={explicit_shutdown}: EndRun must run strictly before Shutdown and never repeat"
        );
    }
}

#[test]
fn thread_pool_graph_closes_and_notifies_observer_after_idle_input_close_without_wait_done() {
    let _guard = test_lock();
    register_regression_kernels();
    let yaml = r#"
executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 1}
nodes:
  - {name: p, kernel: RegFastStage, executor: cpu, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#;

    let (closed_tx, closed_rx) = mpsc::channel();
    *FAST_CLOSED_TX.lock().unwrap() = Some(closed_tx);

    let g = Graph::from_yaml(yaml).unwrap();
    let (data_tx, data_rx) = mpsc::channel();
    g.observe("out", move |pkt| {
        let _ = data_tx.send(pkt.as_i64().unwrap());
    })
    .unwrap();
    let poller = g.add_poller("out").unwrap();

    let input = g.input("in").unwrap();
    g.start().unwrap();
    input.send(Packet::from_i64(42).at(Timestamp(1))).unwrap();

    assert_eq!(data_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 42);
    assert_eq!(poller.next().unwrap().as_i64().unwrap(), 42);
    // Guarantee the worker has completely finished finish(p) and gone idle before closing input.
    g.wait_until_idle().unwrap();

    // Close input WITHOUT calling wait_done() or pump_step() — the ThreadPool must advance close on its own.
    g.close_input("in").unwrap();
    closed_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("node EndRun must execute on the ThreadPool after closing input while idle");

    let deadline = Instant::now() + Duration::from_secs(2);
    while !matches!(
        poller.try_next_status().unwrap(),
        lmflow::PollerStatus::Closed
    ) {
        assert!(
            Instant::now() < deadline,
            "output poller never observed Closed after idle input close"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    g.wait_done_timeout(Duration::from_secs(2)).unwrap();
}
