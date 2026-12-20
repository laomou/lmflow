//! Regression coverage for immutable run termination and explicit poller EOF.

use std::ffi::{CStr, CString};
use std::sync::{Condvar, Mutex, Once, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use lmflow::ffi::{self, LMFlowGraph, LMFlowPacket};
use lmflow::{
    register_kernel, Error, Graph, Kernel, KernelContract, KernelCtx, Packet, PollerStatus, Result,
    RunTermination, State, Timestamp,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Gate {
    entered: Mutex<bool>,
    released: Mutex<bool>,
    changed: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            entered: Mutex::new(false),
            released: Mutex::new(false),
            changed: Condvar::new(),
        }
    }

    fn enter_and_wait(&self) {
        let mut entered = self.entered.lock().unwrap();
        *entered = true;
        self.changed.notify_all();
        while !*self.released.lock().unwrap() {
            entered = self.changed.wait(entered).unwrap();
        }
    }

    fn wait_until_entered(&self, timeout: Duration) -> bool {
        let (entered, _) = self
            .changed
            .wait_timeout_while(self.entered.lock().unwrap(), timeout, |entered| !*entered)
            .unwrap();
        *entered
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.changed.notify_all();
    }

    fn reset(&self) {
        *self.entered.lock().unwrap() = false;
        *self.released.lock().unwrap() = false;
    }
}

static END_RUN_ERROR: Mutex<Option<String>> = Mutex::new(None);
static END_RUN_GATE: OnceLock<Gate> = OnceLock::new();
static END_RUN_SNAPSHOT_GATE: OnceLock<Gate> = OnceLock::new();
static END_RUN_SNAPSHOTS: Mutex<Vec<(String, RunTermination, i32)>> = Mutex::new(Vec::new());
static PROCESS_GATE: OnceLock<Gate> = OnceLock::new();
static SHUTDOWN_GATE: OnceLock<Gate> = OnceLock::new();

fn shutdown_gate() -> &'static Gate {
    SHUTDOWN_GATE.get_or_init(Gate::new)
}

fn end_run_gate() -> &'static Gate {
    END_RUN_GATE.get_or_init(Gate::new)
}

fn end_run_snapshot_gate() -> &'static Gate {
    END_RUN_SNAPSHOT_GATE.get_or_init(Gate::new)
}

fn process_gate() -> &'static Gate {
    PROCESS_GATE.get_or_init(Gate::new)
}

fn record_end_run_snapshot(context: &KernelCtx, termination: RunTermination) {
    END_RUN_SNAPSHOTS.lock().unwrap().push((
        context.node_name().to_owned(),
        termination,
        context.termination_kind(),
    ));
}

fn assert_end_run_snapshots(expected: RunTermination) {
    let snapshots = END_RUN_SNAPSHOTS.lock().unwrap();
    assert_eq!(snapshots.len(), 2, "{snapshots:?}");
    let mut names: Vec<_> = snapshots.iter().map(|(name, _, _)| name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["sink", "source"], "{snapshots:?}");
    for (name, termination, kind) in snapshots.iter() {
        assert_eq!(termination, &expected, "{name} saw {termination:?}");
        assert_eq!(
            *kind,
            expected.termination_kind(),
            "{name} context kind does not match its callback"
        );
    }
}

#[derive(Default)]
struct EndRunSnapshotSource;

impl Kernel for EndRunSnapshotSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.source_done();
        Ok(())
    }

    fn end_run(&mut self, context: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        record_end_run_snapshot(context, termination);
        end_run_snapshot_gate().enter_and_wait();
        Ok(())
    }
}

#[derive(Default)]
struct EndRunSnapshotSink;

impl Kernel for EndRunSnapshotSink {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
    }

    fn process(&mut self, _context: &mut KernelCtx) -> Result<()> {
        Ok(())
    }

    fn end_run(&mut self, context: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        record_end_run_snapshot(context, termination);
        Ok(())
    }
}

#[derive(Default)]
struct CancelBeforeCloseSource;

impl Kernel for CancelBeforeCloseSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        process_gate().enter_and_wait();
        context.source_done();
        Ok(())
    }

    fn end_run(&mut self, context: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        record_end_run_snapshot(context, termination);
        Ok(())
    }
}

#[derive(Default)]
struct ErrorFromInput;

impl Kernel for ErrorFromInput {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        let message = context
            .input(0)
            .and_then(Packet::as_str)
            .unwrap_or("missing")
            .to_owned();
        context.set_error(&message);
        Err(context.fail(&message))
    }

    fn end_run(&mut self, _context: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        *END_RUN_ERROR.lock().unwrap() = match &termination {
            RunTermination::Error(error) => Some(error.to_string()),
            _ => None,
        };
        Ok(())
    }
}

#[derive(Default)]
struct PassThrough;

impl Kernel for PassThrough {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.forward(0, 0)
    }
}

#[derive(Default)]
struct OnePacketSource;

impl Kernel for OnePacketSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.emit(0, Packet::from_i64(42))?;
        context.source_done();
        Ok(())
    }
}

#[derive(Default)]
struct CancelDuringEndRunSource;

impl Kernel for CancelDuringEndRunSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.emit(0, Packet::from_i64(7))?;
        context.source_done();
        Ok(())
    }

    fn end_run(&mut self, _context: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        end_run_gate().enter_and_wait();
        Ok(())
    }
}

#[derive(Default)]
struct BufferedErrorSource {
    emitted: bool,
}

impl Kernel for BufferedErrorSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        if !self.emitted {
            self.emitted = true;
            context.emit(0, Packet::from_i64(5))?;
            return Ok(());
        }
        context.set_error("buffered-error");
        Err(context.fail("buffered-error"))
    }
}

#[derive(Default)]
struct BufferedCancelSource;

impl Kernel for BufferedCancelSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.emit(0, Packet::from_i64(6))?;
        context.source_yield(Duration::from_secs(60));
        Ok(())
    }
}

#[derive(Default)]
struct BlockingShutdownSource;

impl Kernel for BlockingShutdownSource {
    fn get_contract(_contract: &mut KernelContract) {}

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.source_done();
        Ok(())
    }

    fn shutdown(&mut self, _context: &mut KernelCtx) -> Result<()> {
        shutdown_gate().enter_and_wait();
        Ok(())
    }
}

fn register_test_items() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<ErrorFromInput>("TerminationErrorFromInput").unwrap();
        register_kernel::<PassThrough>("TerminationPassThrough").unwrap();
        register_kernel::<OnePacketSource>("TerminationOnePacketSource").unwrap();
        register_kernel::<CancelDuringEndRunSource>("TerminationCancelDuringEndRunSource").unwrap();
        register_kernel::<BufferedErrorSource>("TerminationBufferedErrorSource").unwrap();
        register_kernel::<BufferedCancelSource>("TerminationBufferedCancelSource").unwrap();
        register_kernel::<BlockingShutdownSource>("TerminationBlockingShutdownSource").unwrap();
        register_kernel::<EndRunSnapshotSource>("TerminationEndRunSnapshotSource").unwrap();
        register_kernel::<EndRunSnapshotSink>("TerminationEndRunSnapshotSink").unwrap();
        register_kernel::<CancelBeforeCloseSource>("TerminationCancelBeforeCloseSource").unwrap();
    });
}

fn input_error_graph() -> Graph {
    Graph::from_yaml(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 4}]
nodes:
  - {name: fail, kernel: TerminationErrorFromInput, executor: pool, input_ports: [in]}
input_ports: [in]
"#,
    )
    .unwrap()
}

fn source_graph(kernel: &str) -> Graph {
    Graph::from_yaml(&format!(
        r#"
executors: [{{name: pool, type: ThreadPoolExecutor, num_threads: 1}}]
nodes:
  - {{name: source, kernel: {kernel}, executor: pool, output_ports: [out]}}
output_ports: [out]
"#
    ))
    .unwrap()
}

fn delegated_graph() -> Graph {
    Graph::from_yaml(
        r#"
executors: [{name: host, type: DelegatingExecutor}]
nodes:
  - {name: pass, kernel: TerminationPassThrough, executor: host, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap()
}

fn error_message(error: &Error) -> String {
    error.to_string()
}

fn new_c_graph(yaml: &str) -> *mut LMFlowGraph {
    let yaml = CString::new(yaml).unwrap();
    let graph = ffi::lmflow_graph_new();
    assert!(!graph.is_null());
    assert_eq!(
        unsafe { ffi::lmflow_graph_init_from_yaml(graph, yaml.as_ptr()) },
        0
    );
    graph
}

fn free_c_graph(graph: *mut LMFlowGraph) {
    unsafe { ffi::lmflow_graph_free(graph) };
}

#[test]
fn primary_error_matches_termination_end_run_and_wait_result_across_workers() {
    let _guard = test_lock();
    register_test_items();
    *END_RUN_ERROR.lock().unwrap() = None;
    let graph = input_error_graph();
    graph.start().unwrap();
    for index in 0..16 {
        let _ = graph
            .input("in")
            .unwrap()
            .send(Packet::from_string(&format!("error-{index}")).at(Timestamp(index)));
    }
    graph.close_all_inputs();
    let wait_error = graph.wait_done_timeout(Duration::from_secs(2)).unwrap_err();
    let wait_message = error_message(&wait_error);
    let termination = graph.termination().expect("error termination");
    let RunTermination::Error(primary) = termination else {
        panic!("expected error termination, got {termination:?}");
    };
    assert_eq!(error_message(&primary), wait_message);
    assert_eq!(graph.last_error().as_deref(), Some(wait_message.as_str()));
    assert_eq!(
        END_RUN_ERROR.lock().unwrap().as_deref(),
        Some(wait_message.as_str())
    );
}

#[test]
fn c_abi_primary_error_matches_termination_and_wait_status() {
    let _guard = test_lock();
    register_test_items();
    *END_RUN_ERROR.lock().unwrap() = None;
    let graph = new_c_graph(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 4}]
nodes:
  - {name: fail, kernel: TerminationErrorFromInput, executor: pool, input_ports: [in]}
input_ports: [in]
"#,
    );
    let input = unsafe { ffi::lmflow_graph_input(graph, c"in".as_ptr()) };
    assert!(!input.is_null());
    assert_eq!(unsafe { ffi::lmflow_graph_start(graph) }, 0);
    for index in 0..16 {
        let text = CString::new(format!("c-error-{index}")).unwrap();
        let packet = unsafe { ffi::lmflow_packet_from_str(text.as_ptr(), index) };
        let _ = unsafe { ffi::lmflow_input_send(input, packet) };
    }
    unsafe { ffi::lmflow_graph_close_all_inputs(graph) };
    assert_eq!(
        unsafe { ffi::lmflow_graph_wait_done_timeout(graph, 2_000) },
        lmflow::status::code::KERNEL
    );
    let mut kind = u32::MAX;
    let mut message = std::ptr::null();
    assert_eq!(
        unsafe { ffi::lmflow_graph_termination(graph, &mut kind, &mut message) },
        0
    );
    assert_eq!(kind, ffi::TERMINATION_ERROR);
    let termination_message = unsafe { CStr::from_ptr(message) }.to_str().unwrap();
    let wait_message = unsafe { CStr::from_ptr(ffi::lmflow_last_error()) }
        .to_str()
        .unwrap();
    assert!(
        wait_message.ends_with(termination_message),
        "{wait_message} vs {termination_message}"
    );
    assert_eq!(END_RUN_ERROR.lock().unwrap().as_deref(), Some(wait_message));
    unsafe {
        ffi::lmflow_input_free(input);
        ffi::lmflow_graph_free(graph);
    }
}

#[test]
fn late_cancel_does_not_replace_error_termination() {
    let _guard = test_lock();
    register_test_items();
    let graph = input_error_graph();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_string("primary-error").at(Timestamp(0)))
        .unwrap();
    graph.close_all_inputs();
    let first = graph.wait_done_timeout(Duration::from_secs(2)).unwrap_err();
    let termination = graph.termination().unwrap();
    graph.cancel();
    let second = graph.wait_done_timeout(Duration::from_secs(2)).unwrap_err();
    assert_eq!(error_message(&first), error_message(&second));
    assert_eq!(
        format!("{:?}", graph.termination().unwrap()),
        format!("{termination:?}")
    );
}

#[test]
fn normal_termination_wins_over_cancel_from_end_run() {
    let _guard = test_lock();
    register_test_items();
    let graph = source_graph("TerminationCancelDuringEndRunSource");
    let output = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    assert!(end_run_gate().wait_until_entered(Duration::from_secs(2)));
    graph.cancel();
    end_run_gate().release();
    graph.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(graph.termination(), Some(RunTermination::Normal)));
    graph.cancel();
    graph.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(graph.termination(), Some(RunTermination::Normal)));
    assert!(matches!(
        output.try_next_status().unwrap(),
        PollerStatus::Packet(_)
    ));
    assert!(matches!(
        output.try_next_status().unwrap(),
        PollerStatus::Closed
    ));
}

#[test]
fn normal_close_reservation_rejects_cancellation_during_end_run() {
    let _guard = test_lock();
    register_test_items();
    end_run_snapshot_gate().reset();
    END_RUN_SNAPSHOTS.lock().unwrap().clear();
    let graph = Graph::from_yaml(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: TerminationEndRunSnapshotSource, executor: pool, output_ports: [out]}
  - {name: sink, kernel: TerminationEndRunSnapshotSink, executor: pool, input_ports: [out]}
input_ports: []
output_ports: []
"#,
    )
    .unwrap();

    graph.start().unwrap();
    assert!(end_run_snapshot_gate().wait_until_entered(Duration::from_secs(2)));
    graph.cancel();
    end_run_snapshot_gate().release();

    graph.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_end_run_snapshots(RunTermination::Normal);
    assert!(matches!(graph.termination(), Some(RunTermination::Normal)));
}

#[test]
fn cancellation_before_normal_close_reservation_wins_end_run_snapshot() {
    let _guard = test_lock();
    register_test_items();
    process_gate().reset();
    END_RUN_SNAPSHOTS.lock().unwrap().clear();
    let graph = Graph::from_yaml(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: TerminationCancelBeforeCloseSource, executor: pool, output_ports: [out]}
  - {name: sink, kernel: TerminationEndRunSnapshotSink, executor: pool, input_ports: [out]}
input_ports: []
output_ports: []
"#,
    )
    .unwrap();

    graph.start().unwrap();
    assert!(process_gate().wait_until_entered(Duration::from_secs(2)));
    graph.cancel();
    process_gate().release();

    assert!(matches!(
        graph.wait_done_timeout(Duration::from_secs(2)),
        Err(Error::Cancelled)
    ));
    assert_end_run_snapshots(RunTermination::Cancelled);
    assert!(matches!(
        graph.termination(),
        Some(RunTermination::Cancelled)
    ));
}

#[test]
fn observer_error_does_not_rewrite_run_wide_end_run_snapshot() {
    let _guard = test_lock();
    register_test_items();
    end_run_snapshot_gate().reset();
    END_RUN_SNAPSHOTS.lock().unwrap().clear();
    let graph = Graph::from_yaml(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: TerminationEndRunSnapshotSource, executor: pool, output_ports: [out]}
  - {name: sink, kernel: TerminationEndRunSnapshotSink, executor: pool, input_ports: [out]}
input_ports: []
output_ports: [out]
"#,
    )
    .unwrap();
    graph
        .observe_with_timestamp_bounds("out", |packet| {
            assert!(packet.is_empty());
            if packet.timestamp() == Timestamp::done() {
                panic!("snapshot observer panic");
            }
        })
        .unwrap();
    graph.start().unwrap();
    assert!(end_run_snapshot_gate().wait_until_entered(Duration::from_secs(2)));
    end_run_snapshot_gate().release();

    let wait_error = graph.wait_done_timeout(Duration::from_secs(2)).unwrap_err();
    let wait_message = error_message(&wait_error);
    assert!(
        wait_message.contains("Rust observer panicked"),
        "{wait_message}"
    );
    assert!(
        wait_message.contains("snapshot observer panic"),
        "{wait_message}"
    );
    assert_end_run_snapshots(RunTermination::Normal);
    let RunTermination::Error(primary) = graph.termination().unwrap() else {
        panic!("expected observer error termination");
    };
    assert!(error_message(&primary).contains("snapshot observer panic"));
}

#[test]
fn cancellation_does_not_rewrite_run_wide_end_run_snapshot_during_partial_drain() {
    let _guard = test_lock();
    register_test_items();
    end_run_snapshot_gate().reset();
    END_RUN_SNAPSHOTS.lock().unwrap().clear();
    let graph = Graph::from_yaml(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: TerminationEndRunSnapshotSource, executor: pool, output_ports: [mid]}
  - {name: sink, kernel: TerminationEndRunSnapshotSink, executor: pool, input_ports: [mid, gate]}
input_ports: [gate]
output_ports: []
"#,
    )
    .unwrap();
    graph.start().unwrap();
    assert!(end_run_snapshot_gate().wait_until_entered(Duration::from_secs(2)));
    graph.cancel();
    end_run_snapshot_gate().release();

    assert!(matches!(
        graph.wait_done_timeout(Duration::from_secs(2)),
        Err(Error::Cancelled)
    ));
    assert_end_run_snapshots(RunTermination::Normal);
    assert!(matches!(
        graph.termination(),
        Some(RunTermination::Cancelled)
    ));
}

#[test]
fn poller_status_distinguishes_pending_packet_and_closed() {
    let _guard = test_lock();
    register_test_items();
    let graph = delegated_graph();
    let output = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    assert!(matches!(
        output.try_next_status().unwrap(),
        PollerStatus::Pending
    ));
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(0)))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        graph.pump_step();
        match output.try_next_status().unwrap() {
            PollerStatus::Packet(packet) => {
                assert_eq!(packet.as_i64(), Some(1));
                break;
            }
            PollerStatus::Pending => assert!(Instant::now() < deadline, "packet was not produced"),
            PollerStatus::Closed => panic!("poller closed before the packet"),
        }
    }
    graph.close_all_inputs();
    graph.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(
        output.try_next_status().unwrap(),
        PollerStatus::Closed
    ));
}

#[test]
fn poller_drains_buffered_error_before_reporting_it() {
    let _guard = test_lock();
    register_test_items();
    let graph = source_graph("TerminationBufferedErrorSource");
    let output = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let error = graph.wait_done_timeout(Duration::from_secs(2)).unwrap_err();
    let wait_message = error_message(&error);
    assert!(wait_message.contains("buffered-error"), "{wait_message}");
    match output.try_next_status().unwrap() {
        PollerStatus::Packet(packet) => assert_eq!(packet.as_i64(), Some(5)),
        other => panic!("expected buffered packet, got {other:?}"),
    }
    assert_eq!(
        error_message(&output.try_next_status().unwrap_err()),
        wait_message
    );
}

#[test]
fn poller_drains_buffered_cancellation_before_reporting_it() {
    let _guard = test_lock();
    register_test_items();
    let graph = source_graph("TerminationBufferedCancelSource");
    let output = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while output.is_empty() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!output.is_empty(), "cancellation packet was not buffered");
    graph.cancel();
    assert!(matches!(
        graph.wait_done_timeout(Duration::from_secs(2)),
        Err(Error::Cancelled)
    ));
    match output.try_next_status().unwrap() {
        PollerStatus::Packet(packet) => assert_eq!(packet.as_i64(), Some(6)),
        other => panic!("expected buffered packet, got {other:?}"),
    }
    assert!(matches!(output.try_next_status(), Err(Error::Cancelled)));
}

#[test]
fn zero_node_graph_claims_normal_termination() {
    let _guard = test_lock();
    let graph = Graph::from_yaml("nodes: []").unwrap();
    graph.start().unwrap();
    graph.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(graph.state(), State::Terminated);
    assert!(matches!(graph.termination(), Some(RunTermination::Normal)));
}

#[test]
fn c_abi_zero_node_graph_claims_normal_termination() {
    let _guard = test_lock();
    let graph = new_c_graph("nodes: []");
    assert_eq!(unsafe { ffi::lmflow_graph_start(graph) }, 0);
    assert_eq!(
        unsafe { ffi::lmflow_graph_wait_done_timeout(graph, 2_000) },
        0
    );
    assert_eq!(
        unsafe { ffi::lmflow_graph_state(graph) },
        State::Terminated as i32
    );
    let mut kind = u32::MAX;
    let mut message = std::ptr::null();
    assert_eq!(
        unsafe { ffi::lmflow_graph_termination(graph, &mut kind, &mut message) },
        0
    );
    assert_eq!(kind, ffi::TERMINATION_NORMAL);
    free_c_graph(graph);
}

#[test]
fn c_abi_poller_status_distinguishes_pending_packet_and_closed() {
    let _guard = test_lock();
    register_test_items();
    let graph = new_c_graph(
        r#"
executors: [{name: host, type: DelegatingExecutor}]
nodes:
  - {name: pass, kernel: TerminationPassThrough, executor: host, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    );
    let input = unsafe { ffi::lmflow_graph_input(graph, c"in".as_ptr()) };
    let output = unsafe { ffi::lmflow_graph_add_poller(graph, c"out".as_ptr()) };
    assert!(!input.is_null() && !output.is_null());
    assert_eq!(unsafe { ffi::lmflow_graph_start(graph) }, 0);
    let mut out_packet = std::mem::MaybeUninit::<LMFlowPacket>::zeroed();
    assert_eq!(
        unsafe { ffi::lmflow_poller_try_next_status(output, out_packet.as_mut_ptr()) },
        lmflow::status::code::WOULD_BLOCK
    );
    let input_packet = ffi::lmflow_packet_from_i64(3, 0);
    assert_eq!(unsafe { ffi::lmflow_input_send(input, input_packet) }, 0);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        unsafe { ffi::lmflow_graph_pump_step(graph) };
        let status = unsafe { ffi::lmflow_poller_try_next_status(output, out_packet.as_mut_ptr()) };
        if status == lmflow::status::code::OK {
            let mut value = 0;
            assert!(unsafe { ffi::lmflow_packet_as_i64(&out_packet.assume_init(), &mut value) });
            assert_eq!(value, 3);
            let mut output_packet = unsafe { out_packet.assume_init() };
            unsafe { ffi::lmflow_packet_drop(&mut output_packet) };
            break;
        }
        assert_eq!(status, lmflow::status::code::WOULD_BLOCK);
        assert!(
            Instant::now() < deadline,
            "C poller did not receive the packet"
        );
    }
    unsafe { ffi::lmflow_graph_close_all_inputs(graph) };
    assert_eq!(
        unsafe { ffi::lmflow_graph_wait_done_timeout(graph, 2_000) },
        0
    );
    assert_eq!(
        unsafe { ffi::lmflow_poller_try_next_status(output, out_packet.as_mut_ptr()) },
        lmflow::status::code::CLOSED
    );
    unsafe {
        ffi::lmflow_poller_free(output);
        ffi::lmflow_input_free(input);
        ffi::lmflow_graph_free(graph);
    }
}

#[test]
fn c_abi_shutdown_reports_concurrent_lifecycle_failure() {
    let _guard = test_lock();
    register_test_items();
    let graph = new_c_graph(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: TerminationBlockingShutdownSource, executor: pool}
output_ports: []
"#,
    );
    assert_eq!(unsafe { ffi::lmflow_graph_start(graph) }, 0);
    assert_eq!(
        unsafe { ffi::lmflow_graph_wait_done_timeout(graph, 2_000) },
        0
    );
    let graph_address = graph as usize;
    let (sender, receiver) = std::sync::mpsc::channel();
    let first = thread::spawn(move || {
        let status = unsafe { ffi::lmflow_graph_shutdown(graph_address as *mut LMFlowGraph) };
        let _ = sender.send(status);
    });
    assert!(shutdown_gate().wait_until_entered(Duration::from_secs(2)));
    let (error_sender, error_receiver) = std::sync::mpsc::channel();
    let second = thread::spawn(move || {
        let status = unsafe { ffi::lmflow_graph_shutdown(graph_address as *mut LMFlowGraph) };
        let message = unsafe { CStr::from_ptr(ffi::lmflow_last_error()) }
            .to_string_lossy()
            .into_owned();
        let _ = error_sender.send((status, message));
    });
    let (status, message) = error_receiver.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(status, lmflow::status::code::STATE, "{message}");
    assert!(message.contains("lifecycle operation"), "{message}");
    shutdown_gate().release();
    first.join().unwrap();
    second.join().unwrap();
    assert_eq!(receiver.recv_timeout(Duration::from_secs(1)).unwrap(), 0);
    free_c_graph(graph);
}
