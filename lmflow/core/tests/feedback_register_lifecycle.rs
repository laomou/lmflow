//! Regression tests for feedback-register lifetime and drop diagnostics.

mod common;

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, Once};
use std::thread;
use std::time::{Duration, Instant};

use lmflow::packet::{fnv1a_type_id, register_type_descriptor};
use lmflow::{
    register_kernel, Graph, Kernel, KernelCtx, Packet, Result, RunTermination, Timestamp,
};

const TIMEOUT: Duration = Duration::from_secs(5);
const FOREIGN_TYPE: &str = "lmflow.test.FeedbackRegisterForeign";
static FOREIGN_DROPS: AtomicUsize = AtomicUsize::new(0);
static FOREIGN_REENTERED: AtomicBool = AtomicBool::new(false);
static FOREIGN_QUEUE_EMPTY: AtomicBool = AtomicBool::new(false);
static FOREIGN_DROP_COUNT_SEEN: AtomicUsize = AtomicUsize::new(0);
static LATE_CONSUMER_CLOSED: AtomicBool = AtomicBool::new(false);
static FEEDBACK_LOGS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[derive(Default)]
struct FeedbackPass;

impl Kernel for FeedbackPass {
    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        let packet = context.input(0).cloned().unwrap();
        context.emit(0, packet)
    }
}

#[derive(Default)]
struct FeedbackBurst;

impl Kernel for FeedbackBurst {
    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        let timestamp = context.input(0).unwrap().timestamp();
        context.emit(0, Packet::from_i64(0).at(timestamp))?;
        context.emit(
            0,
            Packet::from_i64(1).at(timestamp.next_allowed_in_stream()),
        )
    }
}

#[derive(Default)]
struct LateFeedbackProducer;

impl Kernel for LateFeedbackProducer {
    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        context.forward(0, 0)
    }
}

#[derive(Default)]
struct LateFeedbackConsumer;

impl Kernel for LateFeedbackConsumer {
    fn process(&mut self, _context: &mut KernelCtx) -> Result<()> {
        Ok(())
    }

    fn end_run(&mut self, _context: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        LATE_CONSUMER_CLOSED.store(true, Ordering::SeqCst);
        Ok(())
    }
}

fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        common::register_test_kernels();
        register_kernel::<FeedbackPass>("FeedbackRegisterPass").unwrap();
        register_kernel::<FeedbackBurst>("FeedbackRegisterBurst").unwrap();
        register_kernel::<LateFeedbackProducer>("FeedbackRegisterLateProducer").unwrap();
        register_kernel::<LateFeedbackConsumer>("FeedbackRegisterLateConsumer").unwrap();
        register_type_descriptor(fnv1a_type_id(FOREIGN_TYPE), FOREIGN_TYPE, 1, 1).unwrap();
    });
}

fn feedback_graph(kernel: &str) -> Graph {
    Graph::from_yaml(
        &r#"
executors:
  - { name: host, type: DelegatingExecutor }
nodes:
  - name: consumer
    kernel: __KERNEL__
    executor: host
    input_ports: [in, out]
    output_ports: [out]
    back_edges: [out]
input_ports: [in]
"#
        .replace("__KERNEL__", kernel),
    )
    .unwrap()
}

fn late_feedback_graph() -> Graph {
    Graph::from_yaml(
        r#"
executors:
  - { name: host, type: DelegatingExecutor }
nodes:
  - name: producer
    kernel: FeedbackRegisterLateProducer
    executor: host
    input_ports: [go]
    output_ports: [feedback]
  - name: consumer
    kernel: FeedbackRegisterLateConsumer
    executor: host
    input_ports: [gate, feedback]
    output_ports: []
    back_edges: [feedback]
input_ports: [go, gate]
"#,
    )
    .unwrap()
}

struct ForeignProbe {
    graph: Arc<Graph>,
    node: usize,
    port: usize,
    edge: &'static str,
}

unsafe extern "C" fn drop_feedback_foreign(ptr: *mut c_void) {
    FOREIGN_DROPS.fetch_add(1, Ordering::SeqCst);
    let probe = unsafe { Box::from_raw(ptr as *mut ForeignProbe) };
    let queue_empty = probe
        .graph
        .input_queue_stats(probe.node, probe.port)
        .map(|stats| stats.queued_packets == 0)
        .unwrap_or(false);
    let drop_count = probe.graph.dropped_count(probe.edge).unwrap_or(0) as usize;
    FOREIGN_REENTERED.store(true, Ordering::SeqCst);
    FOREIGN_QUEUE_EMPTY.store(queue_empty, Ordering::SeqCst);
    FOREIGN_DROP_COUNT_SEEN.store(drop_count, Ordering::SeqCst);
}

fn foreign_packet(graph: &Arc<Graph>, node: usize, port: usize, edge: &'static str) -> Packet {
    unsafe {
        Packet::from_foreign(
            Box::into_raw(Box::new(ForeignProbe {
                graph: graph.clone(),
                node,
                port,
                edge,
            })) as *mut c_void,
            fnv1a_type_id(FOREIGN_TYPE),
            Some(drop_feedback_foreign),
        )
    }
}

fn reset_foreign_probe() {
    FOREIGN_DROPS.store(0, Ordering::SeqCst);
    FOREIGN_REENTERED.store(false, Ordering::SeqCst);
    FOREIGN_QUEUE_EMPTY.store(false, Ordering::SeqCst);
    FOREIGN_DROP_COUNT_SEEN.store(0, Ordering::SeqCst);
}

fn assert_foreign_released_once() {
    assert_eq!(FOREIGN_DROPS.load(Ordering::SeqCst), 1);
    assert!(
        FOREIGN_REENTERED.load(Ordering::SeqCst),
        "foreign release callback did not reenter graph inspection"
    );
    assert!(
        FOREIGN_QUEUE_EMPTY.load(Ordering::SeqCst),
        "foreign release callback observed a retained feedback packet"
    );
    assert_eq!(
        FOREIGN_DROP_COUNT_SEEN.load(Ordering::SeqCst),
        1,
        "foreign release callback observed a stale dropped counter"
    );
}

fn run_with_timeout<F, T>(label: &str, operation: F) -> T
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    let handle = thread::spawn(move || {
        let result = operation();
        let _ = sender.send(result);
    });
    match receiver.recv_timeout(TIMEOUT) {
        Ok(result) => {
            handle.join().expect("operation thread panicked");
            result
        }
        Err(error) => panic!("{label} did not finish within {TIMEOUT:?}: {error}"),
    }
}

fn wait_for_late_consumer_close(graph: &Graph) {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if LATE_CONSUMER_CLOSED.load(Ordering::SeqCst) {
            return;
        }
        if Instant::now() >= deadline {
            panic!("feedback consumer did not close while its producer remained open");
        }
        for _ in 0..32 {
            if !graph.pump_step() {
                break;
            }
        }
        thread::yield_now();
    }
}

unsafe extern "C" fn capture_log(_user: *mut c_void, _level: i32, msg: *const c_char) {
    let message = unsafe { CStr::from_ptr(msg) }
        .to_string_lossy()
        .into_owned();
    FEEDBACK_LOGS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push(message);
}

struct LogCallbackGuard;

impl LogCallbackGuard {
    fn install() -> Self {
        FEEDBACK_LOGS
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
        lmflow::ffi::lmflow_set_log_callback(Some(capture_log), std::ptr::null_mut());
        Self
    }
}

impl Drop for LogCallbackGuard {
    fn drop(&mut self) {
        lmflow::ffi::lmflow_set_log_callback(None, std::ptr::null_mut());
    }
}

#[test]
fn queued_feedback_is_released_on_close_and_reset_reuse_stays_correct() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    init();
    reset_foreign_probe();
    let graph = Arc::new(feedback_graph("FeedbackRegisterPass"));
    graph.start().unwrap();

    graph
        .input("in")
        .unwrap()
        .send(foreign_packet(&graph, 0, 1, "out").at(Timestamp(0)))
        .unwrap();
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();
    assert_eq!(graph.input_queue_stats(0, 1).unwrap().queued_packets, 1);
    assert_eq!(FOREIGN_DROPS.load(Ordering::SeqCst), 0);

    let closing = Arc::clone(&graph);
    run_with_timeout("feedback consumer close", move || {
        closing.close_all_inputs();
        closing.wait_done_timeout(TIMEOUT).unwrap();
    });
    assert_foreign_released_once();
    assert_eq!(graph.input_queue_stats(0, 1).unwrap().queued_packets, 0);
    assert_eq!(graph.total_queued(), 0);
    assert_eq!(graph.total_queued_bytes(), 0);
    assert_eq!(graph.dropped_count("out"), Some(1));

    graph.reset().unwrap();
    assert_eq!(graph.dropped_count("out"), Some(0));
    graph.start().unwrap();
    reset_foreign_probe();
    graph
        .input("in")
        .unwrap()
        .send(foreign_packet(&graph, 0, 1, "out").at(Timestamp(0)))
        .unwrap();
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();
    assert_eq!(graph.input_queue_stats(0, 1).unwrap().queued_packets, 1);

    let closing = Arc::clone(&graph);
    run_with_timeout("feedback consumer close after reset", move || {
        closing.close_all_inputs();
        closing.wait_done_timeout(TIMEOUT).unwrap();
    });
    assert_foreign_released_once();
    assert_eq!(graph.input_queue_stats(0, 1).unwrap().queued_packets, 0);
    assert_eq!(graph.total_queued(), 0);
    assert_eq!(graph.total_queued_bytes(), 0);
    assert_eq!(graph.dropped_count("out"), Some(1));
}

#[test]
fn late_feedback_is_released_after_its_consumer_closes() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    init();
    reset_foreign_probe();
    LATE_CONSUMER_CLOSED.store(false, Ordering::SeqCst);
    let graph = Arc::new(late_feedback_graph());
    graph.start().unwrap();

    graph
        .input("gate")
        .unwrap()
        .send(Packet::from_i64(0).at(Timestamp(0)))
        .unwrap();
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();
    graph.close_input("gate").unwrap();
    wait_for_late_consumer_close(&graph);

    let packet = foreign_packet(&graph, 1, 1, "feedback").at(Timestamp(1));
    let sending = Arc::clone(&graph);
    run_with_timeout("late feedback send", move || {
        sending.input("go").unwrap().send(packet).unwrap();
    });
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();
    assert_foreign_released_once();
    assert_eq!(graph.input_queue_stats(1, 1).unwrap().queued_packets, 0);
    assert_eq!(graph.total_queued(), 0);
    assert_eq!(graph.total_queued_bytes(), 0);
    assert_eq!(graph.dropped_count("feedback"), Some(1));

    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}

#[test]
fn feedback_eviction_diagnostic_names_the_register_policy() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    init();
    let graph = feedback_graph("FeedbackRegisterBurst");
    let _log_guard = LogCallbackGuard::install();
    graph.start().unwrap();

    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(0).at(Timestamp(0)))
        .unwrap();
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();

    assert_eq!(graph.dropped_count("out"), Some(1));
    let messages = FEEDBACK_LOGS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let feedback_message = messages
        .iter()
        .find(|message| {
            message.contains("edge `out`") && message.contains("dropped 1 packets total")
        })
        .unwrap_or_else(|| panic!("missing feedback drop diagnostic: {messages:?}"));
    assert!(
        feedback_message.contains("feedback-register eviction"),
        "{feedback_message}"
    );
    assert!(
        !feedback_message.contains("fixed_size"),
        "feedback drop was misattributed to fixed_size: {feedback_message}"
    );
    drop(messages);

    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}
