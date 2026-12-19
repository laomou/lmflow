//! Deterministic Run Admission regressions (#415/#417).

use super::*;
use crate::{register_kernel, Graph, Kernel, KernelContract, KernelCtx, Packet, Timestamp};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Once, OnceLock,
};
use std::time::{Duration, Instant};

#[derive(Default)]
struct AdmissionPass;

impl Kernel for AdmissionPass {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> crate::Result<()> {
        context.forward(0, 0)
    }
}

fn graph() -> Arc<Graph> {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| register_kernel::<AdmissionPass>("AdmissionPass").unwrap());
    graph_named("AdmissionPass")
}

fn graph_named(kernel: &str) -> Arc<Graph> {
    let yaml = format!(
        concat!(
            "executors: [{{name: worker, type: ThreadPoolExecutor, num_threads: 1}}]\n",
            "max_queue_size: 1\n",
            "max_queued_packets: 1\n",
            "nodes: [{{kernel: {kernel}, executor: worker, input_ports: [in], output_ports: [out]}}]\n",
            "input_ports: [in]\n",
            "output_ports: [in, out]",
        ),
        kernel = kernel
    );
    Arc::new(Graph::from_yaml(&yaml).unwrap())
}

fn wait_until(mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !ready() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for deterministic state"
        );
        std::thread::yield_now();
    }
}

fn activity_waiters(graph: &Arc<Graph>) -> usize {
    graph.inner.activity.0.lock().unwrap().waiters
}

#[test]
fn dropping_the_owner_closes_admission_for_retained_pollers() {
    let graph = graph();
    let poller = Arc::new(graph.add_poller("out").unwrap());
    drop(graph);
    // GraphInner is still alive through the poller, but the owner has permanently
    // closed host admission. A blocking read must return instead of waiting forever.
    assert!(poller.next().is_none());
    assert!(poller.try_next().is_none());
}

#[test]
fn reset_drains_admitted_leases_before_advancing() {
    let graph = graph();
    graph.start().unwrap();
    graph.cancel();
    assert!(matches!(graph.wait_done(), Err(Error::Cancelled)));

    // Model an old host operation that has been admitted but has not yet
    // touched per-run state. Reset must not clear counters or advance until
    // this owner leaves, even though no callback or worker is active.
    let lease = graph.inner.admission().unwrap();
    let reset_graph = graph.clone();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let resetter = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        let result = reset_graph.reset();
        done_tx.send(result).unwrap();
    });
    started_rx.recv().unwrap();
    wait_until(|| graph.inner.admission_closed());
    assert!(done_rx.recv_timeout(Duration::from_millis(20)).is_err());
    assert_eq!(activity_waiters(&graph), 0);
    drop(lease);
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();
    resetter.join().unwrap();
    assert_eq!(graph.state(), crate::graph::State::Initialized);
}

struct CallbackGate {
    released: bool,
}

static CALLBACK_ENTERED: AtomicBool = AtomicBool::new(false);

static CALLBACK_GATE: OnceLock<Arc<(std::sync::Mutex<CallbackGate>, std::sync::Condvar)>> =
    OnceLock::new();

fn callback_gate() -> &'static Arc<(std::sync::Mutex<CallbackGate>, std::sync::Condvar)> {
    CALLBACK_GATE.get_or_init(|| {
        Arc::new((
            std::sync::Mutex::new(CallbackGate { released: false }),
            std::sync::Condvar::new(),
        ))
    })
}

#[derive(Default)]
struct GatedPass;

impl Kernel for GatedPass {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> crate::Result<()> {
        let (lock, changed) = &**callback_gate();
        CALLBACK_ENTERED.store(true, Ordering::Release);
        changed.notify_all();
        let mut gate = lock.lock().unwrap();
        while !gate.released {
            gate = changed.wait(gate).unwrap();
        }
        drop(gate);
        context.forward(0, 0)
    }
}

#[test]
fn blocked_send_and_timed_out_wait_cannot_cross_reset() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| register_kernel::<GatedPass>("GatedPass").unwrap());
    let graph = graph_named("GatedPass");
    let output = Arc::new(graph.add_poller("out").unwrap());
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(0).at(Timestamp(0)))
        .unwrap();
    wait_until(|| CALLBACK_ENTERED.load(Ordering::Acquire));

    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(1)))
        .unwrap();
    wait_until(|| input_stats(&graph).total_queued_packets == 1);
    let input = graph.input("in").unwrap();
    let sender = std::thread::spawn(move || input.send(Packet::from_i64(2).at(Timestamp(2))));
    wait_until(|| input_stats(&graph).blocked);
    graph.close_all_inputs();
    let sender_result = sender.join().unwrap();
    assert!(
        matches!(sender_result, Err(Error::Closed | Error::Cancelled)),
        "{sender_result:?}"
    );

    // All inputs are closed, but the gated callback prevents completion. The
    // timed-out host wait must release its waiter before a later reset.
    let result = graph.wait_done_timeout(Duration::from_millis(2));
    assert!(matches!(result, Err(Error::Timeout)), "{result:?}");
    assert_eq!(activity_waiters(&graph), 0);

    {
        let (lock, changed) = &**callback_gate();
        lock.lock().unwrap().released = true;
        changed.notify_all();
    }
    graph.wait_done().unwrap();
    graph.reset().unwrap();
    assert_eq!(activity_waiters(&graph), 0);

    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(3).at(Timestamp(3)))
        .unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();
    let mut values = Vec::new();
    while let Some(packet) = output.next() {
        if let Some(value) = packet.as_i64() {
            values.push(value);
        }
    }
    assert_eq!(values, vec![3], "stale Run-N packet crossed reset");
}

fn input_stats(graph: &Graph) -> crate::WatermarkBackpressureStatsSnapshot {
    graph.input("in").unwrap().backpressure_stats()
}

#[test]
fn blocked_poller_wakes_on_reset_and_cannot_consume_run_n_plus_one() {
    let graph = graph();
    let output = Arc::new(graph.add_poller("out").unwrap());
    graph.start().unwrap();

    let poller = output.clone();
    let reader = std::thread::spawn(move || poller.next_result());
    wait_until(|| activity_waiters(&graph) != 0);
    assert_eq!(activity_waiters(&graph), 1, "reader must own a live waiter");

    graph.cancel();
    assert!(matches!(graph.wait_done(), Err(Error::Cancelled)));
    let reset_graph = graph.clone();
    let resetter = std::thread::spawn(move || reset_graph.reset());
    assert!(matches!(
        reader.join().unwrap(),
        Err(Error::Closed | Error::Cancelled)
    ));
    resetter.join().unwrap().unwrap();
    assert_eq!(
        activity_waiters(&graph),
        0,
        "reset must not zero a live waiter"
    );

    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(7).at(Timestamp(7)))
        .unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();
    assert_eq!(output.next().and_then(|packet| packet.as_i64()), Some(7));
}
