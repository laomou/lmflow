mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use lmflow::{Graph, Kernel, KernelContract, KernelCtx, Packet, Timestamp};

const WAIT: Duration = Duration::from_secs(5);

macro_rules! shutdown_signal_kernel {
    ($ty:ident, $flag:ident) => {
        #[derive(Default)]
        struct $ty;

        static $flag: AtomicBool = AtomicBool::new(false);

        impl Kernel for $ty {
            fn get_contract(contract: &mut KernelContract) {
                contract.input_any(0);
                contract.output_any(0);
            }

            fn process(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
                context.forward(0, 0)
            }

            fn shutdown(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
                $flag.store(true, Ordering::Release);
                Ok(())
            }
        }
    };
}

shutdown_signal_kernel!(ObserverShutdownSignal, OBSERVER_SHUTDOWN);
shutdown_signal_kernel!(WakeupShutdownSignal, WAKEUP_SHUTDOWN);
shutdown_signal_kernel!(CrossThreadShutdownSignal, CROSS_THREAD_SHUTDOWN);

static KERNEL_CALLBACK_STATE: Mutex<Option<CallbackState>> = Mutex::new(None);
static KERNEL_CALLBACK_SHUTDOWN: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct KernelCallbackShutdownSignal;

impl Kernel for KernelCallbackShutdownSignal {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
        contract.output_any(0);
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        let state = KERNEL_CALLBACK_STATE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("kernel callback state not installed");
        let graph = state
            .graph
            .upgrade()
            .expect("graph disappeared in kernel callback");
        state.entered.store(true, Ordering::Release);
        wait_flag(&state.release, "kernel callback release");
        drop(graph);
        Ok(())
    }

    fn shutdown(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        KERNEL_CALLBACK_SHUTDOWN.store(true, Ordering::Release);
        Ok(())
    }
}

#[derive(Clone)]
struct CallbackState {
    graph: Weak<Graph>,
    entered: Arc<AtomicBool>,
    release: Arc<AtomicBool>,
}

fn callback_state(graph: &Arc<Graph>) -> (CallbackState, Arc<AtomicBool>, Arc<AtomicBool>) {
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    (
        CallbackState {
            graph: Arc::downgrade(graph),
            entered: entered.clone(),
            release: release.clone(),
        },
        entered,
        release,
    )
}

fn wait_flag(flag: &AtomicBool, what: &str) {
    let deadline = Instant::now() + WAIT;
    while !flag.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::yield_now();
    }
}

fn graph_with_kernel(kernel: &str) -> Graph {
    common::graph_from_yaml(&format!(
        r#"
nodes:
  - {{name: pass, kernel: {kernel}, input_ports: [in], output_ports: [out]}}
input_ports: [in]
output_ports: [out]
"#
    ))
    .unwrap()
}

#[test]
fn rust_owner_drop_from_observer_defers_teardown_until_callback_returns() {
    lmflow::register_kernel::<ObserverShutdownSignal>("ObserverShutdownSignal").unwrap();
    OBSERVER_SHUTDOWN.store(false, Ordering::Release);

    let graph = Arc::new(graph_with_kernel("ObserverShutdownSignal"));
    let (state, entered, release) = callback_state(&graph);
    graph
        .observe("out", move |_packet| {
            let graph = state
                .graph
                .upgrade()
                .expect("graph disappeared in observer");
            state.entered.store(true, Ordering::Release);
            wait_flag(&state.release, "observer release");
            drop(graph);
        })
        .unwrap();

    let input = graph.input("in").unwrap();
    graph.start().unwrap();
    input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
    wait_flag(&entered, "observer callback entry");

    // The callback owns the last Graph Arc after this returns. Its final drop enters
    // GraphOwner::drop on the callback thread and must not wait for itself.
    drop(graph);
    release.store(true, Ordering::Release);

    wait_flag(
        &OBSERVER_SHUTDOWN,
        "deferred observer-triggered graph shutdown",
    );
    drop(input);
}

#[test]
fn rust_owner_drop_from_wakeup_defers_teardown_until_callback_returns() {
    lmflow::register_kernel::<WakeupShutdownSignal>("WakeupShutdownSignal").unwrap();
    WAKEUP_SHUTDOWN.store(false, Ordering::Release);

    let graph = Arc::new(graph_with_kernel("WakeupShutdownSignal"));
    let (state, entered, release) = callback_state(&graph);
    graph.set_wakeup_callback(move || {
        let graph = state.graph.upgrade().expect("graph disappeared in wakeup");
        state.entered.store(true, Ordering::Release);
        wait_flag(&state.release, "wakeup release");
        drop(graph);
    });
    graph.start().unwrap();

    // Closing an input wakes synchronously on this thread. Input retains GraphInner,
    // not Graph, so the callback's upgraded Arc becomes the final Graph owner.
    let input = graph.input("in").unwrap();
    let closer = thread::spawn(move || input.close());
    wait_flag(&entered, "wakeup callback entry");

    drop(graph);
    release.store(true, Ordering::Release);

    wait_flag(&WAKEUP_SHUTDOWN, "deferred wakeup-triggered graph shutdown");
    closer.join().expect("input closer panicked");
}

#[test]
fn rust_owner_drop_from_kernel_callback_defers_teardown_until_callback_returns() {
    lmflow::register_kernel::<KernelCallbackShutdownSignal>("RustOwnerDropKernelCallback").unwrap();
    KERNEL_CALLBACK_SHUTDOWN.store(false, Ordering::Release);

    let graph = Arc::new(graph_with_kernel("RustOwnerDropKernelCallback"));
    let (state, entered, release) = callback_state(&graph);
    *KERNEL_CALLBACK_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(state);
    let input = graph.input("in").expect("input");
    graph.start().expect("start");
    input
        .send(Packet::from_i64(1).at(Timestamp(0)))
        .expect("send");
    wait_flag(&entered, "kernel callback entry");
    drop(graph);
    release.store(true, Ordering::Release);
    wait_flag(
        &KERNEL_CALLBACK_SHUTDOWN,
        "kernel callback deferred graph shutdown",
    );
    drop(input);
}

#[test]
fn rust_owner_drop_from_other_thread_still_waits_for_active_observer() {
    lmflow::register_kernel::<CrossThreadShutdownSignal>("CrossThreadShutdownSignal").unwrap();
    CROSS_THREAD_SHUTDOWN.store(false, Ordering::Release);

    let graph = Arc::new(graph_with_kernel("CrossThreadShutdownSignal"));
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let observer_entered = entered.clone();
    let observer_release = release.clone();
    graph
        .observe("out", move |_packet| {
            observer_entered.store(true, Ordering::Release);
            wait_flag(&observer_release, "cross-thread observer release");
        })
        .unwrap();

    let input = graph.input("in").unwrap();
    graph.start().unwrap();
    input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
    wait_flag(&entered, "cross-thread observer callback entry");

    let (started_tx, started_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let teardown = thread::spawn(move || {
        started_tx.send(()).unwrap();
        drop(graph);
        done_tx.send(()).unwrap();
    });
    started_rx.recv_timeout(WAIT).unwrap();
    assert!(
        matches!(
            done_rx.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "owner drop returned while an observer callback was still active"
    );

    release.store(true, Ordering::Release);
    done_rx
        .recv_timeout(WAIT)
        .expect("owner drop did not finish after the observer returned");
    teardown.join().expect("graph teardown thread panicked");
    wait_flag(&CROSS_THREAD_SHUTDOWN, "cross-thread graph shutdown");
    drop(input);
}
