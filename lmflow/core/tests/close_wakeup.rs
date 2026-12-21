mod common;

use lmflow::{Graph, OutputEvent, State};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Condvar, Mutex,
};
use std::time::{Duration, Instant};

struct WakeupSignal {
    count: Mutex<usize>,
    changed: Condvar,
}

impl WakeupSignal {
    fn new() -> Self {
        Self {
            count: Mutex::new(0),
            changed: Condvar::new(),
        }
    }

    fn count(&self) -> usize {
        *self.count.lock().unwrap()
    }

    fn notify(&self) {
        let mut count = self.count.lock().unwrap();
        *count += 1;
        self.changed.notify_all();
    }

    fn wait_after(&self, seen: usize, deadline: Instant) -> usize {
        let mut count = self.count.lock().unwrap();
        while *count == seen {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for wakeup callback after count {seen}"
            );
            let (next, _) = self.changed.wait_timeout(count, remaining).unwrap();
            count = next;
        }
        *count
    }
}

fn pump_until_woken(
    graph: &Graph,
    signal: &WakeupSignal,
    timeout: Duration,
    mut condition: impl FnMut() -> bool,
) {
    let deadline = Instant::now() + timeout;
    loop {
        let seen = signal.count();
        while graph.pump_step() {}
        if condition() {
            return;
        }
        let _ = signal.wait_after(seen, deadline);
    }
}

#[test]
fn closing_idle_inputs_wakes_host_for_each_output() {
    common::register_test_kernels();
    let graph = Graph::from_yaml(
        "\
nodes:
  - {kernel: PassThrough, input_ports: [left], output_ports: [left_out]}
  - {kernel: PassThrough, input_ports: [right], output_ports: [right_out]}
input_ports: [left, right]
output_ports: [left_out, right_out]",
    )
    .unwrap();
    let left = graph.add_poller_with_timestamp_bounds("left_out").unwrap();
    let right = graph.add_poller_with_timestamp_bounds("right_out").unwrap();
    let signal = Arc::new(WakeupSignal::new());
    let callback_signal = signal.clone();
    graph.set_wakeup_callback(move || {
        callback_signal.notify();
    });
    graph.start().unwrap();
    while graph.pump_step() {}

    // On the default ThreadPoolExecutor, closing an idle input wakes the host
    // immediately and also advances EndRun asynchronously on a worker thread.
    // An event-loop host driven purely by the wakeup callback + pump_step must
    // observe Done for each closed branch and eventually State::Terminated.
    let before = signal.count();
    graph.close_input("left").unwrap();
    assert!(signal.count() > before, "idle close must wake the host");
    let mut left_done = false;
    pump_until_woken(&graph, &signal, Duration::from_secs(2), || {
        if matches!(left.try_next_event(), Some(OutputEvent::Done)) {
            left_done = true;
        }
        left_done
    });
    assert_eq!(graph.state(), State::Running);

    graph.input("right").unwrap().close();
    let mut right_done = false;
    pump_until_woken(&graph, &signal, Duration::from_secs(2), || {
        if matches!(right.try_next_event(), Some(OutputEvent::Done)) {
            right_done = true;
        }
        right_done && graph.state() == State::Terminated
    });
    assert_eq!(graph.state(), State::Terminated);
}

#[test]
fn closing_idle_input_handle_wakes_host() {
    common::register_test_kernels();
    let graph = Graph::from_yaml(
        "\
nodes:
  - {kernel: PassThrough, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]",
    )
    .unwrap();
    let out = graph.add_poller_with_timestamp_bounds("out").unwrap();
    let signal = Arc::new(WakeupSignal::new());
    let callback_signal = signal.clone();
    graph.set_wakeup_callback(move || {
        callback_signal.notify();
    });
    graph.start().unwrap();
    while graph.pump_step() {}

    let before = signal.count();
    graph.input("in").unwrap().close();
    assert!(
        signal.count() > before,
        "input-handle close must wake the host"
    );
    let mut done = false;
    pump_until_woken(&graph, &signal, Duration::from_secs(2), || {
        if matches!(out.try_next_event(), Some(OutputEvent::Done)) {
            done = true;
        }
        done && graph.state() == State::Terminated
    });
    assert_eq!(graph.state(), State::Terminated);
}

#[test]
fn closing_idle_delegated_inputs_completes_in_single_pump_drain() {
    common::register_test_kernels();
    let graph = Graph::from_yaml(
        "\
executors: [{name: host, type: DelegatingExecutor}]
nodes:
  - {kernel: PassThrough, executor: host, input_ports: [left], output_ports: [left_out]}
  - {kernel: PassThrough, executor: host, input_ports: [right], output_ports: [right_out]}
input_ports: [left, right]
output_ports: [left_out, right_out]",
    )
    .unwrap();
    let left = graph.add_poller_with_timestamp_bounds("left_out").unwrap();
    let right = graph.add_poller_with_timestamp_bounds("right_out").unwrap();
    let wakeups = Arc::new(AtomicUsize::new(0));
    let callback_wakeups = wakeups.clone();
    graph.set_wakeup_callback(move || {
        callback_wakeups.fetch_add(1, Ordering::SeqCst);
    });
    graph.start().unwrap();
    while graph.pump_step() {}

    let before = wakeups.load(Ordering::SeqCst);
    graph.close_input("left").unwrap();
    assert!(
        wakeups.load(Ordering::SeqCst) > before,
        "idle delegated close must wake the host"
    );
    while graph.pump_step() {}
    assert!(matches!(left.try_next_event(), Some(OutputEvent::Done)));
    assert_eq!(graph.state(), State::Running);

    let before = wakeups.load(Ordering::SeqCst);
    graph.input("right").unwrap().close();
    assert!(
        wakeups.load(Ordering::SeqCst) > before,
        "delegated input-handle close must wake the host"
    );
    while graph.pump_step() {}
    assert!(matches!(right.try_next_event(), Some(OutputEvent::Done)));
    assert_eq!(graph.state(), State::Terminated);
}
