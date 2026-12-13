use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, Once};
use std::time::Duration;

use super::State;
use crate::executor::{fail_spawn_at_for_test, reset_spawn_failure_for_test};
use crate::kernel_api::{register_kernel, Kernel, KernelContract, KernelCtx};
use crate::{Graph, Packet, Timestamp};

static TEST_LOCK: Mutex<()> = Mutex::new(());
static OPEN_CALLS: AtomicUsize = AtomicUsize::new(0);
static PROCESS_CALLS: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct Issue314Source;

impl Kernel for Issue314Source {
    fn get_contract(c: &mut KernelContract) {
        c.output_type(0, crate::packet::type_id::I64);
    }

    fn open(&mut self, _c: &mut KernelCtx) -> crate::Result<()> {
        OPEN_CALLS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn process(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        PROCESS_CALLS.fetch_add(1, Ordering::SeqCst);
        c.emit(0, Packet::from_i64(42).at(Timestamp(0)))?;
        c.source_done();
        Ok(())
    }
}

#[derive(Default)]
struct Issue314FailingSource;

impl Kernel for Issue314FailingSource {
    fn open(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        Err(c.fail("issue314 open failure"))
    }

    fn process(&mut self, _c: &mut KernelCtx) -> crate::Result<()> {
        unreachable!("a source that fails Open must never run")
    }
}

fn graph(yaml: &str) -> Graph {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<Issue314Source>("Issue314Source").unwrap();
        register_kernel::<Issue314FailingSource>("Issue314FailingSource").unwrap();
    });
    Graph::from_yaml(yaml).unwrap()
}

fn reset_counters() {
    OPEN_CALLS.store(0, Ordering::SeqCst);
    PROCESS_CALLS.store(0, Ordering::SeqCst);
}

fn assert_no_workers(g: &Graph) {
    assert!(
        g.inner()
            .executors
            .iter()
            .all(|executor| executor.worker_count() == 0),
        "all thread pools must have been stopped and joined"
    );
}

fn assert_source_output(poller: &crate::Poller) {
    assert_eq!(poller.try_next().unwrap().as_i64(), Some(42));
    assert!(poller.try_next().is_none());
}

fn single_pool_yaml() -> &'static str {
    r#"executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 2}
nodes:
  - {name: source, kernel: Issue314Source, executor: cpu, input_ports: [], output_ports: [out]}
input_ports: []
output_ports: [out]
"#
}

#[test]
fn first_worker_spawn_failure_rolls_back_and_allows_retry() {
    let _guard = TEST_LOCK.lock().unwrap();
    reset_counters();
    let g = graph(single_pool_yaml());
    let out = g.add_poller("out").unwrap();

    fail_spawn_at_for_test(1);
    let error = g.start().unwrap_err().to_string();
    assert!(error.contains("failed to start executor cpu"), "{error}");
    assert!(error.contains("injected spawn failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);

    reset_spawn_failure_for_test();
    g.start().unwrap();
    g.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_source_output(&out);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn later_worker_spawn_failure_joins_partial_pool_and_allows_retry() {
    let _guard = TEST_LOCK.lock().unwrap();
    reset_counters();
    let g = graph(single_pool_yaml());
    let out = g.add_poller("out").unwrap();

    fail_spawn_at_for_test(2);
    let error = g.start().unwrap_err().to_string();
    assert!(error.contains("failed to start executor cpu"), "{error}");
    assert!(error.contains("injected spawn failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);

    reset_spawn_failure_for_test();
    g.start().unwrap();
    g.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_source_output(&out);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn later_executor_spawn_failure_rolls_back_earlier_pool_and_allows_retry() {
    let _guard = TEST_LOCK.lock().unwrap();
    reset_counters();
    let g = graph(
        r#"executors:
  - {name: first, type: ThreadPoolExecutor, num_threads: 2}
  - {name: second, type: ThreadPoolExecutor, num_threads: 2}
nodes:
  - {name: source_a, kernel: Issue314Source, executor: first, input_ports: [], output_ports: [out_a]}
  - {name: source_b, kernel: Issue314Source, executor: second, input_ports: [], output_ports: [out_b]}
input_ports: []
output_ports: [out_a, out_b]
"#,
    );
    let out_a = g.add_poller("out_a").unwrap();
    let out_b = g.add_poller("out_b").unwrap();

    fail_spawn_at_for_test(3);
    let error = g.start().unwrap_err().to_string();
    assert!(error.contains("failed to start executor second"), "{error}");
    assert!(error.contains("injected spawn failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);

    reset_spawn_failure_for_test();
    g.start().unwrap();
    g.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_source_output(&out_a);
    assert_source_output(&out_b);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn open_failure_rolls_back_started_workers() {
    let _guard = TEST_LOCK.lock().unwrap();
    reset_counters();
    let g = graph(
        r#"executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 2}
nodes:
  - {name: source, kernel: Issue314FailingSource, executor: cpu, input_ports: [], output_ports: [out]}
input_ports: []
output_ports: [out]
"#,
    );

    let error = g.start().unwrap_err().to_string();
    assert!(error.contains("issue314 open failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);
    assert_eq!(g.start().unwrap_err().to_string(), error);
    assert_no_workers(&g);
}
