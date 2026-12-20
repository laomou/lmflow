use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, Once};
use std::time::Duration;

use super::{EdgeId, GraphInner, IngressGuard, State};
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

    fn begin_run(&mut self, _c: &mut KernelCtx) -> crate::Result<()> {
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
    fn initialize(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        Err(c.fail("initialization failed"))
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
        g.inner
            .executors
            .iter()
            .all(|executor| executor.worker_count() == 0),
        "all thread pools must have been stopped and joined"
    );
}

fn start_failing_spawn_at(g: &Graph, fail_at: usize) -> crate::Result<()> {
    let mut attempts = 0usize;
    g.inner.start_with_spawner(move |name, entry| {
        attempts += 1;
        if attempts == fail_at {
            return Err(std::io::Error::other("injected spawn failure"));
        }
        std::thread::Builder::new().name(name).spawn(entry)
    })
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

    let error = start_failing_spawn_at(&g, 1).unwrap_err().to_string();
    assert!(error.contains("failed to start executor cpu"), "{error}");
    assert!(error.contains("injected spawn failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);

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

    let error = start_failing_spawn_at(&g, 2).unwrap_err().to_string();
    assert!(error.contains("failed to start executor cpu"), "{error}");
    assert!(error.contains("injected spawn failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);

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

    let error = start_failing_spawn_at(&g, 3).unwrap_err().to_string();
    assert!(error.contains("failed to start executor second"), "{error}");
    assert!(error.contains("injected spawn failure"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(OPEN_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);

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
    assert!(error.contains("initialization failed"), "{error}");
    assert_eq!(g.state(), State::Initialized);
    assert_eq!(PROCESS_CALLS.load(Ordering::SeqCst), 0);
    assert_no_workers(&g);
    assert_eq!(g.start().unwrap_err().to_string(), error);
    assert_no_workers(&g);
}

#[derive(Default)]
struct OpenInputFailingKernel;

impl Kernel for OpenInputFailingKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, crate::packet::type_id::I64);
        c.output_type(0, crate::packet::type_id::I64);
    }

    fn process(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        Err(c.fail("boom with open graph input"))
    }
}

#[test]
fn wait_done_returns_kernel_error_when_graph_inputs_remain_open() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<OpenInputFailingKernel>("OpenInputFailingKernel").unwrap();
    });

    for executor in ["ThreadPoolExecutor", "DelegatingExecutor"] {
        let yaml = format!(
            "executors:\n  - {{name: ex, type: {executor}}}\nnodes:\n  - {{name: fail, kernel: OpenInputFailingKernel, executor: ex, input_ports: [in], output_ports: [out]}}\ninput_ports: [in]\noutput_ports: [out]\n"
        );
        let g = Graph::from_yaml(&yaml).unwrap();
        g.start().unwrap();
        let input = g.input("in").unwrap();
        input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
        // Deliberately leave graph input port open; wait_done must report the kernel error
        // rather than Error::State("...graph input ports [in] still open...").
        let error = g
            .wait_done_timeout(Duration::from_secs(2))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("boom with open graph input"),
            "executor={executor}: expected kernel error, got `{error}`"
        );
    }
}

static CANCEL_START_OPEN_DROPPED: AtomicUsize = AtomicUsize::new(0);
static CANCEL_START_CLOSE_CALLED: AtomicUsize = AtomicUsize::new(0);
static CANCEL_START_GATE: Mutex<(bool, bool)> = Mutex::new((false, false));
static CANCEL_START_CV: std::sync::Condvar = std::sync::Condvar::new();

unsafe extern "C" fn drop_tracked_open_packet(ptr: *mut std::ffi::c_void) {
    CANCEL_START_OPEN_DROPPED.fetch_add(1, Ordering::SeqCst);
    drop(Box::from_raw(ptr as *mut i32));
}

#[derive(Default)]
struct OpenEmitterKernel;

impl Kernel for OpenEmitterKernel {
    fn begin_run(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        let ptr = Box::into_raw(Box::new(99i32)) as *mut std::ffi::c_void;
        let pkt = unsafe { Packet::from_foreign(ptr, 0, Some(drop_tracked_open_packet)) }
            .at(Timestamp(0));
        c.emit(0, pkt)?;
        Ok(())
    }

    fn process(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        c.forward(0, 0)
    }

    fn end_run(
        &mut self,
        _c: &mut KernelCtx,
        _termination: crate::RunTermination,
    ) -> crate::Result<()> {
        CANCEL_START_CLOSE_CALLED.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[derive(Default)]
struct BlockingSecondOpenKernel;

impl Kernel for BlockingSecondOpenKernel {
    fn begin_run(&mut self, _c: &mut KernelCtx) -> crate::Result<()> {
        let mut gate = CANCEL_START_GATE.lock().unwrap();
        gate.0 = true;
        CANCEL_START_CV.notify_all();
        while !gate.1 {
            gate = CANCEL_START_CV.wait(gate).unwrap();
        }
        Ok(())
    }

    fn process(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
        c.forward(0, 0)
    }
}

#[test]
fn cancelled_start_ends_attempted_runs_and_discards_staging() {
    let _guard = TEST_LOCK.lock().unwrap();
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<OpenEmitterKernel>("OpenEmitterKernel").unwrap();
        register_kernel::<BlockingSecondOpenKernel>("BlockingSecondOpenKernel").unwrap();
    });
    CANCEL_START_OPEN_DROPPED.store(0, Ordering::SeqCst);
    CANCEL_START_CLOSE_CALLED.store(0, Ordering::SeqCst);
    *CANCEL_START_GATE.lock().unwrap() = (false, false);

    let g = std::sync::Arc::new(
        Graph::from_yaml(
            r#"executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 1}
nodes:
  - {name: a, kernel: OpenEmitterKernel, executor: cpu, input_ports: [in], output_ports: [mid]}
  - {name: b, kernel: BlockingSecondOpenKernel, executor: cpu, input_ports: [mid], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
        )
        .unwrap(),
    );

    let starter = {
        let g = g.clone();
        std::thread::spawn(move || g.start())
    };
    {
        let gate = CANCEL_START_GATE.lock().unwrap();
        let (mut gate, _) = CANCEL_START_CV
            .wait_timeout_while(gate, Duration::from_secs(2), |state| !state.0)
            .unwrap();
        assert!(gate.0, "second node Open did not start");
        g.cancel();
        gate.1 = true;
        CANCEL_START_CV.notify_all();
    }

    let err = starter.join().unwrap().unwrap_err();
    assert!(matches!(err, crate::Error::Cancelled), "got {err:?}");
    assert_eq!(g.state(), State::Initialized);
    assert_no_workers(&g);
    assert_eq!(
        CANCEL_START_OPEN_DROPPED.load(Ordering::SeqCst),
        1,
        "staged Open packet must be released immediately on cancelled start"
    );
    assert_eq!(
        CANCEL_START_CLOSE_CALLED.load(Ordering::SeqCst),
        1,
        "cancelled start must end the attempted run exactly once"
    );
    assert!(matches!(
        g.termination(),
        Some(crate::RunTermination::Cancelled)
    ));
    drop(g);
    assert_eq!(
        CANCEL_START_CLOSE_CALLED.load(Ordering::SeqCst),
        1,
        "graph drop must not repeat EndRun"
    );
}

fn input_edge(g: &Graph, name: &str) -> EdgeId {
    g.inner
        .graph_inputs
        .iter()
        .copied()
        .find(|&edge| g.inner.edges[edge].name == name)
        .unwrap()
}

fn finish_owned_ingress(inner: &GraphInner, edge: EdgeId, mut guard: IngressGuard<'_>) {
    if guard.release_unless_closing() {
        inner.close_edge_committed(edge);
    }
    drop(guard);
    inner.drain_deferred_input_closes();
}

fn two_input_graph() -> Graph {
    graph(
        r#"executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 2}
nodes: []
input_ports: [a, b]
output_ports: []
"#,
    )
}

#[test]
fn callback_close_of_another_busy_input_is_completed_after_its_owner_releases() {
    let _guard = TEST_LOCK.lock().unwrap();

    for close_all in [false, true] {
        let g = two_input_graph();
        let a = input_edge(&g, "a");
        let b = input_edge(&g, "b");
        let owner_a = g.inner.edges[a].enter_ingress(false).unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let worker = {
            let inner = Arc::clone(&g.inner);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let owner_b = inner.edges[b].enter_ingress(false).unwrap();
                barrier.wait();
                inner.close_edge(a);
                if close_all {
                    inner.close_edge(b);
                }
                assert!(
                    !inner.edges[a].is_closed(),
                    "close must remain deferred while another sender owns input a"
                );
                assert!(inner.deferred_input_closes.lock().unwrap().contains(&a));
                barrier.wait();
                finish_owned_ingress(&inner, b, owner_b);
            })
        };

        barrier.wait();
        barrier.wait();
        worker.join().unwrap();
        finish_owned_ingress(&g.inner, a, owner_a);

        assert!(
            g.inner.edges[a].is_closed(),
            "input a must eventually close"
        );
        assert_eq!(g.inner.edges[b].is_closed(), close_all);
        assert!(g.inner.deferred_input_closes.lock().unwrap().is_empty());
    }
}

#[test]
fn closing_an_input_clears_a_stale_deferred_record() {
    let _guard = TEST_LOCK.lock().unwrap();
    let g = two_input_graph();
    let a = input_edge(&g, "a");
    g.inner.deferred_input_closes.lock().unwrap().insert(a);

    g.inner.close_edge(a);

    assert!(g.inner.edges[a].is_closed());
    assert!(g.inner.deferred_input_closes.lock().unwrap().is_empty());
}

#[test]
fn simultaneous_callback_closes_leave_no_input_stranded() {
    let _guard = TEST_LOCK.lock().unwrap();
    let g = two_input_graph();
    let a = input_edge(&g, "a");
    let b = input_edge(&g, "b");
    let barrier = Arc::new(Barrier::new(3));
    let workers: Vec<_> = [a, b]
        .into_iter()
        .map(|owned| {
            let inner = Arc::clone(&g.inner);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let owner = inner.edges[owned].enter_ingress(false).unwrap();
                barrier.wait();
                inner.close_edge(a);
                inner.close_edge(b);
                barrier.wait();
                finish_owned_ingress(&inner, owned, owner);
            })
        })
        .collect();

    barrier.wait();
    barrier.wait();
    for worker in workers {
        worker.join().unwrap();
    }

    assert!(g.inner.edges[a].is_closed());
    assert!(g.inner.edges[b].is_closed());
    assert!(g.inner.deferred_input_closes.lock().unwrap().is_empty());
}
