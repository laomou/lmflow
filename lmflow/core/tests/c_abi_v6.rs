//! Native C conformance for the explicit v6 lifecycle. The fixture is compiled
//! as C and calls only the public headers; it never reconstructs a Rust vtable.

use lmflow::ffi::{
    lmflow_ctx_set_error, lmflow_ctx_source_done, lmflow_ctx_source_yield,
    lmflow_kernel_abi_version, lmflow_register_kernel, LMFlowContext, LMFlowKernelRegistration,
    LMFlowKernelVTable,
};
use lmflow::{
    register_kernel, Error, Graph, Kernel, KernelCtx, KernelRunner, Packet, State, Timestamp,
};
use lmflow_c_abi_fixture as fixture;
use std::ffi::{c_void, CStr, CString};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Mutex,
};
use std::time::{Duration, Instant};

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn native_c_layout_matches_rust_v6_abi() {
    assert_eq!(lmflow::ffi::ABI_VERSION, 6);
    assert_eq!(lmflow_kernel_abi_version(), 6);
    assert_eq!(
        unsafe { fixture::table_size() } as usize,
        std::mem::size_of::<lmflow::ffi::LMFlowKernelVTable>(),
    );
    assert_eq!(
        unsafe { fixture::registration_size() } as usize,
        std::mem::size_of_val(&LMFlowKernelRegistration {
            name: std::ptr::null(),
            vtable: std::ptr::null(),
            factory: std::ptr::null_mut(),
            language: lmflow::kernel::KernelLanguage::C as u32,
        }),
    );
    // Plugin ABI v3 base (40 bytes) + additive register_kernel_hooks (8 bytes) = 48 bytes.
    assert_eq!(unsafe { fixture::api_size() } as usize, 48);
    assert_eq!(std::mem::size_of::<lmflow::ffi::LMFlowKernelVTable>(), 64);
}

#[test]
fn native_c_runner_and_c_graph_follow_the_same_instance_run_contract() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(unsafe { fixture::self_test() }, 0);
    unsafe { fixture::register(c"c-fixture-graph") };

    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: c-fixture-graph, output_ports: ["out"] }
output_ports: ["out"]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    for run in 0..2 {
        graph.start().unwrap();
        let expected = if run == 0 { 3 } else { 2 };
        let mut values = Vec::new();
        while values.len() < expected {
            while let Some(packet) = poller.next() {
                values.push(packet.as_i64().unwrap());
            }
            if graph.state() == State::Terminated {
                break;
            }
            graph.pump_step();
        }
        while let Some(packet) = poller.next() {
            values.push(packet.as_i64().unwrap());
        }
        assert_eq!(
            values,
            if run == 0 {
                vec![11, 12, 13, 15]
            } else {
                vec![12, 13, 15]
            }
        );
        graph.wait_done().unwrap();
        if run == 0 {
            graph.reset().unwrap();
        }
    }
    let cleanup = graph.shutdown().unwrap();
    assert_eq!(cleanup.failures.len(), 1);
    assert_eq!(cleanup.failures[0].phase, lmflow::CleanupPhase::Shutdown);
    // Input/Poller and internal snapshots retain GraphInner; Destroy is owed when
    // the last such reference leaves, not merely when Shutdown completes.
    drop(poller);
    drop(graph);

    assert_eq!(unsafe { fixture::instance_counts() }, (1, 1, 1));
    assert_eq!(
        unsafe { fixture::events() },
        vec![1, 2, 3, 4, 2, 3, 4, 5, 6]
    );
}

static RUN_EVENTS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
unsafe extern "C" fn record_initialize(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    RUN_EVENTS.lock().unwrap().push("initialize");
    0
}
unsafe extern "C" fn record_begin_run(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    RUN_EVENTS.lock().unwrap().push("begin_run");
    0
}
unsafe extern "C" fn record_process(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    RUN_EVENTS.lock().unwrap().push("process");
    unsafe {
        lmflow_ctx_source_done(ctx);
    }
    0
}
unsafe extern "C" fn record_end_run(
    _: *mut c_void,
    _: *mut LMFlowContext,
    _: u32,
    _: *const std::ffi::c_char,
) -> i32 {
    RUN_EVENTS.lock().unwrap().push("end_run");
    0
}
unsafe extern "C" fn record_shutdown(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    RUN_EVENTS.lock().unwrap().push("shutdown");
    0
}

#[test]
fn native_c_callbacks_keep_the_instance_run_cadence() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    RUN_EVENTS.lock().unwrap().clear();
    let vtable = LMFlowKernelVTable {
        create: None,
        get_contract: None,
        initialize: Some(record_initialize),
        begin_run: Some(record_begin_run),
        process: Some(record_process),
        end_run: Some(record_end_run),
        shutdown: Some(record_shutdown),
        destroy: None,
    };
    let name = CString::new("c-run-cadence-regression").unwrap();
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, std::ptr::null_mut()) },
        0
    );

    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: c-run-cadence-regression, output_ports: [out] }
output_ports: [out]
"#,
    )
    .unwrap();
    for _ in 0..2 {
        graph.start().unwrap();
        graph.wait_done().unwrap();
        graph.reset().unwrap();
    }
    drop(graph);
    assert_eq!(
        *RUN_EVENTS.lock().unwrap(),
        vec![
            "initialize",
            "begin_run",
            "process",
            "end_run",
            "begin_run",
            "process",
            "end_run",
            "shutdown"
        ]
    );

    RUN_EVENTS.lock().unwrap().clear();
    let mut runner = KernelRunner::new("c-run-cadence-regression", 0, 1).unwrap();
    runner.initialize().unwrap();
    for _ in 0..2 {
        runner.begin_run().unwrap();
        runner
            .process(Vec::<Option<Packet>>::new(), Timestamp::min())
            .unwrap();
        runner.end_run(lmflow::RunTermination::Normal).unwrap();
    }
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(
        *RUN_EVENTS.lock().unwrap(),
        vec![
            "initialize",
            "begin_run",
            "process",
            "end_run",
            "begin_run",
            "process",
            "end_run",
            "shutdown"
        ]
    );
}

static MAX_DELAY_PROCESS_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn max_delay_source_process(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    if MAX_DELAY_PROCESS_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
        unsafe { lmflow_ctx_source_yield(ctx, u64::MAX) };
    } else {
        unsafe { lmflow_ctx_source_done(ctx) };
    }
    0
}

unsafe extern "C" fn max_delay_end_run(
    _: *mut c_void,
    _: *mut LMFlowContext,
    _: u32,
    _: *const std::ffi::c_char,
) -> i32 {
    0
}

#[test]
fn native_c_unrepresentable_source_yield_cancels_and_does_not_leak_after_reset() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    MAX_DELAY_PROCESS_CALLS.store(0, Ordering::SeqCst);
    let vtable = LMFlowKernelVTable {
        create: None,
        get_contract: None,
        initialize: Some(lifecycle_noop),
        begin_run: Some(lifecycle_noop),
        process: Some(max_delay_source_process),
        end_run: Some(max_delay_end_run),
        shutdown: Some(lifecycle_noop),
        destroy: None,
    };
    let name = CString::new("c-max-delay-source-regression").unwrap();
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, std::ptr::null_mut()) },
        0
    );
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: c-max-delay-source-regression, output_ports: [out] }
output_ports: [out]
"#,
    )
    .unwrap();

    graph.start().unwrap();
    let deadline = Instant::now() + Duration::from_secs(1);
    while MAX_DELAY_PROCESS_CALLS.load(Ordering::SeqCst) == 0 {
        assert!(
            Instant::now() < deadline,
            "C source process callback did not run"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        MAX_DELAY_PROCESS_CALLS.load(Ordering::SeqCst),
        1,
        "the maximum millisecond delay must not be treated as immediate"
    );

    graph.cancel();
    assert!(matches!(
        graph.wait_done_timeout(Duration::from_millis(500)),
        Err(lmflow::Error::Cancelled)
    ));
    graph.reset().unwrap();
    graph.start().unwrap();
    graph
        .wait_done_timeout(Duration::from_millis(500))
        .expect("the delayed C source wake must not leak into the reset run");
    assert_eq!(MAX_DELAY_PROCESS_CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn native_c_partial_initialize_failure_keeps_primary_and_all_cleanup_failures() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    unsafe { fixture::register_failure(c"c-fixture-init-failure", true) };
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: first, kernel: c-fixture-init-failure }
  - { name: broken, kernel: c-fixture-init-failure }
  - { name: never, kernel: c-fixture-init-failure }
"#,
    )
    .unwrap();

    let primary = graph.start().unwrap_err();
    assert!(
        primary.to_string().contains("C initialize failed"),
        "primary: {primary}"
    );
    let cleanup = graph.cleanup_report();
    assert_eq!(cleanup.failures.len(), 2);
    assert!(cleanup.failures.iter().all(|failure| {
        failure.phase == lmflow::CleanupPhase::Shutdown
            && failure
                .error
                .to_string()
                .contains("C shutdown cleanup failed")
    }));
    assert!(matches!(
        graph.termination(),
        Some(lmflow::RunTermination::Error(_))
    ));
    assert!(graph
        .start()
        .unwrap_err()
        .to_string()
        .contains("C initialize failed"));
    drop(graph);

    assert_eq!(unsafe { fixture::failure_events() }, vec![1, 2, 32, 31]);
}

#[test]
fn native_c_failed_begin_run_cleans_every_attempt_and_retains_every_failure() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    unsafe { fixture::register_failure(c"c-fixture-begin-failure", false) };
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: first, kernel: c-fixture-begin-failure }
  - { name: broken, kernel: c-fixture-begin-failure }
  - { name: never, kernel: c-fixture-begin-failure }
"#,
    )
    .unwrap();

    let primary = graph.start().unwrap_err();
    assert!(
        primary.to_string().contains("C begin failed"),
        "primary: {primary}"
    );
    let cleanup = graph.cleanup_report();
    assert_eq!(cleanup.failures.len(), 5, "report: {:?}", cleanup.failures);
    assert_eq!(
        cleanup
            .failures
            .iter()
            .filter(|failure| failure.phase == lmflow::CleanupPhase::EndRun)
            .count(),
        2
    );
    assert_eq!(
        cleanup
            .failures
            .iter()
            .filter(|failure| failure.phase == lmflow::CleanupPhase::Shutdown)
            .count(),
        3
    );
    assert!(matches!(
        graph.termination(),
        Some(lmflow::RunTermination::Error(_))
    ));
    drop(graph);

    assert_eq!(
        unsafe { fixture::failure_events() },
        vec![1, 2, 3, 11, 12, 22, 21, 33, 32, 31]
    );
}

static RUNNER_BEGIN_RESOURCE: AtomicBool = AtomicBool::new(false);
static RUNNER_BEGIN_EVENTS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

unsafe extern "C" fn runner_begin_fail_initialize(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    RUNNER_BEGIN_EVENTS.lock().unwrap().push("initialize");
    0
}

unsafe extern "C" fn runner_begin_fail_begin_run(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    RUNNER_BEGIN_RESOURCE.store(true, Ordering::SeqCst);
    RUNNER_BEGIN_EVENTS.lock().unwrap().push("begin_run");
    unsafe { lmflow_ctx_set_error(ctx, c"C runner begin failed".as_ptr()) };
    3
}

unsafe extern "C" fn runner_begin_fail_process(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    0
}

unsafe extern "C" fn runner_begin_fail_end_run(
    _: *mut c_void,
    ctx: *mut LMFlowContext,
    kind: u32,
    error: *const std::ffi::c_char,
) -> i32 {
    RUNNER_BEGIN_RESOURCE.store(false, Ordering::SeqCst);
    RUNNER_BEGIN_EVENTS.lock().unwrap().push("end_run");
    if kind != 1
        || error.is_null()
        || !unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .contains("C runner begin failed")
    {
        return 3;
    }
    unsafe { lmflow_ctx_set_error(ctx, c"C runner end cleanup failed".as_ptr()) };
    3
}

unsafe extern "C" fn runner_begin_fail_shutdown(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    RUNNER_BEGIN_EVENTS
        .lock()
        .unwrap()
        .push(if RUNNER_BEGIN_RESOURCE.load(Ordering::SeqCst) {
            "shutdown_held_resource"
        } else {
            "shutdown_released_resource"
        });
    0
}

#[test]
fn native_c_kernel_runner_failed_begin_run_cleans_up_once() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    RUNNER_BEGIN_RESOURCE.store(false, Ordering::SeqCst);
    RUNNER_BEGIN_EVENTS.lock().unwrap().clear();
    let vtable = LMFlowKernelVTable {
        create: None,
        get_contract: None,
        initialize: Some(runner_begin_fail_initialize),
        begin_run: Some(runner_begin_fail_begin_run),
        process: Some(runner_begin_fail_process),
        end_run: Some(runner_begin_fail_end_run),
        shutdown: Some(runner_begin_fail_shutdown),
        destroy: None,
    };
    let name = CString::new("c-runner-begin-failure-regression").unwrap();
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, std::ptr::null_mut()) },
        0
    );

    let mut runner = KernelRunner::new("c-runner-begin-failure-regression", 0, 0).unwrap();
    let primary = runner.begin_run().unwrap_err().to_string();
    assert!(
        primary.contains("C runner begin failed"),
        "primary: {primary}"
    );
    assert!(matches!(
        runner.termination(),
        Some(lmflow::RunTermination::Error(error)) if error.to_string().contains("C runner begin failed")
    ));
    let cleanup = runner.cleanup_report();
    assert_eq!(cleanup.failures.len(), 1);
    assert_eq!(cleanup.failures[0].phase, lmflow::CleanupPhase::EndRun);
    assert!(cleanup.failures[0]
        .error
        .to_string()
        .contains("C runner end cleanup failed"));
    assert_eq!(
        *RUNNER_BEGIN_EVENTS.lock().unwrap(),
        vec![
            "initialize",
            "begin_run",
            "end_run",
            "shutdown_released_resource"
        ]
    );

    assert_eq!(runner.begin_run().unwrap_err().to_string(), primary);
    runner.end_run(lmflow::RunTermination::Normal).unwrap();
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(
        *RUNNER_BEGIN_EVENTS.lock().unwrap(),
        vec![
            "initialize",
            "begin_run",
            "end_run",
            "shutdown_released_resource"
        ]
    );
}

static NULL_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
static NULL_CREATE_LIFECYCLE_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn null_create(_: *mut c_void) -> *mut c_void {
    NULL_CREATE_CALLS.fetch_add(1, Ordering::SeqCst);
    std::ptr::null_mut()
}

unsafe extern "C" fn null_create_lifecycle(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    NULL_CREATE_LIFECYCLE_CALLS.fetch_add(1, Ordering::SeqCst);
    0
}

unsafe extern "C" fn null_create_process(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    NULL_CREATE_LIFECYCLE_CALLS.fetch_add(1, Ordering::SeqCst);
    0
}

unsafe extern "C" fn null_create_end_run(
    _: *mut c_void,
    _: *mut LMFlowContext,
    _: u32,
    _: *const std::ffi::c_char,
) -> i32 {
    NULL_CREATE_LIFECYCLE_CALLS.fetch_add(1, Ordering::SeqCst);
    0
}

unsafe extern "C" fn null_create_destroy(_: *mut c_void) {
    NULL_CREATE_LIFECYCLE_CALLS.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn native_c_null_create_is_rejected_before_any_lifecycle_callback() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    NULL_CREATE_CALLS.store(0, Ordering::SeqCst);
    NULL_CREATE_LIFECYCLE_CALLS.store(0, Ordering::SeqCst);
    let vtable = LMFlowKernelVTable {
        create: Some(null_create),
        get_contract: None,
        initialize: Some(null_create_lifecycle),
        begin_run: Some(null_create_lifecycle),
        process: Some(null_create_process),
        end_run: Some(null_create_end_run),
        shutdown: Some(null_create_lifecycle),
        destroy: Some(null_create_destroy),
    };
    let name = CString::new("c-null-create-regression").unwrap();
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, std::ptr::null_mut()) },
        0
    );

    let runner_error = KernelRunner::new("c-null-create-regression", 0, 0)
        .err()
        .expect("null create must fail");
    assert!(
        runner_error
            .to_string()
            .contains("create callback returned null"),
        "runner error: {runner_error}"
    );
    assert_eq!(NULL_CREATE_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(NULL_CREATE_LIFECYCLE_CALLS.load(Ordering::SeqCst), 0);

    let graph_error = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: c-null-create-regression }
"#,
    )
    .unwrap_err();
    assert!(
        graph_error
            .to_string()
            .contains("create callback returned null"),
        "graph error: {graph_error}"
    );
    assert_eq!(NULL_CREATE_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(NULL_CREATE_LIFECYCLE_CALLS.load(Ordering::SeqCst), 0);
}

static END_RUN_CAPTURE: Mutex<Option<(u32, Vec<u8>)>> = Mutex::new(None);

unsafe extern "C" fn capture_end_run_termination(
    _: *mut c_void,
    _: *mut LMFlowContext,
    kind: u32,
    error: *const std::ffi::c_char,
) -> i32 {
    let message = if error.is_null() {
        Vec::new()
    } else {
        unsafe { CStr::from_ptr(error) }.to_bytes().to_vec()
    };
    *END_RUN_CAPTURE.lock().unwrap() = Some((kind, message));
    0
}

unsafe extern "C" fn lifecycle_noop(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    0
}

#[derive(Default)]
struct GraphDiagnosticFailure;

impl Kernel for GraphDiagnosticFailure {
    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::status::Result<()> {
        Err(Error::Kernel("bad\0错误".into()))
    }
}

#[test]
fn graph_c_diagnostic_getters_escape_embedded_nul() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    register_kernel::<GraphDiagnosticFailure>("GraphDiagnosticFailure").unwrap();
    let yaml = CString::new(
        r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: fail, kernel: GraphDiagnosticFailure, executor: pool, input_ports: [in]}
input_ports: [in]
"#,
    )
    .unwrap();
    let graph = lmflow::ffi::lmflow_graph_new();
    assert!(!graph.is_null());
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_init_from_yaml(graph, yaml.as_ptr()) },
        0
    );
    let input = unsafe { lmflow::ffi::lmflow_graph_input(graph, c"in".as_ptr()) };
    assert!(!input.is_null());
    assert_eq!(unsafe { lmflow::ffi::lmflow_graph_start(graph) }, 0);
    let packet = lmflow::ffi::lmflow_packet_from_i64(1, 0);
    assert_eq!(unsafe { lmflow::ffi::lmflow_input_send(input, packet) }, 0);
    unsafe { lmflow::ffi::lmflow_input_free(input) };
    unsafe { lmflow::ffi::lmflow_graph_close_all_inputs(graph) };
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_wait_done_timeout(graph, 2_000) },
        lmflow::status::code::KERNEL
    );

    let mut kind = u32::MAX;
    let mut message = std::ptr::null();
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_termination(graph, &mut kind, &mut message) },
        0
    );
    assert_eq!(kind, lmflow::ffi::TERMINATION_ERROR);
    let termination = unsafe { CStr::from_ptr(message) }.to_str().unwrap();
    assert!(
        termination.contains("bad\\0错误"),
        "termination: {termination:?}"
    );
    let global = unsafe { CStr::from_ptr(lmflow::ffi::lmflow_last_error()) }
        .to_str()
        .unwrap();
    assert!(global.contains("bad\\0错误"), "last_error: {global:?}");
    let graph_error = unsafe { CStr::from_ptr(lmflow::ffi::lmflow_graph_last_error(graph)) }
        .to_str()
        .unwrap();
    assert!(
        graph_error.contains("bad\\0错误"),
        "graph_last_error: {graph_error:?}"
    );
    unsafe { lmflow::ffi::lmflow_graph_free(graph) };

    lmflow::runtime::last_error::set("last\0错误");
    let global = unsafe { CStr::from_ptr(lmflow::ffi::lmflow_last_error()) }
        .to_str()
        .unwrap();
    assert_eq!(global, "last\\0错误");
}

#[test]
fn native_c_end_run_receives_embedded_nul_as_visible_escape() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *END_RUN_CAPTURE.lock().unwrap() = None;
    let vtable = LMFlowKernelVTable {
        create: None,
        get_contract: None,
        initialize: Some(lifecycle_noop),
        begin_run: Some(lifecycle_noop),
        process: Some(lifecycle_noop),
        end_run: Some(capture_end_run_termination),
        shutdown: Some(lifecycle_noop),
        destroy: None,
    };
    let name = CString::new("c-embedded-nul-regression").unwrap();
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, std::ptr::null_mut()) },
        0
    );

    let original = lmflow::RunTermination::Error(lmflow::Error::Kernel("bad\0错误".into()));
    let mut runner = KernelRunner::new("c-embedded-nul-regression", 0, 0).unwrap();
    runner.initialize().unwrap();
    runner.begin_run().unwrap();
    runner.end_run(original.clone()).unwrap();
    assert_eq!(runner.termination(), Some(original));
    runner.shutdown().unwrap();
    drop(runner);

    assert_eq!(
        *END_RUN_CAPTURE.lock().unwrap(),
        Some((1, "bad\\0错误".as_bytes().to_vec()))
    );
}

#[derive(Default)]
struct GraphCleanupFailureFirst;

impl Kernel for GraphCleanupFailureFirst {
    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::status::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self, _context: &mut KernelCtx) -> lmflow::status::Result<()> {
        Err(Error::Kernel("first-node shutdown\0boom".into()))
    }
}

#[derive(Default)]
struct GraphCleanupFailureSecond;

impl Kernel for GraphCleanupFailureSecond {
    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::status::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self, _context: &mut KernelCtx) -> lmflow::status::Result<()> {
        Err(Error::Kernel("second-node shutdown\0boom".into()))
    }
}

#[derive(Default)]
struct GraphEndRunContractFailure;

impl Kernel for GraphEndRunContractFailure {
    fn get_contract(c: &mut lmflow::KernelContract) {
        c.output_type(0, lmflow::packet::type_id::I64);
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::status::Result<()> {
        Ok(())
    }

    fn end_run(
        &mut self,
        context: &mut KernelCtx,
        _termination: lmflow::RunTermination,
    ) -> lmflow::status::Result<()> {
        context.emit(0, lmflow::Packet::from_f64(1.5).at(lmflow::Timestamp(0)))
    }
}

#[test]
fn graph_shutdown_cleanup_failures_set_last_error() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _ = register_kernel::<GraphCleanupFailureFirst>("GraphCleanupFailureFirst");
    let _ = register_kernel::<GraphCleanupFailureSecond>("GraphCleanupFailureSecond");
    let _ = register_kernel::<GraphEndRunContractFailure>("GraphEndRunContractFailure");

    // Case 1: two nodes fail Shutdown in reverse topological order.
    // lmflow_graph_shutdown must return LMFLOW_ERR_KERNEL, overwrite any stale
    // thread-local last_error with the first cleanup failure (escaped for embedded NUL),
    // preserve every failure in lmflow_graph_cleanup_report_json(), and keep the primary
    // Normal termination intact.
    let yaml = CString::new(
        r#"
nodes:
  - {name: first, kernel: GraphCleanupFailureFirst, input_ports: [in], output_ports: [mid]}
  - {name: second, kernel: GraphCleanupFailureSecond, input_ports: [mid], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let graph = lmflow::ffi::lmflow_graph_new();
    assert!(!graph.is_null());
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_init_from_yaml(graph, yaml.as_ptr()) },
        0
    );
    assert_eq!(unsafe { lmflow::ffi::lmflow_graph_start(graph) }, 0);
    unsafe { lmflow::ffi::lmflow_graph_close_all_inputs(graph) };
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_wait_done_timeout(graph, 2_000) },
        0
    );

    lmflow::runtime::last_error::set("stale-error-before-shutdown");
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_shutdown(graph) },
        lmflow::status::code::KERNEL
    );
    let last_err = unsafe { CStr::from_ptr(lmflow::ffi::lmflow_last_error()) }
        .to_str()
        .unwrap()
        .to_owned();
    assert!(
        last_err.contains("second-node shutdown\\0boom"),
        "expected first cleanup failure (reverse shutdown order) in last_error, got: {last_err:?}"
    );
    assert!(
        !last_err.contains("stale-error-before-shutdown"),
        "stale last_error must be overwritten: {last_err:?}"
    );

    let report_json =
        unsafe { CStr::from_ptr(lmflow::ffi::lmflow_graph_cleanup_report_json(graph)) }
            .to_str()
            .unwrap()
            .to_owned();
    let report: serde_json::Value = serde_json::from_str(&report_json).unwrap();
    let failures = report["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 2, "report: {report_json}");
    assert_eq!(failures[0]["node"], "second");
    assert_eq!(failures[0]["phase"], "shutdown");
    assert_eq!(failures[1]["node"], "first");
    assert_eq!(failures[1]["phase"], "shutdown");

    // Primary run termination remains Normal.
    let mut kind = u32::MAX;
    let mut message = std::ptr::null();
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_termination(graph, &mut kind, &mut message) },
        0
    );
    assert_eq!(kind, lmflow::ffi::TERMINATION_NORMAL);

    // Repeated idempotent shutdown also refreshes last_error when cleanup failures exist.
    lmflow::runtime::last_error::set("intervening-error");
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_shutdown(graph) },
        lmflow::status::code::KERNEL
    );
    let repeated_err = unsafe { CStr::from_ptr(lmflow::ffi::lmflow_last_error()) }
        .to_str()
        .unwrap()
        .to_owned();
    assert!(
        repeated_err.contains("second-node shutdown\\0boom"),
        "repeated shutdown should refresh last_error, got: {repeated_err:?}"
    );
    unsafe { lmflow::ffi::lmflow_graph_free(graph) };

    // Case 2: EndRun cleanup failure (output type contract mismatch during shutdown-driven
    // EndRun) also sets last_error and returns LMFLOW_ERR_KERNEL.
    let contract_yaml = CString::new(
        r#"
nodes:
  - {name: bad_end_run, kernel: GraphEndRunContractFailure, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let graph = lmflow::ffi::lmflow_graph_new();
    assert!(!graph.is_null());
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_init_from_yaml(graph, contract_yaml.as_ptr()) },
        0
    );
    assert_eq!(unsafe { lmflow::ffi::lmflow_graph_start(graph) }, 0);
    // Cancel active run without draining so shutdown drives EndRun directly.
    lmflow::runtime::last_error::set("stale-before-contract-shutdown");
    assert_eq!(
        unsafe { lmflow::ffi::lmflow_graph_shutdown(graph) },
        lmflow::status::code::KERNEL
    );
    let contract_err = unsafe { CStr::from_ptr(lmflow::ffi::lmflow_last_error()) }
        .to_str()
        .unwrap()
        .to_owned();
    assert!(
        contract_err.contains("I64") && contract_err.contains("F64"),
        "expected EndRun contract mismatch in last_error, got: {contract_err:?}"
    );
    let report_json =
        unsafe { CStr::from_ptr(lmflow::ffi::lmflow_graph_cleanup_report_json(graph)) }
            .to_str()
            .unwrap()
            .to_owned();
    let report: serde_json::Value = serde_json::from_str(&report_json).unwrap();
    let failures = report["failures"].as_array().unwrap();
    assert_eq!(failures.len(), 1, "report: {report_json}");
    assert_eq!(failures[0]["phase"], "end_run");
    assert_eq!(failures[0]["code"], lmflow::status::code::KERNEL);
    unsafe { lmflow::ffi::lmflow_graph_free(graph) };
}
