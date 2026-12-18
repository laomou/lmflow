//! Native C conformance for the explicit v5 lifecycle. The fixture is compiled
//! as C and calls only the public headers; it never reconstructs a Rust vtable.

use lmflow::ffi::{
    lmflow_ctx_source_done, lmflow_register_kernel, LMFlowContext, LMFlowKernelVTable,
};
use lmflow::{Graph, KernelRunner, Packet, State, Timestamp};
use lmflow_c_abi_fixture as fixture;
use std::ffi::{c_void, CString};
use std::sync::Mutex;

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn native_c_layout_matches_rust_v5_abi() {
    assert_eq!(lmflow::ffi::ABI_VERSION, 4, "v4 must stay frozen");
    assert_eq!(lmflow::ffi::ABI_VERSION_V5, 5);
    assert_eq!(unsafe { fixture::abi_version_v5() }, 5);
    assert_eq!(
        unsafe { fixture::v5_table_size() } as usize,
        std::mem::size_of::<lmflow::ffi::LMFlowKernelV5Table>(),
    );
    assert_eq!(
        unsafe { fixture::v5_registration_size() } as usize,
        std::mem::size_of_val(&lmflow::ffi::LMFlowKernelV5Registration {
            name: std::ptr::null(),
            vtable: std::ptr::null(),
            factory: std::ptr::null_mut(),
            language: lmflow::kernel::KernelLanguage::C as u32,
        }),
    );
    assert_eq!(unsafe { fixture::v3_api_size() } as usize, 48);
    assert_eq!(std::mem::size_of::<lmflow::ffi::LMFlowKernelVTable>(), 48);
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
                vec![11, 12, 13]
            } else {
                vec![12, 13]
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

static V4_EVENTS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
unsafe extern "C" fn v4_open(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    V4_EVENTS.lock().unwrap().push("open");
    0
}
unsafe extern "C" fn v4_process(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    V4_EVENTS.lock().unwrap().push("process");
    unsafe {
        lmflow_ctx_source_done(ctx);
    }
    0
}
unsafe extern "C" fn v4_close(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    V4_EVENTS.lock().unwrap().push("close");
    0
}

#[test]
fn frozen_v4_callbacks_keep_their_per_run_open_close_cadence() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    V4_EVENTS.lock().unwrap().clear();
    let vtable = LMFlowKernelVTable {
        create: None,
        get_contract: None,
        open: Some(v4_open),
        process: Some(v4_process),
        close: Some(v4_close),
        destroy: None,
    };
    let name = CString::new("c-v4-cadence-regression").unwrap();
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, std::ptr::null_mut()) },
        0
    );

    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: c-v4-cadence-regression, output_ports: [out] }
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
        *V4_EVENTS.lock().unwrap(),
        vec!["open", "process", "close", "open", "process", "close"]
    );

    V4_EVENTS.lock().unwrap().clear();
    let mut runner = KernelRunner::new("c-v4-cadence-regression", 0, 1).unwrap();
    for _ in 0..2 {
        runner.open().unwrap();
        runner
            .process(Vec::<Option<Packet>>::new(), Timestamp::min())
            .unwrap();
        runner.close().unwrap();
    }
    assert_eq!(
        *V4_EVENTS.lock().unwrap(),
        vec!["open", "process", "close", "open", "process", "close"]
    );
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
