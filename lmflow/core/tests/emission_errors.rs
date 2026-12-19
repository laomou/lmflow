use lmflow::ffi::*;
use lmflow::{Graph, KernelRunner, Packet, Timestamp};
use std::ffi::{c_void, CString};
use std::time::Duration;

unsafe extern "C" fn noop(_: *mut c_void, _: *mut LMFlowContext) -> i32 {
    0
}

unsafe extern "C" fn bad_emit(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(123, 0));
    lmflow_ctx_emit(ctx, 9, lmflow_packet_from_i64(456, 0));
    0 // The ABI operation returns void; an otherwise successful callback must still fail.
}

unsafe extern "C" fn bad_forward(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(123, 0));
    lmflow_ctx_forward(ctx, 9, 0);
    0
}

unsafe extern "C" fn bad_timestamp(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(123, 0));
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(456, Timestamp::done().0));
    0 // Timestamp validation must latch the error even when the callback returns OK.
}

unsafe extern "C" fn fail_first(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    let timestamp = lmflow_ctx_input_timestamp(ctx);
    lmflow_ctx_emit(ctx, 0, lmflow_packet_from_i64(timestamp, timestamp));
    if timestamp == 0 {
        lmflow_ctx_forward(ctx, 0, 9);
    }
    0
}

type Callback = unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32;
unsafe extern "C" fn callback_instance(factory: *mut c_void) -> *mut c_void {
    factory
}
unsafe extern "C" fn noop_end_run(
    _: *mut c_void,
    _: *mut LMFlowContext,
    _: u32,
    _: *const std::ffi::c_char,
) -> i32 {
    0
}
unsafe extern "C" fn end_run_proxy(
    callback: *mut c_void,
    ctx: *mut LMFlowContext,
    _: u32,
    _: *const std::ffi::c_char,
) -> i32 {
    let callback: Callback = unsafe { std::mem::transmute(callback) };
    unsafe { callback(callback as *mut std::ffi::c_void, ctx) }
}
fn register(name: &str, phase: &str, callback: Callback) {
    let name = CString::new(name).unwrap();
    let vtable = LMFlowKernelVTable {
        create: Some(callback_instance),
        get_contract: None,
        initialize: Some(if phase == "initialize" {
            callback
        } else {
            noop
        }),
        begin_run: None,
        process: Some(if phase == "process" { callback } else { noop }),
        end_run: Some(if phase == "end_run" {
            end_run_proxy
        } else {
            noop_end_run
        }),
        shutdown: None,
        destroy: None,
    };
    assert_eq!(
        unsafe { lmflow_register_kernel(name.as_ptr(), &vtable, callback as *mut c_void,) },
        0
    );
}

fn graph(name: &str, policy: &str) -> Graph {
    Graph::from_yaml(&format!("nodes:\n  - {{name: n, kernel: {name}, input_ports: [in], output_ports: [out], on_error: {policy}}}\ninput_ports: [in]\noutput_ports: [out]\n")).unwrap()
}

#[test]
fn abi_output_errors_fail_each_graph_lifecycle_phase_without_partial_output() {
    for (operation, callback, expected_error) in [
        ("emit", bad_emit as Callback, "out of range"),
        ("forward", bad_forward as Callback, "out of range"),
        (
            "timestamp",
            bad_timestamp as Callback,
            "invalid packet timestamp",
        ),
    ] {
        for phase in ["initialize", "process", "end_run"] {
            let name = format!("Bad_{operation}_{phase}");
            register(&name, phase, callback);
            let graph = graph(&name, "abort");
            let output = graph.add_poller("out").unwrap();
            let error = if phase == "initialize" {
                graph.start().unwrap_err()
            } else {
                graph.start().unwrap();
                graph
                    .input("in")
                    .unwrap()
                    .send(Packet::from_i64(0).at(Timestamp(0)))
                    .unwrap();
                graph.close_all_inputs();
                let _ = graph.wait_done_timeout(Duration::from_secs(2));
                if phase == "end_run" {
                    graph
                        .cleanup_report()
                        .first_error()
                        .unwrap_or_else(|| {
                            panic!(
                                "{operation}/{phase}: EndRun failure missing from cleanup report"
                            )
                        })
                        .clone()
                } else {
                    graph.wait_done().unwrap_err()
                }
            };
            assert!(error.to_string().contains(expected_error), "{error}");
            assert!(
                output.try_next().is_none(),
                "partial output escaped during {phase}"
            );
        }
    }
}

#[test]
fn abi_output_errors_fail_kernel_runner() {
    register("BadRunnerOutput", "process", bad_emit);
    let mut runner = KernelRunner::new("BadRunnerOutput", 1, 1).unwrap();
    let error = runner
        .process(vec![Some(Packet::from_i64(0))], Timestamp(0))
        .unwrap_err();
    assert!(error.to_string().contains("out of range"));
    assert!(runner.try_output(0).unwrap().is_none());
}

#[test]
fn skipped_output_error_discards_partial_output_and_next_call_recovers() {
    register("SkipBadOutput", "process", fail_first);
    let graph = graph("SkipBadOutput", "skip");
    let output = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();
    for value in 0..2 {
        input
            .send(Packet::from_i64(value).at(Timestamp(value)))
            .unwrap();
    }
    graph.close_all_inputs();
    graph.wait_done_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(output.try_next().unwrap().as_i64(), Some(1));
    assert!(output.try_next().is_none());
}
