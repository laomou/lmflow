use std::ffi::{c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use lmflow::ffi::{
    lmflow_ctx_emit, lmflow_ctx_input, lmflow_ctx_input_timestamp, lmflow_ctx_option_f64,
    lmflow_ctx_option_i64, lmflow_ctx_options_version, lmflow_graph_add_poller,
    lmflow_graph_close_all_inputs, lmflow_graph_free, lmflow_graph_init_from_yaml,
    lmflow_graph_input, lmflow_graph_new, lmflow_graph_node_options_json, lmflow_graph_start,
    lmflow_graph_update_node_options, lmflow_graph_update_node_options_ex, lmflow_graph_wait_done,
    lmflow_input_free, lmflow_input_send, lmflow_kernel_runner_free,
    lmflow_kernel_runner_initialize, lmflow_kernel_runner_new,
    lmflow_kernel_runner_options_version, lmflow_kernel_runner_update_options_json,
    lmflow_packet_as_i64, lmflow_packet_drop, lmflow_packet_from_i64, lmflow_poller_free,
    lmflow_poller_next_status, lmflow_register_kernel, lmflow_register_kernel_hooks, LMFlowContext,
    LMFlowKernelHooks, LMFlowKernelVTable, LMFlowPacket, LMFLOW_OPTIONS_MERGE_PATCH,
    LMFLOW_OPTIONS_REPLACE,
};
use lmflow::{
    register_kernel, Error, Graph, Kernel, KernelCtx, KernelRunner, MetadataValue,
    OptionsUpdateMode, Packet, Result, Timestamp,
};

#[derive(Default)]
struct ThresholdFilter {
    threshold: f64,
    tag: String,
    roi_w: i64,
    hook_calls: usize,
}

impl ThresholdFilter {
    fn apply(&mut self, cc: &KernelCtx) -> Result<()> {
        let th = cc.option_f64("threshold", 0.5);
        if !(0.0..=1.0).contains(&th) {
            return Err(Error::InvalidArg(format!("threshold {th} out of [0, 1]")));
        }
        self.threshold = th;
        self.tag = cc.option_str("tag", "default").to_string();
        self.roi_w = cc.option_i64("roi.w", 100);
        Ok(())
    }
}

impl Kernel for ThresholdFilter {
    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.apply(cc)
    }
    fn on_options_updated(&mut self, cc: &mut KernelCtx) -> Result<()> {
        if cc.option_bool("try_emit_in_hook", false) {
            cc.emit(0, Packet::from_i64(999))?;
        }
        self.apply(cc)?;
        self.hook_calls += 1;
        Ok(())
    }
    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let score = cc.input(0).and_then(|p| p.as_f64()).unwrap_or(0.0);
        let pass = i64::from(score >= self.threshold);
        let out = format!(
            "ts={};pass={};th={:.2};tag={};roi_w={};ver={};hooks={}",
            cc.input_timestamp().0,
            pass,
            self.threshold,
            self.tag,
            self.roi_w,
            cc.options_version(),
            self.hook_calls
        );
        cc.emit(0, Packet::from_string(&out))
    }
}

struct ConcurrentProbeState {
    active_process: AtomicUsize,
    active_hook: AtomicUsize,
    overlap_detected: AtomicBool,
    hook_invocations: AtomicUsize,
}

static CONCURRENT_PROBE: OnceLock<Arc<ConcurrentProbeState>> = OnceLock::new();

fn probe_state() -> &'static Arc<ConcurrentProbeState> {
    CONCURRENT_PROBE.get_or_init(|| {
        Arc::new(ConcurrentProbeState {
            active_process: AtomicUsize::new(0),
            active_hook: AtomicUsize::new(0),
            overlap_detected: AtomicBool::new(false),
            hook_invocations: AtomicUsize::new(0),
        })
    })
}

unsafe extern "C" fn probe_create(_: *mut c_void) -> *mut c_void {
    Box::into_raw(Box::new(std::sync::atomic::AtomicI64::new(1))) as *mut c_void
}
unsafe extern "C" fn probe_destroy(p: *mut c_void) {
    if !p.is_null() {
        drop(Box::from_raw(p as *mut std::sync::atomic::AtomicI64));
    }
}
unsafe extern "C" fn probe_init(p: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    let scale = lmflow_ctx_option_i64(ctx, c"scale".as_ptr(), 1);
    (*(p as *mut std::sync::atomic::AtomicI64)).store(scale, Ordering::Release);
    0
}
unsafe extern "C" fn probe_on_options(p: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    let st = probe_state();
    let hooks_now = st.active_hook.fetch_add(1, Ordering::SeqCst) + 1;
    if hooks_now != 1 || st.active_process.load(Ordering::SeqCst) != 0 {
        st.overlap_detected.store(true, Ordering::SeqCst);
    }
    std::thread::sleep(std::time::Duration::from_micros(250));
    if st.active_process.load(Ordering::SeqCst) != 0 {
        st.overlap_detected.store(true, Ordering::SeqCst);
    }
    let scale = lmflow_ctx_option_i64(ctx, c"scale".as_ptr(), 1);
    (*(p as *mut std::sync::atomic::AtomicI64)).store(scale, Ordering::Release);
    st.hook_invocations.fetch_add(1, Ordering::SeqCst);
    st.active_hook.fetch_sub(1, Ordering::SeqCst);
    0
}
unsafe extern "C" fn probe_process(p: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    let st = probe_state();
    st.active_process.fetch_add(1, Ordering::SeqCst);
    if st.active_hook.load(Ordering::SeqCst) != 0 {
        st.overlap_detected.store(true, Ordering::SeqCst);
    }
    let scale = (*(p as *mut std::sync::atomic::AtomicI64)).load(Ordering::Acquire);
    let inp = lmflow_ctx_input(ctx, 0);
    let mut out_i = 0i64;
    let _ = lmflow_packet_as_i64(&inp, &mut out_i);
    std::thread::sleep(std::time::Duration::from_micros(50));
    if st.active_hook.load(Ordering::SeqCst) != 0 {
        st.overlap_detected.store(true, Ordering::SeqCst);
    }
    let ts = lmflow_ctx_input_timestamp(ctx);
    let ver = lmflow_ctx_options_version(ctx) as i64;
    let pkt = lmflow_packet_from_i64(out_i * scale + ver * 1_000_000, ts);
    lmflow_ctx_emit(ctx, 0, pkt);
    st.active_process.fetch_sub(1, Ordering::SeqCst);
    0
}

// Legacy C kernel with NO hooks registered — reads options directly in process.
unsafe extern "C" fn legacy_process(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    let mul = lmflow_ctx_option_f64(ctx, c"mul".as_ptr(), 1.0);
    let ver = lmflow_ctx_options_version(ctx) as i64;
    let ts = lmflow_ctx_input_timestamp(ctx);
    let pkt = lmflow_packet_from_i64((mul.round() as i64) * 100 + ver, ts);
    lmflow_ctx_emit(ctx, 0, pkt);
    0
}

fn register_test_kernels() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        register_kernel::<ThresholdFilter>("TestThresholdFilter").unwrap();
        let probe_vt = LMFlowKernelVTable {
            create: Some(probe_create),
            get_contract: None,
            initialize: Some(probe_init),
            begin_run: None,
            process: Some(probe_process),
            end_run: None,
            shutdown: None,
            destroy: Some(probe_destroy),
        };
        let probe_hooks = LMFlowKernelHooks {
            struct_size: std::mem::size_of::<LMFlowKernelHooks>() as u32,
            on_options_updated: Some(probe_on_options),
        };
        unsafe {
            assert_eq!(
                lmflow_register_kernel(
                    c"TestConcurrentProbe".as_ptr(),
                    &probe_vt,
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(
                lmflow_register_kernel_hooks(c"TestConcurrentProbe".as_ptr(), &probe_hooks),
                0
            );
        }
        let legacy_vt = LMFlowKernelVTable {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: Some(legacy_process),
            end_run: None,
            shutdown: None,
            destroy: None,
        };
        unsafe {
            assert_eq!(
                lmflow_register_kernel(
                    c"TestLegacyNoHook".as_ptr(),
                    &legacy_vt,
                    std::ptr::null_mut()
                ),
                0
            );
        }
    });
}

#[test]
fn live_merge_patch_replace_scheduled_ts_and_rollback() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: det
    kernel: TestThresholdFilter
    input_ports: [score]
    output_ports: [out]
    options:
      threshold: 0.80
      tag: initial
      roi:
        w: 320
        h: 240
input_ports: [score]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("score").unwrap();

    // Schedule two future updates deterministically before frames arrive.
    let v1 = graph
        .update_node_options_ex(
            "det",
            r#"{"threshold": 0.40, "roi": {"w": 640}}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp(5)),
        )
        .unwrap();
    assert_eq!(v1, 1);
    let v2 = graph
        .update_node_options_ex(
            "det",
            r#"{"threshold": 0.20, "tag": "replaced"}"#,
            OptionsUpdateMode::Replace,
            Some(Timestamp(10)),
        )
        .unwrap();
    assert_eq!(v2, 2);
    // Sentinel timestamp (Done) rejected synchronously as InvalidArg.
    assert!(matches!(
        graph.update_node_options_ex(
            "det",
            r#"{"threshold": 0.10}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp::done())
        ),
        Err(Error::InvalidArg(_))
    ));

    for ts in 0..15i64 {
        input
            .send(Packet::from_f64(0.50).at(Timestamp(ts)))
            .unwrap();
        let out = poller.next().unwrap();
        let text = out.as_str().unwrap();
        if ts < 5 {
            assert_eq!(
                text,
                format!("ts={ts};pass=0;th=0.80;tag=initial;roi_w=320;ver=0;hooks=0")
            );
        } else if ts < 10 {
            assert_eq!(
                text,
                format!("ts={ts};pass=1;th=0.40;tag=initial;roi_w=640;ver=1;hooks=1")
            );
        } else {
            // Replace dropped roi.w -> falls back to kernel default 100.
            assert_eq!(
                text,
                format!("ts={ts};pass=1;th=0.20;tag=replaced;roi_w=100;ver=2;hooks=2")
            );
        }
    }

    // Stale effective_ts <= last_claimed_ts (14) rejected synchronously with Error::State.
    assert!(matches!(
        graph.update_node_options_ex(
            "det",
            r#"{"threshold": 0.60}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp(14))
        ),
        Err(Error::State(_))
    ));

    // Invalid threshold rejected inside on_options_updated -> atomic rollback, zero dropped frame!
    let v3 = graph
        .update_node_options("det", r#"{"threshold": -0.5}"#)
        .unwrap();
    assert_eq!(v3, 3);
    input
        .send(Packet::from_f64(0.50).at(Timestamp(15)))
        .unwrap();
    let out15 = poller.next().unwrap();
    assert_eq!(
        out15.as_str().unwrap(),
        "ts=15;pass=1;th=0.20;tag=replaced;roi_w=100;ver=2;hooks=2"
    );
    let (_, active_ver) = graph.node_options_json("det").unwrap();
    assert_eq!(active_ver, 2);

    // Attempting emit() inside on_options_updated also fails hook & rolls back cleanly.
    let _ = graph
        .update_node_options("det", r#"{"try_emit_in_hook": true, "threshold": 0.9}"#)
        .unwrap();
    input
        .send(Packet::from_f64(0.50).at(Timestamp(16)))
        .unwrap();
    let out16 = poller.next().unwrap();
    assert_eq!(
        out16.as_str().unwrap(),
        "ts=16;pass=1;th=0.20;tag=replaced;roi_w=100;ver=2;hooks=2"
    );

    // Subsequent valid merge patch removes tag via null and applies cleanly.
    let v5 = graph
        .update_node_options("det", r#"{"tag": null, "threshold": 0.90}"#)
        .unwrap();
    assert_eq!(v5, 5);
    input
        .send(Packet::from_f64(0.50).at(Timestamp(17)))
        .unwrap();
    let out17 = poller.next().unwrap();
    assert_eq!(
        out17.as_str().unwrap(),
        "ts=17;pass=0;th=0.90;tag=default;roi_w=100;ver=5;hooks=3"
    );
    let (json, committed_ver) = graph.node_options_json("det").unwrap();
    assert_eq!(committed_ver, 5);
    assert!(json.contains("0.9"));
    assert!(!json.contains("replaced"));

    graph.close_all_inputs();
    graph.wait_done().unwrap();
    // Updates on a terminated graph must fail with Error::State.
    assert!(matches!(
        graph.update_node_options("det", r#"{"threshold": 0.5}"#),
        Err(Error::State(_))
    ));
}

#[test]
fn max_in_flight_gt_1_hook_is_strictly_exclusive_with_zero_dropped_frames() {
    register_test_kernels();
    let st = probe_state();
    st.active_process.store(0, Ordering::SeqCst);
    st.active_hook.store(0, Ordering::SeqCst);
    st.overlap_detected.store(false, Ordering::SeqCst);
    st.hook_invocations.store(0, Ordering::SeqCst);

    let graph = Arc::new(
        Graph::from_yaml(
            r#"
executors:
  - { name: workers, num_threads: 4 }
nodes:
  - name: p
    kernel: TestConcurrentProbe
    executor: workers
    max_in_flight: 4
    input_ports: [in]
    output_ports: [out]
    options: { scale: 1 }
input_ports: [in]
output_ports: [out]
"#,
        )
        .unwrap(),
    );
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();

    let total_frames = 300i64;
    let g_upd = Arc::clone(&graph);
    let updater = std::thread::spawn(move || {
        for i in 1..=30i64 {
            let scale = (i % 5) + 1;
            g_upd
                .update_node_options("p", &format!(r#"{{"scale": {scale}}}"#))
                .unwrap();
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
    });
    let sender = std::thread::spawn(move || {
        for ts in 0..total_frames {
            input.send(Packet::from_i64(ts).at(Timestamp(ts))).unwrap();
        }
    });

    let mut received = 0i64;
    while received < total_frames {
        let pkt = poller.next().expect("zero dropped frames expected");
        assert_eq!(pkt.timestamp(), Timestamp(received));
        received += 1;
    }
    sender.join().unwrap();
    updater.join().unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();

    assert_eq!(received, total_frames);
    assert!(
        !st.overlap_detected.load(Ordering::SeqCst),
        "on_options_updated overlapped with concurrent process!"
    );
    assert!(st.hook_invocations.load(Ordering::SeqCst) > 0);
}

#[test]
fn live_route_rule_switching_is_timestamp_deterministic_and_validated() {
    let graph = Graph::from_yaml(
        r#"
executors:
  - { name: workers, num_threads: 4 }
nodes:
  - name: router
    type: route
    executor: workers
    max_in_flight: 4
    input_ports: [in]
    output_ports: [high, low]
    mode: first
    routes:
      - to: high
        when: { metadata: score, op: gte, value: 0.8 }
      - to: low
        default: true
input_ports: [in]
output_ports: [high, low]
"#,
    )
    .unwrap();
    let high = graph.add_poller("high").unwrap();
    let low = graph.add_poller("low").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();

    // Invalid route output port is rejected synchronously!
    assert!(matches!(
        graph.update_node_options(
            "router",
            r#"{"routes": [{"to": "nonexistent", "default": true}]}"#
        ),
        Err(Error::InvalidArg(_))
    ));

    // Schedule threshold change at ts=5: score >= 0.3 goes to high.
    let v1 = graph
        .update_node_options_ex(
            "router",
            r#"{"routes": [{"to": "high", "when": {"metadata": "score", "op": "gte", "value": 0.3}}, {"to": "low", "default": true}]}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp(5)),
        )
        .unwrap();
    assert_eq!(v1, 1);

    for ts in 0..10i64 {
        let mut pkt = Packet::from_i64(ts).at(Timestamp(ts));
        pkt.set_metadata("score", MetadataValue::F64(0.5));
        input.send(pkt).unwrap();
    }
    graph.close_all_inputs();

    let mut low_ts = Vec::new();
    while let Some(p) = low.next() {
        low_ts.push(p.timestamp().0);
    }
    let mut high_ts = Vec::new();
    while let Some(p) = high.next() {
        high_ts.push(p.timestamp().0);
    }
    graph.wait_done().unwrap();
    assert_eq!(low_ts, vec![0, 1, 2, 3, 4]);
    assert_eq!(high_ts, vec![5, 6, 7, 8, 9]);
}

#[test]
fn live_block_stage_options_update_and_multi_run_reset() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: pipe
    input_ports: [score]
    output_ports: [out]
    block:
      - name: gate
        kernel: TestThresholdFilter
        input_ports: [score]
        output_ports: [out]
        options: { threshold: 0.70, tag: run1 }
input_ports: [score]
output_ports: [out]
"#,
    )
    .unwrap();
    // Updating outer block node directly returns helpful InvalidArg.
    assert!(matches!(
        graph.update_node_options("pipe", r#"{"threshold": 0.1}"#),
        Err(Error::InvalidArg(_))
    ));
    // Pre-start update on inner stage is visible to initialize().
    graph
        .update_node_options("pipe/gate", r#"{"threshold": 0.60}"#)
        .unwrap();

    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("score").unwrap();
    input.send(Packet::from_f64(0.65).at(Timestamp(1))).unwrap();
    assert_eq!(
        poller.next().unwrap().as_str().unwrap(),
        "ts=1;pass=1;th=0.60;tag=run1;roi_w=100;ver=1;hooks=0"
    );

    // Live update while running.
    graph
        .update_node_options_ex(
            "pipe/gate",
            r#"{"threshold": 0.80, "tag": "live"}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp(3)),
        )
        .unwrap();
    input.send(Packet::from_f64(0.65).at(Timestamp(2))).unwrap();
    assert_eq!(
        poller.next().unwrap().as_str().unwrap(),
        "ts=2;pass=1;th=0.60;tag=run1;roi_w=100;ver=1;hooks=0"
    );
    input.send(Packet::from_f64(0.65).at(Timestamp(3))).unwrap();
    assert_eq!(
        poller.next().unwrap().as_str().unwrap(),
        "ts=3;pass=0;th=0.80;tag=live;roi_w=100;ver=2;hooks=1"
    );
    graph.close_all_inputs();
    graph.wait_done().unwrap();

    // Reset preserves committed live options across runs and allows fresh timestamps.
    graph.reset().unwrap();
    let poller2 = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input2 = graph.input("score").unwrap();
    input2
        .send(Packet::from_f64(0.65).at(Timestamp(0)))
        .unwrap();
    assert_eq!(
        poller2.next().unwrap().as_str().unwrap(),
        "ts=0;pass=0;th=0.80;tag=live;roi_w=100;ver=2;hooks=1"
    );
    graph.close_all_inputs();
    graph.wait_done().unwrap();
}

#[test]
fn kernel_runner_and_c_ffi_live_options() {
    register_test_kernels();
    // Rust KernelRunner update + rollback.
    let mut runner = KernelRunner::new("TestThresholdFilter", 1, 1).unwrap();
    runner
        .set_options_json(r#"{"threshold": 0.5, "tag": "kr"}"#)
        .unwrap();
    runner.initialize().unwrap();
    runner.begin_run().unwrap();
    assert_eq!(runner.options_version(), 0);
    assert_eq!(
        runner
            .update_options_json(r#"{"threshold": 0.25}"#, OptionsUpdateMode::MergePatch)
            .unwrap(),
        1
    );
    assert!(runner
        .update_options_json(r#"{"threshold": 2.5}"#, OptionsUpdateMode::MergePatch)
        .is_err());
    assert_eq!(runner.options_version(), 1);
    runner
        .process(vec![Some(Packet::from_f64(0.30))], Timestamp(7))
        .unwrap();
    let out = runner.try_output(0).unwrap().unwrap();
    assert_eq!(
        out.as_str().unwrap(),
        "ts=7;pass=1;th=0.25;tag=kr;roi_w=100;ver=1;hooks=1"
    );
    runner.shutdown().unwrap();

    // C ABI graph + legacy hookless kernel + C KernelRunner.
    unsafe {
        let g = lmflow_graph_new();
        let yaml = CString::new(
            "nodes:\n  - { name: n, kernel: TestLegacyNoHook, input_ports: [in], output_ports: [out], options: { mul: 2.0 } }\ninput_ports: [in]\noutput_ports: [out]\n"
        ).unwrap();
        assert_eq!(lmflow_graph_init_from_yaml(g, yaml.as_ptr()), 0);
        let poller = lmflow_graph_add_poller(g, c"out".as_ptr());
        assert!(!poller.is_null());
        assert_eq!(lmflow_graph_start(g), 0);
        let input = lmflow_graph_input(g, c"in".as_ptr());
        assert!(!input.is_null());

        let mut ver = 0u64;
        assert_eq!(
            lmflow_graph_update_node_options_ex(
                g,
                c"n".as_ptr(),
                c"{\"mul\": 7.0}".as_ptr(),
                LMFLOW_OPTIONS_MERGE_PATCH,
                2,
                &mut ver,
            ),
            0
        );
        assert_eq!(ver, 1);

        for ts in 0..4i64 {
            let p = lmflow_packet_from_i64(ts, ts);
            assert_eq!(lmflow_input_send(input, p), 0);
            let mut out = LMFlowPacket::default();
            assert_eq!(lmflow_poller_next_status(poller, &mut out), 0);
            let mut val = 0i64;
            assert!(lmflow_packet_as_i64(&out, &mut val));
            lmflow_packet_drop(&mut out);
            let expected = if ts < 2 { 200 } else { 701 };
            assert_eq!(val, expected);
        }

        assert_eq!(
            lmflow_graph_update_node_options(g, c"n".as_ptr(), c"{\"mul\": 9.0}".as_ptr()),
            0
        );
        let p4 = lmflow_packet_from_i64(4, 4);
        assert_eq!(lmflow_input_send(input, p4), 0);
        let mut out4 = LMFlowPacket::default();
        assert_eq!(lmflow_poller_next_status(poller, &mut out4), 0);
        let mut val4 = 0i64;
        assert!(lmflow_packet_as_i64(&out4, &mut val4));
        lmflow_packet_drop(&mut out4);
        assert_eq!(val4, 902);

        let mut json_ptr: *const std::ffi::c_char = std::ptr::null();
        let mut cur_ver = 0u64;
        assert_eq!(
            lmflow_graph_node_options_json(g, c"n".as_ptr(), &mut json_ptr, &mut cur_ver),
            0
        );
        assert_eq!(cur_ver, 2);
        let json_str = CStr::from_ptr(json_ptr).to_str().unwrap();
        assert!(json_str.contains("9"));

        lmflow_input_free(input);
        lmflow_graph_close_all_inputs(g);
        assert_eq!(lmflow_graph_wait_done(g), 0);
        lmflow_poller_free(poller);
        lmflow_graph_free(g);

        // C ABI KernelRunner update.
        let kr = lmflow_kernel_runner_new(c"TestThresholdFilter".as_ptr(), 1, 1);
        assert!(!kr.is_null());
        assert_eq!(lmflow_kernel_runner_initialize(kr), 0);
        let mut kr_ver = 0u64;
        assert_eq!(
            lmflow_kernel_runner_update_options_json(
                kr,
                c"{\"threshold\": 0.33}".as_ptr(),
                LMFLOW_OPTIONS_REPLACE,
                &mut kr_ver,
            ),
            0
        );
        assert_eq!(kr_ver, 1);
        assert_eq!(lmflow_kernel_runner_options_version(kr), 1);
        lmflow_kernel_runner_free(kr);
    }
}

#[derive(Default)]
struct TypedI64LiveMul {
    mul: i64,
}

impl Kernel for TypedI64LiveMul {
    fn get_contract(c: &mut lmflow::KernelContract) {
        c.input_type(0, lmflow::packet::type_id::I64);
        c.output_type(0, lmflow::packet::type_id::I64);
    }
    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.mul = cc.option_i64("mul", 1);
        Ok(())
    }
    fn on_options_updated(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.mul = cc.option_i64("mul", 1);
        Ok(())
    }
    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let v = cc.input(0).and_then(|p| p.as_i64()).unwrap_or(0);
        let ver = cc.options_version() as i64;
        cc.emit(0, Packet::from_i64(v * self.mul * 100 + ver))
    }
}

unsafe extern "C" fn emit_and_ignore_on_options(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    if lmflow_ctx_option_i64(ctx, c"bad_emit".as_ptr(), 0) != 0 {
        // Forbidden emit inside on_options_updated sets output_failed; return 0 to
        // ensure callback_status converts it into rollback without poisoning Process.
        let pkt = lmflow_packet_from_i64(42, 0);
        lmflow_ctx_emit(ctx, 0, pkt);
        return 0;
    }
    0
}

unsafe extern "C" fn emit_and_ignore_process(_: *mut c_void, ctx: *mut LMFlowContext) -> i32 {
    let val = lmflow_ctx_option_i64(ctx, c"val".as_ptr(), 1);
    let ver = lmflow_ctx_options_version(ctx) as i64;
    let ts = lmflow_ctx_input_timestamp(ctx);
    let pkt = lmflow_packet_from_i64(val * 100 + ver, ts);
    lmflow_ctx_emit(ctx, 0, pkt);
    0
}

fn register_regression_kernels() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        register_test_kernels();
        register_kernel::<TypedI64LiveMul>("TestTypedI64LiveMul").unwrap();
        let vt = LMFlowKernelVTable {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: Some(emit_and_ignore_process),
            end_run: None,
            shutdown: None,
            destroy: None,
        };
        let hooks = LMFlowKernelHooks {
            struct_size: std::mem::size_of::<LMFlowKernelHooks>() as u32,
            on_options_updated: Some(emit_and_ignore_on_options),
        };
        unsafe {
            assert_eq!(
                lmflow_register_kernel(c"TestEmitIgnoreHook".as_ptr(), &vt, std::ptr::null_mut()),
                0
            );
            assert_eq!(
                lmflow_register_kernel_hooks(c"TestEmitIgnoreHook".as_ptr(), &hooks),
                0
            );
        }
    });
}

#[test]
fn options_version_is_strictly_monotonic_under_out_of_order_and_mixed_schedules() {
    register_regression_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: det
    kernel: TestThresholdFilter
    input_ports: [score]
    output_ports: [out]
    options:
      threshold: 0.90
      tag: v0
input_ports: [score]
output_ports: [out]
"#,
    )
    .unwrap();
    // Pre-start scheduled update (ts=10 -> queued as v1), followed by pre-start immediate
    // update (applied immediately as v2 before Initialize).
    let v1 = graph
        .update_node_options_ex(
            "det",
            r#"{"tag": "at10"}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp(10)),
        )
        .unwrap();
    assert_eq!(v1, 1);
    let v2 = graph
        .update_node_options("det", r#"{"tag": "pre_imm"}"#)
        .unwrap();
    assert_eq!(v2, 2);

    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("score").unwrap();

    // Schedule ts=6 AFTER ts=10 was already scheduled, and also send an immediate update!
    let _v3 = graph
        .update_node_options_ex(
            "det",
            r#"{"tag": "at6"}"#,
            OptionsUpdateMode::MergePatch,
            Some(Timestamp(6)),
        )
        .unwrap();
    let _v4 = graph
        .update_node_options("det", r#"{"tag": "run_imm"}"#)
        .unwrap();

    let mut seen_versions = Vec::new();
    let mut seen_tags = Vec::new();
    for ts in [1i64, 5, 6, 9, 10, 11] {
        input
            .send(Packet::from_f64(0.50).at(Timestamp(ts)))
            .unwrap();
        let text = poller.next().unwrap().as_str().unwrap().to_string();
        let ver: u64 = text
            .split(';')
            .find_map(|part| part.strip_prefix("ver="))
            .unwrap()
            .parse()
            .unwrap();
        let tag = text
            .split(';')
            .find_map(|part| part.strip_prefix("tag="))
            .unwrap()
            .to_string();
        seen_versions.push(ver);
        seen_tags.push(tag);
    }
    graph.close_all_inputs();
    graph.wait_done().unwrap();

    // Verify activation sequence: run_imm (ts=1,5) -> at6 (ts=6,9) -> at10 (ts=10,11).
    assert_eq!(
        seen_tags,
        vec!["run_imm", "run_imm", "at6", "at6", "at10", "at10"]
    );
    // Versions must never decrease and must strictly advance on each distinct cutover!
    for w in seen_versions.windows(2) {
        assert!(
            w[1] >= w[0],
            "options_version regressed backwards: {seen_versions:?}"
        );
    }
    assert!(seen_versions[2] > seen_versions[1], "{seen_versions:?}");
    assert!(seen_versions[4] > seen_versions[3], "{seen_versions:?}");
}

#[test]
fn on_error_skip_preserves_pending_live_options_updates() {
    register_regression_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: mul
    kernel: TestTypedI64LiveMul
    input_ports: [x]
    output_ports: [y]
    on_error: skip
    options:
      mul: 2
input_ports: [x]
output_ports: [y]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("y").unwrap();
    graph.start().unwrap();
    let input = graph.input("x").unwrap();

    // ts=1: valid I64 -> 10 * 2 * 100 + 0 = 2000
    input.send(Packet::from_i64(10).at(Timestamp(1))).unwrap();
    assert_eq!(poller.next().unwrap().as_i64(), Some(2000));

    // Queue live update mul=5, then send a wrong-type packet that triggers on_error: skip.
    let v1 = graph.update_node_options("mul", r#"{"mul": 5}"#).unwrap();
    assert_eq!(v1, 1);
    input
        .send(Packet::from_string("wrong_type").at(Timestamp(2)))
        .unwrap();
    // Next valid packet must still receive mul=5 (5001), proving v1 was NOT dropped!
    input.send(Packet::from_i64(10).at(Timestamp(3))).unwrap();
    let out3 = poller.next().unwrap();
    assert_eq!(out3.timestamp(), Timestamp(3));
    assert_eq!(out3.as_i64(), Some(5001));

    let (_, committed_ver) = graph.node_options_json("mul").unwrap();
    assert_eq!(committed_ver, 1);

    graph.close_all_inputs();
    graph.wait_done().unwrap();
}

#[test]
fn concurrent_update_on_running_block_node_is_safe_and_rejects_outer_name() {
    register_regression_kernels();
    let graph = Arc::new(
        Graph::from_yaml(
            r#"
executors:
  - { name: workers, num_threads: 2 }
nodes:
  - name: pipe
    executor: workers
    input_ports: [score]
    output_ports: [out]
    block:
      - name: gate
        kernel: TestThresholdFilter
        input_ports: [score]
        output_ports: [out]
        options: { threshold: 0.50, tag: init }
input_ports: [score]
output_ports: [out]
"#,
        )
        .unwrap(),
    );
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("score").unwrap();

    let g_probe = Arc::clone(&graph);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_probe = Arc::clone(&stop);
    let prober = std::thread::spawn(move || {
        let mut i = 0u64;
        while !stop_probe.load(Ordering::Acquire) {
            let err = g_probe.update_node_options("pipe", r#"{"threshold": 0.2}"#);
            assert!(matches!(err, Err(Error::InvalidArg(_))));
            if i.is_multiple_of(4) {
                let th = if (i / 4).is_multiple_of(2) { 0.3 } else { 0.7 };
                let _ =
                    g_probe.update_node_options("pipe/gate", &format!(r#"{{"threshold": {th}}}"#));
            }
            i += 1;
            std::thread::yield_now();
        }
    });

    for ts in 0..80i64 {
        input.send(Packet::from_f64(0.5).at(Timestamp(ts))).unwrap();
        let pkt = poller.next().expect("zero dropped frames in block");
        assert_eq!(pkt.timestamp(), Timestamp(ts));
    }
    stop.store(true, Ordering::Release);
    prober.join().unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();
}

#[test]
fn duplicate_block_stage_name_and_node_collision_rejected() {
    register_regression_kernels();
    let dup_stage = Graph::from_yaml(
        r#"
nodes:
  - name: pipe
    input_ports: [a]
    output_ports: [c]
    block:
      - name: step
        kernel: TestThresholdFilter
        input_ports: [a]
        output_ports: [b]
      - name: step
        kernel: TestThresholdFilter
        input_ports: [b]
        output_ports: [c]
input_ports: [a]
output_ports: [c]
"#,
    );
    assert!(matches!(dup_stage, Err(Error::InvalidArg(_))));

    let cross_collision = Graph::from_yaml(
        r#"
nodes:
  - name: pipe/gate
    kernel: TestThresholdFilter
    input_ports: [a]
    output_ports: [b]
  - name: pipe
    input_ports: [b]
    output_ports: [c]
    block:
      - name: gate
        kernel: TestThresholdFilter
        input_ports: [b]
        output_ports: [c]
input_ports: [a]
output_ports: [c]
"#,
    );
    assert!(matches!(cross_collision, Err(Error::InvalidArg(_))));
}

#[test]
fn c_abi_forbidden_emit_in_hook_ignored_rc_rolls_back_without_poisoning_process() {
    register_regression_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: n
    kernel: TestEmitIgnoreHook
    input_ports: [in]
    output_ports: [out]
    options: { val: 3 }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();

    // Update calls lmflow_ctx_emit inside hook and returns 0 -> must roll back and NOT poison Process.
    graph
        .update_node_options("n", r#"{"bad_emit": 1, "val": 9}"#)
        .unwrap();
    input.send(Packet::from_i64(0).at(Timestamp(1))).unwrap();
    let p1 = poller.next().unwrap();
    assert_eq!(p1.as_i64(), Some(300)); // val=3, ver=0 (rolled back!)

    // Follow-up valid update applies cleanly.
    graph
        .update_node_options("n", r#"{"bad_emit": 0, "val": 7}"#)
        .unwrap();
    input.send(Packet::from_i64(0).at(Timestamp(2))).unwrap();
    let p2 = poller.next().unwrap();
    assert_eq!(p2.as_i64(), Some(702)); // val=7, ver=2

    graph.close_all_inputs();
    graph.wait_done().unwrap();
}

static BARGE_IN_GATE: OnceLock<(std::sync::Mutex<(bool, bool)>, std::sync::Condvar)> =
    OnceLock::new();

fn barge_in_gate() -> &'static (std::sync::Mutex<(bool, bool)>, std::sync::Condvar) {
    BARGE_IN_GATE.get_or_init(|| {
        (
            std::sync::Mutex::new((false, false)),
            std::sync::Condvar::new(),
        )
    })
}

#[derive(Default)]
struct BargeInStreamer {
    cancel_gen: i64,
    cancelled_mid_stream: bool,
    remaining_chunks: usize,
    next_ts: i64,
}

impl Kernel for BargeInStreamer {
    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.cancel_gen = cc.option_i64("cancel_generation", 0);
        Ok(())
    }
    fn on_options_updated(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let next_gen = cc.option_i64("cancel_generation", self.cancel_gen);
        if next_gen != self.cancel_gen {
            self.cancel_gen = next_gen;
            self.cancelled_mid_stream = true;
            self.remaining_chunks = 0;
        }
        Ok(())
    }
    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        if cc.continuation_step() == 0 {
            let count = cc.input(0).and_then(|p| p.as_i64()).unwrap_or(0).max(0) as usize;
            self.remaining_chunks = count;
            self.cancelled_mid_stream = false;
            self.next_ts = cc.input_timestamp().0.max(self.next_ts);
        }
        if self.cancelled_mid_stream || self.remaining_chunks == 0 {
            // Aborted mid-stream via live option update: finish this utterance cleanly.
            return Ok(());
        }
        let step = cc.continuation_step() as i64;
        let ts = Timestamp(self.next_ts);
        self.next_ts += 1;
        self.remaining_chunks -= 1;
        cc.emit(0, Packet::from_i64(step * 100 + self.cancel_gen).at(ts))?;
        if step == 0 && self.cancel_gen == 0 {
            // Synchronize deterministically with the test thread so the barge-in
            // live option update is queued strictly while step 0 is in progress
            // and before step 1 is claimed via continue_streaming().
            let (lock, cv) = barge_in_gate();
            let mut st = lock.lock().unwrap();
            st.0 = true;
            cv.notify_all();
            while !st.1 {
                st = cv.wait(st).unwrap();
            }
        }
        if self.remaining_chunks > 0 {
            cc.continue_streaming();
        }
        Ok(())
    }
}

#[test]
fn live_options_deliver_barge_in_during_continue_streaming() {
    static REG: OnceLock<()> = OnceLock::new();
    REG.get_or_init(|| {
        let _ = register_kernel::<BargeInStreamer>("TestBargeInStreamer");
    });
    {
        let (lock, _) = barge_in_gate();
        *lock.lock().unwrap() = (false, false);
    }

    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: tts
    kernel: TestBargeInStreamer
    input_ports: [in]
    output_ports: [out]
    options:
      cancel_generation: 0
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();

    // Start a long 100-chunk utterance at ts=1000.
    input
        .send(Packet::from_i64(100).at(Timestamp(1000)))
        .unwrap();

    // Wait until step 0 is mid-flight, queue live barge-in, then release step 0.
    {
        let (lock, cv) = barge_in_gate();
        let mut st = lock.lock().unwrap();
        while !st.0 {
            st = cv.wait(st).unwrap();
        }
        let ver = graph
            .update_node_options("tts", r#"{"cancel_generation": 1}"#)
            .unwrap();
        assert_eq!(ver, 1);
        st.1 = true;
        cv.notify_all();
    }

    // Send a new short 2-chunk utterance at ts=2000 right after barge-in.
    input.send(Packet::from_i64(2).at(Timestamp(2000))).unwrap();
    graph.close_all_inputs();

    let mut emitted_gen0 = Vec::new();
    let mut emitted_gen1 = Vec::new();
    while let Some(pkt) = poller.next() {
        let val = pkt.as_i64().unwrap();
        if val % 100 == 0 {
            emitted_gen0.push((pkt.timestamp().0, val));
        } else {
            emitted_gen1.push((pkt.timestamp().0, val));
        }
    }
    graph.wait_done().unwrap();

    // Barge-in must fire on step 1 BEFORE emitting chunk 1: strictly 1 chunk from gen 0!
    assert_eq!(emitted_gen0, vec![(1000, 0)]);
    // And the subsequent utterance runs cleanly under cancel_generation=1.
    assert_eq!(emitted_gen1, vec![(2000, 1), (2001, 101)]);
}
