//! 端口类型契约的两级校验:
//! * producer 与 consumer 都声明具体类型时,建图期即可证明不兼容并拒绝;
//! * 任一侧声明 ANY 时保留动态图能力,实际包在运行期校验;
//! * 算子必须兑现自己的输出契约,包括直接连图输出的路径。

use lmflow::packet::type_id;
use lmflow::{
    register_kernel, Graph, Kernel, KernelContract, KernelCtx, KernelRunner, Packet, Timestamp,
};

#[derive(Default)]
struct I64Identity;
impl Kernel for I64Identity {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::I64);
        c.output_type(0, type_id::I64);
    }

    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        cc.forward(0, 0)
    }
}

#[derive(Default)]
struct F64Sink;
impl Kernel for F64Sink {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::F64);
    }

    fn process(&mut self, _cc: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct I64BatchSum;
impl Kernel for I64BatchSum {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::I64);
        c.output_type(0, type_id::I64);
    }

    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        let mut sum = 0i64;
        for item in 0..cc.input_count(0) {
            sum += cc.input_at(0, item).and_then(Packet::as_i64).unwrap_or(0);
        }
        cc.emit(0, Packet::from_i64(sum))
    }
}

#[derive(Default)]
struct AnyIdentity;
impl Kernel for AnyIdentity {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }

    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        cc.forward(0, 0)
    }
}

#[derive(Default)]
struct LiesAboutOutput;
impl Kernel for LiesAboutOutput {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_type(0, type_id::I64);
    }

    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        cc.emit(0, Packet::from_f64(1.5))
    }
}

#[derive(Default)]
struct ContractIndexOutOfRange;
impl Kernel for ContractIndexOutOfRange {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(1, type_id::I64);
    }

    fn process(&mut self, _cc: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct ContractPanics;
impl Kernel for ContractPanics {
    fn get_contract(_c: &mut KernelContract) {
        panic!("contract panic marker");
    }

    fn process(&mut self, _cc: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct ContractUnknownType;
impl Kernel for ContractUnknownType {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, 0xdead_beef);
    }

    fn process(&mut self, _cc: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct ContractDuplicateSidePacket;
impl Kernel for ContractDuplicateSidePacket {
    fn get_contract(c: &mut KernelContract) {
        c.require_side_packet("model");
        c.require_side_packet("model");
    }

    fn process(&mut self, _cc: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

fn register_test_kernels() {
    let _ = register_kernel::<I64Identity>("TypeTestI64Identity");
    let _ = register_kernel::<F64Sink>("TypeTestF64Sink");
    let _ = register_kernel::<I64BatchSum>("TypeTestI64BatchSum");
    let _ = register_kernel::<AnyIdentity>("TypeTestAnyIdentity");
    let _ = register_kernel::<LiesAboutOutput>("TypeTestLiesAboutOutput");
    let _ = register_kernel::<ContractIndexOutOfRange>("TypeTestContractIndexOutOfRange");
    let _ = register_kernel::<ContractPanics>("TypeTestContractPanics");
    let _ = register_kernel::<ContractUnknownType>("TypeTestContractUnknownType");
    let _ = register_kernel::<ContractDuplicateSidePacket>("TypeTestContractDuplicateSidePacket");
}

fn one_input_yaml(kernel: &str) -> String {
    format!(
        "nodes:\n  - {{ name: bad, kernel: {kernel}, input_ports: [in], output_ports: [] }}\ninput_ports: [in]\n"
    )
}

#[test]
fn get_contract_out_of_range_is_rejected() {
    register_test_kernels();
    let error = Graph::from_yaml(&one_input_yaml("TypeTestContractIndexOutOfRange")).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("GetContract failed"), "{message}");
    assert!(message.contains("index 1 is out of range"), "{message}");
}

#[test]
fn get_contract_panic_is_rejected() {
    register_test_kernels();
    let error = Graph::from_yaml(&one_input_yaml("TypeTestContractPanics")).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("GetContract failed"), "{message}");
    assert!(message.contains("contract panic marker"), "{message}");
}

#[test]
fn get_contract_unregistered_custom_type_is_rejected() {
    register_test_kernels();
    let error = Graph::from_yaml(&one_input_yaml("TypeTestContractUnknownType")).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("unregistered custom type id"), "{message}");
}

#[test]
fn any_input_rejects_unregistered_custom_packet_at_runtime() {
    register_test_kernels();
    unsafe extern "C" fn drop_i64(pointer: *mut std::ffi::c_void) {
        drop(unsafe { Box::from_raw(pointer as *mut i64) });
    }
    let make_packet = |id: u64| {
        let pointer = Box::into_raw(Box::new(7i64)) as *mut std::ffi::c_void;
        unsafe { Packet::from_foreign(pointer, id, Some(drop_i64)) }.at(Timestamp(0))
    };
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: dynamic, kernel: TypeTestAnyIdentity, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    graph.start().unwrap();
    let message = graph
        .input("in")
        .unwrap()
        .send(make_packet(0xdead_beef))
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("graph input port `in`")
            && message.contains("unregistered custom type id"),
        "{message}"
    );
    graph.close_all_inputs();
    graph.wait_done().unwrap();

    // Defense in depth: direct invocation through KernelRunner still rejects
    // reserved and unregistered custom payload types on an any-typed input port.
    let mut runner = KernelRunner::new("TypeTestAnyIdentity", 1, 1).unwrap();
    for (id, expected) in [
        (8, "reserved"),
        (15, "reserved"),
        (0xdead_beef, "unregistered custom type id"),
    ] {
        let runner_message = runner
            .process(vec![Some(make_packet(id))], Timestamp(0))
            .unwrap_err()
            .to_string();
        assert!(
            runner_message.contains("input port") && runner_message.contains(expected),
            "{runner_message}"
        );
        assert!(runner.try_output(0).unwrap().is_none());
    }
}

#[test]
fn get_contract_duplicate_side_packet_is_rejected() {
    register_test_kernels();
    let error =
        Graph::from_yaml(&one_input_yaml("TypeTestContractDuplicateSidePacket")).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("more than once"), "{message}");
}

#[test]
fn concrete_contract_mismatch_is_rejected_at_build() {
    register_test_kernels();
    let err = Graph::from_yaml(
        r#"
nodes:
  - { name: produce_i64, kernel: TypeTestI64Identity, input_ports: [in], output_ports: [mid] }
  - { name: consume_f64, kernel: TypeTestF64Sink, input_ports: [mid], output_ports: [] }
input_ports: [in]
"#,
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("edge `mid`")
            && msg.contains("produce_i64")
            && msg.contains("consume_f64")
            && msg.contains("I64")
            && msg.contains("F64"),
        "应在建图期给出完整连接诊断: {msg}"
    );
}

#[test]
fn matching_concrete_contracts_build_and_run() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: first, kernel: TypeTestI64Identity, input_ports: [in], output_ports: [mid] }
  - { name: second, kernel: TypeTestI64Identity, input_ports: [mid], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(7).at(Timestamp(0)))
        .unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();
    assert_eq!(poller.next().and_then(|p| p.as_i64()), Some(7));
}

#[test]
fn typed_producer_to_any_consumer_is_allowed() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: typed, kernel: TypeTestI64Identity, input_ports: [in], output_ports: [mid] }
  - { name: dynamic, kernel: TypeTestAnyIdentity, input_ports: [mid], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .expect("typed → ANY 应静态兼容");
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(8).at(Timestamp(0)))
        .unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();
    assert_eq!(poller.next().and_then(|p| p.as_i64()), Some(8));
}

#[test]
fn any_producer_to_typed_consumer_remains_runtime_checked() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: dynamic, kernel: TypeTestAnyIdentity, input_ports: [in], output_ports: [mid] }
  - { name: consume_f64, kernel: TypeTestF64Sink, input_ports: [mid], output_ports: [] }
input_ports: [in]
"#,
    )
    .expect("ANY → typed 无法静态证明不兼容,应允许建图");
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(0)))
        .unwrap();
    graph.close_all_inputs();
    let msg = graph.wait_done().unwrap_err().to_string();
    assert!(
        msg.contains("input port `mid`") && msg.contains("I64") && msg.contains("F64"),
        "实际包仍应在 typed consumer 入口失败: {msg}"
    );
}

#[test]
fn batch_input_contract_checks_every_item_and_reports_index() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: batch
    kernel: TypeTestI64BatchSum
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: batch, capacity: 2 }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();
    input.send(Packet::from_i64(3).at(Timestamp(0))).unwrap();
    input.send(Packet::from_f64(4.5).at(Timestamp(1))).unwrap();
    graph.close_all_inputs();

    let message = graph.wait_done().unwrap_err().to_string();
    assert!(
        message.contains("input port `in`")
            && message.contains("I64")
            && message.contains("F64")
            && message.contains("batch item 1"),
        "batch 内每个 item 都应校验,并指出失败下标: {message}"
    );
}

#[test]
fn matching_batch_input_contract_runs() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - name: batch
    kernel: TypeTestI64BatchSum
    input_ports: [in]
    output_ports: [out]
    input_policy: { type: batch, capacity: 2 }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();
    input.send(Packet::from_i64(3).at(Timestamp(0))).unwrap();
    input.send(Packet::from_i64(4).at(Timestamp(1))).unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();
    assert_eq!(poller.next().and_then(|p| p.as_i64()), Some(7));
}

#[test]
fn kernel_output_must_satisfy_its_declared_contract() {
    register_test_kernels();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: liar, kernel: TypeTestLiesAboutOutput, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(1).at(Timestamp(0)))
        .unwrap();
    graph.close_all_inputs();
    let msg = graph.wait_done().unwrap_err().to_string();
    assert!(
        msg.contains("output port `out`") && msg.contains("I64") && msg.contains("F64"),
        "应指出算子违反自己的输出契约: {msg}"
    );
    assert!(
        poller.try_next().is_none(),
        "违反输出契约的包不得先到达图输出"
    );
}

#[test]
fn kernel_runner_side_packet_validates_type_ids() {
    use lmflow::packet::{dtype, fnv1a_type_id, register_type_descriptor, BufferData, Builtin};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Once;

    #[derive(Default)]
    struct SidePacketAuditKernel {
        seen_init: bool,
        seen_begin: bool,
    }
    impl Kernel for SidePacketAuditKernel {
        fn get_contract(c: &mut KernelContract) {
            c.require_side_packet("req");
            c.output_type(0, type_id::I64);
        }

        fn initialize(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
            let req = cc
                .side_packet("req")
                .ok_or_else(|| cc.fail("missing req side packet in Initialize"))?;
            if req.as_i64() != Some(101) {
                return Err(cc.fail("unexpected req value in Initialize"));
            }
            if cc.side_packet("none_empty").map(|p| p.type_id()) != Some(type_id::NONE) {
                return Err(cc.fail("missing empty NONE side packet in Initialize"));
            }
            if cc.side_packet("none_rust").and_then(|p| p.get::<String>())
                != Some(&"rust-native".to_string())
            {
                return Err(cc.fail("missing Rust-native NONE side packet in Initialize"));
            }
            if !matches!(cc.side_packet("bytes").and_then(|p| p.as_builtin()), Some(Builtin::Bytes(b)) if b.as_slice() == b"abc")
            {
                return Err(cc.fail("missing BYTES side packet in Initialize"));
            }
            if cc.side_packet("f64").and_then(|p| p.as_f64()) != Some(3.5) {
                return Err(cc.fail("missing F64 side packet in Initialize"));
            }
            if !matches!(
                cc.side_packet("bool").and_then(|p| p.as_builtin()),
                Some(Builtin::Bool(true))
            ) {
                return Err(cc.fail("missing BOOL side packet in Initialize"));
            }
            if cc.side_packet("str").and_then(|p| p.as_str()) != Some("hello") {
                return Err(cc.fail("missing STR side packet in Initialize"));
            }
            if !matches!(cc.side_packet("buffer").and_then(|p| p.as_builtin()), Some(Builtin::Buffer(buf)) if buf.ndim == 1)
            {
                return Err(cc.fail("missing BUFFER side packet in Initialize"));
            }
            let expected_custom = fnv1a_type_id("lmflow.test.RunnerValidCustomSidePacket");
            if cc.side_packet("custom").map(|p| p.type_id()) != Some(expected_custom) {
                return Err(cc.fail("missing registered custom side packet in Initialize"));
            }
            self.seen_init = true;
            Ok(())
        }

        fn begin_run(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
            if cc.side_packet("req").and_then(|p| p.as_i64()) != Some(101) {
                return Err(cc.fail("unexpected req value in BeginRun"));
            }
            self.seen_begin = true;
            Ok(())
        }

        fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
            if !self.seen_init || !self.seen_begin {
                return Err(cc.fail("Initialize/BeginRun did not inspect side packets"));
            }
            let v = cc
                .side_packet("req")
                .and_then(|p| p.as_i64())
                .ok_or_else(|| cc.fail("missing req value in Process"))?;
            cc.emit(0, Packet::from_i64(v))
        }
    }

    static REGISTER: Once = Once::new();
    let custom_id = fnv1a_type_id("lmflow.test.RunnerValidCustomSidePacket");
    REGISTER.call_once(|| {
        register_kernel::<SidePacketAuditKernel>("TypeTestRunnerSideAudit").unwrap();
        register_type_descriptor(
            custom_id,
            "lmflow.test.RunnerValidCustomSidePacket",
            std::mem::size_of::<i64>(),
            std::mem::align_of::<i64>(),
        )
        .unwrap();
    });

    static REJECTED_DROPS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn drop_rejected(ptr: *mut std::ffi::c_void) {
        REJECTED_DROPS.fetch_add(1, Ordering::SeqCst);
        drop(unsafe { Box::from_raw(ptr as *mut i64) });
    }
    let make_foreign = |id: u64| {
        let ptr = Box::into_raw(Box::new(7i64)) as *mut std::ffi::c_void;
        unsafe { Packet::from_foreign(ptr, id, Some(drop_rejected)) }
    };

    REJECTED_DROPS.store(0, Ordering::SeqCst);
    let mut runner = KernelRunner::new("TypeTestRunnerSideAudit", 0, 1).unwrap();

    // Reject HOST_OBJECT, reserved IDs 8..=15, and unregistered custom IDs before storing.
    let invalid_cases = [
        (type_id::HOST_OBJECT, "HOST_OBJECT"),
        (8, "reserved"),
        (15, "reserved"),
        (0xdead_beef, "unregistered custom type id"),
    ];
    for (idx, &(bad_id, expected)) in invalid_cases.iter().enumerate() {
        let err = runner
            .set_side_packet("req", make_foreign(bad_id))
            .unwrap_err();
        assert!(matches!(err, lmflow::Error::InvalidArg(_)), "{err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("side packet `req`") && msg.contains(expected),
            "unexpected diagnostic for type_id {bad_id}: {msg}"
        );
        assert_eq!(REJECTED_DROPS.load(Ordering::SeqCst), idx + 1);
    }

    // Rejected side packet must not satisfy required side-packet validation.
    let missing_err = runner.initialize().unwrap_err();
    assert!(
        missing_err.to_string().contains("req"),
        "expected missing required side packet error: {missing_err}"
    );

    // Populate a valid required side packet, then verify rejected overwrite preserves it.
    runner
        .set_side_packet("req", Packet::from_i64(101))
        .unwrap();
    let err = runner
        .set_side_packet("req", make_foreign(0xdead_beef))
        .unwrap_err();
    assert!(matches!(err, lmflow::Error::InvalidArg(_)), "{err:?}");
    assert_eq!(
        REJECTED_DROPS.load(Ordering::SeqCst),
        invalid_cases.len() + 1
    );

    // Accept NONE (empty + Rust-native), all built-in types, and a registered custom type.
    runner
        .set_side_packet("none_empty", Packet::empty())
        .unwrap();
    runner
        .set_side_packet("none_rust", Packet::new("rust-native".to_string()))
        .unwrap();
    runner
        .set_side_packet("bytes", Packet::from_bytes(b"abc".to_vec()))
        .unwrap();
    runner
        .set_side_packet("f64", Packet::from_f64(3.5))
        .unwrap();
    runner
        .set_side_packet("bool", Packet::from_bool(true))
        .unwrap();
    runner
        .set_side_packet("str", Packet::from_string("hello"))
        .unwrap();
    let buf = BufferData::new(&[4], dtype::U8).unwrap();
    runner
        .set_side_packet("buffer", Packet::from_builtin(Builtin::Buffer(buf)))
        .unwrap();
    runner
        .set_side_packet("custom", make_foreign(custom_id))
        .unwrap();
    // Verify custom packet stays alive through Initialize/BeginRun/Process and drops on runner drop.
    let drops_before_run = REJECTED_DROPS.load(Ordering::SeqCst);

    runner.initialize().unwrap();
    // Post-initialize rejection still reports State even for invalid type IDs.
    let post_init = runner
        .set_side_packet("late", make_foreign(type_id::HOST_OBJECT))
        .unwrap_err();
    assert!(
        matches!(post_init, lmflow::Error::State(_)),
        "{post_init:?}"
    );
    assert_eq!(REJECTED_DROPS.load(Ordering::SeqCst), drops_before_run + 1);

    runner.begin_run().unwrap();
    runner.process(vec![], Timestamp(0)).unwrap();
    let out = runner.try_output(0).unwrap().expect("expected i64 output");
    assert_eq!(out.as_i64(), Some(101));
    runner.end_run(lmflow::RunTermination::Normal).unwrap();
    runner.shutdown().unwrap();

    // Post-shutdown rejection still reports State even for invalid type IDs.
    let post_shutdown = runner.set_side_packet("late", make_foreign(8)).unwrap_err();
    assert!(
        matches!(post_shutdown, lmflow::Error::State(_)),
        "{post_shutdown:?}"
    );
    assert_eq!(REJECTED_DROPS.load(Ordering::SeqCst), drops_before_run + 2);

    drop(runner);
    assert_eq!(REJECTED_DROPS.load(Ordering::SeqCst), drops_before_run + 3);
}
