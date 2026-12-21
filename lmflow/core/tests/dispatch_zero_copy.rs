//! Regression tests ensuring single-recipient dispatch transfers packet ownership
//! directly into the destination queue so zero-copy `make_mutable` never races
//! with producer staging or `GraphInner::send` cleanup.

mod common;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Once, OnceLock};
use std::time::Duration;

use lmflow::packet::{fnv1a_type_id, register_type_descriptor, Builtin};
use lmflow::{
    register_kernel, Graph, Kernel, KernelContract, KernelCtx, Packet, Poller, PollerOptions,
    PollerOverflow, Result, Timestamp,
};

const TIMEOUT: Duration = Duration::from_secs(5);

fn bytes_slice(packet: &Packet) -> &[u8] {
    match packet.as_builtin() {
        Some(Builtin::Bytes(bytes)) => bytes.as_slice(),
        other => panic!("expected Builtin::Bytes packet, got {other:?}"),
    }
}

static EMIT_PTR_0: AtomicUsize = AtomicUsize::new(0);
static EMIT_PTR_1: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct EmitTwoBytesKernel;

impl Kernel for EmitTwoBytesKernel {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        let p0 = Packet::from_bytes(vec![1u8; 64]).at(Timestamp(0));
        let p1 = Packet::from_bytes(vec![2u8; 64]).at(Timestamp(1));
        EMIT_PTR_0.store(bytes_slice(&p0).as_ptr() as usize, Ordering::SeqCst);
        EMIT_PTR_1.store(bytes_slice(&p1).as_ptr() as usize, Ordering::SeqCst);
        context.emit(0, p0)?;
        context.emit(0, p1)?;
        Ok(())
    }
}

#[derive(Default)]
struct MutateInPlaceKernel;

impl Kernel for MutateInPlaceKernel {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_any(0);
        contract.output_any(0);
    }

    fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
        let mut pkt = context.take_input(0);
        assert!(!pkt.is_empty(), "missing input packet");
        let ts = pkt.timestamp();
        let Builtin::Bytes(bytes) = pkt.make_mutable_builtin()? else {
            panic!("expected Bytes packet");
        };
        bytes[0] = bytes[0].wrapping_add(1);
        let ptr = bytes.as_ptr() as usize;
        context.emit(0, Packet::from_i64(ptr as i64).at(ts))
    }
}

fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        common::register_test_kernels();
        register_kernel::<EmitTwoBytesKernel>("EmitTwoBytesKernel").unwrap();
        register_kernel::<MutateInPlaceKernel>("MutateInPlaceKernel").unwrap();
        let name = "lmflow.test.ZeroCopyDropNewest";
        register_type_descriptor(fnv1a_type_id(name), name, 1, 1).unwrap();
    });
}

#[test]
fn single_poller_output_is_zero_copy_while_flush_blocks_on_second_packet() {
    init();
    let graph = Graph::from_yaml(
        r#"
executors:
  - { name: pool, type: ThreadPoolExecutor, num_threads: 1 }
nodes:
  - { name: src, kernel: EmitTwoBytesKernel, executor: pool, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    // Capacity 1 + Block parks flush_staging inside dispatch_host while pushing the
    // second packet. Because flush_staging cannot reach packets.clear() until the
    // host pops packet 0, any retained producer reference causes silent CoW here.
    let poller = graph
        .add_poller_with_options("out", PollerOptions::new(1, PollerOverflow::Block))
        .unwrap();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(0).at(Timestamp(0)))
        .unwrap();

    let mut out0 = poller
        .next_timeout(TIMEOUT)
        .unwrap()
        .expect("missing first packet");
    let Builtin::Bytes(b0) = out0.make_mutable_builtin().unwrap() else {
        panic!("expected Bytes packet");
    };
    assert_eq!(
        b0.as_ptr() as usize,
        EMIT_PTR_0.load(Ordering::SeqCst),
        "first packet triggered CoW while flush_staging was still parked in dispatch_host"
    );

    let mut out1 = poller
        .next_timeout(TIMEOUT)
        .unwrap()
        .expect("missing second packet");
    let Builtin::Bytes(b1) = out1.make_mutable_builtin().unwrap() else {
        panic!("expected Bytes packet");
    };
    assert_eq!(
        b1.as_ptr() as usize,
        EMIT_PTR_1.load(Ordering::SeqCst),
        "second packet triggered CoW on single-poller output"
    );

    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}

#[test]
fn graph_input_send_to_single_consumer_is_zero_copy() {
    init();
    let graph = Graph::from_yaml(
        r#"
executors:
  - { name: pool, type: ThreadPoolExecutor, num_threads: 2 }
nodes:
  - { name: mutator, kernel: MutateInPlaceKernel, executor: pool, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();

    for i in 0..200i64 {
        let pkt = Packet::from_bytes(vec![(i & 0xff) as u8; 64]).at(Timestamp(i));
        let orig_ptr = bytes_slice(&pkt).as_ptr() as usize;
        input.send(pkt).unwrap();
        let out = poller
            .next_timeout(TIMEOUT)
            .unwrap()
            .expect("missing output packet");
        assert_eq!(
            out.as_i64().unwrap() as usize,
            orig_ptr,
            "iteration {i}: single-consumer make_mutable copied input packet"
        );
    }

    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}

#[test]
fn pass_through_to_single_poller_is_zero_copy() {
    init();
    let graph = Graph::from_yaml(
        r#"
executors:
  - { name: pool, type: ThreadPoolExecutor, num_threads: 2 }
nodes:
  - { name: pass, kernel: PassThrough, executor: pool, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();

    for i in 0..200i64 {
        let pkt = Packet::from_bytes(vec![(i & 0xff) as u8; 64]).at(Timestamp(i));
        let orig_ptr = bytes_slice(&pkt).as_ptr() as usize;
        input.send(pkt).unwrap();
        let mut out = poller
            .next_timeout(TIMEOUT)
            .unwrap()
            .expect("missing output packet");
        let Builtin::Bytes(bytes) = out.make_mutable_builtin().unwrap() else {
            panic!("expected Bytes packet");
        };
        assert_eq!(
            bytes.as_ptr() as usize,
            orig_ptr,
            "iteration {i}: single-poller make_mutable copied forwarded packet"
        );
    }

    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}

#[test]
fn shared_fanout_pollers_still_copy_on_write() {
    init();
    let graph = common::graph_from_yaml(
        r#"
nodes:
  - { name: pass, kernel: PassThrough, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let p1 = graph.add_poller("out").unwrap();
    let p2 = graph.add_poller("out").unwrap();
    graph.start().unwrap();

    let pkt = Packet::from_bytes(vec![7u8; 32]).at(Timestamp(0));
    graph.input("in").unwrap().send(pkt).unwrap();

    let mut out1 = p1.next_timeout(TIMEOUT).unwrap().unwrap();
    let out2 = p2.next_timeout(TIMEOUT).unwrap().unwrap();
    let orig_ptr = bytes_slice(&out2).as_ptr() as usize;

    let Builtin::Bytes(b1) = out1.make_mutable_builtin().unwrap() else {
        panic!("expected Bytes packet");
    };
    assert_ne!(
        b1.as_ptr() as usize,
        orig_ptr,
        "shared packet across two pollers must copy on write"
    );
    b1[0] = 99;
    assert_eq!(bytes_slice(&out2)[0], 7);

    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}

static DROP_NEWEST_POLLER: OnceLock<Arc<Poller>> = OnceLock::new();
static DROP_NEWEST_REENTERED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn drop_newest_drop(ptr: *mut c_void) {
    if !DROP_NEWEST_POLLER
        .get()
        .expect("drop-newest poller was not installed")
        .is_empty()
    {
        DROP_NEWEST_REENTERED.store(true, Ordering::SeqCst);
    }
    drop(unsafe { Box::from_raw(ptr as *mut u8) });
}

#[test]
fn poller_drop_newest_rejection_drops_payload_after_queue_unlock() {
    init();
    let graph = common::graph_from_yaml(
        r#"
nodes:
  - { name: pass, kernel: PassThrough, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
"#,
    )
    .unwrap();
    let poller = Arc::new(
        graph
            .add_poller_with_options("out", PollerOptions::new(1, PollerOverflow::DropNewest))
            .unwrap(),
    );
    DROP_NEWEST_POLLER.set(Arc::clone(&poller)).unwrap();
    DROP_NEWEST_REENTERED.store(false, Ordering::SeqCst);
    graph.start().unwrap();

    let input = graph.input("in").unwrap();
    input.send(Packet::from_i64(0).at(Timestamp(0))).unwrap();
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();
    assert!(!poller.is_empty());

    let foreign = unsafe {
        Packet::from_foreign(
            Box::into_raw(Box::new(0u8)) as *mut c_void,
            fnv1a_type_id("lmflow.test.ZeroCopyDropNewest"),
            Some(drop_newest_drop),
        )
    }
    .at(Timestamp(1));
    input.send(foreign).unwrap();
    graph.wait_until_idle_timeout(TIMEOUT).unwrap();

    assert!(
        DROP_NEWEST_REENTERED.load(Ordering::SeqCst),
        "rejected DropNewest payload destructor did not reenter Poller::is_empty"
    );
    while poller.try_next().is_some() {}
    graph.close_all_inputs();
    graph.wait_done_timeout(TIMEOUT).unwrap();
}
