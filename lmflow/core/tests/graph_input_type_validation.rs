//! Graph-input type validation must run before timestamp history and host dispatch.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use lmflow::packet::{fnv1a_type_id, register_type_descriptor, type_id};
use lmflow::{Graph, Packet, Timestamp};

struct DropCounter(Arc<AtomicUsize>);

unsafe extern "C" fn drop_counter(pointer: *mut std::ffi::c_void) {
    let counter = unsafe { Box::from_raw(pointer as *mut DropCounter) };
    counter.0.fetch_add(1, Ordering::SeqCst);
}

fn foreign_packet(id: u64, timestamp: i64, drops: &Arc<AtomicUsize>) -> Packet {
    let pointer = Box::into_raw(Box::new(DropCounter(Arc::clone(drops)))) as *mut std::ffi::c_void;
    unsafe { Packet::from_foreign(pointer, id, Some(drop_counter)) }.at(Timestamp(timestamp))
}

#[test]
fn graph_input_rejects_invalid_types_before_timestamp_commit_and_host_dispatch() {
    // The same edge is both graph input and graph output, so there is no internal
    // consumer that could accidentally provide the validation instead.
    let graph = Graph::from_yaml("nodes: []\ninput_ports: [in]\noutput_ports: [in]\n").unwrap();
    let poller = graph.add_poller("in").unwrap();
    let observed = Arc::new(AtomicUsize::new(0));
    let observer_count = Arc::clone(&observed);
    graph
        .observe("in", move |_| {
            observer_count.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
    graph.start().unwrap();

    let drops = Arc::new(AtomicUsize::new(0));
    for (id, expected) in [
        (type_id::HOST_OBJECT, "LMFLOW_TYPE_HOST_OBJECT"),
        (8, "reserved"),
        (15, "reserved"),
        (0xdead_beef, "unregistered custom type id"),
    ] {
        let error = graph
            .input("in")
            .unwrap()
            .send(foreign_packet(id, 0, &drops))
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("graph input port `in` carries an invalid type"),
            "{message}"
        );
        assert!(message.contains(expected), "{message}");
    }
    assert_eq!(drops.load(Ordering::SeqCst), 4, "rejected packets leak");
    assert_eq!(observed.load(Ordering::SeqCst), 0);
    assert!(poller.try_next().is_none());

    // Rejected packets must not advance timestamp history. NONE and every built-in
    // type remain valid on a dynamically typed graph edge.
    for id in type_id::NONE..=type_id::BUFFER {
        graph
            .input("in")
            .unwrap()
            .send(foreign_packet(id, id as i64, &drops))
            .unwrap();
        let packet = poller.next().unwrap();
        assert_eq!(packet.type_id(), id);
        drop(packet);
    }
    assert_eq!(observed.load(Ordering::SeqCst), 7);

    let custom_name = "lmflow.test.GraphInputValidCustom";
    let custom_id = fnv1a_type_id(custom_name);
    register_type_descriptor(
        custom_id,
        custom_name,
        std::mem::size_of::<DropCounter>(),
        std::mem::align_of::<DropCounter>(),
    )
    .unwrap();
    graph
        .input("in")
        .unwrap()
        .send(foreign_packet(custom_id, 7, &drops))
        .unwrap();
    let packet = poller.next().unwrap();
    assert_eq!(packet.type_id(), custom_id);
    drop(packet);

    assert_eq!(observed.load(Ordering::SeqCst), 8);
    assert_eq!(drops.load(Ordering::SeqCst), 12);
    graph.close_all_inputs();
    graph.wait_done().unwrap();
}
