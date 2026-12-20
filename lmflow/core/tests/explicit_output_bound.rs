use lmflow::{register_kernel, Graph, Kernel, KernelContract, KernelCtx, Packet, Timestamp};
use std::sync::{Arc, Mutex, Once};

#[derive(Default)]
struct EmitAndBound;
impl Kernel for EmitAndBound {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn process(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        c.forward(0, 0)?;
        c.set_next_bound(0, Timestamp(10))
    }
}
#[derive(Default)]
struct BoundOrLaterData {
    emitted_bound: bool,
}
impl Kernel for BoundOrLaterData {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn process(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        if self.emitted_bound {
            c.emit(0, Packet::from_i64(42).at(Timestamp(20)))?;
        } else {
            c.set_next_bound(0, Timestamp(10))?;
            self.emitted_bound = true;
        }
        Ok(())
    }
}
#[derive(Default)]
struct BoundThenStaleData {
    published_bound: bool,
}
impl Kernel for BoundThenStaleData {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn process(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        if self.published_bound {
            c.emit(0, Packet::from_i64(9).at(Timestamp(9)))?;
        } else {
            c.set_next_bound(0, Timestamp(10))?;
            self.published_bound = true;
        }
        Ok(())
    }
}
#[derive(Default)]
struct AttemptExplicitDone;
impl Kernel for AttemptExplicitDone {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.output_any(0);
    }
    fn process(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        assert!(c.set_next_bound(0, Timestamp::done()).is_err());
        c.forward(0, 0)
    }
}
#[derive(Default)]
struct Join;
impl Kernel for Join {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        c.input_any(1);
        c.output_any(0);
    }
    fn process(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        c.emit(0, Packet::from_i64(42))
    }
}
fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<EmitAndBound>("EmitAndBound").unwrap();
        register_kernel::<BoundOrLaterData>("BoundOrLaterData").unwrap();
        register_kernel::<BoundThenStaleData>("BoundThenStaleData").unwrap();
        register_kernel::<AttemptExplicitDone>("AttemptExplicitDone").unwrap();
        register_kernel::<Join>("BoundJoin").unwrap();
    });
}
fn drain(poller: &lmflow::Poller) -> Vec<(bool, i64)> {
    let mut events = vec![];
    while let Some(p) = poller.try_next() {
        events.push((p.is_empty(), p.timestamp().0));
    }
    events
}
#[test]
fn data_then_explicit_bound_reaches_pollers_and_observers_monotonically() {
    register();
    // The explicit bound advances, equals, or duplicates the implicit data bound.
    for ts in [0, 9] {
        let graph = Graph::from_yaml(
            "executors: [{name: host, type: DelegatingExecutor}]
nodes: [{kernel: EmitAndBound, executor: host, input_ports: [in], output_ports: [out]}]
input_ports: [in]
output_ports: [out]",
        )
        .unwrap();
        let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
        let ordinary = graph.add_poller("out").unwrap();
        let seen = Arc::new(Mutex::new(vec![]));
        let callback_seen = seen.clone();
        graph
            .observe_with_timestamp_bounds("out", move |p| {
                callback_seen
                    .lock()
                    .unwrap()
                    .push((p.is_empty(), p.timestamp().0));
            })
            .unwrap();
        graph.start().unwrap();
        graph
            .input("in")
            .unwrap()
            .send(Packet::from_i64(7).at(Timestamp(ts)))
            .unwrap();
        while graph.pump_step() {}
        let mut expected = vec![(false, ts), (true, ts + 1)];
        if ts < 9 {
            expected.push((true, 10));
        }
        assert_eq!(drain(&poller), expected);
        assert_eq!(*seen.lock().unwrap(), expected);
        assert_eq!(drain(&ordinary), vec![(false, ts)]);
        graph.close_all_inputs();
        graph.wait_done().unwrap();
        assert_eq!(drain(&poller), vec![(true, Timestamp::done().0)]);
    }
}
#[test]
fn explicit_bound_unblocks_join_before_producer_input_closes() {
    register();
    let graph = Graph::from_yaml(
        "executors: [{name: host, type: DelegatingExecutor}]
nodes:
  - {kernel: EmitAndBound, executor: host, input_ports: [left], output_ports: [middle]}
  - {kernel: BoundJoin, executor: host, input_ports: [middle, right], output_ports: [out]}
input_ports: [left, right]
output_ports: [out]",
    )
    .unwrap();
    let output = graph.add_poller("out").unwrap();
    graph.start().unwrap();
    graph
        .input("left")
        .unwrap()
        .send(Packet::from_i64(0).at(Timestamp(0)))
        .unwrap();
    graph
        .input("right")
        .unwrap()
        .send(Packet::from_i64(5).at(Timestamp(5)))
        .unwrap();
    graph.close_input("right").unwrap();
    while graph.pump_step() {}
    assert_eq!(drain(&output), vec![(false, 0), (false, 5)]);
    graph.close_input("left").unwrap();
    graph.wait_done().unwrap();
    assert!(drain(&output).is_empty());
}

#[test]
fn explicit_bound_does_not_lose_a_later_legal_packet() {
    register();
    let graph = Graph::from_yaml(
        "executors: [{name: host, type: DelegatingExecutor}]
nodes: [{kernel: BoundOrLaterData, executor: host, input_ports: [in], output_ports: [out]}]
input_ports: [in]
output_ports: [out]",
    )
    .unwrap();
    let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();
    input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
    input.send(Packet::from_i64(2).at(Timestamp(1))).unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();

    assert_eq!(
        drain(&poller),
        vec![
            (true, 10),
            (false, 20),
            (true, 21),
            (true, Timestamp::done().0),
        ]
    );
}

#[test]
fn data_behind_a_previously_published_bound_is_rejected_before_delivery() {
    register();
    let graph = Graph::from_yaml(
        "executors: [{name: host, type: DelegatingExecutor}]\n\
         nodes: [{kernel: BoundThenStaleData, executor: host, input_ports: [in], output_ports: [out]}]\n\
         input_ports: [in]\n\
         output_ports: [out]",
    )
    .unwrap();
    let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
    let ordinary = graph.add_poller("out").unwrap();
    let observed = Arc::new(Mutex::new(vec![]));
    let callback_seen = observed.clone();
    graph
        .observe_with_timestamp_bounds("out", move |p| {
            callback_seen
                .lock()
                .unwrap()
                .push((p.is_empty(), p.timestamp().0));
        })
        .unwrap();
    graph.start().unwrap();
    let input = graph.input("in").unwrap();
    input.send(Packet::from_i64(0).at(Timestamp(0))).unwrap();
    input.send(Packet::from_i64(1).at(Timestamp(1))).unwrap();
    graph.close_all_inputs();

    let error = graph.wait_done().unwrap_err().to_string();
    assert!(
        error.contains("emitted timestamp 9 behind published bound 10"),
        "unexpected graph error: {error}"
    );
    assert!(drain(&ordinary).is_empty(), "stale data reached poller");
    let events = drain(&poller);
    assert!(
        events.iter().all(|(empty, _)| *empty),
        "stale data reached timestamp poller: {events:?}"
    );
    assert!(
        observed.lock().unwrap().iter().all(|(empty, _)| *empty),
        "stale data reached observer"
    );
}

#[test]
fn kernel_cannot_publish_done_before_the_output_edge_actually_closes() {
    register();
    let graph = Graph::from_yaml(
        "executors: [{name: host, type: DelegatingExecutor}]
nodes: [{kernel: AttemptExplicitDone, executor: host, input_ports: [in], output_ports: [out]}]
input_ports: [in]
output_ports: [out]",
    )
    .unwrap();
    let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(7).at(Timestamp(0)))
        .unwrap();
    graph.close_all_inputs();
    graph.wait_done().unwrap();

    assert_eq!(
        drain(&poller),
        vec![(false, 0), (true, 1), (true, Timestamp::done().0),]
    );
}

#[test]
fn bound_below_data_staged_in_the_same_invocation_is_rejected() {
    register();
    let graph = Graph::from_yaml(
        "executors: [{name: host, type: DelegatingExecutor}]
nodes: [{kernel: EmitAndBound, executor: host, input_ports: [in], output_ports: [out]}]
input_ports: [in]
output_ports: [out]",
    )
    .unwrap();
    graph.start().unwrap();
    graph
        .input("in")
        .unwrap()
        .send(Packet::from_i64(7).at(Timestamp(20)))
        .unwrap();
    let error = graph
        .wait_done_timeout(std::time::Duration::from_secs(5))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("precedes last emitted packet timestamp 20"),
        "{error}"
    );
}
