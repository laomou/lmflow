//! Deterministic conformance tests for the instance/run lifecycle split (#417).

use std::sync::Mutex;

use lmflow::{
    register_kernel, CleanupPhase, Graph, Kernel, KernelContract, KernelCtx, KernelRunner, Packet,
    Result, RunTermination, Timestamp,
};

static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn event(value: impl Into<String>) {
    EVENTS.lock().unwrap().push(value.into());
}

fn events() -> Vec<String> {
    std::mem::take(&mut *EVENTS.lock().unwrap())
}

fn termination_label(termination: &RunTermination) -> &'static str {
    match termination {
        RunTermination::Normal => "Normal",
        RunTermination::Error(_) => "Error",
        RunTermination::Cancelled => "Cancelled",
    }
}

#[derive(Default)]
struct LifecycleSource;

impl Kernel for LifecycleSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_type(0, lmflow::packet::type_id::I64);
    }

    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:initialize", ctx.node_name()));
        ctx.emit(0, Packet::from_i64(0).at(Timestamp(0)))
    }

    fn begin_run(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:begin", ctx.node_name()));
        ctx.emit(0, Packet::from_i64(1).at(Timestamp(1)))
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:process", ctx.node_name()));
        ctx.emit(0, Packet::from_i64(2).at(Timestamp(2)))?;
        ctx.source_done();
        Ok(())
    }

    fn end_run(&mut self, ctx: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        event(format!(
            "{}:end:{}",
            ctx.node_name(),
            termination_label(&termination)
        ));
        ctx.emit(0, Packet::from_i64(3).at(Timestamp(3)))
    }

    fn shutdown(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:shutdown", ctx.node_name()));
        Ok(())
    }
}

#[derive(Default)]
struct LifecycleSink;

impl Kernel for LifecycleSink {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_type(0, lmflow::packet::type_id::I64);
    }

    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:initialize", ctx.node_name()));
        Ok(())
    }

    fn begin_run(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:begin", ctx.node_name()));
        Ok(())
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:process", ctx.node_name()));
        ctx.forward(0, 0)
    }

    fn end_run(&mut self, ctx: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        event(format!(
            "{}:end:{}",
            ctx.node_name(),
            termination_label(&termination)
        ));
        Ok(())
    }

    fn shutdown(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:shutdown", ctx.node_name()));
        Ok(())
    }
}

#[test]
fn graph_runs_instance_once_and_run_callbacks_for_every_generation() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    register_kernel::<LifecycleSource>("LifecycleSource417").unwrap();
    register_kernel::<LifecycleSink>("LifecycleSink417").unwrap();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: LifecycleSource417, output_ports: ["mid"] }
  - { name: sink, kernel: LifecycleSink417, input_ports: ["mid"], output_ports: ["out"] }
output_ports: ["out"]
"#,
    )
    .unwrap();
    let poller = graph.add_poller("out").unwrap();

    for run in 0..2 {
        graph.start().unwrap();
        let mut values = Vec::new();
        while values.len() < if run == 0 { 4 } else { 3 }
            && graph.state() != lmflow::State::Terminated
        {
            while let Some(packet) = poller.next() {
                values.push(packet.as_i64().unwrap());
            }
            graph.pump_step();
        }
        while let Some(packet) = poller.next() {
            values.push(packet.as_i64().unwrap());
        }
        assert_eq!(
            values,
            if run == 0 {
                vec![0, 1, 2, 3]
            } else {
                vec![1, 2, 3]
            }
        );
        graph.wait_done().unwrap();
        if run == 0 {
            graph.reset().unwrap();
        }
    }

    let cleanup = graph.shutdown().unwrap();
    assert!(cleanup.failures.is_empty());
    drop(graph);

    assert_eq!(
        events()
            .into_iter()
            .filter(|event| !event.contains(":process"))
            .collect::<Vec<_>>(),
        vec![
            "source:initialize",
            "sink:initialize",
            "source:begin",
            "sink:begin",
            "source:end:Normal",
            "sink:end:Normal",
            "source:begin",
            "sink:begin",
            "source:end:Normal",
            "sink:end:Normal",
            "sink:shutdown",
            "source:shutdown",
        ]
    );
}

#[derive(Default)]
struct SidePacketSource {
    initialized: Option<i64>,
}

impl Kernel for SidePacketSource {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_type(0, lmflow::packet::type_id::I64);
        contract.require_side_packet("bias");
    }

    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        self.initialized = ctx.side_packet("bias").and_then(Packet::as_i64);
        ctx.emit(0, Packet::from_i64(self.initialized.unwrap()))
    }

    fn begin_run(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        assert_eq!(
            ctx.side_packet("bias").and_then(Packet::as_i64),
            self.initialized
        );
        ctx.emit(0, Packet::from_i64(self.initialized.unwrap()))
    }

    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        assert_eq!(
            ctx.side_packet("bias").and_then(Packet::as_i64),
            self.initialized
        );
        ctx.emit(0, Packet::from_i64(self.initialized.unwrap()))?;
        ctx.source_done();
        Ok(())
    }

    fn shutdown(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!(
            "{}:shutdown:bias={}",
            ctx.node_name(),
            ctx.side_packet("bias").and_then(Packet::as_i64).unwrap()
        ));
        Ok(())
    }
}

#[test]
fn side_packets_are_frozen_after_initialize_and_stay_consistent_across_reset() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    events();
    register_kernel::<SidePacketSource>("SidePacketSource417").unwrap();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: source, kernel: SidePacketSource417, output_ports: [out] }
output_ports: [out]
"#,
    )
    .unwrap();
    graph.set_side_packet("bias", Packet::from_i64(9)).unwrap();
    graph.start().unwrap();
    graph.wait_done().unwrap();
    assert!(graph.set_side_packet("bias", Packet::from_i64(10)).is_err());
    assert!(graph.set_side_packet("late", Packet::from_i64(11)).is_err());
    graph.reset().unwrap();
    assert!(graph.set_side_packet("bias", Packet::from_i64(12)).is_err());
    assert!(graph.set_side_packet("late", Packet::from_i64(13)).is_err());
    let cleanup = graph.shutdown().unwrap();
    assert!(cleanup.failures.is_empty());
    assert_eq!(events(), vec!["source:shutdown:bias=9"]);
}

#[derive(Default)]
struct InitFailure;

impl Kernel for InitFailure {
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event("failure:initialize");
        Err(ctx.fail("initialize failed"))
    }

    fn shutdown(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        event("failure:shutdown");
        Err(lmflow::Error::Kernel("shutdown failed".into()))
    }

    fn process(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        panic!("process must not run")
    }
}

#[derive(Default)]
struct InitObserver;

impl Kernel for InitObserver {
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:initialize", ctx.node_name()));
        Ok(())
    }

    fn shutdown(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:shutdown", ctx.node_name()));
        Err(lmflow::Error::Kernel("observer shutdown failed".into()))
    }

    fn process(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        panic!("process must not run")
    }
}

#[test]
fn partial_initialize_failure_is_cleaned_in_reverse_attempt_order() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    register_kernel::<InitObserver>("InitObserver417").unwrap();
    register_kernel::<InitFailure>("InitFailure417").unwrap();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: first, kernel: InitObserver417 }
  - { name: broken, kernel: InitFailure417 }
  - { name: never, kernel: InitObserver417 }
"#,
    )
    .unwrap();

    let first = graph.start().unwrap_err();
    assert!(first.to_string().contains("initialize failed"));
    let cleanup = graph.cleanup_report();
    assert_eq!(cleanup.failures.len(), 2);
    assert!(cleanup
        .failures
        .iter()
        .all(|failure| failure.phase == CleanupPhase::Shutdown));
    let retry = graph.start().unwrap_err();
    assert!(
        retry.to_string().contains("initialize failed"),
        "retry error: {retry}"
    );
    drop(graph);

    assert_eq!(
        events(),
        vec![
            "first:initialize",
            "failure:initialize",
            "failure:shutdown",
            "first:shutdown",
        ]
    );
}

#[derive(Default)]
struct BeginFailure;

impl Kernel for BeginFailure {
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:initialize", ctx.node_name()));
        Ok(())
    }

    fn begin_run(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:begin", ctx.node_name()));
        Err(ctx.fail("begin failed"))
    }

    fn end_run(&mut self, ctx: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        event(format!(
            "{}:end:{}",
            ctx.node_name(),
            termination_label(&termination)
        ));
        Err(lmflow::Error::Kernel("end failed".into()))
    }

    fn shutdown(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:shutdown", ctx.node_name()));
        Ok(())
    }

    fn process(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        panic!("process must not run")
    }
}

#[derive(Default)]
struct BeginObserver;

impl Kernel for BeginObserver {
    fn initialize(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:initialize", ctx.node_name()));
        Ok(())
    }

    fn begin_run(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:begin", ctx.node_name()));
        Ok(())
    }

    fn end_run(&mut self, ctx: &mut KernelCtx, termination: RunTermination) -> Result<()> {
        event(format!(
            "{}:end:{}",
            ctx.node_name(),
            termination_label(&termination)
        ));
        Ok(())
    }

    fn shutdown(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        event(format!("{}:shutdown", ctx.node_name()));
        Ok(())
    }

    fn process(&mut self, _ctx: &mut KernelCtx) -> Result<()> {
        panic!("process must not run")
    }
}

#[test]
fn failed_begin_run_ends_attempted_nodes_then_shuts_down_instance() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    register_kernel::<BeginObserver>("BeginObserver417").unwrap();
    register_kernel::<BeginFailure>("BeginFailure417").unwrap();
    let graph = Graph::from_yaml(
        r#"
nodes:
  - { name: first, kernel: BeginObserver417 }
  - { name: broken, kernel: BeginFailure417 }
  - { name: never, kernel: BeginObserver417 }
"#,
    )
    .unwrap();

    let error = graph.start().unwrap_err();
    assert!(error.to_string().contains("begin failed"));
    let cleanup = graph.cleanup_report();
    assert_eq!(cleanup.failures.len(), 1);
    assert_eq!(cleanup.failures[0].phase, CleanupPhase::EndRun);
    assert!(matches!(
        graph.termination(),
        Some(RunTermination::Error(_))
    ));
    assert!(graph.start().is_err());
    drop(graph);

    assert_eq!(
        events(),
        vec![
            "first:initialize",
            "broken:initialize",
            "never:initialize",
            "first:begin",
            "broken:begin",
            "broken:end:Error",
            "first:end:Error",
            "never:shutdown",
            "broken:shutdown",
            "first:shutdown",
        ]
    );
}

#[test]
fn kernel_runner_uses_the_same_lifecycle_contract() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    register_kernel::<LifecycleSource>("RunnerLifecycleSource417").unwrap();
    events();
    let mut runner = KernelRunner::new("RunnerLifecycleSource417", 0, 1).unwrap();
    runner.initialize().unwrap();
    runner.begin_run().unwrap();
    runner.process(Vec::new(), Timestamp(4)).unwrap();
    runner.end_run(RunTermination::Normal).unwrap();
    let report = runner.shutdown().unwrap();
    assert!(report.failures.is_empty());
    drop(runner);

    assert_eq!(
        events(),
        vec![
            "kernel_runner:initialize",
            "kernel_runner:begin",
            "kernel_runner:process",
            "kernel_runner:end:Normal",
            "kernel_runner:shutdown",
        ]
    );
}
