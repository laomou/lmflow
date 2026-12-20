use lmflow::{
    register_kernel, Kernel, KernelContract, KernelCtx, KernelRunner, Packet, RunTermination,
    Timestamp,
};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex, Once,
};

#[derive(Default)]
struct RunnerScale {
    factor: i64,
}

impl Kernel for RunnerScale {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_type(0, lmflow::packet::type_id::I64);
        contract.output_type(0, lmflow::packet::type_id::I64);
        contract.require_side_packet("bias");
    }

    fn begin_run(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        self.factor = context.option_i64("factor", 1);
        Ok(())
    }

    fn process(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        let value = context.input(0).and_then(Packet::as_i64).unwrap();
        let bias = context
            .side_packet("bias")
            .and_then(Packet::as_i64)
            .unwrap();
        context.emit(0, Packet::from_i64(value * self.factor + bias))
    }
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<RunnerScale>("RunnerScale").unwrap());
}

#[test]
fn directly_drives_rust_kernel_lifecycle() {
    register();
    let mut runner = KernelRunner::new("RunnerScale", 1, 1).unwrap();
    runner.set_options_json(r#"{"factor":3}"#).unwrap();
    runner.set_side_packet("bias", Packet::from_i64(2)).unwrap();
    runner
        .add_input(0, Packet::from_i64(7).at(Timestamp(11)))
        .unwrap();
    runner.process_pending(Timestamp(11)).unwrap();

    let output = runner.try_output(0).unwrap().unwrap();
    assert_eq!(output.as_i64(), Some(23));
    assert_eq!(output.timestamp(), Timestamp(11));
    assert!(runner.try_output(0).unwrap().is_none());
    runner.end_run(lmflow::RunTermination::Normal).unwrap();
}

#[test]
fn required_side_packet_is_checked_without_a_graph() {
    register();
    let mut runner = KernelRunner::new("RunnerScale", 1, 1).unwrap();
    let error = runner.initialize().unwrap_err().to_string();
    assert!(error.contains("bias"), "{error}");
}

#[test]
fn duplicate_pending_input_is_rejected() {
    register();
    let mut runner = KernelRunner::new("RunnerScale", 1, 1).unwrap();
    runner.add_input(0, Packet::from_i64(1)).unwrap();
    let error = runner
        .add_input(0, Packet::from_i64(2))
        .unwrap_err()
        .to_string();
    assert!(error.contains("already has a packet"), "{error}");
}

#[derive(Default)]
struct RepeatedRunner;

impl Kernel for RepeatedRunner {
    fn process(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        context.forward(0, 0)?;
        context.emit(1, Packet::from_i64(2))
    }

    fn end_run(
        &mut self,
        context: &mut KernelCtx,
        _termination: lmflow::RunTermination,
    ) -> lmflow::Result<()> {
        context.emit(1, Packet::from_i64(99).at(Timestamp::post_stream()))
    }
}

#[test]
fn output_ports_survive_processing_close_and_reopen() {
    register_kernel::<RepeatedRunner>("RepeatedRunner").unwrap();
    let mut runner = KernelRunner::new("RepeatedRunner", 1, 2).unwrap();
    for cycle in 0..2 {
        for round in 0..3 {
            let value = cycle * 3 + round;
            if round == 0 {
                runner.process(vec![Some(Packet::from_i64(value))], Timestamp(value))
            } else {
                runner.add_input(0, Packet::from_i64(value)).unwrap();
                runner.process_pending(Timestamp(value))
            }
            .unwrap();
            assert_eq!(runner.try_output(0).unwrap().unwrap().as_i64(), Some(value));
            assert_eq!(runner.try_output(1).unwrap().unwrap().as_i64(), Some(2));
        }
        runner.end_run(lmflow::RunTermination::Normal).unwrap();
        assert!(runner.try_output(0).unwrap().is_none());
        assert_eq!(runner.try_output(1).unwrap().unwrap().as_i64(), Some(99));
        runner.end_run(lmflow::RunTermination::Normal).unwrap();
        assert!(runner.try_output(0).unwrap().is_none());
        assert!(runner.try_output(1).unwrap().is_none());
    }
}

#[derive(Default)]
struct RunResetState {
    fail_next_end: AtomicBool,
    ends: Mutex<Vec<RunTermination>>,
}

#[derive(Default)]
struct RunResetProbe {
    state: Option<Arc<RunResetState>>,
}

impl Kernel for RunResetProbe {
    fn get_contract(contract: &mut KernelContract) {
        contract.require_side_packet("state");
    }

    fn initialize(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        self.state = Some(
            context
                .side_packet("state")
                .unwrap()
                .get::<Arc<RunResetState>>()
                .unwrap()
                .clone(),
        );
        Ok(())
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }

    fn end_run(
        &mut self,
        context: &mut KernelCtx,
        termination: RunTermination,
    ) -> lmflow::Result<()> {
        let state = self.state.as_ref().unwrap();
        state.ends.lock().unwrap().push(termination);
        if state.fail_next_end.swap(false, Ordering::SeqCst) {
            return Err(context.fail("end cleanup failed"));
        }
        Ok(())
    }
}

#[test]
fn shared_run_state_is_reset_before_each_new_run() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<RunResetProbe>("RunResetProbe").unwrap());

    let state = Arc::new(RunResetState::default());
    let mut runner = KernelRunner::new("RunResetProbe", 0, 0).unwrap();
    runner
        .set_side_packet("state", Packet::new(state.clone()))
        .unwrap();

    let terminations = [
        RunTermination::Normal,
        RunTermination::Error(lmflow::Error::Kernel("second run error".into())),
        RunTermination::Cancelled,
        RunTermination::Normal,
    ];
    for (run, termination) in terminations.iter().cloned().enumerate() {
        runner.begin_run().unwrap();
        assert_eq!(runner.termination(), None, "run {run}");
        assert!(runner.cleanup_report().is_empty(), "run {run}");

        let fails_cleanup = matches!(termination, RunTermination::Cancelled);
        if fails_cleanup {
            state.fail_next_end.store(true, Ordering::SeqCst);
        }
        let result = runner.end_run(termination.clone());
        if fails_cleanup {
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("end cleanup failed"));
            let report = runner.cleanup_report();
            assert_eq!(report.failures.len(), 1);
            assert_eq!(report.failures[0].phase, lmflow::CleanupPhase::EndRun);
        } else {
            result.unwrap();
        }
        assert_eq!(runner.termination(), Some(termination.clone()));
        assert_eq!(
            state.ends.lock().unwrap().last().cloned(),
            Some(termination.clone())
        );

        // A later claim cannot replace the first termination or invoke EndRun again.
        runner
            .end_run(RunTermination::Error(lmflow::Error::Kernel(
                "late error".into(),
            )))
            .unwrap();
        assert_eq!(runner.termination(), Some(termination));
    }
    assert_eq!(state.ends.lock().unwrap().len(), terminations.len());
}

#[derive(Default)]
struct BeginFailureState {
    begins: AtomicUsize,
    ends: AtomicUsize,
    shutdowns: AtomicUsize,
    resource_acquired: AtomicBool,
    end_saw_resource: AtomicBool,
    shutdown_saw_resource: AtomicBool,
    end_termination: Mutex<Option<RunTermination>>,
}

#[derive(Default)]
struct BeginFailureProbe {
    state: Option<Arc<BeginFailureState>>,
}

impl Kernel for BeginFailureProbe {
    fn get_contract(contract: &mut KernelContract) {
        contract.require_side_packet("state");
        contract.output_type(0, lmflow::packet::type_id::I64);
    }

    fn initialize(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        self.state = Some(
            context
                .side_packet("state")
                .unwrap()
                .get::<Arc<BeginFailureState>>()
                .unwrap()
                .clone(),
        );
        Ok(())
    }

    fn begin_run(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        let state = self.state.as_ref().unwrap();
        state.begins.fetch_add(1, Ordering::SeqCst);
        state.resource_acquired.store(true, Ordering::SeqCst);
        if context.option_bool("fail_begin", false) {
            return Err(context.fail("begin failed"));
        }
        if context.option_bool("invalid_output", false) {
            return context.emit(0, Packet::from_f64(1.0));
        }
        Ok(())
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }

    fn end_run(
        &mut self,
        context: &mut KernelCtx,
        termination: RunTermination,
    ) -> lmflow::Result<()> {
        let state = self.state.as_ref().unwrap();
        state.ends.fetch_add(1, Ordering::SeqCst);
        state.end_saw_resource.store(
            state.resource_acquired.load(Ordering::SeqCst),
            Ordering::SeqCst,
        );
        state.resource_acquired.store(false, Ordering::SeqCst);
        *state.end_termination.lock().unwrap() = Some(termination);
        Err(context.fail("end cleanup failed"))
    }

    fn shutdown(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        let state = self.state.as_ref().unwrap();
        state.shutdowns.fetch_add(1, Ordering::SeqCst);
        state.shutdown_saw_resource.store(
            state.resource_acquired.load(Ordering::SeqCst),
            Ordering::SeqCst,
        );
        Ok(())
    }
}

fn assert_failed_begin_run_contract(options: &str, expected_primary: &str) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<BeginFailureProbe>("BeginFailureProbe").unwrap());

    let state = Arc::new(BeginFailureState::default());
    let mut runner = KernelRunner::new("BeginFailureProbe", 0, 1).unwrap();
    runner
        .set_side_packet("state", Packet::new(state.clone()))
        .unwrap();
    runner.set_options_json(options).unwrap();

    let primary = runner.begin_run().unwrap_err().to_string();
    assert!(primary.contains(expected_primary), "primary: {primary}");
    assert_eq!(state.begins.load(Ordering::SeqCst), 1);
    assert_eq!(state.ends.load(Ordering::SeqCst), 1);
    assert_eq!(state.shutdowns.load(Ordering::SeqCst), 1);
    assert!(state.end_saw_resource.load(Ordering::SeqCst));
    assert!(!state.shutdown_saw_resource.load(Ordering::SeqCst));
    assert!(!state.resource_acquired.load(Ordering::SeqCst));

    let termination = runner.termination().unwrap();
    assert!(
        matches!(&termination, RunTermination::Error(error) if error.to_string().contains(expected_primary))
    );
    assert_eq!(
        *state.end_termination.lock().unwrap(),
        Some(termination),
        "EndRun must receive the primary BeginRun error"
    );
    let cleanup = runner.cleanup_report();
    assert_eq!(cleanup.failures.len(), 1);
    assert_eq!(cleanup.failures[0].phase, lmflow::CleanupPhase::EndRun);
    assert!(cleanup.failures[0]
        .error
        .to_string()
        .contains("end cleanup failed"));

    // A failed BeginRun is fatal for the instance; retries and drop add no callbacks.
    assert_eq!(runner.begin_run().unwrap_err().to_string(), primary);
    runner.end_run(RunTermination::Normal).unwrap();
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(state.begins.load(Ordering::SeqCst), 1);
    assert_eq!(state.ends.load(Ordering::SeqCst), 1);
    assert_eq!(state.shutdowns.load(Ordering::SeqCst), 1);
}

#[test]
fn failed_begin_run_callback_still_receives_one_end_run_then_shutdown() {
    assert_failed_begin_run_contract(r#"{"fail_begin":true}"#, "begin failed");
}

#[test]
fn failed_begin_run_output_validation_still_receives_one_end_run_then_shutdown() {
    assert_failed_begin_run_contract(r#"{"invalid_output":true}"#, "type mismatch");
}
