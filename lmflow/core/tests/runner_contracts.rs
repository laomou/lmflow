use lmflow::ffi::{
    borrow_packet, lmflow_packet_clone, lmflow_packet_drop, own_packet, LMFlowPacket,
};
use lmflow::{register_kernel, Kernel, KernelContract, KernelCtx, KernelRunner, Packet, Timestamp};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};

#[derive(Default)]
struct ArityProbe;

static ARITY_INITIALIZES: AtomicUsize = AtomicUsize::new(0);
static ARITY_BEGINS: AtomicUsize = AtomicUsize::new(0);
static ARITY_PROCESSES: AtomicUsize = AtomicUsize::new(0);

impl Kernel for ArityProbe {
    fn initialize(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        ARITY_INITIALIZES.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn begin_run(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        ARITY_BEGINS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        ARITY_PROCESSES.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn process_validates_input_arity_before_initialize_or_begin_run() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<ArityProbe>("RunnerArityProbe").unwrap());
    ARITY_INITIALIZES.store(0, Ordering::SeqCst);
    ARITY_BEGINS.store(0, Ordering::SeqCst);
    ARITY_PROCESSES.store(0, Ordering::SeqCst);

    let mut runner = KernelRunner::new("RunnerArityProbe", 1, 0).unwrap();
    let error = runner
        .process(Vec::new(), Timestamp(0))
        .unwrap_err()
        .to_string();
    assert!(error.contains("expected 1 inputs, got 0"), "{error}");
    assert_eq!(ARITY_INITIALIZES.load(Ordering::SeqCst), 0);
    assert_eq!(ARITY_BEGINS.load(Ordering::SeqCst), 0);
    assert_eq!(ARITY_PROCESSES.load(Ordering::SeqCst), 0);
    assert_eq!(runner.termination(), None);

    runner
        .process(vec![Some(Packet::empty().at(Timestamp(0)))], Timestamp(0))
        .unwrap();
    assert_eq!(ARITY_INITIALIZES.load(Ordering::SeqCst), 1);
    assert_eq!(ARITY_BEGINS.load(Ordering::SeqCst), 1);
    assert_eq!(ARITY_PROCESSES.load(Ordering::SeqCst), 1);
}

struct LifecycleState {
    initializes: AtomicUsize,
    shutdowns: AtomicUsize,
    fail_initialize: bool,
    shutdown_saw_side_packet: AtomicUsize,
}

impl LifecycleState {
    fn new(fail_initialize: bool) -> Arc<Self> {
        Arc::new(Self {
            initializes: AtomicUsize::new(0),
            shutdowns: AtomicUsize::new(0),
            fail_initialize,
            shutdown_saw_side_packet: AtomicUsize::new(0),
        })
    }
}

#[derive(Default)]
struct LifecycleProbe {
    state: Option<Arc<LifecycleState>>,
}

impl Kernel for LifecycleProbe {
    fn get_contract(contract: &mut KernelContract) {
        contract.require_side_packet("state");
    }

    fn initialize(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        let state = context
            .side_packet("state")
            .and_then(Packet::get::<Arc<LifecycleState>>)
            .cloned()
            .unwrap();
        state.initializes.fetch_add(1, Ordering::SeqCst);
        self.state = Some(state);
        if self.state.as_ref().unwrap().fail_initialize {
            return Err(context.fail("initialize failed"));
        }
        Ok(())
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        let state = self.state.as_ref().unwrap();
        state.shutdowns.fetch_add(1, Ordering::SeqCst);
        state.shutdown_saw_side_packet.store(
            usize::from(context.side_packet("state").is_some()),
            Ordering::SeqCst,
        );
        Ok(())
    }
}

static SKIPPED_INITIALIZES: AtomicUsize = AtomicUsize::new(0);
static SKIPPED_SHUTDOWNS: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct RequiredLifecycleProbe;

impl Kernel for RequiredLifecycleProbe {
    fn get_contract(contract: &mut KernelContract) {
        contract.require_side_packet("required");
    }

    fn initialize(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        SKIPPED_INITIALIZES.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        SKIPPED_SHUTDOWNS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn shutdown_is_owed_only_after_an_initialize_attempt_and_exactly_once() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_kernel::<LifecycleProbe>("RunnerLifecycleProbe").unwrap();
        register_kernel::<RequiredLifecycleProbe>("RunnerRequiredLifecycleProbe").unwrap();
    });

    // Dropping before Initialize must destroy the instance without Shutdown.
    SKIPPED_INITIALIZES.store(0, Ordering::SeqCst);
    SKIPPED_SHUTDOWNS.store(0, Ordering::SeqCst);
    drop(KernelRunner::new("RunnerRequiredLifecycleProbe", 0, 0).unwrap());
    assert_eq!(SKIPPED_INITIALIZES.load(Ordering::SeqCst), 0);
    assert_eq!(SKIPPED_SHUTDOWNS.load(Ordering::SeqCst), 0);

    // A missing required side packet prevents the attempt itself.
    let mut missing = KernelRunner::new("RunnerRequiredLifecycleProbe", 0, 0).unwrap();
    assert!(missing.initialize().is_err());
    drop(missing);
    assert_eq!(SKIPPED_INITIALIZES.load(Ordering::SeqCst), 0);
    assert_eq!(SKIPPED_SHUTDOWNS.load(Ordering::SeqCst), 0);

    // A failing Initialize still acquires the one Shutdown obligation.
    let failed_state = LifecycleState::new(true);
    let mut failed = KernelRunner::new("RunnerLifecycleProbe", 0, 0).unwrap();
    failed
        .set_side_packet("state", Packet::new(failed_state.clone()))
        .unwrap();
    assert!(failed
        .initialize()
        .unwrap_err()
        .to_string()
        .contains("initialize failed"));
    assert_eq!(failed_state.initializes.load(Ordering::SeqCst), 1);
    assert_eq!(failed_state.shutdowns.load(Ordering::SeqCst), 1);
    failed.shutdown().unwrap();
    drop(failed);
    assert_eq!(failed_state.shutdowns.load(Ordering::SeqCst), 1);

    // Side packets remain readable after the reset immediately before Shutdown.
    let state = LifecycleState::new(false);
    let mut runner = KernelRunner::new("RunnerLifecycleProbe", 0, 0).unwrap();
    runner
        .set_side_packet("state", Packet::new(state.clone()).at(Timestamp(0)))
        .unwrap();
    runner.initialize().unwrap();
    runner.shutdown().unwrap();
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(state.initializes.load(Ordering::SeqCst), 1);
    assert_eq!(state.shutdowns.load(Ordering::SeqCst), 1);
    assert_eq!(state.shutdown_saw_side_packet.load(Ordering::SeqCst), 1);
}

#[derive(Default)]
struct NoopProbe;

impl Kernel for NoopProbe {
    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[test]
fn explicit_shutdown_releases_pending_inputs_while_runner_is_alive() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<NoopProbe>("RunnerPendingReleaseProbe").unwrap());
    let mut runner = KernelRunner::new("RunnerPendingReleaseProbe", 1, 0).unwrap();
    runner.initialize().unwrap();
    let payload = Arc::new(vec![1u8; 16]);
    let weak = Arc::downgrade(&payload);
    runner.add_input(0, Packet::new(payload)).unwrap();
    assert!(weak.upgrade().is_some());
    runner.shutdown().unwrap();
    assert!(
        weak.upgrade().is_none(),
        "shutdown retained a pending input"
    );
}

#[test]
fn post_shutdown_packet_and_options_mutations_are_state_errors() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<NoopProbe>("RunnerPostShutdownProbe").unwrap());
    let mut runner = KernelRunner::new("RunnerPostShutdownProbe", 1, 0).unwrap();
    runner.initialize().unwrap();
    runner.shutdown().unwrap();

    let input_payload = Arc::new(vec![2u8; 16]);
    let input_weak = Arc::downgrade(&input_payload);
    assert!(matches!(
        runner.add_input(0, Packet::new(input_payload)),
        Err(lmflow::Error::State(_))
    ));
    assert!(input_weak.upgrade().is_none());

    let side_payload = Arc::new(vec![3u8; 16]);
    let side_weak = Arc::downgrade(&side_payload);
    assert!(matches!(
        runner.set_side_packet("late", Packet::new(side_payload)),
        Err(lmflow::Error::State(_))
    ));
    assert!(side_weak.upgrade().is_none());
    assert!(matches!(
        runner.set_options_json("{}"),
        Err(lmflow::Error::State(_))
    ));
    runner.shutdown().unwrap();
}

#[derive(Default)]
struct TimestampState {
    calls: Mutex<Vec<(i64, i64)>>,
}

#[derive(Default)]
struct TimestampProbe {
    state: Option<Arc<TimestampState>>,
}

impl Kernel for TimestampProbe {
    fn get_contract(contract: &mut KernelContract) {
        contract.require_side_packet("state");
    }

    fn initialize(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        self.state = Some(
            context
                .side_packet("state")
                .and_then(Packet::get::<Arc<TimestampState>>)
                .cloned()
                .unwrap(),
        );
        Ok(())
    }

    fn process(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        self.state.as_ref().unwrap().calls.lock().unwrap().push((
            context.input_timestamp().0,
            context.input(0).unwrap().timestamp().0,
        ));
        Ok(())
    }
}

fn timestamp_runner() -> (KernelRunner, Arc<TimestampState>) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<TimestampProbe>("RunnerTimestampProbe").unwrap());
    let state = Arc::new(TimestampState::default());
    let mut runner = KernelRunner::new("RunnerTimestampProbe", 1, 0).unwrap();
    runner
        .set_side_packet("state", Packet::new(state.clone()))
        .unwrap();
    (runner, state)
}

#[test]
fn process_rejects_invalid_call_and_packet_timestamps_before_callback() {
    for timestamp in [i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX] {
        let (mut runner, state) = timestamp_runner();
        let error = runner
            .process(vec![Some(Packet::from_i64(1))], Timestamp(timestamp))
            .unwrap_err()
            .to_string();
        assert!(error.contains("timestamp"), "{error}");
        assert!(state.calls.lock().unwrap().is_empty());
    }

    for timestamp in [i64::MIN + 1, i64::MAX - 1, i64::MAX] {
        let (mut runner, state) = timestamp_runner();
        let error = runner
            .process(
                vec![Some(Packet::from_i64(1).at(Timestamp(timestamp)))],
                Timestamp(0),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("timestamp"), "{error}");
        assert!(state.calls.lock().unwrap().is_empty());
    }

    // Empty packets are not exempt from timestamp validation.
    let (mut runner, state) = timestamp_runner();
    assert!(runner
        .process(
            vec![Some(Packet::empty().at(Timestamp(i64::MIN + 1)))],
            Timestamp(0),
        )
        .is_err());
    assert!(state.calls.lock().unwrap().is_empty());

    // Rejection consumes and releases the supplied packet.
    let (mut runner, state) = timestamp_runner();
    let payload = Arc::new(vec![9u8; 8]);
    let weak = Arc::downgrade(&payload);
    assert!(runner
        .process(
            vec![Some(Packet::new(payload).at(Timestamp(i64::MAX)))],
            Timestamp(0),
        )
        .is_err());
    assert!(weak.upgrade().is_none());
    assert!(state.calls.lock().unwrap().is_empty());
}

#[test]
fn process_accepts_legal_sentinels_inherits_unset_and_preserves_explicit_timestamps() {
    for timestamp in [i64::MIN + 2, i64::MIN + 3, 0, i64::MAX - 3, i64::MAX - 2] {
        let (mut runner, state) = timestamp_runner();
        runner
            .process(vec![Some(Packet::from_i64(1))], Timestamp(timestamp))
            .unwrap();
        assert_eq!(*state.calls.lock().unwrap(), vec![(timestamp, timestamp)]);
    }

    let (mut runner, state) = timestamp_runner();
    runner
        .process(
            vec![Some(Packet::from_i64(1).at(Timestamp(i64::MAX - 2)))],
            Timestamp(i64::MIN + 2),
        )
        .unwrap();
    assert_eq!(
        *state.calls.lock().unwrap(),
        vec![(i64::MIN + 2, i64::MAX - 2)]
    );

    // Timestamps need not be monotonic within a run.
    let (mut runner, state) = timestamp_runner();
    for timestamp in [i64::MAX - 3, i64::MIN + 3] {
        runner
            .process(vec![Some(Packet::from_i64(1))], Timestamp(timestamp))
            .unwrap();
    }
    assert_eq!(
        *state.calls.lock().unwrap(),
        vec![(i64::MAX - 3, i64::MAX - 3), (i64::MIN + 3, i64::MIN + 3)]
    );
}

#[derive(Default)]
struct EmptyOutputProbe;

impl Kernel for EmptyOutputProbe {
    fn initialize(&mut self, context: &mut KernelCtx) -> lmflow::Result<()> {
        context.emit(0, Packet::empty().at(Timestamp(77)))
    }

    fn process(&mut self, _context: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[test]
fn clone_preserves_structurally_empty_borrowed_and_owned_packets() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<EmptyOutputProbe>("RunnerEmptyOutputProbe").unwrap());

    let borrowed_packet = Packet::empty().at(Timestamp(123));
    let borrowed = borrow_packet(&borrowed_packet);
    let mut clone = unsafe { lmflow_packet_clone(&borrowed) };
    assert_eq!(clone.timestamp, 123);
    assert!(clone.owner.is_null() && clone.payload.is_null() && clone.drop_fn.is_none());
    unsafe { lmflow_packet_drop(&mut clone) };
    assert_eq!(borrowed_packet.timestamp(), Timestamp(123));

    let mut runner = KernelRunner::new("RunnerEmptyOutputProbe", 0, 1).unwrap();
    runner.initialize().unwrap();
    let output = runner.try_output(0).unwrap().unwrap();
    assert_eq!(output.timestamp(), Timestamp(77));
    let mut owned = own_packet(output);
    let mut clone = unsafe { lmflow_packet_clone(&owned) };
    assert_eq!(clone.timestamp, 77);
    assert!(clone.owner.is_null() && clone.payload.is_null() && clone.drop_fn.is_none());
    unsafe {
        lmflow_packet_drop(&mut clone);
        lmflow_packet_drop(&mut owned);
    }
}

#[test]
fn clone_still_rejects_ownerless_non_empty_foreign_packets() {
    let payload = std::ptr::dangling_mut::<std::ffi::c_void>();
    let foreign = LMFlowPacket {
        payload,
        type_id: lmflow::packet::type_id::I64,
        timestamp: 123,
        ..LMFlowPacket::default()
    };
    let clone = unsafe { lmflow_packet_clone(&foreign) };
    assert!(clone.owner.is_null() && clone.payload.is_null() && clone.drop_fn.is_none());
    assert_eq!(clone.timestamp, Timestamp::unset().0);
    assert_eq!(foreign.payload, payload);
    assert_eq!(foreign.timestamp, 123);
}
