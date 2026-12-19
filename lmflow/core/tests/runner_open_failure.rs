use lmflow::{register_kernel, Kernel, KernelContract, KernelCtx, KernelRunner, Packet, Timestamp};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Once,
};
#[derive(Default)]
struct Counts {
    opens: AtomicUsize,
    processes: AtomicUsize,
    closes: AtomicUsize,
    shutdowns: AtomicUsize,
}
#[derive(Default)]
struct Probe {
    counts: Option<Arc<Counts>>,
}
impl Kernel for Probe {
    fn get_contract(c: &mut KernelContract) {
        c.require_side_packet("counts");
        c.output_type(0, lmflow::packet::type_id::I64);
    }
    fn initialize(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        let counts = c
            .side_packet("counts")
            .unwrap()
            .get::<Arc<Counts>>()
            .unwrap()
            .clone();
        counts.opens.fetch_add(1, Ordering::SeqCst);
        self.counts = Some(counts);
        if c.option_bool("wrong_type", false) {
            return c.emit(0, Packet::from_f64(1.0).at(Timestamp(-1)));
        }
        c.emit(0, Packet::from_i64(1).at(Timestamp(-1)))?;
        if c.option_bool("fail", false) {
            return Err(c.fail("initialization failed"));
        }
        Ok(())
    }
    fn process(&mut self, c: &mut KernelCtx) -> lmflow::Result<()> {
        self.counts
            .as_ref()
            .unwrap()
            .processes
            .fetch_add(1, Ordering::SeqCst);
        c.emit(0, Packet::from_i64(2))
    }
    fn end_run(
        &mut self,
        c: &mut KernelCtx,
        _termination: lmflow::RunTermination,
    ) -> lmflow::Result<()> {
        self.counts
            .as_ref()
            .unwrap()
            .closes
            .fetch_add(1, Ordering::SeqCst);
        c.emit(0, Packet::from_i64(3).at(Timestamp(1)))
    }
    fn shutdown(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        self.counts
            .as_ref()
            .unwrap()
            .shutdowns
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}
fn runner() -> KernelRunner {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| register_kernel::<Probe>("RunnerOpenFailureProbe").unwrap());
    KernelRunner::new("RunnerOpenFailureProbe", 0, 1).unwrap()
}
#[test]
fn invalid_initialize_output_remains_fatal_but_shutdown_still_cleans_up_once() {
    let counts = Arc::new(Counts::default());
    let mut r = runner();
    r.set_side_packet("counts", Packet::new(counts.clone()))
        .unwrap();
    r.set_options_json(r#"{"wrong_type": true}"#).unwrap();
    let error = r.initialize().unwrap_err().to_string();
    assert!(error.contains("type mismatch"));
    assert_eq!(r.initialize().unwrap_err().to_string(), error);
    assert_eq!(
        r.process(vec![], Timestamp(0)).unwrap_err().to_string(),
        error
    );
    r.end_run(lmflow::RunTermination::Normal).unwrap();
    assert_eq!(r.initialize().unwrap_err().to_string(), error);
    assert!(r.try_output(0).unwrap().is_none());
    drop(r);
    assert_eq!(counts.opens.load(Ordering::SeqCst), 1);
    assert_eq!(counts.processes.load(Ordering::SeqCst), 0);
    assert_eq!(counts.closes.load(Ordering::SeqCst), 0);
    assert_eq!(counts.shutdowns.load(Ordering::SeqCst), 1);
}
#[test]
fn drop_cleans_up_after_initialize_output_validation_failure() {
    let counts = Arc::new(Counts::default());
    {
        let mut r = runner();
        r.set_side_packet("counts", Packet::new(counts.clone()))
            .unwrap();
        r.set_options_json(r#"{"wrong_type": true}"#).unwrap();
        assert!(r.initialize().is_err());
    }
    assert_eq!(counts.closes.load(Ordering::SeqCst), 0);
    assert_eq!(counts.shutdowns.load(Ordering::SeqCst), 1);
}
#[test]
fn failed_initialize_callback_cannot_be_retried_or_processed() {
    let counts = Arc::new(Counts::default());
    let mut r = runner();
    r.set_side_packet("counts", Packet::new(counts.clone()))
        .unwrap();
    r.set_options_json(r#"{"fail": true}"#).unwrap();
    let error = r.process(vec![], Timestamp(0)).unwrap_err().to_string();
    assert!(error.contains("initialization failed"));
    assert_eq!(r.initialize().unwrap_err().to_string(), error);
    assert_eq!(
        r.process(vec![], Timestamp(0)).unwrap_err().to_string(),
        error
    );
    assert!(r.try_output(0).unwrap().is_none());
    assert_eq!(counts.opens.load(Ordering::SeqCst), 1);
    assert_eq!(counts.processes.load(Ordering::SeqCst), 0);
}
#[test]
fn missing_side_packet_is_recoverable_and_one_initialize_allows_multiple_runs() {
    let counts = Arc::new(Counts::default());
    let mut r = runner();
    assert!(r
        .initialize()
        .unwrap_err()
        .to_string()
        .contains("missing required side packet"));
    r.set_side_packet("counts", Packet::new(counts.clone()))
        .unwrap();
    r.initialize().unwrap();
    for run in 0..2 {
        r.begin_run().unwrap();
        r.process(vec![], Timestamp(0)).unwrap();
        r.end_run(lmflow::RunTermination::Normal).unwrap();
        let expected: &[i64] = if run == 0 { &[1, 2, 3] } else { &[2, 3] };
        for expected in expected {
            assert_eq!(r.try_output(0).unwrap().unwrap().as_i64(), Some(*expected));
        }
        assert!(r.try_output(0).unwrap().is_none());
    }
    assert_eq!(counts.opens.load(Ordering::SeqCst), 1);
    assert_eq!(counts.closes.load(Ordering::SeqCst), 2);
}
