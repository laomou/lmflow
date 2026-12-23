//! Single-kernel test harness shared by Rust, C++ and Python hosts.
//!
//! The runner drives the same instance/run lifecycle as Graph: Initialize once, BeginRun before
//! each session, EndRun with one immutable termination reason, and Shutdown at final teardown.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;

use crate::config::GraphConfig;
use crate::context::{Context, Options};
use crate::kernel::{Contract, KernelInstance, PortTable};
use crate::lifecycle::{CleanupPhase, CleanupReport, RunTermination};
use crate::options_control::{
    apply_options_update, normalize_options_root, parse_options_object_json, OptionsUpdateMode,
};
use crate::packet::Packet;
use crate::runtime::GraphShared;
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

/// Single-kernel test harness with the same explicit instance/run lifecycle as [`crate::graph::Graph`].
///
/// The host must externally serialize every operation on one runner, including destruction.
pub struct KernelRunner {
    kernel: KernelInstance,
    contract: Contract,
    context: Context,
    options_raw: serde_yaml::Value,
    options_version: u64,
    initialize_attempted: bool,
    initialized: bool,
    run_active: bool,
    shutdown: bool,
    lifecycle_error: Option<Error>,
    pending_inputs: Vec<Option<Packet>>,
    outputs: Vec<VecDeque<Packet>>,
}

impl KernelRunner {
    pub fn new(kernel_name: &str, input_ports: usize, output_ports: usize) -> Result<Self> {
        let inputs = Arc::new(PortTable::build(
            &(0..input_ports)
                .map(|i| format!("in{i}"))
                .collect::<Vec<_>>(),
            "kernel runner input_ports",
        )?);
        let outputs = Arc::new(PortTable::build(
            &(0..output_ports)
                .map(|i| format!("out{i}"))
                .collect::<Vec<_>>(),
            "kernel runner output_ports",
        )?);
        let mut contract = Contract::new(inputs.clone(), outputs.clone());
        unsafe {
            KernelInstance::fill_contract(
                kernel_name,
                &mut contract as *mut Contract as *mut c_void,
            )?;
        }
        if let Some(error) = contract.take_error() {
            return Err(Error::InvalidArg(format!(
                "kernel runner contract: {error}"
            )));
        }
        crate::invocation::validate_contract("kernel runner contract", &contract)?;
        let kernel = KernelInstance::create(kernel_name)?;
        let shared = Arc::new(GraphShared::new(GraphConfig::default()));
        let context = Context::new(
            "kernel_runner".into(),
            kernel_name.into(),
            inputs,
            outputs,
            Arc::new(Options::new(serde_yaml::Value::Mapping(
                serde_yaml::Mapping::new(),
            ))),
            Arc::new(BTreeMap::new()),
            shared,
        );
        Ok(Self {
            kernel,
            contract,
            context,
            options_raw: serde_yaml::Value::Mapping(serde_yaml::Mapping::new()),
            options_version: 0,
            initialize_attempted: false,
            initialized: false,
            run_active: false,
            shutdown: false,
            lifecycle_error: None,
            pending_inputs: (0..input_ports).map(|_| None).collect(),
            outputs: (0..output_ports).map(|_| VecDeque::new()).collect(),
        })
    }

    pub fn contract(&self) -> &Contract {
        &self.contract
    }

    pub fn termination(&self) -> Option<RunTermination> {
        self.context.shared.termination()
    }

    pub fn cleanup_report(&self) -> crate::lifecycle::CleanupReport {
        self.context.shared.cleanup_report()
    }

    pub fn set_options_json(&mut self, json: &str) -> Result<()> {
        if self.shutdown || self.initialized {
            return Err(Error::State(
                "kernel runner options must be set before initialize".into(),
            ));
        }
        let value: serde_yaml::Value = serde_json::from_str(json)
            .map_err(|error| Error::InvalidArg(format!("kernel runner options: {error}")))?;
        self.options_raw = normalize_options_root(value.clone());
        self.context.options = Arc::new(Options::new(value));
        Ok(())
    }

    /// Update kernel options at runtime (before or after `initialize`).
    ///
    /// When the runner has already been initialized, synchronously invokes the kernel's
    /// `on_options_updated` hook (if registered). If the hook fails, options and
    /// `options_version` are atomically rolled back to the previous valid snapshot.
    pub fn update_options_json(&mut self, json: &str, mode: OptionsUpdateMode) -> Result<u64> {
        self.ensure_accepting_packets()?;
        if let Some(error) = &self.lifecycle_error {
            return Err(error.clone());
        }
        let patch = parse_options_object_json(json)?;
        let candidate_raw = apply_options_update(&self.options_raw, &patch, mode);
        let candidate_opts = Arc::new(Options::new(candidate_raw.clone()));
        let next_version = self.options_version.saturating_add(1);
        if !self.initialized || !self.kernel.has_options_hook() {
            self.options_raw = candidate_raw;
            self.options_version = next_version;
            self.context.options = candidate_opts;
            self.context.options_version = next_version;
            return Ok(next_version);
        }
        let prev_opts = self.context.options.clone();
        let prev_ver = self.context.options_version;
        self.context.clear_inputs();
        self.context.input_ts = Timestamp::unset();
        self.context.options = candidate_opts;
        self.context.options_version = next_version;
        self.context.in_options_hook = true;
        self.context.error_msg = None;
        self.context.output_failed = false;
        let status = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            self.kernel
                .on_options_updated(&mut self.context as *mut Context as *mut c_void)
        })) {
            Ok(rc) => rc,
            Err(_) => {
                self.context
                    .set_error("kernel panicked inside on_options_updated");
                crate::status::code::PANIC
            }
        };
        self.context.in_options_hook = false;
        self.context.output_failed = false;
        self.context.source_done = false;
        self.context.source_yield = None;
        self.context.continue_streaming = false;
        self.context.discard_staging();
        if status == 0 {
            self.context.error_msg = None;
            self.options_raw = candidate_raw;
            self.options_version = next_version;
            Ok(next_version)
        } else {
            let err = self.context.take_error(status);
            self.context.options = prev_opts;
            self.context.options_version = prev_ver;
            Err(Error::Kernel(format!(
                "kernel runner on_options_updated failed: {err}"
            )))
        }
    }

    pub fn options_version(&self) -> u64 {
        self.options_version
    }

    pub fn options_json(&self) -> &str {
        self.context.options.json()
    }

    /// Set or replace a side packet before successful initialization.
    ///
    /// Rejects invalid payload type IDs (`HOST_OBJECT`, reserved IDs, and unregistered custom IDs)
    /// before storing the packet, matching `Graph::set_side_packet`.
    ///
    /// Rejecting or replacing a packet can drop its final reference. The C ABI defers that drop
    /// until its mutable runner borrow has ended so a native release callback may reenter the
    /// runner.
    pub fn set_side_packet(&mut self, name: &str, packet: Packet) -> Result<()> {
        let mut packet = Some(packet);
        let replaced = self.set_side_packet_replacing(name, &mut packet)?;
        drop(replaced);
        Ok(())
    }

    /// Replace a side packet while leaving ownership of both the incoming and replaced packet in
    /// the caller. The C ABI uses this to finish its mutable borrow before either packet is dropped:
    /// a release callback may reenter the same runner through the C API.
    pub(crate) fn set_side_packet_replacing(
        &mut self,
        name: &str,
        packet: &mut Option<Packet>,
    ) -> Result<Option<Packet>> {
        self.ensure_accepting_packets()?;
        if self.initialized {
            return Err(Error::State(
                "kernel runner side packets must be set before initialize".into(),
            ));
        }
        let packet_ref = packet
            .as_ref()
            .expect("set_side_packet_replacing requires an incoming packet");
        crate::packet::validate_type_id(packet_ref.type_id()).map_err(|error| {
            Error::InvalidArg(format!(
                "side packet `{name}` carries an invalid type: {error}"
            ))
        })?;
        let packet = packet
            .take()
            .expect("set_side_packet_replacing requires an incoming packet");
        Ok(Arc::make_mut(&mut self.context.side_packets).insert(name.into(), packet))
    }

    fn ensure_accepting_packets(&self) -> Result<()> {
        if self.shutdown {
            return Err(Error::State(
                "kernel runner is shut down; build a new runner".into(),
            ));
        }
        Ok(())
    }

    /// Initialize instance-owned resources exactly once.
    ///
    /// A failed Initialize is still an attempted Initialize and therefore owes one Shutdown.
    /// Missing required side packets fail before the attempt and owe no Shutdown.
    pub fn initialize(&mut self) -> Result<()> {
        let (result, released) = self.initialize_deferring_releases();
        drop(released);
        result
    }

    pub(crate) fn initialize_deferring_releases(&mut self) -> (Result<()>, Vec<Packet>) {
        let mut released = Vec::new();
        let result = self.initialize_into(&mut released);
        (result, released)
    }

    fn initialize_into(&mut self, released: &mut Vec<Packet>) -> Result<()> {
        if let Some(error) = &self.lifecycle_error {
            return Err(error.clone());
        }
        if self.shutdown {
            return Err(Error::State(
                "kernel runner is shut down; build a new runner".into(),
            ));
        }
        if self.initialized {
            return Ok(());
        }
        for name in &self.contract.required_side_packets {
            if !self.context.side_packets.contains_key(name) {
                return Err(Error::InvalidArg(format!(
                    "kernel runner missing required side packet `{name}`"
                )));
            }
        }
        self.context.reset();
        self.context.input_ts = Timestamp::min();
        self.initialize_attempted = true;
        let status = unsafe {
            self.kernel
                .initialize(&mut self.context as *mut _ as *mut c_void)
        };
        if let Err(error) = crate::invocation::finish_deferring_discarded(
            &mut self.context,
            &self.contract.output_types,
            status,
            released,
        ) {
            self.lifecycle_error = Some(error.clone());
            self.take_pending_inputs(released);
            let _ = self.shutdown_into(released);
            return Err(error);
        }
        self.initialized = true;
        self.enqueue_staging();
        Ok(())
    }

    /// Begin one run. Repeated calls while the run is active are idempotent.
    pub fn begin_run(&mut self) -> Result<()> {
        let (result, released) = self.begin_run_deferring_releases();
        drop(released);
        result
    }

    pub(crate) fn begin_run_deferring_releases(&mut self) -> (Result<()>, Vec<Packet>) {
        let mut released = Vec::new();
        let result = self.begin_run_into(&mut released);
        (result, released)
    }

    fn begin_run_into(&mut self, released: &mut Vec<Packet>) -> Result<()> {
        self.initialize_into(released)?;
        if let Some(error) = &self.lifecycle_error {
            return Err(error.clone());
        }
        if self.run_active {
            return Ok(());
        }
        self.context.reset();
        self.context.input_ts = Timestamp::min();
        // A new run starts only after the previous EndRun has completed. Clear shared
        // per-run diagnostics before BeginRun so this run cannot observe stale state.
        self.context.shared.reset_run_state();
        // BeginRun has been attempted, so its failure path owes the kernel one EndRun.
        self.run_active = true;
        let status = unsafe {
            self.kernel
                .begin_run(&mut self.context as *mut _ as *mut c_void)
        };
        if let Err(error) = crate::invocation::finish_deferring_discarded(
            &mut self.context,
            &self.contract.output_types,
            status,
            released,
        ) {
            self.context
                .shared
                .claim_termination(RunTermination::Error(error.clone()));
            self.lifecycle_error = Some(error.clone());
            let _ = self.end_run_into(RunTermination::Error(error.clone()), released);
            let _ = self.shutdown_into(released);
            return Err(error);
        }
        self.enqueue_staging();
        Ok(())
    }

    /// Process inputs and move output into the queue without retaining a second packet reference.
    ///
    /// Input arity is validated before Initialize/BeginRun. Before Process, `timestamp` and the
    /// effective timestamp of every present packet (UNSET inherits `timestamp`) must be legal
    /// in-stream timestamps. Validation failures release the supplied inputs without calling the
    /// kernel's Process callback.
    pub fn process(&mut self, inputs: Vec<Option<Packet>>, timestamp: Timestamp) -> Result<()> {
        let mut released = Vec::new();
        let result = self.process_deferring_releases(inputs, timestamp, &mut released);
        drop(released);
        result
    }

    /// Process inputs while returning ownership of every released input and discarded staged output
    /// to the caller. The C ABI keeps those packets alive until its mutable runner borrow has ended,
    /// so native release callbacks may reenter the same runner handle.
    fn process_deferring_releases(
        &mut self,
        inputs: Vec<Option<Packet>>,
        timestamp: Timestamp,
        released: &mut Vec<Packet>,
    ) -> Result<()> {
        let input_count = inputs.len();
        if input_count != self.context.inputs.len() {
            released.extend(inputs.into_iter().flatten());
            return Err(Error::InvalidArg(format!(
                "kernel runner expected {} inputs, got {input_count}",
                self.context.inputs.len()
            )));
        }
        if let Err(error) = self.begin_run_into(released) {
            released.extend(inputs.into_iter().flatten());
            return Err(error);
        }
        if let Err(error) = Self::validate_process_timestamps(&inputs, timestamp) {
            released.extend(inputs.into_iter().flatten());
            return Err(error);
        }
        self.take_inputs_for_release(released);
        self.context.reset();
        self.context.inputs = inputs
            .into_iter()
            .map(|packet| {
                packet.map(|packet| {
                    if packet.timestamp() == Timestamp::unset() {
                        packet.at(timestamp)
                    } else {
                        packet
                    }
                })
            })
            .collect();
        self.context.input_ts = timestamp;
        if let Err(error) =
            crate::invocation::check_inputs(&self.context, &self.contract.input_types)
        {
            self.take_inputs_for_release(released);
            return Err(match error {
                Error::Kernel(message) => Error::InvalidArg(message),
                other => other,
            });
        }
        self.run_process_step(released)
    }

    fn run_process_step(&mut self, released: &mut Vec<Packet>) -> Result<()> {
        let status = unsafe {
            self.kernel
                .process(&mut self.context as *mut _ as *mut c_void)
        };
        if self.context.continue_streaming && self.context.inputs.is_empty() && status == 0 {
            self.context.continue_streaming = false;
            self.take_inputs_for_release(released);
            self.context.take_staging(released);
            return Err(Error::Kernel(
                "continue_streaming is not valid for source nodes".into(),
            ));
        }
        if let Err(error) = crate::invocation::finish_deferring_discarded(
            &mut self.context,
            &self.contract.output_types,
            status,
            released,
        ) {
            self.context.continue_streaming = false;
            self.take_inputs_for_release(released);
            return Err(error);
        }
        if !self.context.continue_streaming {
            self.take_inputs_for_release(released);
        }
        self.enqueue_staging();
        Ok(())
    }

    /// Returns whether the last `process` or `continue_process` call requested cooperative
    /// streaming continuation via `continue_streaming`.
    pub fn wants_continue(&self) -> bool {
        self.context.continue_streaming
    }

    /// Execute the next cooperative streaming step for the active input.
    ///
    /// Fails with [`Error::State`] if the kernel did not request continuation on the previous step.
    pub fn continue_process(&mut self) -> Result<()> {
        let (result, released) = self.continue_process_deferring_releases();
        drop(released);
        result
    }

    pub(crate) fn continue_process_deferring_releases(&mut self) -> (Result<()>, Vec<Packet>) {
        let mut released = Vec::new();
        if self.shutdown {
            return (
                Err(Error::State("kernel runner has already shut down".into())),
                released,
            );
        }
        if !self.context.continue_streaming {
            return (
                Err(Error::State(
                    "kernel runner has no active streaming continuation".into(),
                )),
                released,
            );
        }
        self.context.prepare_continuation();
        let result = self.run_process_step(&mut released);
        (result, released)
    }

    fn take_pending_inputs(&mut self, released: &mut Vec<Packet>) {
        for slot in &mut self.pending_inputs {
            if let Some(packet) = slot.take() {
                released.push(packet);
            }
        }
    }

    fn take_inputs_for_release(&mut self, released: &mut Vec<Packet>) {
        for slot in &mut self.context.inputs {
            if let Some(packet) = slot.take() {
                released.push(packet);
            }
        }
        for batch in &mut self.context.input_batches {
            released.append(batch);
        }
        // Preserve clear_inputs' batch cleanup without dropping any input packet here.
        self.context.clear_inputs();
    }

    /// Stage one input for the next Process call; rejected after Shutdown with [`Error::State`].
    pub fn add_input(&mut self, port: usize, packet: Packet) -> Result<()> {
        let mut packet = Some(packet);
        self.add_input_owned(port, &mut packet)
    }

    /// Stage an input without taking ownership until all validation has succeeded. The C ABI drops
    /// any untaken packet only after releasing its mutable runner borrow.
    pub(crate) fn add_input_owned(
        &mut self,
        port: usize,
        packet: &mut Option<Packet>,
    ) -> Result<()> {
        self.ensure_accepting_packets()?;
        let slot = self
            .pending_inputs
            .get_mut(port)
            .ok_or_else(|| Error::InvalidArg(format!("input port index {port} is out of range")))?;
        if slot.is_some() {
            return Err(Error::State(format!(
                "kernel runner input port {port} already has a packet for the next process call"
            )));
        }
        *slot = packet.take();
        Ok(())
    }

    /// Process and clear all staged inputs using `timestamp` as the call timestamp.
    pub fn process_pending(&mut self, timestamp: Timestamp) -> Result<()> {
        let (result, released) = self.process_pending_deferring_releases(timestamp);
        drop(released);
        result
    }

    /// Process staged inputs and return every released input and discarded staged output to the
    /// caller. Pending slots stay initialized with empty `None` entries so the C ABI can release
    /// packets safely after ending its mutable borrow.
    pub(crate) fn process_pending_deferring_releases(
        &mut self,
        timestamp: Timestamp,
    ) -> (Result<()>, Vec<Packet>) {
        let inputs = std::mem::replace(
            &mut self.pending_inputs,
            (0..self.context.inputs.len()).map(|_| None).collect(),
        );
        let mut released = Vec::new();
        let result = self.process_deferring_releases(inputs, timestamp, &mut released);
        (result, released)
    }

    /// Pop the next queued output from Initialize, BeginRun, Process, or EndRun.
    ///
    /// Outputs remain queued across run boundaries. Output staged by Shutdown is discarded.
    pub fn try_output(&mut self, port: usize) -> Result<Option<Packet>> {
        self.outputs
            .get_mut(port)
            .ok_or_else(|| Error::InvalidArg(format!("output port index {port} is out of range")))
            .map(VecDeque::pop_front)
    }

    /// End the active run. Cleanup failures are retained in the report and never replace the
    /// first termination reason.
    pub fn end_run(&mut self, termination: RunTermination) -> Result<()> {
        let (result, released) = self.end_run_deferring_releases(termination);
        drop(released);
        result
    }

    pub(crate) fn end_run_deferring_releases(
        &mut self,
        termination: RunTermination,
    ) -> (Result<()>, Vec<Packet>) {
        let mut released = Vec::new();
        let result = self.end_run_into(termination, &mut released);
        (result, released)
    }

    fn end_run_into(
        &mut self,
        termination: RunTermination,
        released: &mut Vec<Packet>,
    ) -> Result<()> {
        // Closing discards packets that have not entered Process, even when no run
        // ever became active (or Initialize failed).
        self.take_pending_inputs(released);
        self.take_inputs_for_release(released);
        self.context.continue_streaming = false;
        if !self.run_active {
            return Ok(());
        }
        let termination = self.context.shared.claim_termination(termination);
        self.context.reset();
        self.context.termination_kind = termination.termination_kind();
        self.context.input_ts = Timestamp::done();
        let status = unsafe {
            self.kernel
                .end_run(&mut self.context as *mut _ as *mut c_void, &termination)
        };
        self.run_active = false;
        if let Err(error) = crate::invocation::finish_deferring_discarded(
            &mut self.context,
            &self.contract.output_types,
            status,
            released,
        ) {
            self.context.shared.record_cleanup(
                CleanupPhase::EndRun,
                Some("kernel_runner"),
                self.kernel.kernel_name(),
                error.clone(),
            );
            // EndRun failures are cleanup-only: they must not poison the next run.
            return Err(error);
        }
        self.enqueue_staging();
        Ok(())
    }

    /// Release instance-owned resources. Safe to call more than once.
    ///
    /// Pending inputs are cleared even when no run is active. Shutdown is invoked exactly once
    /// if Initialize was attempted, including when that attempt failed.
    pub fn shutdown(&mut self) -> Result<CleanupReport> {
        let (result, released) = self.shutdown_deferring_releases();
        drop(released);
        result
    }

    pub(crate) fn shutdown_deferring_releases(&mut self) -> (Result<CleanupReport>, Vec<Packet>) {
        let mut released = Vec::new();
        let result = self.shutdown_into(&mut released);
        (result, released)
    }

    fn shutdown_into(&mut self, released: &mut Vec<Packet>) -> Result<CleanupReport> {
        if self.shutdown {
            return Ok(self.cleanup_report());
        }
        self.take_pending_inputs(released);
        self.take_inputs_for_release(released);
        self.context.continue_streaming = false;
        if self.run_active {
            let _ = self.end_run_into(RunTermination::Normal, released);
        }
        self.context.reset();
        self.context.input_ts = Timestamp::done();
        // Initialize may have failed after acquiring resources. That attempt still owes exactly
        // one Shutdown, while a runner torn down before Initialize must not call it at all.
        if self.initialize_attempted {
            let status = unsafe {
                self.kernel
                    .shutdown(&mut self.context as *mut _ as *mut c_void)
            };
            if let Err(error) = crate::invocation::finish_deferring_discarded(
                &mut self.context,
                &self.contract.output_types,
                status,
                released,
            ) {
                self.context.shared.record_cleanup(
                    CleanupPhase::Shutdown,
                    Some("kernel_runner"),
                    self.kernel.kernel_name(),
                    error.clone(),
                );
            }
        }
        self.shutdown = true;
        // Shutdown ends the instance, not a run: its output cannot be published.
        self.context.take_staging(released);
        Ok(self.cleanup_report())
    }

    fn validate_process_timestamps(inputs: &[Option<Packet>], timestamp: Timestamp) -> Result<()> {
        if !timestamp.is_allowed_in_stream() {
            return Err(Error::InvalidArg(format!(
                "kernel runner process timestamp {timestamp} is not allowed in a stream"
            )));
        }
        for (port, input) in inputs.iter().enumerate() {
            if let Some(packet) = input {
                let effective = if packet.timestamp() == Timestamp::unset() {
                    timestamp
                } else {
                    packet.timestamp()
                };
                if !effective.is_allowed_in_stream() {
                    return Err(Error::InvalidArg(format!(
                        "kernel runner input port {port} timestamp {effective} is not allowed in a stream"
                    )));
                }
            }
        }
        Ok(())
    }

    fn enqueue_staging(&mut self) {
        for (output, staged) in self.outputs.iter_mut().zip(&mut self.context.staging) {
            output.extend(staged.drain(..));
        }
    }
}

impl Drop for KernelRunner {
    fn drop(&mut self) {
        let _ = self.end_run(RunTermination::Normal);
        let _ = self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{register_kernel, Kernel, KernelCtx};

    #[derive(Default)]
    struct SharedResetProbe;

    impl Kernel for SharedResetProbe {
        fn process(&mut self, _context: &mut KernelCtx) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn begin_run_resets_shared_state_only_at_the_next_run_boundary() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| register_kernel::<SharedResetProbe>("SharedResetProbe").unwrap());
        let mut runner = KernelRunner::new("SharedResetProbe", 0, 0).unwrap();
        runner.begin_run().unwrap();

        runner
            .context
            .shared
            .record_error(Error::Kernel("stale error".into()));
        runner.context.shared.cancel();
        runner.context.shared.counter_add("stale", 7);
        runner.context.shared.on_enqueue(8);
        runner.context.shared.record_cleanup(
            CleanupPhase::EndRun,
            Some("kernel_runner"),
            "SharedResetProbe",
            Error::Kernel("stale cleanup".into()),
        );
        runner.end_run(RunTermination::Normal).unwrap();

        // EndRun completes without clearing diagnostics; the next BeginRun is the boundary.
        assert!(runner.context.shared.has_error());
        assert!(runner.context.shared.first_error().is_some());
        assert!(runner.context.shared.is_cancelled());
        assert_eq!(runner.context.shared.counter_value("stale"), 7);
        assert_eq!(runner.context.shared.total_queued(), 1);
        assert!(!runner.context.shared.cleanup_report().is_empty());
        assert!(matches!(
            runner.context.shared.termination(),
            Some(RunTermination::Error(_))
        ));

        runner.begin_run().unwrap();
        assert!(!runner.context.shared.has_error());
        assert!(runner.context.shared.first_error().is_none());
        assert!(!runner.context.shared.is_cancelled());
        assert_eq!(runner.context.shared.counter_value("stale"), 0);
        assert_eq!(runner.context.shared.total_queued(), 0);
        assert!(runner.context.shared.cleanup_report().is_empty());
        assert_eq!(runner.context.shared.termination(), None);
    }

    #[test]
    fn end_run_when_inactive_does_not_claim_termination() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            register_kernel::<SharedResetProbe>("SharedResetProbeInactiveEndRun").unwrap()
        });
        let mut runner = KernelRunner::new("SharedResetProbeInactiveEndRun", 0, 0).unwrap();
        assert_eq!(runner.termination(), None);

        // Ending before any run starts must remain a no-op on termination state.
        runner.end_run(RunTermination::Cancelled).unwrap();
        assert_eq!(runner.termination(), None);

        // Ending after shutdown must also leave termination untouched.
        runner.shutdown().unwrap();
        runner
            .end_run(RunTermination::Error(Error::Kernel("late".into())))
            .unwrap();
        assert_eq!(runner.termination(), None);
    }
}
