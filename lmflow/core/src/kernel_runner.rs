//! Single-kernel test harness shared by Rust, C++ and Python hosts.
//!
//! The runner drives the same instance/run lifecycle as Graph: Initialize once, BeginRun before
//! each session, EndRun with one immutable termination reason, and Shutdown at final teardown.
//! Legacy `open`/`close` remain compatibility aliases.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;

use crate::config::GraphConfig;
use crate::context::{Context, Options};
use crate::kernel::{Contract, KernelInstance, PortTable};
use crate::lifecycle::{CleanupPhase, CleanupReport, RunTermination};
use crate::packet::Packet;
use crate::runtime::GraphShared;
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

pub struct KernelRunner {
    kernel: KernelInstance,
    contract: Contract,
    context: Context,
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
        if self.initialized {
            return Err(Error::State(
                "kernel runner options must be set before initialize".into(),
            ));
        }
        let value: serde_yaml::Value = serde_json::from_str(json)
            .map_err(|error| Error::InvalidArg(format!("kernel runner options: {error}")))?;
        self.context.options = Arc::new(Options::new(value));
        Ok(())
    }

    pub fn set_side_packet(&mut self, name: &str, packet: Packet) -> Result<()> {
        if self.initialized {
            return Err(Error::State(
                "kernel runner side packets must be set before initialize".into(),
            ));
        }
        Arc::make_mut(&mut self.context.side_packets).insert(name.into(), packet);
        Ok(())
    }

    /// Initialize instance-owned resources exactly once.
    pub fn initialize(&mut self) -> Result<()> {
        if let Some(error) = &self.lifecycle_error {
            return Err(error.clone());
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
        if !self.kernel.is_v5() {
            // Frozen-v4 has no Initialize callback. Its unchanged Open callback
            // belongs to each BeginRun, exactly as in the legacy runner.
            self.initialized = true;
            return Ok(());
        }
        let status = unsafe {
            self.kernel
                .initialize(&mut self.context as *mut _ as *mut c_void)
        };
        if let Err(error) =
            crate::invocation::finish(&mut self.context, &self.contract.output_types, status)
        {
            self.lifecycle_error = Some(error.clone());
            self.initialized = true;
            self.pending_inputs.fill(None);
            let _ = self.shutdown();
            return Err(error);
        }
        self.initialized = true;
        self.enqueue_staging();
        Ok(())
    }

    /// Begin one run. Repeated calls while the run is active are idempotent.
    pub fn begin_run(&mut self) -> Result<()> {
        self.initialize()?;
        if let Some(error) = &self.lifecycle_error {
            return Err(error.clone());
        }
        if self.run_active {
            return Ok(());
        }
        self.context.reset();
        self.context.input_ts = Timestamp::min();
        let status = unsafe {
            self.kernel
                .begin_run(&mut self.context as *mut _ as *mut c_void)
        };
        if let Err(error) =
            crate::invocation::finish(&mut self.context, &self.contract.output_types, status)
        {
            self.context
                .shared
                .claim_termination(RunTermination::Error(error.clone()));
            self.lifecycle_error = Some(error.clone());
            let _ = self.end_run(RunTermination::Error(error.clone()));
            let _ = self.shutdown();
            return Err(error);
        }
        self.run_active = true;
        self.enqueue_staging();
        Ok(())
    }

    /// Process inputs and move output into the queue without retaining a second packet reference.
    pub fn process(&mut self, inputs: Vec<Option<Packet>>, timestamp: Timestamp) -> Result<()> {
        self.begin_run()?;
        if inputs.len() != self.context.inputs.len() {
            return Err(Error::InvalidArg(format!(
                "kernel runner expected {} inputs, got {}",
                self.context.inputs.len(),
                inputs.len()
            )));
        }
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
            self.context.clear_inputs();
            return Err(match error {
                Error::Kernel(message) => Error::InvalidArg(message),
                other => other,
            });
        }
        let status = unsafe {
            self.kernel
                .process(&mut self.context as *mut _ as *mut c_void)
        };
        self.context.clear_inputs();
        crate::invocation::finish(&mut self.context, &self.contract.output_types, status)?;
        self.enqueue_staging();
        Ok(())
    }

    pub fn add_input(&mut self, port: usize, packet: Packet) -> Result<()> {
        let slot = self
            .pending_inputs
            .get_mut(port)
            .ok_or_else(|| Error::InvalidArg(format!("input port index {port} is out of range")))?;
        if slot.is_some() {
            return Err(Error::State(format!(
                "kernel runner input port {port} already has a packet for the next process call"
            )));
        }
        *slot = Some(packet);
        Ok(())
    }

    pub fn process_pending(&mut self, timestamp: Timestamp) -> Result<()> {
        let inputs = std::mem::take(&mut self.pending_inputs);
        let result = self.process(inputs, timestamp);
        self.pending_inputs = (0..self.context.inputs.len()).map(|_| None).collect();
        result
    }

    pub fn try_output(&mut self, port: usize) -> Result<Option<Packet>> {
        self.outputs
            .get_mut(port)
            .ok_or_else(|| Error::InvalidArg(format!("output port index {port} is out of range")))
            .map(VecDeque::pop_front)
    }

    /// End the active run. Cleanup failures are retained in the report and never replace the
    /// first termination reason.
    pub fn end_run(&mut self, termination: RunTermination) -> Result<()> {
        let termination = self.context.shared.claim_termination(termination);
        // Closing discards packets that have not entered Process, even when no run
        // ever became active (or Initialize failed).
        self.pending_inputs.fill(None);
        if !self.run_active {
            return Ok(());
        }
        self.context.reset();
        self.context.close_reason = termination.close_reason();
        self.context.input_ts = Timestamp::done();
        let status = unsafe {
            self.kernel
                .end_run(&mut self.context as *mut _ as *mut c_void, &termination)
        };
        self.run_active = false;
        if let Err(error) =
            crate::invocation::finish(&mut self.context, &self.contract.output_types, status)
        {
            self.context.shared.record_cleanup(
                CleanupPhase::EndRun,
                Some("kernel_runner"),
                self.kernel.kernel_name(),
                error.clone(),
            );
            self.enqueue_valid_staging();
            // EndRun failures are cleanup-only: they must not poison the next run.
            return Err(error);
        }
        self.enqueue_staging();
        Ok(())
    }

    /// Release instance-owned resources. Safe to call more than once.
    pub fn shutdown(&mut self) -> Result<CleanupReport> {
        if self.shutdown {
            return Ok(self.cleanup_report());
        }
        if self.run_active {
            let _ = self.end_run(RunTermination::Normal);
        }
        self.context.reset();
        self.context.input_ts = Timestamp::done();
        let status = unsafe {
            self.kernel
                .shutdown(&mut self.context as *mut _ as *mut c_void)
        };
        self.shutdown = true;
        if let Err(error) =
            crate::invocation::finish(&mut self.context, &self.contract.output_types, status)
        {
            self.context.shared.record_cleanup(
                CleanupPhase::Shutdown,
                Some("kernel_runner"),
                self.kernel.kernel_name(),
                error.clone(),
            );
        }
        // Shutdown ends the instance, not a run: its output cannot be published.
        self.context.discard_staging();
        Ok(self.cleanup_report())
    }

    /// Compatibility alias for [Self::initialize].
    pub fn open(&mut self) -> Result<()> {
        if self.kernel.is_v5() {
            self.initialize()
        } else {
            self.begin_run()
        }
    }

    /// Compatibility alias for ending the current run normally.
    pub fn close(&mut self) -> Result<()> {
        let termination = self
            .lifecycle_error
            .clone()
            .map(RunTermination::Error)
            .unwrap_or(RunTermination::Normal);
        let was_active = self.run_active;
        let result = self.end_run(termination);
        // Closing an instance that never began a run is idempotent. A retained
        // Initialize failure remains observable through initialize/process and
        // the cleanup report rather than being re-raised by Close itself.
        if was_active {
            result
        } else {
            Ok(())
        }
    }

    fn enqueue_staging(&mut self) {
        for (output, staged) in self.outputs.iter_mut().zip(&mut self.context.staging) {
            output.extend(staged.drain(..));
        }
    }

    fn enqueue_valid_staging(&mut self) {
        // finish() has already discarded invalid staged output; retain any sibling output that was
        // validated before the failure so teardown remains observable.
        self.enqueue_staging();
    }
}

impl Drop for KernelRunner {
    fn drop(&mut self) {
        let _ = self.end_run(RunTermination::Normal);
        let _ = self.shutdown();
    }
}
