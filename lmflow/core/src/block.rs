//! Core-native execution for explicit linear `nodes[].block` programs.
//!
//! A Block is one Graph node. Its registered kernels share the outer invocation
//! and exchange packets in memory; no inner Graph edges, queues, schedulers, or
//! backpressure domains are created.

use std::cell::UnsafeCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::Arc;

use crate::config::NodeConfig;
use crate::context::{Context, Options};
use crate::kernel::{Contract, KernelInstance, PortTable};
use crate::lifecycle::{CleanupPhase, RunTermination};
use crate::packet::Packet;
use crate::runtime::GraphShared;
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

pub(crate) struct BlockRuntime {
    /// Immutable stage names captured at compile time so host threads can inspect them
    /// without touching `UnsafeCell<BlockState>`.
    stage_names: Vec<String>,
    state: UnsafeCell<BlockState>,
}

// SAFETY: the enclosing Graph Node has max_in_flight == 1, so its exclusive
// invocation token serializes every access to this state. Like KernelInstance,
// BlockRuntime never relies on a lock held across a user callback.
unsafe impl Send for BlockRuntime {}
unsafe impl Sync for BlockRuntime {}

struct BlockState {
    stages: Vec<BlockStage>,
    /// Initialize output is pumped through the linear program only after every
    /// stage has begun its first run. It is consumed once, not replayed on reset.
    initialize_outputs: Vec<Vec<Packet>>,
}

struct BlockStage {
    kernel: KernelInstance,
    contract: Contract,
    context: Context,
    initialize_attempted: bool,
    run_attempted: bool,
    run_active: bool,
    run_ended: bool,
    shutdown: bool,
}

impl BlockRuntime {
    pub(crate) fn compile(
        outer_name: &str,
        nodes: &[NodeConfig],
        outer_inputs: Arc<PortTable>,
        outer_outputs: Arc<PortTable>,
        shared: Arc<GraphShared>,
        origin: &str,
    ) -> Result<(Self, Contract)> {
        let mut stages: Vec<BlockStage> = Vec::with_capacity(nodes.len());
        for (index, node) in nodes.iter().enumerate() {
            let stage_origin = format!("{origin}.block[{index}]");
            let inputs = Arc::new(PortTable::build(
                &node.input_ports,
                &format!("{stage_origin}.input_ports"),
            )?);
            let outputs = Arc::new(PortTable::build(
                &node.output_ports,
                &format!("{stage_origin}.output_ports"),
            )?);
            let mut contract = Contract::new(inputs.clone(), outputs.clone());
            // SAFETY: contract remains alive and exclusively borrowed for the callback.
            unsafe {
                KernelInstance::fill_contract(
                    &node.kernel,
                    &mut contract as *mut Contract as *mut c_void,
                )
            }
            .map_err(|error| error.context(format!("{stage_origin}.kernel")))?;
            if let Some(error) = contract.take_error() {
                return Err(Error::InvalidArg(format!(
                    "{stage_origin}.kernel (kernel `{}`): GetContract failed: {error}",
                    node.kernel
                )));
            }
            crate::invocation::validate_contract(
                &format!("{stage_origin}.kernel (kernel `{}`)", node.kernel),
                &contract,
            )?;
            if let Some(previous) = stages.last() {
                check_type_compatibility(
                    &stage_origin,
                    previous.contract.output_types[0],
                    contract.input_types[0],
                )?;
            }
            let kernel =
                KernelInstance::create_with_graph_id(&node.kernel, Some(shared.graph_id()))
                    .map_err(|error| error.context(format!("{stage_origin}.kernel")))?;
            let stage_name = if node.name.is_empty() {
                format!("{outer_name}/block[{index}]")
            } else {
                format!("{outer_name}/{}", node.name)
            };
            let context = Context::new(
                stage_name,
                node.kernel.clone(),
                inputs,
                outputs,
                Arc::new(Options::new(node.options.clone())),
                Arc::new(BTreeMap::new()),
                shared.clone(),
            );
            stages.push(BlockStage {
                kernel,
                contract,
                context,
                initialize_attempted: false,
                run_attempted: false,
                run_active: false,
                run_ended: false,
                shutdown: false,
            });
        }

        let first = stages.first().expect("validated Block is non-empty");
        let last = stages.last().expect("validated Block is non-empty");
        let mut outer_contract = Contract::new(outer_inputs, outer_outputs);
        outer_contract.input_types[0] = first.contract.input_types[0];
        outer_contract.output_types[0] = last.contract.output_types[0];
        let mut required = BTreeSet::new();
        for stage in &stages {
            for name in &stage.contract.required_side_packets {
                if required.insert(name.clone()) {
                    outer_contract.required_side_packets.push(name.clone());
                }
            }
        }

        let stage_names = stages
            .iter()
            .map(|stage| stage.context.node_name.clone())
            .collect();
        Ok((
            Self {
                stage_names,
                state: UnsafeCell::new(BlockState {
                    stages,
                    initialize_outputs: Vec::new(),
                }),
            },
            outer_contract,
        ))
    }

    /// Thread-safe read-only list of compiled stage names (`<block>/<stage>`).
    pub(crate) fn stage_names(&self) -> &[String] {
        &self.stage_names
    }

    /// Snapshot initial stage descriptors during `GraphInner::build` before the node
    /// is shared across threads.
    pub(crate) fn stage_descriptors(&self) -> Vec<(String, serde_yaml::Value, Arc<Options>)> {
        self.with_state(|state| {
            state
                .stages
                .iter()
                .map(|stage| {
                    (
                        stage.context.node_name.clone(),
                        stage.context.options.root().clone(),
                        stage.context.options.clone(),
                    )
                })
                .collect()
        })
    }

    pub(crate) fn stage_has_options_hook(&self, index: usize) -> bool {
        self.with_state(|state| {
            state
                .stages
                .get(index)
                .is_some_and(|stage| stage.kernel.has_options_hook())
        })
    }

    pub(crate) fn stage_set_options(&self, index: usize, options: Arc<Options>, version: u64) {
        self.with_state(|state| {
            if let Some(stage) = state.stages.get_mut(index) {
                stage.context.options = options;
                stage.context.options_version = version;
            }
        });
    }

    /// Apply a candidate options snapshot to one block stage and invoke its
    /// `on_options_updated` hook (if registered). On error, atomically restores the
    /// stage's previous options and revision.
    pub(crate) fn stage_apply_options_hook(
        &self,
        index: usize,
        candidate: Arc<Options>,
        target_version: u64,
        input_ts: Timestamp,
        outer: &Context,
    ) -> Result<()> {
        self.with_state(|state| {
            let Some(stage) = state.stages.get_mut(index) else {
                return Err(Error::NotFound(format!("block stage {index} out of range")));
            };
            let prev_opts = stage.context.options.clone();
            let prev_ver = stage.context.options_version;
            prepare(stage, outer);
            stage.context.input_ts = input_ts;
            stage.context.options = candidate;
            stage.context.options_version = target_version;
            if !stage.kernel.has_options_hook() {
                return Ok(());
            }
            stage.context.in_options_hook = true;
            stage.context.error_msg = None;
            stage.context.output_failed = false;
            let status = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                stage
                    .kernel
                    .on_options_updated(&mut stage.context as *mut Context as *mut c_void)
            })) {
                Ok(rc) => rc,
                Err(_) => {
                    stage
                        .context
                        .set_error("kernel panicked inside on_options_updated");
                    crate::status::code::PANIC
                }
            };
            stage.context.in_options_hook = false;
            stage.context.output_failed = false;
            stage.context.source_done = false;
            stage.context.source_yield = None;
            stage.context.continue_streaming = false;
            stage.context.discard_staging();
            if status == 0 {
                stage.context.error_msg = None;
                Ok(())
            } else {
                let err = stage.context.take_error(status);
                stage.context.options = prev_opts;
                stage.context.options_version = prev_ver;
                Err(Error::Kernel(format!(
                    "block stage `{}`: on_options_updated failed: {err}",
                    stage.context.node_name
                )))
            }
        })
    }

    pub(crate) fn initialize(&self, outer: &mut Context) -> Result<()> {
        self.with_state(|state| {
            state.initialize_outputs.clear();
            for index in 0..state.stages.len() {
                let stage = &mut state.stages[index];
                stage.initialize_attempted = true;
                let result = invoke_initialize(stage, outer);
                match result {
                    Ok(outputs) => {
                        state.initialize_outputs.push(outputs);
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        })
    }

    pub(crate) fn begin_run(&self, outer: &mut Context) -> Result<()> {
        self.with_state(|state| {
            for stage in &mut state.stages {
                stage.run_attempted = false;
                stage.run_active = false;
                stage.run_ended = false;
            }
            let mut attempted = Vec::new();
            let mut begin_outputs = Vec::new();
            for index in 0..state.stages.len() {
                let stage = &mut state.stages[index];
                stage.run_attempted = true;
                attempted.push(index);
                match invoke_begin_run(stage, outer) {
                    Ok(packets) => {
                        stage.run_active = true;
                        begin_outputs.push(packets);
                    }
                    Err(error) => {
                        end_attempted(
                            state,
                            &attempted,
                            outer,
                            RunTermination::Error(error.clone()),
                        );
                        return Err(error);
                    }
                }
            }
            // Every stage has begun its run before any initialization or BeginRun
            // output is processed downstream. Initialize output is one-shot;
            // BeginRun output is produced again for each run.
            let pending = std::mem::take(&mut state.initialize_outputs)
                .into_iter()
                .enumerate()
                .chain(begin_outputs.into_iter().enumerate())
                .collect::<Vec<_>>();
            for (index, packets) in pending {
                match process_from(&mut state.stages, index + 1, packets, outer) {
                    Ok(outputs) => outer.staging[0].extend(outputs),
                    Err(error) => {
                        let termination = RunTermination::Error(error.clone());
                        end_attempted(state, &attempted, outer, termination);
                        return Err(error);
                    }
                }
            }
            Ok(())
        })
    }

    pub(crate) fn process(&self, outer: &mut Context) -> Result<()> {
        self.with_state(|state| {
            let packet = outer.inputs[0].take().unwrap_or_default();
            let outputs = process_from(&mut state.stages, 0, vec![packet], outer)?;
            outer.staging[0].extend(outputs);
            Ok(())
        })
    }

    pub(crate) fn end_run(&self, outer: &mut Context, termination: RunTermination) -> Result<()> {
        self.with_state(|state| {
            outer.termination_kind = termination.termination_kind();
            // Upstream EndRun output must flow through downstream stages before
            // those stages end, so inner EndRun follows dataflow order.
            for index in 0..state.stages.len() {
                let stage = &mut state.stages[index];
                if !stage.run_active {
                    continue;
                }
                stage.run_active = false;
                stage.run_ended = true;
                let packets = match invoke_end_run(stage, outer, termination.clone()) {
                    Ok(packets) => packets,
                    Err(error) => {
                        record_cleanup(outer, stage, CleanupPhase::EndRun, error);
                        continue;
                    }
                };
                // Forced terminations (Error / Cancelled) discard EndRun output rather
                // than driving downstream stages, matching graph-level maybe_close semantics.
                if !matches!(termination, RunTermination::Normal) || packets.is_empty() {
                    continue;
                }
                match process_from_detailed(&mut state.stages, index + 1, packets, outer) {
                    Ok(outputs) => outer.staging[0].extend(outputs),
                    Err((failed_index, error)) => {
                        record_cleanup(
                            outer,
                            &state.stages[failed_index],
                            CleanupPhase::EndRun,
                            error,
                        );
                    }
                }
            }
            Ok(())
        })
    }

    pub(crate) fn shutdown(&self, outer: &mut Context) -> Result<()> {
        self.with_state(|state| {
            for stage in state.stages.iter_mut().rev() {
                if stage.shutdown {
                    continue;
                }
                stage.shutdown = true;
                // Every attempted Initialize owes Shutdown, including the callback that failed.
                if stage.initialize_attempted {
                    if let Err(error) = invoke_shutdown(stage, outer) {
                        record_cleanup(outer, stage, CleanupPhase::Shutdown, error);
                    }
                }
            }
            state.initialize_outputs.clear();
            Ok(())
        })
    }

    fn with_state<R>(&self, callback: impl FnOnce(&mut BlockState) -> R) -> R {
        // SAFETY: callers hold the enclosing node's exclusive invocation token;
        // config validation also rejects max_in_flight > 1 for Block nodes.
        unsafe { callback(&mut *self.state.get()) }
    }
}

fn check_type_compatibility(origin: &str, output: u64, input: u64) -> Result<()> {
    if output != 0 && input != 0 && output != input {
        return Err(Error::InvalidArg(format!(
            "{origin}: adjacent Block kernels have incompatible types: {} -> {}",
            crate::packet::type_name(output),
            crate::packet::type_name(input),
        )));
    }
    Ok(())
}

fn prepare(stage: &mut BlockStage, outer: &Context) {
    stage.context.reset();
    stage.context.side_packets = outer.side_packets.clone();
    stage.context.termination_kind = outer.termination_kind;
}

fn invoke_initialize(stage: &mut BlockStage, outer: &Context) -> Result<Vec<Packet>> {
    prepare(stage, outer);
    // SAFETY: the enclosing node's invocation token exclusively owns this stage.
    let status = unsafe {
        stage
            .kernel
            .initialize(&mut stage.context as *mut Context as *mut c_void)
    };
    crate::invocation::finish(&mut stage.context, &stage.contract.output_types, status)?;
    Ok(std::mem::take(&mut stage.context.staging[0]))
}

fn invoke_begin_run(stage: &mut BlockStage, outer: &Context) -> Result<Vec<Packet>> {
    prepare(stage, outer);
    // SAFETY: the enclosing node's invocation token exclusively owns this stage.
    let status = unsafe {
        stage
            .kernel
            .begin_run(&mut stage.context as *mut Context as *mut c_void)
    };
    stage.run_active = status == 0;
    crate::invocation::finish(&mut stage.context, &stage.contract.output_types, status)?;
    Ok(std::mem::take(&mut stage.context.staging[0]))
}

fn invoke_shutdown(stage: &mut BlockStage, outer: &Context) -> Result<()> {
    prepare(stage, outer);
    // SAFETY: the enclosing node's invocation token exclusively owns this stage.
    let status = unsafe {
        stage
            .kernel
            .shutdown(&mut stage.context as *mut Context as *mut c_void)
    };
    crate::invocation::finish(&mut stage.context, &stage.contract.output_types, status)
}

fn invoke_process(stage: &mut BlockStage, packet: Packet, outer: &Context) -> Result<Vec<Packet>> {
    prepare(stage, outer);
    stage.context.input_ts = packet.timestamp();
    stage.context.inputs[0] = Some(packet);
    let result = crate::invocation::check_inputs(&stage.context, &stage.contract.input_types)
        .and_then(|()| {
            // SAFETY: the enclosing node's invocation token exclusively owns this stage.
            let status = unsafe {
                stage
                    .kernel
                    .process(&mut stage.context as *mut Context as *mut c_void)
            };
            if stage.context.continue_streaming && status == 0 {
                stage.context.continue_streaming = false;
                stage.context.discard_staging();
                return Err(Error::Kernel(format!(
                    "[{}] continue_streaming is not supported inside manual block stages",
                    stage.context.node_name
                )));
            }
            crate::invocation::finish(&mut stage.context, &stage.contract.output_types, status)
        });
    stage.context.clear_inputs();
    result?;
    Ok(std::mem::take(&mut stage.context.staging[0]))
}

fn invoke_end_run(
    stage: &mut BlockStage,
    outer: &Context,
    termination: RunTermination,
) -> Result<Vec<Packet>> {
    prepare(stage, outer);
    stage.context.termination_kind = termination.termination_kind();
    // SAFETY: the enclosing node's invocation token exclusively owns this stage.
    let status = unsafe {
        stage.kernel.end_run(
            &mut stage.context as *mut Context as *mut c_void,
            &termination,
        )
    };
    crate::invocation::finish(&mut stage.context, &stage.contract.output_types, status)?;
    Ok(std::mem::take(&mut stage.context.staging[0]))
}

fn end_attempted(
    state: &mut BlockState,
    attempted: &[usize],
    outer: &Context,
    termination: RunTermination,
) {
    for &index in attempted.iter().rev() {
        let stage = &mut state.stages[index];
        if !stage.run_attempted || stage.run_ended {
            continue;
        }
        stage.run_active = false;
        stage.run_ended = true;
        if let Err(error) = invoke_end_run(stage, outer, termination.clone()) {
            record_cleanup(outer, stage, CleanupPhase::EndRun, error);
        }
    }
}

fn record_cleanup(outer: &Context, stage: &BlockStage, phase: CleanupPhase, error: Error) {
    outer.shared.record_cleanup(
        phase,
        Some(&stage.context.node_name),
        stage.kernel.kernel_name(),
        error,
    );
}

fn process_from(
    stages: &mut [BlockStage],
    start: usize,
    packets: Vec<Packet>,
    outer: &Context,
) -> Result<Vec<Packet>> {
    process_from_detailed(stages, start, packets, outer).map_err(|(_, error)| error)
}

fn process_from_detailed(
    stages: &mut [BlockStage],
    start: usize,
    mut packets: Vec<Packet>,
    outer: &Context,
) -> std::result::Result<Vec<Packet>, (usize, Error)> {
    for (offset, stage) in stages[start..].iter_mut().enumerate() {
        let mut next = Vec::new();
        for packet in packets {
            next.extend(
                invoke_process(stage, packet, outer).map_err(|error| (start + offset, error))?,
            );
        }
        packets = next;
    }
    Ok(packets)
}
