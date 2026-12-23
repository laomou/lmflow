//! Live runtime control plane for graph nodes (zero-downtime option updates).

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::config::RouteConfig;
use crate::context::{Context, Options};
use crate::invocation;
use crate::options_control::{
    apply_options_update, parse_options_object_json, NodeOptionsStatus, OptionsUpdateMode,
    PendingOptionUpdate,
};
use crate::runtime;
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

use super::node::OptionsHookCommit;
use super::{GraphInner, NodeId, State};

/// Target resolved from a node or block-stage name in `GraphInner::node_by_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OptionTarget {
    Node(NodeId),
    BlockStage { node: NodeId, stage: usize },
}

impl GraphInner {
    pub(super) fn update_node_options(
        &self,
        node_name: &str,
        options_json: &str,
        mode: OptionsUpdateMode,
        effective_ts: Option<Timestamp>,
    ) -> Result<u64> {
        // Coordinate external host calls with start()/reset()/shutdown() without
        // blocking reentrant updates from inside graph callbacks.
        let _lifecycle = if runtime::is_graph_callback(self.shared.graph_id()) {
            None
        } else {
            Some(self.try_registration("update_node_options")?)
        };
        if self.instance_shutdown.load(Ordering::Acquire)
            || self.lifecycle_failed.load(Ordering::Acquire)
            || self.state() == State::Terminated
        {
            return Err(Error::State(
                "cannot update node options on a terminated or shut-down graph".into(),
            ));
        }
        let target = *self.node_by_name.get(node_name).ok_or_else(|| {
            let suggestion = crate::diagnostic::did_you_mean(
                node_name,
                self.node_by_name.keys().map(String::as_str),
            );
            Error::NotFound(format!(
                "node `{node_name}` does not exist in graph{suggestion}"
            ))
        })?;
        let patch = parse_options_object_json(options_json)?;

        match target {
            OptionTarget::Node(n) => {
                let node = &self.nodes[n];
                if let Some(block) = node.kernel.block_runtime() {
                    return Err(Error::InvalidArg(format!(
                        "node `{}` is a block node; update one of its stage names instead: [{}]",
                        node.name,
                        block.stage_names().join(", ")
                    )));
                }
                let mut sc = node.sched.lock().expect("scheduler lock poisoned");
                if node.kernel.is_route() {
                    let output_names: BTreeSet<String> =
                        node.out_ports.names().iter().cloned().collect();
                    let (version, immediate_swap) =
                        sc.enqueue_route_options(&node.name, patch, mode, effective_ts, |yaml| {
                            let cfg = RouteConfig::from_yaml_value(yaml)?;
                            cfg.validate_for_outputs("options", &node.name, &output_names)?;
                            Ok(cfg)
                        })?;
                    if let Some(cfg) = immediate_swap {
                        let _ = node.kernel.swap_route_config(cfg);
                    }
                    return Ok(version);
                }
                sc.enqueue_node_options(&node.name, patch, mode, effective_ts)
            }
            OptionTarget::BlockStage { node: n, stage } => {
                let node = &self.nodes[n];
                let mut sc = node.sched.lock().expect("scheduler lock poisoned");
                sc.enqueue_block_stage_options(
                    &node.name,
                    node_name,
                    stage,
                    patch,
                    mode,
                    effective_ts,
                )
            }
        }
    }

    pub(super) fn node_options_json(&self, node_name: &str) -> Result<(String, u64)> {
        let target = *self.node_by_name.get(node_name).ok_or_else(|| {
            let suggestion = crate::diagnostic::did_you_mean(
                node_name,
                self.node_by_name.keys().map(String::as_str),
            );
            Error::NotFound(format!(
                "node `{node_name}` does not exist in graph{suggestion}"
            ))
        })?;
        match target {
            OptionTarget::Node(n) => {
                let node = &self.nodes[n];
                if node.kernel.block_runtime().is_some() {
                    return Err(Error::InvalidArg(format!(
                        "node `{}` is a block node; query an inner stage name instead",
                        node.name
                    )));
                }
                let sc = node.sched.lock().expect("scheduler lock poisoned");
                Ok(sc.active_node_options_json())
            }
            OptionTarget::BlockStage { node: n, stage } => {
                let node = &self.nodes[n];
                let sc = node.sched.lock().expect("scheduler lock poisoned");
                sc.active_block_stage_options_json(stage)
                    .ok_or_else(|| Error::NotFound(format!("block stage `{node_name}` not found")))
            }
        }
    }

    pub(super) fn node_options_status(&self, node_name: &str) -> Result<NodeOptionsStatus> {
        let target = *self.node_by_name.get(node_name).ok_or_else(|| {
            let suggestion = crate::diagnostic::did_you_mean(
                node_name,
                self.node_by_name.keys().map(String::as_str),
            );
            Error::NotFound(format!(
                "node `{node_name}` does not exist in graph{suggestion}"
            ))
        })?;
        match target {
            OptionTarget::Node(n) => {
                let node = &self.nodes[n];
                if let Some(block) = node.kernel.block_runtime() {
                    return Err(Error::InvalidArg(format!(
                        "node `{}` is a block node; query one of its stage names instead: [{}]",
                        node.name,
                        block.stage_names().join(", ")
                    )));
                }
                let sc = node.sched.lock().expect("scheduler lock poisoned");
                Ok(sc.active_node_options_status())
            }
            OptionTarget::BlockStage { node: n, stage } => {
                let node = &self.nodes[n];
                let sc = node.sched.lock().expect("scheduler lock poisoned");
                sc.active_block_stage_options_status(stage)
                    .ok_or_else(|| Error::NotFound(format!("block stage `{node_name}` not found")))
            }
        }
    }

    pub(super) fn block_stage_names(&self, node_name: &str) -> Option<Vec<String>> {
        let OptionTarget::Node(n) = *self.node_by_name.get(node_name)? else {
            return None;
        };
        let block = self.nodes[n].kernel.block_runtime()?;
        Some(block.stage_names().to_vec())
    }

    pub(super) fn node_output_ports(&self, node_name: &str) -> Option<Vec<String>> {
        let OptionTarget::Node(n) = *self.node_by_name.get(node_name)? else {
            return None;
        };
        Some(self.nodes[n].out_ports.names().to_vec())
    }

    pub(super) fn is_route_node(&self, node_name: &str) -> bool {
        matches!(
            self.node_by_name.get(node_name),
            Some(&OptionTarget::Node(n)) if self.nodes[n].kernel.is_route()
        )
    }

    /// Release an unused exclusive `hook_active` gate when an invocation exits early
    /// due to graph cancellation or a fatal graph error.
    pub(super) fn release_unrun_options_hook(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let claimed = unsafe { node.slot_transport(slot) }.clear_option_hooks();
        if claimed {
            node.sched
                .lock()
                .expect("scheduler lock poisoned")
                .release_options_hook_gate();
            if node.max_in_flight > 1 {
                self.schedule_node(n);
            }
        }
    }

    /// Re-queue drained option updates when an invocation fails input validation before
    /// `Process` (e.g. `on_error: skip`), so live updates are never silently dropped.
    pub(super) fn requeue_unrun_options_hook(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let (pending, block_pending, claimed) =
            unsafe { node.slot_transport(slot) }.take_option_hooks();
        if pending.is_empty() && block_pending.is_empty() && !claimed {
            return;
        }
        node.sched
            .lock()
            .expect("scheduler lock poisoned")
            .requeue_unrun_options(pending, block_pending, claimed);
    }

    /// Run pending `on_options_updated` hooks on the worker thread with zero engine
    /// locks held (R1). Failing hooks roll back per update without dropping the frame.
    pub(super) fn apply_pending_options_for_run_node(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let (pending, block_pending, claimed_gate) =
            unsafe { node.slot_transport(slot) }.take_option_hooks();
        let ctx = unsafe { node.ctx_slot(slot) };
        if !pending.is_empty() || claimed_gate {
            self.run_node_option_hooks(n, ctx, pending, claimed_gate);
        }
        if !block_pending.is_empty() {
            self.run_block_option_hooks(n, ctx, block_pending);
        }
    }

    /// Deliver immediate option updates queued while an already-initialized graph was
    /// in `State::Initialized` (after `reset()`) right before `BeginRun`.
    pub(super) fn apply_pre_run_pending_options(&self, n: NodeId) {
        let node = &self.nodes[n];
        let super::node::PreRunOptionsDrain {
            pending,
            block_pending,
            route_due,
            applied_without_hook,
        } = node
            .sched
            .lock()
            .expect("scheduler lock poisoned")
            .drain_pre_run_immediate_options(node.kernel.has_options_hook());
        if applied_without_hook > 0 {
            node.stats
                .options_updates_applied
                .fetch_add(applied_without_hook as u64, Ordering::Relaxed);
        }
        if let Some(cfg) = route_due {
            let _ = node.kernel.swap_route_config(cfg);
        }
        if !pending.is_empty() {
            let ctx0 = unsafe { node.ctx_slot(0) };
            self.run_node_option_hooks(n, ctx0, pending, false);
        }
        if !block_pending.is_empty() {
            let ctx0 = unsafe { node.ctx_slot(0) };
            self.run_block_option_hooks(n, ctx0, block_pending);
        }
        // Sync committed options snapshot onto every slot before BeginRun.
        let super::node::ActiveOptionsSnapshot {
            active: active_opts,
            active_version: active_ver,
            stage_snapshots,
        } = node
            .sched
            .lock()
            .expect("scheduler lock poisoned")
            .snapshot_active_options();
        for slot in 0..node.max_in_flight {
            let ctx = unsafe { node.ctx_slot(slot) };
            ctx.options = active_opts.clone();
            ctx.options_version = active_ver;
        }
        if let Some(block) = node.kernel.block_runtime() {
            for (idx, (opts, ver)) in stage_snapshots.into_iter().enumerate() {
                block.stage_set_options(idx, opts, ver);
            }
        }
    }

    fn run_node_option_hooks(
        &self,
        n: NodeId,
        ctx: &mut Context,
        pending: Vec<PendingOptionUpdate>,
        claimed_gate: bool,
    ) {
        let node = &self.nodes[n];
        let mut committed_raw = ctx.options.root().clone();
        let mut committed_opts = ctx.options.clone();
        let mut committed_ver = ctx.options_version;
        let mut applied = 0u64;
        let mut rejected = 0u64;
        let mut last_rejection: Option<Option<(u64, String)>> = None;
        let mut warnings = Vec::new();

        for upd in pending {
            let cand_raw = apply_options_update(&committed_raw, &upd.patch, upd.mode);
            let cand_opts = Arc::new(Options::new(cand_raw.clone()));
            match invocation::run_options_hook(
                ctx,
                cand_opts.clone(),
                upd.target_version,
                |raw_ctx| unsafe {
                    runtime::with_graph_callback(self.shared.graph_id(), || {
                        node.kernel.on_options_updated(raw_ctx)
                    })
                },
            ) {
                Ok(()) => {
                    committed_raw = cand_raw;
                    committed_opts = cand_opts;
                    committed_ver = upd.target_version;
                    applied += 1;
                    last_rejection = Some(None);
                }
                Err(err) => {
                    rejected += 1;
                    last_rejection = Some(Some((upd.target_version, err.to_string())));
                    warnings.push(format!(
                        "node `{}`: live options update v{} rejected by on_options_updated (rolled back to v{}): {}",
                        node.name, upd.target_version, committed_ver, err
                    ));
                }
            }
        }

        if applied > 0 {
            node.stats
                .options_updates_applied
                .fetch_add(applied, Ordering::Relaxed);
        }
        if rejected > 0 {
            node.stats
                .options_updates_rejected
                .fetch_add(rejected, Ordering::Relaxed);
        }
        node.sched
            .lock()
            .expect("scheduler lock poisoned")
            .commit_node_options_hook(
                OptionsHookCommit {
                    raw: committed_raw,
                    opts: committed_opts,
                    version: committed_ver,
                    applied,
                    rejected,
                    last_rejection,
                },
                claimed_gate,
            );
        for w in warnings {
            runtime::log_warn(&w);
        }
        if claimed_gate && node.max_in_flight > 1 {
            self.schedule_node(n);
        }
    }

    fn run_block_option_hooks(
        &self,
        n: NodeId,
        outer_ctx: &Context,
        pending: Vec<(usize, PendingOptionUpdate)>,
    ) {
        let node = &self.nodes[n];
        let Some(block) = node.kernel.block_runtime() else {
            return;
        };
        // Snapshot committed state for all stages once under sched lock.
        let mut stage_states = node
            .sched
            .lock()
            .expect("scheduler lock poisoned")
            .snapshot_block_stage_options();
        let mut applied = 0u64;
        let mut rejected = 0u64;
        let mut warnings = Vec::new();

        for (stage_idx, upd) in pending {
            let Some(st) = stage_states.get_mut(stage_idx) else {
                continue;
            };
            let cand_raw = apply_options_update(&st.raw, &upd.patch, upd.mode);
            let cand_opts = Arc::new(Options::new(cand_raw.clone()));
            let res = if block.stage_has_options_hook(stage_idx) {
                runtime::with_graph_callback(self.shared.graph_id(), || {
                    block.stage_apply_options_hook(
                        stage_idx,
                        cand_opts.clone(),
                        upd.target_version,
                        outer_ctx.input_ts,
                        outer_ctx,
                    )
                })
            } else {
                block.stage_set_options(stage_idx, cand_opts.clone(), upd.target_version);
                Ok(())
            };
            match res {
                Ok(()) => {
                    st.raw = cand_raw;
                    st.opts = cand_opts;
                    st.version = upd.target_version;
                    st.applied += 1;
                    st.last_rejection = Some(None);
                    applied += 1;
                }
                Err(err) => {
                    st.rejected += 1;
                    st.last_rejection = Some(Some((upd.target_version, err.to_string())));
                    rejected += 1;
                    let stage_label = block
                        .stage_names()
                        .get(stage_idx)
                        .map(String::as_str)
                        .unwrap_or(node.name.as_str());
                    warnings.push(format!(
                        "node `{}`: live options update v{} rejected (rolled back to v{}): {}",
                        stage_label, upd.target_version, st.version, err
                    ));
                }
            }
        }

        if applied > 0 {
            node.stats
                .options_updates_applied
                .fetch_add(applied, Ordering::Relaxed);
        }
        if rejected > 0 {
            node.stats
                .options_updates_rejected
                .fetch_add(rejected, Ordering::Relaxed);
        }
        node.sched
            .lock()
            .expect("scheduler lock poisoned")
            .commit_block_stage_options(stage_states);
        for w in warnings {
            runtime::log_warn(&w);
        }
    }
}
