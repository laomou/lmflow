//! Live runtime control plane for graph nodes (zero-downtime option updates).

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::config::RouteConfig;
use crate::context::{Context, Options};
use crate::options_control::{
    apply_options_update, parse_options_object_json, OptionsUpdateMode, PendingOptionUpdate,
};
use crate::runtime;
use crate::status::{code, Error, Result};
use crate::timestamp::Timestamp;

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
                if sc.shutdown || sc.close_started || sc.closed {
                    return Err(Error::State(format!(
                        "node `{}` has already closed or shut down",
                        node.name
                    )));
                }
                if node.kernel.is_route() {
                    let output_names: BTreeSet<String> =
                        node.out_ports.names().iter().cloned().collect();
                    let version = sc.options.enqueue_route(
                        &node.name,
                        patch,
                        mode,
                        effective_ts,
                        |yaml| {
                            let cfg = RouteConfig::from_yaml_value(yaml)?;
                            cfg.validate_for_outputs("options", &node.name, &output_names)?;
                            Ok(cfg)
                        },
                    )?;
                    if !sc.initialize_attempted && effective_ts.is_none() {
                        let due = sc.options.drain_immediate();
                        let (_, last_route) = sc.options.apply_due_without_hook(due);
                        if let Some(cfg) = last_route {
                            let _ = node.kernel.swap_route_config(cfg);
                        }
                    }
                    return Ok(version);
                }
                if !sc.initialize_attempted && effective_ts.is_none() {
                    let (version, _) = sc.options.apply_uninitialized(patch, mode);
                    return Ok(version);
                }
                sc.options
                    .enqueue_regular(&node.name, patch, mode, effective_ts)
            }
            OptionTarget::BlockStage { node: n, stage } => {
                let node = &self.nodes[n];
                let mut sc = node.sched.lock().expect("scheduler lock poisoned");
                if sc.shutdown || sc.close_started || sc.closed {
                    return Err(Error::State(format!(
                        "node `{}` has already closed or shut down",
                        node.name
                    )));
                }
                let init_attempted = sc.initialize_attempted;
                let stage_opts = sc.block_stage_options.get_mut(stage).ok_or_else(|| {
                    Error::NotFound(format!("block stage `{node_name}` not found"))
                })?;
                if !init_attempted && effective_ts.is_none() {
                    let (version, _) = stage_opts.apply_uninitialized(patch, mode);
                    return Ok(version);
                }
                stage_opts.enqueue_regular(node_name, patch, mode, effective_ts)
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
                Ok((
                    sc.options.active.json().to_string(),
                    sc.options.active_version,
                ))
            }
            OptionTarget::BlockStage { node: n, stage } => {
                let node = &self.nodes[n];
                let sc = node.sched.lock().expect("scheduler lock poisoned");
                let stage_opts = sc.block_stage_options.get(stage).ok_or_else(|| {
                    Error::NotFound(format!("block stage `{node_name}` not found"))
                })?;
                Ok((
                    stage_opts.active.json().to_string(),
                    stage_opts.active_version,
                ))
            }
        }
    }

    /// Release an unused exclusive `hook_active` gate when an invocation exits early
    /// due to graph cancellation or a fatal graph error.
    pub(super) fn release_unrun_options_hook(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let ctx = unsafe { node.ctx_slot(slot) };
        ctx.pending_option_updates.clear();
        ctx.pending_block_option_updates.clear();
        let claimed = std::mem::take(&mut ctx.options_hook_claimed);
        if claimed {
            node.sched
                .lock()
                .expect("scheduler lock poisoned")
                .options
                .hook_active = false;
            if node.max_in_flight > 1 {
                self.schedule_node(n);
            }
        }
    }

    /// Re-queue drained option updates when an invocation fails input validation before
    /// `Process` (e.g. `on_error: skip`), so live updates are never silently dropped.
    pub(super) fn requeue_unrun_options_hook(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let ctx = unsafe { node.ctx_slot(slot) };
        let pending = std::mem::take(&mut ctx.pending_option_updates);
        let block_pending = std::mem::take(&mut ctx.pending_block_option_updates);
        let claimed = std::mem::take(&mut ctx.options_hook_claimed);
        if pending.is_empty() && block_pending.is_empty() && !claimed {
            return;
        }
        let mut sc = node.sched.lock().expect("scheduler lock poisoned");
        if !pending.is_empty() {
            sc.options.requeue_front(pending);
        }
        if !block_pending.is_empty() {
            for (stage_idx, upd) in block_pending.into_iter().rev() {
                if let Some(stage_opts) = sc.block_stage_options.get_mut(stage_idx) {
                    stage_opts.pending_immediate.push_front(upd);
                }
            }
        }
        if claimed {
            sc.options.hook_active = false;
        }
    }

    /// Run pending `on_options_updated` hooks on the worker thread with zero engine
    /// locks held (R1). Failing hooks roll back per update without dropping the frame.
    pub(super) fn apply_pending_options_for_run_node(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let ctx = unsafe { node.ctx_slot(slot) };
        let pending = std::mem::take(&mut ctx.pending_option_updates);
        let claimed_gate = std::mem::take(&mut ctx.options_hook_claimed);
        if !pending.is_empty() || claimed_gate {
            self.run_node_option_hooks(n, ctx, pending, claimed_gate);
        }
        let block_pending = std::mem::take(&mut ctx.pending_block_option_updates);
        if !block_pending.is_empty() {
            self.run_block_option_hooks(n, ctx, block_pending);
        }
    }

    /// Deliver immediate option updates queued while an already-initialized graph was
    /// in `State::Initialized` (after `reset()`) right before `BeginRun`.
    pub(super) fn apply_pre_run_pending_options(&self, n: NodeId) {
        let node = &self.nodes[n];
        let (pending, block_pending, route_due) = {
            let mut sc = node.sched.lock().expect("scheduler lock poisoned");
            let mut route_due = None;
            let mut pending = Vec::new();
            if sc.options.has_pending_immediate() {
                let due = sc.options.drain_immediate();
                if node.kernel.has_options_hook() {
                    pending = due;
                } else {
                    let (applied, last_route) = sc.options.apply_due_without_hook(due);
                    if applied > 0 {
                        node.stats
                            .options_updates_applied
                            .fetch_add(applied as u64, Ordering::Relaxed);
                    }
                    route_due = last_route;
                }
            }
            let mut block_pending = Vec::new();
            for (stage_idx, stage_opts) in sc.block_stage_options.iter_mut().enumerate() {
                if stage_opts.has_pending_immediate() {
                    for upd in stage_opts.drain_immediate() {
                        block_pending.push((stage_idx, upd));
                    }
                }
            }
            (pending, block_pending, route_due)
        };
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
        let (active_opts, active_ver, stage_snapshots) = {
            let sc = node.sched.lock().expect("scheduler lock poisoned");
            let stages: Vec<(Arc<Options>, u64)> = sc
                .block_stage_options
                .iter()
                .map(|st| (st.active.clone(), st.active_version))
                .collect();
            (sc.options.active.clone(), sc.options.active_version, stages)
        };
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
        let mut warnings = Vec::new();

        for upd in pending {
            let cand_raw = apply_options_update(&committed_raw, &upd.patch, upd.mode);
            let cand_opts = Arc::new(Options::new(cand_raw.clone()));
            ctx.options = cand_opts.clone();
            ctx.options_version = upd.target_version;
            ctx.in_options_hook = true;
            ctx.error_msg = None;
            ctx.output_failed = false;
            let rc = match catch_unwind(AssertUnwindSafe(|| unsafe {
                runtime::with_graph_callback(self.shared.graph_id(), || {
                    node.kernel
                        .on_options_updated(ctx as *mut Context as *mut c_void)
                })
            })) {
                Ok(rc) => rc,
                Err(_) => {
                    ctx.set_error("kernel panicked inside on_options_updated");
                    code::PANIC
                }
            };
            ctx.in_options_hook = false;
            ctx.output_failed = false;
            ctx.source_done = false;
            ctx.source_yield = None;
            ctx.continue_streaming = false;
            ctx.discard_staging();
            if rc == 0 {
                ctx.error_msg = None;
                committed_raw = cand_raw;
                committed_opts = cand_opts;
                committed_ver = upd.target_version;
                applied += 1;
            } else {
                let err = ctx.take_error(rc);
                ctx.options = committed_opts.clone();
                ctx.options_version = committed_ver;
                rejected += 1;
                warnings.push(format!(
                    "node `{}`: live options update v{} rejected by on_options_updated (rolled back to v{}): {}",
                    node.name, upd.target_version, committed_ver, err
                ));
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
        {
            let mut sc = node.sched.lock().expect("scheduler lock poisoned");
            sc.options.active_raw = committed_raw;
            sc.options.active = committed_opts;
            sc.options.active_version = committed_ver;
            if claimed_gate {
                sc.options.hook_active = false;
            }
        }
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
        let mut stage_states: Vec<(serde_yaml::Value, Arc<Options>, u64)> = {
            let sc = node.sched.lock().expect("scheduler lock poisoned");
            sc.block_stage_options
                .iter()
                .map(|st| (st.active_raw.clone(), st.active.clone(), st.active_version))
                .collect()
        };
        let mut applied = 0u64;
        let mut rejected = 0u64;
        let mut warnings = Vec::new();

        for (stage_idx, upd) in pending {
            let Some((cur_raw, cur_opts, cur_ver)) = stage_states.get_mut(stage_idx) else {
                continue;
            };
            let cand_raw = apply_options_update(cur_raw, &upd.patch, upd.mode);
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
                    *cur_raw = cand_raw;
                    *cur_opts = cand_opts;
                    *cur_ver = upd.target_version;
                    applied += 1;
                }
                Err(err) => {
                    rejected += 1;
                    let stage_label = block
                        .stage_names()
                        .get(stage_idx)
                        .map(String::as_str)
                        .unwrap_or(node.name.as_str());
                    warnings.push(format!(
                        "node `{}`: live options update v{} rejected (rolled back to v{}): {}",
                        stage_label, upd.target_version, *cur_ver, err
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
        {
            let mut sc = node.sched.lock().expect("scheduler lock poisoned");
            for (dst, (raw, opts, ver)) in sc.block_stage_options.iter_mut().zip(stage_states) {
                dst.active_raw = raw;
                dst.active = opts;
                dst.active_version = ver;
            }
        }
        for w in warnings {
            runtime::log_warn(&w);
        }
    }
}
