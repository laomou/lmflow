use super::scheduler::KernelPhase;
use super::*;

#[cfg(test)]
thread_local! {
    static SHUTDOWN_CANCEL_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
pub(crate) fn set_shutdown_cancel_hook(hook: Box<dyn FnOnce()>) {
    SHUTDOWN_CANCEL_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(hook);
    });
}

// Graph start, shutdown, reset, and wait state machine.

impl Graph {
    /// Start execution. A fatal Open error is retained and returned on subsequent
    /// attempts; missing required side packets may be supplied before retrying.
    pub fn start(&self) -> Result<()> {
        self.inner.start()
    }

    pub fn reset(&self) -> Result<()> {
        self.inner.reset()
    }

    /// Wait for normal completion or cancellation-driven shutdown.
    ///
    /// An unfinished graph with open inputs returns an open-input `State` error.
    /// For an unfinished graph, if `cancel()` completed before this call, forced
    /// shutdown instead finishes with `Error::Cancelled`; a concurrent cancel may
    /// linearize on either side of the open-input check.
    pub fn wait_done(&self) -> Result<()> {
        self.inner.wait_done(None)
    }

    pub fn wait_until_idle(&self) -> Result<()> {
        self.inner.wait_until_idle(None)
    }

    /// Cancel any active run, drain it, and shut down every initialized kernel
    /// instance exactly once. Cleanup failures are returned separately from the
    /// run's primary termination.
    pub fn shutdown(&self) -> Result<crate::lifecycle::CleanupReport> {
        self.inner.shutdown()
    }

    pub fn cleanup_report(&self) -> crate::lifecycle::CleanupReport {
        self.inner.shared.cleanup_report()
    }

    pub fn termination(&self) -> Option<crate::lifecycle::RunTermination> {
        self.inner.shared.termination()
    }
}

/// Result of one close attempt. Blocked still means the host Close callback
/// ran; its output staging merely has to wait for downstream capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CloseAdvance {
    NotReady,
    Completed,
    Blocked,
}

impl GraphInner {
    /// End one attempted run during start failure cleanup. Every BeginRun attempt owes EndRun,
    /// including the callback that returned an error.
    pub(super) fn end_run_after_failed_start(&self, n: NodeId) {
        let node = &self.nodes[n];
        let should_end = {
            let mut sched = node.sched.lock().expect("scheduler lock poisoned");
            if !sched.run_active || sched.close_started || sched.shutdown {
                false
            } else {
                sched.close_started = true;
                sched.run_active = false;
                true
            }
        };
        if !should_end {
            return;
        }
        {
            let ctx = unsafe { node.ctx_slot(0) };
            ctx.reset();
            ctx.termination_kind = self.shared.end_run_termination().termination_kind();
            ctx.input_ts = Timestamp::done();
        }
        let rc = self.call_kernel(n, 0, KernelPhase::EndRun);
        if let Err(error) = self.finish_callback(n, 0, rc) {
            self.shared.record_cleanup(
                crate::lifecycle::CleanupPhase::EndRun,
                Some(&node.name),
                node.kernel.kernel_name(),
                error,
            );
        }
        unsafe { node.ctx_slot(0) }.clear_inputs();
        unsafe { node.ctx_slot(0) }.discard_staging();
    }

    /// Final teardown for one instance. The attempted flag includes a failing Initialize callback.
    pub(super) fn shutdown_node(&self, n: NodeId) {
        let node = &self.nodes[n];
        let should_shutdown = {
            let mut sched = node.sched.lock().expect("scheduler lock poisoned");
            if sched.shutdown || !sched.initialize_attempted {
                false
            } else {
                sched.shutdown = true;
                sched.run_active = false;
                true
            }
        };
        if !should_shutdown {
            return;
        }
        {
            let ctx = unsafe { node.ctx_slot(0) };
            ctx.reset();
            ctx.termination_kind = self.shared.termination_kind();
            ctx.input_ts = Timestamp::done();
        }
        let rc = self.call_kernel(n, 0, KernelPhase::Shutdown);
        if let Err(error) = self.finish_callback(n, 0, rc) {
            self.shared.record_cleanup(
                crate::lifecycle::CleanupPhase::Shutdown,
                Some(&node.name),
                node.kernel.kernel_name(),
                error,
            );
        }
        unsafe { node.ctx_slot(0) }.clear_inputs();
        unsafe { node.ctx_slot(0) }.discard_staging();
    }

    /// Shut down every attempted instance in reverse deterministic configuration order.
    pub(super) fn shutdown_instances(&self) -> crate::lifecycle::CleanupReport {
        for n in (0..self.nodes.len()).rev() {
            self.shutdown_node(n);
        }
        self.instance_shutdown.store(true, Ordering::Release);
        self.shared.cleanup_report()
    }

    pub(super) fn fail_start(&self, error: Error) -> Error {
        self.shared.record_error(error.clone());
        self.lifecycle_failed.store(true, Ordering::Release);
        error
    }
}

impl GraphInner {
    /// 一次调用完成后:尽力再填满容量(并行调度多个 in-flight),并尝试关闭。
    pub(super) fn finish(&self, n: NodeId) {
        self.schedule_source_resumption(n);
        self.schedule_node(n);
        // A delegated Process callback already owns the graph-wide serial token.
        // Close must be a separate pump step rather than a nested host callback.
        if !self.executors[self.nodes[n].executor].is_delegating() {
            let _ = self.maybe_close(n);
        }
        self.mark_close_candidate(n);
    }

    /// Record that a node can make Close progress without scanning the whole graph
    /// on every delegated Process step. Readiness is monotonic until Close starts:
    /// all inputs are closed and drained, and no invocation still owns a slot.
    pub(super) fn mark_close_candidate(&self, n: NodeId) -> bool {
        let node = &self.nodes[n];
        let force = self.shared.has_error() || self.shared.is_cancelled();
        // Cheap atomic prefilter: an open input cannot become close-ready, so
        // avoid taking the scheduler lock on the normal per-packet hot path.
        if !force {
            if node.is_source() {
                if !node.source.is_done() {
                    return false;
                }
            } else if node
                .driving_ports()
                .any(|port| !node.input_ports[port].is_closed(Ordering::SeqCst))
            {
                return false;
            }
        }
        let ready = {
            let sched = node.sched.lock().expect("scheduler lock poisoned");
            sched.opened
                && sched.run_active
                && !sched.close_started
                && sched.in_flight == 0
                && (force || node.all_inputs_closed_and_drained())
        };
        if !ready || node.close_ready.load(Ordering::Acquire) {
            return false;
        }
        // Publish the count before the flag. A concurrent clear may observe the
        // old flag and skip its decrement, but it can never make the count
        // underflow or lose this candidate. If another mark won the CAS, undo
        // our reservation instead.
        self.close_ready_count.fetch_add(1, Ordering::Release);
        if node
            .close_ready
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.close_ready_count.fetch_sub(1, Ordering::Release);
            return false;
        }
        true
    }

    pub(super) fn dispatch_close_candidate(&self, n: NodeId) {
        let executor = &self.executors[self.nodes[n].executor];
        if !executor.is_delegating() && executor.submit_close(n) {
            self.notify_activity();
        }
    }

    pub(super) fn advance_close_on_worker(&self, n: NodeId) {
        self.clear_close_candidate(n);
        let _ = self.maybe_close(n);
        self.notify_activity();
    }

    /// True only when no graph input, active source, in-flight/flushing
    /// invocation, or queued forward packet remains anywhere in the graph.
    ///
    /// Scanning in forward topological order (`forward_topo`) prevents a
    /// false positive where an upstream node moves work into a downstream
    /// queue after the downstream node was already inspected.
    fn is_graph_naturally_draining(&self) -> bool {
        if !self.graph_inputs.iter().all(|&e| self.edges[e].is_closed()) {
            return false;
        }
        for &node_id in &self.forward_topo {
            let node = &self.nodes[node_id];
            if node.is_source() && !node.source.is_done() {
                return false;
            }
            let sched = node.sched.lock().expect("scheduler lock poisoned");
            if sched.in_flight != 0 || sched.flushing || sched.blocked_flush.is_some() {
                return false;
            }
            if node.driving_ports().any(|port| node.queue_len(port) != 0) {
                return false;
            }
        }
        true
    }

    fn clear_close_candidate(&self, n: NodeId) {
        if self.nodes[n].close_ready.swap(false, Ordering::AcqRel) {
            self.close_ready_count.fetch_sub(1, Ordering::Release);
        }
    }

    /// 关流推进:所有输入已关且排空 → close 算子 → 关自己的输出边 → 递归下游。
    pub(super) fn maybe_close(&self, n: NodeId) -> CloseAdvance {
        let node = &self.nodes[n];
        let force = self.shared.has_error() || self.shared.is_cancelled();
        let generation = self.blocked_flush_generation.load(Ordering::Acquire);

        // 在锁下**认领**关流:并发时(宿主线程与工作线程可能同时到这里)
        // 只有一个线程能置位 close_started,从而保证算子的 Close 只被调用一次。
        // in_flight != 0 表示还有并行调用在跑或等待刷新 —— 必须全部落地才能关。
        let cancel_batch_gen = {
            let mut s = node.sched.lock().expect("scheduler lock poisoned");
            if s.close_started || s.in_flight != 0 || !s.opened || !s.run_active {
                return CloseAdvance::NotReady;
            }
            if !force && !node.all_inputs_closed_and_drained() {
                return CloseAdvance::NotReady;
            }
            s.close_started = true;
            s.batch_wait.take().map(|wait| {
                node.batch_wake_gen.fetch_add(1, Ordering::AcqRel);
                wait.generation
            })
        };
        if let Some(generation) = cancel_batch_gen {
            self.executors[node.executor].cancel_batch_wake(n, generation);
        }

        // Feedback registers and sticky caches never participate in readiness or
        // termination, so a normal close can leave their latest value queued
        // indefinitely. Retire them as soon as the consumer permanently closes;
        // later producer sends observe the closed/retired latch and are discarded.
        let mut retired_feedback = Vec::new();
        let mut retired_sticky = Vec::new();
        for input in &node.input_ports {
            if input.is_back_edge {
                let (dropped, discarded) = input.retire_feedback(&self.shared);
                retired_feedback.push((input.edge, dropped, discarded));
            } else if input.is_sticky {
                retired_sticky.extend(input.retire_sticky(&self.shared));
            }
        }
        for &(edge, dropped, _) in &retired_feedback {
            if dropped > 0 {
                self.note_dropped(edge, dropped, InputDropCause::FeedbackRegisterClosed);
            }
        }
        // Destructors may reenter the graph. All queue/scheduler locks are released
        // and every affected edge counter is current before any payload is dropped.
        drop(retired_feedback);
        drop(retired_sticky);
        if node
            .input_ports
            .iter()
            .any(|input| input.is_back_edge || input.is_sticky)
        {
            self.notify_activity();
        }

        if force {
            self.discard_queued_inputs(n);
        } else if self.is_graph_naturally_draining() {
            // The whole graph has finished all non-EndRun work and is draining
            // naturally. Reserve that outcome so a cancel from EndRun or a
            // concurrent host thread is late, while delaying the public Normal
            // claim until output-close observers have run and can still report a
            // primary error. If any graph input, source, or downstream forward
            // workload is still active, cancellation must remain able to force
            // the graph-wide close and discard staged EndRun output.
            self.shared.begin_normal_close();
        }

        // 此刻 in_flight==0,所有槽空闲;Close 是串行的,用槽 0。
        {
            let ctx = unsafe { node.ctx_slot(0) };
            ctx.reset();
            ctx.termination_kind = self.shared.end_run_termination().termination_kind();
            ctx.input_ts = Timestamp::done();
        }
        let rc = self.call_kernel(n, 0, KernelPhase::EndRun);
        node.sched
            .lock()
            .expect("scheduler lock poisoned")
            .run_active = false;
        if let Err(error) = self.finish_callback(n, 0, rc) {
            self.shared.record_cleanup(
                crate::lifecycle::CleanupPhase::EndRun,
                Some(&node.name),
                node.kernel.kernel_name(),
                error,
            );
        } else if self.shared.has_error() || self.shared.is_cancelled() {
            unsafe { node.ctx_slot(0) }.discard_staging();
        } else {
            match self.flush_staging(n, 0) {
                Ok(true) => {}
                Ok(false) => {
                    let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                    if self.park_blocked_flush(n, &mut sched, BlockedFlush::EndRun, generation) {
                        drop(sched);
                        return self.resume_blocked_close(n);
                    }
                    return CloseAdvance::Blocked;
                }
                Err(error) => {
                    unsafe { node.ctx_slot(0) }.discard_staging();
                    self.shared.record_cleanup(
                        crate::lifecycle::CleanupPhase::EndRun,
                        Some(&node.name),
                        node.kernel.kernel_name(),
                        error,
                    );
                }
            }
        }
        unsafe { node.ctx_slot(0) }.clear_inputs();
        // Close every output edge (including timestamp-bound observers) before
        // publishing `closed = true`. `all_nodes_closed()` gates `State::Terminated`
        // and the `RunTermination::Normal` claim, so any observer error/panic during
        // output close must happen-before the node appears closed.
        for &e in &node.outputs {
            self.close_edge(e);
        }
        node.sched.lock().expect("scheduler lock poisoned").closed = true;
        self.notify_activity();
        CloseAdvance::Completed
    }

    /// Release unclaimed input packets on forced shutdown, preserving already
    /// published poller output and its contribution to the global queue counters.
    fn discard_queued_inputs(&self, n: NodeId) {
        for input in &self.nodes[n].input_ports {
            input.drain_all(&self.shared);
        }
        self.notify_activity();
    }

    pub(super) fn close_edge_admitted(&self, edge: EdgeId) -> Result<()> {
        // Callback close is deliberately nonblocking and may defer behind an
        // active ingress owner. Reset requires the graph to be idle, so no
        // callback can race generation advancement; rejecting it would break
        // the established deferred-close contract. Other hosts need a lease.
        if !crate::runtime::is_graph_callback(self.shared.graph_id()) {
            let _admission = self.admission()?;
        }
        self.close_edge(edge);
        self.drain_deferred_input_closes();
        Ok(())
    }

    pub(super) fn drain_deferred_input_closes(&self) {
        let deferred: Vec<EdgeId> = std::mem::take(
            &mut *self
                .deferred_input_closes
                .lock()
                .expect("deferred input close lock poisoned"),
        )
        .into_iter()
        .collect();
        for edge in deferred {
            // The original callback may already have released its own ingress.
            // A durable deferred close must remain nonblocking until the target
            // owner releases it, rather than waiting here and stalling that owner.
            self.close_edge_with_deferral(edge, true);
        }
    }

    pub(super) fn close_edge(&self, edge: EdgeId) {
        let e = &self.edges[edge];
        // Callbacks dispatching different inputs must not wait on each other's
        // ingress ownership. Each sender commits the requested close after its
        // accepted packet has reached every consumer.
        let defer_if_busy = e.is_graph_input
            && self
                .graph_inputs
                .iter()
                .any(|&input| self.edges[input].is_ingress_owner());
        self.close_edge_with_deferral(edge, defer_if_busy);
    }

    fn close_edge_with_deferral(&self, edge: EdgeId, defer_if_busy: bool) {
        let e = &self.edges[edge];
        let ingress = if e.is_graph_input {
            match e.enter_ingress_close(defer_if_busy, || {
                self.deferred_input_closes
                    .lock()
                    .expect("deferred input close lock poisoned")
                    .insert(edge);
            }) {
                Some(guard) => Some(guard),
                None => return, // The current dispatch or a later drain completes this close.
            }
        } else {
            None
        };
        self.close_edge_committed(edge);
        // A concurrent closer may have recorded a deferral while this guard
        // still owned the ingress. The edge is closed now, so discard that
        // stale record only after releasing ownership; otherwise a later
        // deferral could be inserted after the final drain.
        drop(ingress);
        if e.is_graph_input {
            self.deferred_input_closes
                .lock()
                .expect("deferred input close lock poisoned")
                .remove(&edge);
        }
    }

    pub(super) fn close_edge_committed(&self, edge: EdgeId) {
        let e = &self.edges[edge];
        if e.closed.swap(true, Ordering::SeqCst) {
            return; // 已关
        }
        e.subscription.close(self, edge);
        for &(node, port) in &e.consumers {
            // 关闭即「永远不会再有数据」,边界直接到 Done,让下游不必再等这一路
            self.nodes[node].input_ports[port].mark_closed();
            // 关流会改变就绪判定(空口不再阻塞对齐),必须重扫
            self.schedule_node(node);
            if self.mark_close_candidate(node) {
                self.dispatch_close_candidate(node);
            }
        }
        // Closing an idle input/output may enqueue no executor task. Wake both
        // blocking readers and event-loop hosts so closure can still be observed.
        self.notify_activity();
        self.request_wakeup();
    }

    pub(super) fn set_state_draining_if_all_inputs_closed(&self) {
        let all = self.graph_inputs.iter().all(|&e| self.edges[e].is_closed());
        if all {
            let mut st = self.state.lock().expect("state lock poisoned");
            if *st == State::Running {
                *st = State::Draining;
            }
        }
    }

    /// 尝试推进任一节点的关流;返回是否有进展。
    ///
    /// 每次最多执行一个宿主 Close 回调。委托节点与 Process 共用同一串行令牌;
    /// 线程池节点本来就允许并行,因此不需要该令牌。游标保证逐个关闭时不会反复
    /// 从第一个节点开始扫描。
    pub(super) fn try_advance_closing(&self) -> bool {
        let len = self.nodes.len();
        if len == 0 {
            if self.all_nodes_closed() {
                self.set_state(State::Terminated);
            }
            return false;
        }
        let start = self.closing_cursor.load(Ordering::Relaxed) % len;
        for offset in 0..len {
            let n = (start + offset) % len;
            let delegated = self.executors[self.nodes[n].executor].is_delegating();
            let _running = if delegated {
                let Some(guard) = self.try_acquire_delegated_running() else {
                    continue;
                };
                Some(guard)
            } else {
                None
            };
            self.clear_close_candidate(n);
            match self.maybe_close(n) {
                CloseAdvance::NotReady => continue,
                CloseAdvance::Completed | CloseAdvance::Blocked => {
                    self.closing_cursor.store((n + 1) % len, Ordering::Relaxed);
                    return true;
                }
            }
        }
        if self.all_nodes_closed() && self.workers_idle() {
            self.set_state(State::Terminated);
        }
        false
    }

    pub(super) fn all_nodes_closed(&self) -> bool {
        self.nodes
            .iter()
            .all(|n| n.sched.lock().expect("scheduler lock poisoned").closed)
    }

    /// 距 deadline 还剩多久;`None` 表示已超时。无 deadline 时返回一个固定的
    /// 轮询上限,以免因通知丢失而永久挂住。
    pub(super) fn remaining(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> Option<std::time::Duration> {
        const POLL_CAP: std::time::Duration = std::time::Duration::from_millis(50);
        match deadline {
            None => Some(POLL_CAP),
            Some(d) => {
                let now = std::time::Instant::now();
                if now >= d {
                    None
                } else {
                    Some((d - now).min(POLL_CAP))
                }
            }
        }
    }
    pub(super) fn start(self: &Arc<Self>) -> Result<()> {
        self.start_with_spawner(|name, entry| std::thread::Builder::new().name(name).spawn(entry))
    }

    pub(super) fn start_with_spawner<S>(self: &Arc<Self>, mut spawner: S) -> Result<()>
    where
        S: FnMut(
            String,
            Box<dyn FnOnce() + Send + 'static>,
        ) -> std::io::Result<std::thread::JoinHandle<()>>,
    {
        let _lifecycle = self.try_lifecycle_op("start")?;
        let st = self.state();
        if st != State::Initialized {
            return Err(Error::State(format!(
                "start can only be called in Initialized (current {st:?})"
            )));
        }

        // Initialize/BeginRun failures are terminal for this graph instance. The
        // first primary error remains observable on every later attempt, including
        // after best-effort shutdown of the partially initialized instance.
        if let Some(error) = self.shared.first_error() {
            return Err(error);
        }
        if self.instance_shutdown.load(Ordering::Acquire) {
            return Err(Error::State(
                "start is not allowed after final kernel shutdown; build a new graph".into(),
            ));
        }
        if self.shared.is_cancelled() {
            return Err(Error::Cancelled);
        }

        // 校验算子声明的必需 side packet
        let provided = self.side_packets.lock().expect("side packet lock poisoned");
        for (need, who) in &self.required_side_packets {
            if !provided.contains_key(need) {
                return Err(Error::InvalidArg(format!(
                    "missing required side packet `{need}` -- node `{who}` declared it in GetContract; \
                     inject it with set_side_packet before start"
                )));
            }
        }
        let sp = Arc::new(provided.clone());
        drop(provided);

        // 先把所有会用到的执行器拉起来。此时仍是 Initialized，也没有任务被提交；
        // 任一 worker 创建失败都可以完整回滚，不会留下 Open 产物或半启动的调度状态。
        let abort_started = || {
            for (id, executor) in self.executors.iter().enumerate() {
                if self.nodes.iter().any(|node| node.executor == id) {
                    executor.abort_start();
                }
            }
        };
        let weak = Arc::downgrade(self);
        for (executor_id, executor) in self.executors.iter().enumerate() {
            if self.nodes.iter().any(|node| node.executor == executor_id) {
                if let Err(error) = executor.start_with_spawner(weak.clone(), &mut spawner) {
                    abort_started();
                    return Err(Error::State(error));
                }
            }
        }

        // Initialize is instance-scoped and survives reset. Every attempted callback,
        // including one that fails, is eligible for final Shutdown cleanup.
        type PreRunOutput = (Vec<Vec<Packet>>, Vec<Option<Timestamp>>);
        let mut pre_run_outputs: Vec<Option<PreRunOutput>> =
            (0..self.nodes.len()).map(|_| None).collect();
        for (i, node) in self.nodes.iter().enumerate() {
            let (initialized, active_opts, active_ver, stage_snapshots) = {
                let mut sc = node.sched.lock().expect("scheduler lock poisoned");
                let stages: Vec<(Arc<crate::context::Options>, u64)> = sc
                    .block_stage_options
                    .iter()
                    .map(|st| (st.active.clone(), st.active_version))
                    .collect();
                let opened = sc.opened;
                if !opened {
                    // Mark initialize_attempted atomically with the options snapshot so any
                    // concurrent/reentrant update_node_options queues rather than mutating
                    // active options behind Initialize's back.
                    sc.initialize_attempted = true;
                }
                (
                    opened,
                    sc.options.active.clone(),
                    sc.options.active_version,
                    stages,
                )
            };
            for slot in 0..node.max_in_flight {
                // 安全性:尚未开始调度,所有槽空闲,可独占写入。
                let ctx = unsafe { node.ctx_slot(slot) };
                ctx.side_packets = sp.clone();
                ctx.options = active_opts.clone();
                ctx.options_version = active_ver;
                ctx.reset();
                ctx.input_ts = Timestamp::min();
            }
            if !initialized {
                if let Some(block) = node.kernel.block_runtime() {
                    for (idx, (opts, ver)) in stage_snapshots.into_iter().enumerate() {
                        block.stage_set_options(idx, opts, ver);
                    }
                }
            } else {
                self.apply_pre_run_pending_options(i);
                continue;
            }
            let rc = self.call_kernel(i, 0, KernelPhase::Initialize);
            if rc == 0 {
                node.sched.lock().expect("scheduler lock poisoned").opened = true;
                self.side_packets_frozen.store(true, Ordering::Release);
            }
            if let Err(error) = self.finish_callback(i, 0, rc) {
                let error = self.fail_start(error);
                self.shutdown_instances();
                abort_started();
                return Err(error);
            }
            let ctx = unsafe { node.ctx_slot(0) };
            let output = (
                std::mem::replace(&mut ctx.staging, vec![Vec::new(); node.outputs.len()]),
                std::mem::replace(&mut ctx.next_bounds, vec![None; node.outputs.len()]),
            );
            if output.0.iter().any(|packets| !packets.is_empty())
                || output.1.iter().any(Option::is_some)
            {
                pre_run_outputs[i] = Some(output);
            }
        }

        // BeginRun is per-run and always precedes Process, including after reset.
        for i in 0..self.nodes.len() {
            let node = &self.nodes[i];
            let ctx = unsafe { node.ctx_slot(0) };
            ctx.reset();
            ctx.input_ts = Timestamp::min();
            node.sched
                .lock()
                .expect("scheduler lock poisoned")
                .run_active = true;
            let rc = self.call_kernel(i, 0, KernelPhase::BeginRun);
            if let Err(error) = self.finish_callback(i, 0, rc) {
                let error = self.fail_start(error);
                for n in (0..self.nodes.len()).rev() {
                    self.end_run_after_failed_start(n);
                }
                self.shutdown_instances();
                abort_started();
                return Err(error);
            }
            let ctx = unsafe { node.ctx_slot(0) };
            let (packets, bounds) = (
                std::mem::replace(&mut ctx.staging, vec![Vec::new(); node.outputs.len()]),
                std::mem::replace(&mut ctx.next_bounds, vec![None; node.outputs.len()]),
            );
            if packets.iter().any(|packets| !packets.is_empty())
                || bounds.iter().any(Option::is_some)
            {
                let slot = pre_run_outputs[i].get_or_insert_with(|| {
                    (
                        vec![Vec::new(); node.outputs.len()],
                        vec![None; node.outputs.len()],
                    )
                });
                for (dst, src) in slot.0.iter_mut().zip(packets) {
                    dst.extend(src);
                }
                for (dst, src) in slot.1.iter_mut().zip(bounds) {
                    if src.is_some() {
                        *dst = src;
                    }
                }
            }
        }

        // Free may cancel the graph while a host callback is blocked. Do not
        // publish Running after that shutdown request.
        if self.shared.is_cancelled() {
            let error = self.fail_start(Error::Cancelled);
            for n in (0..self.nodes.len()).rev() {
                self.end_run_after_failed_start(n);
            }
            self.shutdown_instances();
            abort_started();
            return Err(error);
        }

        // Restore combined Initialize/BeginRun output before Process can run.
        // Reserve slot 0 so neither callback nor backpressure can reset it.
        let mut pre_run_indices = Vec::new();
        for (i, output) in pre_run_outputs.into_iter().enumerate() {
            let Some((packets, bounds)) = output else {
                continue;
            };
            let ctx = unsafe { self.nodes[i].ctx_slot(0) };
            ctx.staging = packets;
            ctx.next_bounds = bounds;
            pre_run_indices.push(i);
            let mut sched = self.nodes[i].sched.lock().expect("scheduler lock poisoned");
            sched.free_slots.retain(|&slot| slot != 0);
            sched.in_flight += 1;
            self.set_blocked_flush(i, &mut sched, BlockedFlush::Initialize);
        }

        // Inputs may already be closed and drained before start. Register close
        // candidates before Running so an unrelated branch cannot starve EndRun.
        for i in 0..self.nodes.len() {
            self.mark_close_candidate(i);
        }
        // Serialize the final cancellation check with Graph::cancel, which sets the
        // cancellation flag while holding the same state lock.
        let cancelled = {
            let mut state = self.state.lock().expect("state lock poisoned");
            if self.shared.is_cancelled() {
                true
            } else {
                *state = State::Running;
                false
            }
        };
        if cancelled {
            for &i in &pre_run_indices {
                let node = &self.nodes[i];
                unsafe { node.ctx_slot(0) }.discard_staging();
                let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                if matches!(sched.blocked_flush, Some(BlockedFlush::Initialize)) {
                    self.clear_blocked_flush(i, &mut sched);
                    sched.in_flight -= 1;
                    if !sched.free_slots.contains(&0) {
                        sched.free_slots.push(0);
                    }
                }
            }
            for i in 0..self.nodes.len() {
                self.clear_close_candidate(i);
            }
            let error = self.fail_start(Error::Cancelled);
            for n in (0..self.nodes.len()).rev() {
                self.end_run_after_failed_start(n);
            }
            self.shutdown_instances();
            abort_started();
            return Err(error);
        }
        self.run_started_us
            .store(self.epoch_us().saturating_add(1), Ordering::Relaxed);
        *self
            .dot_intervals
            .lock()
            .expect("DOT interval lock poisoned") = dot::DotIntervalBaselines::default();

        self.resume_blocked_flushes();
        // 源节点(0 输入)无输入触发,须在此显式起调度。
        // 之后由 finish→schedule_node 自我续产,直到内核 source_done() 或图被 cancel。
        for i in 0..self.nodes.len() {
            if self.nodes[i].is_source() {
                self.schedule_node(i);
            } else if self.nodes[i].close_ready.load(Ordering::Acquire) {
                self.dispatch_close_candidate(i);
            }
        }
        Ok(())
    }

    /// Claim cancellation under the lifecycle state lock. `None` means the graph
    /// already published `Terminated`; `Some(false)` means cancellation raced with
    /// an in-flight start and start still owns active-work rollback.
    pub(super) fn cancel_if_active(&self) -> Option<bool> {
        let state = self.state.lock().expect("state lock poisoned");
        if *state == State::Terminated {
            return None;
        }
        self.shared.cancel();
        Some(*state != State::Initialized)
    }

    pub(super) fn cancel(&self) {
        if let Some(started) = self.cancel_if_active() {
            // Only resume blocked flushes once start() has published Running. If
            // cancel() raced with an in-flight start() that is still Initialized,
            // start() owns the BlockedFlush::Initialize reservations and rolls them
            // back without invoking EndRun.
            self.cancel_active_work(started);
        }
    }

    pub(super) fn shutdown(&self) -> Result<crate::lifecycle::CleanupReport> {
        let _lifecycle = self.try_lifecycle_op("shutdown")?;
        let state = self.state();
        if matches!(state, State::Running | State::Draining) {
            #[cfg(test)]
            SHUTDOWN_CANCEL_HOOK.with(|hook| {
                if let Some(hook) = hook.borrow_mut().take() {
                    hook();
                }
            });
            self.cancel();
            // Cancellation is the expected primary termination for explicit
            // shutdown; all kernel cleanup still completes before returning.
            let _ = self.wait_done(None);
        }
        self.close_admission_final()?;
        self.shutdown_executors();
        for n in (0..self.nodes.len()).rev() {
            self.end_run_after_failed_start(n);
        }
        Ok(self.shutdown_instances())
    }

    /// 复位为可再次 `start` 的状态,**保留已初始化的算子实例**(省掉每会话重载模型的
    /// 开销)。字段的「保留 / 复位」分类见 docs/design.md §7.13。
    ///
    /// 前提:图必须**已静止** —— `Terminated` 且 `is_idle()`(没有 worker 还在算子里)。
    /// 否则返回 `Error::State`。宿主通常先 `wait_done()` 再 `reset()`。
    ///
    /// **不碰线程池**:worker 随图存活、此刻都 park 在 condvar 上、`stop` 仍为 false,
    /// 下一轮 `start` 直接复用(见 executor.rs 模块头);正常 shutdown+join 发生在 Drop。
    /// 若上一轮因 worker 创建失败而回滚，线程已被 join，下一次 `start` 会重新创建。
    pub(super) fn reset(&self) -> Result<()> {
        let _lifecycle = self.try_lifecycle_op("reset")?;
        if self.instance_shutdown.load(Ordering::Acquire) {
            return Err(Error::State(
                "reset is not allowed after final kernel shutdown".into(),
            ));
        }
        if self.lifecycle_failed.load(Ordering::Acquire) {
            return Err(self.shared.first_error().unwrap_or_else(|| {
                Error::State("graph lifecycle failed; build a new graph".into())
            }));
        }
        // 1. 校验静止。in_flight==0 且委托队列为空 ⇒ 没有 worker 在 run_node 中途,
        //    故下面所有「无并发」的复位都成立(与 Drop / start 用同一条静止依据)。
        {
            let st = *self.state.lock().expect("state lock poisoned");
            if st != State::Terminated || !self.is_idle() {
                return Err(Error::State(
                    "reset requires the graph to be Terminated and idle; call wait_done() first"
                        .into(),
                ));
            }
        }
        // Close admission and drain all host leases before touching any run
        // state. Existing send/poller/wait owners wake with Closed; no waiter
        // counter is zeroed while an owner still exists.
        self.close_admission()?;

        // 2. 清 GraphShared:先清 error/cancelled,否则下一轮 start 的 try_claim 会被旧
        //    has_error 挡回(mod.rs try_claim 首判)。
        self.shared.reset_run_state();
        self.blocked_flush_nodes
            .lock()
            .expect("blocked flush lock poisoned")
            .clear();
        self.blocked_flush_generation.store(0, Ordering::Release);
        self.deferred_input_closes
            .lock()
            .expect("deferred input close lock poisoned")
            .clear();

        // 3. 逐 Edge 复位。last_sent 必须回 unset() —— 否则单调性校验会拒掉下一轮
        //    从图输入口发的第一个包(时间戳通常又从小开始)。
        for e in &self.edges {
            e.reset_ingress();
            e.closed.store(false, Ordering::SeqCst);
            e.dropped.store(0, Ordering::Relaxed);
            e.watermark_backpressure.reset();
            *e.last_sent.lock().expect("last_sent lock poisoned") = Timestamp::unset();
            // Poller / observer handles are host-owned through engine Arcs. Reset
            // keeps the registry so the same handles can observe the next run.
            e.subscription.reset(self);
        }

        // 4. 逐 Node 复位。
        for node in &self.nodes {
            // sched 整体重建(一把覆盖 next_seq / free_slots / ready / pending_flush 等全部
            // 运行态,不会漏),再单独把 opened 置回 true —— **保留 open 是 reset 的价值**。
            {
                let mut sc = node.sched.lock().expect("scheduler lock poisoned");
                let opened = sc.opened;
                let initialize_attempted = sc.initialize_attempted;
                let dummy_opts = crate::options_control::NodeOptionsState::new(
                    serde_yaml::Value::Null,
                    sc.options.active.clone(),
                );
                let mut options = std::mem::replace(&mut sc.options, dummy_opts);
                options.reset_for_new_run();
                let mut block_stage_options = std::mem::take(&mut sc.block_stage_options);
                for st in &mut block_stage_options {
                    st.reset_for_new_run();
                }
                *sc = NodeSched::new(node.max_in_flight, options, block_stage_options);
                sc.opened = opened;
                sc.initialize_attempted = initialize_attempted;
            }
            node.close_ready.store(false, Ordering::Release);
            node.stats.reset();
            node.kernel.reset_stats();
            for input in &node.input_ports {
                input.reset(&self.shared);
            }
            node.source.reset();
            node.batch_wake_gen.store(0, Ordering::Release);
            // 逐槽复位 Context:此刻 in_flight==0,与 start/Drop 同为「独占相」,无并发。
            for slot in 0..node.ctxs.len() {
                unsafe { node.ctx_slot(slot) }.reset();
            }
        }

        // 5. GraphInner 顶层。side_packets 保留(下一轮 start 会自动 clone 进各 ctx)。
        //    epoch 不动:它只是各诊断时间戳的单调基准。
        for executor in &self.executors {
            executor.reset_run_state();
        }
        self.in_flight.store(0, Ordering::SeqCst);
        self.delegated_cursor.store(0, Ordering::Relaxed);
        self.delegated_running.store(false, Ordering::Release);
        self.closing_cursor.store(0, Ordering::Relaxed);
        self.close_ready_count.store(0, Ordering::Release);
        self.host_signal.reset_wakeup_state();
        self.paused.store(false, Ordering::SeqCst);
        self.run_started_us.store(0, Ordering::Relaxed);
        self.e2e_stats.reset();
        *self
            .dot_intervals
            .lock()
            .expect("DOT interval lock poisoned") = dot::DotIntervalBaselines::default();

        // 6. 最后置 state —— 前面的清理对「下一次 start」全部可见后,才对外表现为可 start。
        *self.state.lock().expect("state lock poisoned") = State::Initialized;
        self.reopen_admission(true);
        Ok(())
    }

    /// 等待图跑完。`deadline` 为 `None` 表示不限时。
    ///
    /// 期间会**借用宿主线程**执行主线程任务(默认执行器,§7.9),
    /// 同时等待线程池里的任务完成。
    pub(super) fn wait_done(&self, deadline: Option<std::time::Instant>) -> Result<()> {
        let _admission = self.admission()?;
        if self.lifecycle_failed.load(Ordering::Acquire) {
            if let Some(error) = self.shared.first_error() {
                return Err(error);
            }
        }
        loop {
            if self.admission_closed() {
                return Err(Error::Closed);
            }
            // 先把能自己干的干完
            // A synchronous callback cannot be preempted, but check the deadline
            // between tasks even when delegated work remains continuously ready.
            while self.remaining(deadline).is_some() && self.pump_step() {}
            if self.all_nodes_closed() && self.workers_idle() {
                break;
            }
            if self.remaining(deadline).is_none() {
                return Err(Error::Timeout);
            }
            // 在判断是否空闲**之前**捕获活动代数,再据此等待 —— 否则会丢唤醒。
            let before = self.activity_gen();
            if self.workers_idle() {
                self.resume_blocked_flushes();
                // An open graph input is the primary reason `wait_done` cannot finish. Report it
                // before any blocked-flush diagnostic so callers do not mistake a normal producer
                // pause for an impossible downstream deadlock.
                let inputs_open: Vec<&str> = self
                    .graph_inputs
                    .iter()
                    .filter(|&&e| !self.edges[e].is_closed())
                    .map(|&e| self.edges[e].name.as_str())
                    .collect();
                if !inputs_open.is_empty()
                    && !self.shared.is_cancelled()
                    && !self.shared.has_error()
                {
                    return Err(Error::State(format!(
                        "wait_done: graph input ports [{}] still open, the graph won't finish on its own -- \
                         call close_input/close_all_inputs first",
                        inputs_open.join(", ")
                    )));
                }
                let blocked: Vec<NodeId> = self
                    .blocked_flush_nodes
                    .lock()
                    .expect("blocked flush lock poisoned")
                    .iter()
                    .copied()
                    .collect();
                if !blocked.is_empty() {
                    if self.retry_idle_progress(deadline)? {
                        continue;
                    }
                    let details = self.backpressure_stall_details(&blocked);
                    return Err(Error::Kernel(format!(
                        "wait_done: internal backpressure cannot make progress; blocked queues: [{}]. \
                         increase the input queue packet capacity or inspect downstream alignment",
                        details.join("; ")
                    )));
                }
                if self.retry_idle_progress(deadline)? {
                    continue;
                }
                // 空闲且未全关:再推一轮关流
                if self.try_advance_closing() {
                    continue;
                }
                // try_advance_closing 把最后一个节点关掉并置 Terminated 时会返回 false
                // (它不把“到达终态”算作推进)。此时图其实已跑完 —— 常见触发是:工作线程
                // 在本轮 all_nodes_closed() 判定与这里之间关掉了最后一个节点。必须重判,
                // 否则会把已完成的图误报成“卡住”(症状:未能关闭的节点列表为空 [])。
                if self.all_nodes_closed() && self.workers_idle() {
                    break;
                }
                // 推不动了。这时**不能返回 Ok** —— 图并没有跑完。
                // 区分两种成因,给出可操作的报错而不是静默成功或永久挂住:
                match self.remaining(deadline) {
                    Some(duration) => self.wait_activity_since(before, duration),
                    None => return Err(Error::Timeout),
                }
                if self.activity_gen() != before || !self.workers_idle() {
                    continue;
                }
                if self.all_nodes_closed() {
                    break;
                }
                if self.remaining(deadline).is_none() {
                    return Err(Error::Timeout);
                }
                let stuck: Vec<&str> = (0..self.nodes.len())
                    .filter(|&n| {
                        !self.nodes[n]
                            .sched
                            .lock()
                            .expect("scheduler lock poisoned")
                            .closed
                    })
                    .map(|n| self.nodes[n].name.as_str())
                    .collect();
                return Err(Error::Kernel(format!(
                    "wait_done: all inputs closed but the graph is still idle, nodes not closed: [{}]. \
                     usually some kernel's output/close condition is unmet (use dump to inspect queue backlog)",
                    stuck.join(", ")
                )));
            }
            // 线程池还在跑:等它有进展(相对刚才捕获的 before)
            match self.remaining(deadline) {
                Some(d) => {
                    self.wait_activity_since(before, d);
                }
                None => return Err(Error::Timeout),
            }
        }
        if self.all_nodes_closed() {
            self.set_state(State::Terminated);
        }
        match self.shared.termination_result() {
            Some(result) => result,
            None => Err(Error::State(
                "graph completed without a terminal run claim".into(),
            )),
        }
    }

    /// 等到在途任务都处理完(但不结束图)。
    pub(super) fn wait_until_idle(&self, deadline: Option<std::time::Instant>) -> Result<()> {
        let _admission = self.admission()?;
        if self.lifecycle_failed.load(Ordering::Acquire) {
            if let Some(error) = self.shared.first_error() {
                return Err(error);
            }
        }
        loop {
            if self.admission_closed() {
                return Err(Error::Closed);
            }
            while self.remaining(deadline).is_some() && self.run_one_main_task() {}
            self.resume_blocked_flushes();
            // 判断空闲**之前**捕获代数,防止丢唤醒(见 activity_gen)。
            let before = self.activity_gen();
            if self.is_idle() {
                break;
            }
            if self.remaining(deadline).is_none() {
                return Err(Error::Timeout);
            }
            if self.workers_idle() {
                let blocked: Vec<NodeId> = self
                    .blocked_flush_nodes
                    .lock()
                    .expect("blocked flush lock poisoned")
                    .iter()
                    .copied()
                    .collect();
                if !blocked.is_empty() && self.retry_idle_progress(deadline)? {
                    continue;
                }
                if self.is_idle() {
                    break;
                }
                if !blocked.is_empty() {
                    let details = self.backpressure_stall_details(&blocked);
                    return Err(Error::Kernel(format!(
                        "wait_until_idle: internal backpressure cannot make progress; blocked queues: [{}]",
                        details.join("; ")
                    )));
                }
            }
            match self.remaining(deadline) {
                Some(d) => {
                    self.wait_activity_since(before, d);
                }
                None => return Err(Error::Timeout),
            }
        }
        match self.shared.first_error() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for GraphInner {
    /// 兜底关流:图被直接丢弃(没走 wait_done)时,已 open 的算子仍必须收到 Close,
    /// 否则算子里申请的资源(文件、连接、GPU 上下文)不会被释放。
    fn drop(&mut self) {
        // No host operation may still reference this GraphInner when callbacks
        // and instances are torn down below.
        let _ = self.close_admission_final();
        self.quiesce_host_callbacks();
        // 先关停线程池并 join:否则工作线程可能触碰正在析构的节点。
        self.shutdown_executors();

        for n in (0..self.nodes.len()).rev() {
            self.end_run_after_failed_start(n);
        }
        let report = self.shutdown_instances();
        for failure in report.failures {
            runtime::log_warn(&format!(
                "node `{}`: {:?} cleanup failed during graph destruction: {}",
                failure.node.unwrap_or_default(),
                failure.phase,
                failure.error
            ));
        }
    }
}
