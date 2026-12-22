use super::lifecycle::CloseAdvance;
use super::*;

// Internal queue and watermark backpressure.

#[derive(Debug, Default)]
pub(super) struct BackpressureStats {
    pub(super) active_waiters: AtomicUsize,
    pub(super) block_events: AtomicU64,
    pub(super) blocked_total_us: AtomicU64,
    blocked_since_us: AtomicI64,
}

/// Decode an optional timestamp encoded as `0 = unset` or `epoch_us + 1`.
pub(super) fn elapsed_since_encoded_us(since: i64, now_us: i64) -> u64 {
    if since == 0 {
        0
    } else {
        now_us.saturating_sub(since.saturating_sub(1)).max(0) as u64
    }
}

impl BackpressureStats {
    pub(super) fn enter(&self, now_us: i64) -> Option<u64> {
        let before = self.active_waiters.fetch_add(1, Ordering::SeqCst);
        if before != 0 {
            return None;
        }
        self.blocked_since_us
            .store(now_us.saturating_add(1), Ordering::SeqCst);
        Some(self.block_events.fetch_add(1, Ordering::Relaxed) + 1)
    }

    pub(super) fn leave(&self, now_us: i64) -> Option<(u64, u64)> {
        let before = self.active_waiters.fetch_sub(1, Ordering::SeqCst);
        debug_assert!(before > 0);
        if before != 1 {
            return None;
        }
        let since = self.blocked_since_us.swap(0, Ordering::SeqCst);
        let elapsed = elapsed_since_encoded_us(since, now_us);
        self.blocked_total_us.fetch_add(elapsed, Ordering::Relaxed);
        Some((self.block_events.load(Ordering::Relaxed), elapsed))
    }

    pub(super) fn snapshot(&self, now_us: i64) -> BackpressureStatsSnapshot {
        let since = self.blocked_since_us.load(Ordering::SeqCst);
        let blocked_for_us = elapsed_since_encoded_us(since, now_us);
        BackpressureStatsSnapshot {
            blocked: self.active_waiters.load(Ordering::SeqCst) != 0,
            active_waiters: self.active_waiters.load(Ordering::SeqCst),
            blocked_for_us,
            block_events: self.block_events.load(Ordering::Relaxed),
            total_blocked_us: self
                .blocked_total_us
                .load(Ordering::Relaxed)
                .saturating_add(blocked_for_us),
        }
    }

    pub(super) fn reset(&self) {
        self.active_waiters.store(0, Ordering::SeqCst);
        self.block_events.store(0, Ordering::Relaxed);
        self.blocked_total_us.store(0, Ordering::Relaxed);
        self.blocked_since_us.store(0, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum BlockedFlush {
    Initialize,
    Invocation {
        slot: usize,
        ok: bool,
        continuing: bool,
    },
    EndRun,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct InputQueueReservation {
    pub(super) node: NodeId,
    pub(super) port: usize,
    pub(super) packets: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct InputQueueBlockContext {
    pub(super) producer: NodeId,
    pub(super) consumer: NodeId,
    pub(super) port: usize,
    pub(super) capacity: usize,
    pub(super) queued: usize,
    pub(super) reserved: usize,
    pub(super) incoming: usize,
}

#[derive(Debug, Default)]
pub(super) struct InputQueueStats {
    pub(super) peak_packets: AtomicUsize,
    pub(super) peak_bytes: AtomicU64,
    pub(super) block_events: AtomicU64,
    pub(super) blocked_total_us: AtomicU64,
    /// 0 = 当前未阻塞；否则为相对 graph epoch 的微秒数 + 1。
    blocked_since_us: AtomicI64,
}

impl InputQueueStats {
    pub(super) fn begin_block(&self, now_us: i64) -> Option<u64> {
        let since = now_us.saturating_add(1);
        self.blocked_since_us
            .compare_exchange(0, since, Ordering::SeqCst, Ordering::Relaxed)
            .ok()
            .map(|_| self.block_events.fetch_add(1, Ordering::Relaxed) + 1)
    }

    pub(super) fn finish_block(&self, now_us: i64) -> Option<(u64, u64)> {
        let since = self.blocked_since_us.swap(0, Ordering::SeqCst);
        if since == 0 {
            return None;
        }
        let elapsed = elapsed_since_encoded_us(since, now_us);
        self.blocked_total_us.fetch_add(elapsed, Ordering::Relaxed);
        Some((self.block_events.load(Ordering::Relaxed), elapsed))
    }

    pub(super) fn is_blocked(&self, ordering: Ordering) -> bool {
        self.blocked_since_us.load(ordering) != 0
    }

    pub(super) fn blocked_for_us(&self, now_us: i64, ordering: Ordering) -> u64 {
        elapsed_since_encoded_us(self.blocked_since_us.load(ordering), now_us)
    }

    pub(super) fn total_blocked_us(&self, now_us: i64, ordering: Ordering) -> u64 {
        self.blocked_total_us
            .load(Ordering::Relaxed)
            .saturating_add(self.blocked_for_us(now_us, ordering))
    }

    pub(super) fn reset(&self) {
        self.peak_packets.store(0, Ordering::Relaxed);
        self.peak_bytes.store(0, Ordering::Relaxed);
        self.block_events.store(0, Ordering::Relaxed);
        self.blocked_total_us.store(0, Ordering::Relaxed);
        self.blocked_since_us.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct BackpressureStatsSnapshot {
    pub(super) blocked: bool,
    pub(super) active_waiters: usize,
    pub(super) blocked_for_us: u64,
    pub(super) block_events: u64,
    pub(super) total_blocked_us: u64,
}

impl GraphInner {
    pub(super) fn begin_watermark_block(&self, edge: EdgeId) {
        let Some(event) = self.edges[edge]
            .watermark_backpressure
            .enter(self.epoch_us())
        else {
            return;
        };
        if event.is_power_of_two() {
            runtime::log_warn(&format!(
                "global watermark backpressure #{event}: graph input `{}` blocked \
                 (queued={}, limit={}); waiting for downstream queues and pollers to drain",
                self.edges[edge].name,
                self.shared.total_queued(),
                self.shared.config.max_queued_packets,
            ));
        }
    }

    pub(super) fn finish_watermark_block(&self, edge: EdgeId, log_recovery: bool) {
        let Some((event, elapsed)) = self.edges[edge]
            .watermark_backpressure
            .leave(self.epoch_us())
        else {
            return;
        };
        if log_recovery && event.is_power_of_two() {
            runtime::log_info(&format!(
                "global watermark backpressure #{event} cleared: graph input `{}` resumed after \
                 {elapsed}us (queued={}, limit={})",
                self.edges[edge].name,
                self.shared.total_queued(),
                self.shared.config.max_queued_packets,
            ));
        }
    }

    /// `workers_idle` 只是执行器快照,不能直接等同于图没有可推进工作:
    /// 队列入队、blocked staging 恢复与下游调度通知可能交错,使任务队列暂时为空。
    /// 先全图重扫就绪性并重试刷新;若活动代数仍不变且 worker 仍空闲,才算稳定。
    pub(super) fn retry_idle_progress(&self, deadline: Option<std::time::Instant>) -> Result<bool> {
        let before = self.activity_gen();
        for node in 0..self.nodes.len() {
            self.schedule_node(node);
        }
        self.resume_blocked_flushes();
        while self.remaining(deadline).is_some() && self.pump_step() {}
        if self.remaining(deadline).is_none() {
            return Err(Error::Timeout);
        }
        Ok(!self.workers_idle() || self.activity_gen() != before)
    }

    /// 驱动按序刷新。下游容量不足时保留槽与 staging,让出 worker;由下游出队后重试。
    ///
    /// ⚠ 本文件里对 `blocked_flush_nodes` 的每次增删都**刻意放在持 `node.sched` 的作用域内**:
    /// 它是「哪些节点有 `blocked_flush`」的索引,与 `sched.blocked_flush` 必须原子地一起变。
    /// 分两步做会露出「索引已空、节点仍有 blocked_flush」的中间态,而 `wait_done` / `is_idle`
    /// 正是读这个索引判死锁的 —— 读到中间态就把正常排空误报成卡死。
    /// 由此锁序恒为 `node.sched` → `blocked_flush_nodes`(见 design.md R2),反向即死锁。
    /// Record a node's blocked flush while holding `node.sched`, enforcing the R2
    /// lock order (`node.sched` -> `blocked_flush_nodes`) at compile time.
    pub(super) fn set_blocked_flush(&self, n: NodeId, sched: &mut NodeSched, kind: BlockedFlush) {
        sched.blocked_flush = Some(kind);
        self.blocked_flush_nodes
            .lock()
            .expect("blocked flush lock poisoned")
            .insert(n);
    }

    /// Clear a node's blocked flush while holding `node.sched` (R2).
    pub(super) fn clear_blocked_flush(&self, n: NodeId, sched: &mut NodeSched) {
        sched.blocked_flush = None;
        self.blocked_flush_nodes
            .lock()
            .expect("blocked flush lock poisoned")
            .remove(&n);
    }

    /// Retry immediately when a resume raced with parking. Keep `flushing` set
    /// while the marker is withdrawn so no other worker can claim this retry.
    pub(super) fn park_blocked_flush(
        &self,
        n: NodeId,
        sched: &mut NodeSched,
        kind: BlockedFlush,
        observed: u64,
    ) -> bool {
        self.set_blocked_flush(n, sched, kind);
        let input_generation_changed = match sched.blocked_input_generation.take() {
            Some((consumer, port, generation)) => {
                self.nodes[consumer].input_ports[port].capacity_generation() != generation
            }
            None => false,
        };
        if observed != self.blocked_flush_generation.load(Ordering::Acquire)
            || input_generation_changed
        {
            self.clear_blocked_flush(n, sched);
            true
        } else {
            sched.flushing = false;
            false
        }
    }

    pub(super) fn drive_invocation_flushes(
        &self,
        n: NodeId,
        mut first: Option<(usize, bool, bool)>,
    ) {
        let node = &self.nodes[n];
        loop {
            let item = match first.take() {
                Some(value) => Some(value),
                None => {
                    let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                    if let Some(BlockedFlush::Invocation {
                        slot,
                        ok,
                        continuing,
                    }) = sched.blocked_flush.take()
                    {
                        Some((slot, ok, continuing))
                    } else {
                        let next = sched.next_flush_seq;
                        match sched.pending_flush.remove(&next) {
                            Some(value) => Some(value),
                            None => {
                                sched.flushing = false;
                                self.clear_blocked_flush(n, &mut sched);
                                None
                            }
                        }
                    }
                }
            };
            let Some((slot, ok, continuing)) = item else {
                return;
            };

            let mut flush_succeeded = ok && !self.shared.is_cancelled() && !self.shared.has_error();
            if flush_succeeded {
                loop {
                    let generation = self.blocked_flush_generation.load(Ordering::Acquire);
                    match self.flush_staging_inner(n, slot, continuing) {
                        Ok(true) => break,
                        Ok(false) => {
                            let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                            if !self.park_blocked_flush(
                                n,
                                &mut sched,
                                BlockedFlush::Invocation {
                                    slot,
                                    ok,
                                    continuing,
                                },
                                generation,
                            ) {
                                return;
                            }
                        }
                        Err(error) => {
                            unsafe { node.ctx_slot(slot) }.discard_staging();
                            self.shared.record_error(error);
                            flush_succeeded = false;
                            break;
                        }
                    }
                }
            } else {
                unsafe { node.ctx_slot(slot) }.discard_staging();
            }
            let keep_continuing = continuing
                && flush_succeeded
                && !self.shared.is_cancelled()
                && !self.shared.has_error();
            if keep_continuing {
                unsafe { node.ctx_slot(slot) }.prepare_continuation();
                let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                sched.next_flush_seq += 1;
                sched.continuing = Some(slot);
            } else {
                unsafe { node.ctx_slot(slot) }.clear_inputs();
                let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                sched.next_flush_seq += 1;
                sched.in_flight -= 1;
                sched.free_slots.push(slot);
            }
        }
    }

    pub(super) fn resume_blocked_flushes(&self) {
        self.blocked_flush_generation.fetch_add(1, Ordering::AcqRel);
        self.scan_blocked_flushes();
    }

    /// Rollback wakes already-parked producers directly. Producers that have
    /// observed `Full` but have not parked yet are handled by the per-input
    /// capacity epoch captured in `NodeSched::blocked_input_generation`; unlike a
    /// global generation bump, that cannot make the failing producer retry its
    /// own unchanged input forever.
    pub(super) fn resume_blocked_flushes_after_rollback(&self) {
        self.scan_blocked_flushes();
    }

    fn scan_blocked_flushes(&self) {
        if self.shared.is_cancelled() || self.shared.has_error() {
            self.finish_all_backpressure_blocks();
        }
        // 取快照即释放索引锁 —— 下面要锁 `node.sched`,而锁序是 sched → 索引(R2),
        // 反过来就死锁。这里靠的是「临时 MutexGuard 活到语句末」:别把 `.lock()` 的
        // 结果绑成局部变量,那会把它的存活期拉长到覆盖下面的 sched 加锁。
        let blocked: Vec<NodeId> = self
            .blocked_flush_nodes
            .lock()
            .expect("blocked flush lock poisoned")
            .iter()
            .copied()
            .collect();
        for node_id in blocked {
            let blocked = {
                let mut sched = self.nodes[node_id]
                    .sched
                    .lock()
                    .expect("scheduler lock poisoned");
                if sched.flushing || sched.blocked_flush.is_none() {
                    None
                } else {
                    sched.flushing = true;
                    sched.blocked_flush
                }
            };
            match blocked {
                Some(BlockedFlush::Initialize) => {
                    self.resume_blocked_open(node_id);
                }
                Some(BlockedFlush::Invocation { .. }) => {
                    self.drive_invocation_flushes(node_id, None);
                    self.finish(node_id);
                }
                Some(BlockedFlush::EndRun) => {
                    self.resume_blocked_close(node_id);
                }
                None => {}
            }
        }
    }

    /// Keep slot 0 and the Initialize marker reserved until initialization output is
    /// published, so even other slots cannot process ahead of this flush.
    fn resume_blocked_open(&self, n: NodeId) {
        let node = &self.nodes[n];
        let mut generation = self.blocked_flush_generation.load(Ordering::Acquire);
        loop {
            if self.shared.is_cancelled() || self.shared.has_error() {
                unsafe { node.ctx_slot(0) }.discard_staging();
            } else {
                match self.flush_staging(n, 0) {
                    Ok(true) => {}
                    Ok(false) => {
                        let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                        if !self.park_blocked_flush(
                            n,
                            &mut sched,
                            BlockedFlush::Initialize,
                            generation,
                        ) {
                            return;
                        }
                        generation = self.blocked_flush_generation.load(Ordering::Acquire);
                        continue;
                    }
                    Err(error) => {
                        unsafe { node.ctx_slot(0) }.discard_staging();
                        self.shared.record_error(error);
                    }
                }
            }
            {
                let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                self.clear_blocked_flush(n, &mut sched);
                sched.flushing = false;
                sched.in_flight -= 1;
                sched.free_slots.push(0);
            }
            self.notify_activity();
            self.finish(n);
            return;
        }
    }

    pub(super) fn resume_blocked_close(&self, n: NodeId) -> CloseAdvance {
        let node = &self.nodes[n];
        let mut generation = self.blocked_flush_generation.load(Ordering::Acquire);
        loop {
            if self.shared.is_cancelled() || self.shared.has_error() {
                unsafe { node.ctx_slot(0) }.discard_staging();
            } else {
                match self.flush_staging(n, 0) {
                    Ok(true) => {}
                    Ok(false) => {
                        let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                        if !self.park_blocked_flush(n, &mut sched, BlockedFlush::EndRun, generation)
                        {
                            return CloseAdvance::Blocked;
                        }
                        generation = self.blocked_flush_generation.load(Ordering::Acquire);
                        continue;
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
            {
                let mut sched = node.sched.lock().expect("scheduler lock poisoned");
                self.clear_blocked_flush(n, &mut sched);
                sched.flushing = false;
            }
            // Same ordering as `maybe_close`: every output-close observer must finish
            // before `closed = true` can satisfy `all_nodes_closed()`.
            for &edge in &node.outputs {
                self.close_edge(edge);
            }
            node.sched.lock().expect("scheduler lock poisoned").closed = true;
            self.notify_activity();
            return CloseAdvance::Completed;
        }
    }

    /// 把某个槽暂存区的输出分发到下游(此时不持有任何算子回调栈)。
    pub(super) fn flush_staging(&self, n: NodeId, slot: usize) -> Result<bool> {
        self.flush_staging_inner(n, slot, false)
    }

    pub(super) fn flush_staging_inner(
        &self,
        n: NodeId,
        slot: usize,
        continuing: bool,
    ) -> Result<bool> {
        let node = &self.nodes[n];
        let input_ts = unsafe { node.ctx_slot(slot) }.input_ts;
        let reservations = {
            let ctx = unsafe { node.ctx_slot(slot) };
            let outputs: Vec<(EdgeId, usize)> = node
                .outputs
                .iter()
                .copied()
                .zip(ctx.staging.iter())
                .map(|(edge, packets)| (edge, packets.len()))
                .collect();
            let Some(reservations) = self.reserve_internal_capacity(n, &outputs)? else {
                return Ok(false);
            };
            reservations
        };
        if self.shared.is_cancelled() || self.shared.has_error() {
            self.release_internal_reservations_after_rollback(&reservations);
            unsafe { node.ctx_slot(slot) }.discard_staging();
            self.resume_blocked_flushes_after_rollback();
            return Ok(true);
        }
        // Preflight every output in every build mode before publishing any sibling.
        // Validation must not mutate last_sent: a later invalid output would otherwise
        // leave earlier outputs with committed history even though none of this
        // invocation was dispatched. Release must reject stale packets before dispatch,
        // not merely record their timestamps afterward.
        {
            let validation = (|| -> std::result::Result<Vec<(EdgeId, Timestamp)>, String> {
                let ctx = unsafe { node.ctx_slot(slot) };
                let mut validated = Vec::new();
                for (edge, packets) in node.outputs.iter().zip(ctx.staging.iter()) {
                    if let Some(timestamp) = self.edges[*edge]
                        .subscription
                        .validate_output_monotonic(&self.edges[*edge], packets)?
                    {
                        validated.push((*edge, timestamp));
                    }
                }
                Ok(validated)
            })();
            match validation {
                Ok(validated) => {
                    for (edge, timestamp) in validated {
                        self.edges[edge]
                            .subscription
                            .commit_output_monotonic(&self.edges[edge], timestamp);
                    }
                }
                Err(message) => {
                    unsafe { node.ctx_slot(slot) }.discard_staging();
                    self.shared.record_error(Error::Kernel(format!(
                        "node `{}`: {}",
                        self.nodes[n].name, message
                    )));
                    self.notify_activity();
                    self.release_internal_reservations_after_rollback(&reservations);
                    self.resume_blocked_flushes();
                    return Ok(true);
                }
            }
        }
        // 逐口处理,不再先 `collect` 成一个临时 `Vec<OutputBatch>`(perf 显示那个临时
        // Vec 连带 malloc/free 可观)。仍然**不在调用 `dispatch` 时持有 `&mut Context`** ——
        // 那是本函数原有的安全性质(避免与回调期交出的 `*mut Context` 形成别名),保留。
        for i in 0..node.outputs.len() {
            let edge = node.outputs[i];
            let (mut packets, explicit_bound) = {
                let ctx = unsafe { node.ctx_slot(slot) };
                (
                    std::mem::take(&mut ctx.staging[i]),
                    ctx.next_bounds[i].take(),
                )
            };
            let dispatched =
                self.flush_one(n, edge, &mut packets, explicit_bound, input_ts, continuing);
            // 归还缓冲:清空后放回 staging,容量得以复用 —— 否则下次产出要重新分配。
            // 单接收方路径已直接移交所有权；这里再清理可能残留的引用（例如存在 observer
            // 或被取消/拒收的包），然后才唤醒消费者。
            packets.clear();
            unsafe { node.ctx_slot(slot) }.staging[i] = packets;
            if dispatched {
                // Data and an explicit bound may be emitted together. Publish the
                // bound after releasing staging references, since propagation can
                // schedule consumers that request exclusive access to the payload.
                if let Some(bound) = explicit_bound {
                    self.propagate_bound(edge, bound);
                } else {
                    self.schedule_consumers(edge);
                }
            }
        }
        self.release_internal_reservations(&reservations);
        // 真正入队后 reservation 已转化为 queue len / bytes；此刻重试其它被挡住的刷新。
        self.resume_blocked_flushes();
        Ok(true)
    }

    pub(super) fn reserve_internal_capacity(
        &self,
        producer: NodeId,
        outputs: &[(EdgeId, usize)],
    ) -> Result<Option<Vec<InputQueueReservation>>> {
        let mut reservations = Vec::new();
        for &(edge, count) in outputs {
            if count == 0 {
                continue;
            }
            for &(consumer, port) in &self.edges[edge].consumers {
                let node = &self.nodes[consumer];
                let input = &node.input_ports[port];
                if input.is_back_edge
                    || input.is_sticky
                    || matches!(node.policy, InputPolicy::FixedSize { .. })
                {
                    continue;
                }
                let Some(capacity) = input.capacity else {
                    continue;
                };
                if count > capacity {
                    self.release_internal_reservations_after_rollback(&reservations);
                    self.resume_blocked_flushes_after_rollback();
                    return Err(Error::Kernel(format!(
                        "node `{}` emits a batch of {count} packets to edge `{}`, exceeding consumer \
                         `{}` input port `{}` effective packet capacity {capacity}; set \
                         `input_queues.packets` or `input_queues.ports.{}.packets` to at least {count}, \
                         or emit smaller batches",
                        self.nodes[producer].name,
                        self.edges[edge].name,
                        node.name,
                        node.in_ports.name(port).unwrap_or("?"),
                        node.in_ports.name(port).unwrap_or("?"),
                    )));
                }
                match input.try_reserve(capacity, count) {
                    ReserveOutcome::Full {
                        queued,
                        reserved,
                        generation,
                    } => {
                        self.nodes[producer]
                            .sched
                            .lock()
                            .expect("scheduler lock poisoned")
                            .blocked_input_generation = Some((consumer, port, generation));
                        self.mark_input_queue_blocked(InputQueueBlockContext {
                            producer,
                            consumer,
                            port,
                            capacity,
                            queued,
                            reserved,
                            incoming: count,
                        });
                        self.release_internal_reservations_after_rollback(&reservations);
                        self.resume_blocked_flushes_after_rollback();
                        return Ok(None);
                    }
                    ReserveOutcome::Reserved => {
                        reservations.push(InputQueueReservation {
                            node: consumer,
                            port,
                            packets: count,
                        });
                        self.finish_input_queue_block(consumer, port, true);
                    }
                }
            }
        }
        Ok(Some(reservations))
    }

    pub(super) fn release_internal_reservations(&self, reservations: &[InputQueueReservation]) {
        for reservation in reservations {
            self.nodes[reservation.node].input_ports[reservation.port]
                .release_reservation(reservation.packets);
        }
    }

    pub(super) fn release_internal_reservations_after_rollback(
        &self,
        reservations: &[InputQueueReservation],
    ) {
        for reservation in reservations {
            self.nodes[reservation.node].input_ports[reservation.port]
                .release_reservation_after_rollback(reservation.packets);
        }
    }

    pub(super) fn epoch_us(&self) -> i64 {
        self.epoch.elapsed().as_micros().min(i64::MAX as u128) as i64
    }

    pub(super) fn mark_input_queue_blocked(&self, context: InputQueueBlockContext) {
        let InputQueueBlockContext {
            producer,
            consumer,
            port,
            capacity,
            queued,
            reserved,
            incoming,
        } = context;
        let Some(event) = self.nodes[consumer].input_ports[port]
            .stats
            .begin_block(self.epoch_us())
        else {
            return;
        };
        if event.is_power_of_two() {
            runtime::log_warn(&format!(
                "internal backpressure #{event}: producer `{}` paused by consumer `{}` input \
                 `{}` (capacity={capacity} packets, queued={queued}, reserved={reserved}, \
                 incoming={incoming}); the worker was released and will resume after dequeue",
                self.nodes[producer].name,
                self.nodes[consumer].name,
                self.nodes[consumer].in_ports.name(port).unwrap_or("?"),
            ));
        }
    }

    pub(super) fn finish_input_queue_block(&self, node: NodeId, port: usize, log_recovery: bool) {
        let Some((event, elapsed)) = self.nodes[node].input_ports[port]
            .stats
            .finish_block(self.epoch_us())
        else {
            return;
        };
        if log_recovery && event.is_power_of_two() {
            let producer = self.edges[self.nodes[node].input_ports[port].edge]
                .producer
                .map(|producer| self.nodes[producer].name.as_str())
                .unwrap_or("<graph input>");
            runtime::log_info(&format!(
                "internal backpressure #{event} cleared: producer `{producer}` resumed after \
                 consumer `{}` input `{}` drained (blocked {elapsed}us)",
                self.nodes[node].name,
                self.nodes[node].in_ports.name(port).unwrap_or("?"),
            ));
        }
    }

    pub(super) fn finish_all_backpressure_blocks(&self) {
        for node in 0..self.nodes.len() {
            for port in 0..self.nodes[node].input_ports.len() {
                self.finish_input_queue_block(node, port, false);
            }
        }
    }

    pub(super) fn backpressure_stall_details(&self, producers: &[NodeId]) -> Vec<String> {
        let producer_set: BTreeSet<NodeId> = producers.iter().copied().collect();
        let mut details = Vec::new();
        for (consumer, node) in self.nodes.iter().enumerate() {
            for (port, input) in node.input_ports.iter().enumerate() {
                let edge = input.edge;
                let Some(producer) = self.edges[edge].producer else {
                    continue;
                };
                if !producer_set.contains(&producer) {
                    continue;
                }
                let Some(queue) = self.input_queue_stats(consumer, port) else {
                    continue;
                };
                if !queue.blocked {
                    continue;
                }
                let capacity = queue
                    .packet_capacity
                    .map_or_else(|| "unbounded".to_string(), |value| value.to_string());
                details.push(format!(
                    "{} -> {}.{}(capacity={}, queued={}, reserved={}, blocked={}us)",
                    self.nodes[producer].name,
                    queue.node_name,
                    queue.port_name,
                    capacity,
                    queue.queued_packets,
                    queue.reserved_packets,
                    queue.blocked_for_us,
                ));
            }
        }
        details
    }

    /// `flush_staging` 的单个输出口分支;调用前已完成所有输出口的时间戳预检。
    pub(super) fn flush_one(
        &self,
        n: NodeId,
        edge: EdgeId,
        packets: &mut Vec<Packet>,
        explicit_bound: Option<Timestamp>,
        input_ts: Timestamp,
        continuing: bool,
    ) -> bool {
        if !packets.is_empty() {
            if self.basic_stats() {
                self.nodes[n]
                    .stats
                    .packets_out
                    .fetch_add(packets.len() as u64, Ordering::Relaxed);
            }
            self.dispatch(edge, &mut PacketBatch::Many(packets));
            // flush_staging propagates any explicit bound after clearing packets.
            return true;
        }
        // **没有产出时也必须推进下游边界**,否则下游会永远等这一路。
        // 这是自动的:算子不显式调 SetNextTimestampBound 也不会卡住管线
        // (Filter 这类会丢包的算子因此不必自己操心)。
        // 协作式流式续跑中间步(`continuing == true`)暂不自动推进边界,
        // 以便后续步仍可在 `>= input_ts` 上产出该口数据;仅显式 bound 会立即传播。
        let bound = match explicit_bound {
            Some(b) => b,
            None if !continuing && input_ts.is_allowed_in_stream() => {
                input_ts.next_allowed_in_stream()
            }
            None => return false,
        };
        self.propagate_bound(edge, bound);
        false
    }
}

#[cfg(test)]
mod blocked_flush_tests {
    use super::*;
    use crate::kernel_api::{register_kernel, Kernel, KernelCtx};
    use std::sync::Once;

    #[derive(Default)]
    struct ReservationProbe;

    impl Kernel for ReservationProbe {
        fn process(&mut self, _context: &mut KernelCtx) -> Result<()> {
            Ok(())
        }
    }

    fn register_probe() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| register_kernel::<ReservationProbe>("BlockedFlushProbe").unwrap());
    }

    fn node_id(inner: &GraphInner, name: &str) -> NodeId {
        inner
            .nodes
            .iter()
            .position(|node| node.name == name)
            .unwrap_or_else(|| panic!("missing node {name}"))
    }

    fn edge_id(inner: &GraphInner, name: &str) -> EdgeId {
        inner
            .edges
            .iter()
            .position(|edge| edge.name == name)
            .unwrap_or_else(|| panic!("missing edge {name}"))
    }

    fn stage_one(inner: &GraphInner, node: NodeId, port: usize, value: i64) {
        unsafe { inner.nodes[node].ctx_slot(0) }.staging[port]
            .push(Packet::from_i64(value).at(Timestamp(value)));
    }

    #[test]
    fn reservation_rollback_wakes_a_producer_parked_on_an_earlier_edge() {
        register_probe();
        let graph = Graph::from_yaml(
            r#"
            nodes:
              - {name: a, kernel: BlockedFlushProbe, output_ports: [x, y]}
              - {name: b, kernel: BlockedFlushProbe, output_ports: [z]}
              - {name: sink_x, kernel: BlockedFlushProbe, input_ports: [x], input_queues: {packets: 2}}
              - {name: sink_y, kernel: BlockedFlushProbe, input_ports: [y], input_queues: {packets: 1}}
              - {name: sink_z, kernel: BlockedFlushProbe, input_ports: [z], input_queues: {packets: 1}}
            "#,
        )
        .unwrap();
        let inner = &graph.inner;
        let a = node_id(inner, "a");
        let b = node_id(inner, "b");
        let sink_x = node_id(inner, "sink_x");
        let sink_y = node_id(inner, "sink_y");
        let sink_z = node_id(inner, "sink_z");
        let ax = edge_id(inner, "x");
        let ay = edge_id(inner, "y");

        inner.nodes[sink_x].input_ports[0]
            .enqueue(
                &[Packet::from_i64(1).at(Timestamp(1))],
                None,
                &inner.shared,
                None,
            )
            .unwrap();
        inner.nodes[sink_y].input_ports[0]
            .enqueue(
                &[Packet::from_i64(2).at(Timestamp(2))],
                None,
                &inner.shared,
                None,
            )
            .unwrap();
        stage_one(inner, b, 0, 3);
        {
            let mut sched = inner.nodes[b].sched.lock().unwrap();
            sched.in_flight = 1;
            inner.set_blocked_flush(
                b,
                &mut sched,
                BlockedFlush::Invocation {
                    slot: 0,
                    ok: true,
                    continuing: false,
                },
            );
        }

        assert!(inner
            .reserve_internal_capacity(a, &[(ax, 1), (ay, 1)])
            .unwrap()
            .is_none());
        assert_eq!(inner.nodes[sink_x].input_ports[0].queue_len(), 1);
        assert_eq!(inner.nodes[sink_x].input_ports[0].reserved(), 0);
        assert_eq!(inner.nodes[sink_y].input_ports[0].reserved(), 0);
        assert_eq!(inner.nodes[sink_z].input_ports[0].queue_len(), 1);
        assert!(inner.nodes[b].sched.lock().unwrap().blocked_flush.is_none());
        let queued = inner.nodes[sink_z].input_ports[0]
            .queue
            .lock()
            .unwrap()
            .front()
            .and_then(Packet::as_i64);
        assert_eq!(queued, Some(3));
    }

    #[test]
    fn a_resume_between_full_observation_and_parking_cannot_be_lost() {
        register_probe();
        for kind in [
            BlockedFlush::Initialize,
            BlockedFlush::Invocation {
                slot: 0,
                ok: true,
                continuing: false,
            },
            BlockedFlush::EndRun,
        ] {
            let graph = Graph::from_yaml(
                r#"
                nodes:
                  - {name: producer, kernel: BlockedFlushProbe, output_ports: [out]}
                  - {name: sink, kernel: BlockedFlushProbe, input_ports: [out], input_queues: {packets: 1}}
                "#,
            )
            .unwrap();
            let inner = &graph.inner;
            let producer = node_id(inner, "producer");
            let sink = node_id(inner, "sink");
            inner.nodes[sink].input_ports[0]
                .enqueue(
                    &[Packet::from_i64(1).at(Timestamp(1))],
                    None,
                    &inner.shared,
                    None,
                )
                .unwrap();
            stage_one(inner, producer, 0, 2);

            let observed = inner.blocked_flush_generation.load(Ordering::Acquire);
            assert!(!inner.flush_staging(producer, 0).unwrap());
            assert!(inner.nodes[sink].input_ports[0]
                .pop_front(&inner.shared, None)
                .0
                .is_some());
            // The consumer's resume runs before the producer publishes its marker.
            inner.resume_blocked_flushes();
            {
                let mut sched = inner.nodes[producer].sched.lock().unwrap();
                sched.flushing = true;
                assert!(inner.park_blocked_flush(producer, &mut sched, kind, observed));
                assert!(sched.blocked_flush.is_none());
                assert!(sched.flushing);
            }
            // No second dequeue is needed: the raced park retries immediately.
            assert!(inner.flush_staging(producer, 0).unwrap());
            assert_eq!(inner.nodes[sink].input_ports[0].queue_len(), 1);
            let queued = inner.nodes[sink].input_ports[0]
                .queue
                .lock()
                .unwrap()
                .front()
                .and_then(Packet::as_i64);
            assert_eq!(queued, Some(2));
        }
    }

    #[test]
    fn rollback_between_full_observation_and_parking_cannot_be_lost() {
        register_probe();
        for kind in [
            BlockedFlush::Initialize,
            BlockedFlush::Invocation {
                slot: 0,
                ok: true,
                continuing: false,
            },
            BlockedFlush::EndRun,
        ] {
            let graph = Graph::from_yaml(
                r#"
                nodes:
                  - {name: a, kernel: BlockedFlushProbe, output_ports: [y]}
                  - {name: b, kernel: BlockedFlushProbe, output_ports: [x]}
                  - {name: sink_x, kernel: BlockedFlushProbe, input_ports: [x], input_queues: {packets: 2}}
                  - {name: sink_y, kernel: BlockedFlushProbe, input_ports: [y], input_queues: {packets: 1}}
                "#,
            )
            .unwrap();
            let inner = &graph.inner;
            let a = node_id(inner, "a");
            let b = node_id(inner, "b");
            let sink_x = node_id(inner, "sink_x");
            let sink_y = node_id(inner, "sink_y");
            let ax = edge_id(inner, "x");
            let ay = edge_id(inner, "y");

            inner.nodes[sink_x].input_ports[0]
                .enqueue(
                    &[Packet::from_i64(1).at(Timestamp(1))],
                    None,
                    &inner.shared,
                    None,
                )
                .unwrap();
            inner.nodes[sink_y].input_ports[0]
                .enqueue(
                    &[Packet::from_i64(2).at(Timestamp(2))],
                    None,
                    &inner.shared,
                    None,
                )
                .unwrap();

            std::thread::scope(|scope| {
                // Block A after it reserves X but before it observes Y as Full. This
                // forces the exact rollback interleaving without timing-dependent sleeps.
                let y_queue = inner.nodes[sink_y].input_ports[0].queue.lock().unwrap();
                let a_thread = scope.spawn(|| {
                    inner
                        .reserve_internal_capacity(a, &[(ax, 1), (ay, 1)])
                        .unwrap()
                });
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while inner.nodes[sink_x].input_ports[0].reserved() == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "producer did not reserve the earlier edge"
                    );
                    std::thread::yield_now();
                }

                stage_one(inner, b, 0, 3);
                let observed = inner.blocked_flush_generation.load(Ordering::Acquire);
                assert!(!inner.flush_staging(b, 0).unwrap());

                // A now observes Y as Full and rolls back X after B observed Full on X
                // but before B publishes its blocked marker.
                drop(y_queue);
                assert!(a_thread.join().unwrap().is_none());
                assert_eq!(inner.nodes[sink_x].input_ports[0].reserved(), 0);

                // A's own failed port did not gain capacity, so it must park rather than
                // recursively retrying the reservation that just failed.
                let (retry, blocked) = {
                    let mut sched = inner.nodes[a].sched.lock().unwrap();
                    sched.flushing = true;
                    let retry = inner.park_blocked_flush(a, &mut sched, kind, observed);
                    let blocked = sched.blocked_flush.is_some();
                    inner.clear_blocked_flush(a, &mut sched);
                    sched.flushing = false;
                    (retry, blocked)
                };
                assert!(!retry);
                assert!(blocked);

                // B observed X before the rollback. No dequeue or unrelated resume occurs;
                // the per-input epoch alone must make its raced park retry immediately.
                let (retry, blocked, flushing) = {
                    let mut sched = inner.nodes[b].sched.lock().unwrap();
                    sched.flushing = true;
                    let retry = inner.park_blocked_flush(b, &mut sched, kind, observed);
                    let blocked = sched.blocked_flush.is_some();
                    let flushing = sched.flushing;
                    if !retry {
                        inner.clear_blocked_flush(b, &mut sched);
                        sched.flushing = false;
                    }
                    (retry, blocked, flushing)
                };
                assert!(retry);
                assert!(!blocked);
                assert!(flushing);
                assert!(inner.flush_staging(b, 0).unwrap());
                assert_eq!(inner.nodes[sink_x].input_ports[0].queue_len(), 2);
                let queued = inner.nodes[sink_x].input_ports[0]
                    .queue
                    .lock()
                    .unwrap()
                    .back()
                    .and_then(Packet::as_i64);
                assert_eq!(queued, Some(3));
            });
        }
    }
}
