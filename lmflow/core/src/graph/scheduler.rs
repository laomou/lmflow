//! Node claiming, dispatch, execution, and ordered output flushing.

use super::*;

/// Mutable owned packet batch passed through `dispatch` so the final recipient
/// (a single poller or the last internal consumer) can take ownership directly
/// without retaining an extra producer reference or allocating a temporary `Vec`.
pub(super) enum PacketBatch<'a> {
    One(&'a mut Option<Packet>),
    Many(&'a mut Vec<Packet>),
}

impl PacketBatch<'_> {
    pub(super) fn as_slice(&self) -> &[Packet] {
        match self {
            Self::One(slot) => slot.as_ref().map_or(&[][..], std::slice::from_ref),
            Self::Many(vec) => vec.as_slice(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub(super) fn last_timestamp(&self) -> Option<Timestamp> {
        self.as_slice().last().map(Packet::timestamp)
    }

    pub(super) fn drain_into(&mut self, mut sink: impl FnMut(Packet)) {
        match self {
            Self::One(slot) => {
                if let Some(pkt) = slot.take() {
                    sink(pkt);
                }
            }
            Self::Many(vec) => {
                for pkt in vec.drain(..) {
                    sink(pkt);
                }
            }
        }
    }
}

/// RAII token shared by delegated `Process` and `EndRun` callbacks. The graph-wide
/// atomic is what makes a DelegatingExecutor genuinely serial even when several
/// host threads enter blocking APIs or call `pump_step` concurrently.
pub(super) struct DelegatedRunningGuard<'a>(&'a AtomicBool);

impl Drop for DelegatedRunningGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
thread_local! {
    static TERMINATION_CLAIM_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

impl GraphInner {
    pub(super) fn state(&self) -> State {
        *self.state.lock().expect("state lock poisoned")
    }
    pub(super) fn set_state(&self, s: State) {
        // Lock order is lifecycle state -> termination state -> error. cancel()
        // takes the same path while deciding whether cancellation is already late.
        let mut state = self.state.lock().expect("state lock poisoned");
        if s == State::Terminated {
            // Lifecycle completion is the Normal linearization point. Every output
            // close callback has run by now, so a host observer error can still win;
            // an earlier cancel/error likewise remains the immutable terminal result.
            self.shared
                .claim_termination(crate::lifecycle::RunTermination::Normal);
            #[cfg(test)]
            TERMINATION_CLAIM_HOOK.with(|hook| {
                if let Some(hook) = hook.borrow_mut().take() {
                    hook();
                }
            });
        }
        *state = s;
        drop(state);
        if s == State::Terminated {
            self.request_wakeup();
        }
    }

    pub(super) fn send(&self, edge: EdgeId, pkt: Packet, blocking: bool) -> Result<()> {
        // Keep the owned packet slot declared before `admission` so any rejected or
        // unmoved packet still drops after `ingress` and `admission` are released.
        let mut pkt = Some(pkt);
        // The lease covers the initial state check, every backpressure wait, and
        // the final ingress commit. Reset cannot advance the generation until it
        // is dropped, so a Run-N send can never commit into Run N+1.
        let admission = self.admission()?;
        match self.state() {
            State::Running => {}
            State::Draining | State::Terminated => return Err(Error::Closed),
            s => {
                return Err(Error::State(format!(
                    "send requires the graph to be Running (current {s:?}); call start first"
                )))
            }
        }
        if self.shared.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if let Some(e) = self.shared.first_error() {
            return Err(e);
        }
        if self.edges[edge].is_closed() {
            return Err(Error::Closed);
        }
        {
            let packet = pkt.as_ref().expect("input packet present before dispatch");
            // Stream data cannot carry internal lifecycle/bound sentinels.
            if !packet.timestamp().is_allowed_in_stream() {
                return Err(Error::InvalidArg(format!(
                    "packets on a graph input port must carry an explicit timestamp in the legal stream range (UNSET and other internal sentinels are invalid): {}",
                    packet.timestamp()
                )));
            }
            // Reject disabled/reserved/unregistered payload types before backpressure,
            // ingress ownership, timestamp history, or host dispatch.
            crate::packet::validate_type_id(packet.type_id()).map_err(|error| {
                Error::InvalidArg(format!(
                    "graph input port `{}` carries an invalid type: {error}",
                    self.edges[edge].name
                ))
            })?;
        }

        // Reject callback reentry before pumping delegated work for backpressure.
        if self.edges[edge].is_ingress_owner() {
            return Err(Error::State(
                "cannot send to the same input from its dispatch callback".into(),
            ));
        }
        // 全局水位:超限时把压力转化成图输入口背压(§7.5)。
        let mut watermark_blocked = false;
        while self.shared.over_watermark() {
            if !admission.is_current() {
                if watermark_blocked {
                    self.finish_watermark_block(edge, false);
                }
                return Err(Error::Closed);
            }
            if !blocking {
                return Err(Error::WouldBlock);
            }
            if !watermark_blocked {
                watermark_blocked = true;
                self.begin_watermark_block(edge);
            }
            // 长时间背压等待期间输入可能被关闭,图也可能被取消/出错。
            // 关流不会关闭 Run Admission,因此必须在这里重新检查输入状态。
            if self.edges[edge].is_closed() {
                self.finish_watermark_block(edge, false);
                return Err(Error::Closed);
            }
            if self.shared.is_cancelled() {
                self.finish_watermark_block(edge, false);
                return Err(Error::Cancelled);
            }
            if let Some(e) = self.shared.first_error() {
                self.finish_watermark_block(edge, false);
                return Err(e);
            }
            // 先记活动代数,再尝试推进/等待 —— 避免判定与等待之间丢唤醒。
            let before = self.activity_gen();
            if self.pump_step() {
                continue; // 在调用线程上推进了主线程执行器
            }
            // 本线程推不动。若线程池还有在飞任务,就等它们排水(这才是真正的背压);
            // 若全图都空了水位却下不去(如下游无人消费),那是真卡死 —— 报错而非永久阻塞。
            if self.workers_idle() {
                self.finish_watermark_block(edge, false);
                return Err(Error::WouldBlock);
            }
            self.wait_activity_since(before, std::time::Duration::from_millis(100));
        }
        if watermark_blocked {
            self.finish_watermark_block(edge, true);
        }

        // Do not reserve this input while pumping/waiting for watermark space:
        // delegated callbacks may need to close or send on it. Serialize only commit.
        let mut ingress = self.edges[edge].enter_ingress(blocking)?;
        let result = (|| {
            if !admission.is_current() {
                return Err(Error::Closed);
            }
            if self.edges[edge].is_closed() {
                return Err(Error::Closed);
            }
            if self.shared.is_cancelled() {
                return Err(Error::Cancelled);
            }
            if let Some(error) = self.shared.first_error() {
                return Err(error);
            }
            {
                let packet = pkt.as_mut().expect("input packet present before dispatch");
                // 时间戳单调性:图输入口强制校验(ADR #23)
                self.check_input_monotonic(edge, packet)?;
                if self.full_stats() {
                    packet.rebase_ingress_us(self.epoch_us());
                }
            }

            // 分发给该边的所有消费者与 poller/observer；单接收方路径直接移交所有权
            self.dispatch(edge, &mut PacketBatch::One(&mut pkt));
            self.schedule_consumers(edge);
            Ok(())
        })();
        let closing = ingress.release_unless_closing();
        if closing {
            self.close_edge_committed(edge);
            self.set_state_draining_if_all_inputs_closed();
        }
        // A callback on another input may have requested this close while this
        // sender owned the ingress. Drop ownership before draining so a
        // concurrent closer cannot leave a fresh deferral for this closed edge
        // after the drain has taken its snapshot.
        drop(ingress);
        self.drain_deferred_input_closes();
        result
    }

    /// 图输入口的时间戳必须严格递增(ADR #23)。
    ///
    /// 参照值单独记录在边上,而不是看队列里剩什么 —— 否则队列一排空,
    /// 回退甚至重复的时间戳就能悄悄混进来,下游行为随之变得难以解释。
    pub(super) fn check_input_monotonic(&self, edge: EdgeId, pkt: &Packet) -> Result<()> {
        let e = &self.edges[edge];
        let mut last = e.last_sent.lock().expect("timestamp lock poisoned");
        if *last != Timestamp::unset() && pkt.timestamp() <= *last {
            return Err(Error::InvalidArg(format!(
                "graph input port `{}` timestamps must be strictly increasing: previous {}, this one {}",
                e.name,
                *last,
                pkt.timestamp()
            )));
        }
        *last = pkt.timestamp();
        Ok(())
    }

    /// 把一批包投递到边的消费者与订阅者。
    ///
    /// 对最后一个接收方（无下游消费者且无 observer 时的最后一个 poller，或最后一个内部消费者）
    /// 直接移交 `Packet` 所有权而非 `clone`，在保留调用方缓冲容量的同时避免 producer
    /// 残留引用导致下游或宿主 `make_mutable` 触发静默 CoW。
    pub(super) fn dispatch(&self, edge_id: EdgeId, packets: &mut PacketBatch<'_>) {
        let edge = &self.edges[edge_id];
        let last_ts = packets.last_timestamp();
        if edge.is_graph_output && self.full_stats() {
            for pkt in packets.as_slice() {
                self.record_e2e(pkt);
            }
        }

        edge.subscription
            .dispatch_host(self, edge_id, packets, edge.consumers.is_empty());

        // 内部消费者:前 N-1 个克隆引用计数，最后一个直接移交所有权
        let last_consumer = edge.consumers.len().saturating_sub(1);
        for (idx, &(node, port)) in edge.consumers.iter().enumerate() {
            let consumer = &self.nodes[node];
            let input = &consumer.input_ports[port];
            let cap = if input.is_back_edge || input.is_sticky {
                Some(1) // 反馈寄存器 / sticky 最新值槽:cap-1 覆盖更新,只留最新一包
            } else {
                match &consumer.policy {
                    InputPolicy::FixedSize { capacity } => Some(*capacity),
                    _ => None,
                }
            };
            // fixed_size and feedback registers destructively evict the queue
            // prefix. Serialize that mutation with try_claim's readiness+pop
            // critical section; the lock order is always consumer sched -> queue.
            let sched = cap.map(|_| consumer.sched.lock().expect("scheduler lock poisoned"));
            let stats = self.basic_stats().then_some(&consumer.stats);
            let outcome = if idx == last_consumer {
                input.enqueue_owned(packets, cap, &self.shared, stats)
            } else {
                input.enqueue(packets.as_slice(), cap, &self.shared, stats)
            };
            drop(sched);
            let Some((depth, dropped, evicted, cause)) = outcome else {
                continue;
            };
            // 入队后,该口不会再来 <= 最后这个包时间戳的数据
            if let Some(ts) = last_ts {
                input.advance_bound(ts.next_allowed_in_stream());
            }
            // Publish the aggregate counter before releasing evicted payloads:
            // a foreign destructor may reenter and inspect dropped_count.
            if dropped > 0 {
                self.note_dropped(edge_id, dropped, cause);
            }
            // Dropping a foreign payload may reenter host code; do it only after
            // releasing both the input queue and consumer scheduler locks.
            drop(evicted);
            self.warn_if_over_soft_limit(edge_id, depth);
        }
        if let Some(timestamp) = last_ts {
            // Debug/test builds commit during the all-output preflight. Release
            // builds must retain the same history before a later explicit bound
            // can be checked against data emitted by this dispatch.
            #[cfg(not(any(debug_assertions, test)))]
            edge.subscription.commit_output_monotonic(edge, timestamp);
            self.publish_bound(edge_id, timestamp.next_allowed_in_stream());
        }
    }

    /// 记录丢包。**绝不静默**:首次丢弃打 WARN,之后按指数退避,避免日志洪水。
    /// `after` 是整条边的累计计数,`n`/`cause` 只描述本次事件(投递或关闭退役)的增量。
    pub(super) fn note_dropped(&self, edge_id: EdgeId, n: u64, cause: InputDropCause) {
        let e = &self.edges[edge_id];
        let before = e.dropped.fetch_add(n, Ordering::Relaxed); // 纯计数器
        let after = before + n;
        if before == 0 || after.is_power_of_two() {
            let reason = match cause {
                InputDropCause::FixedSize => {
                    "due to the fixed_size policy (consumer can't keep up; observe with dropped_count)"
                }
                InputDropCause::FeedbackRegister => {
                    "due to feedback-register eviction (latest-value register keeps only the newest packet; observe with dropped_count)"
                }
                InputDropCause::FeedbackRegisterClosed => {
                    "due to feedback-register consumer closed (queued or late feedback was discarded; observe with dropped_count)"
                }
                InputDropCause::StickyOverwrite | InputDropCause::StickyRetired => {
                    "due to sticky input cache update"
                }
            };
            let unit = if n == 1 { "packet" } else { "packets" };
            runtime::log_warn(&format!(
                "edge `{}` has dropped {} packets total; this event dropped {} {unit} {reason}",
                e.name, after, n
            ));
        }
    }

    /// 内部边只有软水位:超了告警,但**不阻塞生产者**(§7.5)。
    pub(super) fn warn_if_over_soft_limit(&self, edge_id: EdgeId, depth: usize) {
        let limit = self.shared.config.max_queue_size;
        if limit == 0 || depth <= limit {
            return;
        }
        // 指数退避,避免日志洪水:depth 恰为 limit 的 2^k 倍时才打
        let ratio = depth / limit;
        if ratio.is_power_of_two() {
            runtime::log_warn(&format!(
                "edge `{}` has {} packets backlogged (soft limit {}); consumer may not be keeping up",
                self.edges[edge_id].name, depth, limit
            ));
        }
    }

    pub(super) fn schedule_consumers(&self, edge: EdgeId) {
        let consumers: Vec<NodeId> = self.edges[edge].consumers.iter().map(|&(n, _)| n).collect();
        for n in consumers {
            self.schedule_node(n);
        }
    }

    /// 把一个已认领的调用派给节点所属的执行器。
    /// 与 `try_claim` 1:1 配对(每次成功认领派一个任务)。
    ///
    /// 全局 `in_flight` 已在认领仍持节点调度锁时递增,这里不能再加。否则
    /// `try_claim` 返回到任务真正入队之间会出现「节点已有已认领调用、全局仍显示空闲」
    /// 的窗口,`wait_done` 可能把正常排空误报成卡死。
    pub(super) fn dispatch_task(&self, n: NodeId) {
        let executor = &self.executors[self.nodes[n].executor];
        if !executor.submit(n) {
            // 池已关停(仅发生在拆图时):撤销全局计数。该次认领残留在 ready 里,
            // 但拆图路径不依赖精确排空(GraphInner::drop 兜底关流),不会死锁。
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        } else if executor.is_delegating() {
            self.request_wakeup();
        }
        self.notify_activity();
    }

    /// 线程池延迟任务入口：只有当前代次的等待 Source 会被重新放行。
    fn wake_source_on_worker(&self, n: NodeId, generation: u64) {
        let node = &self.nodes[n];
        if !node.source.try_wake(generation) {
            self.notify_activity();
            return;
        }
        if matches!(self.state(), State::Running | State::Draining)
            && !self.shared.is_cancelled()
            && !self.shared.has_error()
            && !node.source.is_done()
        {
            self.schedule_node(n);
        } else {
            let _ = self.maybe_close(n);
        }
        self.notify_activity();
    }

    /// 线程池延迟任务入口：仅当前代次的 `batch` `max_wait_ms` 到期后触发部分批冲刷。
    fn wake_batch_on_worker(&self, n: NodeId, generation: u64) {
        let node = &self.nodes[n];
        if node.batch_wake_gen.load(Ordering::Acquire) != generation {
            self.notify_activity();
            return;
        }
        let should_schedule = {
            let mut s = node.sched.lock().expect("scheduler lock poisoned");
            if let Some(wait) = &mut s.batch_wait {
                if wait.generation == generation {
                    wait.expired = true;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_schedule
            && matches!(self.state(), State::Running | State::Draining)
            && !self.shared.is_cancelled()
            && !self.shared.has_error()
        {
            self.schedule_node(n);
        } else {
            let _ = self.maybe_close(n);
        }
        self.notify_activity();
    }

    /// 释放因暂停或终止而驻留在 `sched.continuing` 的槽位(在锁外 drop 输入包,遵守 R1)。
    pub(super) fn retire_continuing_slot(&self, n: NodeId) -> bool {
        let node = &self.nodes[n];
        let slot = {
            let mut s = node.sched.lock().expect("scheduler lock poisoned");
            s.continuing.take()
        };
        let Some(slot) = slot else {
            return false;
        };
        unsafe { node.ctx_slot(slot) }.clear_inputs();
        unsafe { node.ctx_slot(slot) }.discard_staging();
        {
            let mut s = node.sched.lock().expect("scheduler lock poisoned");
            s.in_flight -= 1;
            s.free_slots.push(slot);
        }
        if self.mark_close_candidate(n) {
            self.dispatch_close_candidate(n);
        }
        true
    }

    pub(super) fn cancel_all_batch_waits_and_continuations(&self) {
        for (i, node) in self.nodes.iter().enumerate() {
            node.batch_wake_gen.fetch_add(1, Ordering::AcqRel);
            {
                let mut s = node.sched.lock().expect("scheduler lock poisoned");
                s.batch_wait = None;
            }
            self.retire_continuing_slot(i);
        }
    }

    /// 执行器空闲 = 没有已认领调用,且没有委托给宿主线程的待办。
    ///
    /// `in_flight` 在 `try_claim` 内、仍持节点调度锁时递增,覆盖「已认领但尚未入队」
    /// 的阶段;否则并发关流可能撞上瞬时假空闲。
    pub(super) fn workers_idle(&self) -> bool {
        self.in_flight.load(Ordering::SeqCst) == 0
            && !self.delegated_running.load(Ordering::Acquire)
            && self
                .executors
                .iter()
                .all(|executor| !executor.has_pending_work())
    }

    /// 逻辑空闲还要求没有因内部容量不足而保留的待刷新 staging。
    pub(super) fn is_idle(&self) -> bool {
        self.workers_idle()
            && self
                .blocked_flush_nodes
                .lock()
                .expect("blocked flush lock poisoned")
                .is_empty()
    }

    /// 任何进展都要通知:取到输出、节点关闭、出错、任务入队/完成。
    /// 否则阻塞中的宿主线程会白等到超时。
    pub(super) fn notify_activity(&self) {
        let (m, cv) = &self.activity;
        let mut a = m.lock().unwrap_or_else(|e| e.into_inner());
        a.gen = a.gen.wrapping_add(1);
        // 代数**必须**递增(防丢唤醒的本体);但没人在等时就别去做那次 futex 唤醒。
        let wake = a.waiters > 0;
        drop(a);
        if wake {
            cv.notify_all();
        }
    }

    /// 读取当前活动代数。**必须在判断 is_idle/is_done 之前读取**,再据此 `wait_activity_since`,
    /// 否则会丢唤醒:若在「判断非空闲」与「开始等待」之间任务恰好全部完成,
    /// 等待会一直睡到超时(那 55ms 的假慢就是这么来的)。
    pub(super) fn activity_gen(&self) -> u64 {
        self.activity
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gen
    }

    /// 等到活动代数不等于 `before`(即有新进展)或超时。
    pub(super) fn wait_activity_since(&self, before: u64, timeout: std::time::Duration) {
        let (m, cv) = &self.activity;
        let mut a = m.lock().unwrap_or_else(|e| e.into_inner());
        if a.gen != before {
            return; // 已有进展,不必等(也就不必登记为等待者)
        }
        // 在**持锁**期间登记:notifier 要么看见它(会 wake),要么还没拿到锁
        // (那它递增的 gen 会让下面的谓词立刻为假)。见 `Activity` 的说明。
        a.waiters += 1;
        let (mut guard, _res) = cv
            .wait_timeout_while(a, timeout, |x| x.gen == before)
            .unwrap_or_else(|e| e.into_inner());
        guard.waiters -= 1;
        drop(guard);
    }

    /// 认领一次调用:在锁下**原子地**取一个 context 槽、按对齐时间戳弹入输入、分配序号,
    /// 放进 `ready` 待执行。
    ///
    /// readiness 与弹包必须在同一把锁下完成,否则两个并发认领会取到同一时间戳的包。
    fn try_claim(&self, n: NodeId) -> ClaimOutcome {
        if self.shared.has_error() || self.shared.is_cancelled() {
            self.retire_continuing_slot(n);
            return ClaimOutcome::NotReady;
        }
        if self.paused.load(Ordering::SeqCst) {
            return ClaimOutcome::NotReady;
        }
        let node = &self.nodes[n];
        let mut s = node.sched.lock().expect("scheduler lock poisoned");
        if !s.opened || !s.run_active || s.close_started {
            return ClaimOutcome::NotReady;
        }
        if s.blocked_flush.is_some() {
            return ClaimOutcome::NotReady; // 先把已完成调用的 staging 刷出去,再认领新输入
        }
        if s.options.hook_active {
            return ClaimOutcome::NotReady; // exclusive on_options_updated hook in progress (R3)
        }
        // 优先继续协作式流式续跑(`continue_streaming`):槽位与输入仍留在原 Context,
        // `s.in_flight` 已保持为 1,只需分配新 seq 再次派发即可。
        if let Some(slot) = s.continuing.take() {
            let seq = s.next_seq;
            s.next_seq += 1;
            s.ready.push_back((slot, seq));
            self.in_flight.fetch_add(1, Ordering::SeqCst);
            return ClaimOutcome::Claimed {
                cancel_batch_wake_gen: None,
            };
        }
        if s.in_flight >= node.max_in_flight {
            return ClaimOutcome::NotReady; // 达容量上限;释放槽后由 finish→schedule_node 重扫
        }
        // sticky `require_initial`: 任一要求首包的 sticky 口为空时不能触发驱动口;
        // 若该 sticky 口已经关闭且驱动口已有积压数据,立即可见地报错而非静默死锁。
        for (port, input) in node.input_ports.iter().enumerate() {
            if !input.is_sticky || !input.sticky_require_initial {
                continue;
            }
            if input.queue_len() == 0 {
                if input.is_closed(Ordering::SeqCst)
                    && node.driving_ports().any(|p| node.queue_len(p) > 0)
                {
                    let port_name = node.in_ports.name(port).unwrap_or("?").to_string();
                    return ClaimOutcome::StickyMissing(port_name);
                }
                return ClaimOutcome::NotReady;
            }
        }
        if let Some(wait) = &mut s.batch_wait {
            if Instant::now() >= wait.deadline {
                wait.expired = true;
            }
        }
        let flush_partial_batch = s.batch_wait.as_ref().is_some_and(|w| w.expired);
        // 就绪判定(会短暂锁 input_queues / input_bounds,锁序 sched→queue/bound 一致)
        let ready = match node.readiness(flush_partial_batch) {
            super::node::ReadinessOutcome::Ready(ready) => ready,
            super::node::ReadinessOutcome::WaitForMore => {
                if let InputPolicy::Batch { max_wait_ms, .. } = &node.policy {
                    if *max_wait_ms > 0 && s.batch_wait.is_none() {
                        let delay = std::time::Duration::from_millis(*max_wait_ms);
                        let deadline = Instant::now() + delay;
                        let generation = node.batch_wake_gen.fetch_add(1, Ordering::AcqRel) + 1;
                        s.batch_wait = Some(super::node::BatchWait {
                            deadline,
                            generation,
                            expired: false,
                        });
                        return ClaimOutcome::ArmBatchWake { generation, delay };
                    }
                }
                return ClaimOutcome::NotReady;
            }
            super::node::ReadinessOutcome::NotReady => return ClaimOutcome::NotReady,
        };
        let inv_ts = if let Some(plan) = &ready.batch {
            plan.last_ts
        } else if node.is_source() {
            Timestamp(s.next_seq as i64)
        } else {
            ready.ts
        };
        let has_due_node_opts = s.options.has_due_updates(inv_ts);
        let has_due_block_opts = s
            .block_stage_options
            .iter()
            .any(|stage| stage.has_due_updates(inv_ts));
        if has_due_node_opts && node.kernel.has_options_hook() && s.in_flight > 0 {
            // Wait for concurrent slots to drain before running on_options_updated exclusively (R3).
            return ClaimOutcome::NotReady;
        }
        let cancel_batch_wake_gen = s.batch_wait.take().map(|wait| {
            node.batch_wake_gen.fetch_add(1, Ordering::AcqRel);
            wait.generation
        });
        let ts = ready.ts;
        let slot = s
            .free_slots
            .pop()
            .expect("a free slot must exist when in_flight < max");
        let seq = s.next_seq;
        s.next_seq += 1;
        s.in_flight += 1;
        s.ready.push_back((slot, seq));
        self.in_flight.fetch_add(1, Ordering::SeqCst);

        // 仍持 sched 锁弹入输入 —— 保证 readiness+pop 原子。该槽此刻独占(刚从 free 取出)。
        let ctx = unsafe { node.ctx_slot(slot) };
        ctx.reset();
        s.options.note_claimed_ts(inv_ts);
        if has_due_node_opts {
            let due = s.options.drain_due(inv_ts);
            if node.kernel.has_options_hook() {
                ctx.options = s.options.active.clone();
                ctx.options_version = s.options.active_version;
                ctx.pending_option_updates = due;
                ctx.options_hook_claimed = true;
                s.options.hook_active = true;
            } else {
                let (applied, last_route) = s.options.apply_due_without_hook(due);
                if applied > 0 {
                    node.stats
                        .options_updates_applied
                        .fetch_add(applied as u64, Ordering::Relaxed);
                }
                ctx.options = s.options.active.clone();
                ctx.options_version = s.options.active_version;
                if let Some(cfg) = last_route {
                    ctx.route_generation = node.kernel.swap_route_config(cfg);
                } else if node.kernel.is_route() {
                    ctx.route_generation = node.kernel.route_generation();
                }
            }
        } else {
            ctx.options = s.options.active.clone();
            ctx.options_version = s.options.active_version;
            if node.kernel.is_route() {
                ctx.route_generation = node.kernel.route_generation();
            }
        }
        if has_due_block_opts {
            for (stage_idx, stage_opts) in s.block_stage_options.iter_mut().enumerate() {
                stage_opts.note_claimed_ts(inv_ts);
                if stage_opts.has_due_updates(inv_ts) {
                    for upd in stage_opts.drain_due(inv_ts) {
                        ctx.pending_block_option_updates.push((stage_idx, upd));
                    }
                }
            }
        } else if !s.block_stage_options.is_empty() {
            for stage_opts in &mut s.block_stage_options {
                stage_opts.note_claimed_ts(inv_ts);
            }
        }
        let stats = self.basic_stats().then_some(&node.stats);
        // 批处理:按就绪期算好的计划,给每个驱动口整批弹包。各口取数可以不同
        // (对齐语义,见 `batch_readiness`)。input_ts = 本批末尾的对齐时间戳,下游单调。
        if let Some(plan) = &ready.batch {
            for &(port, count) in &plan.take {
                let input = &node.input_ports[port];
                let remaining =
                    input.pop_batch(count, &self.shared, stats, &mut ctx.input_batches[port]);
                // 每个参与口都推进到末尾时间戳之后 —— 与 sync 一致:即便某口本批一个包
                // 都没取到,也要告诉下游「本口不会再有 <= last_ts 的数据」。对齐保证了
                // 各口 <= last_ts 的包都已被消费(每轮取的是全局最小)。
                input.advance_bound(plan.last_ts.next_allowed_in_stream());
                ctx.inputs_done[port] = input.is_closed(Ordering::SeqCst) && remaining == 0;
            }
            // 非驱动口(back_edges 与 sticky_inputs):每次触发读最新值,不参与对齐、不推进 bound。
            for (port, input) in node.input_ports.iter().enumerate() {
                if input.is_back_edge {
                    let (popped, remaining) = input.pop_front(&self.shared, stats);
                    ctx.inputs[port] = popped;
                    ctx.inputs_done[port] = input.is_closed(Ordering::SeqCst) && remaining == 0;
                } else if input.is_sticky {
                    ctx.inputs[port] = input.peek_front();
                    ctx.inputs_done[port] = input.is_closed(Ordering::SeqCst);
                }
            }
            ctx.input_ts = plan.last_ts;
            return ClaimOutcome::Claimed {
                cancel_batch_wake_gen,
            };
        }
        for (port, input) in node.input_ports.iter().enumerate() {
            if input.is_back_edge {
                // 反馈寄存器:取最新一包(队列 cap-1),不参与 ts 对齐、不推进 bound。
                // 首拍(尚无反馈)队列为空 → ctx.inputs[port] = None,内核看到空反馈,自处理。
                let (popped, remaining) = input.pop_front(&self.shared, stats);
                ctx.inputs[port] = popped;
                ctx.inputs_done[port] = input.is_closed(Ordering::SeqCst) && remaining == 0;
                continue;
            }
            if input.is_sticky {
                // Sticky 最新值槽:零拷贝克隆当前缓存值(不弹出),不参与对齐、不推进 bound。
                ctx.inputs[port] = input.peek_front();
                ctx.inputs_done[port] = input.is_closed(Ordering::SeqCst);
                continue;
            }
            // 只处理「参与本次触发」的口(SyncSet:就绪组;其余策略:全部驱动口)。
            // 非参与口原样不动:不弹包、不推进 bound —— 它的包(可能属别的组)留给下次。
            let participates = ready.ports.as_ref().is_none_or(|set| set.contains(&port));
            if !participates {
                continue;
            }
            // 只取时间戳恰好等于 ts 的包;某口在该时刻没有数据是合法的(算子看到空包),
            // 这正是时间戳对齐的语义 —— 若无条件每口弹一个,就会把不同时刻的数据配到一起。
            // 一次临界区办三件事:读队首 ts、按需弹包、读剩余长度(ADR #36)。
            let (popped, remaining) = input.pop_if_timestamp(ts, &self.shared, stats);
            ctx.inputs[port] = popped;
            input.advance_bound(ts.next_allowed_in_stream());
            // `remaining` 与 pop 同一临界区内读得。这不改语义:`inputs_done` 还要求
            // `input_closed`,而关流后不再有 push,长度已稳定。
            ctx.inputs_done[port] = input.is_closed(Ordering::SeqCst) && remaining == 0;
        }
        // 源节点无输入包,用认领序号当单调时间戳(auto-emit 继承 → 下游单调,复用 seq 重排)。
        ctx.input_ts = if node.is_source() {
            Timestamp(seq as i64)
        } else {
            ts
        };
        ClaimOutcome::Claimed {
            cancel_batch_wake_gen,
        }
    }

    /// 尽力填满容量:反复认领并派任务,直到无法再认领。
    /// `max_in_flight == 1` 时每轮至多派一个,与串行行为一致。
    pub(super) fn schedule_node(&self, n: NodeId) {
        let node = &self.nodes[n];
        loop {
            match self.try_claim(n) {
                ClaimOutcome::Claimed {
                    cancel_batch_wake_gen,
                } => {
                    if let Some(generation) = cancel_batch_wake_gen {
                        self.executors[node.executor].cancel_batch_wake(n, generation);
                    }
                    self.dispatch_task(n);
                    // 本次认领已从某些内部输入队列弹包,可能为上游腾出了容量。
                    self.resume_blocked_flushes();
                }
                ClaimOutcome::ArmBatchWake { generation, delay } => {
                    let submitted = self.executors[node.executor].submit_batch_wake_if(
                        n,
                        generation,
                        delay,
                        || {
                            !self.shared.is_cancelled()
                                && !self.shared.has_error()
                                && node.batch_wake_gen.load(Ordering::Acquire) == generation
                        },
                    );
                    if !submitted {
                        let mut s = node.sched.lock().expect("scheduler lock poisoned");
                        if s.batch_wait
                            .as_ref()
                            .is_some_and(|wait| wait.generation == generation)
                        {
                            s.batch_wait = None;
                        }
                    }
                    self.notify_activity();
                    break;
                }
                ClaimOutcome::StickyMissing(port_name) => {
                    self.shared.record_error(Error::Kernel(format!(
                        "node `{}`: sticky input port `{port_name}` closed before delivering an initial packet (require_initial=true)",
                        node.name
                    )));
                    for executor in &self.executors {
                        executor.clear_delayed();
                    }
                    self.cancel_all_batch_waits_and_continuations();
                    self.resume_blocked_flushes();
                    self.finish_all_backpressure_blocks();
                    self.notify_activity();
                    self.request_wakeup();
                    break;
                }
                ClaimOutcome::NotReady => break,
            }
        }
    }

    /// Try to enter the graph-wide delegated callback section. The same token is
    /// used for `Process` and `Close`, so either callback excludes the other even
    /// when host threads race through `pump_step` or a blocking wait.
    pub(super) fn try_acquire_delegated_running(&self) -> Option<DelegatedRunningGuard<'_>> {
        self.delegated_running
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| DelegatedRunningGuard(&self.delegated_running))
    }

    /// 跑一个委托给宿主线程的任务。返回是否真的跑了。
    ///
    /// 多个宿主线程可能同时进入阻塞接口；原子闸门保证同一张图一次只由一个线程
    /// 执行委托任务。游标则让多个委托执行器轮询取任务，避免固定从第一个开始导致饥饿。
    pub(super) fn run_one_main_task(&self) -> bool {
        let Some(_running) = self.try_acquire_delegated_running() else {
            return false;
        };

        let len = self.executors.len();
        let start = self.delegated_cursor.fetch_add(1, Ordering::Relaxed) % len;
        let next = (0..len).find_map(|offset| {
            let index = (start + offset) % len;
            self.executors[index]
                .take_delegated()
                .map(|node| (index, node))
        });
        match next {
            Some((index, n)) => {
                self.delegated_cursor
                    .store(index.wrapping_add(1), Ordering::Relaxed);
                let started = self.full_stats().then(Instant::now);
                self.run_node(n);
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                self.executors[index].complete_delegated(started.map(|started| started.elapsed()));
                self.notify_activity();
                true
            }
            None => false,
        }
    }

    /// 执行一步:跑一个委托宿主回调(Process),或推进一次关流(至多一个 Close 尝试)。
    /// 返回是否真的做了事。
    pub(super) fn pump_step(&self) -> bool {
        // A finished branch must not wait for an unrelated delegated queue to
        // drain. Close candidates are recorded lazily, so the common no-Close
        // path keeps its O(1) dispatch behavior.
        if self.close_ready_count.load(Ordering::Acquire) != 0 {
            if self.try_advance_closing() {
                return true;
            }
            return self.run_one_main_task();
        }
        self.run_one_main_task() || self.try_advance_closing()
    }

    pub(super) fn delegated_tasks_pending(&self) -> bool {
        self.executors
            .iter()
            .any(|executor| executor.is_delegating() && executor.pending() > 0)
    }

    pub(super) fn request_wakeup(&self) {
        self.host_signal.request_wakeup(self.shared.graph_id());
    }

    pub(super) fn set_wakeup_callback(&self, callback: Option<WakeupCallback>) {
        let should_notify = self.delegated_tasks_pending()
            || self.shared.is_cancelled()
            || self.shared.has_error()
            || self.state() == State::Terminated;
        self.host_signal
            .set_wakeup(callback, should_notify, self.shared.graph_id());
    }

    pub(super) fn run_node(&self, n: NodeId) {
        let node = &self.nodes[n];
        // 取出一个待执行的调用(认领时已把输入弹进对应槽)。
        let inv = {
            node.sched
                .lock()
                .expect("scheduler lock poisoned")
                .ready
                .pop_front()
        };
        let Some((slot, seq)) = inv else {
            // 认领与派任务 1:1,理论上不会为空;稳妥起见走一遍收尾。
            self.finish(n);
            return;
        };

        // A claim may have waited in the executor queue while the graph stopped.
        // Retire it through the normal ordered-completion path without entering
        // user code, so slots, input references, and in-flight counts are released.
        if self.shared.is_cancelled() || self.shared.has_error() {
            self.release_unrun_options_hook(n, slot);
            self.complete_invocation(n, slot, seq, false, false);
            return;
        }

        // 契约类型校验(在本槽上,仅首次认领需要;流式续跑沿用同份已校验输入)。
        let first_step = unsafe { node.ctx_slot(slot) }.continuation_step == 0;
        let input_check = if first_step {
            self.check_input_types(n, slot)
        } else {
            Ok(())
        };
        let (ok, continuing) = match input_check {
            Err(e) => {
                self.release_unrun_options_hook(n, slot);
                (self.on_node_error(n, slot, e), false)
            }
            Ok(()) => {
                if first_step {
                    self.apply_pending_options_for_run_node(n, slot);
                }
                let rc = self.call_kernel(n, slot, KernelPhase::Process);
                let ctx = unsafe { node.ctx_slot(slot) };
                if node.is_source() {
                    if ctx.continue_streaming && rc == 0 {
                        ctx.continue_streaming = false;
                        return self.complete_invocation(
                            n,
                            slot,
                            seq,
                            self.on_node_error(
                                n,
                                slot,
                                Error::Kernel(format!(
                                    "[{}] continue_streaming is not valid for source nodes",
                                    node.name
                                )),
                            ),
                            false,
                        );
                    }
                    if ctx.source_yield.is_some() {
                        node.source.record_yield();
                    }
                    if ctx.source_done {
                        node.source.mark_done();
                        node.sched
                            .lock()
                            .expect("scheduler lock poisoned")
                            .source_reschedule = None;
                    } else if let Some(reschedule) = node.source.plan_reschedule(ctx.source_yield) {
                        node.sched
                            .lock()
                            .expect("scheduler lock poisoned")
                            .source_reschedule = Some(reschedule);
                    }
                } else if ctx.source_yield.is_some() && rc == 0 {
                    ctx.continue_streaming = false;
                    return self.complete_invocation(
                        n,
                        slot,
                        seq,
                        self.on_node_error(
                            n,
                            slot,
                            Error::Kernel(format!(
                                "[{}] source_yield is only valid for source nodes",
                                node.name
                            )),
                        ),
                        false,
                    );
                } else if ctx.continue_streaming && node.max_in_flight > 1 && rc == 0 {
                    ctx.continue_streaming = false;
                    return self.complete_invocation(
                        n,
                        slot,
                        seq,
                        self.on_node_error(
                            n,
                            slot,
                            Error::Kernel(format!(
                                "[{}] continue_streaming requires max_in_flight == 1 (got {})",
                                node.name, node.max_in_flight
                            )),
                        ),
                        false,
                    );
                }
                if let Err(e) = self.finish_callback(n, slot, rc) {
                    unsafe { node.ctx_slot(slot) }.continue_streaming = false;
                    (self.on_node_error(n, slot, e), false)
                } else {
                    if self.basic_stats() {
                        node.stats.processed.fetch_add(1, Ordering::Relaxed);
                    }
                    let wants_continue = unsafe { node.ctx_slot(slot) }.continue_streaming;
                    (true, wants_continue)
                }
            }
        };
        self.complete_invocation(n, slot, seq, ok, continuing);
    }

    /// 调用完成:按 `seq` 顺序刷新输出并释放槽。保证下游看到的时间戳单调 ——
    /// 即使后面的时间戳先算完,也要等前面的先刷。
    /// 算子失败时按本节点的 [`OnError`] 分流。返回值是给 `complete_invocation` 的 `ok`:
    /// **`true` 表示「走刷新路径」**(而非「成功」)。
    ///
    /// `Skip` 之所以返回 `true`,是因为刷新路径才会**推进下游时间戳边界** ——
    /// staging 已被 `discard_staging` 清空,于是 `flush_one` 落到「无产出」分支,
    /// 自动 `propagate_bound(input_ts + 1)`。这正是 `Filter` 丢包时依赖的同一套机制。
    /// 不推进边界的话下游会永远等这一刻,等于把一帧出错升级成整图卡死。
    pub(super) fn on_node_error(&self, n: NodeId, slot: usize, e: Error) -> bool {
        let node = &self.nodes[n];
        let before = node.stats.errors.fetch_add(1, Ordering::Relaxed);
        match node.on_error {
            OnError::Abort => {
                self.shared.record_error(e);
                false // 丢弃产出,不刷新;has_error 置位后调度不再放行 → 全图终止
            }
            OnError::Skip => {
                // 有损行为绝不静默:计数(node_stats().errors)+ 打 WARN。
                // 指数退避,避免每帧都错时刷爆日志(与 note_dropped 同法)。
                let after = before + 1;
                if before == 0 || after.is_power_of_two() {
                    runtime::log_warn(&format!(
                        "node `{}`: skipping a failed packet (on_error=skip), {} so far: {}",
                        node.name, after, e
                    ));
                }
                // 清掉这一包可能已写了一半的产出,再走刷新路径(仅为推进边界)。
                unsafe { node.ctx_slot(slot) }.discard_staging();
                true
            }
        }
    }

    pub(super) fn complete_invocation(
        &self,
        n: NodeId,
        slot: usize,
        seq: u64,
        ok: bool,
        continuing: bool,
    ) {
        let node = &self.nodes[n];
        if self.full_stats() {
            self.propagate_output_ingress(n, slot);
        }
        // 非续跑调用立即释放本次输入引用；否则本调用若因顺序刷新或内部背压暂存，
        // 已经投递到下游的同一 payload 仍会被上游 Context 持有，使下游 CoW 静默复制。
        // 流式续跑(`continuing == true`)需保留输入直到最后一步或取消/出错。
        if !continuing {
            unsafe { node.ctx_slot(slot) }.clear_inputs();
        }
        // 登记结果;当前无人刷新则由本线程担任刷新者。
        //
        // **快路**:重排缓冲为空、本次恰好就是待刷新序号、且当前无人刷新 —— 直接接手,
        // 不必经 `pending_flush`。`max_in_flight == 1`(默认)时这条恒成立:同一时刻只有
        // 一次调用在飞,`seq` 必然等于 `next_flush_seq`。避免每次调用一次 BTreeMap
        // 插入 + 删除(perf 实测这对增删连带堆分配约占 5~6%)。
        let mut first: Option<(usize, bool, bool)> = None;
        let be_flusher = {
            let mut s = node.sched.lock().expect("scheduler lock poisoned");
            if !s.flushing
                && s.blocked_flush.is_none()
                && s.pending_flush.is_empty()
                && seq == s.next_flush_seq
            {
                s.flushing = true;
                first = Some((slot, ok, continuing));
                true
            } else {
                s.pending_flush.insert(seq, (slot, ok, continuing));
                if s.flushing {
                    false
                } else {
                    s.flushing = true;
                    true
                }
            }
        };
        if be_flusher {
            self.drive_invocation_flushes(n, first);
        }
        self.finish(n);
    }

    pub(super) fn propagate_output_ingress(&self, n: NodeId, slot: usize) {
        let node = &self.nodes[n];
        let ctx = unsafe { node.ctx_slot(slot) };
        let ingress = if ctx.continuation_step > 0 && ctx.stream_ingress_us != 0 {
            ctx.stream_ingress_us
        } else {
            let mut min_ingress = ctx
                .inputs
                .iter()
                .enumerate()
                .filter(|&(port, _)| !node.input_ports[port].is_sticky)
                .filter_map(|(_, pkt)| pkt.as_ref().map(Packet::ingress_us))
                .filter(|value| *value != 0)
                .min()
                .unwrap_or(0);
            for (port, batch) in ctx.input_batches.iter().enumerate() {
                if node.input_ports[port].is_sticky {
                    continue;
                }
                for pkt in batch {
                    let value = pkt.ingress_us();
                    if value != 0 {
                        min_ingress = if min_ingress == 0 {
                            value
                        } else {
                            min_ingress.min(value)
                        };
                    }
                }
            }
            let resolved = if min_ingress == 0 {
                self.epoch_us()
            } else {
                min_ingress
            };
            ctx.stream_ingress_us = resolved;
            resolved
        };
        for packets in &ctx.staging {
            for pkt in packets {
                pkt.mark_ingress_us(ingress);
            }
        }
    }

    /// Source 的输出必须先按序刷新并释放槽，之后才能安排下一次延迟唤醒。
    pub(super) fn schedule_source_resumption(&self, n: NodeId) {
        self.schedule_source_resumption_inner(n, || {});
    }

    fn schedule_source_resumption_inner(&self, n: NodeId, before_wake: impl FnOnce()) {
        let node = &self.nodes[n];
        if !node.is_source() || !node.source.is_waiting() {
            return;
        }
        if self.shared.is_cancelled()
            || self.shared.has_error()
            || !matches!(self.state(), State::Running | State::Draining)
        {
            node.source.clear_wait();
            node.sched
                .lock()
                .expect("scheduler lock poisoned")
                .source_reschedule = None;
            return;
        }
        let reschedule = {
            let mut sched = node.sched.lock().expect("scheduler lock poisoned");
            if sched.in_flight != 0 || sched.blocked_flush.is_some() || sched.flushing {
                return;
            }
            sched.source_reschedule.take()
        };
        let Some(reschedule) = reschedule else {
            return;
        };
        // Test seam: pause after the initial admission check to race cancellation
        // with the executor's queue admission.
        before_wake();
        let generation = node.source.arm_wake(self.epoch_us(), reschedule.delay);
        if !self.executors[node.executor].submit_source_wake_if(
            n,
            generation,
            reschedule.delay,
            || !self.shared.is_cancelled() && !self.shared.has_error(),
        ) {
            node.source.clear_wait();
        }
        self.notify_activity();
    }

    /// 契约声明的输入类型校验。类型不符宁可报错,也不让算子按错误类型解读内存。
    pub(super) fn check_input_types(&self, n: NodeId, slot: usize) -> Result<()> {
        let node = &self.nodes[n];
        crate::invocation::check_inputs(unsafe { node.ctx_slot(slot) }, &node.input_types)
    }

    /// 算子暂存输出的类型校验。必须在离开回调后、派发前统一做,因为 C/C++/Python 的
    /// `emit` ABI 是 `void`:不能依赖算子检查返回值。放在这里也能覆盖源节点、图输出、
    /// `end_run` 产出以及所有语言的算子。
    pub(super) fn finish_callback(&self, n: NodeId, slot: usize, status: i32) -> Result<()> {
        let node = &self.nodes[n];
        crate::invocation::finish(unsafe { node.ctx_slot(slot) }, &node.output_types, status)
    }

    /// 把时间戳边界推给某条边的所有消费者,并重扫其就绪性。
    pub(super) fn propagate_bound(&self, edge: EdgeId, bound: Timestamp) {
        let consumers: Vec<(NodeId, usize)> = self.edges[edge].consumers.clone();
        for (node, port) in consumers {
            self.nodes[node].advance_bound(port, bound);
            self.schedule_node(node);
        }
        self.publish_bound(edge, bound);
    }

    /// 把单调推进的边界发布给显式订阅者。订阅策略与历史由 OutputSubscription 拥有。
    pub(super) fn publish_bound(&self, edge_id: EdgeId, bound: Timestamp) {
        self.edges[edge_id]
            .subscription
            .publish_bound(self, edge_id, bound);
    }

    /// 调用算子回调(在指定 context 槽上)。**调用期间不持有任何引擎锁**(R1),
    /// 并记录耗时以便定位卡死。可被并发调用(不同槽),故 `process` 必须可重入。
    pub(super) fn call_kernel(&self, n: NodeId, slot: usize, phase: KernelPhase) -> i32 {
        let node = &self.nodes[n];
        if self.full_stats() {
            crate::packet::begin_cow_copy_scope();
        }
        // 直接交出 UnsafeCell 内部指针:不构造 Rust 引用,故与回调内
        // 从该指针造出的 `&mut Context` 不冲突(该槽此刻由本调用独占持有)。
        let ctx_cell = node.ctxs[slot].get();
        let ctx_ptr = ctx_cell as *mut c_void;
        // 记账全走原子:改造前这里每次调用要拿 2 次 running_timing 锁 + 1 次 stats 锁
        // (再加 run_node 里的 processed 一次)。R1 要求「调算子时不持任何引擎锁」——
        // 原子天然满足,也顺带把 4 对 mutex 从每包热路径上去掉了。
        // 仅 full 统计读取时钟:`Instant::now()` + 末尾的 `elapsed()` 是每次
        // process 两次时钟读。
        // 一次时钟读两用:既作本次耗时起点,也作「本节点开始在跑」的时刻。
        let started = if self.full_stats() {
            Some(Instant::now())
        } else {
            None
        };
        if node.stats.in_flight.fetch_add(1, Ordering::Relaxed) == 0 {
            if let Some(t) = started {
                let since_epoch = t.saturating_duration_since(self.epoch).as_micros() as i64;
                node.stats.started_us.store(since_epoch, Ordering::Relaxed);
            }
        }

        // Source rate 只记录本次实际开始时刻；完成后由延迟唤醒节流，不在 worker 内 sleep。
        if matches!(phase, KernelPhase::Process) {
            node.source.record_fire();
        }

        // 安全性:ctx_ptr 来自本槽的 UnsafeCell,该槽此刻独占。
        let _buffer_pool = crate::buffer_pool::enter(self.shared.buffer_pool.clone());
        let rc = runtime::with_graph_callback(self.shared.graph_id(), || unsafe {
            match phase {
                KernelPhase::Initialize => node.kernel.initialize(ctx_ptr),
                KernelPhase::BeginRun => node.kernel.begin_run(ctx_ptr),
                KernelPhase::Process => node.kernel.process(ctx_ptr),
                KernelPhase::EndRun => {
                    let termination = self.shared.end_run_termination();
                    node.kernel.end_run(ctx_ptr, &termination)
                }
                KernelPhase::Shutdown => node.kernel.shutdown(ctx_ptr),
            }
        });
        if self.full_stats() {
            let cow = crate::packet::end_cow_copy_scope();
            if matches!(phase, KernelPhase::Process) {
                node.stats
                    .cow_copies
                    .fetch_add(cow.copies, Ordering::Relaxed);
                node.stats.cow_bytes.fetch_add(cow.bytes, Ordering::Relaxed);
            }
        }

        // 归零时**不清** started_us:读侧按 in_flight > 0 判断是否在跑,
        // 故无需清零,也就不存在「清零」与「新一次开始」互相覆盖的竞争。
        node.stats.in_flight.fetch_sub(1, Ordering::Relaxed);
        let Some(t0) = started else { return rc }; // 计时关闭:统计与 watchdog 都不适用
        let us = t0.elapsed().as_micros() as i64;
        // 逐次调用 trace:记录本次回调的 span(所有阶段,不只 Process)。仅在开启时;
        // 关闭时 record_trace 内部立即返回,且上面若非 full 也不会读到这里。
        if self.shared.trace_enabled() {
            let start_us = t0.saturating_duration_since(self.epoch).as_micros() as i64;
            // input_ts = 本次激活的对齐时间戳。回调只读它、且本槽此刻独占,故安全读;
            // Initialize/BeginRun/EndRun/Shutdown 阶段可能是 UNSET 哨兵。
            let input_ts = unsafe { (*ctx_cell).input_ts.0 };
            let tphase = match phase {
                KernelPhase::Initialize => crate::trace::TracePhase::Initialize,
                KernelPhase::BeginRun => crate::trace::TracePhase::BeginRun,
                KernelPhase::Process => crate::trace::TracePhase::Process,
                KernelPhase::EndRun => crate::trace::TracePhase::EndRun,
                KernelPhase::Shutdown => crate::trace::TracePhase::Shutdown,
            };
            self.shared
                .record_trace(n as u32, tphase, start_us, us, input_ts);
        }
        if matches!(phase, KernelPhase::Process) {
            node.stats.total_us.fetch_add(us, Ordering::Relaxed);
            node.stats.max_us.fetch_max(us, Ordering::Relaxed);
            node.stats.record_latency(us.max(0) as u64);
        }
        let wd = self.shared.config.watchdog_ms;
        if wd > 0 && us as u64 > wd * 1000 {
            runtime::log_warn(&format!(
                "node `{}`: one {:?} took {} ms, exceeding watchdog {} ms",
                node.name,
                phase,
                us / 1000,
                wd
            ));
        }
        rc
    }
}

enum ClaimOutcome {
    Claimed {
        cancel_batch_wake_gen: Option<u64>,
    },
    ArmBatchWake {
        generation: u64,
        delay: std::time::Duration,
    },
    StickyMissing(String),
    NotReady,
}

impl crate::executor::ExecutorTarget for GraphInner {
    fn run_task(&self, n: crate::executor::TaskId) {
        self.run_node(n);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        if self.shared.is_cancelled() || self.shared.has_error() {
            for executor in &self.executors {
                executor.clear_delayed();
            }
            self.cancel_all_batch_waits_and_continuations();
            self.resume_blocked_flushes();
            self.finish_all_backpressure_blocks();
        }
        self.notify_activity();
    }

    fn wake_source(&self, n: crate::executor::TaskId, generation: u64) {
        self.wake_source_on_worker(n, generation);
    }

    fn wake_batch(&self, n: crate::executor::TaskId, generation: u64) {
        self.wake_batch_on_worker(n, generation);
    }

    fn advance_close(&self, n: crate::executor::TaskId) {
        self.advance_close_on_worker(n);
    }

    fn task_completed(&self) {
        self.notify_activity();
        self.request_wakeup();
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum KernelPhase {
    Initialize,
    BeginRun,
    Process,
    EndRun,
    Shutdown,
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;

    fn packet(timestamp: i64) -> Packet {
        Packet::from_i64(1).at(Timestamp(timestamp))
    }

    #[test]
    fn internal_output_timestamps_must_be_monotonic_within_flush() {
        let edge = Edge::new("out".into());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(10), packet(10), packet(11), packet(11)])
            .unwrap();
        assert_eq!(*edge.last_sent.lock().unwrap(), Timestamp(11));
    }

    #[test]
    fn duplicate_internal_output_timestamps_across_flushes_are_rejected() {
        let edge = Edge::new("out".into());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(10)])
            .unwrap();
        // dispatch publishes this implicit bound after every non-empty flush.
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(11))
            .unwrap());
        let error = edge
            .subscription
            .check_output_monotonic(&edge, &[packet(10)])
            .unwrap_err();
        assert!(error.contains("behind published bound 11"));
    }

    #[test]
    fn regressing_internal_output_timestamps_are_rejected() {
        let edge = Edge::new("out".into());
        let error = edge
            .subscription
            .check_output_monotonic(&edge, &[packet(10), packet(9)])
            .unwrap_err();
        assert!(error.contains("timestamps must be monotonic"));
    }

    #[test]
    fn output_data_can_equal_the_published_bound() {
        let edge = Edge::new("out".into());
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(11))
            .unwrap());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(11)])
            .unwrap();
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(12))
            .unwrap());
    }

    #[test]
    fn output_data_behind_the_published_bound_is_rejected() {
        let edge = Edge::new("out".into());
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(11))
            .unwrap());
        let error = edge
            .subscription
            .check_output_monotonic(&edge, &[packet(10)])
            .unwrap_err();
        assert!(error.contains("behind published bound"));
    }

    #[test]
    fn advancing_bound_may_equal_last_data_timestamp() {
        let edge = Edge::new("out".into());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(10)])
            .unwrap();
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(10))
            .unwrap());
        assert!(!edge
            .subscription
            .advance_published_bound(&edge, Timestamp(10))
            .unwrap());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(11)])
            .unwrap();
    }

    #[test]
    fn advancing_bound_cannot_precede_last_data() {
        let edge = Edge::new("out".into());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(10)])
            .unwrap();
        let error = edge
            .subscription
            .advance_published_bound(&edge, Timestamp(9))
            .unwrap_err();
        assert!(error.contains("precedes last data timestamp"));
    }

    #[test]
    fn lower_or_duplicate_bounds_remain_ignored() {
        let edge = Edge::new("out".into());
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(11))
            .unwrap());
        assert!(!edge
            .subscription
            .advance_published_bound(&edge, Timestamp(11))
            .unwrap());
        assert!(!edge
            .subscription
            .advance_published_bound(&edge, Timestamp(10))
            .unwrap());
        edge.subscription
            .check_output_monotonic(&edge, &[packet(11)])
            .unwrap();
        assert!(!edge
            .subscription
            .advance_published_bound(&edge, Timestamp(11))
            .unwrap());
        assert!(edge
            .subscription
            .advance_published_bound(&edge, Timestamp(12))
            .unwrap());
    }
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;
    use crate::kernel_api::{register_kernel, Kernel, KernelContract, KernelCtx};
    use std::sync::{mpsc, Once};
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct FixedSizeRaceSink;

    impl Kernel for FixedSizeRaceSink {
        fn get_contract(contract: &mut KernelContract) {
            contract.input_any(0);
            contract.input_any(1);
        }

        fn process(&mut self, _context: &mut KernelCtx) -> Result<()> {
            Ok(())
        }
    }

    fn fixed_size_graph() -> (Graph, Arc<GraphInner>, EdgeId) {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| register_kernel::<FixedSizeRaceSink>("FixedSizeRaceSink").unwrap());
        let graph = Graph::from_yaml(
            r#"
executors: [{name: host, type: DelegatingExecutor}]
nodes:
  - name: sink
    kernel: FixedSizeRaceSink
    executor: host
    input_ports: [a, b]
    input_policy: {type: fixed_size, capacity: 1}
input_ports: [a, b]
"#,
        )
        .unwrap();
        let inner = Arc::clone(&graph.inner);
        let edge = inner
            .edges
            .iter()
            .position(|edge| edge.name == "a")
            .unwrap();
        (graph, inner, edge)
    }

    #[derive(Default)]
    struct Issue360Source;

    impl Kernel for Issue360Source {
        fn get_contract(contract: &mut KernelContract) {
            contract.output_type(0, crate::packet::type_id::I64);
        }

        fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
            context.source_done();
            Ok(())
        }
    }

    fn source_pool_graph() -> (Graph, Arc<GraphInner>) {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| register_kernel::<Issue360Source>("Issue360Source").unwrap());
        let graph = Graph::from_yaml(
            r#"
executors: [{name: cpu, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: Issue360Source, executor: cpu, input_ports: [], output_ports: [out]}
input_ports: []
output_ports: [out]
"#,
        )
        .unwrap();
        let inner = Arc::clone(&graph.inner);
        (graph, inner)
    }

    #[test]
    fn terminal_state_publication_serializes_with_cancellation() {
        let (graph, inner) = source_pool_graph();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let setter_inner = Arc::clone(&inner);
        let setter = std::thread::spawn(move || {
            TERMINATION_CLAIM_HOOK.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                }));
            });
            setter_inner.set_state(State::Terminated);
        });
        entered_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("terminal state claim did not reach the test hook");

        // The Normal claim and Terminated publication must be one state-lock
        // critical section. Otherwise cancel() can observe the stale nonterminal
        // state and mark the graph cancelled after Normal has already won.
        let state_was_held = inner.state.try_lock().is_err();
        let cancel_graph = graph.snapshot();
        let (cancel_started_tx, cancel_started_rx) = mpsc::channel();
        let (cancel_done_tx, cancel_done_rx) = mpsc::channel();
        let cancel = std::thread::spawn(move || {
            cancel_started_tx.send(()).unwrap();
            cancel_graph.cancel();
            cancel_done_tx.send(()).unwrap();
        });
        cancel_started_rx.recv().unwrap();
        let cancel_completed_while_claim_paused = cancel_done_rx
            .recv_timeout(Duration::from_millis(50))
            .is_ok();

        release_tx.send(()).unwrap();
        setter.join().unwrap();
        cancel.join().unwrap();

        assert!(
            state_was_held,
            "terminal state publication must hold the lifecycle state lock"
        );
        assert!(
            !cancel_completed_while_claim_paused,
            "cancellation must wait for terminal state publication"
        );
        assert_eq!(inner.state(), State::Terminated);
        assert_eq!(
            inner.shared.termination(),
            Some(crate::lifecycle::RunTermination::Normal)
        );
        assert!(
            !inner.shared.is_cancelled(),
            "a cancellation after the Normal claim must not mark the graph cancelled"
        );
    }

    #[test]
    fn zero_node_shutdown_serializes_with_terminal_publication() {
        let graph = Graph::from_yaml("nodes: []").unwrap();
        graph.start().unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let shutdown_graph = graph.snapshot();
        let shutdown = std::thread::spawn(move || {
            crate::graph::lifecycle::set_shutdown_cancel_hook(Box::new(move || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            }));
            shutdown_graph.shutdown().unwrap();
        });
        entered_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("shutdown did not reach the cancellation entry");

        // Publish the zero-node graph's Normal termination after shutdown has
        // observed Running but before it requests cancellation.
        graph.wait_done_timeout(Duration::from_secs(1)).unwrap();
        release_tx.send(()).unwrap();
        shutdown.join().unwrap();

        assert_eq!(graph.state(), State::Terminated);
        assert_eq!(
            graph.termination(),
            Some(crate::lifecycle::RunTermination::Normal)
        );
        assert!(
            !graph.shared_for_inspection().is_cancelled(),
            "shutdown must not mark an already-terminated zero-node graph cancelled"
        );
    }

    #[test]
    fn cancellation_during_source_resumption_cannot_requeue_delayed_wake() {
        let (graph, inner) = source_pool_graph();
        let node = &inner.nodes[0];
        inner.executors[node.executor]
            .start_with_spawner(Arc::downgrade(&inner), &mut |name, entry| {
                std::thread::Builder::new().name(name).spawn(entry)
            })
            .unwrap();
        inner.set_state(State::Running);
        {
            let mut sched = node.sched.lock().unwrap();
            sched.opened = true;
            sched.run_active = true;
        }
        let reschedule = node
            .source
            .plan_reschedule(Some(Duration::from_secs(60)))
            .unwrap();
        node.sched.lock().unwrap().source_reschedule = Some(reschedule);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let scheduler = Arc::clone(&inner);
        let worker = std::thread::spawn(move || {
            scheduler.schedule_source_resumption_inner(0, || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
        });

        let entered = entered_rx.recv_timeout(Duration::from_secs(1));
        graph.cancel();
        let _ = release_tx.send(());
        worker.join().unwrap();
        entered.unwrap();

        assert!(
            !inner.executors[node.executor].has_pending_work(),
            "cancelled source resumption must not leave a delayed wake behind"
        );
        assert!(!node.source.is_waiting());
        let error = graph.wait_done_timeout(Duration::from_secs(1)).unwrap_err();
        assert!(matches!(error, Error::Cancelled), "got {error:?}");
        assert_eq!(graph.state(), State::Terminated);

        graph.reset().unwrap();
        graph.start().unwrap();
        graph.wait_done_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(graph.state(), State::Terminated);
    }

    #[derive(Default)]
    struct MultiOutputInvalidSource;

    impl Kernel for MultiOutputInvalidSource {
        fn get_contract(contract: &mut KernelContract) {
            contract.output_type(0, crate::packet::type_id::I64);
            contract.output_type(1, crate::packet::type_id::I64);
        }

        fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
            context
                .emit(0, Packet::from_i64(1).at(Timestamp(10)))
                .unwrap();
            context
                .emit(1, Packet::from_i64(2).at(Timestamp(11)))
                .unwrap();
            context
                .emit(1, Packet::from_i64(3).at(Timestamp(9)))
                .unwrap();
            context.source_done();
            Ok(())
        }
    }

    #[cfg(any(debug_assertions, test))]
    #[test]
    fn multi_output_flush_preflights_every_output_before_publishing() {
        use crate::graph::poller::OutputEvent;

        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            register_kernel::<MultiOutputInvalidSource>("MultiOutputInvalidSource").unwrap()
        });
        let graph = Graph::from_yaml(
            r#"
executors: [{name: cpu, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: source, kernel: MultiOutputInvalidSource, executor: cpu, input_ports: [], output_ports: [good, bad]}
input_ports: []
output_ports: [good, bad]
"#,
        )
        .unwrap();
        let good = graph.add_poller("good").unwrap();
        let bad = graph.add_poller("bad").unwrap();

        graph.start().unwrap();
        let error = graph.wait_done_timeout(Duration::from_secs(1)).unwrap_err();
        assert!(matches!(error, Error::Kernel(_)), "got {error:?}");
        assert!(
            error.to_string().contains("timestamps must be monotonic"),
            "got {error}"
        );

        for (name, poller) in [("good", good), ("bad", bad)] {
            let mut events = Vec::new();
            while let Some(event) = poller.try_next_event() {
                events.push(event);
            }
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, OutputEvent::Packet(_))),
                "failed invocation published data on {name}: {events:?}"
            );
        }
    }

    #[test]
    fn fixed_size_dispatch_takes_consumer_sched_before_queue() {
        let (_graph, inner, edge) = fixed_size_graph();
        let node = &inner.nodes[0];
        let queue = node.input_ports[0].queue.lock().unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let dispatch_inner = Arc::clone(&inner);
        let worker = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            let mut pkt = Some(Packet::from_i64(1).at(Timestamp(0)));
            dispatch_inner.dispatch(edge, &mut PacketBatch::One(&mut pkt));
        });
        started_rx.recv().unwrap();

        // A destructive dispatch must take sched before waiting for the queue.
        // Holding the queue makes that ordering observable without a test hook.
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut sched_was_held = false;
        while Instant::now() < deadline {
            if node.sched.try_lock().is_err() {
                sched_was_held = true;
                break;
            }
            std::thread::yield_now();
        }

        drop(queue);
        worker.join().unwrap();
        assert!(
            sched_was_held,
            "fixed-size dispatch must acquire consumer sched before the input queue"
        );
    }
}
