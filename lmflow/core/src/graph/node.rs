use super::*;

pub(super) const LATENCY_BUCKETS: usize = 32;

pub(super) fn latency_bucket_upper_us(bucket: usize) -> u64 {
    1u64 << bucket.min(LATENCY_BUCKETS - 1)
}

fn latency_bucket(us: u64) -> usize {
    if us <= 1 {
        0
    } else {
        (u64::BITS - (us - 1).leading_zeros()) as usize
    }
    .min(LATENCY_BUCKETS - 1)
}

#[derive(Debug)]
pub(super) struct E2eStats {
    pub(super) frames: AtomicU64,
    pub(super) total_us: AtomicU64,
    pub(super) max_us: AtomicU64,
    pub(super) buckets: [AtomicU64; LATENCY_BUCKETS],
}

impl Default for E2eStats {
    fn default() -> Self {
        Self {
            frames: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl E2eStats {
    pub(super) fn record(&self, us: u64) {
        self.total_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
        self.buckets[latency_bucket(us)].fetch_add(1, Ordering::Relaxed);
        self.frames.fetch_add(1, Ordering::Release);
    }

    pub(super) fn reset(&self) {
        self.frames.store(0, Ordering::Relaxed);
        self.total_us.store(0, Ordering::Relaxed);
        self.max_us.store(0, Ordering::Relaxed);
        for bucket in &self.buckets {
            bucket.store(0, Ordering::Relaxed);
        }
    }
}

/// 输入策略(节点级可插拔,见 docs/design.md §7.10)。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputPolicy {
    /// 所有输入口齐备才触发。默认。
    Sync,
    /// 任一输入口有数据即触发,不等其它口。适合无需对齐的旁路处理。
    Immediate,
    /// 队列有界:**满则丢弃最旧的包**。实时场景必备 ——
    /// 摄像头 30fps 而算子只跑 10fps 时,无界队列会让内存无限增长,丢旧帧才是正确取舍。
    /// 就绪条件同 `Sync`。
    FixedSize { capacity: usize },
    /// **部分对齐**:把正向输入口划成若干组,每组内各自按时间戳对齐;任一组就绪即触发,
    /// 且本次只带上该组的口(其余口留空)。分组是正向输入口的一个**完整划分**(每口恰属一组),
    /// 反馈口不参与对齐。用于「A、B 该配对,C 独立」这类图。存的是输入口序号(建图时由端口名解析)。
    SyncSet { sets: Vec<Vec<usize>> },
    /// **批处理**:攒够 `size` 个**对齐元组**一次交给算子(`process()` 按批读
    /// `input_count`/`input_at`);关流或超过 `max_wait_ms`(非 0 时)不足一批也刷出。
    /// 多输入口时按时间戳对齐(与 `Sync` 同源),各口取数可以不同。用于批推理 / 窗口聚合。见 docs/design.md §7.10。
    Batch { size: usize, max_wait_ms: u64 },
}

impl InputPolicy {
    /// 从配置构造。`ins` 用于把 `sync_set` 里的端口**名字**解析成序号并校验;
    /// `back_edges` 与 `sticky_inputs` 中的非驱动口不参与 `sync_set` 的完整划分。
    pub(super) fn from_config(
        c: &crate::config::InputPolicyConfig,
        ins: &crate::kernel::PortTable,
        back_edges: &[String],
        sticky_inputs: &[crate::config::StickyInputConfig],
    ) -> Result<Self> {
        Ok(match c.r#type.as_str() {
            "immediate" => InputPolicy::Immediate,
            "fixed_size" => InputPolicy::FixedSize {
                capacity: c.capacity.max(1),
            },
            "batch" => InputPolicy::Batch {
                size: c.capacity.max(1),
                max_wait_ms: c.max_wait_ms,
            },
            "sync_set" => {
                if c.sets.is_empty() {
                    return Err(Error::InvalidArg(
                        "sync_set policy must provide sets (input port groups)".into(),
                    ));
                }
                let mut resolved: Vec<Vec<usize>> = Vec::new();
                let mut seen = vec![false; ins.len()];
                for set in &c.sets {
                    if set.is_empty() {
                        return Err(Error::InvalidArg("sync_set group must not be empty".into()));
                    }
                    let mut group = Vec::with_capacity(set.len());
                    for name in set {
                        let idx = ins.index_by_name(name).ok_or_else(|| {
                            Error::InvalidArg(format!(
                                "sync_set references nonexistent input port `{name}`"
                            ))
                        })?;
                        if back_edges.iter().any(|back_edge| back_edge == name) {
                            return Err(Error::InvalidArg(format!(
                                "sync_set back-edge input `{name}` must not appear in a group"
                            )));
                        }
                        if sticky_inputs.iter().any(|sticky| sticky.port == *name) {
                            return Err(Error::InvalidArg(format!(
                                "sync_set sticky input `{name}` must not appear in a group"
                            )));
                        }
                        if seen[idx] {
                            return Err(Error::InvalidArg(format!(
                                "sync_set input port `{name}` appears in multiple groups (groups must be disjoint)"
                            )));
                        }
                        seen[idx] = true;
                        group.push(idx);
                    }
                    resolved.push(group);
                }
                if let Some(miss) = (0..ins.len()).find(|&i| {
                    !seen[i]
                        && !back_edges
                            .iter()
                            .any(|back_edge| ins.name(i) == Some(back_edge.as_str()))
                        && !sticky_inputs
                            .iter()
                            .any(|sticky| ins.name(i) == Some(sticky.port.as_str()))
                }) {
                    return Err(Error::InvalidArg(format!(
                        "sync_set must cover all driving forward input ports; at least `{}` is missing (put it in its own group to keep it independent)",
                        ins.name(miss).unwrap_or("?")
                    )));
                }
                InputPolicy::SyncSet { sets: resolved }
            }
            _ => InputPolicy::Sync,
        })
    }
}

/// 一次触发的计划:处理时间戳 + 参与本次的输入口。
/// `ports = None` 表示「全部口」(Sync / Immediate / FixedSize 的现状,不分配);
/// `Some(set)` 表示「只这些口」(SyncSet 的就绪组)—— 认领时只对这些口弹包、推进 bound。
pub(super) struct Ready {
    pub(super) ts: Timestamp,
    pub(super) ports: Option<Vec<usize>>,
    /// 仅 `batch` 策略:就绪判定时已算好的取包计划。放在这里而不是认领时重算,
    /// 是为了保住「每口只拿一次队列锁」(ADR #36)—— 判定期已把各口时间戳前缀
    /// 快照过一次,认领期照计划批量弹出即可,不必再逐轮加锁。
    pub(super) batch: Option<BatchPlan>,
}

/// `batch` 策略的认领计划:每个**正向口**本次取多少个包,以及本批末尾的对齐时间戳。
///
/// 各口取数**可以不同** —— 某口在某个对齐时间戳上没有包,该轮就不取它。这与 `sync`
/// 单包时的语义一致(`Context::input_count` 本就是按口计数的),而不是「各口各自数够
/// `size` 个」:后者会把 0 号口的第 k 个与 1 号口的第 k 个配成一对,而它们未必是同一帧,
/// 属于**静默的错误配对**。
pub(super) struct BatchPlan {
    /// (端口号, 取包数)
    pub(super) take: Vec<(usize, usize)>,
    /// 本批最后一轮对齐到的时间戳:用作 `input_ts`,并据此推进各口 bound。
    pub(super) last_ts: Timestamp,
}

// ---------------------------------------------------------------- 状态机

/// 与 `LMFlowGraphState` 一致。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Created = 0,
    Initialized = 1,
    Running = 2,
    Draining = 3,
    Terminated = 4,
}

/// Graphviz DOT 输出的详细程度。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DotView {
    /// 仅拓扑、执行器与静态容量。
    Topology,
    /// 节点状态与核心吞吐/延迟统计,隐藏逐端口诊断和 Poller 细节。
    Compact,
    /// 完整运行诊断,包括端口队列、背压、Poller 与诊断图例。
    Diagnostics,
}

// ---------------------------------------------------------------- 边

// Serialize an input's committed sends and closure without holding a Mutex
// while invoking host callbacks. Reentrant sends fail rather than self-deadlock;
// reentrant close is completed by the active sender after dispatch finishes.
#[derive(Default)]
pub(super) struct IngressState {
    owner: Option<std::thread::ThreadId>,
    closing: bool,
}

pub(super) struct IngressGuard<'a>(Option<&'a Edge>);
impl IngressGuard<'_> {
    /// Atomically hand off ownership or retain it to commit a pending close.
    /// A deferred closer must never arrive between the last closing check and
    /// releasing the sender, otherwise nobody would finish that close.
    pub(super) fn release_unless_closing(&mut self) -> bool {
        let edge = self.0.expect("ingress guard already released");
        let mut state = edge.ingress.lock().expect("ingress lock poisoned");
        if state.closing {
            return true;
        }
        state.owner = None;
        self.0 = None;
        drop(state);
        edge.ingress_changed.notify_all();
        false
    }
}
impl Drop for IngressGuard<'_> {
    fn drop(&mut self) {
        if let Some(edge) = self.0 {
            edge.ingress.lock().expect("ingress lock poisoned").owner = None;
            edge.ingress_changed.notify_all();
        }
    }
}

pub struct Edge {
    pub name: String,
    pub producer: Option<NodeId>,
    /// (消费者节点, 它的第几个输入口)
    pub consumers: Vec<(NodeId, usize)>,
    pub is_graph_input: bool,
    pub is_graph_output: bool,
    pub(super) closed: AtomicBool,
    pub(super) dropped: AtomicU64,
    pub(super) watermark_backpressure: BackpressureStats,
    /// 该边上最近一次投递的时间戳。**必须独立记录**,不能拿「队列里还剩的包」当参照 ——
    /// 队列一排空参照就消失了,回退的时间戳就能混进来。
    pub(super) last_sent: Mutex<Timestamp>,
    ingress: Mutex<IngressState>,
    ingress_changed: Condvar,
    /// Host output subscriptions, terminal delivery, timestamp bounds, and
    /// subscriber backpressure are one module-owned contract.
    pub(super) subscription: OutputSubscription,
}

impl Edge {
    pub(super) fn new(name: String) -> Self {
        Self {
            name,
            producer: None,
            consumers: Vec::new(),
            is_graph_input: false,
            is_graph_output: false,
            closed: AtomicBool::new(false),
            dropped: AtomicU64::new(0),
            watermark_backpressure: BackpressureStats::default(),
            last_sent: Mutex::new(Timestamp::unset()),
            ingress: Mutex::new(IngressState::default()),
            ingress_changed: Condvar::new(),
            subscription: OutputSubscription::new(),
        }
    }
    pub(super) fn is_ingress_owner(&self) -> bool {
        self.ingress.lock().expect("ingress lock poisoned").owner
            == Some(std::thread::current().id())
    }

    pub(super) fn enter_ingress(&self, blocking: bool) -> Result<IngressGuard<'_>> {
        let current = std::thread::current().id();
        let mut state = self.ingress.lock().expect("ingress lock poisoned");
        loop {
            if state.closing {
                return Err(Error::Closed);
            }
            if state.owner == Some(current) {
                return Err(Error::State(
                    "cannot send to the same input from its dispatch callback".into(),
                ));
            }
            if state.owner.is_none() {
                state.owner = Some(current);
                return Ok(IngressGuard(Some(self)));
            }
            if !blocking {
                return Err(Error::WouldBlock);
            }
            state = self
                .ingress_changed
                .wait(state)
                .expect("ingress lock poisoned");
        }
    }

    pub(super) fn enter_ingress_close(
        &self,
        defer_if_busy: bool,
        on_defer: impl FnOnce(),
    ) -> Option<IngressGuard<'_>> {
        let current = std::thread::current().id();
        let mut state = self.ingress.lock().expect("ingress lock poisoned");
        state.closing = true;
        self.ingress_changed.notify_all();
        if state.owner == Some(current) {
            return None;
        }
        if defer_if_busy && state.owner.is_some() {
            // Record the close while still holding ingress. If the sender wins
            // the race it will observe no owner and commit directly; otherwise
            // its release path is guaranteed to find this durable record.
            on_defer();
            return None;
        }
        while state.owner.is_some() {
            state = self
                .ingress_changed
                .wait(state)
                .expect("ingress lock poisoned");
        }
        state.owner = Some(current);
        Some(IngressGuard(Some(self)))
    }

    pub(super) fn reset_ingress(&self) {
        *self.ingress.lock().expect("ingress lock poisoned") = IngressState::default();
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
    /// 纯诊断计数器(经 `lmflow_graph_dropped_count` 读回),不承载任何 happens-before
    /// → `Relaxed`。注意上面的 `closed` 是**真同步**(参与终止判定),必须留 SeqCst。
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------- 节点

/// 节点调度状态。支持 `max_in_flight` 个并行 in-flight 调用。
///
/// 并行模型(docs/design.md §7.11):
///  * 认领(try_claim)在锁下**原子地**取一个 context 槽、按对齐时间戳弹入本次输入、
///    分配一个递增序号 `seq`。序号即消费时间戳的顺序(因为总取最小就绪时间戳)。
///  * 调用完成后按 `seq` **重排刷新**:只有轮到 `next_flush_seq` 时才把输出投递下游,
///    从而即使后面的时间戳先算完,下游看到的时间戳依然单调。
///  * `in_flight` = 已认领但尚未刷新的数量 = 占用中的槽数;它归零节点才可关闭。
///
/// `max_in_flight == 1` 是自然特例:只有一个槽,序号恒连续,重排是恒等操作 ——
/// 行为与串行路径一致。
#[derive(Debug)]
pub(super) struct NodeSched {
    /// Instance domain: Initialize completed successfully and Shutdown has not run.
    pub(super) opened: bool,
    /// Initialize was attempted. A failing callback still owes Shutdown.
    pub(super) initialize_attempted: bool,
    /// Run domain: BeginRun completed and EndRun has not started.
    pub(super) run_active: bool,
    /// 已「认领关流」—— 在锁下置位,保证并发时只有一个线程会调算子的 EndRun。
    /// 必须与 `closed` 分开:`closed` 表示 EndRun 已跑完,终止判定看它。
    pub(super) close_started: bool,
    /// Final instance teardown has been attempted.
    pub(super) shutdown: bool,
    pub(super) closed: bool,
    /// 已认领但尚未刷新的调用数(= 占用中的槽数)。归零方可关闭。
    pub(super) in_flight: usize,
    /// 可用的 context 槽序号(初始 0..max_in_flight)。
    pub(super) free_slots: Vec<usize>,
    /// 已认领、等待某个 worker 来执行的调用:(slot, seq)。
    pub(super) ready: VecDeque<(usize, u64)>,
    /// 取时间戳时分配的下一个序号。
    pub(super) next_seq: u64,
    /// 下一个可刷新的序号(保证下游时间戳单调)。
    pub(super) next_flush_seq: u64,
    /// 完成但等待按序刷新的调用:seq -> (slot, 是否成功, 是否协作式流式续跑)。
    pub(super) pending_flush: BTreeMap<u64, (usize, bool, bool)>,
    /// 当前按序轮到、但因下游内部输入队列已满而暂缓刷新的槽。
    pub(super) blocked_flush: Option<BlockedFlush>,
    /// 是否已有线程在做刷新 —— 保证刷新按序、串行(否则并发刷新会打乱下游顺序)。
    pub(super) flushing: bool,
    /// The input port and capacity epoch captured by the most recent `Full`
    /// observation. `park_blocked_flush` consumes it to close the check-to-park
    /// race for rollback releases without waking the failing producer itself.
    pub(super) blocked_input_generation: Option<(NodeId, usize, u64)>,
    /// Source 本次调用刷新完成后，如何延迟唤醒。
    pub(super) source_reschedule: Option<SourceReschedule>,
    /// 协作式流式续跑(`continue_streaming`):已刷完本步输出、等待重新认领执行下一步的槽。
    /// 槽保持占用(`in_flight == 1`),不归还 `free_slots`,以确保 `max_in_flight == 1` 串行与不提前关流。
    pub(super) continuing: Option<usize>,
    /// `batch` 策略 `max_wait_ms > 0` 时,当前已挂起的超时部分批唤醒状态。
    pub(super) batch_wait: Option<BatchWait>,
    /// Zero-downtime runtime control plane state for this node.
    pub(super) options: crate::options_control::NodeOptionsState,
    /// Per-stage runtime control plane state when this node is a `type: block`.
    pub(super) block_stage_options: Vec<crate::options_control::NodeOptionsState>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BatchWait {
    pub(super) deadline: Instant,
    pub(super) generation: u64,
    pub(super) expired: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum SourceWaitReason {
    None = 0,
    Rate = 1,
    Yield = 2,
    RateAndYield = 3,
}

impl SourceWaitReason {
    fn from_raw(raw: usize) -> Self {
        match raw {
            1 => Self::Rate,
            2 => Self::Yield,
            3 => Self::RateAndYield,
            _ => Self::None,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Rate => "rate",
            Self::Yield => "source_yield",
            Self::RateAndYield => "rate + source_yield",
            Self::None => "scheduled wake",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SourceReschedule {
    pub(super) delay: std::time::Duration,
    pub(super) reason: SourceWaitReason,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SourceWaitSnapshot {
    pub(super) reason_label: &'static str,
    pub(super) remaining_us: u64,
    pub(super) yield_count: u64,
}

/// Source-node pacing, cooperative yield, and wake-generation state.
pub(super) struct SourcePacer {
    /// 源节点定速:相邻两次 `process` 的最小间隔。`None` = 不限速(见 `NodeConfig::rate`)。
    min_period: Option<std::time::Duration>,
    /// 上次 `process` 的开始时刻,配合 `min_period` 节流。仅源节点用到 ——
    /// 源本就串行自续产(一个包跑完才排下一个),故一把 Mutex 足够、无竞争压力。
    last_fire: Mutex<Option<Instant>>,
    /// 源节点(0 输入口)自报「已产完」。置位后 readiness 不再放行、节点可关流终止。
    done: AtomicBool,
    /// Source 正在协作式等待下一次唤醒；等待期间不可再次认领。
    waiting: AtomicBool,
    /// 当前 Source 等待原因(`SourceWaitReason` 编码)。
    wait_reason: AtomicUsize,
    /// 当前计划唤醒时刻(相对 graph epoch 的微秒 + 1)；0=尚未排入延迟队列。
    wake_deadline_us: AtomicI64,
    /// 内核主动调用 source_yield 的累计次数。
    yield_count: AtomicU64,
    /// Source 唤醒代次。reset/取消后旧延迟任务会因代次不匹配而失效。
    wake_generation: AtomicU64,
}

impl SourcePacer {
    pub(super) fn new(min_period: Option<std::time::Duration>) -> Self {
        Self {
            min_period,
            last_fire: Mutex::new(None),
            done: AtomicBool::new(false),
            waiting: AtomicBool::new(false),
            wait_reason: AtomicUsize::new(SourceWaitReason::None as usize),
            wake_deadline_us: AtomicI64::new(0),
            yield_count: AtomicU64::new(0),
            wake_generation: AtomicU64::new(0),
        }
    }

    pub(super) fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    pub(super) fn is_waiting(&self) -> bool {
        self.waiting.load(Ordering::SeqCst)
    }

    pub(super) fn can_run(&self) -> bool {
        !self.is_done() && !self.is_waiting()
    }

    pub(super) fn record_fire(&self) {
        if self.min_period.is_some() {
            *self.last_fire.lock().expect("last_fire lock poisoned") = Some(Instant::now());
        }
    }

    pub(super) fn clear_wait(&self) {
        self.waiting.store(false, Ordering::SeqCst);
        self.wait_reason
            .store(SourceWaitReason::None as usize, Ordering::Relaxed);
        self.wake_deadline_us.store(0, Ordering::Relaxed);
    }

    pub(super) fn mark_done(&self) {
        self.done.store(true, Ordering::SeqCst);
        self.clear_wait();
    }

    pub(super) fn plan_reschedule(
        &self,
        source_yield: Option<std::time::Duration>,
    ) -> Option<SourceReschedule> {
        let rate_delay = self.min_period.and_then(|period| {
            let last = self.last_fire.lock().expect("last_fire lock poisoned");
            last.and_then(|started| period.checked_sub(started.elapsed()))
        });
        let reschedule = match (source_yield, rate_delay) {
            (Some(yield_delay), Some(rate_delay)) => Some(SourceReschedule {
                delay: yield_delay.max(rate_delay),
                reason: SourceWaitReason::RateAndYield,
            }),
            (Some(delay), None) => Some(SourceReschedule {
                delay,
                reason: SourceWaitReason::Yield,
            }),
            (None, Some(delay)) => Some(SourceReschedule {
                delay,
                reason: SourceWaitReason::Rate,
            }),
            (None, None) => None,
        };
        if let Some(reschedule) = reschedule {
            self.waiting.store(true, Ordering::SeqCst);
            self.wait_reason
                .store(reschedule.reason as usize, Ordering::Relaxed);
        }
        reschedule
    }

    pub(super) fn record_yield(&self) {
        self.yield_count.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn arm_wake(&self, epoch_us: i64, delay: std::time::Duration) -> u64 {
        let generation = self.wake_generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.wake_deadline_us.store(
            epoch_us
                .saturating_add(delay.as_micros().min(i64::MAX as u128) as i64)
                .saturating_add(1),
            Ordering::Relaxed,
        );
        generation
    }

    pub(super) fn try_wake(&self, generation: u64) -> bool {
        if self.wake_generation.load(Ordering::SeqCst) != generation {
            return false;
        }
        self.clear_wait();
        true
    }

    pub(super) fn cancel(&self) {
        self.clear_wait();
        self.wake_generation.fetch_add(1, Ordering::SeqCst);
    }

    pub(super) fn reset(&self) {
        self.done.store(false, Ordering::SeqCst);
        self.clear_wait();
        self.yield_count.store(0, Ordering::Relaxed);
        self.wake_generation.fetch_add(1, Ordering::SeqCst);
        *self.last_fire.lock().expect("last_fire lock poisoned") = None;
    }

    pub(super) fn wait_snapshot(&self, now_us: i64) -> SourceWaitSnapshot {
        let reason = SourceWaitReason::from_raw(self.wait_reason.load(Ordering::Relaxed));
        let deadline = self.wake_deadline_us.load(Ordering::Relaxed);
        let remaining_us = if deadline == 0 {
            0
        } else {
            deadline.saturating_sub(now_us).max(0) as u64
        };
        SourceWaitSnapshot {
            reason_label: reason.label(),
            remaining_us,
            yield_count: self.yield_count.load(Ordering::Relaxed),
        }
    }
}

pub(super) enum ReserveOutcome {
    Reserved,
    Full {
        queued: usize,
        reserved: usize,
        generation: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InputDropCause {
    FixedSize,
    FeedbackRegister,
    FeedbackRegisterClosed,
    StickyOverwrite,
    StickyRetired,
}

/// Single consumer input port: queue, byte/reservation accounting, backpressure stats,
/// closure latch, and timestamp bound kept together for locality and invariant safety.
pub(super) struct InputPort {
    pub(super) edge: EdgeId,
    /// 正向输入口的无损包数容量。`None` = 不限。
    pub(super) capacity: Option<usize>,
    /// 是否为 back-edge(反馈寄存器):true 的口不参与就绪 / 终止 / 对齐,
    /// 入队走 cap-1 drop-old(只留最新反馈)。
    pub(super) is_back_edge: bool,
    /// 是否为 sticky latest-value 输入口:容量固定为 1、覆盖更新不计丢包、
    /// 消费时零拷贝只读克隆(不弹出),不参与触发/对齐/终止(可选 `sticky_require_initial`)。
    pub(super) is_sticky: bool,
    /// 仅 sticky 口有效:为 true 时要求至少收到 1 包之后才允许驱动口触发。
    pub(super) sticky_require_initial: bool,
    /// 仅 sticky 口有效:消费者永久关闭后置位,防止上游延迟到达的包回填已关闭消费者的槽位。
    /// 与 `closed`(表示上游边关闭)分离,以便上游关闭后仍保留最后一个缓存值供驱动流读取。
    pub(super) sticky_retired: AtomicBool,
    pub(super) queue: Mutex<VecDeque<Packet>>,
    /// 已由上游刷新预留、尚未真正入队的槽数。与 queue len 合计做并发容量判定。
    pub(super) reserved: AtomicUsize,
    /// Monotonic notification epoch for capacity released by a failed reservation.
    /// Producers capture it before observing `Full`, so a rollback cannot slip
    /// between that observation and publication of the blocked marker.
    pub(super) capacity_generation: AtomicU64,
    /// 当前输入队列内 payload 的浅字节数。
    pub(super) bytes: AtomicU64,
    /// 本输入口的背压与高水位统计。
    pub(super) stats: InputQueueStats,
    pub(super) closed: AtomicBool,
    /// 本输入口的**时间戳边界**:保证「不会再有时间戳 < bound 的包到来」。
    pub(super) bound: Mutex<Timestamp>,
}

impl InputPort {
    pub(super) fn new(
        edge: EdgeId,
        capacity: Option<usize>,
        is_back_edge: bool,
        is_sticky: bool,
        sticky_require_initial: bool,
    ) -> Self {
        Self {
            edge,
            capacity,
            is_back_edge,
            is_sticky,
            sticky_require_initial,
            sticky_retired: AtomicBool::new(false),
            queue: Mutex::new(VecDeque::new()),
            reserved: AtomicUsize::new(0),
            capacity_generation: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            stats: InputQueueStats::default(),
            closed: AtomicBool::new(false),
            bound: Mutex::new(Timestamp::pre_stream()),
        }
    }

    pub(super) fn queue_len(&self) -> usize {
        self.queue.lock().expect("queue lock poisoned").len()
    }

    pub(super) fn queued_bytes(&self, ordering: Ordering) -> u64 {
        self.bytes.load(ordering)
    }

    pub(super) fn reserved(&self) -> usize {
        self.reserved.load(Ordering::SeqCst)
    }

    pub(super) fn capacity_generation(&self) -> u64 {
        self.capacity_generation.load(Ordering::Acquire)
    }

    pub(super) fn is_closed(&self, ordering: Ordering) -> bool {
        self.closed.load(ordering)
    }

    pub(super) fn mark_closed(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.advance_bound(Timestamp::done());
    }

    /// Snapshot the front packet timestamp or, when the queue is empty, the matching
    /// input bound under one lock order (`queue -> bound`). Sync alignment must not
    /// pair an older empty-queue check with a newer bound from a concurrent enqueue/close.
    pub(super) fn front_ts_or_bound(&self) -> std::result::Result<Timestamp, Timestamp> {
        let q = self.queue.lock().expect("queue lock poisoned");
        if let Some(front) = q.front() {
            Ok(front.timestamp())
        } else {
            Err(*self.bound.lock().expect("bound lock poisoned"))
        }
    }

    pub(super) fn advance_bound(&self, to: Timestamp) {
        let mut b = self.bound.lock().expect("bound lock poisoned");
        if to > *b {
            *b = to;
        }
    }

    pub(super) fn front_ts(&self) -> Option<Timestamp> {
        self.queue
            .lock()
            .expect("queue lock poisoned")
            .front()
            .map(|p| p.timestamp())
    }

    /// Snapshot the stable queue prefix and its matching bound under one lock order.
    /// Batch alignment must not combine an older prefix with a newer bound: doing so
    /// can omit a packet at the alignment timestamp and advance past it.
    pub(super) fn batch_snapshot(&self, max: usize) -> (Vec<Timestamp>, Timestamp) {
        let q = self.queue.lock().expect("queue lock poisoned");
        let prefix = q.iter().take(max).map(|pk| pk.timestamp()).collect();
        let bound = *self.bound.lock().expect("bound lock poisoned");
        (prefix, bound)
    }

    fn record_dequeued(&self, packet: &Packet, shared: &GraphShared, stats: Option<&NodeStats>) {
        let bytes = packet.byte_size();
        self.bytes.fetch_sub(bytes, Ordering::SeqCst);
        shared.on_dequeue(bytes);
        if let Some(stats) = stats {
            stats.packets_in.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Clone the cached front packet without removing it (zero-copy `Arc` clone for sticky inputs).
    pub(super) fn peek_front(&self) -> Option<Packet> {
        self.queue
            .lock()
            .expect("queue lock poisoned")
            .front()
            .cloned()
    }

    /// Pop the front packet (for back-edge registers) and return `(packet, remaining_len)`
    /// under a single queue lock acquisition (ADR #36).
    pub(super) fn pop_front(
        &self,
        shared: &GraphShared,
        stats: Option<&NodeStats>,
    ) -> (Option<Packet>, usize) {
        let (popped, remaining) = {
            let mut q = self.queue.lock().expect("queue lock poisoned");
            let p = q.pop_front();
            (p, q.len())
        };
        if let Some(ref p) = popped {
            self.record_dequeued(p, shared, stats);
        }
        (popped, remaining)
    }

    /// Pop the front packet only if its timestamp equals `ts`, returning `(packet, remaining_len)`
    /// under a single queue lock acquisition (ADR #36).
    pub(super) fn pop_if_timestamp(
        &self,
        ts: Timestamp,
        shared: &GraphShared,
        stats: Option<&NodeStats>,
    ) -> (Option<Packet>, usize) {
        let (popped, remaining) = {
            let mut q = self.queue.lock().expect("queue lock poisoned");
            let hit = q.front().map(|p| p.timestamp()) == Some(ts);
            let p = if hit { q.pop_front() } else { None };
            (p, q.len())
        };
        if let Some(ref p) = popped {
            self.record_dequeued(p, shared, stats);
        }
        (popped, remaining)
    }

    /// Pop up to `count` packets into `out` under a single queue lock acquisition, returning
    /// the remaining queue length.
    pub(super) fn pop_batch(
        &self,
        count: usize,
        shared: &GraphShared,
        stats: Option<&NodeStats>,
        out: &mut Vec<Packet>,
    ) -> usize {
        let mut q = self.queue.lock().expect("queue lock poisoned");
        for _ in 0..count {
            let Some(p) = q.pop_front() else { break };
            self.record_dequeued(&p, shared, stats);
            out.push(p);
        }
        q.len()
    }

    /// Enqueue `packets` (evicting oldest if `lossy_cap` is `Some`). Returns `None` when
    /// cancellation/error is already set under the queue lock; otherwise returns
    /// `Some((depth, dropped, evicted, cause))` so the caller can account for the drop and
    /// release `evicted` after every outer lock has been released (R1).
    pub(super) fn enqueue(
        &self,
        packets: &[Packet],
        lossy_cap: Option<usize>,
        shared: &GraphShared,
        node_stats: Option<&NodeStats>,
    ) -> Option<(usize, u64, Vec<Packet>, InputDropCause)> {
        self.enqueue_impl(packets.len(), lossy_cap, shared, node_stats, |push| {
            for pkt in packets {
                push(pkt.clone());
            }
        })
    }

    /// Move `packets` directly into this input queue when this consumer is the last
    /// recipient on the edge. Rejected/cancelled calls leave `packets` untouched so no
    /// payload destructor runs while `queue` or consumer `sched` is held (R1).
    pub(super) fn enqueue_owned(
        &self,
        packets: &mut PacketBatch<'_>,
        lossy_cap: Option<usize>,
        shared: &GraphShared,
        node_stats: Option<&NodeStats>,
    ) -> Option<(usize, u64, Vec<Packet>, InputDropCause)> {
        self.enqueue_impl(packets.len(), lossy_cap, shared, node_stats, |push| {
            packets.drain_into(push);
        })
    }

    fn enqueue_impl(
        &self,
        count: usize,
        lossy_cap: Option<usize>,
        shared: &GraphShared,
        node_stats: Option<&NodeStats>,
        push_all: impl FnOnce(&mut dyn FnMut(Packet)),
    ) -> Option<(usize, u64, Vec<Packet>, InputDropCause)> {
        let mut dropped = 0u64;
        let mut evicted = Vec::new();
        let mut q = self.queue.lock().expect("queue lock poisoned");
        // An accepted send or producer flush may still be dispatching when
        // cancellation/error closes a consumer. Check under the queue lock
        // so it cannot refill an input after forced-close cleanup drains it.
        if shared.is_cancelled() || shared.has_error() {
            return None;
        }
        // Feedback registers are retired as soon as their consumer permanently
        // closes, even while a producer remains active. Reject late sends under
        // the same queue lock so they cannot refill the retired register.
        if self.is_back_edge && self.closed.load(Ordering::SeqCst) {
            return Some((
                q.len(),
                count as u64,
                evicted,
                InputDropCause::FeedbackRegisterClosed,
            ));
        }
        // Sticky inputs are also retired when their consumer closes while an
        // upstream sticky branch is still active. Updating or retiring a sticky
        // cache is normal overwrite/cleanup semantics, never packet loss (dropped = 0).
        if self.is_sticky && self.sticky_retired.load(Ordering::SeqCst) {
            return Some((q.len(), 0, evicted, InputDropCause::StickyRetired));
        }
        let cause = if self.is_back_edge {
            InputDropCause::FeedbackRegister
        } else if self.is_sticky {
            InputDropCause::StickyOverwrite
        } else {
            InputDropCause::FixedSize
        };
        push_all(&mut |pkt| {
            // fixed_size / feedback / sticky: 满则覆盖/淘汰最旧的，不阻塞上游。
            if let Some(cap) = lossy_cap {
                while q.len() >= cap {
                    if let Some(old) = q.pop_front() {
                        self.bytes.fetch_sub(old.byte_size(), Ordering::SeqCst);
                        shared.on_dequeue(old.byte_size());
                        evicted.push(old);
                        if !self.is_sticky {
                            dropped += 1;
                        }
                    } else {
                        break;
                    }
                }
            }
            shared.on_enqueue(pkt.byte_size());
            self.bytes.fetch_add(pkt.byte_size(), Ordering::SeqCst);
            q.push_back(pkt);
        });
        let depth = q.len();
        let queued_bytes = self.bytes.load(Ordering::SeqCst);
        self.stats.peak_packets.fetch_max(depth, Ordering::Relaxed);
        self.stats
            .peak_bytes
            .fetch_max(queued_bytes, Ordering::Relaxed);
        if let Some(stats) = node_stats {
            stats.peak_queue_depth.fetch_max(depth, Ordering::Relaxed);
        }
        Some((depth, dropped, evicted, cause))
    }

    /// Permanently retire a feedback register, returning queued packets for the
    /// caller to account for and drop after releasing all graph locks.
    pub(super) fn retire_feedback(&self, shared: &GraphShared) -> (u64, Vec<Packet>) {
        let (dropped, discarded) = {
            let mut queue = self.queue.lock().expect("queue lock poisoned");
            self.closed.store(true, Ordering::SeqCst);
            self.advance_bound(Timestamp::done());
            let discarded: Vec<Packet> = std::mem::take(&mut *queue).into_iter().collect();
            self.bytes.store(0, Ordering::SeqCst);
            for packet in &discarded {
                shared.on_dequeue(packet.byte_size());
            }
            (discarded.len() as u64, discarded)
        };
        (dropped, discarded)
    }

    /// Permanently retire a sticky input cache when its consumer closes, returning
    /// the cached packet (if any) to drop outside all graph locks (R1) with zero drop count.
    pub(super) fn retire_sticky(&self, shared: &GraphShared) -> Vec<Packet> {
        let mut queue = self.queue.lock().expect("queue lock poisoned");
        self.sticky_retired.store(true, Ordering::SeqCst);
        let discarded: Vec<Packet> = std::mem::take(&mut *queue).into_iter().collect();
        self.bytes.store(0, Ordering::SeqCst);
        for packet in &discarded {
            shared.on_dequeue(packet.byte_size());
        }
        discarded
    }

    /// Atomically check capacity + reserve `incoming` slots under the queue lock.
    pub(super) fn try_reserve(&self, capacity: usize, incoming: usize) -> ReserveOutcome {
        // Read the notification epoch before checking capacity. A rollback publishes
        // its epoch only after subtracting the reservation; seeing the new epoch
        // therefore guarantees the freed slots are visible to the capacity check.
        let generation = self.capacity_generation.load(Ordering::Acquire);
        // queue len 与 reservation 必须在同一把 queue 锁下观察/更新。
        // 否则可能读到旧 len，恰逢另一刷新已入队并释放 reservation，
        // 两个刷新都以为有空位而共同越过容量。
        let queue = self.queue.lock().expect("queue lock poisoned");
        let queued = queue.len();
        let reserved = self.reserved.load(Ordering::SeqCst);
        if queued + reserved + incoming > capacity {
            return ReserveOutcome::Full {
                queued,
                reserved,
                generation,
            };
        }
        self.reserved.fetch_add(incoming, Ordering::SeqCst);
        ReserveOutcome::Reserved
    }

    pub(super) fn release_reservation(&self, packets: usize) {
        self.reserved.fetch_sub(packets, Ordering::SeqCst);
    }

    /// Release slots that will never be enqueued and notify producers that
    /// observed this port as full before the release became visible.
    pub(super) fn release_reservation_after_rollback(&self, packets: usize) {
        self.reserved.fetch_sub(packets, Ordering::SeqCst);
        if packets != 0 {
            self.capacity_generation.fetch_add(1, Ordering::Release);
        }
    }

    /// Drain all queued packets and drop them outside the queue lock (R1).
    pub(super) fn drain_all(&self, shared: &GraphShared) {
        let discarded = {
            let mut queue = self.queue.lock().expect("queue lock poisoned");
            let discarded = std::mem::take(&mut *queue);
            self.bytes.store(0, Ordering::SeqCst);
            for packet in &discarded {
                shared.on_dequeue(packet.byte_size());
            }
            discarded
        };
        // Payload destructors may call host code; never run them under a queue lock.
        drop(discarded);
    }

    pub(super) fn reset(&self, shared: &GraphShared) {
        self.drain_all(shared);
        self.reserved.store(0, Ordering::SeqCst);
        self.capacity_generation.store(0, Ordering::SeqCst);
        self.stats.reset();
        self.closed.store(false, Ordering::SeqCst);
        self.sticky_retired.store(false, Ordering::SeqCst);
        // input_bounds 必须回 pre_stream()(不是上一轮 close 推到的 done())——
        // 否则 readiness/对齐会认为每个空口「已到流尾」,语义崩坏。
        *self.bound.lock().expect("bound lock poisoned") = Timestamp::pre_stream();
    }
}
impl NodeSched {
    pub(super) fn new(
        max_in_flight: usize,
        options: crate::options_control::NodeOptionsState,
        block_stage_options: Vec<crate::options_control::NodeOptionsState>,
    ) -> Self {
        Self {
            opened: false,
            initialize_attempted: false,
            run_active: false,
            close_started: false,
            shutdown: false,
            closed: false,
            in_flight: 0,
            free_slots: (0..max_in_flight).collect(),
            ready: VecDeque::new(),
            next_seq: 0,
            next_flush_seq: 0,
            pending_flush: BTreeMap::new(),
            blocked_flush: None,
            flushing: false,
            blocked_input_generation: None,
            source_reschedule: None,
            continuing: None,
            batch_wait: None,
            options,
            block_stage_options,
        }
    }
}

/// 节点级运行统计。**全原子、无锁** —— 每包每节点都要更新,放 `Mutex` 里就是在热路径上
/// 加锁(改造前每包要拿 4 次锁:计时进/出 + 耗时 + processed)。
///
/// 计数器用 `Relaxed`:它们不参与任何 happens-before 推理,只被读侧当快照看。
/// `max_in_flight > 1` 时同一节点会被多个工作线程并发更新,故必须是多写者安全的。
#[derive(Debug)]
pub(super) struct NodeStats {
    pub(super) processed: AtomicU64,
    pub(super) errors: AtomicU64,
    pub(super) total_us: AtomicI64,
    pub(super) max_us: AtomicI64,
    pub(super) latency_buckets: [AtomicU64; LATENCY_BUCKETS],
    pub(super) cow_copies: AtomicU64,
    pub(super) cow_bytes: AtomicU64,
    /// 本节点从输入口取走的包数(在 `try_claim` 弹包处累加)
    pub(super) packets_in: AtomicU64,
    /// 本节点产出并派发下游的包数(在 `flush_staging` 派发处累加)
    pub(super) packets_out: AtomicU64,
    /// 下游入队时观察到的**队列深度峰值**(高水位)—— 定位积压点
    pub(super) peak_queue_depth: AtomicUsize,
    /// 正在执行算子回调的并发数(> 0 即「在跑」)
    pub(super) in_flight: AtomicUsize,
    /// 最近一次 `in_flight` 0→1 跃变的时刻(相对 [`GraphInner::epoch`] 的微秒)。
    /// **归零时不清零** —— 读侧一律先看 `in_flight > 0` 再用它,从而避开
    /// 「清零」与「新一次开始」互相覆盖的竞争(那会让诊断值瞬时错乱)。
    pub(super) started_us: AtomicI64,
    pub(super) options_updates_applied: AtomicU64,
    pub(super) options_updates_rejected: AtomicU64,
}

impl Default for NodeStats {
    fn default() -> Self {
        Self {
            processed: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            total_us: AtomicI64::new(0),
            max_us: AtomicI64::new(0),
            latency_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            cow_copies: AtomicU64::new(0),
            cow_bytes: AtomicU64::new(0),
            packets_in: AtomicU64::new(0),
            packets_out: AtomicU64::new(0),
            peak_queue_depth: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            started_us: AtomicI64::new(0),
            options_updates_applied: AtomicU64::new(0),
            options_updates_rejected: AtomicU64::new(0),
        }
    }
}

impl NodeStats {
    pub(super) fn record_latency(&self, us: u64) {
        self.latency_buckets[latency_bucket(us)].fetch_add(1, Ordering::Relaxed);
    }

    /// 全字段清零,供图 reset 重跑用。仅在图静止时调用(无并发),但字段是内嵌原子,
    /// 故用 `&self` 逐个 store 即可(不需要 `&mut`)。
    pub(super) fn reset(&self) {
        self.processed.store(0, Ordering::Relaxed);
        self.errors.store(0, Ordering::Relaxed);
        self.total_us.store(0, Ordering::Relaxed);
        self.max_us.store(0, Ordering::Relaxed);
        for bucket in &self.latency_buckets {
            bucket.store(0, Ordering::Relaxed);
        }
        self.cow_copies.store(0, Ordering::Relaxed);
        self.cow_bytes.store(0, Ordering::Relaxed);
        self.packets_in.store(0, Ordering::Relaxed);
        self.packets_out.store(0, Ordering::Relaxed);
        self.peak_queue_depth.store(0, Ordering::Relaxed);
        self.in_flight.store(0, Ordering::Relaxed);
        self.started_us.store(0, Ordering::Relaxed);
        self.options_updates_applied.store(0, Ordering::Relaxed);
        self.options_updates_rejected.store(0, Ordering::Relaxed);
    }
}

/// 算子失败时本节点怎么办(见 `NodeConfig::on_error`)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnError {
    /// 记录首个错误、终止全图(默认,历史行为)。
    Abort,
    /// 丢掉出错的那一个包、**推进下游时间戳边界**、计数并打 WARN,然后继续跑。
    ///
    /// 为什么必须推进边界:不推进的话下游会永远等这一刻的数据 ——
    /// 那等于把「一帧出错」升级成「整图卡死」,比 abort 还糟。
    Skip,
}

impl OnError {
    pub(super) fn from_config(s: &str) -> Self {
        // 未知值已在 config 校验期拒掉,这里只认已知的两个。
        if s == "skip" {
            OnError::Skip
        } else {
            OnError::Abort
        }
    }
}

pub(super) struct Node {
    pub(super) name: String,
    pub(super) kernel_name: String,
    pub(super) outputs: Vec<EdgeId>,
    pub(super) in_ports: Arc<PortTable>,
    pub(super) out_ports: Arc<PortTable>,
    /// 本节点所属执行器在 `GraphInner::executors` 中的下标。
    pub(super) executor: usize,
    pub(super) policy: InputPolicy,
    pub(super) input_types: Vec<u64>,
    pub(super) output_types: Vec<u64>,
    pub(super) kernel: KernelInstance,
    /// 每次并行 in-flight 调用一个 context 槽(池大小 = max_in_flight)。
    /// 用 UnsafeCell 而非 Mutex:算子回调期间引擎必须交出一个 `*mut Context` 给 C 侧,
    /// 若同时持有 Mutex guard 的 `&mut`,回调里从裸指针再造 `&mut` 就构成别名 UB。
    /// 独占性由「一个槽同一时刻只被一个调用持有」保证(槽在锁下认领/归还)。
    /// 池在 build 后不再增长,故元素地址稳定 —— 交给 C 侧的 `*mut Context` 在
    /// 调用期间始终有效。
    pub(super) ctxs: Vec<UnsafeCell<Context>>,
    pub(super) max_in_flight: usize,
    pub(super) sched: Mutex<NodeSched>,
    /// 已满足关闭前置条件、等待 pump 推进。只在状态变化时置位,热路径不扫描全图。
    pub(super) close_ready: AtomicBool,
    /// 全原子,无锁 —— 见 [`NodeStats`]
    pub(super) stats: NodeStats,
    /// 每个输入口的队列、容量、背压统计、关流标志与时间戳边界。
    pub(super) input_ports: Vec<InputPort>,
    /// 算子失败时的处理策略(见 [`OnError`])。建图期定下,之后不变。
    pub(super) on_error: OnError,
    /// 源节点的定速、yield 与延迟唤醒状态。
    pub(super) source: SourcePacer,
    /// `batch` `max_wait_ms` 延迟唤醒代次。用于无锁取消过时的延迟唤醒回调。
    pub(super) batch_wake_gen: AtomicU64,
}

// 安全性:Node 内每个 UnsafeCell<Context> 槽只在被「认领」(从 free_slots 取出而未归还)
// 期间被访问,认领与归还都在 sched 锁下进行,故同一槽任一时刻只有一个访问者。
unsafe impl Sync for Node {}

impl Node {
    /// 取某个 context 槽的可变引用。
    ///
    /// # Safety
    /// 调用者必须**独占持有该槽**(通过在锁下从 `free_slots` 取出而尚未归还),
    /// 或处于尚未开始调度的阶段(build/start/close,此时 in_flight==0)。
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn ctx_slot(&self, slot: usize) -> &mut Context {
        &mut *self.ctxs[slot].get()
    }

    pub(super) fn queue_len(&self, port: usize) -> usize {
        self.input_ports[port].queue_len()
    }
    pub(super) fn front_ts_or_bound(
        &self,
        port: usize,
    ) -> std::result::Result<Timestamp, Timestamp> {
        self.input_ports[port].front_ts_or_bound()
    }

    /// 把某口的时间戳边界向前推进(只增不减)。
    pub(super) fn advance_bound(&self, port: usize, to: Timestamp) {
        self.input_ports[port].advance_bound(to);
    }

    pub(super) fn front_ts(&self, port: usize) -> Option<Timestamp> {
        self.input_ports[port].front_ts()
    }

    /// 源节点:没有输入口,由内核自行产出(见 docs/design.md §7.4)。
    pub(super) fn is_source(&self) -> bool {
        self.input_ports.is_empty()
    }

    /// 驱动型(非 back-edge、非 sticky)输入口下标。
    /// **核心不变式**:back-edge 反馈寄存器与 sticky 最新值槽永不触发 readiness,
    /// 也不参与对齐或终止排空判定。
    pub(super) fn driving_ports(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.input_ports.len()).filter(move |&i| {
            let input = &self.input_ports[i];
            !input.is_back_edge && !input.is_sticky
        })
    }

    /// 就绪判定。返回本次的**触发状态**(就绪计划 / 批处理部分就绪等待超时 / 未就绪)。
    ///
    /// `Sync` 采用时间戳对齐:
    ///   * `min_packet` = 各非空驱动口队首时间戳的最小值;
    ///   * `min_bound`  = 各空驱动口边界的最小值(空口若还会来包,最早也不早于其边界);
    ///   * 仅当 `min_bound > min_packet`,才确知「没有任何驱动口还会送来更早的包」,
    ///     于是可以在 `min_packet` 上安全地组一次 Process。
    ///
    /// 这条判据是多输入口正确性的核心:没有它,Zip 之类算子会把不同时刻的数据配到一起。
    pub(super) fn readiness(&self, flush_partial_batch: bool) -> ReadinessOutcome {
        if self.input_ports.is_empty() {
            // 源节点:无输入口。未自报完成即「可产出」;ts 占位(try_claim 用 seq 覆盖成单调时间戳)。
            return if self.source.can_run() {
                ReadinessOutcome::Ready(Ready {
                    ts: Timestamp::unset(),
                    ports: None,
                    batch: None,
                })
            } else {
                ReadinessOutcome::NotReady
            };
        }
        match &self.policy {
            InputPolicy::Immediate => {
                // 不做对齐:任一**驱动**口有数据就跑(back-edge / sticky 口不触发)
                let mut min = Timestamp::done();
                let mut any = false;
                for i in self.driving_ports() {
                    if let Some(ts) = self.front_ts(i) {
                        any = true;
                        min = min.min(ts);
                    }
                }
                if any {
                    ReadinessOutcome::Ready(Ready {
                        ts: min,
                        ports: None,
                        batch: None,
                    })
                } else {
                    ReadinessOutcome::NotReady
                }
            }
            InputPolicy::Sync | InputPolicy::FixedSize { .. } => {
                match self.sync_align(self.driving_ports()) {
                    Some(ts) => ReadinessOutcome::Ready(Ready {
                        ts,
                        ports: None,
                        batch: None,
                    }),
                    None => ReadinessOutcome::NotReady,
                }
            }
            InputPolicy::SyncSet { sets } => {
                // 每组独立对齐;取**最早就绪**的那组,本次只带该组的口。
                let mut best: Option<Ready> = None;
                for set in sets {
                    if let Some(ts) = self.sync_align(set.iter().copied()) {
                        if best.as_ref().is_none_or(|b| ts < b.ts) {
                            best = Some(Ready {
                                ts,
                                ports: Some(set.clone()),
                                batch: None,
                            });
                        }
                    }
                }
                match best {
                    Some(ready) => ReadinessOutcome::Ready(ready),
                    None => ReadinessOutcome::NotReady,
                }
            }
            InputPolicy::Batch { size, .. } => self.batch_readiness(*size, flush_partial_batch),
        }
    }

    /// `batch` 策略的就绪判定:把 `sync` 的对齐**连续跑 `size` 轮**(只偷看、不弹出),
    /// 算出每个驱动口本次该取的包数。
    ///
    /// **为什么不是「各口各自攒够 `size` 个」**:那会把 0 号口的第 k 个与 1 号口的第 k 个
    /// 配成一对,而它们未必是同一帧 —— 图像批与掩码批就此错位,且**不会报任何错**。
    /// 本项目不接受静默的错误行为,故一批 = `size` 个**对齐元组**,对齐规则与 `sync` 完全同源。
    ///
    /// 不足一批时只有所有驱动口都已关闭、或 `flush_partial`(`max_wait_ms` 到期)为 true 才把余量刷出;
    /// 否则返回 `WaitForMore`(供调度器按需挂起延迟唤醒计时器)。
    ///
    /// 锁:每口只拿一次队列锁,并把前 `size` 个时间戳与同一时刻的 bound 一起快照,
    /// 之后纯内存模拟(ADR #36)。前缀在此期间稳定 —— `try_claim` 与 `fixed_size`/反馈/sticky 队列的
    /// destructive dispatch 都全程持 `sched`,后者按 consumer sched → queue 与
    /// readiness+pop 互斥;其余队列只往队尾 push。bound 必须与前缀同锁序快照,否则新 bound
    /// 配旧前缀可能漏掉对齐时间戳上的包。每口游标每轮至多前进 1、共 `size` 轮,
    /// 故快照 `size` 个足够。
    pub(super) fn batch_readiness(&self, size: usize, flush_partial: bool) -> ReadinessOutcome {
        let ports: Vec<usize> = self.driving_ports().collect();
        if ports.is_empty() || size == 0 {
            return ReadinessOutcome::NotReady;
        }

        let snapshots: Vec<(Vec<Timestamp>, Timestamp)> = ports
            .iter()
            .map(|&p| self.input_ports[p].batch_snapshot(size))
            .collect();

        let mut take = vec![0usize; ports.len()];
        let mut first_ts: Option<Timestamp> = None;
        let mut last_ts = Timestamp::unset();
        let mut rounds = 0usize;

        while rounds < size {
            // 一轮对齐,逻辑同 `sync_align`:游标处有包的口贡献 min_packet,
            // 没包的口贡献它的 bound —— bound 不够大就说明还可能来更早的包,不能定这一轮。
            let mut min_packet = Timestamp::done();
            let mut min_bound = Timestamp::done();
            for (pi, _) in ports.iter().enumerate() {
                let (prefix, bound) = &snapshots[pi];
                match prefix.get(take[pi]) {
                    Some(&ts) => min_packet = min_packet.min(ts),
                    None => min_bound = min_bound.min(*bound),
                }
            }
            if min_packet == Timestamp::done() || min_bound <= min_packet {
                break;
            }
            for (pi, _) in ports.iter().enumerate() {
                if snapshots[pi].0.get(take[pi]) == Some(&min_packet) {
                    take[pi] += 1;
                }
            }
            first_ts.get_or_insert(min_packet);
            last_ts = min_packet;
            rounds += 1;
        }

        if rounds == 0 {
            return ReadinessOutcome::NotReady;
        }
        let all_closed = ports
            .iter()
            .all(|&p| self.input_ports[p].is_closed(Ordering::SeqCst));
        if rounds < size && !all_closed && !flush_partial {
            return ReadinessOutcome::WaitForMore; // 还会有数据 → 继续攒或等待 max_wait_ms 到期
        }

        ReadinessOutcome::Ready(Ready {
            ts: first_ts.unwrap_or_else(Timestamp::unset),
            ports: None,
            batch: Some(BatchPlan {
                take: ports.into_iter().zip(take).collect(),
                last_ts,
            }),
        })
    }

    /// 在给定的一组输入口上做 sync 对齐,返回对齐到的时间戳(逻辑同 §7.2 的 min_bound>min_packet)。
    pub(super) fn sync_align(&self, ports: impl Iterator<Item = usize>) -> Option<Timestamp> {
        let mut min_packet = Timestamp::done();
        let mut min_bound = Timestamp::done();
        for i in ports {
            match self.front_ts_or_bound(i) {
                Ok(ts) => min_packet = min_packet.min(ts),
                Err(bound) => min_bound = min_bound.min(bound),
            }
        }
        if min_packet == Timestamp::done() {
            return None; // 没有任何数据
        }
        if min_bound > min_packet {
            Some(min_packet)
        } else {
            None // 某空口还可能送来 <= min_packet 的包,必须再等
        }
    }

    pub(super) fn all_inputs_closed_and_drained(&self) -> bool {
        if self.is_source() {
            // 源节点没有输入口;只有内核自报完成才算「排空」(否则 (0..0).all() 空真会开图即关)。
            return self.source.is_done();
        }
        // 只看驱动口:back-edge 反馈寄存器与 sticky 最新值槽不参与终止判定。
        self.driving_ports()
            .all(|i| self.input_ports[i].is_closed(Ordering::SeqCst) && self.queue_len(i) == 0)
    }
}

pub(super) enum ReadinessOutcome {
    Ready(Ready),
    WaitForMore,
    NotReady,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::PortTable;

    fn ports(names: &[&str]) -> PortTable {
        PortTable::build(
            &names
                .iter()
                .map(|name| (*name).to_string())
                .collect::<Vec<_>>(),
            "test",
        )
        .unwrap()
    }

    #[test]
    fn batch_snapshot_pairs_prefix_with_matching_bound() {
        let port = InputPort::new(0, None, false, false, false);
        port.queue
            .lock()
            .unwrap()
            .push_back(Packet::from_i64(1).at(Timestamp(10)));
        port.advance_bound(Timestamp(11));

        let (prefix, bound) = port.batch_snapshot(2);
        assert_eq!(prefix, vec![Timestamp(10)]);
        assert_eq!(bound, Timestamp(11));
    }

    #[test]
    fn batch_snapshot_takes_queue_before_bound() {
        use std::sync::{mpsc, Arc};
        use std::time::{Duration, Instant};

        let port = Arc::new(InputPort::new(0, None, false, false, false));
        port.queue
            .lock()
            .unwrap()
            .push_back(Packet::from_i64(1).at(Timestamp(10)));
        let bound_guard = port.bound.lock().unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let (snapshot_tx, snapshot_rx) = mpsc::channel();
        let worker_port = Arc::clone(&port);
        let worker = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            snapshot_tx.send(worker_port.batch_snapshot(1)).unwrap();
        });
        started_rx.recv_timeout(Duration::from_secs(1)).unwrap();

        // The worker must hold the queue while waiting for the bound. A reversed
        // lock order would leave the queue available here and deadlock once this
        // test releases the bound only after trying to take the queue.
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut queue_was_held = false;
        while Instant::now() < deadline {
            if port.queue.try_lock().is_err() {
                queue_was_held = true;
                break;
            }
            std::thread::yield_now();
        }
        drop(bound_guard);
        let snapshot = snapshot_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        worker.join().unwrap();

        assert!(
            queue_was_held,
            "batch snapshot must lock queue before bound"
        );
        assert_eq!(snapshot, (vec![Timestamp(10)], Timestamp::pre_stream()));
    }

    #[test]
    fn front_ts_or_bound_pairs_empty_queue_with_matching_bound() {
        let port = InputPort::new(0, None, false, false, false);
        port.advance_bound(Timestamp(11));
        assert_eq!(port.front_ts_or_bound(), Err(Timestamp(11)));

        port.queue
            .lock()
            .unwrap()
            .push_back(Packet::from_i64(1).at(Timestamp(10)));
        assert_eq!(port.front_ts_or_bound(), Ok(Timestamp(10)));
    }

    #[test]
    fn front_ts_or_bound_takes_queue_before_bound() {
        use std::sync::{mpsc, Arc};
        use std::time::{Duration, Instant};

        let port = Arc::new(InputPort::new(0, None, false, false, false));
        let bound_guard = port.bound.lock().unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        let worker_port = Arc::clone(&port);
        let worker = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            result_tx.send(worker_port.front_ts_or_bound()).unwrap();
        });
        started_rx.recv_timeout(Duration::from_secs(1)).unwrap();

        let deadline = Instant::now() + Duration::from_secs(1);
        let mut queue_was_held = false;
        while Instant::now() < deadline {
            if port.queue.try_lock().is_err() {
                queue_was_held = true;
                break;
            }
            std::thread::yield_now();
        }
        drop(bound_guard);
        let result = result_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        worker.join().unwrap();

        assert!(
            queue_was_held,
            "front_ts_or_bound must lock queue before bound to prevent sync_align TOCTOU"
        );
        assert_eq!(result, Err(Timestamp::pre_stream()));
    }

    #[test]
    fn sync_set_partitions_only_forward_input_ports() {
        let config = crate::config::InputPolicyConfig {
            r#type: "sync_set".into(),
            sets: vec![vec!["in".into()]],
            ..Default::default()
        };
        let policy = InputPolicy::from_config(
            &config,
            &ports(&["in", "feedback"]),
            &["feedback".into()],
            &[],
        )
        .unwrap();
        assert_eq!(
            policy,
            InputPolicy::SyncSet {
                sets: vec![vec![0]]
            }
        );
    }

    #[test]
    fn sync_set_rejects_back_edge_group_members() {
        let config = crate::config::InputPolicyConfig {
            r#type: "sync_set".into(),
            sets: vec![vec!["in".into(), "feedback".into()]],
            ..Default::default()
        };
        let error = InputPolicy::from_config(
            &config,
            &ports(&["in", "feedback"]),
            &["feedback".into()],
            &[],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("back-edge input `feedback`"), "{error}");
    }

    #[test]
    fn sync_set_still_requires_every_forward_input_port() {
        let config = crate::config::InputPolicyConfig {
            r#type: "sync_set".into(),
            sets: vec![vec!["in".into()]],
            ..Default::default()
        };
        let error = InputPolicy::from_config(
            &config,
            &ports(&["in", "other", "feedback"]),
            &["feedback".into()],
            &[],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("forward input ports"), "{error}");
        assert!(error.contains("`other`"), "{error}");
    }
}
