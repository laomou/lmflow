//! The graph: topology, validation, execution and stream shutdown.
//!
//! Structurally this is an **index arena**: entities live in `Vec`s and refer to each other by
//! `usize` id (see `docs/design.md` §6.1), which avoids a graph of self-referential pointers.
//!
//! Queues belong to a **consumer's input port**, not to an edge: one edge may feed several
//! consumers and each of them must receive every packet, so a shared queue would make them steal
//! packets from one another. An edge therefore only carries topology and closed-state, and packets
//! are dispatched per consumer — cloning a reference, never the payload.

use std::cell::UnsafeCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::thread;
use std::time::Duration;

use crate::config::{GraphConfig, StatsLevel};
use crate::context::Context;
use crate::executor::Executor;
use crate::kernel::{KernelInstance, PortTable};
use crate::packet::Packet;
use crate::runtime::{self, GraphShared};
use crate::status::{Error, Result};
use crate::time::Instant;
use crate::timestamp::Timestamp;

mod admission;
mod backpressure;
mod build;
mod dot;
mod introspect;
mod lifecycle;
#[cfg(test)]
mod lifecycle_tests;
mod node;
mod options;
mod poller;
mod scheduler;
mod subscription;

use admission::Admission;
use backpressure::*;
use node::*;
pub use node::{DotView, State};
pub use poller::{
    OutputEvent, Poller, PollerBackpressureStatsSnapshot, PollerOptions, PollerOverflow,
    PollerStatus,
};
use scheduler::PacketBatch;
use subscription::{Observer, OutputSubscription};

pub(crate) type NodeId = usize;
pub(crate) type EdgeId = usize;

/// Convert a relative timeout into an optional absolute deadline.
///
/// `Instant` has a platform-dependent finite range. A timeout too large to represent is treated
/// as unbounded rather than panicking in the public Rust API or crossing the C ABI.
pub(crate) fn deadline_after(timeout: Duration) -> Option<Instant> {
    Instant::now().checked_add(timeout)
}

// ---------------------------------------------------------------- 图

/// 「有进展」的通知状态:活动代数 + **当前阻塞在 condvar 上的宿主线程数**。
///
/// `waiters` 与 `gen` 同锁保护,这是能安全跳过 `notify_all` 的依据:notifier 在持锁时
/// 读到 `waiters == 0`,则任何「正要等待」的线程此刻都还没拿到这把锁 —— 它随后会看到
/// 递增后的 `gen`(≠ 它捕获的 `before`)从而根本不进入等待。故**不会丢唤醒**。
///
/// 为什么值得为此加一个计数:`notify_activity` 在 `dispatch` 里是**每包每条边**调一次,
/// 而 `Condvar::notify_all` 即使没有任何等待者也会走一次 futex 系统调用
/// (本机实测约 372 ns,与 `getpid()` 的 329 ns 同量级 —— 该机器系统调用被放大约 5 倍,
/// 裸机约 60~80 ns)。没人在等的时候这纯属白付。
#[derive(Debug, Default)]
struct Activity {
    gen: u64,
    waiters: usize,
}

type WakeupCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct HostCallbackState {
    active: usize,
    disabled: bool,
}

#[derive(Default)]
struct HostCallbacks {
    state: Mutex<HostCallbackState>,
    idle: Condvar,
}

struct HostCallbackGuard<'a>(&'a HostCallbacks);

impl Drop for HostCallbackGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active -= 1;
        if state.active == 0 {
            self.0.idle.notify_all();
        }
    }
}

impl HostCallbacks {
    fn enter(&self) -> Option<HostCallbackGuard<'_>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.disabled {
            return None;
        }
        state.active += 1;
        Some(HostCallbackGuard(self))
    }

    fn disable_admission(&self) {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .disabled = true;
    }

    fn disable(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.disabled = true;
        while state.active != 0 {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

/// Host callback admission gate plus edge-triggered event-loop wakeup coalescing.
///
/// Teardown disables admission and waits for every active observer/wakeup callback
/// before returning host closures to be dropped outside engine locks.
#[derive(Default)]
struct HostSignal {
    callbacks: HostCallbacks,
    /// 事件循环唤醒回调。只负责通知宿主“该进引擎推进了”，不得承载实际工作。
    wakeup_callback: Mutex<Option<WakeupCallback>>,
    /// 合并重复通知：宿主调用 `pump_step` 确认一次唤醒后重新武装。
    wakeup_pending: AtomicBool,
    /// 每次唤醒请求递增，避免活动恰好发生在 `pump_step(false)` 重新武装窗口时丢通知。
    wakeup_generation: AtomicU64,
}

impl HostSignal {
    fn enter(&self) -> Option<HostCallbackGuard<'_>> {
        self.callbacks.enter()
    }

    fn disable_admission(&self) {
        self.callbacks.disable_admission();
    }

    fn disable_and_take_wakeup(&self) -> Option<WakeupCallback> {
        self.callbacks.disable();
        self.wakeup_callback
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    fn request_wakeup(&self, graph_id: runtime::GraphId) {
        self.wakeup_generation.fetch_add(1, Ordering::AcqRel);
        if self
            .wakeup_pending
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let Some(_admission) = self.callbacks.enter() else {
            self.wakeup_pending.store(false, Ordering::Release);
            return;
        };
        let callback_guard = self
            .wakeup_callback
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let Some(callback) = callback_guard.as_ref() else {
            self.wakeup_pending.store(false, Ordering::Release);
            return;
        };
        // 持锁调用是刻意的：clear_wakeup_callback 必须等已进入的回调返回，C/Python
        // 宿主随后才能安全释放 user 指针。回调契约禁止重入 graph API，只允许投递事件。
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            runtime::with_graph_callback(graph_id, || callback())
        }))
        .is_err();
        if panicked {
            self.wakeup_pending.store(false, Ordering::Release);
        }
        // Host log callbacks must never run under an engine-internal lock. In particular, a log
        // callback may wait for another thread that is clearing or replacing this callback.
        drop(callback_guard);
        if panicked {
            runtime::log_warn("graph wakeup callback panicked; wakeup re-armed");
        }
    }

    fn set_wakeup(
        &self,
        callback: Option<WakeupCallback>,
        should_notify: bool,
        graph_id: runtime::GraphId,
    ) {
        let replaced = if callback.is_some() {
            let Some(_admission) = self.callbacks.enter() else {
                return;
            };
            std::mem::replace(
                &mut *self
                    .wakeup_callback
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()),
                callback,
            )
        } else {
            self.wakeup_callback
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .take()
        };
        drop(replaced);
        self.wakeup_pending.store(false, Ordering::Release);
        if should_notify {
            self.request_wakeup(graph_id);
        }
    }

    fn pump_with_wakeup(
        &self,
        graph_id: runtime::GraphId,
        step: impl FnOnce() -> bool,
        has_pending: impl FnOnce() -> bool,
    ) -> bool {
        let generation = self.wakeup_generation.load(Ordering::Acquire);
        let progressed = step();
        if !progressed {
            self.wakeup_pending.store(false, Ordering::Release);
            if self.wakeup_generation.load(Ordering::Acquire) != generation || has_pending() {
                self.request_wakeup(graph_id);
            }
        }
        progressed
    }

    fn reset_wakeup_state(&self) {
        self.wakeup_pending.store(false, Ordering::Release);
        self.wakeup_generation.store(0, Ordering::Release);
    }
}

pub(crate) struct GraphInner {
    pub shared: Arc<GraphShared>,
    nodes: Vec<Node>,
    /// Topological ordering of nodes over forward (non-back-edge) edges.
    forward_topo: Vec<NodeId>,
    edges: Vec<Edge>,
    graph_inputs: Vec<EdgeId>,
    graph_outputs: Vec<EdgeId>,
    input_by_name: BTreeMap<String, EdgeId>,
    output_by_name: BTreeMap<String, EdgeId>,
    edge_by_name: BTreeMap<String, EdgeId>,
    node_by_name: BTreeMap<String, options::OptionTarget>,
    state: Mutex<State>,
    /// `start` / `reset` 全程独占；注册类 API 取共享读锁，避免 check-then-act 竞争。
    lifecycle: RwLock<()>,
    /// Host operations hold a run lease across checks, commits, and waits.
    admission: Admission,
    /// 所有执行器；委托执行器自持交还宿主线程执行的任务队列。
    executors: Vec<Executor>,
    /// 已投递到执行器、尚未跑完的任务数。用于「是否空闲」与终止判定。
    in_flight: AtomicUsize,
    /// 委托任务抽取游标。多个 DelegatingExecutor 之间轮询，避免前面的队列长期饿死后面的。
    delegated_cursor: AtomicUsize,
    /// 同一时刻只允许一个宿主线程执行委托 Process/EndRun，兑现 DelegatingExecutor 的零并发语义。
    delegated_running: AtomicBool,
    /// 关流扫描游标。每次 pump 最多关闭一个节点,从上次位置继续避免饥饿。
    closing_cursor: AtomicUsize,
    /// 已满足关闭前置条件、等待 pump 推进的节点数。避免只要有委托 Process 就跳过 EndRun。
    close_ready_count: AtomicUsize,
    /// 有任何进展时唤醒阻塞中的宿主线程(取到输出、节点关闭、出错、任务入队)
    activity: (Mutex<Activity>, Condvar),
    /// Host callback admission and event-loop wakeup coalescing.
    host_signal: HostSignal,
    /// 暂停调度(调试/限速)。已在执行的算子不受影响。
    paused: AtomicBool,
    /// 因下游无损输入队列已满而保留 staging 的节点。下游每次出队后重试这些刷新。
    blocked_flush_nodes: Mutex<BTreeSet<NodeId>>,
    /// Monotonic wakeup generation used to close the blocked-flush check/park race.
    blocked_flush_generation: AtomicU64,
    /// Input closes deferred behind another dispatch callback. The active
    /// sender drains this set after releasing its own ingress ownership.
    deferred_input_closes: Mutex<BTreeSet<EdgeId>>,
    side_packets: Mutex<BTreeMap<String, Packet>>,
    /// Side packets become immutable once any kernel instance has initialized.
    side_packets_frozen: AtomicBool,
    /// A fatal Initialize/BeginRun failure makes this graph instance terminal.
    lifecycle_failed: AtomicBool,
    /// Explicit or implicit final instance teardown has completed.
    instance_shutdown: AtomicBool,
    /// 各算子在 GetContract 里声明的必需 side packet:(名字, 声明它的节点)
    required_side_packets: Vec<(String, String)>,
    /// 计时基准。`Instant` 无法放进原子,故节点统计里存「相对本基准的微秒」。
    epoch: Instant,
    /// 本轮 `start` 的时刻(相对 `epoch` 的微秒 + 1);0 表示尚未开始。
    run_started_us: AtomicI64,
    /// Compact / Diagnostics 各自相邻两次导出之间的私有基线；不作为宿主查询 API 暴露。
    dot_intervals: Mutex<dot::DotIntervalBaselines>,
    /// 建图时确定，运行期间不变，故无需原子。
    stats_level: StatsLevel,
    e2e_stats: E2eStats,
}

impl GraphInner {
    /// Acquire the graph-wide lifecycle token without blocking. The write guard
    /// is held for the whole start/reset operation, including user callbacks, so
    /// a reentrant or concurrent lifecycle call fails fast instead of deadlocking.
    pub(super) fn try_lifecycle_op(&self, operation: &str) -> Result<RwLockWriteGuard<'_, ()>> {
        self.lifecycle.try_write().map_err(|_| {
            Error::State(format!(
                "cannot {operation} while another graph lifecycle operation is in progress"
            ))
        })
    }

    /// Registration may run concurrently with other registrations, but not with
    /// start/reset. This closes the check-then-act window without serialising
    /// independent pre-start setup calls.
    pub(super) fn try_registration(&self, operation: &str) -> Result<RwLockReadGuard<'_, ()>> {
        self.lifecycle.try_read().map_err(|_| {
            Error::State(format!(
                "cannot {operation} while another graph lifecycle operation is in progress"
            ))
        })
    }

    fn quiesce_host_callbacks(&self) {
        let wakeup = self.host_signal.disable_and_take_wakeup();
        let observers: Vec<Vec<Observer>> = self
            .edges
            .iter()
            .map(|edge| edge.subscription.take_observers())
            .collect();
        // Dropping host closures can run arbitrary destructors. Never do it under an engine
        // lock, and keep this graph on the callback stack so a finalizer cannot deadlock on
        // reentrant free while teardown is still in progress.
        runtime::with_graph_callback(self.shared.graph_id(), || {
            drop(observers);
            drop(wakeup);
        });
    }

    fn cancel_active_work(&self, resume_flushes: bool) {
        for node in &self.nodes {
            node.source.cancel();
        }
        for executor in &self.executors {
            executor.clear_delayed();
        }
        self.cancel_all_batch_waits_and_continuations();
        if resume_flushes {
            self.resume_blocked_flushes();
        }
        self.finish_all_backpressure_blocks();
        self.notify_activity();
        self.request_wakeup();
    }

    #[inline]
    fn basic_stats(&self) -> bool {
        self.stats_level != StatsLevel::Off
    }

    #[inline]
    fn full_stats(&self) -> bool {
        self.stats_level == StatsLevel::Full
    }

    #[inline]
    pub(super) fn record_e2e(&self, pkt: &Packet) {
        if !self.full_stats() || !pkt.mark_e2e_observed() {
            return;
        }
        let ingress = pkt.ingress_us();
        if ingress == 0 {
            return;
        }
        self.e2e_stats
            .record(self.epoch_us().saturating_sub(ingress).max(0) as u64);
    }

    fn register_observer(&self, port: &str, observer: Observer) -> Result<()> {
        let Some(_admission) = self.host_signal.enter() else {
            return Err(Error::Closed);
        };
        let _registration = self.try_registration("observe")?;
        if self.state() != State::Initialized {
            return Err(Error::State(
                "observe must be called before start, otherwise already-produced packets are missed".into(),
            ));
        }
        let edge = *self
            .output_by_name
            .get(port)
            .ok_or_else(|| Error::NotFound(format!("graph output port `{port}` does not exist")))?;
        self.edges[edge].subscription.register_observer(observer)
    }

    pub(super) fn pump_step_with_wakeup(&self) -> bool {
        if self.admission_closed() {
            return false;
        }
        self.host_signal.pump_with_wakeup(
            self.shared.graph_id(),
            || self.pump_step(),
            || self.delegated_tasks_pending(),
        )
    }

    pub(super) fn pause(&self) {
        // Controls from an old run must not cross a start/reset boundary. The
        // lifecycle token is held for the whole transition, including callbacks;
        // a control that loses the race is deliberately a no-op.
        let Ok(_lifecycle) = self.lifecycle.try_read() else {
            return;
        };
        self.paused.store(true, Ordering::SeqCst);
    }

    /// 恢复调度,并重扫一遍就绪节点 —— 暂停期间到达的包否则会一直躺着。
    pub(super) fn resume(&self) {
        let Ok(_lifecycle) = self.lifecycle.try_read() else {
            return;
        };
        self.paused.store(false, Ordering::SeqCst);
        for node in 0..self.nodes.len() {
            self.schedule_node(node);
        }
        self.notify_activity();
    }

    pub(super) fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    pub(super) fn executor_names(&self) -> Vec<&str> {
        self.executors
            .iter()
            .map(|executor| executor.name())
            .collect()
    }

    /// 关停所有线程池并 join。委托执行器是 no-op。**必须在动节点之前做**。
    pub(super) fn shutdown_executors(&self) {
        for executor in &self.executors {
            executor.shutdown();
        }
    }
}

/// A handle to a computation graph.
///
/// Build one with [`from_yaml`](Graph::from_yaml), attach output sinks with
/// [`add_poller`](Graph::add_poller) (pull) or [`observe`](Graph::observe) (push), then
/// [`start`](Graph::start). Feed packets in through [`input`](Graph::input); terminate by closing
/// the inputs ([`close_all_inputs`](Graph::close_all_inputs)) and waiting for the pipeline to
/// drain ([`wait_done`](Graph::wait_done)).
///
/// Every method takes `&self`. Internal FFI snapshots share the graph lifetime; the owning handle
/// remains responsible for shutting the graph down and joining worker threads. Dropping the final
/// `Arc<Graph>` from inside a graph callback closes callback admission immediately and defers the
/// remaining teardown to a helper thread, so it never waits for its own callback or worker. An owner
/// dropped on any other thread still shuts down synchronously. After termination,
/// [`reset`](Graph::reset) puts the graph back to a startable state while keeping
/// already-initialized kernel instances alive, so an expensive one-off such as loading a model is
/// not repeated.
struct GraphOwner {
    inner: Arc<GraphInner>,
}

impl GraphOwner {
    fn teardown(inner: &GraphInner) {
        let active = inner.cancel_if_active();
        // Retained Input/Poller handles can outlive this owner. Permanently close the host
        // callback gate before teardown so their late activity cannot reach freed user pointers.
        inner.quiesce_host_callbacks();
        if let Some(started) = active {
            inner.cancel_active_work(started);
            if started {
                let _ = inner.wait_done(None);
            }
        }
        // The owner is going away even when Input/Poller handles retain GraphInner.
        // Reject and drain their operations before worker teardown; GraphInner::drop
        // remains the idempotent fallback for snapshots that outlive this owner.
        let _ = inner.close_admission_final();
        inner.shutdown_executors();
        // If wait_done exited early (for example on an unresolvable backpressure
        // stall), end any still-active runs before final kernel Shutdown.
        for n in (0..inner.nodes.len()).rev() {
            inner.end_run_after_failed_start(n);
        }
        // Input/Poller handles may retain GraphInner after the owning handle is gone.
        // Instance teardown belongs to the owner, not to the last incidental Arc:
        // otherwise Shutdown could be deferred indefinitely by a retained handle.
        let _ = inner.shutdown_instances();
    }
}

impl Drop for GraphOwner {
    fn drop(&mut self) {
        // The owning Graph handle is responsible for shutdown. Internal snapshots do not
        // clone this owner, so their final drop cannot defer or duplicate shutdown.
        let inner = self.inner.clone();
        if runtime::is_graph_callback(inner.shared.graph_id()) {
            // The callback that drops the final Graph Arc is itself part of the graph's
            // callback/scheduler stack. Waiting here for callbacks or worker completion
            // would deadlock on this very thread, so hand teardown to a helper thread.
            // Close admission immediately so no new host callback can start while the
            // helper is being scheduled.
            inner.host_signal.disable_admission();
            let teardown_inner = inner.clone();
            match thread::Builder::new()
                .name(format!("lmflow-owner-drop-{}", inner.shared.graph_id()))
                .spawn(move || GraphOwner::teardown(&teardown_inner))
            {
                Ok(_) => {}
                Err(error) => {
                    // There is no safe synchronous fallback from inside a callback. Keep
                    // the engine alive rather than freeing state still in use; admission is
                    // already closed, so no new host callback can observe the retained state.
                    runtime::log_warn(&format!(
                        "could not spawn deferred graph owner teardown for graph {}: {error}",
                        inner.shared.graph_id()
                    ));
                    std::mem::forget(inner);
                }
            }
            return;
        }
        GraphOwner::teardown(&inner);
    }
}

pub struct Graph {
    inner: Arc<GraphInner>,
    // Only the owning handle carries shutdown responsibility; FFI snapshots keep just
    // the engine alive and rely on explicit free to perform shutdown synchronously.
    _owner: Option<Arc<GraphOwner>>,
}

impl Graph {
    pub fn from_yaml(text: &str) -> Result<Self> {
        let cfg = GraphConfig::from_yaml(text)?;
        Self::from_config(cfg)
    }

    pub fn from_yaml_file(path: &str) -> Result<Self> {
        let cfg = GraphConfig::from_yaml_file(path)?;
        Self::from_config(cfg)
    }

    pub fn from_config(cfg: GraphConfig) -> Result<Self> {
        Self::from_config_with_graph_id(cfg, runtime::allocate_graph_id())
    }

    pub(crate) fn from_config_with_graph_id(
        cfg: GraphConfig,
        graph_id: runtime::GraphId,
    ) -> Result<Self> {
        let inner = Arc::new(GraphInner::build_with_graph_id(cfg, graph_id)?);
        let owner = Arc::new(GraphOwner {
            inner: inner.clone(),
        });
        Ok(Self {
            inner,
            _owner: Some(owner),
        })
    }

    pub fn state(&self) -> State {
        *self.inner.state.lock().expect("state lock poisoned")
    }

    /// Create an internal handle snapshot that keeps the engine alive without taking
    /// ownership of shutdown. The FFI graph slot remains responsible for dropping the
    /// owning Graph on the thread that frees the handle.
    pub(super) fn snapshot(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _owner: None,
        }
    }

    /// 注入常量输入。必须在 `start` 之前。
    pub fn set_side_packet(&self, name: &str, pkt: Packet) -> Result<()> {
        let (result, released) = self.set_side_packet_replacing(name, pkt);
        // A replaced or rejected packet can run a synchronous external release callback.
        // Drop it only after both the map and lifecycle guards are gone so the callback
        // may safely re-enter graph APIs.
        drop(released);
        result
    }

    pub(crate) fn set_side_packet_replacing(
        &self,
        name: &str,
        pkt: Packet,
    ) -> (Result<()>, Option<Packet>) {
        let _registration = match self.inner.try_registration("set_side_packet") {
            Ok(guard) => guard,
            Err(error) => return (Err(error), Some(pkt)),
        };
        if self.state() != State::Initialized {
            return (
                Err(Error::State(
                    "side packets must be injected before start".into(),
                )),
                Some(pkt),
            );
        }
        if self.inner.side_packets_frozen.load(Ordering::Acquire)
            || self.inner.instance_shutdown.load(Ordering::Acquire)
        {
            return (
                Err(Error::State(
                    "side packets are immutable after any kernel instance has initialized".into(),
                )),
                Some(pkt),
            );
        }
        if let Err(error) = crate::packet::validate_type_id(pkt.type_id()) {
            return (
                Err(Error::InvalidArg(format!(
                    "side packet `{name}` carries an invalid type: {error}"
                ))),
                Some(pkt),
            );
        }
        let replaced = self
            .inner
            .side_packets
            .lock()
            .expect("side packet lock poisoned")
            .insert(name.to_string(), pkt);
        (Ok(()), replaced)
    }

    /// Apply a live RFC 7396 JSON merge patch to `node`'s options without tearing down
    /// or pausing the graph. Takes effect before the next invocation.
    pub fn update_node_options(&self, node: &str, options_json: &str) -> Result<u64> {
        self.inner.update_node_options(
            node,
            options_json,
            crate::options_control::OptionsUpdateMode::MergePatch,
            None,
        )
    }

    /// Apply a live options update to `node` with explicit merge/replace mode and optional
    /// deterministic `effective_ts` activation boundary.
    pub fn update_node_options_ex(
        &self,
        node: &str,
        options_json: &str,
        mode: crate::options_control::OptionsUpdateMode,
        effective_ts: Option<Timestamp>,
    ) -> Result<u64> {
        self.inner
            .update_node_options(node, options_json, mode, effective_ts)
    }

    /// Read back a node's currently active options JSON and committed revision.
    pub fn node_options_json(&self, node: &str) -> Result<(String, u64)> {
        self.inner.node_options_json(node)
    }

    /// Read back a node's detailed live options status (active JSON, revision, pending count,
    /// applied/rejected totals, and last rollback rejection diagnostic).
    pub fn node_options_status(
        &self,
        node: &str,
    ) -> Result<crate::options_control::NodeOptionsStatus> {
        self.inner.node_options_status(node)
    }

    /// Return the inner stage names (e.g. `pipe/gate`) when `node` is a fused `block` node.
    pub fn block_stage_names(&self, node: &str) -> Option<Vec<String>> {
        self.inner.block_stage_names(node)
    }

    /// Return the declared output port names of `node` (useful for live `route` rule editing).
    pub fn node_output_ports(&self, node: &str) -> Option<Vec<String>> {
        self.inner.node_output_ports(node)
    }

    /// Return `true` when `node` is a built-in `type: route` node.
    pub fn is_route_node(&self, node: &str) -> bool {
        self.inner.is_route_node(node)
    }

    pub fn input(&self, port: &str) -> Result<Input> {
        let edge =
            *self.inner.input_by_name.get(port).ok_or_else(|| {
                Error::NotFound(format!("graph input port `{port}` does not exist"))
            })?;
        Ok(Input {
            graph: self.inner.clone(),
            edge,
        })
    }

    pub fn close_input(&self, port: &str) -> Result<()> {
        let edge =
            *self.inner.input_by_name.get(port).ok_or_else(|| {
                Error::NotFound(format!("graph input port `{port}` does not exist"))
            })?;
        self.inner.close_edge_admitted(edge)?;
        self.inner.set_state_draining_if_all_inputs_closed();
        Ok(())
    }

    pub fn close_all_inputs(&self) {
        for &e in &self.inner.graph_inputs {
            let _ = self.inner.close_edge_admitted(e);
        }
        self.inner.set_state_draining_if_all_inputs_closed();
    }

    /// Request cooperative cancellation without closing graph input edges.
    ///
    /// For an unfinished graph, if this returns before `wait_done` starts, the later
    /// wait finishes forced shutdown and returns `Error::Cancelled`. When cancellation
    /// races with an already-running wait, the wait may instead observe its open-input state;
    /// callers that need a deterministic cancellation result should join the
    /// cancelling thread before waiting.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Wait for completion, checking the timeout between delegated callbacks.
    /// A synchronous callback already executing on this thread cannot be preempted.
    /// Timing out leaves pending work available for a later wait or cancellation.
    pub fn wait_done_timeout(&self, timeout: std::time::Duration) -> Result<()> {
        self.inner.wait_done(deadline_after(timeout))
    }

    /// Wait for idle with a timeout checked between delegated callbacks.
    /// A synchronous callback already executing on this thread cannot be preempted.
    pub fn wait_until_idle_timeout(&self, timeout: std::time::Duration) -> Result<()> {
        self.inner.wait_until_idle(deadline_after(timeout))
    }

    /// Pause scheduling for the current run. If a start/reset/shutdown transition
    /// owns the lifecycle token, this is a no-op rather than leaking a stale
    /// control into the next run.
    pub fn pause(&self) {
        self.inner.pause();
    }

    /// Resume scheduling for the current run and rescan ready nodes. Like
    /// [`Graph::pause`], this is a no-op during a lifecycle transition.
    pub fn resume(&self) {
        self.inner.resume();
    }

    pub fn is_paused(&self) -> bool {
        self.inner.is_paused()
    }

    /// 已定义的线程池名字(按 YAML 顺序)。
    pub fn executor_names(&self) -> Vec<&str> {
        self.inner.executor_names()
    }

    /// 是否空闲:委托队列为空且所有执行器无在飞任务。
    pub fn is_idle(&self) -> bool {
        self.inner.is_idle()
    }

    /// 在当前宿主线程上执行至多一个委托宿主回调，或推进一次关流。
    ///
    /// 委托回调包括一个 Process 或一次 EndRun 尝试，两者共用图级串行令牌。
    /// 事件循环型宿主可反复调用它主动推进 DelegatingExecutor，而不必进入阻塞接口。
    pub fn pump_step(&self) -> bool {
        self.inner.pump_step_with_wakeup()
    }

    /// 在当前宿主线程最多推进 `max_steps` 个委托宿主回调或关流步骤。
    ///
    /// 该预算不限制墙钟时间，也不能抢占线程池上已经运行的算子。
    pub fn pump_steps(&self, max_steps: usize) -> usize {
        (0..max_steps).take_while(|_| self.pump_step()).count()
    }

    /// Install an edge-triggered event-loop wakeup callback.
    ///
    /// The callback may run on any engine thread and must return quickly. It should only schedule
    /// the host loop to call [`pump_step`](Self::pump_step) until it returns `false`.
    ///
    /// # There is only one slot
    ///
    /// A graph holds a *single* callback: installing again **replaces** the previous one rather
    /// than adding to it, and the notification is graph-global — it says "something progressed",
    /// not which port produced output or which queue freed a slot.
    ///
    /// So a host that wants several independent wakeup consumers (waiting for the run to finish,
    /// for a port to emit, for an input queue to drain) must fan out itself: one owner installs
    /// this callback and broadcasts to the waiters, each re-checking its own condition. Calling
    /// this a second time from elsewhere silently displaces the first callback, and the symptom
    /// is a graph that stops advancing — no error, no log.
    pub fn set_wakeup_callback<F>(&self, callback: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        self.inner.set_wakeup_callback(Some(Arc::new(callback)));
    }

    /// Remove the event-loop wakeup callback.
    pub fn clear_wakeup_callback(&self) {
        self.inner.set_wakeup_callback(None);
    }

    /// 推模式订阅输出口。回调在派发该包的线程上执行(可能是线程池线程)。
    ///
    /// 必须在 `start` 之前注册,否则会漏掉已产出的包。
    pub fn observe<F>(&self, port: &str, f: F) -> Result<()>
    where
        F: Fn(&Packet) + Send + Sync + 'static,
    {
        self.observe_inner(port, f, false)
    }

    /// 推模式订阅输出口，同时接收以空包编码的时间戳边界事件。
    pub fn observe_with_timestamp_bounds<F>(&self, port: &str, f: F) -> Result<()>
    where
        F: Fn(&Packet) + Send + Sync + 'static,
    {
        self.observe_inner(port, f, true)
    }

    fn observe_inner<F>(&self, port: &str, f: F, observe_timestamp_bounds: bool) -> Result<()>
    where
        F: Fn(&Packet) + Send + Sync + 'static,
    {
        self.inner.register_observer(
            port,
            Observer::Rust {
                callback: Arc::new(f),
                observe_timestamp_bounds,
            },
        )
    }

    // C callbacks keep their borrowed-packet convention without wrapping a raw
    // user pointer in a Rust closure. Registration rules live with Rust observers.
    pub(crate) fn observe_c(
        &self,
        port: &str,
        cb: unsafe extern "C" fn(*mut c_void, crate::ffi::LMFlowPacket),
        user: *mut c_void,
        observe_timestamp_bounds: bool,
    ) -> Result<()> {
        self.inner.register_observer(
            port,
            Observer::C {
                cb,
                user,
                observe_timestamp_bounds,
            },
        )
    }

    /// 算子自报计数器的当前值(按图隔离)。
    pub fn counter_value(&self, name: &str) -> i64 {
        self.inner.shared.counter_value(name)
    }

    /// 已登记的计数器名。
    pub fn counter_names(&self) -> Vec<String> {
        self.inner.shared.counter_names()
    }

    /// 取出图级共享状态的句柄 —— 它比 `Graph` 句柄活得久,
    /// 因此可以在图销毁**之后**仍然读取错误与计数器(测试与排障用)。
    pub fn shared_for_inspection(&self) -> Arc<crate::runtime::GraphShared> {
        self.inner.shared.clone()
    }

    pub fn last_error(&self) -> Option<String> {
        self.inner
            .shared
            .first_error()
            .map(|error| error.to_string())
    }

    pub fn total_queued(&self) -> usize {
        self.inner.shared.total_queued()
    }

    pub fn total_queued_bytes(&self) -> u64 {
        self.inner.shared.total_queued_bytes()
    }

    pub fn node_count(&self) -> usize {
        self.inner.nodes.len()
    }
    pub fn node_name(&self, i: usize) -> Option<&str> {
        self.inner.nodes.get(i).map(|n| n.name.as_str())
    }
    pub fn node_input_port_count(&self, node: usize) -> usize {
        self.inner
            .nodes
            .get(node)
            .map_or(0, |value| value.in_ports.len())
    }
    pub fn node_input_port_name(&self, node: usize, port: usize) -> Option<&str> {
        self.inner.nodes.get(node)?.in_ports.name(port)
    }
    pub fn input_port_count(&self) -> usize {
        self.inner.graph_inputs.len()
    }
    pub fn output_port_count(&self) -> usize {
        self.inner.graph_outputs.len()
    }
    pub fn input_port_name(&self, index: usize) -> Option<&str> {
        self.inner
            .graph_inputs
            .get(index)
            .map(|&edge| self.inner.edges[edge].name.as_str())
    }
    pub fn output_port_name(&self, index: usize) -> Option<&str> {
        self.inner
            .graph_outputs
            .get(index)
            .map(|&edge| self.inner.edges[edge].name.as_str())
    }
    pub fn input_port_names(&self) -> Vec<&str> {
        self.inner
            .graph_inputs
            .iter()
            .map(|&e| self.inner.edges[e].name.as_str())
            .collect()
    }
    pub fn output_port_names(&self) -> Vec<&str> {
        self.inner
            .graph_outputs
            .iter()
            .map(|&e| self.inner.edges[e].name.as_str())
            .collect()
    }

    /// 指定边的积压包数(该边所有消费者输入队列之和)。
    pub fn queue_depth(&self, port: &str) -> Option<usize> {
        let e = *self.inner.edge_by_name.get(port)?;
        Some(self.inner.queue_depth(e))
    }

    pub fn dropped_count(&self, port: &str) -> Option<u64> {
        let e = *self.inner.edge_by_name.get(port)?;
        Some(self.inner.edges[e].dropped_count())
    }

    pub fn dump(&self) -> String {
        self.inner.dump()
    }

    /// 导出 Graphviz DOT(拓扑 + 子图命名空间 cluster + 执行器/绑核图例)。见 `GraphInner::to_dot`。
    pub fn to_dot(&self) -> String {
        self.to_dot_with_view(DotView::Topology)
    }

    /// 导出指定详细程度的 Graphviz DOT。
    pub fn to_dot_with_view(&self, view: DotView) -> String {
        self.inner.to_dot(view)
    }

    /// 带节点状态与核心统计的紧凑视图,适合大型图持续刷新。
    pub fn to_dot_compact(&self) -> String {
        self.to_dot_with_view(DotView::Compact)
    }

    /// 同 [`to_dot`](Self::to_dot),但在每个节点标签上标出运行统计
    /// (处理数 · 平均延迟 · 收/发包数 · 队列峰值 · 错误数),并把填充色换成
    /// **按平均延迟的热力图**(绿=快 → 红=慢)—— 一眼看出瓶颈在哪个节点。
    ///
    /// 可在图运行期间随时调用(统计是原子读的快照),不必等跑完。
    /// 注意:热力图占用了「按执行器上色」那一维,执行器仍以标签里的 `@name` 标出。
    pub fn to_dot_with_stats(&self) -> String {
        self.to_dot_with_view(DotView::Diagnostics)
    }

    /// 导出当前 trace 环内容为 Chrome Trace Event Format 的 JSON(chrome://tracing /
    /// perfetto 可直接打开)。需在建图时设 `trace_capacity > 0`;未开启时返回合法的空
    /// trace。
    pub fn to_chrome_trace(&self) -> String {
        self.inner.to_chrome_trace()
    }

    pub fn node_stats(&self, i: usize) -> Option<NodeStatsSnapshot> {
        self.inner.node_stats(i)
    }

    pub fn input_queue_stats(&self, node: usize, port: usize) -> Option<InputQueueStatsSnapshot> {
        self.inner.input_queue_stats(node, port)
    }

    /// Capture a lock-minimal, read-only diagnostics snapshot of graph topology,
    /// per-node latencies (including p50/p95/p99), input queues, route rule hit rates,
    /// edges, executors, and counters. Safe to call concurrently while the graph runs.
    pub fn diagnostics_snapshot(&self) -> GraphDiagnosticsSnapshot {
        self.inner.diagnostics_snapshot()
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Graph{{state:{:?}, nodes:{}, inputs:{:?}, outputs:{:?}}}",
            self.state(),
            self.inner.nodes.len(),
            self.input_port_names(),
            self.output_port_names()
        )
    }
}

/// 图输入口句柄(热路径免按名字查表)。
pub struct Input {
    graph: Arc<GraphInner>,
    edge: EdgeId,
}

impl Input {
    /// Sends on the same input are serialized through dispatch. Reentrant sends
    /// from that input's dispatch callback return a state error.
    pub fn send(&self, pkt: Packet) -> Result<()> {
        self.graph.send(self.edge, pkt, true)
    }
    /// Returns WouldBlock if another thread is dispatching on this input.
    pub fn try_send(&self, pkt: Packet) -> Result<()> {
        self.graph.send(self.edge, pkt, false)
    }
    pub fn backpressure_stats(&self) -> WatermarkBackpressureStatsSnapshot {
        self.graph.watermark_backpressure_stats(self.edge)
    }
    /// Wait for the current send to finish before closing. From this input's
    /// callback, closure is deferred until its current dispatch has finished.
    pub fn close(&self) {
        // This compatibility API has no error return. A closed admission gate
        // means final teardown has begun, so there is no run left to close.
        let _ = self.graph.close_edge_admitted(self.edge);
        self.graph.set_state_draining_if_all_inputs_closed();
    }
}

impl std::fmt::Debug for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Input{{port:`{}`}}", self.graph.edges[self.edge].name)
    }
}

/// `LMFlowNodeStats` 的 Rust 侧快照。
#[derive(Debug, Clone)]
pub struct NodeStatsSnapshot {
    pub node_name: String,
    pub kernel_name: String,
    pub running: bool,
    pub running_for_us: i64,
    pub processed: u64,
    pub errors: u64,
    pub total_process_us: i64,
    pub max_process_us: i64,
    /// 从输入口取走的包数
    pub packets_in: u64,
    /// 产出并派发下游的包数
    pub packets_out: u64,
    /// 下游入队时观察到的队列深度峰值(高水位)
    pub peak_queue_depth: usize,
    pub queued: usize,
}

#[derive(Debug, Clone)]
pub(super) struct ExecutorStatsSnapshot {
    pub queued: usize,
    pub running: usize,
    pub peak_queued: usize,
    pub completed: u64,
    pub total_wait_us: u64,
    pub total_execution_us: u64,
    pub queued_for_us: u64,
    pub saturated: bool,
    pub queued_nodes: Vec<String>,
}

/// 节点单个输入口的队列与背压统计快照。
#[derive(Debug, Clone)]
pub struct InputQueueStatsSnapshot {
    pub node_name: String,
    pub port_name: String,
    pub producer_name: Option<String>,
    pub packet_capacity: Option<usize>,
    pub queued_packets: usize,
    pub queued_bytes: u64,
    pub reserved_packets: usize,
    pub peak_queued_packets: usize,
    pub peak_queued_bytes: u64,
    pub blocked: bool,
    pub blocked_for_us: u64,
    pub block_events: u64,
    pub total_blocked_us: u64,
}
#[derive(Debug, Clone)]
pub struct WatermarkBackpressureStatsSnapshot {
    pub port_name: String,
    pub packet_limit: usize,
    pub total_queued_packets: usize,
    pub blocked: bool,
    pub active_waiters: usize,
    pub blocked_for_us: u64,
    pub block_events: u64,
    pub total_blocked_us: u64,
}

/// Read-only end-to-end latency snapshot from graph input to graph output.
#[derive(Debug, Clone)]
pub struct E2eDiagnosticsSnapshot {
    pub frames: u64,
    pub avg_us: u64,
    pub p50_us: Option<u64>,
    pub p95_us: Option<u64>,
    pub p99_us: Option<u64>,
    pub max_us: u64,
}

/// Read-only per-rule statistics for a built-in `route` node.
#[derive(Debug, Clone)]
pub struct RouteRuleDiagnosticsSnapshot {
    pub condition: String,
    pub output_port: String,
    pub evaluated: u64,
    pub matched: u64,
    pub emitted: u64,
}

/// Read-only aggregate statistics for a built-in `route` node.
#[derive(Debug, Clone)]
pub struct RouteDiagnosticsSnapshot {
    pub mode: String,
    pub default_emitted: u64,
    pub unmatched: u64,
    pub dropped: u64,
    pub errors: u64,
    pub missing_metadata: u64,
    pub evaluation_errors: u64,
    pub rules: Vec<RouteRuleDiagnosticsSnapshot>,
}

/// Read-only input queue snapshot including edge/scheduler role flags.
#[derive(Debug, Clone)]
pub struct InputQueueDiagnosticsSnapshot {
    pub port_name: String,
    pub edge_name: String,
    pub producer_name: Option<String>,
    pub packet_capacity: Option<usize>,
    pub queued_packets: usize,
    pub queued_bytes: u64,
    pub reserved_packets: usize,
    pub peak_queued_packets: usize,
    pub peak_queued_bytes: u64,
    pub blocked: bool,
    pub blocked_for_us: u64,
    pub block_events: u64,
    pub total_blocked_us: u64,
    pub is_back_edge: bool,
    pub is_sticky: bool,
}

/// Read-only per-node diagnostics snapshot (latency percentiles, queues, CoW, route stats).
#[derive(Debug, Clone)]
pub struct NodeDiagnosticsSnapshot {
    pub index: usize,
    pub name: String,
    pub kernel: String,
    pub executor: String,
    pub running: bool,
    pub running_for_us: i64,
    pub processed: u64,
    pub errors: u64,
    pub packets_in: u64,
    pub packets_out: u64,
    pub total_process_us: i64,
    pub avg_process_us: i64,
    pub max_process_us: i64,
    pub p50_process_us: Option<u64>,
    pub p95_process_us: Option<u64>,
    pub p99_process_us: Option<u64>,
    pub queued: usize,
    pub peak_queue_depth: usize,
    pub cow_copies: u64,
    pub cow_bytes: u64,
    pub input_queues: Vec<InputQueueDiagnosticsSnapshot>,
    pub route: Option<RouteDiagnosticsSnapshot>,
}

/// Read-only edge topology and queue/drop snapshot.
#[derive(Debug, Clone)]
pub struct EdgeDiagnosticsSnapshot {
    pub name: String,
    pub producer: Option<String>,
    pub consumers: Vec<(String, String, bool, bool)>,
    pub queued_packets: usize,
    pub dropped_packets: u64,
    pub closed: bool,
    pub is_graph_input: bool,
    pub is_graph_output: bool,
}

/// Read-only executor load snapshot.
#[derive(Debug, Clone)]
pub struct ExecutorDiagnosticsSnapshot {
    pub name: String,
    pub threads: usize,
    pub delegating: bool,
    pub queued: usize,
    pub running: usize,
    pub peak_queued: usize,
    pub completed: u64,
    pub total_wait_us: u64,
    pub total_execution_us: u64,
    pub queued_for_us: u64,
    pub saturated: bool,
    pub queued_nodes: Vec<String>,
}

/// Complete read-only graph diagnostics snapshot for live inspection and metrics export.
#[derive(Debug, Clone)]
pub struct GraphDiagnosticsSnapshot {
    pub state: State,
    pub uptime_us: i64,
    pub stats_level: StatsLevel,
    pub trace_capacity: usize,
    pub max_queued_packets: usize,
    pub total_queued_packets: usize,
    pub total_queued_bytes: u64,
    pub paused: bool,
    pub last_error: Option<String>,
    pub e2e: E2eDiagnosticsSnapshot,
    pub nodes: Vec<NodeDiagnosticsSnapshot>,
    pub edges: Vec<EdgeDiagnosticsSnapshot>,
    pub executors: Vec<ExecutorDiagnosticsSnapshot>,
    pub counters: Vec<(String, i64)>,
}
