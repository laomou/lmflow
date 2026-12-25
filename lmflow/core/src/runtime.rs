//! 运行期共享设施:日志接收器、图级共享状态、C 字符串驻留。

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};

use crate::buffer_pool::BufferPool;
use crate::config::GraphConfig;
use crate::lifecycle::{CleanupPhase, CleanupReport, RunTermination};
use crate::status::Error;

// ---------------------------------------------------------------- 诊断字符串

/// Convert diagnostic text to a C string without silently discarding content.
///
/// C strings cannot contain embedded NUL bytes. Escape each one as the two visible
/// characters `\\0` so every diagnostic boundary preserves the original message.
pub(crate) fn diagnostic_cstring(value: &str) -> CString {
    CString::new(value.replace('\0', "\\0"))
        .expect("embedded NUL must be escaped before C string conversion")
}

// ---------------------------------------------------------------- 日志

pub const LOG_ERROR: i32 = 0;
pub const LOG_WARN: i32 = 1;
pub const LOG_INFO: i32 = 2;
pub const LOG_DEBUG: i32 = 3;

type LogFn = unsafe extern "C" fn(*mut c_void, i32, *const std::ffi::c_char);

thread_local! {
    /// 当前线程在各注册上嵌套执行日志回调的层数。回调内替换 sink 时只排除自己，
    /// 不能把其它注册的当前回调也算进旧注册，否则可能漏等另一个线程的分发。
    static LOG_CALLBACK_DEPTH: RefCell<HashMap<*const LogDispatches, usize>> =
        RefCell::new(HashMap::new());
}

/// 一次注册的日志分发计数。替换 sink 后,旧注册仍可能被已经快照它的 `log()` 使用,
/// 因此旧注册必须单独等待其活动分发归零,而不是粗暴地持锁调用回调。
#[derive(Default)]
struct LogDispatches {
    active: Mutex<usize>,
    idle: Condvar,
}

impl LogDispatches {
    fn enter(&self) {
        *self.active.lock().expect("log dispatch lock poisoned") += 1;
        let key = self as *const Self;
        LOG_CALLBACK_DEPTH.with(|depth| *depth.borrow_mut().entry(key).or_default() += 1);
    }

    fn leave(&self) {
        let key = self as *const Self;
        LOG_CALLBACK_DEPTH.with(|depth| {
            let mut depth = depth.borrow_mut();
            let current = depth.get_mut(&key).expect("log callback depth underflow");
            *current -= 1;
            if *current == 0 {
                depth.remove(&key);
            }
        });
        let mut active = self.active.lock().expect("log dispatch lock poisoned");
        *active -= 1;
        drop(active);
        self.idle.notify_all();
    }

    fn wait_for_quiescence(&self) {
        // 只排除当前线程在本注册上的回调栈,避免回调内注销自己时死锁。
        let key = self as *const Self;
        let current =
            LOG_CALLBACK_DEPTH.with(|depth| depth.borrow().get(&key).copied().unwrap_or(0));
        let mut active = self.active.lock().expect("log dispatch lock poisoned");
        while *active > current {
            active = self.idle.wait(active).expect("log dispatch lock poisoned");
        }
    }
}

struct DispatchGuard(Arc<LogDispatches>);

impl Drop for DispatchGuard {
    fn drop(&mut self) {
        self.0.leave();
    }
}

struct LogSink {
    cb: Option<LogFn>,
    user: *mut c_void,
    dispatches: Arc<LogDispatches>,
}

impl LogSink {
    fn new(cb: Option<LogFn>, user: *mut c_void) -> Self {
        Self {
            cb,
            user,
            dispatches: Arc::new(LogDispatches::default()),
        }
    }
}

// 安全性:user 是宿主提供的不透明指针,引擎只原样回传。
unsafe impl Send for LogSink {}

static LOG: LazyLock<Mutex<LogSink>> =
    LazyLock::new(|| Mutex::new(LogSink::new(None, std::ptr::null_mut())));

/// 是否装了 sink 的**无锁快路标志**。没装时(默认)`log()` 靠它直接返回,不必去抢
/// 那把进程级 `LOG` 互斥锁 —— 算子里的 `cc.Log` 可能是**每包**调用的,让默认零配置
/// 的用户每包抢一次全局锁是不能接受的。仅作快路提示,权威值仍在 `LOG` 里。
static LOG_SET: AtomicBool = AtomicBool::new(false);

/// 替换或清除日志回调,并等待使用旧 `(cb, user)` 的已开始分发全部结束。
///
/// 正常调用方返回后即可释放旧 `user`。若从日志回调内部调用,当前回调无法等待自身,
/// 此时只等待其他线程;调用方仍须保证 `user` 至少存活到当前回调返回。
pub fn set_log_callback(cb: Option<LogFn>, user: *mut c_void) {
    let previous = {
        let mut sink = LOG.lock().expect("log lock poisoned");
        let previous = std::mem::replace(&mut *sink, LogSink::new(cb, user));
        // 先改 sink 再放标志:置位后 log() 才会去读,故不会读到半成品。
        LOG_SET.store(cb.is_some(), Ordering::Release);
        previous
    };
    previous.dispatches.wait_for_quiescence();
}

/// 当前是否装了日志 sink。**给算子做「格式化之前先问一句」用** ——
/// `format!` 会堆分配,没人听的时候一分钱都不该花:
///
/// ```ignore
/// if lmflow::runtime::log_enabled() {
///     cc.log(LOG_DEBUG, &format!("frame {}", n));   // 只在真有 sink 时才格式化
/// }
/// ```
pub fn log_enabled() -> bool {
    LOG_SET.load(Ordering::Acquire)
}

/// 打一条日志。**调用时不得持有任何引擎内部锁**(见 flow.h 日志一节的承诺):
/// 回调可能去抢 GIL 或加宿主自己的锁,持锁调用会形成锁序环。
pub fn log(level: i32, msg: &str) {
    // 快路:没装 sink 就别碰那把全局锁(见 LOG_SET)。
    if !LOG_SET.load(Ordering::Acquire) {
        return;
    }
    let (cb, user, dispatches) = {
        let sink = LOG.lock().expect("log lock poisoned");
        let Some(cb) = sink.cb else {
            return;
        };
        // 必须在释放 LOG 前登记:否则替换者可能看到 active == 0 并提前返回,
        // 宿主随即可释放 user,而这条分发稍后才开始调用旧回调。
        sink.dispatches.enter();
        (cb, sink.user, Arc::clone(&sink.dispatches))
    };
    let _guard = DispatchGuard(dispatches);
    let c = diagnostic_cstring(msg);
    unsafe { cb(user, level, c.as_ptr()) };
}

pub fn log_warn(msg: &str) {
    log(LOG_WARN, msg);
}
pub fn log_info(msg: &str) {
    log(LOG_INFO, msg);
}

// ---------------------------------------------------------------- C 字符串驻留
//
// C ABI 里有不少返回 `const char*` 且「生命周期随 graph」的接口。
// 驻留后指针永久有效:CString 的堆缓冲不随容器搬移而失效。

#[derive(Default)]
pub struct CStrArena {
    map: Mutex<BTreeMap<String, CString>>,
}

impl CStrArena {
    /// 返回该字符串对应的、生命周期与本 arena 相同的 C 指针。
    pub fn intern(&self, s: &str) -> *const std::ffi::c_char {
        let mut m = self.map.lock().expect("string pool lock poisoned");
        let c = m
            .entry(s.to_string())
            .or_insert_with(|| CString::new(s).unwrap_or_default());
        c.as_ptr()
    }

    pub(crate) fn intern_diagnostic(&self, s: &str) -> *const std::ffi::c_char {
        let mut m = self.map.lock().expect("string pool lock poisoned");
        let c = m
            .entry(s.to_string())
            .or_insert_with(|| diagnostic_cstring(s));
        c.as_ptr()
    }
}

/// 线程局部的「最近一次错误」文本,供 `lmflow_last_error` 返回。
pub mod last_error {
    use std::cell::RefCell;
    use std::ffi::{c_char, CString};

    use super::diagnostic_cstring;

    thread_local! {
        static LAST: RefCell<CString> = RefCell::new(CString::default());
    }

    pub fn set(msg: &str) {
        let c = diagnostic_cstring(msg);
        LAST.with(|l| *l.borrow_mut() = c);
    }

    pub fn get() -> *const c_char {
        LAST.with(|l| l.borrow().as_ptr())
    }

    pub fn take() -> String {
        LAST.with(|l| l.borrow().to_string_lossy().into_owned())
    }
}

// ---------------------------------------------------------------- 图级共享状态

/// Process-wide identity for one built graph. It is deliberately independent from the
/// opaque C handle: callbacks need to answer "am I executing for this graph?" without
/// exposing another stable ABI token.
pub(crate) type GraphId = u64;

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// A stack rather than a single slot: a callback may synchronously run another graph,
    /// whose callback may in turn close either graph. Every ancestor must remain visible.
    static CALLBACK_GRAPH_IDS: RefCell<Vec<GraphId>> = const { RefCell::new(Vec::new()) };
}

struct CallbackGraphGuard;

impl Drop for CallbackGraphGuard {
    fn drop(&mut self) {
        CALLBACK_GRAPH_IDS.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

/// Allocate an identity before a C slot starts building, so create/get_contract callbacks
/// can already reject a reentrant close of the graph being constructed.
pub(crate) fn allocate_graph_id() -> GraphId {
    NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed)
}

/// Run a host callback with its graph identity installed for reentrant C ABI calls.
/// The previous stack is restored even when the callback unwinds.
pub(crate) fn with_graph_callback<T>(graph_id: GraphId, callback: impl FnOnce() -> T) -> T {
    CALLBACK_GRAPH_IDS.with(|stack| stack.borrow_mut().push(graph_id));
    let _guard = CallbackGraphGuard;
    callback()
}

#[cfg(test)]
pub(crate) fn current_graph_id() -> Option<GraphId> {
    CALLBACK_GRAPH_IDS.with(|stack| stack.borrow().last().copied())
}

/// True when `graph_id` is anywhere on the current callback stack, not only at its top.
pub(crate) fn is_graph_callback(graph_id: GraphId) -> bool {
    CALLBACK_GRAPH_IDS.with(|stack| stack.borrow().contains(&graph_id))
}

/// 关闭原因,与 `LMFlowTerminationKind` 一致。
pub const TERMINATION_NORMAL: i32 = 0;
pub const TERMINATION_ERROR: i32 = 1;
pub const TERMINATION_CANCELLED: i32 = 2;

#[derive(Default)]
struct TerminationState {
    primary: Option<RunTermination>,
    normal_closing: bool,
}

pub struct GraphShared {
    pub config: GraphConfig,
    pub(crate) buffer_pool: std::sync::Arc<BufferPool>,
    graph_id: GraphId,
    /// 首个错误(后续错误只记日志,不覆盖首因)
    error: Mutex<Option<Error>>,
    error_c: CStrArena,
    has_error: AtomicBool,
    cancelled: AtomicBool,
    /// The primary termination claim and the natural-close reservation share one
    /// lock so cancellation cannot pass a stale normal-close check before claiming.
    /// The immutable Normal claim is still published only at Terminated.
    termination: Mutex<TerminationState>,
    /// Run-wide reason frozen by the first EndRun callback. This is deliberately
    /// separate from the primary termination so later observer errors or a late
    /// cancellation can still determine the final result without rewriting the
    /// reason already observed by other EndRun callbacks.
    end_run_termination: Mutex<Option<RunTermination>>,
    /// Cleanup failures are retained separately from the primary termination.
    cleanup: Mutex<CleanupReport>,
    /// 全局水位统计
    total_queued: AtomicUsize,
    total_queued_bytes: AtomicU64,
    /// 算子自报计数器
    counters: Mutex<BTreeMap<String, i64>>,
    /// 逐次调用 trace 的有界事件环。`config.trace_capacity > 0` 时为 `Some`;`None` 时
    /// 热路径零开销(scheduler 连时钟都不读)。
    trace: Option<crate::trace::TraceRing>,
    pub strings: CStrArena,
}

impl GraphShared {
    pub fn new(config: GraphConfig) -> Self {
        Self::new_with_id(config, allocate_graph_id())
    }

    pub(crate) fn new_with_id(config: GraphConfig, graph_id: GraphId) -> Self {
        Self {
            graph_id,
            buffer_pool: std::sync::Arc::new(BufferPool::new(config.buffer_pool_max_bytes)),
            trace: (config.trace_capacity > 0)
                .then(|| crate::trace::TraceRing::new(config.trace_capacity)),
            config,
            error: Mutex::new(None),
            error_c: CStrArena::default(),
            has_error: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            termination: Mutex::new(TerminationState::default()),
            end_run_termination: Mutex::new(None),
            cleanup: Mutex::new(CleanupReport::default()),
            total_queued: AtomicUsize::new(0),
            total_queued_bytes: AtomicU64::new(0),
            counters: Mutex::new(BTreeMap::new()),
            strings: CStrArena::default(),
        }
    }

    /// Stable identity of the built graph, shared by every snapshot and context.
    #[inline]
    pub(crate) fn graph_id(&self) -> GraphId {
        self.graph_id
    }

    // ---- 错误 ----

    pub fn record_error(&self, e: Error) {
        let msg = e.to_string();
        let (_, claimed) = self.claim_termination_inner(RunTermination::Error(e));
        if claimed {
            // The primary error was published together with its termination claim.
            log(LOG_ERROR, &msg);
        } else {
            log(LOG_WARN, &format!("(subsequent error, ignored) {msg}"));
        }
    }

    /// 复位所有**运行期**状态,供图 reset 重跑用(`config` 等构建期数据不动)。
    /// `record_error` 只「首因生效、不覆盖」,没有反向清除路径 —— 这里补上,
    /// 否则 reset 后的图会带着上一轮的 error / cancelled 出生(start 立刻被挡回)。
    ///
    /// 只应在图**静止**时调用(Terminated + is_idle,见 `GraphInner::reset`),故用
    /// `&self` + 内部可变即可,无并发。
    pub fn reset_run_state(&self) {
        // Keep the same end_run -> termination -> error lock order used by snapshots/readers.
        *self
            .end_run_termination
            .lock()
            .expect("end_run lock poisoned") = None;
        *self.termination.lock().expect("termination lock poisoned") = TerminationState::default();
        *self.error.lock().expect("error lock poisoned") = None;
        self.has_error.store(false, Ordering::SeqCst);
        self.cancelled.store(false, Ordering::SeqCst);
        *self.cleanup.lock().expect("cleanup lock poisoned") = CleanupReport::default();
        self.total_queued.store(0, Ordering::Relaxed);
        self.total_queued_bytes.store(0, Ordering::Relaxed);
        // 算子自报计数器:新一轮从零计(诊断语义;要跨轮累计的宿主自己在算子里存)。
        self.counters.lock().expect("counter lock poisoned").clear();
        // trace 环:新一轮从零记(与计数器同语义)。容量与开关不变。
        if let Some(trace) = &self.trace {
            trace.clear();
        }
    }

    /// trace 是否开启(`config.trace_capacity > 0`)。热路径据此决定是否读时钟/记 span。
    #[inline]
    pub fn trace_enabled(&self) -> bool {
        self.trace.is_some()
    }

    /// 记一条 trace span(仅在开启时)。`node` 为节点索引,时间相对图 epoch,单位微秒。
    #[inline]
    pub fn record_trace(
        &self,
        node: u32,
        phase: crate::trace::TracePhase,
        start_us: i64,
        dur_us: i64,
        input_ts: i64,
    ) {
        if let Some(trace) = &self.trace {
            trace.record(node, phase, start_us, dur_us, input_ts);
        }
    }

    /// 当前 trace 环内容的快照(未开启时为空)。
    pub fn trace_snapshot(&self) -> Vec<crate::trace::TraceEvent> {
        self.trace
            .as_ref()
            .map(|t| t.snapshot())
            .unwrap_or_default()
    }

    pub fn has_error(&self) -> bool {
        self.has_error.load(Ordering::SeqCst)
    }

    pub fn first_error(&self) -> Option<Error> {
        // Lock order is always termination -> error. An Error claim publishes its
        // primary error before releasing the termination lock, so readers cannot
        // observe Error(A) from termination() and Error(B) from here.
        let termination = self.termination.lock().expect("termination lock poisoned");
        if let Some(RunTermination::Error(error)) = &termination.primary {
            return Some(error.clone());
        }
        drop(termination);
        self.error.lock().expect("error lock poisoned").clone()
    }

    /// 图级错误文本的 C 指针 —— 注意 `lmflow_last_error` 是线程局部的,
    /// 工作线程上算子的失败原因只能通过这里拿到。
    pub fn error_cstr(&self) -> *const std::ffi::c_char {
        let msg = self
            .first_error()
            .map(|e| e.to_string())
            .unwrap_or_default();
        self.error_c.intern_diagnostic(&msg)
    }

    // ---- 取消 ----

    /// Reserve the natural completion path before EndRun begins. The public
    /// termination snapshot is still unpublished until every output close callback
    /// has had a chance to report a primary error. The reservation shares the
    /// termination lock with cancellation, making the two transitions linearizable.
    pub fn begin_normal_close(&self) {
        self.termination
            .lock()
            .expect("termination lock poisoned")
            .normal_closing = true;
    }

    /// Record a cancellation request and attempt to claim termination. The
    /// request flag remains observable even when an earlier terminal claim wins.
    /// Once natural close has begun, cancellation is late and cannot replace the
    /// Normal result that will be published at lifecycle completion.
    pub fn cancel(&self) {
        self.cancel_with_hook(|| {});
    }

    fn cancel_with_hook(&self, after_check: impl FnOnce()) {
        let mut state = self.termination.lock().expect("termination lock poisoned");
        if state.normal_closing {
            return;
        }
        // Tests use this hook to pause inside the check/claim critical section.
        after_check();
        self.claim_termination_locked(&mut state, RunTermination::Cancelled);
    }

    /// Claim the run termination once. Later error/cancellation/normal claims are ignored.
    /// Error and its primary error text are published under the same lock.
    pub fn claim_termination(&self, termination: RunTermination) -> RunTermination {
        self.claim_termination_inner(termination).0
    }

    fn claim_termination_inner(&self, termination: RunTermination) -> (RunTermination, bool) {
        let mut state = self.termination.lock().expect("termination lock poisoned");
        self.claim_termination_locked(&mut state, termination)
    }

    fn claim_termination_locked(
        &self,
        state: &mut TerminationState,
        termination: RunTermination,
    ) -> (RunTermination, bool) {
        if matches!(&termination, RunTermination::Cancelled) {
            self.cancelled.store(true, Ordering::SeqCst);
        }
        if state.primary.is_none() {
            if let RunTermination::Error(error) = &termination {
                *self.error.lock().expect("error lock poisoned") = Some(error.clone());
                self.has_error.store(true, Ordering::SeqCst);
            }
            state.primary = Some(termination.clone());
            (
                state.primary.clone().expect("termination was just claimed"),
                true,
            )
        } else {
            (
                state.primary.clone().expect("termination was just claimed"),
                false,
            )
        }
    }

    pub fn termination(&self) -> Option<RunTermination> {
        self.termination
            .lock()
            .expect("termination lock poisoned")
            .primary
            .clone()
    }

    /// Freeze and return the run-wide reason observed by every EndRun callback.
    ///
    /// The first EndRun linearizes here. This snapshot is intentionally independent
    /// from the primary termination claim: output-close observers run after EndRun,
    /// so a later observer error or cancellation must still be able to determine the
    /// final wait result without rewriting reasons already observed by callbacks.
    pub fn end_run_termination(&self) -> RunTermination {
        let mut snapshot = self
            .end_run_termination
            .lock()
            .expect("end_run lock poisoned");
        if let Some(termination) = snapshot.as_ref() {
            return termination.clone();
        }

        let termination = self.termination().unwrap_or_else(|| {
            if self.is_cancelled() {
                RunTermination::Cancelled
            } else {
                RunTermination::Normal
            }
        });
        *snapshot = Some(termination.clone());
        termination
    }

    /// Result of the immutable termination claim. `None` means no claim has been
    /// published yet; later cancellation/errors must not rewrite an existing claim.
    pub fn termination_result(&self) -> Option<crate::Result<()>> {
        self.termination().map(|termination| match termination {
            RunTermination::Normal => Ok(()),
            RunTermination::Error(error) => Err(error),
            RunTermination::Cancelled => Err(Error::Cancelled),
        })
    }

    pub fn record_cleanup(
        &self,
        phase: CleanupPhase,
        node: Option<&str>,
        kernel: &str,
        error: Error,
    ) {
        self.cleanup
            .lock()
            .expect("cleanup lock poisoned")
            .record(phase, node, kernel, error);
    }

    pub fn cleanup_report(&self) -> CleanupReport {
        self.cleanup.lock().expect("cleanup lock poisoned").clone()
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// 算子 close 时应告知的原因,供其决定是否提交结果。
    pub fn termination_kind(&self) -> i32 {
        if let Some(termination) = self.termination() {
            return termination.termination_kind();
        }
        if self.is_cancelled() {
            TERMINATION_CANCELLED
        } else if self.has_error() {
            TERMINATION_ERROR
        } else {
            TERMINATION_NORMAL
        }
    }

    // ---- 全局水位 ----
    //
    // 这几个是**纯计数器**:除了自己被读回来跟阈值比一下(`over_watermark`),不承载任何
    // 「发布数据」的语义 —— 没有任何东西经由它们建立 happens-before。所以用 `Relaxed`。
    //
    // 这不是抠常数:`on_enqueue`/`on_dequeue` 是**每包每消费者**都要走的,一包就是 4 次
    // 原子 RMW。x86 上 `lock xadd` 与 ordering 无关,但 **aarch64 上 SeqCst 的 RMW 会生成
    // 带全屏障的 `ldaxr/stlxr`**,而 Android / iOS arm64 正是发布目标。
    //
    // ⚠ 全库其余的 SeqCst 都**审过并有意保留**:终止判定(`input_closed[i] && queue_len==0`
    // 这种两段式检查)、`has_error` / `cancelled` / `source_done` 的发布、执行器 stop 标志、
    // 边与 poller 的 closed —— 那些是真同步,降级会坏掉终止正确性。别顺手一起改。

    pub fn on_enqueue(&self, bytes: u64) {
        self.total_queued.fetch_add(1, Ordering::Relaxed);
        self.total_queued_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn on_dequeue(&self, bytes: u64) {
        // 用 saturating 语义,避免任何计数不平衡导致下溢回绕成天文数字
        let _ = self
            .total_queued
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
        let _ = self
            .total_queued_bytes
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(bytes))
            });
    }

    pub fn total_queued(&self) -> usize {
        self.total_queued.load(Ordering::Relaxed)
    }
    pub fn total_queued_bytes(&self) -> u64 {
        self.total_queued_bytes.load(Ordering::Relaxed)
    }

    /// 是否已触及全局水位。超限时把压力转化为**图输入口**背压(只在入口刹车不会
    /// 引入 diamond 死锁,见 docs/design.md §7.5)。
    ///
    /// 水位是**软阈值**:读的是 `Relaxed` 快照,故判定可能滞后一两个包 —— 这正是
    /// 「水位」该有的语义,不需要精确的那一瞬间。
    pub fn over_watermark(&self) -> bool {
        let c = &self.config;
        c.max_queued_packets > 0 && self.total_queued() >= c.max_queued_packets
    }

    // ---- 计数器 ----

    pub fn counter_add(&self, name: &str, delta: i64) {
        let mut m = self.counters.lock().expect("counter lock poisoned");
        *m.entry(name.to_string()).or_insert(0) += delta;
    }
    pub fn counter_value(&self, name: &str) -> i64 {
        self.counters
            .lock()
            .expect("counter lock poisoned")
            .get(name)
            .copied()
            .unwrap_or(0)
    }
    pub fn counter_names(&self) -> Vec<String> {
        self.counters
            .lock()
            .expect("counter lock poisoned")
            .keys()
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GraphConfig;

    fn shared() -> GraphShared {
        GraphShared::new(GraphConfig::from_yaml("nodes: []").unwrap())
    }

    #[test]
    fn callback_graph_scope_keeps_the_whole_stack() {
        let outer = allocate_graph_id();
        let inner = allocate_graph_id();
        assert_eq!(current_graph_id(), None);
        assert!(!is_graph_callback(outer));

        with_graph_callback(outer, || {
            assert_eq!(current_graph_id(), Some(outer));
            assert!(is_graph_callback(outer));
            with_graph_callback(inner, || {
                assert_eq!(current_graph_id(), Some(inner));
                assert!(is_graph_callback(outer));
                assert!(is_graph_callback(inner));
            });
            assert_eq!(current_graph_id(), Some(outer));
            assert!(!is_graph_callback(inner));
        });

        assert_eq!(current_graph_id(), None);
        assert!(!is_graph_callback(outer));
        assert!(!is_graph_callback(inner));
    }

    #[test]
    fn first_error_wins() {
        let s = shared();
        assert!(!s.has_error());
        s.record_error(Error::Kernel("first".into()));
        s.record_error(Error::Kernel("second".into()));
        assert!(s.has_error());
        // 首因不被覆盖 —— 后续错误往往是首因的连锁反应
        assert!(s.first_error().unwrap().to_string().contains("first"));
    }

    #[test]
    fn concurrent_error_claims_publish_one_primary_error() {
        use std::sync::{Arc, Barrier};

        const ITERATIONS: usize = if cfg!(miri) { 8 } else { 128 };
        for _ in 0..ITERATIONS {
            let shared = Arc::new(shared());
            let barrier = Arc::new(Barrier::new(3));
            let mut workers = Vec::new();
            for message in ["concurrent-alpha", "concurrent-beta"] {
                let shared = Arc::clone(&shared);
                let barrier = Arc::clone(&barrier);
                workers.push(std::thread::spawn(move || {
                    barrier.wait();
                    shared.record_error(Error::Kernel(message.into()));
                }));
            }
            barrier.wait();
            for worker in workers {
                worker.join().unwrap();
            }

            let primary = shared
                .first_error()
                .expect("error claim must publish primary");
            match shared
                .termination()
                .expect("error claim must publish termination")
            {
                RunTermination::Error(error) => {
                    assert_eq!(error.to_string(), primary.to_string());
                }
                other => panic!("expected error termination, got {other:?}"),
            }
            assert!(shared
                .termination_result()
                .is_some_and(|result| result.is_err()));
        }
    }

    #[test]
    fn termination_kind_uses_the_first_claimed_termination() {
        let s = shared();
        assert_eq!(s.termination_kind(), TERMINATION_NORMAL);
        s.record_error(Error::Kernel("x".into()));
        assert_eq!(s.termination_kind(), TERMINATION_ERROR);
        s.cancel();
        assert_eq!(
            s.termination_kind(),
            TERMINATION_ERROR,
            "late cancellation must not rewrite an already claimed error"
        );

        let cancelled = shared();
        cancelled.cancel();
        cancelled.record_error(Error::Kernel("later".into()));
        assert_eq!(cancelled.termination_kind(), TERMINATION_CANCELLED);
    }

    #[test]
    fn cancellation_check_and_claim_share_the_normal_close_lock() {
        use std::sync::{mpsc, Arc};
        use std::time::Duration;

        let shared = Arc::new(shared());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (close_started_tx, close_started_rx) = mpsc::channel();
        let (close_done_tx, close_done_rx) = mpsc::channel();

        let cancel_shared = Arc::clone(&shared);
        let cancel = std::thread::spawn(move || {
            cancel_shared.cancel_with_hook(|| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let close_shared = Arc::clone(&shared);
        let close = std::thread::spawn(move || {
            close_started_tx.send(()).unwrap();
            close_shared.begin_normal_close();
            close_done_tx.send(()).unwrap();
        });
        close_started_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        assert!(
            close_done_rx
                .recv_timeout(Duration::from_millis(250))
                .is_err(),
            "normal close must wait for the cancellation check/claim critical section"
        );

        release_tx.send(()).unwrap();
        cancel.join().unwrap();
        close.join().unwrap();
        assert_eq!(shared.termination(), Some(RunTermination::Cancelled));
        assert_eq!(shared.end_run_termination(), RunTermination::Cancelled);
        assert!(matches!(
            shared.termination_result(),
            Some(Err(Error::Cancelled))
        ));
    }

    #[test]
    fn normal_close_reservation_rejects_later_cancellation() {
        let shared = shared();
        shared.begin_normal_close();
        shared.cancel_with_hook(|| panic!("late cancellation passed the normal-close check"));

        assert!(!shared.is_cancelled());
        assert!(shared.termination().is_none());
        assert_eq!(shared.end_run_termination(), RunTermination::Normal);
        shared.claim_termination(RunTermination::Normal);
        assert_eq!(shared.termination_result(), Some(Ok(())));
    }

    #[test]
    fn cancellation_before_normal_close_reservation_wins() {
        let shared = shared();
        shared.cancel();
        shared.begin_normal_close();
        shared.claim_termination(RunTermination::Normal);

        assert_eq!(shared.termination(), Some(RunTermination::Cancelled));
        assert_eq!(shared.end_run_termination(), RunTermination::Cancelled);
        assert!(matches!(
            shared.termination_result(),
            Some(Err(Error::Cancelled))
        ));
    }

    #[test]
    fn end_run_snapshot_is_frozen_independently_of_final_termination() {
        let s = shared();
        assert_eq!(s.end_run_termination(), RunTermination::Normal);

        s.cancel();
        assert_eq!(s.end_run_termination(), RunTermination::Normal);
        assert_eq!(s.termination(), Some(RunTermination::Cancelled));

        s.reset_run_state();
        s.record_error(Error::Kernel("primary".into()));
        assert_eq!(
            s.end_run_termination(),
            RunTermination::Error(Error::Kernel("primary".into()))
        );
        s.cancel();
        assert_eq!(
            s.end_run_termination(),
            RunTermination::Error(Error::Kernel("primary".into()))
        );
    }

    #[test]
    fn end_run_snapshot_reset_allows_a_new_run_reason() {
        let s = shared();
        s.cancel();
        assert_eq!(s.end_run_termination(), RunTermination::Cancelled);

        s.reset_run_state();
        assert_eq!(s.end_run_termination(), RunTermination::Normal);

        s.reset_run_state();
        s.record_error(Error::Kernel("next-run".into()));
        assert_eq!(
            s.end_run_termination(),
            RunTermination::Error(Error::Kernel("next-run".into()))
        );
    }

    #[test]
    fn watermark_counts_packets_and_bytes() {
        let cfg = GraphConfig::from_yaml("nodes: []\nmax_queued_packets: 2").unwrap();
        let s = GraphShared::new(cfg);
        assert!(!s.over_watermark());
        s.on_enqueue(10);
        assert!(!s.over_watermark());
        s.on_enqueue(10);
        assert!(
            s.over_watermark(),
            "reaching the limit counts as over watermark"
        );
        s.on_dequeue(10);
        assert!(!s.over_watermark());
        assert_eq!(s.total_queued(), 1);
        assert_eq!(s.total_queued_bytes(), 10);
    }

    #[test]
    fn dequeue_never_underflows() {
        let s = shared();
        // 即使计数不平衡也不能回绕成天文数字(会让水位判断永久为真)
        s.on_dequeue(999);
        assert_eq!(s.total_queued(), 0);
        assert_eq!(s.total_queued_bytes(), 0);
    }

    #[test]
    fn counters_accumulate() {
        let s = shared();
        s.counter_add("frames", 1);
        s.counter_add("frames", 2);
        assert_eq!(s.counter_value("frames"), 3);
        assert_eq!(s.counter_value("nope"), 0);
        assert_eq!(s.counter_names(), vec!["frames".to_string()]);
    }

    #[test]
    fn interned_pointers_stay_valid_after_more_inserts() {
        let a = CStrArena::default();
        let p1 = a.intern("first");
        for i in 0..100 {
            a.intern(&format!("filler{i}"));
        }
        let s = unsafe { std::ffi::CStr::from_ptr(p1) };
        assert_eq!(
            s.to_str().unwrap(),
            "first",
            "interned pointer must stay valid after subsequent inserts"
        );
    }

    #[test]
    fn error_cstr_escapes_embedded_nul_bytes() {
        let s = shared();
        s.record_error(Error::Kernel("bad\0detail".into()));
        let ptr = s.error_cstr();
        assert!(!ptr.is_null());
        let text = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_str().unwrap();
        assert_eq!(text, "kernel failed: bad\\0detail");
    }
}
