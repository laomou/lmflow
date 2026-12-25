//! Pull-mode output adapter: blocking waits and typed events over `OutputSubscription`.
//!
//! Queueing, overflow policy, timestamp bounds, and terminal admission live in
//! `subscription.rs`; this file contains only the host-facing `Poller` handle.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::packet::Packet;
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

use super::subscription::PollerInner;
use super::{BackpressureStats, Graph, GraphInner, State};

pub use super::subscription::{PollerOptions, PollerOverflow};

/// 拉模式输出句柄。
pub struct Poller {
    graph: Arc<GraphInner>,
    inner: Arc<PollerInner>,
}

/// Explicit non-blocking poller result.
#[derive(Debug)]
pub enum PollerStatus {
    /// A packet was available and has been removed from the queue.
    Packet(Packet),
    /// The stream is live and its queue is currently empty.
    Pending,
    /// The stream has closed and all buffered packets have been drained.
    Closed,
}

/// A typed event from an output poller that observes timestamp bounds.
#[derive(Clone, Debug)]
pub enum OutputEvent {
    Packet(Packet),
    TimestampBound(Timestamp),
    Done,
}

impl Graph {
    pub fn add_poller(&self, port: &str) -> Result<Poller> {
        self.add_poller_inner(port, None, false)
    }

    /// Add an unbounded poller that also receives timestamp-bound events as empty packets.
    pub fn add_poller_with_timestamp_bounds(&self, port: &str) -> Result<Poller> {
        self.add_poller_inner(port, None, true)
    }

    pub fn add_poller_with_options(&self, port: &str, options: PollerOptions) -> Result<Poller> {
        if options.capacity == 0 {
            return Err(Error::InvalidArg(
                "poller capacity must be at least 1".into(),
            ));
        }
        if options.overflow == PollerOverflow::Latest && options.capacity != 1 {
            return Err(Error::InvalidArg(
                "poller overflow=latest requires capacity 1".into(),
            ));
        }
        self.add_poller_inner(port, Some(options), false)
    }

    fn add_poller_inner(
        &self,
        port: &str,
        options: Option<PollerOptions>,
        observe_timestamp_bounds: bool,
    ) -> Result<Poller> {
        let _registration = self.inner.try_registration("add_poller")?;
        let state = self.state();
        if state != State::Initialized {
            return Err(Error::State(format!(
                "add_poller must be called before start (current state {state:?})"
            )));
        }
        let edge =
            *self.inner.output_by_name.get(port).ok_or_else(|| {
                Error::NotFound(format!("graph output port `{port}` does not exist"))
            })?;
        let inner = Arc::new(PollerInner {
            edge,
            edge_name: port.to_string(),
            queue: Default::default(),
            closed: std::sync::atomic::AtomicBool::new(false),
            accepting_data: std::sync::atomic::AtomicBool::new(true),
            capacity: options.map(|options| options.capacity),
            overflow: options.map_or(PollerOverflow::Block, |options| options.overflow),
            block_timeout: options.and_then(|options| options.block_timeout),
            dropped: std::sync::atomic::AtomicU64::new(0),
            block_backpressure: BackpressureStats::default(),
            active: std::sync::atomic::AtomicBool::new(true),
            observe_timestamp_bounds,
        });
        self.inner.edges[edge]
            .subscription
            .register_poller(inner.clone())?;
        Ok(Poller {
            graph: self.inner.clone(),
            inner,
        })
    }
}

impl Poller {
    fn classify_event(packet: Packet) -> OutputEvent {
        if !packet.is_empty() {
            return OutputEvent::Packet(packet);
        }
        if packet.timestamp() == Timestamp::done() {
            OutputEvent::Done
        } else {
            OutputEvent::TimestampBound(packet.timestamp())
        }
    }

    fn closed_admission_error(&self, error: Error) -> Error {
        match error {
            Error::Closed => match self.graph.shared.termination_result() {
                Some(Err(error)) => error,
                _ => Error::Closed,
            },
            error => error,
        }
    }

    fn drain_after_final_close(&self) -> Result<Option<Packet>> {
        if let Some(packet) = self.inner.pop(&self.graph) {
            return Ok(Some(packet));
        }
        if let Some(result) = self.graph.shared.termination_result() {
            result?;
        }
        if self.inner.closed.load(Ordering::SeqCst) {
            Ok(None)
        } else {
            Err(Error::Closed)
        }
    }

    /// Get the next output as a typed packet, timestamp-bound, or done event.
    ///
    /// Use a poller created by [`Graph::add_poller_with_timestamp_bounds`] to receive all three
    /// variants. A normal poller only yields [`OutputEvent::Packet`] and ends with `None`.
    pub fn next_event(&self) -> Option<OutputEvent> {
        self.next().map(Self::classify_event)
    }

    /// Timed form of [`next_event`](Self::next_event).
    pub fn next_event_timeout(&self, timeout: std::time::Duration) -> Result<Option<OutputEvent>> {
        self.next_timeout(timeout)
            .map(|packet| packet.map(Self::classify_event))
    }

    /// Non-blocking form of [`next_event`](Self::next_event).
    pub fn try_next_event(&self) -> Option<OutputEvent> {
        self.try_next().map(Self::classify_event)
    }

    /// 取下一个包。等待期间会抽取并执行主线程任务。
    pub fn next(&self) -> Option<Packet> {
        self.next_deadline(None).ok().flatten()
    }

    pub fn next_result(&self) -> Result<Option<Packet>> {
        self.next_deadline(None)
    }

    /// 带超时：`Ok(Some)` 取到，`Ok(None)` 正常结束，`Err(Timeout)` 超时。
    /// 已发布的包排空后，取消或失败返回相应错误。
    pub fn next_timeout(&self, timeout: std::time::Duration) -> Result<Option<Packet>> {
        self.next_deadline(super::deadline_after(timeout))
    }

    fn next_deadline(&self, deadline: Option<crate::time::Instant>) -> Result<Option<Packet>> {
        // Keep the lease through pop, terminal checks, pumping, and condvar
        // waits. Reset drains it before clearing/repopulating the queue, making
        // the generation check atomic with consumption.
        let admission = match self.graph.admission() {
            Ok(admission) => admission,
            Err(Error::Closed) if self.graph.admission_final_closed() => {
                return self.drain_after_final_close();
            }
            Err(error) => return Err(self.closed_admission_error(error)),
        };
        loop {
            if !admission.is_current() {
                return Err(self.closed_admission_error(Error::Closed));
            }
            // Capture before checking the queue, closure, or delegated work so a
            // concurrent producer cannot notify just before we begin waiting.
            let before = self.graph.activity_gen();
            if let Some(packet) = self.inner.pop(&self.graph) {
                return Ok(Some(packet));
            }
            // Observe closure before terminal status: forced shutdown publishes
            // cancellation/error before closing the edge, and must not look like EOF.
            let closed = self.inner.closed.load(Ordering::SeqCst);
            if closed {
                // The producer may enqueue its last packet between the first pop
                // and closure. Re-pop after the latch so that packet is not lost.
                if let Some(packet) = self.inner.pop(&self.graph) {
                    return Ok(Some(packet));
                }
            }
            if let Some(result) = self.graph.shared.termination_result() {
                result?;
            }
            if closed {
                return Ok(None);
            }
            // Do not let a continuously ready delegated executor bypass timeout.
            if self.graph.remaining(deadline).is_none() {
                return Err(Error::Timeout);
            }
            if self.graph.pump_step() {
                continue;
            }
            match self.graph.remaining(deadline) {
                Some(duration) => self.graph.wait_activity_since(before, duration),
                None => return Err(Error::Timeout),
            }
        }
    }

    /// 非阻塞：仅看现有队列。
    pub fn try_next(&self) -> Option<Packet> {
        // Final graph destruction preserves already-published output for retained pollers.
        if self.graph.admission_final_closed() {
            return self.inner.pop(&self.graph);
        }
        // Option-only compatibility API: a transient closed gate has no current-run item.
        let Ok(admission) = self.graph.admission() else {
            return None;
        };
        if !admission.is_current() {
            return None;
        }
        self.inner.pop(&self.graph)
    }

    /// Compatibility non-blocking read. `Ok(None)` means either no packet is
    /// currently available or the stream is closed; use
    /// [`try_next_status`](Self::try_next_status) to distinguish these cases.
    pub fn try_next_result(&self) -> Result<Option<Packet>> {
        self.try_next_status().map(|status| match status {
            PollerStatus::Packet(packet) => Some(packet),
            PollerStatus::Pending | PollerStatus::Closed => None,
        })
    }

    /// Non-blocking read with an explicit distinction between a live empty queue
    /// and terminal EOF. Buffered packets are always returned before cancellation,
    /// error, or EOF. A cancellation/error claim is returned as `Err` only after
    /// the queue has been drained.
    pub fn try_next_status(&self) -> Result<PollerStatus> {
        let admission = match self.graph.admission() {
            Ok(admission) => admission,
            Err(Error::Closed) if self.graph.admission_final_closed() => {
                return self.drain_after_final_close().map(|packet| match packet {
                    Some(packet) => PollerStatus::Packet(packet),
                    None => PollerStatus::Closed,
                });
            }
            Err(error) => return Err(self.closed_admission_error(error)),
        };
        if !admission.is_current() {
            return Err(self.closed_admission_error(Error::Closed));
        }
        if let Some(packet) = self.inner.pop(&self.graph) {
            return Ok(PollerStatus::Packet(packet));
        }
        if self.inner.closed.load(Ordering::SeqCst) {
            // Re-pop after closure, then check the terminal status just as the
            // blocking reader does: buffered output precedes errors/cancellation.
            if let Some(packet) = self.inner.pop(&self.graph) {
                return Ok(PollerStatus::Packet(packet));
            }
        }
        if let Some(result) = self.graph.shared.termination_result() {
            result?;
        }
        if self.inner.closed.load(Ordering::SeqCst) {
            Ok(PollerStatus::Closed)
        } else {
            Ok(PollerStatus::Pending)
        }
    }

    /// 边是否已关闭 —— 即「**不会再有入队**」,**不等于**队列已排空。
    ///
    /// 单独用它判流结束会丢包:生产者可以在你读到 `false` 之后入队并关边。判流结束请用
    /// `next()` / `next_result()` 返回的 `Ok(None)`(它们已经包含了最终排空),
    /// [`try_next_status`](Self::try_next_status) 返回 [`PollerStatus::Closed`],
    /// 或者显式写成 `is_closed() && is_empty()` —— 顺序不能反,先观察到 closed
    /// 为真才能保证随后的 `is_empty()` 是权威的。
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }

    /// 队列当前是否为空。**不代表流结束** —— 见 [`is_closed`](Self::is_closed)。
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn dropped_count(&self) -> u64 {
        self.inner.dropped.load(Ordering::Relaxed)
    }

    pub fn backpressure_stats(&self) -> PollerBackpressureStatsSnapshot {
        let stats = self
            .inner
            .block_backpressure
            .snapshot(self.graph.epoch_us());
        PollerBackpressureStatsSnapshot {
            port_name: self.inner.edge_name.clone(),
            capacity: self.inner.capacity,
            overflow: self.inner.overflow,
            queued_packets: self.inner.queue.lock().expect("poller lock poisoned").len(),
            dropped_packets: self.inner.dropped.load(Ordering::Relaxed),
            blocked: stats.blocked,
            active_waiters: stats.active_waiters,
            blocked_for_us: stats.blocked_for_us,
            block_events: stats.block_events,
            total_blocked_us: stats.total_blocked_us,
        }
    }
}

impl Drop for Poller {
    fn drop(&mut self) {
        self.inner.active.store(false, Ordering::SeqCst);
        self.graph.edges[self.inner.edge]
            .subscription
            .unregister_poller(&self.inner);
        self.inner.clear(&self.graph);
        self.graph.notify_activity();
    }
}

impl std::fmt::Debug for Poller {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "Poller{{port:`{}`, pending:{}}}",
            self.graph.edges[self.inner.edge].name,
            self.inner
                .queue
                .lock()
                .map(|queue| queue.len())
                .unwrap_or(0)
        )
    }
}

#[derive(Debug, Clone)]
pub struct PollerBackpressureStatsSnapshot {
    pub port_name: String,
    pub capacity: Option<usize>,
    pub overflow: PollerOverflow,
    pub queued_packets: usize,
    pub dropped_packets: u64,
    pub blocked: bool,
    pub active_waiters: usize,
    pub blocked_for_us: u64,
    pub block_events: u64,
    pub total_blocked_us: u64,
}
