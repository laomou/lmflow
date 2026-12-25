//! Host output subscriptions: poller queues, observers, timestamp bounds, and terminal state.
//!
//! A graph edge has exactly one `OutputSubscription`.  It owns the complete host-side
//! subscription contract so dispatch, backpressure, bounds, reset, and teardown do not
//! each reinterpret a separate slice of that state.  The public `Poller` handle in
//! `poller.rs` is only a blocking/typed-event adapter over this module.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::packet::Packet;
use crate::runtime;
use crate::status::{Error, Result};
use crate::time::Instant;
use crate::timestamp::Timestamp;

use super::{BackpressureStats, Edge, EdgeId, GraphInner, PacketBatch};

pub(super) struct PollerInner {
    pub(super) edge: EdgeId,
    pub(super) edge_name: String,
    pub(super) queue: Mutex<VecDeque<Packet>>,
    pub(super) closed: AtomicBool,
    /// Set when close intent wins. Data already in flight may not be appended after the
    /// terminal event; the terminal `Done` packet itself is still accepted.
    pub(super) accepting_data: AtomicBool,
    pub(super) capacity: Option<usize>,
    pub(super) overflow: PollerOverflow,
    /// `Block` 等宿主腾位的上界；`None` = 无上界。
    pub(super) block_timeout: Option<Duration>,
    pub(super) dropped: AtomicU64,
    pub(super) block_backpressure: BackpressureStats,
    pub(super) active: AtomicBool,
    pub(super) observe_timestamp_bounds: bool,
}

#[cfg(test)]
thread_local! {
    /// Test seam: runs after `PollerInner::push` passes its unlocked check and before
    /// it acquires `self.queue` to commit an ordinary packet.
    static BEFORE_POLLER_PUSH_LOCK_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

impl PollerInner {
    fn rejects_ordinary_data(&self, graph: &GraphInner) -> bool {
        !self.accepting_data.load(Ordering::SeqCst)
            || graph.shared.is_cancelled()
            || graph.shared.has_error()
    }

    pub(super) fn push(&self, graph: &GraphInner, packet: Packet) -> bool {
        self.push_owned(graph, packet).is_ok()
    }

    /// Push `packet` into this poller queue without dropping a rejected packet
    /// inside `push_owned`: returning `Err(packet)` lets the caller defer foreign
    /// payload destructors until outer guards (such as input ingress) are released.
    pub(super) fn push_owned(
        &self,
        graph: &GraphInner,
        packet: Packet,
    ) -> std::result::Result<(), Packet> {
        let mut deadline: Option<Instant> = None;
        let mut blocked = false;
        let is_done = is_done_event(&packet);
        loop {
            if !self.active.load(Ordering::SeqCst) {
                if blocked {
                    self.finish_block(graph, false);
                }
                return Err(packet);
            }
            if !is_done && self.rejects_ordinary_data(graph) {
                if blocked {
                    self.finish_block(graph, false);
                }
                return Err(packet);
            }
            #[cfg(test)]
            if !is_done {
                BEFORE_POLLER_PUSH_LOCK_HOOK.with(|hook| {
                    if let Some(hook) = hook.borrow_mut().take() {
                        hook();
                    }
                });
            }
            let before = graph.activity_gen();
            let mut queue = self.queue.lock().expect("poller lock poisoned");
            if !self.active.load(Ordering::SeqCst) {
                drop(queue);
                if blocked {
                    self.finish_block(graph, false);
                }
                return Err(packet);
            }
            if !is_done && self.rejects_ordinary_data(graph) {
                drop(queue);
                if blocked {
                    self.finish_block(graph, false);
                }
                return Err(packet);
            }
            let full = self
                .capacity
                .is_some_and(|capacity| queue.len() >= capacity);
            if !full {
                graph.shared.on_enqueue(packet.byte_size());
                queue.push_back(packet);
                drop(queue);
                if blocked {
                    self.finish_block(graph, true);
                }
                return Ok(());
            }
            match self.overflow {
                PollerOverflow::Block => {
                    let queued = queue.len();
                    drop(queue);
                    if !blocked {
                        blocked = true;
                        self.begin_block(graph, queued);
                    }
                    if !self.active.load(Ordering::SeqCst)
                        || (!self.accepting_data.load(Ordering::SeqCst) && !is_done)
                        || graph.shared.is_cancelled()
                        || graph.shared.has_error()
                    {
                        self.finish_block(graph, false);
                        return Err(packet);
                    }
                    if let Some(limit) = self.block_timeout {
                        if deadline.is_none() {
                            deadline = super::deadline_after(limit);
                        }
                        if let Some(at) = deadline {
                            if Instant::now() >= at {
                                self.finish_block(graph, false);
                                graph.shared.record_error(Error::Kernel(format!(
                                    "poller on output port `{}`: blocked for {:?} waiting for the \
                                     host to free a slot (capacity {}, queued {}). `PollerOverflow::Block` \
                                     requires a host that drains the poller *concurrently*; a host \
                                     that sends/waits first and drains afterwards will deadlock, \
                                     because the producer parks inside dispatch and never reaches \
                                     `poller.next()`. Use `Latest`/`DropOldest`/`DropNewest`, raise \
                                     the capacity, drain from another thread, or set \
                                     `PollerOptions::with_block_timeout(None)` if you are certain a \
                                     concurrent drainer exists.",
                                    self.edge_name,
                                    limit,
                                    self.capacity.unwrap_or(0),
                                    queued,
                                )));
                                return Err(packet);
                            }
                        }
                    }
                    graph.wait_activity_since(before, Duration::from_millis(100));
                }
                PollerOverflow::DropOldest => {
                    let evicted = queue.pop_front();
                    let dropped = if let Some(old) = &evicted {
                        graph.shared.on_dequeue(old.byte_size());
                        1
                    } else {
                        0
                    };
                    graph.shared.on_enqueue(packet.byte_size());
                    queue.push_back(packet);
                    let queued = queue.len();
                    drop(queue);
                    // Payload destructors may reenter the engine (for example,
                    // Python releases the GIL-dependent ndarray reference here).
                    // Never run them while holding the poller queue lock.
                    drop(evicted);
                    if dropped != 0 {
                        let total = self.record_dropped(dropped);
                        self.log_dropped(total, queued);
                    }
                    return Ok(());
                }
                PollerOverflow::DropNewest => {
                    let queued = queue.len();
                    drop(queue);
                    let total = self.record_dropped(1);
                    self.log_dropped(total, queued);
                    return Err(packet);
                }
                PollerOverflow::Latest => {
                    let dropped = queue.len() as u64;
                    let mut evicted = Vec::with_capacity(queue.len());
                    while let Some(old) = queue.pop_front() {
                        graph.shared.on_dequeue(old.byte_size());
                        evicted.push(old);
                    }
                    graph.shared.on_enqueue(packet.byte_size());
                    queue.push_back(packet);
                    let queued = queue.len();
                    drop(queue);
                    drop(evicted);
                    if dropped != 0 {
                        let total = self.record_dropped(dropped);
                        self.log_dropped(total, queued);
                    }
                    return Ok(());
                }
            }
        }
    }

    pub(super) fn pop(&self, graph: &GraphInner) -> Option<Packet> {
        let packet = self.queue.lock().expect("poller lock poisoned").pop_front();
        if let Some(packet) = &packet {
            graph.shared.on_dequeue(packet.byte_size());
            graph.notify_activity();
        }
        packet
    }

    pub(super) fn is_empty(&self) -> bool {
        self.queue.lock().expect("poller lock poisoned").is_empty()
    }

    /// Seal the queue atomically with respect to an in-flight append. Checking the
    /// flag only before taking the queue lock would still allow a producer that
    /// passed the check to append data after the terminal event.
    pub(super) fn seal(&self) {
        let _queue = self.queue.lock().expect("poller lock poisoned");
        self.accepting_data.store(false, Ordering::SeqCst);
    }

    pub(super) fn clear(&self, graph: &GraphInner) {
        let mut queue = self.queue.lock().expect("poller lock poisoned");
        let discarded = std::mem::take(&mut *queue);
        for packet in &discarded {
            graph.shared.on_dequeue(packet.byte_size());
        }
        drop(queue);
        // A foreign payload destructor can call back into the graph or poller.
        // Release the queue lock before dropping the discarded packets.
        drop(discarded);
        graph.notify_activity();
    }

    fn begin_block(&self, graph: &GraphInner, queued: usize) {
        let Some(event) = self.block_backpressure.enter(graph.epoch_us()) else {
            return;
        };
        if event.is_power_of_two() {
            runtime::log_warn(&format!(
                "poller backpressure #{event}: output `{}` blocked (policy=Block, capacity={}, \
                 queued={queued}, timeout={}); waiting for the host to drain concurrently",
                self.edge_name,
                self.capacity.unwrap_or(0),
                self.block_timeout.map_or_else(
                    || "none".to_string(),
                    |timeout| format!("{}ms", timeout.as_millis())
                ),
            ));
        }
    }

    fn finish_block(&self, graph: &GraphInner, log_recovery: bool) {
        let Some((event, elapsed)) = self.block_backpressure.leave(graph.epoch_us()) else {
            return;
        };
        if log_recovery && event.is_power_of_two() {
            runtime::log_info(&format!(
                "poller backpressure #{event} cleared: output `{}` resumed after {elapsed}us",
                self.edge_name,
            ));
        }
    }

    fn record_dropped(&self, count: u64) -> u64 {
        let before = self.dropped.fetch_add(count, Ordering::Relaxed);
        before + count
    }

    fn log_dropped(&self, total: u64, queued: usize) {
        if total == 1 || total.is_power_of_two() {
            runtime::log_warn(&format!(
                "poller overflow: output `{}` policy={:?} capacity={} queued={queued} \
                 dropped_total={total}",
                self.edge_name,
                self.overflow,
                self.capacity.unwrap_or(0),
            ));
        }
    }
}

fn is_done_event(packet: &Packet) -> bool {
    packet.is_empty() && packet.timestamp() == Timestamp::done()
}

/// A bounded poller's behavior when its queue reaches capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollerOverflow {
    Block,
    DropOldest,
    DropNewest,
    Latest,
}

/// Options for [`Graph::add_poller_with_options`](crate::Graph::add_poller_with_options).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollerOptions {
    pub capacity: usize,
    pub overflow: PollerOverflow,
    /// `Block` 溢出策略下，等宿主腾出一个槽位的上界。`None` 表示无上界，
    /// 仅适用于宿主确定会在另一个线程持续排水的场景。
    pub block_timeout: Option<Duration>,
}

impl PollerOptions {
    /// `Block` 默认带 5 秒上界；有损策略下该字段无意义。
    pub fn new(capacity: usize, overflow: PollerOverflow) -> Self {
        Self {
            capacity,
            overflow,
            block_timeout: Some(Duration::from_secs(5)),
        }
    }

    /// 覆盖 `Block` 的等待上界。
    pub fn with_block_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.block_timeout = timeout;
        self
    }
}

/// 推模式订阅者。C 宿主给函数指针,Rust 宿主给闭包 —— 后者才是 Rust 侧的自然写法。
#[derive(Clone)]
pub(super) enum Observer {
    C {
        cb: unsafe extern "C" fn(*mut c_void, crate::ffi::LMFlowPacket),
        user: *mut c_void,
        observe_timestamp_bounds: bool,
    },
    Rust {
        callback: Arc<dyn Fn(&Packet) + Send + Sync>,
        observe_timestamp_bounds: bool,
    },
}

// 安全性:user 是宿主的不透明指针,引擎只原样回传。
unsafe impl Send for Observer {}

#[derive(Default)]
struct SubscriberRegistry {
    pollers: Vec<Arc<PollerInner>>,
    observers: Vec<Observer>,
    closed: bool,
}

struct SubscriberSnapshot {
    pollers: Vec<Arc<PollerInner>>,
    observers: Vec<Observer>,
}

/// The single owner of every host subscriber attached to one output edge.
pub(super) struct OutputSubscription {
    registry: Mutex<SubscriberRegistry>,
    last_published_bound: Mutex<Timestamp>,
    /// Fast path: ordinary data dispatch must not touch the bound/registry locks when
    /// no subscriber asked for timestamp-bound events.
    has_timestamp_bound_subscriber: AtomicBool,
}

impl OutputSubscription {
    pub(super) fn new() -> Self {
        Self {
            registry: Mutex::new(SubscriberRegistry::default()),
            last_published_bound: Mutex::new(Timestamp::unstarted()),
            has_timestamp_bound_subscriber: AtomicBool::new(false),
        }
    }

    fn refresh_timestamp_bound_subscriber(&self, registry: &SubscriberRegistry) {
        let interested = registry
            .pollers
            .iter()
            .any(|poller| poller.observe_timestamp_bounds)
            || registry.observers.iter().any(|observer| {
                matches!(
                    observer,
                    Observer::C {
                        observe_timestamp_bounds: true,
                        ..
                    } | Observer::Rust {
                        observe_timestamp_bounds: true,
                        ..
                    }
                )
            });
        self.has_timestamp_bound_subscriber
            .store(interested, Ordering::Relaxed);
    }

    pub(super) fn register_poller(&self, poller: Arc<PollerInner>) -> Result<()> {
        let mut registry = self.registry.lock().expect("subscriber lock poisoned");
        if registry.closed {
            return Err(Error::Closed);
        }
        if poller.observe_timestamp_bounds {
            self.has_timestamp_bound_subscriber
                .store(true, Ordering::Relaxed);
        }
        registry.pollers.push(poller);
        Ok(())
    }

    pub(super) fn unregister_poller(&self, poller: &Arc<PollerInner>) {
        let mut registry = self.registry.lock().expect("subscriber lock poisoned");
        registry
            .pollers
            .retain(|candidate| !Arc::ptr_eq(candidate, poller));
        self.refresh_timestamp_bound_subscriber(&registry);
    }

    pub(super) fn register_observer(&self, observer: Observer) -> Result<()> {
        let mut registry = self.registry.lock().expect("subscriber lock poisoned");
        if registry.closed {
            return Err(Error::Closed);
        }
        let observes_bounds = match &observer {
            Observer::C {
                observe_timestamp_bounds,
                ..
            }
            | Observer::Rust {
                observe_timestamp_bounds,
                ..
            } => *observe_timestamp_bounds,
        };
        if observes_bounds {
            self.has_timestamp_bound_subscriber
                .store(true, Ordering::Relaxed);
        }
        registry.observers.push(observer);
        Ok(())
    }

    /// Detach all observer objects for teardown. The caller drops them after every
    /// engine lock has been released.
    pub(super) fn take_observers(&self) -> Vec<Observer> {
        let mut registry = self.registry.lock().expect("subscriber lock poisoned");
        let observers = std::mem::take(&mut registry.observers);
        self.refresh_timestamp_bound_subscriber(&registry);
        observers
    }

    pub(super) fn has_timestamp_bound_subscriber(&self) -> bool {
        self.has_timestamp_bound_subscriber.load(Ordering::Relaxed)
    }

    pub(super) fn pollers(&self) -> Vec<Arc<PollerInner>> {
        self.registry
            .lock()
            .expect("subscriber lock poisoned")
            .pollers
            .clone()
    }

    fn snapshot(&self) -> Option<SubscriberSnapshot> {
        let registry = self.registry.lock().expect("subscriber lock poisoned");
        if registry.closed {
            return None;
        }
        Some(SubscriberSnapshot {
            pollers: registry.pollers.clone(),
            observers: registry.observers.clone(),
        })
    }

    /// Validate one output batch without changing its timestamp history. Multi-output
    /// flushes use this to preflight every sibling before publishing any of them. This
    /// runs in every build mode so Release cannot dispatch data behind a published bound.
    pub(super) fn validate_output_monotonic(
        &self,
        edge: &Edge,
        packets: &[Packet],
    ) -> std::result::Result<Option<Timestamp>, String> {
        if packets.is_empty() {
            return Ok(None);
        }
        // Keep the nested lock order consistent with advance_published_bound:
        // last_published_bound is always acquired before last_sent.
        let published = *self
            .last_published_bound
            .lock()
            .expect("published-bound lock poisoned");
        let last = *edge.last_sent.lock().expect("timestamp lock poisoned");
        let mut previous = last;
        for packet in packets {
            let timestamp = packet.timestamp();
            if timestamp < published {
                return Err(format!(
                    "internal edge `{}` emitted timestamp {} behind published bound {}",
                    edge.name, timestamp, published
                ));
            }
            if previous != Timestamp::unset() && timestamp < previous {
                return Err(format!(
                    "internal edge `{}` timestamps must be monotonic: previous {}, this one {}",
                    edge.name, previous, timestamp
                ));
            }
            previous = timestamp;
        }
        Ok(Some(previous))
    }

    /// Commit timestamp history only after every output batch in a flush has passed
    /// preflight. The caller serializes flushes for the producing node.
    pub(super) fn commit_output_monotonic(&self, edge: &Edge, timestamp: Timestamp) {
        *edge.last_sent.lock().expect("timestamp lock poisoned") = timestamp;
    }

    #[cfg(test)]
    pub(super) fn check_output_monotonic(
        &self,
        edge: &Edge,
        packets: &[Packet],
    ) -> std::result::Result<(), String> {
        if let Some(timestamp) = self.validate_output_monotonic(edge, packets)? {
            self.commit_output_monotonic(edge, timestamp);
        }
        Ok(())
    }

    /// Advance published-bound history. Lower or duplicate bounds retain the
    /// existing ignore behavior. In every build mode, an advancing bound must not
    /// contradict data already emitted on the same edge.
    pub(super) fn advance_published_bound(
        &self,
        edge: &Edge,
        bound: Timestamp,
    ) -> std::result::Result<bool, String> {
        let mut last = self
            .last_published_bound
            .lock()
            .expect("published-bound lock poisoned");
        if bound <= *last {
            return Ok(false);
        }
        let last_sent = *edge.last_sent.lock().expect("timestamp lock poisoned");
        if last_sent != Timestamp::unset() && bound < last_sent {
            return Err(format!(
                "internal edge `{}` published bound {} precedes last data timestamp {}",
                edge.name, bound, last_sent
            ));
        }
        *last = bound;
        Ok(true)
    }

    fn record_bound_error(graph: &GraphInner, message: String) {
        graph.shared.record_error(Error::Kernel(message));
        graph.notify_activity();
    }

    /// Dispatch one batch to all pollers and observers. Registry locks are released
    /// before a blocking push or any host callback; snapshots keep registration and
    /// teardown independent from the actual host work.
    pub(super) fn dispatch_host(
        &self,
        graph: &GraphInner,
        edge_id: EdgeId,
        packets: &mut PacketBatch<'_>,
        can_move: bool,
    ) {
        let Some(snapshot) = self.snapshot() else {
            return;
        };
        // Transfer ownership directly into the final poller when no internal
        // consumers or host observers still need to read `packets`. That drops
        // the producer's reference before `queue` unlocks and before `notify_activity`
        // wakes the host, preventing silent CoW in `make_mutable`.
        let move_into_last_poller = can_move && snapshot.observers.is_empty();
        let last_poller = snapshot.pollers.len().saturating_sub(1);
        let mut any = false;
        for (idx, poller) in snapshot.pollers.iter().enumerate() {
            if move_into_last_poller && idx == last_poller {
                match packets {
                    PacketBatch::One(slot) => {
                        if let Some(packet) = slot.take() {
                            match poller.push_owned(graph, packet) {
                                Ok(()) => any = true,
                                Err(rejected) => **slot = Some(rejected),
                            }
                        }
                    }
                    PacketBatch::Many(vec) => {
                        let mut rejected = Vec::new();
                        for packet in vec.drain(..) {
                            match poller.push_owned(graph, packet) {
                                Ok(()) => any = true,
                                Err(packet) => rejected.push(packet),
                            }
                        }
                        // Preserve vec's heap allocation for staging reuse; any rejected
                        // packets will be dropped outside locks by the caller.
                        vec.extend(rejected);
                    }
                }
            } else {
                for packet in packets.as_slice() {
                    any |= poller.push(graph, packet.clone());
                }
            }
        }
        if any {
            graph.notify_activity();
        }

        'dispatch: for observer in &snapshot.observers {
            for packet in packets.as_slice() {
                if !self.invoke_observer(graph, edge_id, observer, packet) {
                    break 'dispatch;
                }
            }
        }
    }

    /// Invoke one observer without letting a safe-Rust callback unwind through
    /// scheduler internals. A panic is a fatal graph error, but dispatch must
    /// still return normally so reservations and invocation slots are released.
    fn invoke_observer(
        &self,
        graph: &GraphInner,
        edge_id: EdgeId,
        observer: &Observer,
        packet: &Packet,
    ) -> bool {
        let Some(_admission) = graph.host_signal.enter() else {
            return true;
        };
        runtime::with_graph_callback(graph.shared.graph_id(), || match observer {
            Observer::C { cb, user, .. } => {
                let ffi = crate::ffi::borrow_packet(packet);
                unsafe { cb(*user, ffi) };
                true
            }
            Observer::Rust { callback, .. } => {
                match catch_unwind(AssertUnwindSafe(|| callback(packet))) {
                    Ok(()) => true,
                    Err(payload) => {
                        let message = payload
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| payload.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "non-string panic payload".to_owned());
                        graph.shared.record_error(Error::Kernel(format!(
                            "Rust observer panicked on edge `{}`: {message}",
                            graph.edges[edge_id].name
                        )));
                        graph.notify_activity();
                        graph.request_wakeup();
                        false
                    }
                }
            }
        })
    }

    fn push_bound(
        &self,
        graph: &GraphInner,
        edge_id: EdgeId,
        snapshot: &SubscriberSnapshot,
        event: &Packet,
    ) {
        let mut any = false;
        for poller in &snapshot.pollers {
            if poller.observe_timestamp_bounds {
                any |= poller.push(graph, event.clone());
            }
        }
        if any {
            graph.notify_activity();
        }
        for observer in &snapshot.observers {
            let subscribed = match observer {
                Observer::C {
                    observe_timestamp_bounds,
                    ..
                }
                | Observer::Rust {
                    observe_timestamp_bounds,
                    ..
                } => *observe_timestamp_bounds,
            };
            if subscribed && !self.invoke_observer(graph, edge_id, observer, event) {
                break;
            }
        }
    }

    /// Publish a monotonically advancing timestamp bound to explicit subscribers.
    /// Events are empty packets whose timestamp is the new bound; ordinary
    /// subscribers never receive them.
    pub(super) fn publish_bound(&self, graph: &GraphInner, edge_id: EdgeId, bound: Timestamp) {
        if !self.has_timestamp_bound_subscriber() {
            if let Err(message) = self.advance_published_bound(&graph.edges[edge_id], bound) {
                Self::record_bound_error(graph, message);
            }
            return;
        }
        match self.advance_published_bound(&graph.edges[edge_id], bound) {
            Ok(true) => {}
            Ok(false) => return,
            Err(message) => {
                Self::record_bound_error(graph, message);
                return;
            }
        }
        let Some(snapshot) = self.snapshot() else {
            return;
        };
        self.push_bound(graph, edge_id, &snapshot, &Packet::empty().at(bound));
    }

    /// Commit terminal state exactly once: reject late data, publish `Done`, then
    /// latch every poller closed. Buffered packets remain readable before EOF.
    pub(super) fn close(&self, graph: &GraphInner, edge_id: EdgeId) {
        let snapshot = {
            let mut registry = self.registry.lock().expect("subscriber lock poisoned");
            if registry.closed {
                return;
            }
            registry.closed = true;
            for poller in &registry.pollers {
                poller.seal();
            }
            SubscriberSnapshot {
                pollers: registry.pollers.clone(),
                observers: registry.observers.clone(),
            }
        };

        // Wake any producer blocked on PollerOverflow::Block immediately after sealing,
        // before publishing Done or invoking host observers.
        graph.notify_activity();
        match self.advance_published_bound(&graph.edges[edge_id], Timestamp::done()) {
            Ok(true) => {
                self.push_bound(
                    graph,
                    edge_id,
                    &snapshot,
                    &Packet::empty().at(Timestamp::done()),
                );
            }
            Ok(false) => {}
            Err(message) => {
                Self::record_bound_error(graph, message);
            }
        }
        for poller in &snapshot.pollers {
            poller.closed.store(true, Ordering::SeqCst);
        }
        graph.notify_activity();
        graph.request_wakeup();
    }

    /// Restart the same subscription registry for another graph run. Observer and
    /// poller handles remain valid; queues and terminal/bound state are reset.
    pub(super) fn reset(&self, graph: &GraphInner) {
        *self
            .last_published_bound
            .lock()
            .expect("published-bound lock poisoned") = Timestamp::unstarted();
        let pollers = {
            let mut registry = self.registry.lock().expect("subscriber lock poisoned");
            registry.closed = false;
            for poller in &registry.pollers {
                poller.accepting_data.store(true, Ordering::SeqCst);
                poller.closed.store(false, Ordering::SeqCst);
                poller.dropped.store(0, Ordering::Relaxed);
                poller.block_backpressure.reset();
            }
            registry.pollers.clone()
        };
        // Clearing a poller drops foreign payloads, whose destructors may reenter
        // graph introspection. Clone under the registry lock, then release it.
        for poller in pollers {
            poller.clear(graph);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Once;

    use super::*;
    use crate::{register_kernel, Graph, Kernel, KernelContract, KernelCtx};

    #[derive(Default)]
    struct TimestampFlagPassThrough;

    impl Kernel for TimestampFlagPassThrough {
        fn get_contract(contract: &mut KernelContract) {
            contract.input_any(0);
            contract.output_any(0);
        }

        fn process(&mut self, context: &mut KernelCtx) -> Result<()> {
            context.forward(0, 0)
        }
    }

    fn graph() -> Graph {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            register_kernel::<TimestampFlagPassThrough>("TimestampFlagPassThrough").unwrap();
        });
        Graph::from_yaml(
            "nodes:
  - { name: k, kernel: TimestampFlagPassThrough, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
",
        )
        .unwrap()
    }

    fn has_timestamp_bound_subscriber(graph: &Graph) -> bool {
        let edge = graph.inner.output_by_name["out"];
        graph.inner.edges[edge]
            .subscription
            .has_timestamp_bound_subscriber()
    }

    #[test]
    fn timestamp_bound_flag_tracks_last_poller() {
        let graph = graph();
        assert!(!has_timestamp_bound_subscriber(&graph));

        let ordinary = graph.add_poller("out").unwrap();
        assert!(!has_timestamp_bound_subscriber(&graph));

        let timestamp = graph.add_poller_with_timestamp_bounds("out").unwrap();
        assert!(has_timestamp_bound_subscriber(&graph));
        drop(ordinary);
        assert!(has_timestamp_bound_subscriber(&graph));
        drop(timestamp);
        assert!(!has_timestamp_bound_subscriber(&graph));
    }

    #[test]
    fn timestamp_bound_flag_preserves_other_pollers_and_observers() {
        let graph = graph();
        let first = graph.add_poller_with_timestamp_bounds("out").unwrap();
        let second = graph.add_poller_with_timestamp_bounds("out").unwrap();
        drop(first);
        assert!(has_timestamp_bound_subscriber(&graph));
        drop(second);
        assert!(!has_timestamp_bound_subscriber(&graph));

        graph.observe_with_timestamp_bounds("out", |_| {}).unwrap();
        assert!(has_timestamp_bound_subscriber(&graph));
        let timestamp = graph.add_poller_with_timestamp_bounds("out").unwrap();
        drop(timestamp);
        assert!(has_timestamp_bound_subscriber(&graph));
    }

    #[test]
    fn close_rejects_late_data_and_publishes_one_terminal_event() {
        let graph = graph();
        let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
        let edge = graph.inner.output_by_name["out"];
        let inner = graph.inner.edges[edge].subscription.pollers()[0].clone();

        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);
        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);
        assert!(!inner.push(&graph.inner, Packet::from_i64(99)));
        assert_eq!(poller.dropped_count(), 0);
        match poller.next_event() {
            Some(crate::OutputEvent::Done) => {}
            event => panic!("expected Done event, got {event:?}"),
        }
        assert!(poller.next_event().is_none());
    }

    #[test]
    fn close_drains_buffered_data_before_the_terminal_event() {
        let graph = graph();
        let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
        let edge = graph.inner.output_by_name["out"];
        let inner = graph.inner.edges[edge].subscription.pollers()[0].clone();
        assert!(inner.push(&graph.inner, Packet::from_i64(1)));
        assert!(inner.push(&graph.inner, Packet::from_i64(2)));

        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);

        for expected in [1, 2] {
            match poller.next_event() {
                Some(crate::OutputEvent::Packet(packet)) => {
                    assert_eq!(packet.as_i64(), Some(expected));
                }
                event => panic!("expected Packet({expected}), got {event:?}"),
            }
        }
        assert!(matches!(
            poller.next_event(),
            Some(crate::OutputEvent::Done)
        ));
        assert!(poller.next_event().is_none());
    }

    #[test]
    fn closed_subscription_rejects_new_pollers_and_observers() {
        let graph = graph();
        let edge = graph.inner.output_by_name["out"];
        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);

        assert!(matches!(graph.add_poller("out"), Err(Error::Closed)));
        assert!(matches!(graph.observe("out", |_| {}), Err(Error::Closed)));
    }

    #[test]
    fn reset_preserves_handles_and_clears_terminal_and_queue_state() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;

        let graph = graph();
        let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
        let edge = graph.inner.output_by_name["out"];
        let inner = graph.inner.edges[edge].subscription.pollers()[0].clone();
        let done_callbacks = Arc::new(AtomicUsize::new(0));
        let observed = done_callbacks.clone();
        graph
            .observe_with_timestamp_bounds("out", move |packet| {
                if packet.timestamp() == Timestamp::done() {
                    observed.fetch_add(1, Ordering::SeqCst);
                }
            })
            .unwrap();

        assert!(inner.push(&graph.inner, Packet::from_i64(7)));
        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);
        assert_eq!(done_callbacks.load(Ordering::SeqCst), 1);

        graph.inner.edges[edge].subscription.reset(&graph.inner);
        assert!(!poller.is_closed());
        assert!(poller.try_next_event().is_none());
        assert!(inner.push(&graph.inner, Packet::from_i64(8)));
        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);

        assert_eq!(done_callbacks.load(Ordering::SeqCst), 2);
        match poller.next_event() {
            Some(crate::OutputEvent::Packet(packet)) => assert_eq!(packet.as_i64(), Some(8)),
            event => panic!("expected Packet(8), got {event:?}"),
        }
        assert!(matches!(
            poller.next_event(),
            Some(crate::OutputEvent::Done)
        ));
    }

    #[test]
    fn observer_dispatch_does_not_hold_the_registry_lock() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let graph = graph();
        let edge = graph.inner.output_by_name["out"];
        let registered = Arc::new(AtomicBool::new(false));
        let registrar = Graph {
            inner: graph.inner.clone(),
            _owner: None,
        };
        let result = registered.clone();
        graph
            .observe("out", move |_| {
                result.store(registrar.add_poller("out").is_ok(), Ordering::SeqCst);
            })
            .unwrap();

        let mut pkt = Some(Packet::from_i64(1));
        graph.inner.edges[edge].subscription.dispatch_host(
            &graph.inner,
            edge,
            &mut PacketBatch::One(&mut pkt),
            true,
        );

        assert!(registered.load(Ordering::SeqCst));
    }

    #[test]
    fn close_unblocks_a_blocked_producer_and_latches_closed() {
        use std::thread;
        use std::time::{Duration, Instant};

        fn wait_until(mut ready: impl FnMut() -> bool) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !ready() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for subscription state"
                );
                thread::yield_now();
            }
        }

        let graph = graph();
        let poller = graph
            .add_poller_with_options(
                "out",
                PollerOptions::new(1, PollerOverflow::Block)
                    .with_block_timeout(Some(Duration::MAX)),
            )
            .unwrap();
        let edge = graph.inner.output_by_name["out"];
        let inner = graph.inner.edges[edge].subscription.pollers()[0].clone();
        assert!(inner.push(&graph.inner, Packet::from_i64(1)));

        let producer = {
            let graph = graph.inner.clone();
            let inner = inner.clone();
            thread::spawn(move || inner.push(&graph, Packet::from_i64(2)))
        };
        wait_until(|| {
            inner
                .block_backpressure
                .snapshot(graph.inner.epoch_us())
                .blocked
        });

        let closer = {
            let graph = graph.inner.clone();
            thread::spawn(move || graph.edges[edge].subscription.close(&graph, edge))
        };
        wait_until(|| !inner.accepting_data.load(Ordering::SeqCst));
        assert!(!producer.join().unwrap());

        match poller.try_next_event() {
            Some(crate::OutputEvent::Packet(packet)) => assert_eq!(packet.as_i64(), Some(1)),
            event => panic!("expected buffered Packet(1), got {event:?}"),
        }
        wait_until(|| poller.is_closed());
        closer.join().unwrap();
        assert!(poller.try_next_event().is_none());
    }

    #[test]
    fn close_delivers_done_event_after_full_block_poller_drains() {
        use std::thread;
        use std::time::{Duration, Instant};

        let graph = graph();
        let edge = graph.inner.output_by_name["out"];
        let inner = Arc::new(PollerInner {
            edge,
            edge_name: "out".to_string(),
            queue: Default::default(),
            closed: AtomicBool::new(false),
            accepting_data: AtomicBool::new(true),
            capacity: Some(1),
            overflow: PollerOverflow::Block,
            block_timeout: Some(Duration::from_secs(5)),
            dropped: AtomicU64::new(0),
            block_backpressure: BackpressureStats::default(),
            active: AtomicBool::new(true),
            observe_timestamp_bounds: true,
        });
        graph.inner.edges[edge]
            .subscription
            .register_poller(inner.clone())
            .unwrap();
        assert!(inner.push(&graph.inner, Packet::from_i64(1).at(Timestamp(0))));

        let closer = {
            let graph = graph.inner.clone();
            thread::spawn(move || graph.edges[edge].subscription.close(&graph, edge))
        };

        let deadline = Instant::now() + Duration::from_secs(5);
        while !inner
            .block_backpressure
            .snapshot(graph.inner.epoch_us())
            .blocked
        {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for close() Done push to block on full poller"
            );
            thread::yield_now();
        }

        let first = inner
            .pop(&graph.inner)
            .expect("expected buffered Packet(1)");
        assert_eq!(first.as_i64(), Some(1));
        closer.join().unwrap();
        let done = inner
            .pop(&graph.inner)
            .expect("expected terminal Done packet");
        assert!(done.is_empty());
        assert_eq!(done.timestamp(), Timestamp::done());
        assert!(inner.pop(&graph.inner).is_none());
    }

    #[test]
    fn advancing_bound_behind_last_sent_is_rejected_in_every_build_mode() {
        let graph = graph();
        let edge = graph.inner.output_by_name["out"];
        let edge_state = &graph.inner.edges[edge];
        let subscription = &edge_state.subscription;
        *subscription.last_published_bound.lock().unwrap() = Timestamp(5);
        *edge_state.last_sent.lock().unwrap() = Timestamp(20);

        let error = subscription
            .advance_published_bound(edge_state, Timestamp(10))
            .unwrap_err();
        assert!(
            error.contains("published bound 10 precedes last data timestamp 20"),
            "{error}"
        );
        assert!(!subscription
            .advance_published_bound(edge_state, Timestamp(5))
            .unwrap());
        assert!(!subscription
            .advance_published_bound(edge_state, Timestamp(4))
            .unwrap());

        *edge_state.last_sent.lock().unwrap() = Timestamp(10);
        assert!(subscription
            .advance_published_bound(edge_state, Timestamp(10))
            .unwrap());
    }

    #[test]
    fn close_does_not_duplicate_done_event_when_called_twice() {
        use std::sync::atomic::AtomicUsize;

        let graph = graph();
        let poller = graph.add_poller_with_timestamp_bounds("out").unwrap();
        let observer_done = Arc::new(AtomicUsize::new(0));
        let seen = observer_done.clone();
        graph
            .observe_with_timestamp_bounds("out", move |packet| {
                if packet.timestamp() == Timestamp::done() {
                    seen.fetch_add(1, Ordering::SeqCst);
                }
            })
            .unwrap();

        let edge = graph.inner.output_by_name["out"];
        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);
        graph.inner.edges[edge]
            .subscription
            .close(&graph.inner, edge);

        assert_eq!(observer_done.load(Ordering::SeqCst), 1);
        assert!(matches!(
            poller.next_event(),
            Some(crate::OutputEvent::Done)
        ));
        assert!(poller.next_event().is_none());
    }

    #[test]
    fn graph_output_dispatch_racing_cancel_rejects_post_cancel_poller_append() {
        use std::sync::{mpsc, Mutex, Once};

        type HookSlot = Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>;
        static HOOK_STATE: Mutex<HookSlot> = Mutex::new(None);
        static REGISTER: Once = Once::new();

        #[derive(Default)]
        struct RaceOutProducer;
        impl crate::Kernel for RaceOutProducer {
            fn process(&mut self, cc: &mut crate::KernelCtx) -> Result<()> {
                let pkt = cc.input(0).expect("missing input 0").clone();
                if pkt.as_i64() == Some(2) {
                    if let Some((entered_tx, release_rx)) = HOOK_STATE.lock().unwrap().take() {
                        BEFORE_POLLER_PUSH_LOCK_HOOK.with(|slot| {
                            *slot.borrow_mut() = Some(Box::new(move || {
                                entered_tx.send(()).unwrap();
                                release_rx.recv().unwrap();
                            }));
                        });
                    }
                }
                cc.emit(0, pkt)
            }
        }
        REGISTER.call_once(|| {
            crate::register_kernel::<RaceOutProducer>("SubIssue507RaceOutProducer").unwrap();
        });

        // Test every ordinary-data path that reaches PollerInner::push without blocking:
        // unbounded (non-full), timestamp-bounds (preserving Done), and full DropOldest /
        // DropNewest / Latest (must not evict pre-cancel packet or increment dropped).
        #[derive(Clone, Copy)]
        enum Mode {
            Unbounded,
            BlockNonFull,
            TimestampBounds,
            Lossy(PollerOverflow),
        }

        for mode in [
            Mode::Unbounded,
            Mode::BlockNonFull,
            Mode::TimestampBounds,
            Mode::Lossy(PollerOverflow::DropOldest),
            Mode::Lossy(PollerOverflow::DropNewest),
            Mode::Lossy(PollerOverflow::Latest),
        ] {
            let graph = crate::Graph::from_yaml(
                r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: prod, kernel: SubIssue507RaceOutProducer, executor: pool, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
            )
            .unwrap();
            let poller = match mode {
                Mode::Unbounded => graph.add_poller("out").unwrap(),
                Mode::BlockNonFull => graph
                    .add_poller_with_options("out", PollerOptions::new(2, PollerOverflow::Block))
                    .unwrap(),
                Mode::TimestampBounds => graph.add_poller_with_timestamp_bounds("out").unwrap(),
                Mode::Lossy(overflow) => graph
                    .add_poller_with_options("out", PollerOptions::new(1, overflow))
                    .unwrap(),
            };
            // Observers run after pollers inside dispatch_host, so observing pkt1 proves pkt1
            // is already queued in `poller` without draining it.
            let (first_published_tx, first_published_rx) = mpsc::channel();
            graph
                .observe("out", move |pkt| {
                    if pkt.as_i64() == Some(1) {
                        let _ = first_published_tx.send(());
                    }
                })
                .unwrap();

            graph.start().unwrap();
            let input = graph.input("in").unwrap();
            input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
            first_published_rx
                .recv_timeout(Duration::from_secs(15))
                .expect("first packet was not published before cancel");

            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            *HOOK_STATE.lock().unwrap() = Some((entered_tx, release_rx));
            input.send(Packet::from_i64(2).at(Timestamp(1))).unwrap();

            entered_rx
                .recv_timeout(Duration::from_secs(15))
                .expect("worker dispatch did not reach PollerInner::push seam");
            graph.cancel();
            release_tx.send(()).unwrap();

            assert!(matches!(graph.wait_done(), Err(Error::Cancelled)));

            match mode {
                Mode::Unbounded | Mode::BlockNonFull => {
                    let first = poller
                        .next_result()
                        .unwrap()
                        .expect("pre-cancel packet must remain drainable");
                    assert_eq!(first.as_i64(), Some(1));
                    assert!(matches!(poller.next_result(), Err(Error::Cancelled)));
                }
                Mode::TimestampBounds => {
                    let first = poller
                        .next_event_timeout(Duration::from_secs(15))
                        .unwrap()
                        .expect("pre-cancel packet must remain drainable");
                    assert!(
                        matches!(first, crate::OutputEvent::Packet(p) if p.as_i64() == Some(1))
                    );
                    // Pre-cancel packet 1 advanced the published bound to Timestamp(1) before
                    // packet 2 reached the push seam; post-cancel packet 2 and Timestamp(2)
                    // must never appear, while terminal Done must still be preserved.
                    let bound = poller
                        .next_event_timeout(Duration::from_secs(15))
                        .unwrap()
                        .expect("pre-cancel timestamp bound must remain drainable");
                    assert!(
                        matches!(bound, crate::OutputEvent::TimestampBound(Timestamp(1))),
                        "unexpected event after pre-cancel packet: {bound:?}"
                    );
                    let done = poller
                        .next_event_timeout(Duration::from_secs(15))
                        .unwrap()
                        .expect("terminal Done event must be preserved");
                    assert!(
                        matches!(done, crate::OutputEvent::Done),
                        "expected Done after pre-cancel events, got: {done:?}"
                    );
                    assert!(matches!(poller.next_result(), Err(Error::Cancelled)));
                }
                Mode::Lossy(_) => {
                    assert_eq!(
                        poller.dropped_count(),
                        0,
                        "post-cancel rejection must not evict or count as overflow drop"
                    );
                    let first = poller
                        .next_result()
                        .unwrap()
                        .expect("pre-cancel packet must not be evicted by post-cancel push");
                    assert_eq!(first.as_i64(), Some(1));
                    assert!(matches!(poller.next_result(), Err(Error::Cancelled)));
                }
            }
        }
    }

    #[test]
    fn graph_output_dispatch_racing_error_rejects_post_error_poller_append() {
        use std::sync::{mpsc, Mutex, Once};

        type HookSlot = Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>;
        static HOOK_STATE: Mutex<HookSlot> = Mutex::new(None);
        static REGISTER: Once = Once::new();

        #[derive(Default)]
        struct RaceOutErrProducer;
        impl crate::Kernel for RaceOutErrProducer {
            fn process(&mut self, cc: &mut crate::KernelCtx) -> Result<()> {
                let pkt = cc.input(0).expect("missing input 0").clone();
                if pkt.as_i64() == Some(2) {
                    if let Some((entered_tx, release_rx)) = HOOK_STATE.lock().unwrap().take() {
                        BEFORE_POLLER_PUSH_LOCK_HOOK.with(|slot| {
                            *slot.borrow_mut() = Some(Box::new(move || {
                                entered_tx.send(()).unwrap();
                                release_rx.recv().unwrap();
                            }));
                        });
                    }
                }
                cc.emit(0, pkt)
            }
        }
        REGISTER.call_once(|| {
            crate::register_kernel::<RaceOutErrProducer>("SubIssue507RaceOutErrProducer").unwrap();
        });

        let graph = crate::Graph::from_yaml(
            r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: prod, kernel: SubIssue507RaceOutErrProducer, executor: pool, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
        )
        .unwrap();
        let poller = graph.add_poller("out").unwrap();
        let (first_tx, first_rx) = mpsc::channel();
        graph
            .observe("out", move |pkt| {
                if pkt.as_i64() == Some(1) {
                    let _ = first_tx.send(());
                }
            })
            .unwrap();

        graph.start().unwrap();
        let input = graph.input("in").unwrap();
        input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
        first_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("first packet was not published before error");

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *HOOK_STATE.lock().unwrap() = Some((entered_tx, release_rx));
        input.send(Packet::from_i64(2).at(Timestamp(1))).unwrap();

        entered_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("worker dispatch did not reach PollerInner::push seam");
        graph
            .inner
            .shared
            .record_error(Error::Kernel("injected fatal error".into()));
        release_tx.send(()).unwrap();

        let err = graph.wait_done().unwrap_err();
        assert!(
            matches!(err, Error::Kernel(ref msg) if msg.contains("injected fatal error")),
            "unexpected wait_done result: {err:?}"
        );
        let first = poller
            .next_result()
            .unwrap()
            .expect("pre-error packet must remain drainable");
        assert_eq!(first.as_i64(), Some(1));
        assert!(
            matches!(poller.next_result(), Err(Error::Kernel(ref msg)) if msg.contains("injected fatal error"))
        );
    }

    #[test]
    fn graph_input_poller_and_internal_consumer_both_reject_packet_after_cancel() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{mpsc, Once};

        static PROCESSED: AtomicUsize = AtomicUsize::new(0);
        static REGISTER: Once = Once::new();

        #[derive(Default)]
        struct CountingPassThrough;
        impl crate::Kernel for CountingPassThrough {
            fn process(&mut self, cc: &mut crate::KernelCtx) -> Result<()> {
                PROCESSED.fetch_add(1, Ordering::SeqCst);
                cc.forward(0, 0)
            }
        }
        REGISTER.call_once(|| {
            crate::register_kernel::<CountingPassThrough>("SubIssue507CountingPassThrough")
                .unwrap();
        });
        PROCESSED.store(0, Ordering::SeqCst);

        let graph = crate::Graph::from_yaml(
            r#"
executors: [{name: pool, type: ThreadPoolExecutor, num_threads: 1}]
nodes:
  - {name: pass, kernel: SubIssue507CountingPassThrough, executor: pool, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [in, out]
"#,
        )
        .unwrap();
        let in_poller = graph.add_poller("in").unwrap();
        let out_poller = graph.add_poller("out").unwrap();
        graph.start().unwrap();

        let input = graph.input("in").unwrap();
        input.send(Packet::from_i64(1).at(Timestamp(0))).unwrap();
        assert_eq!(
            out_poller
                .next_timeout(Duration::from_secs(15))
                .unwrap()
                .and_then(|p| p.as_i64()),
            Some(1)
        );
        assert_eq!(PROCESSED.load(Ordering::SeqCst), 1);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let sender_input = input;
        let sender = std::thread::spawn(move || {
            BEFORE_POLLER_PUSH_LOCK_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                }));
            });
            sender_input.send(Packet::from_i64(2).at(Timestamp(1)))
        });

        entered_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("input send did not reach PollerInner::push seam");
        graph.cancel();
        release_tx.send(()).unwrap();

        let _ = sender.join().unwrap();
        assert!(matches!(graph.wait_done(), Err(Error::Cancelled)));

        // Neither the internal consumer nor the graph-input Poller may accept packet 2
        // after cancellation; packet 1 already buffered in `in_poller` remains drainable.
        assert_eq!(PROCESSED.load(Ordering::SeqCst), 1);
        let first = in_poller
            .next_result()
            .unwrap()
            .expect("pre-cancel packet in graph-input poller must remain drainable");
        assert_eq!(first.as_i64(), Some(1));
        assert!(matches!(in_poller.next_result(), Err(Error::Cancelled)));
        assert!(matches!(out_poller.next_result(), Err(Error::Cancelled)));
    }
}
