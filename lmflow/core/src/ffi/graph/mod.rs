//! C ABI:图:生命周期、输入口、poller/observer、内省
//!
//! 由 [`super`](../index.html) 的分节拆出 —— 见 `ffi/mod.rs` 的模块头注释,
//! 那里定义了整层的约定(catch_unwind 包裹、last_error、空指针检查、布局钉死)。
#![allow(clippy::missing_safety_doc)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::graph::{Graph, Poller, State};
use crate::runtime;
use crate::status::Error;

use super::*;

mod diagnostics;
mod input_poller;
mod lifecycle;
mod observer;

pub use diagnostics::*;
pub use input_poller::*;
pub use lifecycle::*;
pub use observer::*;

/// `lmflow_graph_new` 先返回一个空槽,`init_from_yaml` 才真正建图。
///
/// 输入/输出句柄(`LMFlowInput*`/`LMFlowPoller*`)**不**由本槽持有 —— 它们是**调用方拥有**的:
/// `lmflow_graph_input`/`lmflow_graph_add_poller` 返回一个独立的 `Box::into_raw` 句柄,
/// 各自持一份 `Arc<GraphInner>`,须由调用方 `lmflow_input_free`/`lmflow_poller_free` 释放。
/// 这样即使先 `lmflow_graph_free` 了图,句柄内存依旧有效(其 Arc 撑着引擎),
/// 之后再用只会得到「图已结束」的错误,而不是 use-after-free。
#[derive(Default)]
pub struct GraphSlot {
    // Protect initialization and snapshot acquisition only; never hold this lock while
    // running graph operations that may block, pump work, or invoke callbacks.
    graph: std::sync::Mutex<Option<Graph>>,
    // Admission and shutdown share one lock so free cannot observe zero active operations
    // while a new operation is between checking `freeing` and incrementing the count.
    operations: Mutex<OperationState>,
    operations_cv: Condvar,
}

#[derive(Default)]
struct OperationState {
    active: usize,
    freeing: bool,
}

struct GraphOperation {
    slot: Arc<GraphSlot>,
}

impl Drop for GraphOperation {
    fn drop(&mut self) {
        let mut operations = self
            .slot
            .operations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        operations.active -= 1;
        if operations.active == 0 {
            self.slot.operations_cv.notify_all();
        }
    }
}

impl GraphSlot {
    fn begin_operation(self: &Arc<Self>) -> Option<GraphOperation> {
        let mut operations = self
            .operations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if operations.freeing {
            return None;
        }
        operations.active += 1;
        Some(GraphOperation {
            slot: Arc::clone(self),
        })
    }

    fn begin_free(&self) {
        self.operations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .freeing = true;
    }

    fn wait_for_operations(&self) {
        let mut operations = self
            .operations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while operations.active != 0 {
            operations = self
                .operations_cv
                .wait(operations)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn take_graph(&self) -> Option<Graph> {
        self.graph
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }
}

/// A graph snapshot plus the admission token that keeps its slot operation alive.
///
/// The token intentionally lives as long as the snapshot: callers may block in graph
/// callbacks, and `lmflow_graph_free` must not shut the graph down underneath them.
pub(super) struct AdmittedGraph {
    graph: Graph,
    _operation: GraphOperation,
}

impl Deref for AdmittedGraph {
    type Target = Graph;

    fn deref(&self) -> &Self::Target {
        &self.graph
    }
}

fn graph_slots() -> &'static Mutex<HashMap<usize, Arc<GraphSlot>>> {
    static SLOTS: OnceLock<Mutex<HashMap<usize, Arc<GraphSlot>>>> = OnceLock::new();
    SLOTS.get_or_init(|| Mutex::new(HashMap::new()))
}

// Opaque handles are registry keys, never dereferenced. A call clones the slot's Arc
// while holding the registry lock; free removes the key, then drops its Arc outside the
// lock. In-flight calls therefore keep the slot alive without requiring caller-side
// synchronization between graph operations and lmflow_graph_free.
pub(super) fn new_slot() -> *mut LMFlowGraph {
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(1);
    let Ok(handle_id) =
        NEXT_HANDLE.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
    else {
        return std::ptr::null_mut();
    };
    let slot = Arc::new(GraphSlot::default());
    // The pointer is an opaque, monotonically unique token; it is never dereferenced.
    let handle = std::ptr::without_provenance_mut::<LMFlowGraph>(handle_id);
    graph_slots()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(handle_id, slot);
    handle
}

pub(super) fn free_slot(g: *mut LMFlowGraph) {
    if g.is_null() {
        return;
    }
    let slot = graph_slots()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&(g as usize));
    let Some(slot) = slot else {
        return;
    };

    // Reject new admissions before taking the graph. Operations admitted before this
    // point keep their snapshot alive until their entire callback returns.
    slot.begin_free();
    let graph = slot.take_graph();
    if let Some(graph) = graph.as_ref() {
        // Unblock waits and make a start that is currently inside Open observe
        // cancellation before it can publish Running. Shutdown itself happens only
        // after every admitted operation has returned.
        graph.cancel();
    }
    slot.wait_for_operations();

    // An admitted init_from_yaml/file may have installed a graph after the first take.
    let late_graph = slot.take_graph();
    // Graph shutdown can join workers; never run it while holding the registry or slot lock.
    drop(graph);
    drop(late_graph);
    drop(slot);
}

fn slot(g: *mut LMFlowGraph) -> Option<Arc<GraphSlot>> {
    if g.is_null() {
        return None;
    }
    graph_slots()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&(g as usize))
        .cloned()
}

fn with_graph<F: FnOnce(&Graph) -> i32>(g: *mut LMFlowGraph, f: F) -> i32 {
    match graph_of(g) {
        Some(gr) => f(&gr),
        None => fail(Error::State("graph not yet initialized".into())),
    }
}

// Return a non-owning graph snapshot with an admission token held for the lifetime
// of the returned value. Only the explicit free path owns graph shutdown.
pub(super) fn graph_of(g: *mut LMFlowGraph) -> Option<AdmittedGraph> {
    let slot = slot(g)?;
    let operation = slot.begin_operation()?;
    let graph = slot.graph.lock().ok()?.as_ref().map(Graph::snapshot)?;
    Some(AdmittedGraph {
        graph,
        _operation: operation,
    })
}
