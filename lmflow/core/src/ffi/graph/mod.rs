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
#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotPhase {
    Open,
    Closing,
    Closed,
}

struct SlotState {
    graph: Option<Graph>,
    graph_id: runtime::GraphId,
    active: usize,
    initializing: bool,
    phase: SlotPhase,
}

pub struct GraphSlot {
    // One lock covers admission, initialization, and shutdown. It is never held while
    // building, cancelling, waiting for callbacks, or dropping the graph.
    state: Mutex<SlotState>,
    state_cv: Condvar,
}

struct GraphOperation {
    slot: Arc<GraphSlot>,
    initializing: bool,
}

impl Drop for GraphOperation {
    fn drop(&mut self) {
        let mut state = self
            .slot
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.initializing {
            state.initializing = false;
        }
        state.active -= 1;
        if state.active == 0 {
            self.slot.state_cv.notify_all();
        }
    }
}

impl GraphSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState {
                graph: None,
                graph_id: runtime::allocate_graph_id(),
                active: 0,
                initializing: false,
                phase: SlotPhase::Open,
            }),
            state_cv: Condvar::new(),
        }
    }

    fn graph_id(&self) -> runtime::GraphId {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .graph_id
    }

    fn begin_operation(self: &Arc<Self>) -> Option<(Graph, GraphOperation)> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.phase != SlotPhase::Open {
            return None;
        }
        let graph = state.graph.as_ref()?.snapshot();
        state.active += 1;
        Some((
            graph,
            GraphOperation {
                slot: Arc::clone(self),
                initializing: false,
            },
        ))
    }

    fn begin_init(self: &Arc<Self>) -> Result<GraphOperation, Error> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.phase != SlotPhase::Open {
            return Err(Error::State("graph is closing or closed".into()));
        }
        if state.graph.is_some() {
            return Err(Error::State("graph is already initialized".into()));
        }
        if state.initializing {
            return Err(Error::State(
                "graph initialization is already in progress".into(),
            ));
        }
        state.initializing = true;
        state.active += 1;
        Ok(GraphOperation {
            slot: Arc::clone(self),
            initializing: true,
        })
    }

    fn install_graph(&self, graph: Graph) -> Result<(), Error> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.phase != SlotPhase::Open {
            return Err(Error::Cancelled);
        }
        state.graph = Some(graph);
        Ok(())
    }

    /// Atomically stop admission and take ownership of teardown. Later close callers
    /// wait for the same teardown instead of returning early or starting a second one.
    fn begin_close(self: &Arc<Self>) -> (bool, Option<Graph>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match state.phase {
            SlotPhase::Open => {
                state.phase = SlotPhase::Closing;
                let graph = state.graph.take();
                (true, graph)
            }
            SlotPhase::Closing | SlotPhase::Closed => (false, None),
        }
    }

    fn wait_for_operations(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.active != 0 {
            state = self
                .state_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn wait_closed(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.phase != SlotPhase::Closed {
            state = self
                .state_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn mark_closed(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.phase = SlotPhase::Closed;
        state.graph = None;
        self.state_cv.notify_all();
    }
}

/// Keeps the slot discoverable until teardown has completed, then wakes concurrent
/// close callers and removes the registry entry even if dropping the graph unwinds.
struct CloseCompletion {
    slot: Arc<GraphSlot>,
    handle_id: usize,
}

impl Drop for CloseCompletion {
    fn drop(&mut self) {
        self.slot.mark_closed();
        graph_slots()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.handle_id);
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
// while holding the registry lock. The entry stays registered through teardown so
// concurrent free callers can wait for the same completion; stale handles remain harmless.
pub(super) fn new_slot() -> *mut LMFlowGraph {
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(1);
    let Ok(handle_id) =
        NEXT_HANDLE.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
    else {
        return std::ptr::null_mut();
    };
    let slot = Arc::new(GraphSlot::new());
    // The pointer is an opaque, monotonically unique token; it is never dereferenced.
    let handle = std::ptr::without_provenance_mut::<LMFlowGraph>(handle_id);
    graph_slots()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(handle_id, slot);
    handle
}

/// Shared implementation for the public free entry point and the in-repo C++ adapter.
/// The adapter needs the status because a reentrant close is a safe no-op, not a completed
/// teardown, and it must keep its callback objects alive.
pub(super) fn close_slot(g: *mut LMFlowGraph) -> Result<(), Error> {
    let Some(slot) = slot(g) else {
        return Ok(());
    };
    if runtime::is_graph_callback(slot.graph_id()) {
        return Err(Error::State(
            "cannot free a graph from one of its own callbacks".into(),
        ));
    }

    let (owner, graph) = slot.begin_close();
    if !owner {
        slot.wait_closed();
        return Ok(());
    }

    // Declare completion before the moved `graph` binding so both normal return and
    // unwinding finish dropping the graph before marking the slot closed and removing
    // its registry entry.
    let _completion = CloseCompletion {
        slot: Arc::clone(&slot),
        handle_id: g.addr(),
    };
    let graph = graph;
    if let Some(graph) = graph.as_ref() {
        // Unblock waits and make a start that is currently inside Open observe
        // cancellation before it can publish Running. Shutdown itself happens only
        // after every admitted operation has returned.
        graph.cancel();
    }
    slot.wait_for_operations();

    // Graph shutdown can join workers and invoke kernel callbacks; never run it while
    // holding the registry or slot lock.
    drop(graph);
    Ok(())
}

fn slot(g: *mut LMFlowGraph) -> Option<Arc<GraphSlot>> {
    if g.is_null() {
        return None;
    }
    graph_slots()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&g.addr())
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
    let (graph, operation) = slot.begin_operation()?;
    Some(AdmittedGraph {
        graph,
        _operation: operation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_api::{register_kernel, Kernel, KernelCtx};
    use std::ffi::CString;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::{Arc, Once};

    #[derive(Default)]
    struct ObserverDropTestKernel;

    impl Kernel for ObserverDropTestKernel {
        fn process(&mut self, c: &mut KernelCtx) -> crate::Result<()> {
            c.forward(0, 0)
        }
    }

    #[test]
    fn reentrant_close_from_rust_observer_drop_is_rejected_without_deadlock() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            register_kernel::<ObserverDropTestKernel>("ObserverDropTestKernel").unwrap();
        });
        let yaml = CString::new(
            r#"executors:
  - {name: cpu, type: ThreadPoolExecutor, num_threads: 1}
nodes:
  - {name: p, kernel: ObserverDropTestKernel, executor: cpu, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
        )
        .unwrap();
        let g = lmflow_graph_new();
        assert!(!g.is_null());
        assert_eq!(
            unsafe { lmflow_graph_init_from_yaml(g, yaml.as_ptr()) },
            crate::status::code::OK
        );

        let reentrant_status = Arc::new(AtomicI32::new(-1));
        struct DropCloser {
            handle: usize,
            status: Arc<AtomicI32>,
        }
        impl Drop for DropCloser {
            fn drop(&mut self) {
                let st = unsafe {
                    lmflow_internal_graph_close(std::ptr::without_provenance_mut::<LMFlowGraph>(
                        self.handle,
                    ))
                };
                self.status.store(st, Ordering::SeqCst);
            }
        }

        let guard = DropCloser {
            handle: g.addr(),
            status: Arc::clone(&reentrant_status),
        };
        {
            let admitted = graph_of(g).expect("graph must be admitted");
            admitted
                .observe("out", move |_pkt| {
                    let _ = &guard;
                })
                .unwrap();
        }

        assert_eq!(
            unsafe { lmflow_internal_graph_close(g) },
            crate::status::code::OK
        );
        assert_eq!(
            reentrant_status.load(Ordering::SeqCst),
            Error::State(String::new()).code()
        );
    }

    #[test]
    fn graph_packet_release_callbacks_may_free_graph_and_preserve_last_error() {
        use std::ffi::{c_void, CStr};

        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            register_kernel::<ObserverDropTestKernel>("GraphPacketReleaseTestKernel").unwrap();
        });

        let delegating_yaml = CString::new(
            r#"executors:
  - {name: host, type: DelegatingExecutor}
nodes:
  - {name: p, kernel: GraphPacketReleaseTestKernel, executor: host, input_ports: [in], output_ports: [out]}
input_ports: [in]
output_ports: [out]
"#,
        )
        .unwrap();

        struct ReleaseProbe {
            graph: *mut LMFlowGraph,
            free_graph: bool,
            calls: usize,
            clobber_status: i32,
        }

        unsafe extern "C" fn on_release(ptr: *mut c_void) {
            let probe = &mut *(ptr as *mut ReleaseProbe);
            probe.calls += 1;
            if probe.free_graph && !probe.graph.is_null() {
                lmflow_graph_free(probe.graph);
            }
            // Trigger an unrelated FFI error inside the release callback so we verify the
            // outer rejected call still reports its own diagnostic in lmflow_last_error().
            probe.clobber_status = lmflow_graph_start(std::ptr::null_mut());
        }

        fn make_adopted_packet(
            graph: *mut LMFlowGraph,
            free_graph: bool,
        ) -> (LMFlowPacket, *mut ReleaseProbe, *mut [u8; 4]) {
            let probe = Box::into_raw(Box::new(ReleaseProbe {
                graph,
                free_graph,
                calls: 0,
                clobber_status: crate::status::code::OK,
            }));
            let storage = Box::into_raw(Box::new([1u8, 2, 3, 4]));
            let mut buffer = crate::ffi::packet::LMFlowBuffer {
                data: storage.cast(),
                ndim: 1,
                dtype: 0, // U8
                device: crate::ffi::DEVICE_CPU,
                ..crate::ffi::packet::LMFlowBuffer::default()
            };
            buffer.shape[0] = 4;
            buffer.strides[0] = 1;
            let pkt = unsafe {
                crate::ffi::packet::lmflow_packet_adopt_buffer(
                    &buffer,
                    1,
                    Some(on_release),
                    probe.cast::<c_void>(),
                )
            };
            assert!(!pkt.owner.is_null());
            (pkt, probe, storage)
        }

        fn make_host_object_packet(
            graph: *mut LMFlowGraph,
            free_graph: bool,
        ) -> (LMFlowPacket, *mut ReleaseProbe) {
            let probe = Box::into_raw(Box::new(ReleaseProbe {
                graph,
                free_graph,
                calls: 0,
                clobber_status: crate::status::code::OK,
            }));
            let pkt = LMFlowPacket {
                payload: probe.cast::<c_void>(),
                type_id: crate::packet::type_id::HOST_OBJECT,
                timestamp: 1,
                owner: std::ptr::null_mut(),
                drop_fn: Some(on_release),
            };
            (pkt, probe)
        }

        fn last_err() -> String {
            unsafe { CStr::from_ptr(crate::ffi::lmflow_last_error()) }
                .to_str()
                .unwrap()
                .to_string()
        }

        // 1. Replacing an existing side packet whose release callback frees the graph must not deadlock.
        {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            let (first, probe, storage) = make_adopted_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_set_side_packet(g, c"cfg".as_ptr(), first) },
                crate::status::code::OK
            );
            assert_eq!(unsafe { (*probe).calls }, 0);
            let replacement = crate::ffi::packet::lmflow_packet_from_i64(7, 0);
            assert_eq!(
                unsafe { lmflow_graph_set_side_packet(g, c"cfg".as_ptr(), replacement) },
                crate::status::code::OK
            );
            let probe = unsafe { Box::from_raw(probe) };
            let _storage = unsafe { Box::from_raw(storage) };
            assert_eq!(probe.calls, 1);
            assert_eq!(probe.clobber_status, crate::status::code::STATE);
        }

        // 2. Rejected side packet on uninitialized graph: release may free graph & last_error survives.
        {
            let g = lmflow_graph_new();
            let (pkt, probe, storage) = make_adopted_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_set_side_packet(g, c"cfg".as_ptr(), pkt) },
                crate::status::code::STATE
            );
            assert!(
                last_err().contains("not yet initialized"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            let _storage = unsafe { Box::from_raw(storage) };
            assert_eq!(probe.calls, 1);
        }

        // 3. Rejected side packet on invalid type (HOST_OBJECT) after init: release may free graph & last_error survives.
        {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            let (pkt, probe) = make_host_object_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_set_side_packet(g, c"cfg".as_ptr(), pkt) },
                crate::status::code::INVALID_ARG
            );
            assert!(
                last_err().contains("invalid type"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            assert_eq!(probe.calls, 1);
        }

        // 4. Rejected side packet after start: release may free graph & last_error survives.
        {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            assert_eq!(unsafe { lmflow_graph_start(g) }, crate::status::code::OK);
            let (pkt, probe, storage) = make_adopted_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_set_side_packet(g, c"cfg".as_ptr(), pkt) },
                crate::status::code::STATE
            );
            assert!(
                last_err().contains("before start"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            let _storage = unsafe { Box::from_raw(storage) };
            assert_eq!(probe.calls, 1);
        }

        // 5. Rejected side packet on NULL name: release may free graph & last_error survives.
        {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            let (pkt, probe, storage) = make_adopted_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_set_side_packet(g, std::ptr::null(), pkt) },
                crate::status::code::INVALID_ARG
            );
            assert!(
                last_err().contains("side packet name is null"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            let _storage = unsafe { Box::from_raw(storage) };
            assert_eq!(probe.calls, 1);
        }

        // 6. lmflow_graph_add_packet rejected on unknown port: release may free graph & last_error survives.
        {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            let (pkt, probe, storage) = make_adopted_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_add_packet(g, c"missing".as_ptr(), pkt) },
                crate::status::code::NOT_FOUND
            );
            assert!(
                last_err().contains("graph input port `missing` does not exist"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            let _storage = unsafe { Box::from_raw(storage) };
            assert_eq!(probe.calls, 1);
        }

        // 7. lmflow_graph_add_packet rejected on invalid type after start: release may free graph & last_error survives.
        {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            assert_eq!(unsafe { lmflow_graph_start(g) }, crate::status::code::OK);
            let (pkt, probe) = make_host_object_packet(g, true);
            assert_eq!(
                unsafe { lmflow_graph_add_packet(g, c"in".as_ptr(), pkt) },
                crate::status::code::INVALID_ARG
            );
            assert!(
                last_err().contains("invalid type"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            assert_eq!(probe.calls, 1);
        }

        // 8. lmflow_input_send / try_send on NULL input preserve last_error across packet release.
        for use_try in [false, true] {
            let (pkt, probe, storage) = make_adopted_packet(std::ptr::null_mut(), false);
            let st = if use_try {
                unsafe { lmflow_input_try_send(std::ptr::null_mut(), pkt) }
            } else {
                unsafe { lmflow_input_send(std::ptr::null_mut(), pkt) }
            };
            assert_eq!(st, crate::status::code::INVALID_ARG);
            assert!(
                last_err().contains("input handle is null"),
                "unexpected last_error: {}",
                last_err()
            );
            let probe = unsafe { Box::from_raw(probe) };
            let _storage = unsafe { Box::from_raw(storage) };
            assert_eq!(probe.calls, 1);
        }

        // 9. lmflow_input_send / try_send rejecting HOST_OBJECT on a live input preserves last_error
        //    and allows freeing the graph from the rejected packet's release callback.
        for use_try in [false, true] {
            let g = lmflow_graph_new();
            assert_eq!(
                unsafe { lmflow_graph_init_from_yaml(g, delegating_yaml.as_ptr()) },
                crate::status::code::OK
            );
            let input = unsafe { lmflow_graph_input(g, c"in".as_ptr()) };
            assert!(!input.is_null());
            assert_eq!(unsafe { lmflow_graph_start(g) }, crate::status::code::OK);
            let (pkt, probe) = make_host_object_packet(g, true);
            let st = if use_try {
                unsafe { lmflow_input_try_send(input, pkt) }
            } else {
                unsafe { lmflow_input_send(input, pkt) }
            };
            assert_eq!(st, crate::status::code::INVALID_ARG);
            assert!(
                last_err().contains("invalid type"),
                "unexpected last_error: {}",
                last_err()
            );
            unsafe { lmflow_input_free(input) };
            let probe = unsafe { Box::from_raw(probe) };
            assert_eq!(probe.calls, 1);
        }
    }
}
