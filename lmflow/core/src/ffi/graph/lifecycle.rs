#![allow(clippy::missing_safety_doc)]
use super::*;

#[no_mangle]
pub extern "C" fn lmflow_graph_new() -> *mut LMFlowGraph {
    guard_val(std::ptr::null_mut(), || {
        // 此处只分配空槽,真正建图在 init_from_yaml。
        // 顺便把错误状态清干净,免得调用方读到上一次遗留的 last_error。
        last_error::set("");
        new_slot()
    })
}

/// `lmflow_graph_new` 先返回一个空槽,`init_from_yaml` 才真正建图。
///
/// 输入/输出句柄(`LMFlowInput*`/`LMFlowPoller*`)**不**由本槽持有 —— 它们是**调用方拥有**的:
/// `lmflow_graph_input`/`lmflow_graph_add_poller` 返回一个独立的 `Box::into_raw` 句柄,
/// 各自持一份 `Arc<GraphInner>`,须由调用方 `lmflow_input_free`/`lmflow_poller_free` 释放。
/// 这样即使先 `lmflow_graph_free` 了图,句柄内存依旧有效(其 Arc 撑着引擎),
/// 之后再用只会得到「图已结束」的错误,而不是 use-after-free。
#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_free(g: *mut LMFlowGraph) {
    guard_val((), || {
        if let Err(error) = close_slot(g) {
            let message = error.to_string();
            last_error::set(&message);
            runtime::log(runtime::LOG_ERROR, &message);
        }
    });
}

/// In-repo binding interface, deliberately absent from the stable public `flow.h`.
/// Returns a status so the C++ adapter can distinguish a completed free from a
/// same-graph callback rejection and avoid destroying callback objects prematurely.
#[no_mangle]
pub unsafe extern "C" fn lmflow_internal_graph_close(g: *mut LMFlowGraph) -> i32 {
    guard(|| match close_slot(g) {
        Ok(()) => code::OK,
        Err(error) => fail(error),
    })
}

/// In-repo binding interface, deliberately absent from the stable public `flow.h`.
/// Returns 1 when `g` is the current graph or one of its callback ancestors.
#[no_mangle]
pub unsafe extern "C" fn lmflow_internal_is_graph_callback(g: *mut LMFlowGraph) -> i32 {
    guard_val(0, || {
        let Some(slot) = slot(g) else {
            return 0;
        };
        i32::from(runtime::is_graph_callback(slot.graph_id()))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_init_from_yaml(
    g: *mut LMFlowGraph,
    yaml: *const c_char,
) -> i32 {
    guard(|| {
        let Some(slot) = slot(g) else {
            return fail(Error::InvalidArg("graph handle is null".into()));
        };
        let _operation = match slot.begin_init() {
            Ok(operation) => operation,
            Err(e) => return fail(e),
        };
        let Some(text) = cstr(yaml) else {
            return fail(Error::InvalidArg("yaml is empty or not UTF-8".into()));
        };
        let cfg = match crate::config::GraphConfig::from_yaml(text) {
            Ok(cfg) => cfg,
            Err(e) => return fail(e),
        };
        let graph_id = slot.graph_id();
        match runtime::with_graph_callback(graph_id, || {
            Graph::from_config_with_graph_id(cfg, graph_id)
                .and_then(|graph| slot.install_graph(graph))
        }) {
            Ok(()) => code::OK,
            Err(e) => fail(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_init_from_yaml_file(
    g: *mut LMFlowGraph,
    path: *const c_char,
) -> i32 {
    guard(|| {
        let Some(slot) = slot(g) else {
            return fail(Error::InvalidArg("graph handle is null".into()));
        };
        let _operation = match slot.begin_init() {
            Ok(operation) => operation,
            Err(e) => return fail(e),
        };
        let Some(p) = cstr(path) else {
            return fail(Error::InvalidArg("path is null".into()));
        };
        let cfg = match crate::config::GraphConfig::from_yaml_file(p) {
            Ok(cfg) => cfg,
            Err(e) => return fail(e),
        };
        let graph_id = slot.graph_id();
        match runtime::with_graph_callback(graph_id, || {
            Graph::from_config_with_graph_id(cfg, graph_id)
                .and_then(|graph| slot.install_graph(graph))
        }) {
            Ok(()) => code::OK,
            Err(e) => fail(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_start(g: *mut LMFlowGraph) -> i32 {
    guard(|| with_graph(g, |gr| to_status(gr.start())))
}

/// Apply a live RFC 7396 JSON merge-patch update to `node`'s options without
/// tearing down or pausing the graph.
#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_update_node_options(
    g: *mut LMFlowGraph,
    node: *const c_char,
    options_json: *const c_char,
) -> i32 {
    lmflow_graph_update_node_options_ex(
        g,
        node,
        options_json,
        super::LMFLOW_OPTIONS_MERGE_PATCH,
        crate::timestamp::Timestamp::unset().0,
        std::ptr::null_mut(),
    )
}

/// Apply a live options update to `node` with explicit merge/replace mode and optional
/// deterministic `effective_ts` activation boundary (`LMFLOW_TS_UNSET` = immediate).
#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_update_node_options_ex(
    g: *mut LMFlowGraph,
    node: *const c_char,
    options_json: *const c_char,
    mode: u32,
    effective_ts: i64,
    version_out: *mut u64,
) -> i32 {
    guard(|| {
        let Some(node) = cstr(node).filter(|s| !s.is_empty()) else {
            return fail(Error::InvalidArg("node name is null or empty".into()));
        };
        let Some(json) = cstr(options_json) else {
            return fail(Error::InvalidArg(
                "options JSON is null or invalid UTF-8".into(),
            ));
        };
        let mode = match crate::options_control::OptionsUpdateMode::from_u32(mode) {
            Ok(m) => m,
            Err(e) => return fail(e),
        };
        let ts = if effective_ts == crate::timestamp::Timestamp::unset().0 {
            None
        } else {
            Some(crate::timestamp::Timestamp(effective_ts))
        };
        with_graph(g, |gr| {
            match gr.update_node_options_ex(node, json, mode, ts) {
                Ok(ver) => {
                    if !version_out.is_null() {
                        *version_out = ver;
                    }
                    code::OK
                }
                Err(e) => fail(e),
            }
        })
    })
}

/// Read back a node's currently active options JSON (valid until the next thread-local
/// string query on this thread) and active revision.
#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_node_options_json(
    g: *const LMFlowGraph,
    node: *const c_char,
    json_out: *mut *const c_char,
    version_out: *mut u64,
) -> i32 {
    guard(|| {
        let Some(node) = cstr(node).filter(|s| !s.is_empty()) else {
            return fail(Error::InvalidArg("node name is null or empty".into()));
        };
        with_graph(g as *mut LMFlowGraph, |gr| {
            match gr.node_options_json(node) {
                Ok((json, ver)) => {
                    if !json_out.is_null() {
                        *json_out = store_thread_string(json);
                    }
                    if !version_out.is_null() {
                        *version_out = ver;
                    }
                    code::OK
                }
                Err(e) => fail(e),
            }
        })
    })
}

/// 复位已结束的图,使其可再次 `start`,保留已初始化的算子实例(见 flow.h)。
/// 图须处于 Terminated 且静止,否则返回 LMFLOW_ERR_STATE。
#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_reset(g: *mut LMFlowGraph) -> i32 {
    guard(|| with_graph(g, |gr| to_status(gr.reset())))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_set_side_packet(
    g: *mut LMFlowGraph,
    name: *const c_char,
    pkt: LMFlowPacket,
) -> i32 {
    guard(|| {
        let p = take_packet(pkt);
        let Some(n) = cstr(name) else {
            drop(p);
            return fail(Error::InvalidArg(
                "side packet name is null or invalid UTF-8".into(),
            ));
        };
        let (result, released) = match graph_of(g) {
            Some(gr) => gr.set_side_packet_replacing(n, p),
            None => (
                Err(Error::State("graph not yet initialized".into())),
                Some(p),
            ),
        };
        // Release any replaced or rejected packet after dropping the graph
        // operation lease so external destructors may reenter graph APIs
        // (including lmflow_graph_free) without deadlocking or clobbering
        // the error reported by this call.
        drop(released);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_cancel(g: *mut LMFlowGraph) {
    guard_val((), || {
        let _ = with_graph(g, |gr| {
            gr.cancel();
            code::OK
        });
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_wait_done(g: *mut LMFlowGraph) -> i32 {
    guard(|| with_graph(g, |gr| to_status(gr.wait_done())))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_wait_done_timeout(g: *mut LMFlowGraph, ms: i64) -> i32 {
    guard(|| {
        with_graph(g, |gr| {
            to_status(gr.wait_done_timeout(std::time::Duration::from_millis(ms.max(0) as u64)))
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_wait_until_idle(g: *mut LMFlowGraph) -> i32 {
    guard(|| with_graph(g, |gr| to_status(gr.wait_until_idle())))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_wait_until_idle_timeout(g: *mut LMFlowGraph, ms: i64) -> i32 {
    guard(|| {
        with_graph(g, |gr| {
            to_status(
                gr.wait_until_idle_timeout(std::time::Duration::from_millis(ms.max(0) as u64)),
            )
        })
    })
}

/// Explicit instance teardown. Cleanup failures are reported separately.
#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_shutdown(g: *mut LMFlowGraph) -> i32 {
    guard(|| {
        with_graph(g, |graph| {
            match graph.shutdown() {
                Ok(report) if report.is_empty() => code::OK,
                Ok(report) => {
                    // The primary termination remains available through termination;
                    // last_error surfaces the first cleanup failure while JSON retains every
                    // failure.
                    if let Some(error) = report.first_error() {
                        last_error::set(&error.to_string());
                    }
                    code::KERNEL
                }
                Err(error) => {
                    last_error::set(&error.to_string());
                    error.code()
                }
            }
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_cleanup_report_json(g: *mut LMFlowGraph) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        let Some(graph) = graph_of(g) else {
            last_error::set("graph not yet initialized");
            return c"".as_ptr();
        };
        store_thread_string(graph.cleanup_report().to_json())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_termination(
    g: *mut LMFlowGraph,
    kind_out: *mut u32,
    error_out: *mut *const c_char,
) -> i32 {
    guard(|| {
        if kind_out.is_null() || error_out.is_null() {
            return fail(Error::InvalidArg(
                "termination output pointers are null".into(),
            ));
        }
        let Some(graph) = graph_of(g) else {
            return fail(Error::State("graph not yet initialized".into()));
        };
        let Some(termination) = graph.termination() else {
            return code::WOULD_BLOCK;
        };
        *kind_out = match &termination {
            crate::lifecycle::RunTermination::Normal => super::TERMINATION_NORMAL,
            crate::lifecycle::RunTermination::Error(_) => super::TERMINATION_ERROR,
            crate::lifecycle::RunTermination::Cancelled => super::TERMINATION_CANCELLED,
        };
        let text = termination.message().unwrap_or_default();
        *error_out = store_thread_string(text);
        code::OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_pump_step(g: *mut LMFlowGraph) -> bool {
    guard_val(false, || {
        let Some(graph) = graph_of(g) else {
            last_error::set("graph not yet initialized");
            return false;
        };
        graph.pump_step()
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_pump_steps(g: *mut LMFlowGraph, max_steps: usize) -> usize {
    guard_val(0, || {
        let Some(graph) = graph_of(g) else {
            last_error::set("graph not yet initialized");
            return 0;
        };
        graph.pump_steps(max_steps)
    })
}

#[derive(Clone, Copy)]
struct SendUserData(*mut c_void);

impl SendUserData {
    fn as_ptr(self) -> *mut c_void {
        self.0
    }
}

// Safety: C callers of `lmflow_graph_set_wakeup_callback` guarantee `user` remains valid
// and safe to pass across threads while the callback is registered.
unsafe impl Send for SendUserData {}
unsafe impl Sync for SendUserData {}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_set_wakeup_callback(
    g: *mut LMFlowGraph,
    cb: Option<unsafe extern "C" fn(*mut c_void)>,
    user: *mut c_void,
) -> i32 {
    guard(|| {
        with_graph(g, |graph| {
            if let Some(callback) = cb {
                let user = SendUserData(user);
                graph.set_wakeup_callback(move || unsafe { callback(user.as_ptr()) });
            } else {
                graph.clear_wakeup_callback();
            }
            code::OK
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_pause(g: *mut LMFlowGraph) {
    guard_val((), || {
        if let Some(gr) = graph_of(g) {
            gr.pause();
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_resume(g: *mut LMFlowGraph) {
    guard_val((), || {
        if let Some(gr) = graph_of(g) {
            gr.resume();
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_last_error(g: *mut LMFlowGraph) -> *const c_char {
    thread_local! {
        static GRAPH_ERROR: std::cell::RefCell<std::ffi::CString> =
            std::cell::RefCell::new(std::ffi::CString::default());
    }
    guard_val(c"".as_ptr(), || {
        let error = graph_of(g)
            .and_then(|gr| gr.last_error())
            .map(|message| runtime::diagnostic_cstring(&message))
            .unwrap_or_default();
        GRAPH_ERROR.with(|buffer| {
            let mut buffer = buffer.borrow_mut();
            *buffer = error;
            buffer.as_ptr()
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_graph_state(g: *mut LMFlowGraph) -> i32 {
    guard_val(0, || match graph_of(g) {
        Some(gr) => gr.state() as i32,
        None => State::Created as i32,
    })
}

// ---- 内省 ----
