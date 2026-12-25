//! WebAssembly bindings for the pure-Rust LMFlow dataflow engine (`@lmflow/web`).
//!
//! Consistent with `lmflow/core`, this crate intentionally ships **zero built-in domain
//! kernels**: the engine schedules graphs (including native `type: route` and `type: block`
//! nodes), while kernels are supplied by JavaScript/TypeScript via [`register_js_kernel`] or
//! by downstream Rust crates linked into a custom WASM build.

mod graph;
mod kernel;
mod packet;

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr};

use js_sys::Function;
use wasm_bindgen::prelude::*;

pub use graph::{WasmGraph, WasmInput, WasmKernelRunner, WasmPoller};
pub use kernel::{register_js_kernel, WasmContext, WasmContract};
pub use packet::{WasmBuffer, WasmPacket};

thread_local! {
    static JS_LOG_CALLBACK: RefCell<Option<Function>> = const { RefCell::new(None) };
}

unsafe extern "C" fn log_trampoline(_user: *mut c_void, level: i32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    JS_LOG_CALLBACK.with(|slot| {
        if let Some(cb) = slot.borrow().as_ref() {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from(level),
                &JsValue::from_str(&text),
            );
        }
    });
}

pub(crate) fn js_error(code: i32, message: impl AsRef<str>) -> JsValue {
    let err = js_sys::Error::new(message.as_ref());
    let _ = js_sys::Reflect::set(&err, &JsValue::from_str("code"), &JsValue::from(code));
    err.into()
}

pub(crate) fn map_err(error: lmflow::Error) -> JsValue {
    js_error(error.code(), error.to_string())
}

pub(crate) fn js_value_to_string(value: JsValue) -> String {
    if let Some(s) = value.as_string() {
        return s;
    }
    if let Ok(msg) = js_sys::Reflect::get(&value, &JsValue::from_str("message")) {
        if let Some(s) = msg.as_string() {
            return s;
        }
    }
    js_sys::JsString::from(value)
        .as_string()
        .unwrap_or_else(|| "JavaScript exception".to_string())
}

/// Expose the module's `WebAssembly.Memory` so JS can construct zero-copy typed-array views
/// directly over WASM linear memory (for `WasmBuffer` and `WasmPacket` buffer payloads).
#[wasm_bindgen]
pub fn wasm_memory() -> JsValue {
    wasm_bindgen::memory()
}

/// Core C ABI version reported by `lmflow/core`.
#[wasm_bindgen]
pub fn abi_version() -> u32 {
    lmflow::ffi::lmflow_abi_version()
}

/// Version string of the `lmflow-web` crate.
#[wasm_bindgen]
pub fn sdk_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// List all kernel names currently registered in the engine registry (sorted deterministically).
#[wasm_bindgen]
pub fn registered_kernels() -> Vec<String> {
    lmflow::kernel::registered_names()
}

/// Compute the deterministic 64-bit FNV-1a type ID for a stable custom type name.
#[wasm_bindgen]
pub fn type_id(stable_name: &str) -> u64 {
    lmflow::packet::fnv1a_type_id(stable_name)
}

/// Resolve a built-in or registered custom type ID to its human-readable name.
#[wasm_bindgen]
pub fn type_name(id: u64) -> String {
    lmflow::packet::type_name(id)
}

/// Register a custom payload type descriptor so contracts can refer to it by `type_id`.
#[wasm_bindgen]
pub fn register_type_descriptor(
    stable_name: &str,
    size: usize,
    align: usize,
) -> Result<u64, JsValue> {
    let id = lmflow::packet::fnv1a_type_id(stable_name);
    lmflow::packet::register_type_descriptor(id, stable_name, size, align).map_err(map_err)?;
    Ok(id)
}

/// Install or clear a JavaScript log sink `(level: number, message: string) => void`.
#[wasm_bindgen]
pub fn set_log_callback(callback: Option<Function>) {
    let has_cb = callback.is_some();
    JS_LOG_CALLBACK.with(|slot| {
        *slot.borrow_mut() = callback;
    });
    if has_cb {
        lmflow::runtime::set_log_callback(Some(log_trampoline), std::ptr::null_mut());
    } else {
        lmflow::runtime::set_log_callback(None, std::ptr::null_mut());
    }
}

/// Validate YAML configuration syntax, subgraph expansion, and static graph topology rules
/// without instantiating kernels or starting execution. Returns a summary JSON object.
#[wasm_bindgen]
pub fn preflight_yaml(yaml: &str) -> Result<String, JsValue> {
    let cfg = lmflow::config::GraphConfig::preflight_from_yaml(yaml).map_err(map_err)?;
    let summary = serde_json::json!({
        "nodes": cfg.nodes.iter().map(|n| serde_json::json!({
            "name": n.name,
            "kernel": n.kernel,
            "type": n.r#type,
            "executor": n.executor,
            "inputPorts": n.input_ports,
            "outputPorts": n.output_ports,
        })).collect::<Vec<_>>(),
        "inputPorts": cfg.input_ports,
        "outputPorts": cfg.output_ports,
        "executors": cfg.executors.iter().map(|e| serde_json::json!({
            "name": e.name,
            "type": e.r#type,
            "numThreads": e.num_threads,
        })).collect::<Vec<_>>(),
    });
    Ok(summary.to_string())
}
