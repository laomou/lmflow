//! Dynamic JavaScript kernel registration and callback-scoped `Contract` / `Context` wrappers.
//!
//! Safety guarantees:
//! - `WasmContract` and `WasmContext` wrap raw pointers inside an `Rc<Cell<*mut T>>` whose slot
//!   is unconditionally cleared by a RAII drop guard before the callback returns to `lmflow/core`.
//!   Holding onto a `ctx` or `contract` handle past its callback fails safely with a JS error
//!   instead of dereferencing dangling memory.
//! - JavaScript exceptions thrown inside callbacks are caught, reported via `context.set_error`,
//!   and translated into `LMFLOW_ERR_KERNEL` rather than unwinding across the C ABI boundary.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::rc::Rc;

use js_sys::{Function, Reflect};
use lmflow::context::Context;
use lmflow::ffi::{
    lmflow_contract_input_id, lmflow_contract_input_index, lmflow_contract_input_name,
    lmflow_contract_input_set_any, lmflow_contract_input_set_type, lmflow_contract_num_inputs,
    lmflow_contract_num_outputs, lmflow_contract_output_id, lmflow_contract_output_index,
    lmflow_contract_output_name, lmflow_contract_output_set_any, lmflow_contract_output_set_type,
    lmflow_contract_require_side_packet, lmflow_contract_set_error, LMFlowContract,
};
use lmflow::kernel::{KernelLanguage, KernelVTable};
use lmflow::status::code;
use lmflow::Timestamp;
use wasm_bindgen::prelude::*;

use crate::packet::WasmPacket;
use crate::{js_error, js_value_to_string, map_err};

struct JsKernelEntry {
    factory: Function,
    get_contract: Option<Function>,
}

struct JsKernelInstance {
    object: JsValue,
    initialize: Option<Function>,
    begin_run: Option<Function>,
    process: Function,
    end_run: Option<Function>,
    shutdown: Option<Function>,
}

thread_local! {
    static JS_KERNELS: RefCell<HashMap<String, JsKernelEntry>> = RefCell::new(HashMap::new());
    static JS_INSTANCES: RefCell<HashMap<usize, JsKernelInstance>> = RefCell::new(HashMap::new());
    static NEXT_INSTANCE_ID: Cell<usize> = const { Cell::new(1) };
}

struct PtrScopeGuard<T> {
    cell: Rc<Cell<*mut T>>,
}

impl<T> PtrScopeGuard<T> {
    fn new(ptr: *mut T) -> (Self, Rc<Cell<*mut T>>) {
        let cell = Rc::new(Cell::new(ptr));
        (
            Self {
                cell: Rc::clone(&cell),
            },
            cell,
        )
    }
}

impl<T> Drop for PtrScopeGuard<T> {
    fn drop(&mut self) {
        self.cell.set(std::ptr::null_mut());
    }
}

/// Callback-scoped contract builder passed to a JS kernel's `getContract(contract)`.
#[wasm_bindgen]
pub struct WasmContract {
    ptr: Rc<Cell<*mut LMFlowContract>>,
}

impl WasmContract {
    fn raw(&self) -> Result<*mut LMFlowContract, JsValue> {
        let ptr = self.ptr.get();
        if ptr.is_null() {
            return Err(js_error(
                code::STATE,
                "Contract handle is only valid during getContract()",
            ));
        }
        Ok(ptr)
    }
}

#[wasm_bindgen]
impl WasmContract {
    pub fn num_inputs(&self) -> Result<usize, JsValue> {
        let ptr = self.raw()?;
        Ok(unsafe { lmflow_contract_num_inputs(ptr) })
    }

    pub fn num_outputs(&self) -> Result<usize, JsValue> {
        let ptr = self.raw()?;
        Ok(unsafe { lmflow_contract_num_outputs(ptr) })
    }

    pub fn input_id(&self, tag: &str, index: usize) -> Result<Option<usize>, JsValue> {
        let ptr = self.raw()?;
        let c_tag = CString::new(tag)
            .map_err(|_| js_error(code::INVALID_ARG, "tag must not contain NUL bytes"))?;
        let id = unsafe { lmflow_contract_input_id(ptr, c_tag.as_ptr(), index) };
        Ok((id != usize::MAX).then_some(id))
    }

    pub fn output_id(&self, tag: &str, index: usize) -> Result<Option<usize>, JsValue> {
        let ptr = self.raw()?;
        let c_tag = CString::new(tag)
            .map_err(|_| js_error(code::INVALID_ARG, "tag must not contain NUL bytes"))?;
        let id = unsafe { lmflow_contract_output_id(ptr, c_tag.as_ptr(), index) };
        Ok((id != usize::MAX).then_some(id))
    }

    pub fn input_index(&self, name: &str) -> Result<Option<usize>, JsValue> {
        let ptr = self.raw()?;
        let c_name = CString::new(name)
            .map_err(|_| js_error(code::INVALID_ARG, "name must not contain NUL bytes"))?;
        let id = unsafe { lmflow_contract_input_index(ptr, c_name.as_ptr()) };
        Ok((id != usize::MAX).then_some(id))
    }

    pub fn output_index(&self, name: &str) -> Result<Option<usize>, JsValue> {
        let ptr = self.raw()?;
        let c_name = CString::new(name)
            .map_err(|_| js_error(code::INVALID_ARG, "name must not contain NUL bytes"))?;
        let id = unsafe { lmflow_contract_output_index(ptr, c_name.as_ptr()) };
        Ok((id != usize::MAX).then_some(id))
    }

    pub fn input_name(&self, idx: usize) -> Result<Option<String>, JsValue> {
        let ptr = self.raw()?;
        let raw = unsafe { lmflow_contract_input_name(ptr, idx) };
        if raw.is_null() {
            Ok(None)
        } else {
            Ok(Some(
                unsafe { CStr::from_ptr(raw) }
                    .to_string_lossy()
                    .into_owned(),
            ))
        }
    }

    pub fn output_name(&self, idx: usize) -> Result<Option<String>, JsValue> {
        let ptr = self.raw()?;
        let raw = unsafe { lmflow_contract_output_name(ptr, idx) };
        if raw.is_null() {
            Ok(None)
        } else {
            Ok(Some(
                unsafe { CStr::from_ptr(raw) }
                    .to_string_lossy()
                    .into_owned(),
            ))
        }
    }

    pub fn input_set_any(&self, idx: usize) -> Result<(), JsValue> {
        let ptr = self.raw()?;
        unsafe { lmflow_contract_input_set_any(ptr, idx) };
        Ok(())
    }

    pub fn output_set_any(&self, idx: usize) -> Result<(), JsValue> {
        let ptr = self.raw()?;
        unsafe { lmflow_contract_output_set_any(ptr, idx) };
        Ok(())
    }

    pub fn input_set_type(&self, idx: usize, type_id: u64) -> Result<(), JsValue> {
        let ptr = self.raw()?;
        unsafe { lmflow_contract_input_set_type(ptr, idx, type_id) };
        Ok(())
    }

    pub fn output_set_type(&self, idx: usize, type_id: u64) -> Result<(), JsValue> {
        let ptr = self.raw()?;
        unsafe { lmflow_contract_output_set_type(ptr, idx, type_id) };
        Ok(())
    }

    pub fn require_side_packet(&self, name: &str) -> Result<(), JsValue> {
        let ptr = self.raw()?;
        let c_name = CString::new(name)
            .map_err(|_| js_error(code::INVALID_ARG, "side packet name must not contain NUL"))?;
        unsafe { lmflow_contract_require_side_packet(ptr, c_name.as_ptr()) };
        Ok(())
    }

    pub fn set_error(&self, msg: &str) -> Result<(), JsValue> {
        let ptr = self.raw()?;
        let c_msg = CString::new(msg.replace('\0', "\\0")).expect("NUL escaped");
        unsafe { lmflow_contract_set_error(ptr, c_msg.as_ptr()) };
        Ok(())
    }
}

/// Callback-scoped execution context passed to `initialize`, `beginRun`, `process`,
/// `endRun`, and `shutdown` callbacks of a JS kernel.
#[wasm_bindgen]
pub struct WasmContext {
    ptr: Rc<Cell<*mut Context>>,
}

impl WasmContext {
    fn ctx(&self) -> Result<&Context, JsValue> {
        let ptr = self.ptr.get();
        if ptr.is_null() {
            return Err(js_error(
                code::STATE,
                "Context handle is only valid during the kernel callback",
            ));
        }
        Ok(unsafe { &*ptr })
    }

    fn with_ctx_mut<R>(&self, f: impl FnOnce(&mut Context) -> R) -> Result<R, JsValue> {
        let ptr = self.ptr.get();
        if ptr.is_null() {
            return Err(js_error(
                code::STATE,
                "Context handle is only valid during the kernel callback",
            ));
        }
        Ok(f(unsafe { &mut *ptr }))
    }
}

#[wasm_bindgen]
impl WasmContext {
    pub fn node_name(&self) -> Result<String, JsValue> {
        Ok(self.ctx()?.node_name.clone())
    }

    pub fn kernel_name(&self) -> Result<String, JsValue> {
        Ok(self.ctx()?.kernel_name.clone())
    }

    pub fn num_inputs(&self) -> Result<usize, JsValue> {
        Ok(self.ctx()?.in_ports.len())
    }

    pub fn num_outputs(&self) -> Result<usize, JsValue> {
        Ok(self.ctx()?.out_ports.len())
    }

    pub fn termination_kind(&self) -> Result<i32, JsValue> {
        Ok(self.ctx()?.termination_kind)
    }

    pub fn input_timestamp(&self) -> Result<i64, JsValue> {
        Ok(self.ctx()?.input_ts.0)
    }

    pub fn input_id(&self, tag: &str, index: usize) -> Result<Option<usize>, JsValue> {
        Ok(self.ctx()?.in_ports.id_by_tag(tag, index))
    }

    pub fn output_id(&self, tag: &str, index: usize) -> Result<Option<usize>, JsValue> {
        Ok(self.ctx()?.out_ports.id_by_tag(tag, index))
    }

    pub fn input_index(&self, name: &str) -> Result<Option<usize>, JsValue> {
        Ok(self.ctx()?.in_ports.index_by_name(name))
    }

    pub fn output_index(&self, name: &str) -> Result<Option<usize>, JsValue> {
        Ok(self.ctx()?.out_ports.index_by_name(name))
    }

    pub fn input_name(&self, idx: usize) -> Result<Option<String>, JsValue> {
        Ok(self.ctx()?.in_ports.name(idx).map(str::to_owned))
    }

    pub fn output_name(&self, idx: usize) -> Result<Option<String>, JsValue> {
        Ok(self.ctx()?.out_ports.name(idx).map(str::to_owned))
    }

    pub fn input_is_empty(&self, idx: usize) -> Result<bool, JsValue> {
        Ok(self.ctx()?.input(idx).is_none())
    }

    pub fn input_is_done(&self, idx: usize) -> Result<bool, JsValue> {
        Ok(self.ctx()?.inputs_done.get(idx).copied().unwrap_or(false))
    }

    pub fn input_count(&self, idx: usize) -> Result<usize, JsValue> {
        Ok(self.ctx()?.input_count(idx))
    }

    pub fn input(&self, idx: usize) -> Result<Option<WasmPacket>, JsValue> {
        Ok(self.ctx()?.input(idx).cloned().map(WasmPacket::from_core))
    }

    pub fn input_at(&self, idx: usize, k: usize) -> Result<Option<WasmPacket>, JsValue> {
        Ok(self
            .ctx()?
            .input_at(idx, k)
            .cloned()
            .map(WasmPacket::from_core))
    }

    /// Take ownership of input packet `idx` (enables zero-copy in-place mutation when sole owner).
    pub fn take_input(&self, idx: usize) -> Result<WasmPacket, JsValue> {
        self.with_ctx_mut(|c| WasmPacket::from_core(c.take_input(idx)))
    }

    pub fn take_input_at(&self, idx: usize, k: usize) -> Result<WasmPacket, JsValue> {
        self.with_ctx_mut(|c| WasmPacket::from_core(c.take_input_at(idx, k)))
    }

    /// Emit a packet (retaining a shallow ref in `packet`).
    pub fn emit(&self, out_idx: usize, packet: &WasmPacket) -> Result<(), JsValue> {
        let pkt = packet.clone_core()?;
        self.with_ctx_mut(|c| c.emit(out_idx, pkt))?
            .map_err(map_err)
    }

    /// Emit a packet by moving ownership out of `packet` so ref_count stays 1 (zero-copy CoW).
    pub fn emit_take(&self, out_idx: usize, packet: &mut WasmPacket) -> Result<(), JsValue> {
        let pkt = packet.take_core()?;
        self.with_ctx_mut(|c| c.emit(out_idx, pkt))?
            .map_err(map_err)
    }

    pub fn forward(&self, in_idx: usize, out_idx: usize) -> Result<(), JsValue> {
        self.with_ctx_mut(|c| c.forward(in_idx, out_idx))?
            .map_err(map_err)
    }

    pub fn forward_at(&self, in_idx: usize, k: usize, out_idx: usize) -> Result<(), JsValue> {
        self.with_ctx_mut(|c| c.forward_at(in_idx, k, out_idx))?
            .map_err(map_err)
    }

    pub fn set_next_timestamp_bound(&self, out_idx: usize, bound: i64) -> Result<(), JsValue> {
        self.with_ctx_mut(|c| c.set_next_bound(out_idx, Timestamp(bound)))?
            .map_err(map_err)
    }

    pub fn has_option(&self, key: &str) -> Result<bool, JsValue> {
        Ok(self.ctx()?.options.has(key))
    }

    pub fn option_i64(&self, key: &str, default_val: i64) -> Result<i64, JsValue> {
        Ok(self.ctx()?.options.i64(key).unwrap_or(default_val))
    }

    pub fn option_f64(&self, key: &str, default_val: f64) -> Result<f64, JsValue> {
        Ok(self.ctx()?.options.f64(key).unwrap_or(default_val))
    }

    pub fn option_bool(&self, key: &str, default_val: bool) -> Result<bool, JsValue> {
        Ok(self.ctx()?.options.bool(key).unwrap_or(default_val))
    }

    pub fn option_str(&self, key: &str, default_val: &str) -> Result<String, JsValue> {
        Ok(self
            .ctx()?
            .options
            .str(key)
            .unwrap_or(default_val)
            .to_string())
    }

    pub fn options_json(&self) -> Result<String, JsValue> {
        Ok(self.ctx()?.options.json().to_string())
    }

    pub fn has_side_packet(&self, name: &str) -> Result<bool, JsValue> {
        Ok(self.ctx()?.side_packets.contains_key(name))
    }

    pub fn side_packet(&self, name: &str) -> Result<Option<WasmPacket>, JsValue> {
        Ok(self
            .ctx()?
            .side_packets
            .get(name)
            .cloned()
            .map(WasmPacket::from_core))
    }

    pub fn log(&self, level: i32, msg: &str) -> Result<(), JsValue> {
        self.ctx()?.log(level, msg);
        Ok(())
    }

    pub fn set_error(&self, msg: &str) -> Result<(), JsValue> {
        self.with_ctx_mut(|c| c.set_error(msg))
    }

    pub fn counter_add(&self, name: &str, delta: i64) -> Result<(), JsValue> {
        self.ctx()?.shared.counter_add(name, delta);
        Ok(())
    }
}

fn get_optional_method(obj: &JsValue, name: &str) -> Result<Option<Function>, String> {
    let val = Reflect::get(obj, &JsValue::from_str(name))
        .map_err(|e| format!("failed reading method `{name}`: {}", js_value_to_string(e)))?;
    if val.is_undefined() || val.is_null() {
        return Ok(None);
    }
    val.dyn_into::<Function>()
        .map(Some)
        .map_err(|_| format!("kernel property `{name}` must be a function"))
}

unsafe extern "C" fn js_kernel_create(factory: *mut c_void) -> *mut c_void {
    if factory.is_null() {
        return std::ptr::null_mut();
    }
    let name = unsafe { &*(factory as *const String) };
    let factory_fn = JS_KERNELS.with(|map| map.borrow().get(name).map(|e| e.factory.clone()));
    let Some(factory_fn) = factory_fn else {
        return std::ptr::null_mut();
    };
    let Ok(inst_val) = factory_fn.call0(&JsValue::NULL) else {
        return std::ptr::null_mut();
    };
    if !inst_val.is_object() || inst_val.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(Some(process)) = get_optional_method(&inst_val, "process") else {
        return std::ptr::null_mut();
    };
    let Ok(initialize) = get_optional_method(&inst_val, "initialize") else {
        return std::ptr::null_mut();
    };
    let Ok(begin_run) = get_optional_method(&inst_val, "beginRun") else {
        return std::ptr::null_mut();
    };
    let Ok(end_run) = get_optional_method(&inst_val, "endRun") else {
        return std::ptr::null_mut();
    };
    let Ok(shutdown) = get_optional_method(&inst_val, "shutdown") else {
        return std::ptr::null_mut();
    };

    let id = NEXT_INSTANCE_ID.with(|next| {
        let current = next.get();
        next.set(current.wrapping_add(1).max(1));
        current
    });
    JS_INSTANCES.with(|map| {
        map.borrow_mut().insert(
            id,
            JsKernelInstance {
                object: inst_val,
                initialize,
                begin_run,
                process,
                end_run,
                shutdown,
            },
        );
    });
    id as *mut c_void
}

unsafe extern "C" fn js_kernel_get_contract(factory: *mut c_void, contract_ptr: *mut c_void) {
    if factory.is_null() || contract_ptr.is_null() {
        return;
    }
    let name = unsafe { &*(factory as *const String) };
    let cb = JS_KERNELS.with(|map| map.borrow().get(name).and_then(|e| e.get_contract.clone()));
    let Some(cb) = cb else {
        return;
    };
    let (_guard, cell) = PtrScopeGuard::new(contract_ptr as *mut LMFlowContract);
    let handle = WasmContract { ptr: cell };
    let js_handle = JsValue::from(handle);
    if let Err(err) = cb.call1(&JsValue::NULL, &js_handle) {
        let msg = js_value_to_string(err);
        let c_msg = CString::new(msg.replace('\0', "\\0")).expect("NUL escaped");
        unsafe { lmflow_contract_set_error(contract_ptr as *mut LMFlowContract, c_msg.as_ptr()) };
    }
}

fn invoke_ctx_method(
    inst_ptr: *mut c_void,
    ctx_ptr: *mut c_void,
    pick: fn(&JsKernelInstance) -> Option<(JsValue, Function)>,
    extra_args: Option<(u32, Option<String>)>,
) -> i32 {
    if inst_ptr.is_null() || ctx_ptr.is_null() {
        return code::KERNEL;
    }
    let id = inst_ptr as usize;
    let target = JS_INSTANCES.with(|map| map.borrow().get(&id).and_then(pick));
    let Some((this_val, func)) = target else {
        return code::OK;
    };

    let (_guard, cell) = PtrScopeGuard::new(ctx_ptr as *mut Context);
    let handle = WasmContext { ptr: cell };
    let js_ctx = JsValue::from(handle);

    let call_result = match extra_args {
        None => func.call1(&this_val, &js_ctx),
        Some((term_kind, err_msg)) => {
            let js_err = match err_msg {
                Some(s) => JsValue::from_str(&s),
                None => JsValue::NULL,
            };
            func.call3(&this_val, &js_ctx, &JsValue::from(term_kind), &js_err)
        }
    };

    match call_result {
        Ok(_) => {
            let context = unsafe { &*(ctx_ptr as *const Context) };
            if context.error_msg.is_some() {
                code::KERNEL
            } else {
                code::OK
            }
        }
        Err(err) => {
            let context = unsafe { &mut *(ctx_ptr as *mut Context) };
            if context.error_msg.is_none() {
                context.set_error(&js_value_to_string(err));
            }
            code::KERNEL
        }
    }
}

unsafe extern "C" fn js_kernel_initialize(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.initialize.as_ref().map(|f| (i.object.clone(), f.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_begin_run(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.begin_run.as_ref().map(|f| (i.object.clone(), f.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_process(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| Some((i.object.clone(), i.process.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_end_run(
    inst: *mut c_void,
    ctx: *mut c_void,
    term_kind: u32,
    err: *const c_char,
) -> i32 {
    let err_msg = if err.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned(),
        )
    };
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.end_run.as_ref().map(|f| (i.object.clone(), f.clone())),
        Some((term_kind, err_msg)),
    )
}

unsafe extern "C" fn js_kernel_shutdown(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.shutdown.as_ref().map(|f| (i.object.clone(), f.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_destroy(inst: *mut c_void) {
    if inst.is_null() {
        return;
    }
    let id = inst as usize;
    JS_INSTANCES.with(|map| {
        map.borrow_mut().remove(&id);
    });
}

const JS_KERNEL_VTABLE: KernelVTable = KernelVTable {
    create: Some(js_kernel_create),
    get_contract: Some(js_kernel_get_contract),
    initialize: Some(js_kernel_initialize),
    begin_run: Some(js_kernel_begin_run),
    process: Some(js_kernel_process),
    end_run: Some(js_kernel_end_run),
    shutdown: Some(js_kernel_shutdown),
    destroy: Some(js_kernel_destroy),
};

/// Register (or hot-replace) a JavaScript kernel under `name`.
///
/// - `factory` is invoked once per node instance and must return an object implementing at least
///   `process(ctx)` (plus optional `initialize(ctx)`, `beginRun(ctx)`, `endRun(ctx, kind, err)`,
///   and `shutdown(ctx)`).
/// - `get_contract` is optional and receives a callback-scoped `WasmContract`.
///
/// Re-registering an existing JS kernel name updates its JS factory/contract in place so live
/// editors and test suites can iterate cleanly; attempting to overwrite a non-JS native kernel
/// fails with `LMFLOW_ERR_INVALID_ARG`.
#[wasm_bindgen]
pub fn register_js_kernel(
    name: &str,
    factory: Function,
    get_contract: Option<Function>,
) -> Result<(), JsValue> {
    if name.is_empty() {
        return Err(js_error(code::INVALID_ARG, "kernel name must not be empty"));
    }
    let already_js = JS_KERNELS.with(|map| map.borrow().contains_key(name));
    if already_js {
        JS_KERNELS.with(|map| {
            map.borrow_mut().insert(
                name.to_string(),
                JsKernelEntry {
                    factory,
                    get_contract,
                },
            );
        });
        return Ok(());
    }

    // Reserve JS entry first, then register into lmflow's global registry; roll back on error.
    JS_KERNELS.with(|map| {
        map.borrow_mut().insert(
            name.to_string(),
            JsKernelEntry {
                factory,
                get_contract,
            },
        );
    });

    let leaked_name = Box::into_raw(Box::new(name.to_string()));
    let result = unsafe {
        lmflow::kernel::register_kernel(
            name,
            JS_KERNEL_VTABLE,
            leaked_name as *mut c_void,
            KernelLanguage::Unknown,
        )
    };
    if let Err(err) = result {
        // Reclaim leaked name and undo JS table entry when registration failed.
        unsafe { drop(Box::from_raw(leaked_name)) };
        JS_KERNELS.with(|map| {
            map.borrow_mut().remove(name);
        });
        return Err(map_err(err));
    }
    Ok(())
}
