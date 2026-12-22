//! C ABI:算子注册与 Contract(端口类型契约)
//!
//! 由 [`super`](../index.html) 的分节拆出 —— 见 `ffi/mod.rs` 的模块头注释,
//! 那里定义了整层的约定(catch_unwind 包裹、last_error、空指针检查、布局钉死)。
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void};

use crate::kernel::KernelLanguage;
use crate::runtime::{self};
use crate::status::Error;

use super::*;

// ---------------------------------------------------------------- 算子注册

/// Instance/run lifecycle table for C ABI version 6.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowKernelVTable {
    pub create: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub get_contract: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContract)>,
    pub initialize: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    pub begin_run: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    pub process: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    /// Immutable snapshot: kind is 0 normal, 1 error, 2 cancelled; error text is borrowed UTF-8.
    pub end_run:
        Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext, u32, *const c_char) -> i32>,
    pub shutdown: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[no_mangle]
pub extern "C" fn lmflow_kernel_abi_version() -> u32 {
    super::ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_register_kernel(
    name: *const c_char,
    vt: *const LMFlowKernelVTable,
    factory: *mut c_void,
) -> i32 {
    register_kernel_impl(name, vt, factory, KernelLanguage::Unknown)
}

/// Optional live-option update callback for Core ABI v6 kernels.
pub type LMFlowOnOptionsUpdatedFn = unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32;

/// Optional additive hooks for Core ABI v6 kernels (sized via `struct_size` for
/// forward/backward ABI compatibility).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LMFlowKernelHooks {
    pub struct_size: u32,
    pub on_options_updated: Option<LMFlowOnOptionsUpdatedFn>,
}

/// One kernel hook registration entry used by `lmflow_register_plugin_batch_with_hooks`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowKernelHooksRegistration {
    pub name: *const c_char,
    pub hooks: *const LMFlowKernelHooks,
}

const MIN_KERNEL_HOOKS_SIZE: usize = std::mem::size_of::<LMFlowKernelHooks>();

unsafe fn convert_hooks(
    hooks: *const LMFlowKernelHooks,
) -> crate::status::Result<crate::kernel::KernelHooks> {
    if hooks.is_null() {
        return Err(Error::InvalidArg("kernel hooks pointer is null".into()));
    }
    // Read only struct_size first so a short/corrupt struct never reads out of bounds.
    let struct_size = std::ptr::addr_of!((*hooks).struct_size).read() as usize;
    if struct_size < MIN_KERNEL_HOOKS_SIZE {
        return Err(Error::InvalidArg(format!(
            "kernel hooks struct_size {struct_size} is smaller than minimum {MIN_KERNEL_HOOKS_SIZE}"
        )));
    }
    let h = *hooks;
    let on_options_updated = h.on_options_updated.map(|f| {
        std::mem::transmute::<
            unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
        >(f)
    });
    Ok(crate::kernel::KernelHooks { on_options_updated })
}

/// Attach optional additive Core ABI v6 hooks (e.g. `on_options_updated`) to an
/// already-registered kernel without breaking `LMFlowKernelVTable` layout.
#[no_mangle]
pub unsafe extern "C" fn lmflow_register_kernel_hooks(
    name: *const c_char,
    hooks: *const LMFlowKernelHooks,
) -> i32 {
    guard(|| {
        let Some(name) = cstr(name).filter(|s| !s.is_empty()) else {
            return fail(Error::InvalidArg(
                "kernel name is empty or invalid UTF-8".into(),
            ));
        };
        let converted = match convert_hooks(hooks) {
            Ok(h) => h,
            Err(e) => return fail(e),
        };
        to_status(crate::kernel::register_kernel_hooks(name, converted))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_register_kernel_with_language(
    name: *const c_char,
    vt: *const LMFlowKernelVTable,
    factory: *mut c_void,
    language: u32,
) -> i32 {
    let language = match language {
        0 => KernelLanguage::Unknown,
        1 => KernelLanguage::Rust,
        2 => KernelLanguage::Cpp,
        3 => KernelLanguage::Python,
        4 => KernelLanguage::C,
        other => {
            return guard(|| {
                fail(Error::InvalidArg(format!(
                    "unknown kernel implementation language id {other}"
                )))
            })
        }
    };
    register_kernel_impl(name, vt, factory, language)
}

unsafe fn register_kernel_impl(
    name: *const c_char,
    vt: *const LMFlowKernelVTable,
    factory: *mut c_void,
    language: KernelLanguage,
) -> i32 {
    guard(|| {
        let Some(n) = cstr(name).filter(|name| !name.is_empty()) else {
            return fail(Error::InvalidArg(
                "kernel name is empty or not UTF-8".into(),
            ));
        };
        if vt.is_null() {
            return fail(Error::InvalidArg(format!("kernel `{n}` vtable is null")));
        }
        // SAFETY: the public C entry point requires vt to point to a valid table for this call;
        // register_kernel_impl checked it is non-null. Callback code and factory storage are
        // retained by the C caller/plugin contract for the registration lifetime.
        unsafe {
            to_status(crate::kernel::register_kernel(
                n,
                convert(*vt),
                factory,
                language,
            ))
        }
    })
}

fn convert(v: LMFlowKernelVTable) -> crate::kernel::KernelVTable {
    // SAFETY: the public and internal repr(C) tables have identical callback ABIs.
    unsafe {
        type CtxFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
        type EndFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_char) -> i32;
        type ContractFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
        crate::kernel::KernelVTable {
            create: v.create,
            get_contract: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContract)>,
                Option<ContractFn>,
            >(v.get_contract),
            initialize: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.initialize),
            begin_run: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.begin_run),
            process: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.process),
            end_run: std::mem::transmute::<
                Option<
                    unsafe extern "C" fn(
                        *mut c_void,
                        *mut LMFlowContext,
                        u32,
                        *const c_char,
                    ) -> i32,
                >,
                Option<EndFn>,
            >(v.end_run),
            shutdown: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.shutdown),
            destroy: v.destroy,
        }
    }
}

/// Publish a complete plugin registration batch after the loader has staged callbacks.
///
/// Rust host wrapper for converting the public C vtable layout before atomic publication.
/// C callers use lmflow_register_plugin_batch; both paths share the same core transaction.
///
/// # Safety
/// Every kernel entry must satisfy the callback-code, factory, instance-ownership, ABI and
/// concurrency requirements of [`crate::kernel::register_kernel`]. The vtable values and strings
/// are copied, but callback code and factory storage must outlive use of the registration.
///
/// ```compile_fail,E0133
/// use lmflow::ffi::register_plugin_batch;
/// # fn main() {
/// register_plugin_batch(Vec::new(), Vec::new());
/// # }
/// ```
pub unsafe fn register_plugin_batch(
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    types: Vec<(u64, String, usize, usize)>,
) -> crate::status::Result<()> {
    let mut converted = Vec::with_capacity(kernels.len());
    for (name, vtable, factory, language) in kernels {
        let language = match language {
            0 => KernelLanguage::Unknown,
            1 => KernelLanguage::Rust,
            2 => KernelLanguage::Cpp,
            3 => KernelLanguage::Python,
            4 => KernelLanguage::C,
            other => {
                return Err(crate::status::Error::InvalidArg(format!(
                    "unknown kernel implementation language id {other}"
                )));
            }
        };
        converted.push((name, convert(vtable), factory, language));
    }
    // SAFETY: this unsafe wrapper's caller guarantees the same callback/factory lifetime and
    // instance contracts required by the core raw registration API.
    unsafe { crate::kernel::register_plugin_batch(converted, types) }
}

/// Atomically register a plugin's staged kernels, custom types, and optional hooks.
pub unsafe fn register_plugin_batch_with_hooks(
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    types: Vec<(u64, String, usize, usize)>,
    hooks: Vec<(String, LMFlowKernelHooks)>,
) -> crate::status::Result<()> {
    let mut converted = Vec::with_capacity(kernels.len());
    for (name, vtable, factory, language) in kernels {
        let language = match language {
            0 => KernelLanguage::Unknown,
            1 => KernelLanguage::Rust,
            2 => KernelLanguage::Cpp,
            3 => KernelLanguage::Python,
            4 => KernelLanguage::C,
            other => {
                return Err(crate::status::Error::InvalidArg(format!(
                    "unknown kernel implementation language id {other}"
                )));
            }
        };
        converted.push((name, convert(vtable), factory, language));
    }
    let mut converted_hooks = Vec::with_capacity(hooks.len());
    for (name, hook) in hooks {
        let h = unsafe { convert_hooks(&hook as *const LMFlowKernelHooks)? };
        converted_hooks.push((name, h));
    }
    unsafe { crate::kernel::register_plugin_batch_with_hooks(converted, types, converted_hooks) }
}

/// One kernel registration entry used by the host-side plugin batch API.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowKernelRegistration {
    pub name: *const c_char,
    pub vtable: *const LMFlowKernelVTable,
    pub factory: *mut c_void,
    pub language: u32,
}

/// One custom type registration entry used by the host-side plugin batch API.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowTypeRegistration {
    pub type_id: u64,
    pub name: *const c_char,
    pub size: usize,
    pub align: usize,
}

/// Atomically register a plugin's staged kernels and custom types.
///
/// The input arrays and their strings/vtables are borrowed only for this call. The engine copies
/// all registration data before returning. Callback code and factory storage must remain valid
/// while registered kernels may be instantiated or executed; dynamic-plugin hosts must retain
/// the containing library (LMFlow's built-in loaders pin it until process exit).
#[no_mangle]
pub unsafe extern "C" fn lmflow_register_plugin_batch(
    kernels: *const LMFlowKernelRegistration,
    kernel_count: usize,
    types: *const LMFlowTypeRegistration,
    type_count: usize,
) -> i32 {
    guard(|| {
        if (kernel_count != 0 && kernels.is_null()) || (type_count != 0 && types.is_null()) {
            return fail(crate::status::Error::InvalidArg(
                "plugin registration batch received a null array".into(),
            ));
        }

        let kernel_entries = if kernel_count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(kernels, kernel_count)
        };
        let type_entries = if type_count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(types, type_count)
        };

        let mut staged_kernels = Vec::with_capacity(kernel_count);
        for entry in kernel_entries {
            let Some(name) = cstr(entry.name).filter(|name| !name.is_empty()) else {
                return fail(crate::status::Error::InvalidArg(
                    "plugin batch contains an empty or invalid kernel name".into(),
                ));
            };
            if entry.vtable.is_null() {
                return fail(crate::status::Error::InvalidArg(format!(
                    "plugin batch kernel {name} has a null vtable"
                )));
            }
            staged_kernels.push((
                name.to_string(),
                *entry.vtable,
                entry.factory,
                entry.language,
            ));
        }

        let mut staged_types = Vec::with_capacity(type_count);
        for entry in type_entries {
            let Some(name) = cstr(entry.name).filter(|name| !name.is_empty()) else {
                return fail(crate::status::Error::InvalidArg(
                    "plugin batch contains an empty or invalid type name".into(),
                ));
            };
            staged_types.push((entry.type_id, name.to_string(), entry.size, entry.align));
        }

        // SAFETY: the C entry point borrows valid registration arrays for this call; callback
        // code and factory storage must remain valid for the registration lifetime.
        unsafe { to_status(register_plugin_batch(staged_kernels, staged_types)) }
    })
}

/// Atomically register a plugin's staged kernels, custom types, and optional additive hooks.
#[no_mangle]
pub unsafe extern "C" fn lmflow_register_plugin_batch_with_hooks(
    kernels: *const LMFlowKernelRegistration,
    kernel_count: usize,
    types: *const LMFlowTypeRegistration,
    type_count: usize,
    hooks: *const LMFlowKernelHooksRegistration,
    hook_count: usize,
) -> i32 {
    guard(|| {
        if (kernel_count != 0 && kernels.is_null())
            || (type_count != 0 && types.is_null())
            || (hook_count != 0 && hooks.is_null())
        {
            return fail(crate::status::Error::InvalidArg(
                "plugin registration batch received a null array".into(),
            ));
        }

        let kernel_entries = if kernel_count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(kernels, kernel_count)
        };
        let type_entries = if type_count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(types, type_count)
        };
        let hook_entries = if hook_count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(hooks, hook_count)
        };

        let mut staged_kernels = Vec::with_capacity(kernel_count);
        for entry in kernel_entries {
            let Some(name) = cstr(entry.name).filter(|name| !name.is_empty()) else {
                return fail(crate::status::Error::InvalidArg(
                    "plugin batch contains an empty or invalid kernel name".into(),
                ));
            };
            if entry.vtable.is_null() {
                return fail(crate::status::Error::InvalidArg(format!(
                    "plugin batch kernel {name} has a null vtable"
                )));
            }
            staged_kernels.push((
                name.to_string(),
                *entry.vtable,
                entry.factory,
                entry.language,
            ));
        }

        let mut staged_types = Vec::with_capacity(type_count);
        for entry in type_entries {
            let Some(name) = cstr(entry.name).filter(|name| !name.is_empty()) else {
                return fail(crate::status::Error::InvalidArg(
                    "plugin batch contains an empty or invalid type name".into(),
                ));
            };
            staged_types.push((entry.type_id, name.to_string(), entry.size, entry.align));
        }

        let mut staged_hooks = Vec::with_capacity(hook_count);
        for entry in hook_entries {
            let Some(name) = cstr(entry.name).filter(|name| !name.is_empty()) else {
                return fail(crate::status::Error::InvalidArg(
                    "plugin batch contains an empty or invalid hook kernel name".into(),
                ));
            };
            if entry.hooks.is_null() {
                return fail(crate::status::Error::InvalidArg(format!(
                    "plugin batch kernel hook {name} has a null hooks pointer"
                )));
            }
            let struct_size = std::ptr::addr_of!((*entry.hooks).struct_size).read() as usize;
            if struct_size < MIN_KERNEL_HOOKS_SIZE {
                return fail(crate::status::Error::InvalidArg(format!(
                    "plugin batch kernel hook {name} struct_size {struct_size} < {MIN_KERNEL_HOOKS_SIZE}"
                )));
            }
            staged_hooks.push((name.to_string(), *entry.hooks));
        }

        unsafe {
            to_status(register_plugin_batch_with_hooks(
                staged_kernels,
                staged_types,
                staged_hooks,
            ))
        }
    })
}

// ---------------------------------------------------------------- Contract

#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_num_inputs(c: *const LMFlowContract) -> usize {
    guard_val(0, || contract_ref(c).map_or(0, Contract::num_inputs))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_num_outputs(c: *const LMFlowContract) -> usize {
    guard_val(0, || contract_ref(c).map_or(0, Contract::num_outputs))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_id(
    c: *const LMFlowContract,
    tag: *const c_char,
    index: usize,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_ref(c) else {
            return INVALID_ID;
        };
        x.input_id(cstr(tag).unwrap_or(""), index)
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_id(
    c: *const LMFlowContract,
    tag: *const c_char,
    index: usize,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_ref(c) else {
            return INVALID_ID;
        };
        x.output_id(cstr(tag).unwrap_or(""), index)
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_index(
    c: *const LMFlowContract,
    name: *const c_char,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_ref(c) else {
            return INVALID_ID;
        };
        x.input_index_by_name(cstr(name).unwrap_or(""))
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_index(
    c: *const LMFlowContract,
    name: *const c_char,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_ref(c) else {
            return INVALID_ID;
        };
        x.output_index_by_name(cstr(name).unwrap_or(""))
            .unwrap_or(INVALID_ID)
    })
}

/// contract 阶段的端口名指针需要一个稳定住处;用进程级 arena。
fn contract_arena() -> &'static runtime::CStrArena {
    static A: std::sync::LazyLock<runtime::CStrArena> =
        std::sync::LazyLock::new(runtime::CStrArena::default);
    &A
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_name(
    c: *const LMFlowContract,
    idx: usize,
) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        contract_ref(c)
            .and_then(|x| x.input_name(idx).map(|s| contract_arena().intern(s)))
            .unwrap_or(c"".as_ptr())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_name(
    c: *const LMFlowContract,
    idx: usize,
) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        contract_ref(c)
            .and_then(|x| x.output_name(idx).map(|s| contract_arena().intern(s)))
            .unwrap_or(c"".as_ptr())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_set_any(c: *mut LMFlowContract, idx: usize) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            x.set_input_type(idx, 0);
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_set_any(c: *mut LMFlowContract, idx: usize) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            x.set_output_type(idx, 0);
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_set_type(
    c: *mut LMFlowContract,
    idx: usize,
    type_id: u64,
) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            x.set_input_type(idx, type_id);
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_set_type(
    c: *mut LMFlowContract,
    idx: usize,
    type_id: u64,
) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            x.set_output_type(idx, type_id);
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_require_side_packet(
    c: *mut LMFlowContract,
    name: *const c_char,
) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            if let Some(name) = cstr(name).filter(|name| !name.is_empty()) {
                x.require_side_packet(name);
            } else {
                x.record_error("required side packet name must not be empty or invalid UTF-8");
            }
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_set_error(c: *mut LMFlowContract, message: *const c_char) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            let message = cstr(message)
                .filter(|message| !message.is_empty())
                .unwrap_or("GetContract failed without a valid UTF-8 error message");
            x.record_error(message);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn contract_read_only_accessors_work_through_shared_const_ref() {
        use std::sync::Arc;
        let inputs = Arc::new(
            crate::kernel::PortTable::build(&["A:in_a".into(), "in_b".into()], "test").unwrap(),
        );
        let outputs =
            Arc::new(crate::kernel::PortTable::build(&["OUT:out_a".into()], "test").unwrap());
        let contract = Contract::new(inputs, outputs);
        // Taking a genuinely shared `&Contract` reference guarantees Miri rejects any
        // hidden `&mut Contract` fabrication under Stacked/Tree Borrows.
        let shared: &Contract = &contract;
        let ptr = shared as *const Contract as *const LMFlowContract;

        unsafe {
            assert_eq!(lmflow_contract_num_inputs(ptr), 2);
            assert_eq!(lmflow_contract_num_outputs(ptr), 1);
            assert_eq!(lmflow_contract_input_id(ptr, c"A".as_ptr(), 0), 0);
            assert_eq!(lmflow_contract_output_id(ptr, c"OUT".as_ptr(), 0), 0);
            assert_eq!(lmflow_contract_input_index(ptr, c"in_b".as_ptr()), 1);
            assert_eq!(lmflow_contract_output_index(ptr, c"out_a".as_ptr()), 0);
            assert_eq!(
                CStr::from_ptr(lmflow_contract_input_name(ptr, 0))
                    .to_str()
                    .unwrap(),
                "in_a"
            );
            assert_eq!(
                CStr::from_ptr(lmflow_contract_output_name(ptr, 0))
                    .to_str()
                    .unwrap(),
                "out_a"
            );
        }
    }

    #[test]
    fn contract_probe_read_only_accessors_work_through_shared_const_ref() {
        let mut contract = Contract::new_probe(2, 1);
        assert!(contract.is_probing());
        let shared: &Contract = &contract;
        let const_ptr = shared as *const Contract as *const LMFlowContract;

        let tagged_in = unsafe {
            assert_eq!(lmflow_contract_num_inputs(const_ptr), 2);
            assert_eq!(lmflow_contract_num_outputs(const_ptr), 1);
            let id = lmflow_contract_input_id(const_ptr, c"VIDEO".as_ptr(), 0);
            assert_ne!(id, INVALID_ID);
            assert_eq!(
                lmflow_contract_input_id(const_ptr, c"VIDEO".as_ptr(), 0),
                id
            );
            assert_eq!(
                lmflow_contract_input_index(const_ptr, c"any".as_ptr()),
                INVALID_ID
            );
            assert_eq!(
                CStr::from_ptr(lmflow_contract_input_name(const_ptr, 0))
                    .to_str()
                    .unwrap(),
                ""
            );
            id
        };

        let mut_ptr = &mut contract as *mut Contract as *mut LMFlowContract;
        unsafe {
            lmflow_contract_input_set_type(mut_ptr, tagged_in, crate::packet::type_id::BUFFER);
            lmflow_contract_output_set_any(mut_ptr, 0);
            lmflow_contract_require_side_packet(mut_ptr, c"calibration".as_ptr());
        }
        assert_eq!(contract.required_side_packets, vec!["calibration"]);
        assert!(contract.take_error().is_none());
    }
}
