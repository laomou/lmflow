//! C ABI:算子注册与 Contract(端口类型契约)
//!
//! 由 [`super`](../index.html) 的分节拆出 —— 见 `ffi/mod.rs` 的模块头注释,
//! 那里定义了整层的约定(catch_unwind 包裹、last_error、空指针检查、布局钉死)。
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void};

use crate::kernel::{KernelLanguage, KernelVTable};
use crate::runtime::{self};
use crate::status::Error;

use super::*;

// ---------------------------------------------------------------- 算子注册

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowKernelVTable {
    pub create: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub get_contract: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContract)>,
    pub open: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    pub process: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    pub close: Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

/// Version 5 instance/run lifecycle table. This type is independent of the frozen v4 table.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowKernelV5Table {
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
pub extern "C" fn lmflow_kernel_abi_version_v5() -> u32 {
    super::ABI_VERSION_V5
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_register_kernel_v5(
    name: *const c_char,
    vt: *const LMFlowKernelV5Table,
    factory: *mut c_void,
) -> i32 {
    register_kernel_v5_impl(name, vt, factory, KernelLanguage::Unknown)
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_register_kernel_v5_with_language(
    name: *const c_char,
    vt: *const LMFlowKernelV5Table,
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
    register_kernel_v5_impl(name, vt, factory, language)
}

unsafe fn register_kernel_v5_impl(
    name: *const c_char,
    vt: *const LMFlowKernelV5Table,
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
            return fail(Error::InvalidArg(format!("kernel `{n}` v5 vtable is null")));
        }
        to_status(crate::kernel::register_kernel_v5(
            n,
            convert_v5(*vt),
            factory,
            language,
        ))
    })
}

fn convert_v5(v: LMFlowKernelV5Table) -> crate::kernel::KernelV5Table {
    // SAFETY: the public and internal repr(C) tables have identical callback ABIs.
    unsafe {
        type CtxFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
        type EndFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_char) -> i32;
        type ContractFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
        crate::kernel::KernelV5Table {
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

#[no_mangle]
pub unsafe extern "C" fn lmflow_register_kernel(
    name: *const c_char,
    vt: *const LMFlowKernelVTable,
    factory: *mut c_void,
) -> i32 {
    register_kernel_impl(name, vt, factory, KernelLanguage::Unknown)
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
        let Some(n) = cstr(name) else {
            return fail(Error::InvalidArg(
                "kernel name is empty or not UTF-8".into(),
            ));
        };
        if vt.is_null() {
            return fail(Error::InvalidArg(format!("kernel `{n}` vtable is null")));
        }
        let v = &*vt;
        // LMFlowKernelVTable 与 KernelVTable 布局相同,只是 ctx 参数的具体类型不同
        // LMFlowKernelVTable 与 KernelVTable 的函数指针 ABI 完全相同,仅上下文参数的
        // 具名类型不同(LMFlowContext*/LMFlowContract* ↔ void*)。显式标注转换目标类型。
        type CtxFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
        type ContractFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
        let converted = KernelVTable {
            create: v.create,
            get_contract: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContract)>,
                Option<ContractFn>,
            >(v.get_contract),
            open: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.open),
            process: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.process),
            close: std::mem::transmute::<
                Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                Option<CtxFn>,
            >(v.close),
            destroy: v.destroy,
        };
        to_status(crate::kernel::register_with_language(
            n, converted, factory, language,
        ))
    })
}

/// Publish a complete plugin registration batch after the loader has staged callbacks.
///
/// Rust host wrapper for converting the public C vtable layout before atomic publication.
/// C callers use lmflow_register_plugin_batch; both paths share the same core transaction.
pub fn register_plugin_batch(
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    types: Vec<(u64, String, usize, usize)>,
) -> crate::status::Result<()> {
    type CtxFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    type ContractFn = unsafe extern "C" fn(*mut c_void, *mut c_void);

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
        // SAFETY: LMFlowKernelVTable and KernelVTable are repr(C) layouts with identical
        // callback ABI; the opaque context/contract pointer names are the only type difference.
        let vtable = unsafe {
            KernelVTable {
                create: vtable.create,
                get_contract: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContract)>,
                    Option<ContractFn>,
                >(vtable.get_contract),
                open: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                    Option<CtxFn>,
                >(vtable.open),
                process: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                    Option<CtxFn>,
                >(vtable.process),
                close: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                    Option<CtxFn>,
                >(vtable.close),
                destroy: vtable.destroy,
            }
        };
        converted.push((name, vtable, factory, language));
    }

    crate::kernel::register_plugin_batch(converted, types)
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

        to_status(register_plugin_batch(staged_kernels, staged_types))
    })
}

/// Host-side v5 batch conversion. Publication is atomic across kernels and types.
pub fn register_plugin_batch_v5(
    kernels: Vec<(String, LMFlowKernelV5Table, *mut c_void, u32)>,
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
                )))
            }
        };
        converted.push((name, convert_v5(vtable), factory, language));
    }
    crate::kernel::register_plugin_batch_v5(converted, types)
}

/// Rust host wrapper for one plugin batch containing both frozen-v4 and v5 kernels.
pub fn register_plugin_batch_mixed(
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    kernels_v5: Vec<(String, LMFlowKernelV5Table, *mut c_void, u32)>,
    types: Vec<(u64, String, usize, usize)>,
) -> crate::status::Result<()> {
    let convert_language = |language: u32| match language {
        0 => Ok(KernelLanguage::Unknown),
        1 => Ok(KernelLanguage::Rust),
        2 => Ok(KernelLanguage::Cpp),
        3 => Ok(KernelLanguage::Python),
        4 => Ok(KernelLanguage::C),
        other => Err(crate::status::Error::InvalidArg(format!(
            "unknown kernel implementation language id {other}"
        ))),
    };
    let mut converted = Vec::with_capacity(kernels.len());
    for (name, vtable, factory, language) in kernels {
        let language = convert_language(language)?;
        type CtxFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
        type ContractFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
        let vtable = unsafe {
            KernelVTable {
                create: vtable.create,
                get_contract: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContract)>,
                    Option<ContractFn>,
                >(vtable.get_contract),
                open: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                    Option<CtxFn>,
                >(vtable.open),
                process: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                    Option<CtxFn>,
                >(vtable.process),
                close: std::mem::transmute::<
                    Option<unsafe extern "C" fn(*mut c_void, *mut LMFlowContext) -> i32>,
                    Option<CtxFn>,
                >(vtable.close),
                destroy: vtable.destroy,
            }
        };
        converted.push((name, vtable, factory, language));
    }
    let mut converted_v5 = Vec::with_capacity(kernels_v5.len());
    for (name, vtable, factory, language) in kernels_v5 {
        converted_v5.push((
            name,
            convert_v5(vtable),
            factory,
            convert_language(language)?,
        ));
    }
    crate::kernel::register_plugin_batch_mixed(converted, converted_v5, types)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowKernelV5Registration {
    pub name: *const c_char,
    pub vtable: *const LMFlowKernelV5Table,
    pub factory: *mut c_void,
    pub language: u32,
}

/// Atomically register a v5 plugin batch. Input storage is borrowed only for this call.
#[no_mangle]
pub unsafe extern "C" fn lmflow_register_plugin_batch_v5(
    kernels: *const LMFlowKernelV5Registration,
    kernel_count: usize,
    types: *const LMFlowTypeRegistration,
    type_count: usize,
) -> i32 {
    guard(|| {
        if (kernel_count != 0 && kernels.is_null()) || (type_count != 0 && types.is_null()) {
            return fail(Error::InvalidArg(
                "v5 plugin batch received a null array".into(),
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
                return fail(Error::InvalidArg(
                    "v5 batch contains an empty or invalid kernel name".into(),
                ));
            };
            if entry.vtable.is_null() {
                return fail(Error::InvalidArg(format!(
                    "v5 batch kernel {name} has a null vtable"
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
                return fail(Error::InvalidArg(
                    "v5 batch contains an empty or invalid type name".into(),
                ));
            };
            staged_types.push((entry.type_id, name.to_string(), entry.size, entry.align));
        }
        to_status(register_plugin_batch_v5(staged_kernels, staged_types))
    })
}

// ---------------------------------------------------------------- Contract

#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_num_inputs(c: *const LMFlowContract) -> usize {
    guard_val(0, || {
        contract_mut(c as *mut LMFlowContract).map_or(0, |x| x.inputs.len())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_num_outputs(c: *const LMFlowContract) -> usize {
    guard_val(0, || {
        contract_mut(c as *mut LMFlowContract).map_or(0, |x| x.outputs.len())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_id(
    c: *const LMFlowContract,
    tag: *const c_char,
    index: usize,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_mut(c as *mut LMFlowContract) else {
            return INVALID_ID;
        };
        x.inputs
            .id_by_tag(cstr(tag).unwrap_or(""), index)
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
        let Some(x) = contract_mut(c as *mut LMFlowContract) else {
            return INVALID_ID;
        };
        x.outputs
            .id_by_tag(cstr(tag).unwrap_or(""), index)
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_index(
    c: *const LMFlowContract,
    name: *const c_char,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_mut(c as *mut LMFlowContract) else {
            return INVALID_ID;
        };
        x.inputs
            .index_by_name(cstr(name).unwrap_or(""))
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_index(
    c: *const LMFlowContract,
    name: *const c_char,
) -> usize {
    guard_val(INVALID_ID, || {
        let Some(x) = contract_mut(c as *mut LMFlowContract) else {
            return INVALID_ID;
        };
        x.outputs
            .index_by_name(cstr(name).unwrap_or(""))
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
        contract_mut(c as *mut LMFlowContract)
            .and_then(|x| x.inputs.name(idx).map(|s| contract_arena().intern(s)))
            .unwrap_or(c"".as_ptr())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_name(
    c: *const LMFlowContract,
    idx: usize,
) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        contract_mut(c as *mut LMFlowContract)
            .and_then(|x| x.outputs.name(idx).map(|s| contract_arena().intern(s)))
            .unwrap_or(c"".as_ptr())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_input_set_any(c: *mut LMFlowContract, idx: usize) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            if let Some(s) = x.input_types.get_mut(idx) {
                *s = 0;
            } else {
                x.record_error(format!(
                    "input port index {idx} is out of range (num_inputs={})",
                    x.input_types.len()
                ));
            }
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_contract_output_set_any(c: *mut LMFlowContract, idx: usize) {
    guard_val((), || {
        if let Some(x) = contract_mut(c) {
            if let Some(s) = x.output_types.get_mut(idx) {
                *s = 0;
            } else {
                x.record_error(format!(
                    "output port index {idx} is out of range (num_outputs={})",
                    x.output_types.len()
                ));
            }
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
            if let Some(s) = x.input_types.get_mut(idx) {
                *s = type_id;
            } else {
                x.record_error(format!(
                    "input port index {idx} is out of range (num_inputs={})",
                    x.input_types.len()
                ));
            }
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
            if let Some(s) = x.output_types.get_mut(idx) {
                *s = type_id;
            } else {
                x.record_error(format!(
                    "output port index {idx} is out of range (num_outputs={})",
                    x.output_types.len()
                ));
            }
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
                x.required_side_packets.push(name.to_string());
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
