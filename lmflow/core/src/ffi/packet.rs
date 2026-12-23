//! C ABI:Packet 跨界表示、内建类型构造/读取、LMFlowBuffer
//!
//! 由 [`super`](../index.html) 的分节拆出 —— 见 `ffi/mod.rs` 的模块头注释,
//! 那里定义了整层的约定(catch_unwind 包裹、last_error、空指针检查、布局钉死)。
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void};
use std::sync::Arc;

use crate::buffer_pool::{self, BufferAllocation, BufferPool};
use crate::metadata::MetadataValue;
use crate::packet::{
    self, AlignedBytes, BufferData, BufferView, Builtin, ExternalBuffer, Packet, PacketBody,
    Payload, ValidatedStridedLayout,
};
use crate::runtime::{self, last_error};
use crate::status::{code, Error};
use crate::timestamp::Timestamp;

use super::*;

// ---------------------------------------------------------------- Packet 跨界

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowPacket {
    pub payload: *mut c_void,
    pub type_id: u64,
    pub timestamp: i64,
    pub owner: *mut c_void,
    pub drop_fn: Option<unsafe extern "C" fn(*mut c_void)>,
}

impl Default for LMFlowPacket {
    fn default() -> Self {
        Self {
            payload: std::ptr::null_mut(),
            type_id: 0,
            timestamp: Timestamp::unset().0,
            owner: std::ptr::null_mut(),
            drop_fn: None,
        }
    }
}

/// **借用**形态:不增加引用计数,调用方不得 drop。
pub fn borrow_packet(p: &Packet) -> LMFlowPacket {
    match p.arc_ref() {
        Some(arc) => LMFlowPacket {
            payload: arc.payload.data_ptr(),
            type_id: arc.payload.type_id(),
            timestamp: p.timestamp().0,
            owner: Arc::as_ptr(arc) as *mut c_void,
            drop_fn: None,
        },
        None => LMFlowPacket {
            timestamp: p.timestamp().0,
            ..Default::default()
        },
    }
}

/// **移交**形态:把一份引用交给调用方,调用方须 emit/send 或 lmflow_packet_drop。
pub fn own_packet(p: Packet) -> LMFlowPacket {
    let ts = p.timestamp().0;
    match p.into_arc() {
        Some(arc) => {
            let payload = arc.payload.data_ptr();
            let type_id = arc.payload.type_id();
            LMFlowPacket {
                payload,
                type_id,
                timestamp: ts,
                owner: Arc::into_raw(arc) as *mut c_void,
                drop_fn: None,
            }
        }
        None => LMFlowPacket {
            timestamp: ts,
            ..Default::default()
        },
    }
}

/// 接管一个跨界包(消耗调用方的那份所有权)。
///
/// # Safety
/// `fp` 必须是调用方拥有的包(owner 非空,或 payload+drop_fn 的自建包)。
pub unsafe fn take_packet(fp: LMFlowPacket) -> Packet {
    let ts = Timestamp(fp.timestamp);
    if !fp.owner.is_null() {
        let arc = Arc::from_raw(fp.owner as *const PacketBody);
        Packet::from_arc(arc, ts)
    } else if !fp.payload.is_null() {
        Packet::from_foreign(fp.payload, fp.type_id, fp.drop_fn).at(ts)
    } else {
        Packet::empty().at(ts)
    }
}

#[no_mangle]
pub extern "C" fn lmflow_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn lmflow_last_error() -> *const c_char {
    last_error::get()
}

#[no_mangle]
pub extern "C" fn lmflow_set_log_callback(
    cb: Option<unsafe extern "C" fn(*mut c_void, i32, *const c_char)>,
    user: *mut c_void,
) {
    guard_val((), || runtime::set_log_callback(cb, user));
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_drop(pkt: *mut LMFlowPacket) {
    guard_val((), || {
        if pkt.is_null() {
            return;
        }
        // Detach before releasing: a final release callback may reenter
        // lmflow_packet_drop on the same packet and must observe it as empty.
        let p = std::mem::take(&mut *pkt);
        if !p.owner.is_null() {
            drop(Arc::from_raw(p.owner as *const PacketBody));
        } else if !p.payload.is_null() {
            if let Some(f) = p.drop_fn {
                f(p.payload);
            }
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_clone(pkt: *const LMFlowPacket) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        if pkt.is_null() {
            return LMFlowPacket::default();
        }
        let src = &*pkt;
        if src.owner.is_null() {
            // A structurally empty packet owns no storage, so cloning it only
            // copies the timestamp-bearing value. Non-empty foreign packets
            // still have no engine reference count and cannot be cloned.
            if src.payload.is_null() && src.drop_fn.is_none() {
                return *src;
            }
            last_error::set(
                "lmflow_packet_clone can only be used on engine-held packets (owner non-null) or structurally empty packets",
            );
            return LMFlowPacket::default();
        }
        // The caller's owned reference must remain untouched. Increment the strong
        // count first, then reconstruct only the newly-created reference. This is
        // safe when multiple threads clone the same immutable LMFlowPacket concurrently.
        let owner = src.owner as *const PacketBody;
        Arc::increment_strong_count(owner);
        let cloned = Arc::from_raw(owner);
        LMFlowPacket {
            payload: cloned.payload.data_ptr(),
            type_id: cloned.payload.type_id(),
            timestamp: src.timestamp,
            owner: Arc::into_raw(cloned) as *mut c_void,
            drop_fn: None,
        }
    })
}

unsafe fn packet_body<'a>(pkt: *const LMFlowPacket) -> Option<&'a PacketBody> {
    let packet = pkt.as_ref()?;
    (!packet.owner.is_null()).then(|| &*(packet.owner as *const PacketBody))
}

unsafe fn set_metadata(pkt: *mut LMFlowPacket, key: *const c_char, value: MetadataValue) -> i32 {
    let Some(packet) = pkt.as_mut() else {
        return fail(Error::InvalidArg("packet must not be null".into()));
    };
    let Some(key) = cstr(key).filter(|key| !key.is_empty()) else {
        return fail(Error::InvalidArg("metadata key must not be empty".into()));
    };
    if packet.owner.is_null() {
        return fail(Error::InvalidArg(
            "metadata can only be set on an owned engine packet".into(),
        ));
    }
    let old = std::mem::take(packet);
    let mut owned = take_packet(old);
    owned.set_metadata(key, value);
    *packet = own_packet(owned);
    code::OK
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_set_metadata_i64(
    pkt: *mut LMFlowPacket,
    key: *const c_char,
    value: i64,
) -> i32 {
    guard(|| set_metadata(pkt, key, MetadataValue::I64(value)))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_set_metadata_f64(
    pkt: *mut LMFlowPacket,
    key: *const c_char,
    value: f64,
) -> i32 {
    guard(|| set_metadata(pkt, key, MetadataValue::F64(value)))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_set_metadata_bool(
    pkt: *mut LMFlowPacket,
    key: *const c_char,
    value: bool,
) -> i32 {
    guard(|| set_metadata(pkt, key, MetadataValue::Bool(value)))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_set_metadata_str(
    pkt: *mut LMFlowPacket,
    key: *const c_char,
    value: *const c_char,
) -> i32 {
    guard(|| {
        let Some(value) = cstr(value) else {
            return fail(Error::InvalidArg(
                "metadata string must be valid UTF-8".into(),
            ));
        };
        set_metadata(pkt, key, MetadataValue::String(value.to_string()))
    })
}

macro_rules! metadata_scalar {
    ($name:ident, $variant:ident, $ty:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            pkt: *const LMFlowPacket,
            key: *const c_char,
            out: *mut $ty,
        ) -> bool {
            guard_val(false, || {
                if out.is_null() {
                    last_error::set(concat!(stringify!($name), " output pointer is null"));
                    return false;
                }
                let Some(key) = cstr(key) else { return false };
                let Some(body) = packet_body(pkt) else {
                    return false;
                };
                let Some(MetadataValue::$variant(value)) = body.metadata.get(key) else {
                    return false;
                };
                *out = *value;
                true
            })
        }
    };
}

metadata_scalar!(lmflow_packet_metadata_i64, I64, i64);
metadata_scalar!(lmflow_packet_metadata_f64, F64, f64);
metadata_scalar!(lmflow_packet_metadata_bool, Bool, bool);

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_metadata_str(
    pkt: *const LMFlowPacket,
    key: *const c_char,
    out: *mut *const c_char,
) -> bool {
    guard_val(false, || {
        if out.is_null() {
            last_error::set("lmflow_packet_metadata_str output pointer is null");
            return false;
        }
        let Some(key) = cstr(key) else { return false };
        let Some(body) = packet_body(pkt) else {
            return false;
        };
        let Some(MetadataValue::String(value)) = body.metadata.get(key) else {
            return false;
        };
        let value = match std::ffi::CString::new(value.as_str()) {
            Ok(value) => value,
            Err(_) => {
                last_error::set(&format!(
                    "metadata string for key `{key}` contains an embedded NUL byte"
                ));
                return false;
            }
        };
        thread_local! {
            static METADATA_STRING: std::cell::RefCell<std::ffi::CString> =
                std::cell::RefCell::new(std::ffi::CString::default());
        }
        METADATA_STRING.with(|buffer| {
            *buffer.borrow_mut() = value;
            *out = buffer.borrow().as_ptr();
        });
        true
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_has_metadata(
    pkt: *const LMFlowPacket,
    key: *const c_char,
) -> bool {
    guard_val(false, || {
        let Some(key) = cstr(key) else { return false };
        packet_body(pkt).is_some_and(|body| body.metadata.contains_key(key))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_remove_metadata(
    pkt: *mut LMFlowPacket,
    key: *const c_char,
) -> bool {
    guard_val(false, || {
        let Some(packet) = pkt.as_mut() else {
            return false;
        };
        let Some(key) = cstr(key) else { return false };
        if packet.owner.is_null() {
            last_error::set("metadata can only be removed from an owned engine packet");
            return false;
        }
        let old = std::mem::take(packet);
        let mut owned = take_packet(old);
        let removed = owned.remove_metadata(key).is_some();
        *packet = own_packet(owned);
        removed
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_metadata_count(pkt: *const LMFlowPacket) -> usize {
    guard_val(0, || packet_body(pkt).map_or(0, |body| body.metadata.len()))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_metadata_key_at(
    pkt: *const LMFlowPacket,
    index: usize,
) -> *const c_char {
    guard_val(std::ptr::null(), || {
        let Some(body) = packet_body(pkt) else {
            return std::ptr::null();
        };
        let Some(key) = body.metadata.keys().nth(index) else {
            return std::ptr::null();
        };
        let key = match std::ffi::CString::new(key.as_str()) {
            Ok(key) => key,
            Err(_) => {
                last_error::set(&format!(
                    "metadata key at index {index} contains an embedded NUL byte"
                ));
                return std::ptr::null();
            }
        };
        thread_local! {
            static METADATA_KEY: std::cell::RefCell<std::ffi::CString> =
                std::cell::RefCell::new(std::ffi::CString::default());
        }
        METADATA_KEY.with(|buffer| {
            *buffer.borrow_mut() = key;
            buffer.borrow().as_ptr()
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_debug_string(pkt: *const LMFlowPacket) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        thread_local! {
            static BUF: std::cell::RefCell<std::ffi::CString> =
                std::cell::RefCell::new(std::ffi::CString::default());
        }
        let s = if pkt.is_null() {
            "Packet{null}".to_string()
        } else {
            let p = &*pkt;
            let ty = if p.payload.is_null() {
                "Empty".to_string()
            } else {
                format!("type#{}", p.type_id)
            };
            format!("Packet{{type={ty}, ts={}}}", Timestamp(p.timestamp))
        };
        BUF.with(|b| {
            *b.borrow_mut() = std::ffi::CString::new(s).unwrap_or_default();
            b.borrow().as_ptr()
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_register_type_descriptor(
    type_id: u64,
    name: *const c_char,
    size: usize,
    align: usize,
) -> i32 {
    guard(|| {
        let Some(name) = cstr(name) else {
            return fail(Error::InvalidArg("type name is empty or not UTF-8".into()));
        };
        match packet::register_type_descriptor(type_id, name, size, align) {
            Ok(()) => code::OK,
            Err(error) => fail(error),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_type_id(name: *const c_char) -> u64 {
    guard_val(0, || {
        let Some(name) = cstr(name) else {
            last_error::set("type name is empty or not UTF-8");
            return 0;
        };
        if name.is_empty() {
            last_error::set("type name must not be empty");
            return 0;
        }
        packet::fnv1a_type_id(name)
    })
}

#[no_mangle]
pub extern "C" fn lmflow_type_size(type_id: u64) -> usize {
    guard_val(0, || {
        packet::type_descriptor(type_id).map_or(0, |descriptor| descriptor.size)
    })
}

#[no_mangle]
pub extern "C" fn lmflow_type_align(type_id: u64) -> usize {
    guard_val(0, || {
        packet::type_descriptor(type_id).map_or(0, |descriptor| descriptor.align)
    })
}

#[no_mangle]
pub extern "C" fn lmflow_type_name(type_id: u64) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        static A: std::sync::LazyLock<runtime::CStrArena> =
            std::sync::LazyLock::new(runtime::CStrArena::default);
        A.intern(&packet::type_name(type_id))
    })
}

// ---------------------------------------------------------------- 内建类型

fn own_builtin(b: Builtin, ts: i64) -> LMFlowPacket {
    own_packet(Packet::from_builtin(b).at(Timestamp(ts)))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_from_custom(
    payload: *mut c_void,
    type_id: u64,
    ts: i64,
    drop_fn: Option<unsafe extern "C" fn(*mut c_void)>,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        if payload.is_null() {
            last_error::set("lmflow_packet_from_custom: payload must not be null");
            return LMFlowPacket::default();
        }
        if drop_fn.is_none() {
            last_error::set("lmflow_packet_from_custom: drop_fn must not be null");
            return LMFlowPacket::default();
        }
        if type_id < 16 {
            if let Some(f) = drop_fn {
                f(payload);
            }
            last_error::set(&format!(
                "lmflow_packet_from_custom: type_id {type_id} is not a custom type (>= 16)"
            ));
            return LMFlowPacket::default();
        }
        if let Err(err) = packet::validate_type_id(type_id) {
            if let Some(f) = drop_fn {
                f(payload);
            }
            last_error::set(&err.to_string());
            return LMFlowPacket::default();
        }
        own_packet(Packet::from_foreign(payload, type_id, drop_fn).at(Timestamp(ts)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_from_bytes(
    data: *const c_void,
    len: usize,
    ts: i64,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        let v = if data.is_null() || len == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(data as *const u8, len).to_vec()
        };
        own_builtin(Builtin::Bytes(v), ts)
    })
}

#[no_mangle]
pub extern "C" fn lmflow_packet_from_i64(value: i64, ts: i64) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        own_builtin(Builtin::I64(value), ts)
    })
}

#[no_mangle]
pub extern "C" fn lmflow_packet_from_f64(value: f64, ts: i64) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        own_builtin(Builtin::F64(value), ts)
    })
}

#[no_mangle]
pub extern "C" fn lmflow_packet_from_bool(value: bool, ts: i64) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        own_builtin(Builtin::Bool(value), ts)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_from_str(utf8: *const c_char, ts: i64) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        let s = cstr(utf8).unwrap_or("");
        own_builtin(
            Builtin::Str(std::ffi::CString::new(s).unwrap_or_default()),
            ts,
        )
    })
}

/// 借用形态的包 → 只读访问其内建 payload。
unsafe fn peek_builtin<'a>(pkt: *const LMFlowPacket) -> Option<&'a Builtin> {
    if pkt.is_null() {
        return None;
    }
    let p = &*pkt;
    if p.owner.is_null() {
        return None;
    }
    match (*(p.owner as *const PacketBody)).payload.as_ref() {
        Payload::Builtin(b) => Some(b),
        _ => None,
    }
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_as_bytes(
    pkt: *const LMFlowPacket,
    data: *mut *const c_void,
    len: *mut usize,
) -> bool {
    guard_val(false, || {
        if pkt.is_null() {
            last_error::set("lmflow_packet_as_bytes: pkt is null");
            return false;
        }
        if data.is_null() || len.is_null() {
            last_error::set("lmflow_packet_as_bytes: data and len must be non-null");
            return false;
        }
        match peek_builtin(pkt) {
            Some(Builtin::Bytes(v)) => {
                *data = v.as_ptr() as *const c_void;
                *len = v.len();
                true
            }
            _ => false,
        }
    })
}

macro_rules! as_scalar {
    ($name:ident, $variant:ident, $ty:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(pkt: *const LMFlowPacket, out: *mut $ty) -> bool {
            guard_val(false, || {
                if pkt.is_null() {
                    last_error::set(concat!(stringify!($name), ": pkt is null"));
                    return false;
                }
                if out.is_null() {
                    last_error::set(concat!(stringify!($name), ": out is null"));
                    return false;
                }
                match peek_builtin(pkt) {
                    Some(Builtin::$variant(v)) => {
                        *out = *v;
                        true
                    }
                    _ => false,
                }
            })
        }
    };
}
as_scalar!(lmflow_packet_as_i64, I64, i64);
as_scalar!(lmflow_packet_as_f64, F64, f64);
as_scalar!(lmflow_packet_as_bool, Bool, bool);

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_as_str(
    pkt: *const LMFlowPacket,
    out: *mut *const c_char,
) -> bool {
    guard_val(false, || {
        if pkt.is_null() {
            last_error::set("lmflow_packet_as_str: pkt is null");
            return false;
        }
        if out.is_null() {
            last_error::set("lmflow_packet_as_str: out is null");
            return false;
        }
        match peek_builtin(pkt) {
            Some(Builtin::Str(s)) => {
                *out = s.as_ptr();
                true
            }
            _ => false,
        }
    })
}

// ---------------------------------------------------------------- LMFlowBuffer

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LMFlowBuffer {
    pub data: *mut c_void,
    pub shape: [i64; packet::MAX_DIMS],
    pub strides: [i64; packet::MAX_DIMS],
    pub ndim: i32,
    pub dtype: i32,
    pub flags: u32,
    pub device: i32,
    pub reserved: [i64; 2],
}

impl Default for LMFlowBuffer {
    fn default() -> Self {
        Self {
            data: std::ptr::null_mut(),
            shape: [0; packet::MAX_DIMS],
            strides: [0; packet::MAX_DIMS],
            ndim: 0,
            dtype: 0,
            flags: 0,
            device: 0,
            reserved: [0; 2],
        }
    }
}

pub const BUF_FLAG_READONLY: u32 = 1;
pub const DEVICE_CPU: i32 = 0;
const BUF_FLAG_MASK: u32 = BUF_FLAG_READONLY;

fn validate_buffer_descriptor(
    src: &LMFlowBuffer,
) -> crate::status::Result<ValidatedStridedLayout<'_>> {
    let ndim = usize::try_from(src.ndim).map_err(|_| {
        Error::InvalidArg(format!(
            "buffer ndim must be in 1..={}, got {}",
            packet::MAX_DIMS,
            src.ndim
        ))
    })?;
    if !(1..=packet::MAX_DIMS).contains(&ndim) {
        return Err(Error::InvalidArg(format!(
            "buffer ndim must be in 1..={}, got {}",
            packet::MAX_DIMS,
            src.ndim
        )));
    }
    if src.device != DEVICE_CPU {
        return Err(Error::InvalidArg(format!(
            "buffer device {} is not supported; only LMFLOW_DEVICE_CPU (0) is available",
            src.device
        )));
    }
    if src.flags & !BUF_FLAG_MASK != 0 {
        return Err(Error::InvalidArg(format!(
            "buffer flags contain unknown bits: 0x{:x}",
            src.flags & !BUF_FLAG_MASK
        )));
    }
    if src.reserved != [0; 2] {
        return Err(Error::InvalidArg(
            "buffer reserved fields must be zero".into(),
        ));
    }
    if src.shape[ndim..].iter().any(|&value| value != 0) {
        return Err(Error::InvalidArg(
            "buffer shape entries after ndim must be zero".into(),
        ));
    }
    if src.strides[ndim..].iter().any(|&value| value != 0) {
        return Err(Error::InvalidArg(
            "buffer stride entries after ndim must be zero".into(),
        ));
    }
    packet::validate_strided_layout(
        &src.shape[..ndim],
        &src.strides[..ndim],
        src.dtype,
        src.data as *const c_void,
    )
}

pub(super) fn fill_buffer_view(out: *mut LMFlowBuffer, view: BufferView) {
    if out.is_null() {
        return;
    }
    let value = LMFlowBuffer {
        data: view.data,
        shape: view.shape,
        strides: view.strides,
        ndim: view.ndim,
        dtype: view.dtype,
        flags: if view.readonly { BUF_FLAG_READONLY } else { 0 },
        device: DEVICE_CPU,
        reserved: [0; 2],
    };
    unsafe { std::ptr::write(out, value) };
}

struct BufferAllocationOwner {
    allocation: Option<BufferAllocation>,
    pool: Option<Arc<BufferPool>>,
}

unsafe extern "C" fn release_uninitialized_allocation(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let mut owner = Box::from_raw(user_data as *mut BufferAllocationOwner);
    if let Some(allocation) = owner.allocation.take() {
        buffer_pool::deallocate(allocation, owner.pool.take());
    }
}

unsafe fn parse_buffer_dims<'a>(fn_name: &str, ndim: i32, shape: *const i64) -> Option<&'a [i64]> {
    if !(1..=packet::MAX_DIMS as i32).contains(&ndim) || shape.is_null() {
        last_error::set(&format!(
            "{fn_name}: ndim must be in 1..={}, and shape must be non-null",
            packet::MAX_DIMS
        ));
        return None;
    }
    Some(std::slice::from_raw_parts(shape, ndim as usize))
}

#[no_mangle]
pub extern "C" fn lmflow_dtype_size(dt: i32) -> usize {
    packet::dtype_size(dt)
}

#[no_mangle]
pub extern "C" fn lmflow_dtype_align(dt: i32) -> usize {
    packet::dtype_alignment(dt)
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_new_buffer(
    ndim: i32,
    shape: *const i64,
    dtype: i32,
    ts: i64,
    out: *mut LMFlowBuffer,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        let Some(dims) = parse_buffer_dims("lmflow_packet_new_buffer", ndim, shape) else {
            return LMFlowPacket::default();
        };
        let mut buffer = match BufferData::new(dims, dtype) {
            Ok(buffer) => buffer,
            Err(error) => {
                last_error::set(&error.to_string());
                return LMFlowPacket::default();
            }
        };
        let view = BufferView {
            data: buffer.bytes.as_mut_ptr() as *mut c_void,
            shape: buffer.shape,
            strides: buffer.strides,
            ndim: buffer.ndim,
            dtype: buffer.dtype,
            readonly: false,
        };
        let packet = own_packet(Packet::from_builtin(Builtin::Buffer(buffer)).at(Timestamp(ts)));
        fill_buffer_view(out, view);
        packet
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_new_buffer_uninit(
    ndim: i32,
    shape: *const i64,
    dtype: i32,
    ts: i64,
    out: *mut LMFlowBuffer,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        if out.is_null() {
            last_error::set("lmflow_packet_new_buffer_uninit: out is null");
            return LMFlowPacket::default();
        }
        let Some(dims) = parse_buffer_dims("lmflow_packet_new_buffer_uninit", ndim, shape) else {
            return LMFlowPacket::default();
        };
        let (shape_array, strides, total) = match BufferData::checked_layout(dims, dtype) {
            Ok(layout) => layout,
            Err(error) => {
                last_error::set(&error.to_string());
                return LMFlowPacket::default();
            }
        };
        // Share the exact layout alignment as `AlignedBytes` so pooled storage is
        // reused seamlessly between uninitialized and zeroed engine buffers, while
        // keeping uninitialized memory behind `ExternalBuffer` (never `&[u8]`).
        let Some(layout) = AlignedBytes::layout_for(total) else {
            last_error::set("lmflow_packet_new_buffer_uninit: invalid allocation layout");
            return LMFlowPacket::default();
        };
        let Some((allocation, pool)) = buffer_pool::allocate(layout) else {
            last_error::set(&format!(
                "lmflow_packet_new_buffer_uninit: cannot allocate {total} buffer bytes"
            ));
            return LMFlowPacket::default();
        };
        let data = allocation.data;
        let owner = Box::new(BufferAllocationOwner {
            allocation: Some(allocation),
            pool,
        });
        let user_data = Box::into_raw(owner) as *mut c_void;
        let source = LMFlowBuffer {
            data: data as *mut c_void,
            shape: shape_array,
            strides,
            ndim,
            dtype,
            flags: 0,
            device: DEVICE_CPU,
            reserved: [0; 2],
        };
        let packet = lmflow_packet_adopt_buffer(
            &source,
            ts,
            Some(release_uninitialized_allocation),
            user_data,
        );
        if packet.owner.is_null() {
            release_uninitialized_allocation(user_data);
        } else {
            std::ptr::write(out, source);
        }
        packet
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_from_buffer(
    src: *const LMFlowBuffer,
    ts: i64,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        if src.is_null() {
            last_error::set("lmflow_packet_from_buffer: src is null");
            return LMFlowPacket::default();
        }
        let s = &*src;
        let validated = match validate_buffer_descriptor(s) {
            Ok(validated) => validated,
            Err(error) => {
                last_error::set(&format!("lmflow_packet_from_buffer: {error}"));
                return LMFlowPacket::default();
            }
        };
        let buffer = match packet::copy_strided_to_owned(
            s.data as *const u8,
            validated.dims,
            validated.strides,
            s.dtype,
            validated.element_count,
        ) {
            Ok(buffer) => buffer,
            Err(error) => {
                last_error::set(&format!("lmflow_packet_from_buffer: {error}"));
                return LMFlowPacket::default();
            }
        };
        own_packet(Packet::from_builtin(Builtin::Buffer(buffer)).at(Timestamp(ts)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_adopt_buffer(
    src: *const LMFlowBuffer,
    ts: i64,
    release_fn: Option<unsafe extern "C" fn(*mut c_void)>,
    user_data: *mut c_void,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        if src.is_null() {
            last_error::set("lmflow_packet_adopt_buffer: src is null");
            return LMFlowPacket::default();
        }
        let Some(release_fn) = release_fn else {
            last_error::set("lmflow_packet_adopt_buffer: release_fn is null");
            return LMFlowPacket::default();
        };
        let source = &*src;
        let validated = match validate_buffer_descriptor(source) {
            Ok(validated) => validated,
            Err(error) => {
                last_error::set(&format!("lmflow_packet_adopt_buffer: {error}"));
                return LMFlowPacket::default();
            }
        };
        if validated.element_count > 0 {
            let alignment = packet::dtype_alignment(source.dtype);
            if !(source.data as usize).is_multiple_of(alignment) {
                last_error::set(&format!(
                    "lmflow_packet_adopt_buffer: data pointer is not aligned for dtype {} (required {alignment} bytes)",
                    source.dtype
                ));
                return LMFlowPacket::default();
            }
            for (axis, (&dim, &stride)) in validated.dims.iter().zip(validated.strides).enumerate()
            {
                if dim > 1 && !stride.unsigned_abs().is_multiple_of(alignment as u64) {
                    last_error::set(&format!(
                        "lmflow_packet_adopt_buffer: stride[{axis}] {stride} is not a multiple of dtype alignment {alignment}"
                    ));
                    return LMFlowPacket::default();
                }
            }
        }
        let packet = Packet::from_external_buffer(ExternalBuffer {
            data: source.data,
            shape: source.shape,
            strides: source.strides,
            ndim: source.ndim,
            dtype: source.dtype,
            readonly: source.flags & BUF_FLAG_READONLY != 0,
            element_count: validated.element_count,
            byte_size: validated.byte_size,
            release_fn,
            user_data,
        })
        .at(Timestamp(ts));
        own_packet(packet)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_as_buffer(
    pkt: *const LMFlowPacket,
    out: *mut LMFlowBuffer,
) -> bool {
    guard_val(false, || {
        if out.is_null() {
            last_error::set("lmflow_packet_as_buffer: out is null");
            return false;
        }
        if pkt.is_null() {
            last_error::set("lmflow_packet_as_buffer: pkt is null");
            return false;
        }
        let packet = &*pkt;
        if packet.owner.is_null() {
            last_error::set("lmflow_packet_as_buffer: packet is empty");
            return false;
        }
        let payload = (*(packet.owner as *const PacketBody)).payload.as_ref();
        let Some(view) = payload.buffer_view() else {
            last_error::set("lmflow_packet_as_buffer: packet payload is not a BUFFER");
            return false;
        };
        fill_buffer_view(out, view);
        true
    })
}

unsafe fn restore_packet_after_mutation(pkt: *mut LMFlowPacket, packet: Packet) {
    let restored = own_packet(packet);
    loop {
        // Keep the handle empty while releasing callback-written packets. A
        // release callback may itself reenter and write another packet, whose
        // drop callback must likewise never observe the packet being restored.
        let mut displaced = std::ptr::replace(pkt, LMFlowPacket::default());
        if displaced.payload.is_null() && displaced.owner.is_null() && displaced.drop_fn.is_none() {
            *pkt = restored;
            return;
        }
        lmflow_packet_drop(&mut displaced);
    }
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_make_mutable_buffer(
    pkt: *mut LMFlowPacket,
    out: *mut LMFlowBuffer,
) -> i32 {
    guard(|| {
        if out.is_null() {
            return fail(Error::InvalidArg(
                "lmflow_packet_make_mutable_buffer: out is null".into(),
            ));
        }
        if pkt.is_null() {
            return fail(Error::InvalidArg("pkt is null".into()));
        }
        if (*pkt).owner.is_null() {
            return fail(Error::InvalidArg(
                "make_mutable requires a caller-owned packet (owner non-null); for a borrowed input packet, take_input first".into(),
            ));
        }
        // Detach through a raw pointer: CoW of a shared/readonly adopted buffer
        // may invoke its final release callback, which can reenter this handle.
        let detached = std::ptr::replace(pkt, LMFlowPacket::default());
        let mut p = take_packet(detached);
        let r = match p.make_mutable_buffer() {
            Ok(view) => {
                fill_buffer_view(out, view);
                code::OK
            }
            Err(e) => fail(e),
        };
        restore_packet_after_mutation(pkt, p);
        r
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_packet_make_mutable_bytes(
    pkt: *mut LMFlowPacket,
    data: *mut *mut c_void,
    len: *mut usize,
) -> i32 {
    guard(|| {
        if pkt.is_null() {
            return fail(Error::InvalidArg("pkt is null".into()));
        }
        if data.is_null() || len.is_null() {
            return fail(Error::InvalidArg(
                "lmflow_packet_make_mutable_bytes: data and len must be non-null".into(),
            ));
        }
        if (*pkt).owner.is_null() {
            return fail(Error::InvalidArg(
                "make_mutable requires a caller-owned packet".into(),
            ));
        }
        let detached = std::ptr::replace(pkt, LMFlowPacket::default());
        let mut p = take_packet(detached);
        let r = match p.make_mutable_builtin() {
            Ok(Builtin::Bytes(v)) => {
                *data = v.as_mut_ptr() as *mut c_void;
                *len = v.len();
                code::OK
            }
            Ok(_) => fail(Error::InvalidArg("this packet is not BYTES".into())),
            Err(e) => fail(e),
        };
        restore_packet_after_mutation(pkt, p);
        r
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    use crate::buffer_pool::{allocation_attempts_for_test, reset_allocation_attempts_for_test};

    #[test]
    fn uninitialized_buffer_null_output_does_not_allocate_storage() {
        reset_allocation_attempts_for_test();

        unsafe {
            let shape = [4i64];
            let mut rejected = lmflow_packet_new_buffer_uninit(
                1,
                shape.as_ptr(),
                0, /*U8*/
                7,
                std::ptr::null_mut(),
            );
            assert!(
                rejected.owner.is_null(),
                "null out must not return an owned uninitialized packet"
            );
            assert!(rejected.payload.is_null());
            assert!(rejected.drop_fn.is_none());
            assert!(CStr::from_ptr(last_error::get())
                .to_string_lossy()
                .contains("lmflow_packet_new_buffer_uninit: out is null"));
            assert_eq!(
                allocation_attempts_for_test(),
                0,
                "null out must be rejected before buffer storage allocation"
            );
            lmflow_packet_drop(&mut rejected);

            // The rejection must not poison the normal full-overwrite path.
            let mut buffer = LMFlowBuffer::default();
            let mut packet =
                lmflow_packet_new_buffer_uninit(1, shape.as_ptr(), 0 /*U8*/, 11, &mut buffer);
            assert!(
                !packet.owner.is_null(),
                "allocation failed after null-out rejection: {}",
                CStr::from_ptr(last_error::get()).to_string_lossy()
            );
            assert_eq!(
                allocation_attempts_for_test(),
                1,
                "valid output should allocate exactly one buffer"
            );
            std::ptr::write_bytes(buffer.data as *mut u8, 0x5a, shape[0] as usize);
            let mut view = LMFlowBuffer::default();
            assert!(lmflow_packet_as_buffer(&packet, &mut view));
            assert_eq!(
                std::slice::from_raw_parts(view.data as *const u8, shape[0] as usize),
                &[0x5a; 4]
            );
            lmflow_packet_drop(&mut packet);
        }
    }

    #[test]
    fn metadata_key_at_rejects_embedded_nul_and_preserves_valid_empty_key() {
        let mut p = Packet::from_i64(1).at(Timestamp(1));
        p.set_metadata("", crate::metadata::MetadataValue::I64(1));
        p.set_metadata("bad\0key", crate::metadata::MetadataValue::I64(2));
        let mut raw = own_packet(p);

        unsafe {
            assert_eq!(lmflow_packet_metadata_count(&raw), 2);
            // BTreeMap orders "" before "bad\0key".
            let empty_key = lmflow_packet_metadata_key_at(&raw, 0);
            assert!(!empty_key.is_null());
            assert_eq!(CStr::from_ptr(empty_key).to_str().unwrap(), "");

            let bad_key = lmflow_packet_metadata_key_at(&raw, 1);
            assert!(bad_key.is_null());
            assert!(CStr::from_ptr(last_error::get())
                .to_string_lossy()
                .contains("embedded NUL"));

            assert!(lmflow_packet_metadata_key_at(&raw, 2).is_null());
            lmflow_packet_drop(&mut raw);
        }
    }
}
