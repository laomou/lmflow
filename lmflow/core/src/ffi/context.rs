//! C ABI:Context —— 算子回调期的读输入 / 发输出 / options / side packet
//!
//! 由 [`super`](../index.html) 的分节拆出 —— 见 `ffi/mod.rs` 的模块头注释,
//! 那里定义了整层的约定(catch_unwind 包裹、last_error、空指针检查、布局钉死)。
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void};

use crate::runtime::last_error;
use crate::status::{code, Error};
use crate::timestamp::Timestamp;

use super::*;

// ---------------------------------------------------------------- Context

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_num_inputs(c: *const LMFlowContext) -> usize {
    guard_val(0, || ctx_ref(c).map_or(0, |x| x.in_ports.len()))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_num_outputs(c: *const LMFlowContext) -> usize {
    guard_val(0, || ctx_ref(c).map_or(0, |x| x.out_ports.len()))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_id(
    c: *const LMFlowContext,
    tag: *const c_char,
    index: usize,
) -> usize {
    guard_val(INVALID_ID, || {
        ctx_ref(c)
            .and_then(|x| x.in_ports.id_by_tag(cstr(tag).unwrap_or(""), index))
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_output_id(
    c: *const LMFlowContext,
    tag: *const c_char,
    index: usize,
) -> usize {
    guard_val(INVALID_ID, || {
        ctx_ref(c)
            .and_then(|x| x.out_ports.id_by_tag(cstr(tag).unwrap_or(""), index))
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_index(
    c: *const LMFlowContext,
    name: *const c_char,
) -> usize {
    guard_val(INVALID_ID, || {
        ctx_ref(c)
            .and_then(|x| x.in_ports.index_by_name(cstr(name).unwrap_or("")))
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_output_index(
    c: *const LMFlowContext,
    name: *const c_char,
) -> usize {
    guard_val(INVALID_ID, || {
        ctx_ref(c)
            .and_then(|x| x.out_ports.index_by_name(cstr(name).unwrap_or("")))
            .unwrap_or(INVALID_ID)
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_name(
    c: *const LMFlowContext,
    idx: usize,
) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        ctx_ref(c)
            .and_then(|x| x.in_ports.name(idx).map(|s| x.intern(s)))
            .unwrap_or(c"".as_ptr())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_output_name(
    c: *const LMFlowContext,
    idx: usize,
) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        ctx_ref(c)
            .and_then(|x| x.out_ports.name(idx).map(|s| x.intern(s)))
            .unwrap_or(c"".as_ptr())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_node_name(c: *const LMFlowContext) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        ctx_ref(c).map_or(c"".as_ptr(), |x| x.node_name_cstr())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_kernel_name(c: *const LMFlowContext) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        ctx_ref(c).map_or(c"".as_ptr(), |x| x.kernel_name_cstr())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_log(c: *const LMFlowContext, level: i32, msg: *const c_char) {
    guard_val((), || {
        if let (Some(x), Some(m)) = (ctx_ref(c), cstr(msg)) {
            x.log(level, m);
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_set_error(c: *const LMFlowContext, msg: *const c_char) {
    guard_val((), || {
        // set_error 需要可变访问;上下文在回调期间由算子独占,故此转换安全
        if let (Some(x), Some(m)) = (ctx_mut(c as *mut LMFlowContext), cstr(msg)) {
            x.set_error(m);
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_source_done(c: *const LMFlowContext) {
    guard_val((), || {
        // 源算子自报「已产完」;上下文在回调期间由算子独占,可变转换安全。
        if let Some(x) = ctx_mut(c as *mut LMFlowContext) {
            x.source_done = true;
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_source_yield(c: *const LMFlowContext, delay_ms: u64) {
    guard_val((), || {
        if let Some(x) = ctx_mut(c as *mut LMFlowContext) {
            x.source_yield = Some(std::time::Duration::from_millis(delay_ms));
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_request_continue(c: *const LMFlowContext) {
    guard_val((), || {
        if let Some(x) = ctx_mut(c as *mut LMFlowContext) {
            x.continue_streaming = true;
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_continuation_step(c: *const LMFlowContext) -> u64 {
    guard_val(0, || ctx_ref(c).map_or(0, |x| x.continuation_step))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_termination_kind(c: *const LMFlowContext) -> i32 {
    guard_val(0, || ctx_ref(c).map_or(0, |x| x.termination_kind))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_counter_add(
    c: *const LMFlowContext,
    name: *const c_char,
    delta: i64,
) {
    guard_val((), || {
        if let (Some(x), Some(n)) = (ctx_ref(c), cstr(name)) {
            x.shared.counter_add(n, delta);
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_is_empty(c: *const LMFlowContext, idx: usize) -> bool {
    guard_val(true, || {
        ctx_ref(c).is_none_or(|x| x.input(idx).is_none_or(|p| p.is_empty()))
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_is_done(c: *const LMFlowContext, idx: usize) -> bool {
    guard_val(false, || {
        ctx_ref(c).is_some_and(|x| x.inputs_done.get(idx).copied().unwrap_or(false))
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input(c: *const LMFlowContext, idx: usize) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || match ctx_ref(c) {
        Some(x) => x.input(idx).map(borrow_packet).unwrap_or_default(),
        None => LMFlowPacket::default(),
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_count(c: *const LMFlowContext, idx: usize) -> usize {
    // 本次调用某输入口的包数:单包策略恒 0/1;batch 策略为该批实际大小。
    guard_val(0, || ctx_ref(c).map_or(0, |x| x.input_count(idx)))
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_at(
    c: *const LMFlowContext,
    idx: usize,
    k: usize,
) -> LMFlowPacket {
    // 借用第 k 个输入包(语义同 lmflow_ctx_input,不转移引用计数)。batch 策略下遍历一批。
    guard_val(LMFlowPacket::default(), || match ctx_ref(c) {
        Some(x) => x.input_at(idx, k).map(borrow_packet).unwrap_or_default(),
        None => LMFlowPacket::default(),
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_payload(
    c: *const LMFlowContext,
    idx: usize,
) -> *const c_void {
    guard_val(std::ptr::null(), || {
        ctx_ref(c)
            .and_then(|x| x.input(idx))
            .and_then(|p| p.arc_ref().map(|a| a.payload.data_ptr() as *const c_void))
            .unwrap_or(std::ptr::null())
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_input_timestamp(c: *const LMFlowContext) -> i64 {
    guard_val(Timestamp::unset().0, || {
        ctx_ref(c).map_or(Timestamp::unset().0, |x| x.input_ts.0)
    })
}
/// Take ownership of batch item zero from input port `idx`.
/// Under the `batch` policy this removes item zero; use lmflow_ctx_take_input_at for other items.
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_take_input(c: *mut LMFlowContext, idx: usize) -> LMFlowPacket {
    lmflow_ctx_take_input_at(c, idx, 0)
}
/// Take ownership of item `k` from input port `idx`. Out-of-range ports/items return an empty
/// packet. The remaining batch items retain their order, so callers can index them explicitly.
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_take_input_at(
    c: *mut LMFlowContext,
    idx: usize,
    k: usize,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || match ctx_mut(c) {
        Some(x) => own_packet(x.take_input_at(idx, k)),
        None => LMFlowPacket::default(),
    })
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_emit(c: *mut LMFlowContext, out_idx: usize, pkt: LMFlowPacket) {
    guard_val((), || {
        let p = take_packet(pkt);
        let rejected = if let Some(x) = ctx_mut(c) {
            match x.emit_returning_rejected(out_idx, p) {
                Ok(()) => None,
                Err((e, rejected)) => {
                    if !x.output_failed {
                        x.set_error(&e.to_string());
                    }
                    x.output_failed = true;
                    Some((e, rejected))
                }
            }
        } else {
            drop(p);
            return;
        };
        // Drop the rejected packet after ending the `&mut Context` borrow so a custom
        // release callback can re-enter `lmflow_ctx_*` without aliasing UB, and record
        // `lmflow_last_error` afterwards so the callback cannot clobber it.
        if let Some((e, rejected)) = rejected {
            drop(rejected);
            last_error::set(&e.to_string());
        }
    });
}
/// Zero-copy passthrough of batch item zero from input `in_idx` to output `out_idx`.
/// Under the `batch` policy use lmflow_ctx_forward_at for other items.
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_forward(c: *mut LMFlowContext, in_idx: usize, out_idx: usize) {
    lmflow_ctx_forward_at(c, in_idx, 0, out_idx)
}
/// Zero-copy passthrough of item `k` from input `in_idx` to output `out_idx`.
/// Out-of-range ports/items set the context/last error and fail the invocation.
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_forward_at(
    c: *mut LMFlowContext,
    in_idx: usize,
    k: usize,
    out_idx: usize,
) {
    guard_val((), || {
        if let Some(x) = ctx_mut(c) {
            if let Err(e) = x.forward_at(in_idx, k, out_idx) {
                if !x.output_failed {
                    x.set_error(&e.to_string());
                }
                x.output_failed = true;
                last_error::set(&e.to_string());
            }
        }
    });
}
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_set_next_ts_bound(
    c: *mut LMFlowContext,
    out_idx: usize,
    bound: i64,
) {
    guard_val((), || {
        if let Some(x) = ctx_mut(c) {
            if let Err(e) = x.set_next_bound(out_idx, Timestamp(bound)) {
                if !x.output_failed {
                    x.set_error(&e.to_string());
                }
                x.output_failed = true;
                last_error::set(&e.to_string());
            }
        }
    });
}

// ---- options ----

macro_rules! opt_scalar {
    ($name:ident, $method:ident, $ty:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            c: *const LMFlowContext,
            key: *const c_char,
            def: $ty,
        ) -> $ty {
            guard_val(def, || {
                ctx_ref(c)
                    .and_then(|x| cstr(key).and_then(|k| x.options.$method(k)))
                    .unwrap_or(def)
            })
        }
    };
}
opt_scalar!(lmflow_ctx_option_i64, i64, i64);
opt_scalar!(lmflow_ctx_option_f64, f64, f64);
opt_scalar!(lmflow_ctx_option_bool, bool, bool);

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_options_version(c: *const LMFlowContext) -> u64 {
    guard_val(0, || ctx_ref(c).map_or(0, |x| x.options_version))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_has_option(
    c: *const LMFlowContext,
    key: *const c_char,
) -> bool {
    guard_val(false, || {
        ctx_ref(c).is_some_and(|x| cstr(key).is_some_and(|k| x.options.has(k)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_option_str(
    c: *const LMFlowContext,
    key: *const c_char,
    def: *const c_char,
) -> *const c_char {
    guard_val(def, || {
        ctx_ref(c)
            .and_then(|x| cstr(key).and_then(|k| x.options.str_cstr(k)))
            .unwrap_or(def)
    })
}

macro_rules! require_scalar {
    ($name:ident, $method:ident, $ty:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            c: *const LMFlowContext,
            key: *const c_char,
            out: *mut $ty,
        ) -> i32 {
            guard(|| {
                let Some(x) = ctx_ref(c) else {
                    return fail(Error::InvalidArg("context is null".into()));
                };
                if out.is_null() {
                    return fail(Error::InvalidArg("output pointer is null".into()));
                }
                let Some(k) = cstr(key) else {
                    return fail(Error::InvalidArg("parameter name is null".into()));
                };
                match x.options.$method(k) {
                    Some(v) => {
                        *out = v;
                        code::OK
                    }
                    None => fail(Error::InvalidArg(format!(
                        "node `{}`: required parameter options.{k} is missing or type mismatch",
                        x.node_name
                    ))),
                }
            })
        }
    };
}
require_scalar!(lmflow_ctx_require_option_i64, i64, i64);
require_scalar!(lmflow_ctx_require_option_f64, f64, f64);
require_scalar!(lmflow_ctx_require_option_bool, bool, bool);

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_require_option_str(
    c: *const LMFlowContext,
    key: *const c_char,
    out: *mut *const c_char,
) -> i32 {
    guard(|| {
        let Some(x) = ctx_ref(c) else {
            return fail(Error::InvalidArg("context is null".into()));
        };
        if out.is_null() {
            return fail(Error::InvalidArg("output pointer is null".into()));
        }
        let Some(k) = cstr(key) else {
            return fail(Error::InvalidArg("parameter name is null".into()));
        };
        match x.options.str_cstr(k) {
            Some(p) => {
                *out = p;
                code::OK
            }
            None => fail(Error::InvalidArg(format!(
                "node `{}`: required parameter options.{k} is missing or type mismatch",
                x.node_name
            ))),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_option_count(
    c: *const LMFlowContext,
    key: *const c_char,
) -> usize {
    guard_val(0, || {
        ctx_ref(c).map_or(0, |x| cstr(key).map_or(0, |k| x.options.count(k)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_option_i64_array(
    c: *const LMFlowContext,
    key: *const c_char,
    out: *mut i64,
    cap: usize,
) -> usize {
    guard_val(0, || {
        let (Some(x), Some(k)) = (ctx_ref(c), cstr(key)) else {
            return 0;
        };
        let n = x.options.count(k);
        if out.is_null() || cap == 0 {
            return n;
        }
        let written = cap.min(n);
        let mut tmp = vec![0i64; written];
        x.options.i64_array(k, &mut tmp);
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), out, written);
        n
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_option_f64_array(
    c: *const LMFlowContext,
    key: *const c_char,
    out: *mut f64,
    cap: usize,
) -> usize {
    guard_val(0, || {
        let (Some(x), Some(k)) = (ctx_ref(c), cstr(key)) else {
            return 0;
        };
        let n = x.options.count(k);
        if out.is_null() || cap == 0 {
            return n;
        }
        let written = cap.min(n);
        let mut tmp = vec![0f64; written];
        x.options.f64_array(k, &mut tmp);
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), out, written);
        n
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_option_str_array(
    c: *const LMFlowContext,
    key: *const c_char,
    out: *mut *const c_char,
    cap: usize,
) -> usize {
    guard_val(0, || {
        let (Some(x), Some(k)) = (ctx_ref(c), cstr(key)) else {
            return 0;
        };
        let n = x.options.count(k);
        if out.is_null() || cap == 0 {
            return n;
        }
        let written = cap.min(n);
        let mut tmp = vec![std::ptr::null(); written];
        x.options.str_array(k, &mut tmp);
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), out, written);
        n
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_options_json(c: *const LMFlowContext) -> *const c_char {
    guard_val(c"{}".as_ptr(), || {
        ctx_ref(c).map_or(c"{}".as_ptr(), |x| x.options.json_cstr())
    })
}

// ---- side packet ----
#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_has_side_packet(
    c: *const LMFlowContext,
    name: *const c_char,
) -> bool {
    guard_val(false, || {
        ctx_ref(c).is_some_and(|x| cstr(name).is_some_and(|n| x.side_packets.contains_key(n)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_ctx_side_packet(
    c: *const LMFlowContext,
    name: *const c_char,
) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        ctx_ref(c)
            .and_then(|x| cstr(name).and_then(|n| x.side_packets.get(n)))
            .map(borrow_packet)
            .unwrap_or_default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    #[test]
    fn invalid_set_next_bound_marks_invocation_failed() {
        let config: crate::config::GraphConfig = serde_yaml::from_str("{}").unwrap();
        let ports = Arc::new(crate::kernel::PortTable::default());
        let mut ctx = crate::context::Context::new(
            "node".into(),
            "kernel".into(),
            ports.clone(),
            ports,
            Arc::new(crate::context::Options::new(serde_yaml::Value::Null)),
            Arc::new(BTreeMap::new()),
            Arc::new(crate::runtime::GraphShared::new(config)),
        );
        let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
        unsafe {
            lmflow_ctx_set_next_ts_bound(c, 0, 10);
        }
        assert!(ctx.output_failed);
        assert!(ctx
            .error_msg
            .as_deref()
            .unwrap()
            .contains("set_next_bound output port 0 is out of range"));
    }

    #[test]
    fn set_next_bound_c_abi_validates_sentinels_and_staged_data() {
        fn context() -> crate::context::Context {
            let config: crate::config::GraphConfig = serde_yaml::from_str("{}").unwrap();
            let ports = Arc::new(crate::kernel::PortTable::build(&["out".into()], "test").unwrap());
            crate::context::Context::new(
                "node".into(),
                "kernel".into(),
                Arc::new(crate::kernel::PortTable::default()),
                ports,
                Arc::new(crate::context::Options::new(serde_yaml::Value::Null)),
                Arc::new(BTreeMap::new()),
                Arc::new(crate::runtime::GraphShared::new(config)),
            )
        }

        for bound in [
            Timestamp::unset(),
            Timestamp::unstarted(),
            Timestamp::done(),
        ] {
            let mut ctx = context();
            let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
            unsafe { lmflow_ctx_set_next_ts_bound(c, 0, bound.0) };
            assert!(ctx.output_failed);
            assert!(ctx
                .error_msg
                .as_deref()
                .unwrap()
                .contains("has invalid bound"));
            assert!(ctx.next_bounds[0].is_none());
        }

        let mut ctx = context();
        let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
        unsafe { lmflow_ctx_set_next_ts_bound(c, 0, Timestamp::one_over_post_stream().0) };
        assert!(!ctx.output_failed);
        assert_eq!(ctx.next_bounds[0], Some(Timestamp::one_over_post_stream()));

        let mut ctx = context();
        let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
        unsafe {
            lmflow_ctx_emit(c, 0, lmflow_packet_from_i64(1, 20));
            assert!(!ctx.output_failed);
            lmflow_ctx_set_next_ts_bound(c, 0, 10);
        }
        assert!(ctx.output_failed);
        assert!(ctx
            .error_msg
            .as_deref()
            .unwrap()
            .contains("precedes last emitted packet timestamp 20"));
        assert_eq!(ctx.next_bounds[0], None);
        assert!(last_error::take().contains("precedes last emitted packet timestamp 20"));
    }

    #[test]
    fn option_array_length_queries_do_not_allocate_from_cap() {
        let root: serde_yaml::Value = serde_yaml::from_str(
            r#"{"ints":[1,2,3],"floats":[0.5,1.5],"strings":["first","second"]}"#,
        )
        .unwrap();
        let options = Arc::new(crate::context::Options::new(root));
        let config: crate::config::GraphConfig = serde_yaml::from_str("{}").unwrap();
        let ports = Arc::new(crate::kernel::PortTable::default());
        let ctx = crate::context::Context::new(
            "node".into(),
            "kernel".into(),
            ports.clone(),
            ports,
            options,
            Arc::new(BTreeMap::new()),
            Arc::new(crate::runtime::GraphShared::new(config)),
        );
        let c = &ctx as *const crate::context::Context as *const LMFlowContext;

        unsafe {
            // The caller may query the required length with an unusable capacity. No
            // allocation proportional to cap may happen before the null check.
            assert_eq!(
                lmflow_ctx_option_i64_array(c, c"ints".as_ptr(), std::ptr::null_mut(), usize::MAX),
                3
            );
            assert_eq!(
                lmflow_ctx_option_f64_array(
                    c,
                    c"floats".as_ptr(),
                    std::ptr::null_mut(),
                    usize::MAX
                ),
                2
            );
            assert_eq!(
                lmflow_ctx_option_str_array(
                    c,
                    c"strings".as_ptr(),
                    std::ptr::null_mut(),
                    usize::MAX
                ),
                2
            );

            let mut ints = [99i64; 2];
            let mut floats = [99.0f64; 1];
            let mut strings = [std::ptr::null(); 1];
            assert_eq!(
                lmflow_ctx_option_i64_array(c, c"ints".as_ptr(), ints.as_mut_ptr(), ints.len()),
                3
            );
            assert_eq!(
                lmflow_ctx_option_f64_array(
                    c,
                    c"floats".as_ptr(),
                    floats.as_mut_ptr(),
                    floats.len()
                ),
                2
            );
            assert_eq!(
                lmflow_ctx_option_str_array(
                    c,
                    c"strings".as_ptr(),
                    strings.as_mut_ptr(),
                    strings.len()
                ),
                2
            );
            assert_eq!(ints, [1, 2]);
            assert_eq!(floats, [0.5]);
            assert_eq!(
                std::ffi::CStr::from_ptr(strings[0]).to_str().unwrap(),
                "first"
            );
        }
    }

    #[test]
    fn indexed_c_input_ownership_preserves_batch_items() {
        let config: crate::config::GraphConfig = serde_yaml::from_str("nodes: []").unwrap();
        let in_ports = Arc::new(crate::kernel::PortTable::build(&["in".into()], "test").unwrap());
        let out_ports = Arc::new(crate::kernel::PortTable::build(&["out".into()], "test").unwrap());
        let mut ctx = crate::context::Context::new(
            "node".into(),
            "kernel".into(),
            in_ports,
            out_ports,
            Arc::new(crate::context::Options::new(serde_yaml::Value::Null)),
            Arc::new(BTreeMap::new()),
            Arc::new(crate::runtime::GraphShared::new(config)),
        );
        ctx.input_ts = Timestamp(0);
        ctx.input_batches[0] = vec![
            crate::packet::Packet::new(10i32),
            crate::packet::Packet::new(11i32),
            crate::packet::Packet::new(12i32),
        ];
        let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;

        let taken = unsafe { take_packet(lmflow_ctx_take_input_at(c, 0, 1)) };
        assert_eq!(taken.get::<i32>(), Some(&11));
        assert_eq!(ctx.input_count(0), 2);
        assert_eq!(
            ctx.input_at(0, 0).and_then(|p| p.get::<i32>()).copied(),
            Some(10)
        );
        assert_eq!(
            ctx.input_at(0, 1).and_then(|p| p.get::<i32>()).copied(),
            Some(12)
        );

        unsafe { lmflow_ctx_forward_at(c, 0, 1, 0) };
        assert_eq!(ctx.input_count(0), 2);
        assert_eq!(ctx.staging[0].len(), 1);
        assert_eq!(ctx.staging[0][0].get::<i32>(), Some(&12));

        unsafe { lmflow_ctx_forward_at(c, 0, 9, 0) };
        assert!(ctx.output_failed);
        assert!(last_error::take().contains("item 9"));
        assert_eq!(ctx.staging[0].len(), 1);
        assert_eq!(ctx.input_count(0), 2);

        let first = unsafe { take_packet(lmflow_ctx_take_input(c, 0)) };
        let last = unsafe { take_packet(lmflow_ctx_take_input(c, 0)) };
        assert_eq!(first.get::<i32>(), Some(&10));
        assert_eq!(last.get::<i32>(), Some(&12));
        assert_eq!(ctx.input_count(0), 0);
    }

    #[test]
    fn ctx_emit_rejected_packet_release_may_reenter_context_and_preserves_last_error() {
        use std::ffi::CStr;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ReenterState {
            ctx: *mut LMFlowContext,
            drops: AtomicUsize,
            observed_outputs: AtomicUsize,
        }

        unsafe extern "C" fn reenter_drop(payload: *mut c_void) {
            let state = &*(payload as *const ReenterState);
            state.drops.fetch_add(1, Ordering::SeqCst);
            // Reentering lmflow_ctx_* during drop would violate Rust's &mut Context
            // aliasing rules under Miri if the rejected packet dropped while the
            // mutable reference in lmflow_ctx_emit was still active.
            let n = lmflow_ctx_num_outputs(state.ctx as *const LMFlowContext);
            state.observed_outputs.store(n, Ordering::SeqCst);
            // Trigger an unrelated FFI error to verify lmflow_ctx_emit preserves its own.
            let mut out = std::ptr::null();
            let _ = lmflow_packet_metadata_str(std::ptr::null(), c"k".as_ptr(), &mut out);
        }

        unsafe extern "C" fn reenter_release(user: *mut c_void) {
            reenter_drop(user);
        }

        let make_ctx = || {
            let config: crate::config::GraphConfig = serde_yaml::from_str("{}").unwrap();
            let out_ports =
                Arc::new(crate::kernel::PortTable::build(&["out".into()], "test").unwrap());
            crate::context::Context::new(
                "node".into(),
                "kernel".into(),
                Arc::new(crate::kernel::PortTable::default()),
                out_ports,
                Arc::new(crate::context::Options::new(serde_yaml::Value::Null)),
                Arc::new(BTreeMap::new()),
                Arc::new(crate::runtime::GraphShared::new(config)),
            )
        };

        let mut storage = [1u8, 2, 3, 4];
        let mut buf_desc = LMFlowBuffer {
            data: storage.as_mut_ptr() as *mut c_void,
            ndim: 1,
            dtype: 0, /* U8 */
            ..LMFlowBuffer::default()
        };
        buf_desc.shape[0] = 4;
        buf_desc.strides[0] = 1;

        // 1. External drop_fn packet rejected on out-of-range port.
        {
            let mut ctx = make_ctx();
            let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
            let state = Box::new(ReenterState {
                ctx: c,
                drops: AtomicUsize::new(0),
                observed_outputs: AtomicUsize::new(0),
            });
            let raw = LMFlowPacket {
                payload: (&*state as *const ReenterState) as *mut c_void,
                type_id: crate::packet::type_id::I64,
                timestamp: 5,
                owner: std::ptr::null_mut(),
                drop_fn: Some(reenter_drop),
            };
            unsafe { lmflow_ctx_emit(c, 9, raw) };
            assert_eq!(state.drops.load(Ordering::SeqCst), 1);
            assert_eq!(state.observed_outputs.load(Ordering::SeqCst), 1);
            assert!(ctx.output_failed);
            let err = unsafe {
                CStr::from_ptr(last_error::get())
                    .to_string_lossy()
                    .into_owned()
            };
            assert!(
                err.contains("emit output port index 9 out of range"),
                "got: {err}"
            );
        }

        // 2. Adopted buffer release_fn packet rejected on sentinel timestamp.
        {
            let mut ctx = make_ctx();
            let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
            let state = Box::new(ReenterState {
                ctx: c,
                drops: AtomicUsize::new(0),
                observed_outputs: AtomicUsize::new(0),
            });
            let raw = unsafe {
                lmflow_packet_adopt_buffer(
                    &buf_desc,
                    Timestamp::done().0,
                    Some(reenter_release),
                    (&*state as *const ReenterState) as *mut c_void,
                )
            };
            assert!(!raw.owner.is_null());
            unsafe { lmflow_ctx_emit(c, 0, raw) };
            assert_eq!(state.drops.load(Ordering::SeqCst), 1);
            assert_eq!(state.observed_outputs.load(Ordering::SeqCst), 1);
            assert!(ctx.output_failed);
            let err = unsafe {
                CStr::from_ptr(last_error::get())
                    .to_string_lossy()
                    .into_owned()
            };
            assert!(err.contains("has invalid packet timestamp"), "got: {err}");
        }

        // 3. Adopted buffer release_fn packet rejected on next_bound violation.
        {
            let mut ctx = make_ctx();
            let c = &mut ctx as *mut crate::context::Context as *mut LMFlowContext;
            unsafe { lmflow_ctx_set_next_ts_bound(c, 0, 10) };
            assert!(!ctx.output_failed);
            let state = Box::new(ReenterState {
                ctx: c,
                drops: AtomicUsize::new(0),
                observed_outputs: AtomicUsize::new(0),
            });
            let raw = unsafe {
                lmflow_packet_adopt_buffer(
                    &buf_desc,
                    5,
                    Some(reenter_release),
                    (&*state as *const ReenterState) as *mut c_void,
                )
            };
            assert!(!raw.owner.is_null());
            unsafe { lmflow_ctx_emit(c, 0, raw) };
            assert_eq!(state.drops.load(Ordering::SeqCst), 1);
            assert_eq!(state.observed_outputs.load(Ordering::SeqCst), 1);
            assert!(ctx.output_failed);
            let err = unsafe {
                CStr::from_ptr(last_error::get())
                    .to_string_lossy()
                    .into_owned()
            };
            assert!(err.contains("precedes explicit bound"), "got: {err}");
        }
    }
}
