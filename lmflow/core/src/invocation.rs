//! Kernel contract and invocation validation shared by Graph and KernelRunner.
//!
//! Scheduling, input ownership and output delivery remain with each driver. In
//! particular Graph must propagate ingress statistics before releasing inputs.
//! Validation borrows existing buffers; failure discards staging without losing
//! its capacity, and successful output is not cloned or published here.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::context::{Context, Options};
use crate::kernel::Contract;
use crate::status::{code, Error, Result};

pub(crate) fn validate_contract(origin: &str, contract: &Contract) -> Result<()> {
    for (which, types) in [
        ("input", &contract.input_types),
        ("output", &contract.output_types),
    ] {
        for (i, &type_id) in types.iter().enumerate() {
            crate::packet::validate_type_id(type_id).map_err(|error| {
                Error::InvalidArg(format!(
                    "{origin}: {which} port {i} declares an invalid type: \
                     {error}"
                ))
            })?;
        }
    }
    let mut required = std::collections::BTreeSet::new();
    for side_packet in &contract.required_side_packets {
        if side_packet.is_empty() {
            return Err(Error::InvalidArg(format!(
                "{origin}: GetContract declares an empty required side packet name"
            )));
        }
        if !required.insert(side_packet) {
            return Err(Error::InvalidArg(format!(
                "{origin}: GetContract declares required side packet `{side_packet}` more than once"
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_inputs(ctx: &Context, types: &[u64]) -> Result<()> {
    for (port, &want) in types.iter().enumerate() {
        let is_batch = ctx
            .input_batches
            .get(port)
            .is_some_and(|batch| !batch.is_empty());
        for item in 0..ctx.input_count(port) {
            let Some(pkt) = ctx.input_at(port, item) else {
                continue;
            };
            if pkt.is_empty() {
                continue; // 空包(时间戳边界)不参与类型校验
            }
            let got = pkt.type_id();
            let location = || {
                if is_batch {
                    format!(" (batch item {item})")
                } else {
                    String::new()
                }
            };

            crate::packet::validate_type_id(got).map_err(|error| {
                Error::Kernel(format!(
                    "[{}] input port `{}`{} carries an invalid type: {error}",
                    ctx.node_name,
                    ctx.in_ports.name(port).unwrap_or("?"),
                    location(),
                ))
            })?;

            if want == 0 {
                continue; // 未声明类型 = 接受任意
            }
            if got != want {
                // `got == NONE` 是一个**有明确出路**的特例,但出路取决于包是谁造的 ——
                // 按 payload 形态分别给建议,否则会把 Rust API 推给 C/C++ 宿主(或反之)。
                // NONE 的来源不止一个:`Packet::new`(Native)、`from_foreign(.., 0, ..)`、
                // 以及 C ABI 侧 type_id 填 0 的自建包(Foreign)。
                let hint = if got == crate::packet::type_id::NONE {
                    match pkt.payload() {
                        Some(crate::packet::Payload::Foreign(_)) => {
                            " (the packet carries no declared type: its type_id is \
                             LMFLOW_TYPE_NONE, which means \"skip type checking\"; set a real \
                             LMFLOW_TYPE_* on the packet you submit, or declare this port as \
                             any-type)"
                        }
                        // Native = Rust 原生 payload,只可能来自 Rust 宿主
                        _ => {
                            " (the packet carries no declared type because its payload is \
                             Rust-native, e.g. built with `Packet::new`; use \
                             `Packet::from_i64` / `from_f64` / `from_builtin` for built-in \
                             payloads, implement `InteropType` and use `Packet::from_interop` \
                             for a custom type, or use unsafe `Packet::new_interop` only after \
                             manually proving the ABI layout)"
                        }
                    }
                } else {
                    ""
                };
                return Err(Error::Kernel(format!(
                    "[{}] input port `{}`{} type mismatch: contract declares {}, actual {}{}",
                    ctx.node_name,
                    ctx.in_ports.name(port).unwrap_or("?"),
                    location(),
                    crate::packet::type_name(want),
                    crate::packet::type_name(got),
                    hint,
                )));
            }
        }
    }
    Ok(())
}

fn check_outputs(ctx: &Context, types: &[u64]) -> Result<()> {
    for (port, packets) in ctx.staging.iter().enumerate() {
        let want = types[port];
        for pkt in packets {
            if pkt.is_empty() {
                continue;
            }
            let got = pkt.type_id();
            crate::packet::validate_type_id(got).map_err(|error| {
                Error::Kernel(format!(
                    "[{}] output port `{}` carries an invalid type: {error}",
                    ctx.node_name,
                    ctx.out_ports.name(port).unwrap_or("?"),
                ))
            })?;
            if want != crate::packet::type_id::NONE && got != want {
                return Err(Error::Kernel(format!(
                    "[{}] output port `{}` type mismatch: contract declares {}, actual {}",
                    ctx.node_name,
                    ctx.out_ports.name(port).unwrap_or("?"),
                    crate::packet::type_name(want),
                    crate::packet::type_name(got),
                )));
            }
        }
    }
    Ok(())
}

/// Complete callback validation before the driver publishes any output. A
/// callback failure takes precedence over invalid output and drops partial work.
/// The raw status remains available to track a successful Initialize's EndRun/Shutdown obligation.
pub(crate) fn finish(ctx: &mut Context, types: &[u64], status: i32) -> Result<()> {
    let mut discarded = Vec::new();
    let result = finish_deferring_discarded(ctx, types, status, &mut discarded);
    drop(discarded);
    result
}

/// Same validation as [`finish`], but moves discarded staged outputs into `discarded` so callers
/// such as the C ABI KernelRunner can drop them after releasing their mutable borrow.
pub(crate) fn finish_deferring_discarded(
    ctx: &mut Context,
    types: &[u64],
    status: i32,
    discarded: &mut Vec<crate::packet::Packet>,
) -> Result<()> {
    let result = if status != 0 {
        Err(ctx.take_error(status))
    } else {
        check_outputs(ctx, types)
    };
    if result.is_err() {
        ctx.take_staging(discarded);
    }
    result
}

/// Run a kernel's `on_options_updated` hook transactionally against `ctx`.
///
/// Snapshots `ctx.options` and `ctx.options_version`, installs `candidate` and
/// `target_version`, executes `invoke` under `catch_unwind` with
/// `in_options_hook = true`, resets transient/source/staging state on exit, and
/// rolls `ctx.options` and `ctx.options_version` back on non-zero status or
/// panic.
pub(crate) fn run_options_hook<F>(
    ctx: &mut Context,
    candidate: Arc<Options>,
    target_version: u64,
    invoke: F,
) -> Result<()>
where
    F: FnOnce(*mut c_void) -> i32,
{
    let prev_opts = ctx.options.clone();
    let prev_ver = ctx.options_version;
    ctx.options = candidate;
    ctx.options_version = target_version;
    ctx.in_options_hook = true;
    ctx.error_msg = None;
    ctx.output_failed = false;
    let status = match catch_unwind(AssertUnwindSafe(|| {
        invoke(ctx as *mut Context as *mut c_void)
    })) {
        Ok(rc) => rc,
        Err(_) => {
            ctx.set_error("kernel panicked inside on_options_updated");
            code::PANIC
        }
    };
    ctx.in_options_hook = false;
    ctx.output_failed = false;
    ctx.source_done = false;
    ctx.source_yield = None;
    ctx.continue_streaming = false;
    ctx.discard_staging();
    if status == 0 {
        ctx.error_msg = None;
        Ok(())
    } else {
        let err = ctx.take_error(status);
        ctx.options = prev_opts;
        ctx.options_version = prev_ver;
        Err(err)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::config::GraphConfig;
    use crate::kernel::PortTable;
    use crate::packet::Packet;
    use crate::runtime::GraphShared;
    use crate::timestamp::Timestamp;

    fn test_context(initial_yaml: &str) -> Context {
        let value: serde_yaml::Value = serde_yaml::from_str(initial_yaml).unwrap();
        let mut ctx = Context::new(
            "test_node".into(),
            "TestKernel".into(),
            Arc::new(PortTable::build(&[], "test input").unwrap()),
            Arc::new(PortTable::build(&["out".into()], "test output").unwrap()),
            Arc::new(Options::new(value)),
            Arc::new(BTreeMap::new()),
            Arc::new(GraphShared::new(GraphConfig::default())),
        );
        ctx.options_version = 1;
        ctx
    }

    #[test]
    fn options_hook_commits_and_clears_transient_flags() {
        let mut ctx = test_context("gain: 1.0");
        let cand = Arc::new(Options::new(serde_yaml::from_str("gain: 2.5").unwrap()));

        let res = run_options_hook(&mut ctx, cand, 2, |raw| {
            let c = unsafe { &mut *(raw as *mut Context) };
            assert!(c.in_options_hook);
            assert_eq!(c.options_version, 2);
            assert_eq!(c.options.f64("gain"), Some(2.5));
            // Emitting or setting timestamp bounds inside the hook must fail.
            assert!(c.emit(0, Packet::from_i64(7).at(Timestamp(1))).is_err());
            assert!(c.set_next_bound(0, Timestamp(2)).is_err());
            // Flags mutated by C ABI or a misbehaving hook must be cleared on exit.
            c.output_failed = true;
            c.source_done = true;
            c.source_yield = Some(std::time::Duration::from_millis(5));
            c.continue_streaming = true;
            c.set_error("transient warning ignored on OK");
            0
        });

        assert!(res.is_ok());
        assert!(!ctx.in_options_hook);
        assert!(!ctx.output_failed);
        assert!(!ctx.source_done);
        assert!(ctx.source_yield.is_none());
        assert!(!ctx.continue_streaming);
        assert!(ctx.error_msg.is_none());
        assert_eq!(ctx.options_version, 2);
        assert_eq!(ctx.options.f64("gain"), Some(2.5));
    }

    #[test]
    fn options_hook_error_rolls_back_options_and_version() {
        let mut ctx = test_context("gain: 1.0");
        let cand = Arc::new(Options::new(serde_yaml::from_str("gain: -5.0").unwrap()));

        let err = run_options_hook(&mut ctx, cand, 3, |raw| {
            let c = unsafe { &mut *(raw as *mut Context) };
            c.set_error("gain must be non-negative");
            c.source_done = true;
            code::INVALID_ARG
        })
        .unwrap_err();

        assert!(err.to_string().contains("gain must be non-negative"));
        assert!(!ctx.in_options_hook);
        assert!(!ctx.output_failed);
        assert!(!ctx.source_done);
        assert_eq!(ctx.options_version, 1);
        assert_eq!(ctx.options.f64("gain"), Some(1.0));
    }

    #[test]
    fn options_hook_panic_is_caught_and_rolls_back() {
        let mut ctx = test_context("gain: 1.0");
        let cand = Arc::new(Options::new(serde_yaml::from_str("gain: 9.0").unwrap()));

        let err = run_options_hook(&mut ctx, cand, 4, |_raw| {
            panic!("simulated hook panic");
        })
        .unwrap_err();

        assert!(matches!(err, Error::Kernel(_)));
        assert!(err
            .to_string()
            .contains("panicked inside on_options_updated"));
        assert!(!ctx.in_options_hook);
        assert!(!ctx.output_failed);
        assert_eq!(ctx.options_version, 1);
        assert_eq!(ctx.options.f64("gain"), Some(1.0));
    }
}
