use super::*;

unsafe fn runner_ref<'a>(p: *mut LMFlowKernelRunner) -> Option<&'a mut KernelRunnerHandle> {
    (!p.is_null()).then(|| &mut *(p as *mut KernelRunnerHandle))
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_new(
    kernel: *const c_char,
    input_ports: usize,
    output_ports: usize,
) -> *mut LMFlowKernelRunner {
    guard_val(std::ptr::null_mut(), || {
        let Some(name) = cstr(kernel) else {
            last_error::set("kernel name is null");
            return std::ptr::null_mut();
        };
        match KernelRunner::new(name, input_ports, output_ports) {
            Ok(runner) => {
                Box::into_raw(Box::new(KernelRunnerHandle { runner })) as *mut LMFlowKernelRunner
            }
            Err(error) => {
                last_error::set(&error.to_string());
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_free(p: *mut LMFlowKernelRunner) {
    guard_val((), || {
        if !p.is_null() {
            drop(Box::from_raw(p as *mut KernelRunnerHandle));
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_set_options_json(
    p: *mut LMFlowKernelRunner,
    json: *const c_char,
) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        let Some(json) = cstr(json) else {
            return fail(Error::InvalidArg(
                "options JSON is null or invalid UTF-8".into(),
            ));
        };
        to_status(handle.runner.set_options_json(json))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_set_side_packet(
    p: *mut LMFlowKernelRunner,
    name: *const c_char,
    packet: LMFlowPacket,
) -> i32 {
    guard(|| {
        let mut owned = Some(take_packet(packet));
        let replaced = {
            let Some(handle) = runner_ref(p) else {
                return fail(Error::InvalidArg("kernel runner handle is null".into()));
            };
            let Some(name) = cstr(name) else {
                return fail(Error::InvalidArg("side packet name is null".into()));
            };
            handle.runner.set_side_packet_replacing(name, &mut owned)
        };
        // The mutable runner borrow has ended. Releasing the displaced packet may invoke a
        // native callback that reenters this same runner handle.
        let result = replaced.as_ref().map(|_| ()).map_err(|error| error.clone());
        drop(replaced);
        drop(owned);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_add_input(
    p: *mut LMFlowKernelRunner,
    port: usize,
    packet: LMFlowPacket,
) -> i32 {
    guard(|| {
        let mut owned = Some(take_packet(packet));
        let result = {
            let Some(handle) = runner_ref(p) else {
                return fail(Error::InvalidArg("kernel runner handle is null".into()));
            };
            handle.runner.add_input_owned(port, &mut owned)
        };
        // Keep the transferred packet alive until the mutable runner borrow has ended.
        drop(owned);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_process(
    p: *mut LMFlowKernelRunner,
    timestamp: i64,
) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        match handle
            .runner
            .process_pending(crate::timestamp::Timestamp(timestamp))
        {
            Ok(_) => code::OK,
            Err(error) => fail(error),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_try_next(
    p: *mut LMFlowKernelRunner,
    port: usize,
    out: *mut LMFlowPacket,
) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        if out.is_null() {
            return fail(Error::InvalidArg("output packet pointer is null".into()));
        }
        let packet = &*out;
        if !packet.owner.is_null() || !packet.payload.is_null() || packet.drop_fn.is_some() {
            return fail(Error::InvalidArg(
                "output packet must be empty before receiving".into(),
            ));
        }
        match handle.runner.try_output(port) {
            Ok(Some(packet)) => {
                *out = own_packet(packet);
                code::OK
            }
            Ok(None) => code::WOULD_BLOCK,
            Err(error) => fail(error),
        }
    })
}

// Explicit instance/run lifecycle matching Graph and the v6 C ABI.
#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_initialize(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        to_status(handle.runner.initialize())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_begin_run(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        to_status(handle.runner.begin_run())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_end_run(
    p: *mut LMFlowKernelRunner,
    kind: u32,
    error: *const c_char,
) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        let termination = match kind {
            super::TERMINATION_NORMAL => crate::lifecycle::RunTermination::Normal,
            super::TERMINATION_CANCELLED => crate::lifecycle::RunTermination::Cancelled,
            super::TERMINATION_ERROR => {
                let Some(message) = cstr(error).filter(|message| !message.is_empty()) else {
                    return fail(Error::InvalidArg(
                        "error termination requires UTF-8 error text".into(),
                    ));
                };
                crate::lifecycle::RunTermination::Error(Error::Kernel(message.to_string()))
            }
            _ => {
                return fail(Error::InvalidArg(format!(
                    "unknown termination kind {kind}"
                )))
            }
        };
        to_status(handle.runner.end_run(termination))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_shutdown(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        handle.runner.shutdown().map_or(code::OK, |report| {
            if report.is_empty() {
                code::OK
            } else {
                fail(report.first_error().unwrap().clone())
            }
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_cleanup_report_json(
    p: *mut LMFlowKernelRunner,
) -> *const c_char {
    guard_val(c"".as_ptr(), || {
        let Some(handle) = runner_ref(p) else {
            last_error::set("kernel runner handle is null");
            return c"".as_ptr();
        };
        store_thread_string(handle.runner.cleanup_report().to_json())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_termination(
    p: *mut LMFlowKernelRunner,
    kind_out: *mut u32,
    error_out: *mut *const c_char,
) -> i32 {
    guard(|| {
        if kind_out.is_null() || error_out.is_null() {
            return fail(Error::InvalidArg(
                "termination output pointers are null".into(),
            ));
        }
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        let Some(termination) = handle.runner.termination() else {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifecycle::RunTermination;
    use crate::status::Result;
    use crate::{register_kernel, Kernel, KernelCtx};

    #[derive(Default)]
    struct DiagnosticProbe;

    impl Kernel for DiagnosticProbe {
        fn process(&mut self, _context: &mut KernelCtx) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn termination_getter_escapes_embedded_nul_diagnostics() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| register_kernel::<DiagnosticProbe>("DiagnosticProbe").unwrap());
        let mut runner = KernelRunner::new("DiagnosticProbe", 0, 0).unwrap();
        runner.begin_run().unwrap();
        let original = RunTermination::Error(crate::Error::Kernel("bad\0错误".into()));
        runner.end_run(original.clone()).unwrap();
        assert_eq!(runner.termination(), Some(original));
        let handle =
            Box::into_raw(Box::new(KernelRunnerHandle { runner })) as *mut LMFlowKernelRunner;
        let mut kind = u32::MAX;
        let mut message = std::ptr::null();
        assert_eq!(
            unsafe { lmflow_kernel_runner_termination(handle, &mut kind, &mut message) },
            code::OK
        );
        assert_eq!(kind, TERMINATION_ERROR);
        let message = unsafe { std::ffi::CStr::from_ptr(message) }
            .to_str()
            .unwrap();
        assert_eq!(message, "bad\\0错误");
        unsafe { lmflow_kernel_runner_free(handle) };
    }
}
