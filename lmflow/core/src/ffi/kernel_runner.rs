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
pub unsafe extern "C" fn lmflow_kernel_runner_start(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        to_status(handle.runner.open())
    })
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
        let owned = take_packet(packet);
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        let Some(name) = cstr(name) else {
            return fail(Error::InvalidArg("side packet name is null".into()));
        };
        to_status(handle.runner.set_side_packet(name, owned))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_add_input(
    p: *mut LMFlowKernelRunner,
    port: usize,
    packet: LMFlowPacket,
) -> i32 {
    guard(|| {
        let owned = take_packet(packet);
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        to_status(handle.runner.add_input(port, owned))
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

// Explicit v5 lifecycle. The legacy start/process/close functions remain available and
// adapt v4 registrations; v5 callers opt into separate instance and run phases.
#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_initialize_v5(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        to_status(handle.runner.initialize())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_begin_run_v5(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        to_status(handle.runner.begin_run())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_end_run_v5(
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
pub unsafe extern "C" fn lmflow_kernel_runner_shutdown_v5(p: *mut LMFlowKernelRunner) -> i32 {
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
pub unsafe extern "C" fn lmflow_kernel_runner_cleanup_report_json_v5(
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
pub unsafe extern "C" fn lmflow_kernel_runner_termination_v5(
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

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_close(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let Some(handle) = runner_ref(p) else {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        };
        match handle.runner.close() {
            Ok(_) => code::OK,
            Err(error) => fail(error),
        }
    })
}
