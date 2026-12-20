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
        // Validate arguments before borrowing the runner and capture every result inside the
        // borrow scope so rejected and displaced packets drop only after the mutable borrow ends:
        // either drop callback may reenter this same runner handle.
        let (replaced, result) = match (|| {
            if p.is_null() {
                return Err(Error::InvalidArg("kernel runner handle is null".into()));
            }
            let name = cstr(name).ok_or_else(|| {
                Error::InvalidArg("side packet name is null or invalid UTF-8".into())
            })?;
            let handle = runner_ref(p)
                .ok_or_else(|| Error::InvalidArg("kernel runner handle is null".into()))?;
            handle.runner.set_side_packet_replacing(name, &mut owned)
        })() {
            Ok(replaced) => (replaced, Ok(())),
            Err(error) => (None, Err(error)),
        };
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
        let result = match runner_ref(p) {
            Some(handle) => handle.runner.add_input_owned(port, &mut owned),
            None => Err(Error::InvalidArg("kernel runner handle is null".into())),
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
        let (result, released) = {
            let Some(handle) = runner_ref(p) else {
                return fail(Error::InvalidArg("kernel runner handle is null".into()));
            };
            handle
                .runner
                .process_pending_deferring_releases(crate::timestamp::Timestamp(timestamp))
        };
        // Every consumed input has been removed from the runner. Native release callbacks may now
        // safely reenter this handle, including on validation and Process failure paths.
        drop(released);
        match result {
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
        if let Err(error) = require_empty_output(out) {
            return fail(error);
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

    fn ensure_diagnostic_probe() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| register_kernel::<DiagnosticProbe>("DiagnosticProbe").unwrap());
    }

    #[test]
    fn termination_getter_escapes_embedded_nul_diagnostics() {
        ensure_diagnostic_probe();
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

    #[test]
    fn side_packet_release_callbacks_may_reenter_same_runner() {
        use std::ffi::{c_void, CStr};

        ensure_diagnostic_probe();

        struct ReentryProbe {
            runner: *mut LMFlowKernelRunner,
            calls: usize,
            reentered: bool,
            query_status: i32,
            mutate_side_packet: bool,
            mutate_status: i32,
            error_status: i32,
        }

        unsafe extern "C" fn on_release(ptr: *mut c_void) {
            let probe = &mut *(ptr as *mut ReentryProbe);
            probe.calls += 1;
            let mut kind = u32::MAX;
            let mut error = std::ptr::null();
            probe.query_status =
                lmflow_kernel_runner_termination(probe.runner, &mut kind, &mut error);
            if probe.mutate_side_packet {
                probe.mutate_status = lmflow_kernel_runner_set_side_packet(
                    probe.runner,
                    c"reentered".as_ptr(),
                    lmflow_packet_from_i64(77, 0),
                );
            }
            // Trigger an unrelated FFI error inside the callback to verify the outer rejected
            // call still reports its own diagnostic in last_error.
            probe.error_status =
                lmflow_kernel_runner_set_options_json(probe.runner, c"{not-json".as_ptr());
            probe.reentered = true;
        }

        fn make_probe(
            runner: *mut LMFlowKernelRunner,
            mutate_side_packet: bool,
        ) -> *mut ReentryProbe {
            Box::into_raw(Box::new(ReentryProbe {
                runner,
                calls: 0,
                reentered: false,
                query_status: code::OK,
                mutate_side_packet,
                mutate_status: code::INVALID_ARG,
                error_status: code::OK,
            }))
        }

        unsafe fn make_packet(
            probe: *mut ReentryProbe,
            bytes: &mut [u8; 4],
            adopted: bool,
        ) -> LMFlowPacket {
            let ptr = probe.cast::<c_void>();
            if adopted {
                let mut buffer = LMFlowBuffer {
                    data: bytes.as_mut_ptr().cast(),
                    ndim: 1,
                    dtype: 0, // U8
                    device: DEVICE_CPU,
                    ..LMFlowBuffer::default()
                };
                buffer.shape[0] = 4;
                buffer.strides[0] = 1;
                let packet = lmflow_packet_adopt_buffer(&buffer, 0, Some(on_release), ptr);
                assert!(!packet.owner.is_null());
                packet
            } else {
                LMFlowPacket {
                    payload: ptr,
                    type_id: 42,
                    timestamp: crate::timestamp::Timestamp::unset().0,
                    owner: std::ptr::null_mut(),
                    drop_fn: Some(on_release),
                }
            }
        }

        let runner = unsafe { lmflow_kernel_runner_new(c"DiagnosticProbe".as_ptr(), 0, 0) };
        assert!(!runner.is_null());

        let invalid_utf8 = b"\xc3\x28\0";
        let invalid_names = [std::ptr::null(), invalid_utf8.as_ptr().cast()];

        // Invalid-name rejections (NULL and invalid UTF-8) for both drop_fn and release_fn.
        for adopted in [false, true] {
            for name in invalid_names {
                let mut bytes = [1u8, 2, 3, 4];
                let probe_ptr = make_probe(runner, true);
                let packet = unsafe { make_packet(probe_ptr, &mut bytes, adopted) };
                let status = unsafe { lmflow_kernel_runner_set_side_packet(runner, name, packet) };
                let probe = unsafe { Box::from_raw(probe_ptr) };
                assert_eq!(status, code::INVALID_ARG);
                let error = unsafe { CStr::from_ptr(last_error::get()) }.to_string_lossy();
                assert!(
                    error.contains("side packet name is null or invalid UTF-8"),
                    "{error}"
                );
                assert_eq!(probe.calls, 1);
                assert!(probe.reentered);
                assert_eq!(probe.query_status, code::WOULD_BLOCK);
                assert_eq!(probe.mutate_status, code::OK);
                assert_eq!(probe.error_status, code::INVALID_ARG);
            }
        }

        // Displaced (replaced) side packets for both drop_fn and release_fn.
        for adopted in [false, true] {
            let mut bytes = [1u8, 2, 3, 4];
            let probe_ptr = make_probe(runner, true);
            let old = unsafe { make_packet(probe_ptr, &mut bytes, adopted) };
            assert_eq!(
                unsafe { lmflow_kernel_runner_set_side_packet(runner, c"replace".as_ptr(), old) },
                code::OK
            );
            assert_eq!(
                unsafe {
                    lmflow_kernel_runner_set_side_packet(
                        runner,
                        c"replace".as_ptr(),
                        lmflow_packet_from_i64(2, 0),
                    )
                },
                code::OK
            );
            let probe = unsafe { Box::from_raw(probe_ptr) };
            assert_eq!(probe.calls, 1);
            assert!(probe.reentered);
            assert_eq!(probe.query_status, code::WOULD_BLOCK);
            assert_eq!(probe.mutate_status, code::OK);
            assert_eq!(probe.error_status, code::INVALID_ARG);
        }

        // Post-initialize rejection (State error).
        assert_eq!(unsafe { lmflow_kernel_runner_initialize(runner) }, code::OK);
        for adopted in [false, true] {
            let mut bytes = [1u8, 2, 3, 4];
            let probe_ptr = make_probe(runner, false);
            let packet = unsafe { make_packet(probe_ptr, &mut bytes, adopted) };
            let status = unsafe {
                lmflow_kernel_runner_set_side_packet(runner, c"post-init".as_ptr(), packet)
            };
            let probe = unsafe { Box::from_raw(probe_ptr) };
            assert_eq!(status, code::STATE);
            let error = unsafe { CStr::from_ptr(last_error::get()) }.to_string_lossy();
            assert!(
                error.contains("side packets must be set before initialize"),
                "{error}"
            );
            assert_eq!(probe.calls, 1);
            assert!(probe.reentered);
            assert_eq!(probe.query_status, code::WOULD_BLOCK);
            assert_eq!(probe.error_status, code::STATE);
        }

        // Post-shutdown rejection (State error).
        assert_eq!(unsafe { lmflow_kernel_runner_shutdown(runner) }, code::OK);
        for adopted in [false, true] {
            let mut bytes = [1u8, 2, 3, 4];
            let probe_ptr = make_probe(runner, false);
            let packet = unsafe { make_packet(probe_ptr, &mut bytes, adopted) };
            let status = unsafe {
                lmflow_kernel_runner_set_side_packet(runner, c"post-shutdown".as_ptr(), packet)
            };
            let probe = unsafe { Box::from_raw(probe_ptr) };
            assert_eq!(status, code::STATE);
            let error = unsafe { CStr::from_ptr(last_error::get()) }.to_string_lossy();
            assert!(error.contains("kernel runner is shut down"), "{error}");
            assert_eq!(probe.calls, 1);
            assert!(probe.reentered);
            assert_eq!(probe.query_status, code::WOULD_BLOCK);
            assert_eq!(probe.error_status, code::STATE);
        }

        unsafe { lmflow_kernel_runner_free(runner) };
    }
}
