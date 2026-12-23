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
pub unsafe extern "C" fn lmflow_kernel_runner_update_options_json(
    p: *mut LMFlowKernelRunner,
    json: *const c_char,
    mode: u32,
    version_out: *mut u64,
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
        let mode = match crate::options_control::OptionsUpdateMode::from_u32(mode) {
            Ok(m) => m,
            Err(e) => return fail(e),
        };
        match handle.runner.update_options_json(json, mode) {
            Ok(ver) => {
                if !version_out.is_null() {
                    *version_out = ver;
                }
                code::OK
            }
            Err(e) => fail(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_options_version(p: *const LMFlowKernelRunner) -> u64 {
    guard_val(0, || {
        if p.is_null() {
            0
        } else {
            (&*(p as *const KernelRunnerHandle))
                .runner
                .options_version()
        }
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
        let (result, released) = match runner_ref(p) {
            Some(handle) => handle
                .runner
                .process_pending_deferring_releases(crate::timestamp::Timestamp(timestamp)),
            None => (
                Err(Error::InvalidArg("kernel runner handle is null".into())),
                Vec::new(),
            ),
        };
        // Every consumed input and any discarded staged output has been removed from the runner.
        // Native release callbacks may now safely reenter this handle, including on validation,
        // implicit lifecycle, Process, and output-contract failure paths.
        drop(released);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_wants_continue(p: *mut LMFlowKernelRunner) -> bool {
    guard_val(false, || {
        runner_ref(p).is_some_and(|handle| handle.runner.wants_continue())
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_continue_process(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let (result, released) = match runner_ref(p) {
            Some(handle) => handle.runner.continue_process_deferring_releases(),
            None => (
                Err(Error::InvalidArg("kernel runner handle is null".into())),
                Vec::new(),
            ),
        };
        drop(released);
        to_status(result)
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
        let (result, released) = match runner_ref(p) {
            Some(handle) => handle.runner.initialize_deferring_releases(),
            None => (
                Err(Error::InvalidArg("kernel runner handle is null".into())),
                Vec::new(),
            ),
        };
        drop(released);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_begin_run(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let (result, released) = match runner_ref(p) {
            Some(handle) => handle.runner.begin_run_deferring_releases(),
            None => (
                Err(Error::InvalidArg("kernel runner handle is null".into())),
                Vec::new(),
            ),
        };
        drop(released);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_end_run(
    p: *mut LMFlowKernelRunner,
    kind: u32,
    error: *const c_char,
) -> i32 {
    guard(|| {
        if p.is_null() {
            return fail(Error::InvalidArg("kernel runner handle is null".into()));
        }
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
        let (result, released) = match runner_ref(p) {
            Some(handle) => handle.runner.end_run_deferring_releases(termination),
            None => (
                Err(Error::InvalidArg("kernel runner handle is null".into())),
                Vec::new(),
            ),
        };
        drop(released);
        to_status(result)
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_kernel_runner_shutdown(p: *mut LMFlowKernelRunner) -> i32 {
    guard(|| {
        let (result, released) = match runner_ref(p) {
            Some(handle) => handle.runner.shutdown_deferring_releases(),
            None => (
                Err(Error::InvalidArg("kernel runner handle is null".into())),
                Vec::new(),
            ),
        };
        drop(released);
        match result {
            Ok(report) if report.is_empty() => code::OK,
            Ok(report) => fail(report.first_error().unwrap().clone()),
            Err(error) => fail(error),
        }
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

        let valid_custom_type = crate::packet::fnv1a_type_id("lmflow.test.SidePacketReentryType");
        crate::packet::register_type_descriptor(
            valid_custom_type,
            "lmflow.test.SidePacketReentryType",
            std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
        )
        .unwrap();

        unsafe fn make_external_packet(probe: *mut ReentryProbe, type_id: u64) -> LMFlowPacket {
            LMFlowPacket {
                payload: probe.cast::<c_void>(),
                type_id,
                timestamp: crate::timestamp::Timestamp::unset().0,
                owner: std::ptr::null_mut(),
                drop_fn: Some(on_release),
            }
        }

        let make_packet = |probe: *mut ReentryProbe, bytes: &mut [u8; 4], adopted: bool| unsafe {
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
                make_external_packet(probe, valid_custom_type)
            }
        };

        let runner = unsafe { lmflow_kernel_runner_new(c"DiagnosticProbe".as_ptr(), 0, 0) };
        assert!(!runner.is_null());

        // Invalid payload type-ID rejections (HOST_OBJECT, reserved 8/15, unregistered custom)
        // must fail before storing the packet, preserve any existing valid side packet, and defer
        // the rejected packet's release callback until after the mutable runner borrow ends.
        assert_eq!(
            unsafe {
                lmflow_kernel_runner_set_side_packet(
                    runner,
                    c"keep".as_ptr(),
                    lmflow_packet_from_i64(99, 0),
                )
            },
            code::OK
        );
        for (bad_type_id, expected_diag) in [
            (crate::packet::type_id::HOST_OBJECT, "HOST_OBJECT"),
            (8, "reserved"),
            (15, "reserved"),
            (0xdead_beef, "unregistered custom type id"),
        ] {
            let probe_ptr = make_probe(runner, true);
            let packet = unsafe { make_external_packet(probe_ptr, bad_type_id) };
            let status =
                unsafe { lmflow_kernel_runner_set_side_packet(runner, c"keep".as_ptr(), packet) };
            let probe = unsafe { Box::from_raw(probe_ptr) };
            assert_eq!(status, code::INVALID_ARG);
            let error = unsafe { CStr::from_ptr(last_error::get()) }.to_string_lossy();
            assert!(
                error.contains("side packet `keep`") && error.contains(expected_diag),
                "unexpected error for type_id {bad_type_id}: {error}"
            );
            assert_eq!(probe.calls, 1);
            assert!(probe.reentered);
            assert_eq!(probe.query_status, code::WOULD_BLOCK);
            assert_eq!(probe.mutate_status, code::OK);
            assert_eq!(probe.error_status, code::INVALID_ARG);
        }

        let invalid_utf8 = b"\xc3\x28\0";
        let invalid_names = [std::ptr::null(), invalid_utf8.as_ptr().cast()];

        // Invalid-name rejections (NULL and invalid UTF-8) for both drop_fn and release_fn.
        for adopted in [false, true] {
            for name in invalid_names {
                let mut bytes = [1u8, 2, 3, 4];
                let probe_ptr = make_probe(runner, true);
                let packet = make_packet(probe_ptr, &mut bytes, adopted);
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
            let old = make_packet(probe_ptr, &mut bytes, adopted);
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
            let packet = make_packet(probe_ptr, &mut bytes, adopted);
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
            let packet = make_packet(probe_ptr, &mut bytes, adopted);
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

    #[derive(Default)]
    struct ProcessReleaseProbe;

    impl Kernel for ProcessReleaseProbe {
        fn get_contract(c: &mut crate::KernelContract) {
            c.input_any(0);
            if c.num_outputs() > 0 {
                c.output_type(0, crate::packet::type_id::STR);
            }
        }

        fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
            if cc.option_bool("fail_init", false) {
                return Err(cc.fail("process release probe init failed"));
            }
            Ok(())
        }

        fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
            if cc.option_bool("take_and_emit", false) {
                let taken = cc.take_input(0);
                cc.emit(0, taken)?;
            }
            if cc.option_bool("fail_process", false) {
                return Err(cc.fail("process release probe failed"));
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct ProcessReleaseStrictInputProbe;

    impl Kernel for ProcessReleaseStrictInputProbe {
        fn get_contract(c: &mut crate::KernelContract) {
            c.input_type(0, crate::packet::type_id::STR);
        }

        fn process(&mut self, _cc: &mut KernelCtx) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct ProcessReleaseReqSideProbe;

    impl Kernel for ProcessReleaseReqSideProbe {
        fn get_contract(c: &mut crate::KernelContract) {
            c.input_any(0);
            c.require_side_packet("required-side");
        }

        fn process(&mut self, _cc: &mut KernelCtx) -> Result<()> {
            Ok(())
        }
    }

    fn ensure_process_release_probes() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            register_kernel::<ProcessReleaseProbe>("ProcessReleaseProbe").unwrap();
            register_kernel::<ProcessReleaseStrictInputProbe>("ProcessReleaseStrictInputProbe")
                .unwrap();
            register_kernel::<ProcessReleaseReqSideProbe>("ProcessReleaseReqSideProbe").unwrap();
        });
    }

    #[test]
    fn process_and_lifecycle_release_callbacks_may_reenter_same_runner() {
        use std::ffi::{c_void, CStr};

        ensure_process_release_probes();

        struct ReentryProbe {
            runner: *mut LMFlowKernelRunner,
            calls: usize,
            reentered: bool,
            query_status: i32,
            stage_status: i32,
            error_status: i32,
        }

        unsafe extern "C" fn on_release(ptr: *mut c_void) {
            let probe = &mut *(ptr as *mut ReentryProbe);
            probe.calls += 1;
            let mut kind = u32::MAX;
            let mut error = std::ptr::null();
            probe.query_status =
                lmflow_kernel_runner_termination(probe.runner, &mut kind, &mut error);
            probe.stage_status =
                lmflow_kernel_runner_add_input(probe.runner, 0, lmflow_packet_from_i64(9, 0));
            // Trigger an unrelated FFI error inside the callback to verify failing outer calls
            // still report their own diagnostic in last_error.
            probe.error_status =
                lmflow_kernel_runner_set_options_json(probe.runner, c"{not-json".as_ptr());
            probe.reentered = true;
        }

        unsafe fn make_packet(
            probe: *mut ReentryProbe,
            bytes: &mut [u8; 4],
            adopted: bool,
            type_id: u64,
            timestamp: i64,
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
                let packet = lmflow_packet_adopt_buffer(&buffer, timestamp, Some(on_release), ptr);
                assert!(!packet.owner.is_null());
                packet
            } else {
                LMFlowPacket {
                    payload: ptr,
                    type_id,
                    timestamp,
                    owner: std::ptr::null_mut(),
                    drop_fn: Some(on_release),
                }
            }
        }

        #[derive(Clone, Copy)]
        enum Case {
            CallTimestamp,
            PacketTimestamp,
            UnregisteredForeignType,
            ReservedForeignType,
            InputContract,
            MissingSidePacket,
            InitFailure,
            Success,
            ProcessFailure,
            TakeEmitProcessFailure,
            TakeEmitOutputContract,
            EndRun,
            Shutdown,
        }

        let cases = [
            Case::CallTimestamp,
            Case::PacketTimestamp,
            Case::UnregisteredForeignType,
            Case::ReservedForeignType,
            Case::InputContract,
            Case::MissingSidePacket,
            Case::InitFailure,
            Case::Success,
            Case::ProcessFailure,
            Case::TakeEmitProcessFailure,
            Case::TakeEmitOutputContract,
            Case::EndRun,
            Case::Shutdown,
        ];

        for adopted in [false, true] {
            for case in cases {
                if adopted
                    && matches!(
                        case,
                        Case::UnregisteredForeignType | Case::ReservedForeignType
                    )
                {
                    continue;
                }

                let (kernel, outputs, options): (&CStr, usize, Option<&CStr>) = match case {
                    Case::InputContract => (c"ProcessReleaseStrictInputProbe", 0, None),
                    Case::MissingSidePacket => (c"ProcessReleaseReqSideProbe", 0, None),
                    Case::InitFailure => (c"ProcessReleaseProbe", 0, Some(c"{\"fail_init\":true}")),
                    Case::ProcessFailure => {
                        (c"ProcessReleaseProbe", 0, Some(c"{\"fail_process\":true}"))
                    }
                    Case::TakeEmitProcessFailure => (
                        c"ProcessReleaseProbe",
                        1,
                        Some(c"{\"take_and_emit\":true,\"fail_process\":true}"),
                    ),
                    Case::TakeEmitOutputContract => {
                        (c"ProcessReleaseProbe", 1, Some(c"{\"take_and_emit\":true}"))
                    }
                    _ => (c"ProcessReleaseProbe", 0, None),
                };

                let runner = unsafe { lmflow_kernel_runner_new(kernel.as_ptr(), 1, outputs) };
                assert!(!runner.is_null());
                if let Some(json) = options {
                    assert_eq!(
                        unsafe { lmflow_kernel_runner_set_options_json(runner, json.as_ptr()) },
                        code::OK
                    );
                }

                let mut bytes = [1u8, 2, 3, 4];
                let probe_ptr = Box::into_raw(Box::new(ReentryProbe {
                    runner,
                    calls: 0,
                    reentered: false,
                    query_status: code::INVALID_ARG,
                    stage_status: code::INVALID_ARG,
                    error_status: code::OK,
                }));

                let type_id = match case {
                    Case::UnregisteredForeignType => 42,
                    Case::ReservedForeignType => 8,
                    _ => crate::packet::type_id::I64,
                };
                let packet_ts = match case {
                    Case::PacketTimestamp => crate::timestamp::Timestamp::unstarted().0,
                    _ => 0,
                };
                let call_ts = match case {
                    Case::CallTimestamp => crate::timestamp::Timestamp::unset().0,
                    _ => 0,
                };

                let packet =
                    unsafe { make_packet(probe_ptr, &mut bytes, adopted, type_id, packet_ts) };
                assert_eq!(
                    unsafe { lmflow_kernel_runner_add_input(runner, 0, packet) },
                    code::OK
                );

                let status = match case {
                    Case::EndRun => unsafe {
                        lmflow_kernel_runner_end_run(runner, TERMINATION_NORMAL, std::ptr::null())
                    },
                    Case::Shutdown => unsafe { lmflow_kernel_runner_shutdown(runner) },
                    _ => unsafe { lmflow_kernel_runner_process(runner, call_ts) },
                };

                let (expected_status, expected_err, expected_query, expected_stage) = match case {
                    Case::CallTimestamp => (
                        code::INVALID_ARG,
                        Some("process timestamp"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::PacketTimestamp => (
                        code::INVALID_ARG,
                        Some("input port 0 timestamp"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::UnregisteredForeignType | Case::ReservedForeignType => (
                        code::INVALID_ARG,
                        Some("invalid type"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::InputContract => (
                        code::INVALID_ARG,
                        Some("type mismatch"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::MissingSidePacket => (
                        code::INVALID_ARG,
                        Some("missing required side packet"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::InitFailure => (
                        code::KERNEL,
                        Some("process release probe init failed"),
                        code::WOULD_BLOCK,
                        code::STATE,
                    ),
                    Case::Success => (code::OK, None, code::WOULD_BLOCK, code::OK),
                    Case::ProcessFailure | Case::TakeEmitProcessFailure => (
                        code::KERNEL,
                        Some("process release probe failed"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::TakeEmitOutputContract => (
                        code::KERNEL,
                        Some("output port"),
                        code::WOULD_BLOCK,
                        code::OK,
                    ),
                    Case::EndRun => (code::OK, None, code::WOULD_BLOCK, code::OK),
                    Case::Shutdown => (code::OK, None, code::WOULD_BLOCK, code::STATE),
                };

                assert_eq!(status, expected_status);
                if let Some(needle) = expected_err {
                    let error = unsafe { CStr::from_ptr(last_error::get()) }.to_string_lossy();
                    assert!(error.contains(needle), "expected '{needle}' in '{error}'");
                }

                let probe = unsafe { Box::from_raw(probe_ptr) };
                assert_eq!(probe.calls, 1);
                assert!(probe.reentered);
                assert_eq!(probe.query_status, expected_query);
                assert_eq!(probe.stage_status, expected_stage);
                assert_ne!(probe.error_status, code::OK);

                if expected_stage == code::OK {
                    // Verify the packet staged during callback reentry survived in pending_inputs.
                    assert_eq!(
                        unsafe {
                            lmflow_kernel_runner_add_input(runner, 0, lmflow_packet_from_i64(11, 0))
                        },
                        code::STATE
                    );
                }

                unsafe { lmflow_kernel_runner_free(runner) };
            }
        }
    }
}
