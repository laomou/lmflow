//! Native C ABI conformance fixture. It is test-only and is not linked into the
//! public `lmflow` static library.

use std::ffi::{c_char, c_int, c_uint, c_void};

unsafe extern "C" {
    pub fn lmflow_c_fixture_self_test() -> c_int;
    pub fn lmflow_c_fixture_packet_drop_external_reentrant_test() -> c_int;
    pub fn lmflow_c_fixture_packet_drop_adopted_reentrant_test() -> c_int;
    pub fn lmflow_c_fixture_register(name: *const c_char) -> c_int;
    pub fn lmflow_c_fixture_register_failure(name: *const c_char, fail_initialize: c_int) -> c_int;
    pub fn lmflow_c_fixture_failure_events(out: *mut i64, capacity: usize, count: *mut usize);
    pub fn lmflow_c_fixture_table_size() -> c_uint;
    pub fn lmflow_c_fixture_registration_size() -> c_uint;
    pub fn lmflow_c_fixture_api_size() -> c_uint;
    pub fn lmflow_kernel_abi_version() -> c_uint;
    pub fn lmflow_c_fixture_instance_counts(
        initialized: *mut c_int,
        shutdown: *mut c_int,
        destroyed: *mut c_int,
    ) -> c_int;
    pub fn lmflow_c_fixture_events(out: *mut i64, capacity: usize, count: *mut usize);
}

/// The archive is deliberately linked even in builds that only use the dynamic plugin fixture.
#[used]
static KEEP_NATIVE_SYMBOLS: unsafe extern "C" fn() -> c_int = lmflow_c_fixture_self_test;

pub unsafe fn register(name: &std::ffi::CStr) -> c_int {
    unsafe { lmflow_c_fixture_register(name.as_ptr()) }
}

pub unsafe fn register_failure(name: &std::ffi::CStr, fail_initialize: bool) -> c_int {
    unsafe { lmflow_c_fixture_register_failure(name.as_ptr(), fail_initialize as c_int) }
}

pub unsafe fn failure_events() -> Vec<i64> {
    let mut events = vec![0; 64];
    let mut count = 0;
    unsafe { lmflow_c_fixture_failure_events(events.as_mut_ptr(), events.len(), &mut count) };
    events.truncate(count);
    events
}

pub unsafe fn self_test() -> c_int {
    unsafe { lmflow_c_fixture_self_test() }
}

pub unsafe fn packet_drop_external_reentrant_test() -> c_int {
    unsafe { lmflow_c_fixture_packet_drop_external_reentrant_test() }
}

pub unsafe fn packet_drop_adopted_reentrant_test() -> c_int {
    unsafe { lmflow_c_fixture_packet_drop_adopted_reentrant_test() }
}

pub unsafe fn table_size() -> c_uint {
    unsafe { lmflow_c_fixture_table_size() }
}

pub unsafe fn registration_size() -> c_uint {
    unsafe { lmflow_c_fixture_registration_size() }
}

pub unsafe fn api_size() -> c_uint {
    unsafe { lmflow_c_fixture_api_size() }
}

pub unsafe fn abi_version() -> c_uint {
    unsafe { lmflow_kernel_abi_version() }
}

pub unsafe fn instance_counts() -> (c_int, c_int, c_int) {
    let (mut initialized, mut shutdown, mut destroyed) = (0, 0, 0);
    unsafe {
        lmflow_c_fixture_instance_counts(&mut initialized, &mut shutdown, &mut destroyed);
    }
    (initialized, shutdown, destroyed)
}

pub unsafe fn events() -> Vec<i64> {
    let mut events = vec![0; 64];
    let mut count = 0;
    unsafe { lmflow_c_fixture_events(events.as_mut_ptr(), events.len(), &mut count) };
    events.truncate(count);
    events
}

// Keep this import used on platforms whose linkers discard unreferenced externs.
const _: *mut c_void = std::ptr::null_mut();
