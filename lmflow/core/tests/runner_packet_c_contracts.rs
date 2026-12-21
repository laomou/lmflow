//! Native C ABI regressions for packet validation and KernelRunner contracts.

use lmflow as _;
use lmflow_c_abi_fixture as fixture;
use std::sync::Mutex;

// The fixture stores counters and callbacks in process-wide globals.
static FIXTURE_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn native_c_packet_read_accessors_reject_null_pointers() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::packet_accessor_null_test() }, 0);
}

#[test]
fn native_c_as_buffer_rejects_empty_and_non_buffer_packets() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::packet_as_buffer_failure_test() }, 0);
}

#[test]
fn native_c_mutable_bytes_rejects_null_outputs_before_cow() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::packet_mutable_bytes_null_test() }, 0);
}

#[test]
fn native_c_mutable_buffer_detaches_before_adopted_release() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(
        unsafe { fixture::packet_mutable_buffer_reentrant_test() },
        0
    );
}

#[test]
fn native_c_mutable_buffer_restoration_survives_nested_release_reentry() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(
        unsafe { fixture::packet_mutable_buffer_nested_reentrant_test() },
        0
    );
}

#[test]
fn native_c_clone_preserves_structurally_empty_packets() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::packet_clone_empty_test() }, 0);
}

#[test]
fn native_c_borrowed_input_requires_clone_before_ownership_transfer() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::borrowed_packet_clone_test() }, 0);
}

#[test]
fn native_c_replacing_side_packet_allows_runner_reentry() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::runner_side_packet_reentrant_test() }, 0);
}

#[test]
fn native_c_rejected_side_packet_allows_runner_reentry() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(
        unsafe { fixture::runner_rejected_side_packet_reentrant_test() },
        0
    );
}

#[test]
fn native_c_runner_side_packet_validates_type_ids_and_defers_drop() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(
        unsafe { fixture::runner_side_packet_type_validation_test() },
        0
    );
}

#[test]
fn native_c_shutdown_releases_pending_and_rejects_late_packets() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(
        unsafe { fixture::runner_pending_and_post_shutdown_test() },
        0
    );
}

#[test]
fn native_c_process_releases_inputs_after_runner_borrow() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::runner_process_input_reentrant_test() }, 0);
}

#[test]
fn native_c_process_validates_raw_timestamps_before_callback() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::runner_timestamp_test() }, 0);
}

#[test]
fn native_c_set_next_bound_rejects_sentinels_and_staged_data_regression() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::runner_bound_test() }, 0);
}

#[test]
fn native_c_type_descriptors_reject_impossible_layout_atomically() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::type_layout_validation_test() }, 0);
}

#[test]
fn native_c_shutdown_follows_initialize_attempt_exactly_once() {
    let _guard = FIXTURE_LOCK.lock().unwrap();
    assert_eq!(unsafe { fixture::runner_lifecycle_test() }, 0);
}
