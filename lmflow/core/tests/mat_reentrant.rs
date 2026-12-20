//! Native C regressions for reentrant Mat mutable-buffer acquisition.

use lmflow as _;
use lmflow_c_abi_fixture as fixture;

#[test]
fn native_c_reentrant_mat_free_is_noop_until_mutable_operation_returns() {
    assert_eq!(unsafe { fixture::mat_cow_reentrant_free_noop_test() }, 0);
}

#[test]
fn native_c_mat_mutable_buffer_detaches_and_restores_ownership() {
    assert_eq!(unsafe { fixture::mat_cow_reentrant_test() }, 0);
}
