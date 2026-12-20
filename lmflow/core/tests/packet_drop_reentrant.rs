//! Native C regressions for reentrant packet release callbacks.

use lmflow as _;
use lmflow_c_abi_fixture as fixture;

#[test]
fn native_c_external_packet_drop_clears_before_reentrant_callback() {
    assert_eq!(unsafe { fixture::packet_drop_external_reentrant_test() }, 0);
}

#[test]
fn native_c_adopted_packet_drop_clears_before_reentrant_release() {
    assert_eq!(unsafe { fixture::packet_drop_adopted_reentrant_test() }, 0);
}
