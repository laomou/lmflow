use std::ffi::{CStr, CString};

use lmflow::ffi::{
    lmflow_last_error, lmflow_packet_drop, lmflow_packet_has_metadata, lmflow_packet_metadata_str,
    own_packet,
};
use lmflow::packet::Packet;

#[test]
fn c_abi_metadata_str_returns_rust_metadata_string() {
    let mut packet = Packet::from_i64(7);
    packet.set_metadata("category", "person");
    let mut ffi_packet = own_packet(packet);
    let key = CString::new("category").unwrap();
    let mut out = std::ptr::null();

    assert!(unsafe { lmflow_packet_metadata_str(&ffi_packet, key.as_ptr(), &mut out) });
    assert!(!out.is_null());
    assert_eq!(unsafe { CStr::from_ptr(out) }.to_bytes(), b"person");

    unsafe { lmflow_packet_drop(&mut ffi_packet) };
}

#[test]
fn c_abi_metadata_str_rejects_embedded_nul_without_touching_out() {
    let mut packet = Packet::from_i64(7);
    packet.set_metadata("category", "before\0after");
    let mut ffi_packet = own_packet(packet);
    let key = CString::new("category").unwrap();
    let sentinel = c"unchanged".as_ptr();
    let mut out = sentinel;

    assert!(!unsafe { lmflow_packet_metadata_str(&ffi_packet, key.as_ptr(), &mut out) });
    assert_eq!(out, sentinel);
    let error = unsafe { CStr::from_ptr(lmflow_last_error()) }
        .to_string_lossy()
        .into_owned();
    assert!(error.contains("category"), "unexpected last error: {error}");
    assert!(
        error.contains("embedded NUL"),
        "unexpected last error: {error}"
    );
    assert!(unsafe { lmflow_packet_has_metadata(&ffi_packet, key.as_ptr()) });

    unsafe { lmflow_packet_drop(&mut ffi_packet) };
}
