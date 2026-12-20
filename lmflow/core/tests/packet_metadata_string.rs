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

#[test]
fn c_abi_metadata_getters_reject_null_outputs() {
    use lmflow::ffi::{
        lmflow_packet_metadata_bool, lmflow_packet_metadata_f64, lmflow_packet_metadata_i64,
        lmflow_packet_metadata_str,
    };

    let mut packet = Packet::from_i64(7);
    packet.set_metadata("count", 11_i64);
    packet.set_metadata("score", 0.75_f64);
    packet.set_metadata("valid", true);
    packet.set_metadata("category", "person");
    let mut ffi_packet = own_packet(packet);
    let count = CString::new("count").unwrap();
    let score = CString::new("score").unwrap();
    let valid = CString::new("valid").unwrap();
    let category = CString::new("category").unwrap();

    macro_rules! check_null_output {
        ($expected:literal, $call:expr) => {{
            assert!(!$call);
            let error = unsafe { CStr::from_ptr(lmflow_last_error()) }
                .to_string_lossy()
                .into_owned();
            assert!(error.contains($expected), "unexpected last error: {error}");
            assert!(error.contains("null"), "unexpected last error: {error}");
        }};
    }
    check_null_output!("lmflow_packet_metadata_i64", unsafe {
        lmflow_packet_metadata_i64(&ffi_packet, count.as_ptr(), std::ptr::null_mut())
    });
    check_null_output!("lmflow_packet_metadata_f64", unsafe {
        lmflow_packet_metadata_f64(&ffi_packet, score.as_ptr(), std::ptr::null_mut())
    });
    check_null_output!("lmflow_packet_metadata_bool", unsafe {
        lmflow_packet_metadata_bool(&ffi_packet, valid.as_ptr(), std::ptr::null_mut())
    });
    check_null_output!("lmflow_packet_metadata_str", unsafe {
        lmflow_packet_metadata_str(&ffi_packet, category.as_ptr(), std::ptr::null_mut())
    });

    assert!(unsafe { lmflow_packet_has_metadata(&ffi_packet, count.as_ptr()) });
    assert!(unsafe { lmflow_packet_has_metadata(&ffi_packet, score.as_ptr()) });
    assert!(unsafe { lmflow_packet_has_metadata(&ffi_packet, valid.as_ptr()) });
    assert!(unsafe { lmflow_packet_has_metadata(&ffi_packet, category.as_ptr()) });
    unsafe { lmflow_packet_drop(&mut ffi_packet) };
}
