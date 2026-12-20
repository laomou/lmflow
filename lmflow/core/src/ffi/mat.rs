//! C ABI for Rust-native CPU matrices.

use std::sync::Arc;

use crate::mat::Mat;
use crate::packet::{Packet, PacketBody};
use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

use super::*;

/// The handle always owns a `Mat`, except while `lmflow_mat_make_mutable_buffer`
/// has temporarily detached it to run copy-on-write without a live Rust reference
/// into caller-visible storage. Host release callbacks can reenter any Mat API
/// during that window; they observe a busy handle instead of a dangling `Mat`.
struct MatSlot {
    value: Option<Mat>,
    mutable_access: bool,
}

impl MatSlot {
    fn new(value: Mat) -> Self {
        Self {
            value: Some(value),
            mutable_access: false,
        }
    }

    fn value(&self, api: &str) -> Result<&Mat> {
        if self.mutable_access || self.value.is_none() {
            return Err(Error::State(format!(
                "{api}: mat is busy with a mutable operation"
            )));
        }
        Ok(self.value.as_ref().expect("MatSlot value checked above"))
    }
}

/// Restores the detached `Mat` on success, error, or unwind. The slot itself is
/// never freed while this guard exists because reentrant `lmflow_mat_free`
/// treats `mutable_access` as a no-op.
struct MatMutationGuard {
    slot: *mut MatSlot,
    value: Option<Mat>,
}

impl Drop for MatMutationGuard {
    fn drop(&mut self) {
        // SAFETY: the handle was valid on entry and reentrant free cannot drop a
        // busy slot. No other Rust reference to the slot is alive in this scope.
        let slot = unsafe { &mut *self.slot };
        debug_assert!(slot.value.is_none());
        slot.value = self.value.take();
        slot.mutable_access = false;
    }
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_new(
    ndim: i32,
    shape: *const i64,
    dtype: i32,
) -> *mut LMFlowMat {
    guard_val(std::ptr::null_mut(), || {
        if !(2..=3).contains(&ndim) || shape.is_null() {
            last_error::set("lmflow_mat_new: ndim must be 2 or 3 and shape must be non-null");
            return std::ptr::null_mut();
        }
        let dims = std::slice::from_raw_parts(shape, ndim as usize);
        match Mat::zeros(dims, dtype) {
            Ok(mat) => Box::into_raw(Box::new(MatSlot::new(mat))) as *mut LMFlowMat,
            Err(error) => {
                last_error::set(&format!("lmflow_mat_new: {error}"));
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_from_packet(pkt: *mut LMFlowPacket) -> *mut LMFlowMat {
    guard_val(std::ptr::null_mut(), || {
        if pkt.is_null() {
            last_error::set("lmflow_mat_from_packet: pkt is null");
            return std::ptr::null_mut();
        }
        let source = &mut *pkt;
        if source.owner.is_null() {
            last_error::set(
                "lmflow_mat_from_packet: requires a caller-owned engine BUFFER packet (owner non-null)",
            );
            return std::ptr::null_mut();
        }

        // Clear *pkt before reclaiming the caller's Arc so an unexpected unwind cannot leave a
        // dangling owner pointer behind. Restore ownership on validation error; on success the Mat
        // keeps the clone and the caller's reference is released.
        let taken = std::mem::take(source);
        let arc = Arc::from_raw(taken.owner as *const PacketBody);
        let timestamp = Timestamp(taken.timestamp);
        let packet = Packet::from_arc(arc.clone(), timestamp);
        match Mat::from_packet_owned(packet) {
            Ok(mat) => {
                drop(arc);
                Box::into_raw(Box::new(MatSlot::new(mat))) as *mut LMFlowMat
            }
            Err(error) => {
                *source = own_packet(Packet::from_arc(arc, timestamp));
                last_error::set(&format!("lmflow_mat_from_packet: {error}"));
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_clone(mat: *const LMFlowMat) -> *mut LMFlowMat {
    guard_val(std::ptr::null_mut(), || {
        if mat.is_null() {
            last_error::set("lmflow_mat_clone: mat is null");
            return std::ptr::null_mut();
        }
        let slot = &*(mat as *const MatSlot);
        let value = match slot.value("lmflow_mat_clone") {
            Ok(value) => value,
            Err(error) => {
                last_error::set(&error.to_string());
                return std::ptr::null_mut();
            }
        };
        Box::into_raw(Box::new(MatSlot::new(value.clone()))) as *mut LMFlowMat
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_free(mat: *mut LMFlowMat) {
    guard_val((), || {
        if mat.is_null() {
            return;
        }
        let slot = &mut *(mat as *mut MatSlot);
        if slot.mutable_access {
            // A release callback may reenter free while CoW is detached. This
            // request is deliberately a no-op: the mutation guard still needs
            // the slot, and destroying it at guard exit would invalidate the
            // view returned to the caller. The caller must free again after the
            // mutable operation returns and the returned view is no longer used.
            return;
        }
        drop(Box::from_raw(mat as *mut MatSlot));
    });
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_as_buffer(
    mat: *const LMFlowMat,
    out: *mut LMFlowBuffer,
) -> i32 {
    guard(|| {
        if mat.is_null() {
            return fail(Error::InvalidArg(
                "lmflow_mat_as_buffer: mat is null".into(),
            ));
        }
        if out.is_null() {
            return fail(Error::InvalidArg(
                "lmflow_mat_as_buffer: out is null".into(),
            ));
        }
        let slot = &*(mat as *const MatSlot);
        let value = match slot.value("lmflow_mat_as_buffer") {
            Ok(value) => value,
            Err(error) => return fail(error),
        };
        match value.view() {
            Ok(view) => {
                fill_buffer_view(out, view.buffer_view());
                code::OK
            }
            Err(error) => fail(error),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_make_mutable_buffer(
    mat: *mut LMFlowMat,
    out: *mut LMFlowBuffer,
) -> i32 {
    guard(|| {
        if mat.is_null() {
            return fail(Error::InvalidArg(
                "lmflow_mat_make_mutable_buffer: mat is null".into(),
            ));
        }
        if out.is_null() {
            return fail(Error::InvalidArg(
                "lmflow_mat_make_mutable_buffer: out is null".into(),
            ));
        }

        let slot_ptr = mat as *mut MatSlot;
        // SAFETY: the caller owns a valid handle. The mutable slot borrow ends
        // before `view_mut` can invoke a host release callback.
        let slot = unsafe { &mut *slot_ptr };
        if slot.mutable_access {
            return fail(Error::State(
                "lmflow_mat_make_mutable_buffer: mat is busy with a mutable operation".into(),
            ));
        }
        let value = match slot.value.take() {
            Some(value) => value,
            None => {
                return fail(Error::State(
                    "lmflow_mat_make_mutable_buffer: mat is busy with a mutable operation".into(),
                ));
            }
        };
        slot.mutable_access = true;

        let mut mutation = MatMutationGuard {
            slot: slot_ptr,
            value: Some(value),
        };
        let value = mutation.value.as_mut().expect("detached Mat is present");
        match value.view_mut() {
            Ok(view) => {
                fill_buffer_view(out, view.buffer_view());
                code::OK
            }
            Err(error) => fail(error),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_mat_to_packet(mat: *mut LMFlowMat) -> LMFlowPacket {
    guard_val(LMFlowPacket::default(), || {
        if mat.is_null() {
            last_error::set("lmflow_mat_to_packet: mat is null");
            return LMFlowPacket::default();
        }
        let slot = &mut *(mat as *mut MatSlot);
        if slot.mutable_access || slot.value.is_none() {
            last_error::set("lmflow_mat_to_packet: mat is busy with a mutable operation");
            return LMFlowPacket::default();
        }
        let slot = Box::from_raw(mat as *mut MatSlot);
        let value = slot.value.expect("MatSlot value checked above");
        own_packet(value.into_packet())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{c_void, CStr};

    unsafe extern "C" fn count_release(user_data: *mut c_void) {
        unsafe { *(user_data as *mut usize) += 1 };
    }

    #[test]
    fn mutable_buffer_allocation_failure_restores_adopted_mat() {
        let mut bytes = [0u8; 12];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = index as u8 + 1;
        }
        let source = LMFlowBuffer {
            data: bytes.as_mut_ptr().cast(),
            shape: [2, 3, 2, 0, 0, 0, 0, 0],
            strides: [6, 2, 1, 0, 0, 0, 0, 0],
            ndim: 3,
            dtype: 0,
            flags: BUF_FLAG_READONLY,
            device: DEVICE_CPU,
            reserved: [0; 2],
        };
        let mut releases = 0usize;
        let mut packet = unsafe {
            lmflow_packet_adopt_buffer(
                &source,
                123,
                Some(count_release),
                &mut releases as *mut usize as *mut c_void,
            )
        };
        assert!(!packet.owner.is_null());
        let mat = unsafe { lmflow_mat_from_packet(&mut packet) };
        assert!(!mat.is_null());

        let mut out = LMFlowBuffer::default();
        let _failure = crate::packet::fail_next_aligned_allocation_for_test(bytes.len());
        let status = unsafe { lmflow_mat_make_mutable_buffer(mat, &mut out) };
        assert_ne!(status, code::OK);
        assert_eq!(releases, 0);
        let error = unsafe { CStr::from_ptr(last_error::get()) }.to_string_lossy();
        assert!(error.contains("cannot allocate 12 buffer bytes"), "{error}");

        let mut view = LMFlowBuffer::default();
        assert_eq!(unsafe { lmflow_mat_as_buffer(mat, &mut view) }, code::OK);
        assert_eq!(view.data, bytes.as_ptr() as *mut c_void);
        assert_ne!(view.flags & BUF_FLAG_READONLY, 0);

        let clone = unsafe { lmflow_mat_clone(mat) };
        assert!(!clone.is_null());
        unsafe {
            lmflow_mat_free(clone);
            lmflow_mat_free(mat);
        }
        assert_eq!(releases, 1);
    }
}
