//! Native C regressions for reentrant Mat mutable-buffer acquisition.

use lmflow as _;
use lmflow_c_abi_fixture as fixture;
use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

static FAIL_NEXT_ALLOCATION: AtomicBool = AtomicBool::new(false);

struct FailNextAllocator;

unsafe impl GlobalAlloc for FailNextAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if FAIL_NEXT_ALLOCATION.swap(false, Ordering::Relaxed) {
            return ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if FAIL_NEXT_ALLOCATION.swap(false, Ordering::Relaxed) {
            return ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, allocation: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if FAIL_NEXT_ALLOCATION.swap(false, Ordering::Relaxed) {
            return ptr::null_mut();
        }
        unsafe { System.realloc(allocation, layout, new_size) }
    }

    unsafe fn dealloc(&self, allocation: *mut u8, layout: Layout) {
        unsafe { System.dealloc(allocation, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: FailNextAllocator = FailNextAllocator;

extern "C" fn arm_allocation_failure() {
    FAIL_NEXT_ALLOCATION.store(true, Ordering::Relaxed);
}

#[test]
fn native_c_reentrant_mat_free_is_noop_until_mutable_operation_returns() {
    assert_eq!(unsafe { fixture::mat_cow_reentrant_free_noop_test() }, 0);
}

#[test]
fn native_c_mat_mutable_buffer_detaches_and_restores_ownership() {
    assert_eq!(unsafe { fixture::mat_cow_reentrant_test() }, 0);
    assert_eq!(
        unsafe { fixture::mat_cow_failure_test(Some(arm_allocation_failure)) },
        0
    );
}
