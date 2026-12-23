//! C ABI: dynamic Plugin ABI v3 / Core ABI v6 host entry points.
//!
//! Backs `lmflow_load_plugin`, `lmflow_load_plugin_ex`, and `lmflow_verify_plugin` declared
//! in `include/lmflow/flow.h`. All error diagnostics are written to `lmflow_last_error`.
#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, CStr};
use std::path::Path;

use crate::plugin_host::{self, LoadPluginOptions};
use crate::status::{code, Error};

use super::*;

pub const LMFLOW_LOAD_PLUGIN_DEFAULT: u32 = 0;
pub const LMFLOW_LOAD_PLUGIN_USE_DEFAULT_SEARCH: u32 = 1;

unsafe fn plugin_path<'a>(path: *const c_char) -> Result<&'a Path, Error> {
    if path.is_null() {
        return Err(Error::InvalidArg(
            "kernel plugin path must not be empty".into(),
        ));
    }
    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let bytes = CStr::from_ptr(path).to_bytes();
        if bytes.is_empty() {
            return Err(Error::InvalidArg(
                "kernel plugin path must not be empty".into(),
            ));
        }
        Ok(Path::new(OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        let Ok(text) = CStr::from_ptr(path).to_str() else {
            return Err(Error::InvalidArg(
                "kernel plugin path is not valid UTF-8".into(),
            ));
        };
        if text.is_empty() {
            return Err(Error::InvalidArg(
                "kernel plugin path must not be empty".into(),
            ));
        }
        Ok(Path::new(text))
    }
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_load_plugin(path: *const c_char) -> i32 {
    lmflow_load_plugin_ex(path, LMFLOW_LOAD_PLUGIN_DEFAULT)
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_load_plugin_ex(path: *const c_char, flags: u32) -> i32 {
    guard(|| {
        if (flags & !LMFLOW_LOAD_PLUGIN_USE_DEFAULT_SEARCH) != 0 {
            return fail(Error::InvalidArg(format!(
                "unknown lmflow_load_plugin_ex flags: {flags:#x}"
            )));
        }
        let path = match plugin_path(path) {
            Ok(p) => p,
            Err(e) => return fail(e),
        };
        let options = LoadPluginOptions {
            use_default_dll_search: (flags & LMFLOW_LOAD_PLUGIN_USE_DEFAULT_SEARCH) != 0,
            skip_non_plugin_dlls_on_windows: false,
        };
        to_status(plugin_host::load_plugin_with_options(path, options))
    })
}

#[no_mangle]
pub unsafe extern "C" fn lmflow_verify_plugin(
    path: *const c_char,
    plugin_abi_out: *mut u32,
    core_abi_out: *mut u32,
) -> i32 {
    guard(|| {
        let path = match plugin_path(path) {
            Ok(p) => p,
            Err(e) => return fail(e),
        };
        match plugin_host::verify_plugin(path) {
            Ok(info) => {
                if !plugin_abi_out.is_null() {
                    *plugin_abi_out = info.plugin_abi;
                }
                if !core_abi_out.is_null() {
                    *core_abi_out = info.core_abi;
                }
                code::OK
            }
            Err(e) => fail(e),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::last_error;

    #[test]
    fn c_abi_plugin_entry_points_validate_null_empty_and_unknown_flags() {
        let rc = unsafe { lmflow_load_plugin(std::ptr::null()) };
        assert_eq!(rc, code::INVALID_ARG);
        assert!(last_error::take().contains("must not be empty"));

        let rc = unsafe { lmflow_load_plugin(c"".as_ptr()) };
        assert_eq!(rc, code::INVALID_ARG);
        assert!(last_error::take().contains("must not be empty"));

        let rc = unsafe { lmflow_load_plugin_ex(c"/nonexistent".as_ptr(), 0x8000) };
        assert_eq!(rc, code::INVALID_ARG);
        assert!(last_error::take().contains("unknown lmflow_load_plugin_ex flags"));

        let mut plugin_abi = 99u32;
        let mut core_abi = 99u32;
        let rc = unsafe { lmflow_verify_plugin(std::ptr::null(), &mut plugin_abi, &mut core_abi) };
        assert_eq!(rc, code::INVALID_ARG);
        assert_eq!(plugin_abi, 99);
        assert_eq!(core_abi, 99);
    }
}
