//! Runtime discovery and loading for out-of-tree LMFlow kernel plugins.
//!
//! Plugins are loaded only from the executable-adjacent kernels/ directory
//! and directories listed in LMFLOW_KERNEL_PATH. The current working
//! directory is deliberately never searched.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use lmflow::ffi::LMFlowKernelVTable;
use lmflow::runtime::last_error;
use lmflow::status::code;

const PLUGIN_ABI_VERSION: u32 = 2;

thread_local! {
    static PLUGIN_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static ACTIVE_STAGING: RefCell<Option<StagingRegistry>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct StagingRegistry {
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    types: Vec<(u64, String, usize, usize)>,
}

struct StagingGuard;

impl StagingGuard {
    fn begin() -> Result<Self, String> {
        ACTIVE_STAGING.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_some() {
                return Err("nested plugin registration batches are not supported".into());
            }
            *slot = Some(StagingRegistry::default());
            Ok(Self)
        })
    }

    fn finish(self) -> StagingRegistry {
        ACTIVE_STAGING.with(|slot| slot.borrow_mut().take().unwrap_or_default())
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        ACTIVE_STAGING.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

#[repr(C)]
struct KernelPluginApi {
    struct_size: u32,
    abi_version: u32,
    register_kernel:
        unsafe extern "C" fn(*const c_char, *const LMFlowKernelVTable, *mut c_void, u32) -> i32,
    register_type: unsafe extern "C" fn(u64, *const c_char, usize, usize) -> i32,
    set_error: unsafe extern "C" fn(*const c_char),
}

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type RegisterFn = unsafe extern "C" fn(*const KernelPluginApi) -> i32;

/// Process-wide owner of dynamically loaded plugins.
///
/// The registry stores raw function pointers supplied by plugin DSOs. A successfully opened
/// library is retained immediately because even its constructors or ABI probe may register
/// callbacks; later load/registration failures must not unload code already referenced elsewhere.
/// Keeping handles here also makes lifetime independent of the caller retaining the return value.
struct PluginManager {
    libraries: Vec<Arc<Library>>,
}

impl PluginManager {
    fn new() -> Self {
        Self {
            libraries: Vec::new(),
        }
    }

    fn retain(&mut self, library: Arc<Library>) {
        self.libraries.push(library);
    }
}

static PLUGIN_MANAGER: OnceLock<Mutex<PluginManager>> = OnceLock::new();

fn retain_plugin_library(library: Arc<Library>) {
    PLUGIN_MANAGER
        .get_or_init(|| Mutex::new(PluginManager::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .retain(library);
}

/// Marker returned after plugin discovery. The process-wide PluginManager owns the handles.
pub struct PluginLibraries;

unsafe extern "C" fn set_plugin_error(message: *const c_char) {
    if message.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let message = CStr::from_ptr(message).to_string_lossy().into_owned();
        PLUGIN_ERROR.with(|slot| *slot.borrow_mut() = Some(message));
    }));
}

unsafe extern "C" fn register_kernel(
    name: *const c_char,
    vtable: *const LMFlowKernelVTable,
    factory: *mut c_void,
    language: u32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if name.is_null() || vtable.is_null() {
            set_plugin_error(c"kernel registration received a null name or vtable".as_ptr());
            return code::INVALID_ARG;
        }
        let name = CStr::from_ptr(name).to_str();
        let Ok(name) = name else {
            set_plugin_error(c"kernel name is not valid UTF-8".as_ptr());
            return code::INVALID_ARG;
        };
        let vtable = *vtable;
        ACTIVE_STAGING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(staging) = slot.as_mut() else {
                set_plugin_error(c"kernel registration called outside plugin load".as_ptr());
                return code::INVALID_ARG;
            };
            staging
                .kernels
                .push((name.to_string(), vtable, factory, language));
            code::OK
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            set_plugin_error(c"panic while staging kernel registration".as_ptr());
            code::PANIC
        }
    }
}

unsafe extern "C" fn register_type(
    type_id: u64,
    name: *const c_char,
    size: usize,
    align: usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if name.is_null() {
            set_plugin_error(c"type registration received a null name".as_ptr());
            return code::INVALID_ARG;
        }
        let name = CStr::from_ptr(name).to_str();
        let Ok(name) = name else {
            set_plugin_error(c"type name is not valid UTF-8".as_ptr());
            return code::INVALID_ARG;
        };
        ACTIVE_STAGING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(staging) = slot.as_mut() else {
                set_plugin_error(c"type registration called outside plugin load".as_ptr());
                return code::INVALID_ARG;
            };
            staging.types.push((type_id, name.to_string(), size, align));
            code::OK
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            set_plugin_error(c"panic while staging type registration".as_ptr());
            code::PANIC
        }
    }
}

fn is_plugin_file_for_os(path: &Path, os: &str) -> bool {
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if os == "windows" {
        file_name.to_ascii_lowercase().ends_with(".dll")
    } else if os == "macos" {
        file_name.to_ascii_lowercase().ends_with(".dylib")
    } else {
        file_name.ends_with(".so") || file_name.contains(".so.")
    }
}

fn is_plugin_file(path: &Path) -> bool {
    is_plugin_file_for_os(path, std::env::consts::OS)
}

fn plugin_directories() -> Vec<PathBuf> {
    let mut directories = Vec::new();
    if let Ok(executable) = std::env::current_exe() {
        if let Some(parent) = executable.parent() {
            directories.push(parent.join("kernels"));
        }
    }
    if let Some(value) = std::env::var_os("LMFLOW_KERNEL_PATH") {
        // Empty PATH components otherwise resolve to the current directory.
        directories
            .extend(std::env::split_paths(&value).filter(|path| !path.as_os_str().is_empty()));
    }
    directories
}

fn discover_plugin_paths() -> Result<Vec<PathBuf>, String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut plugins = Vec::new();

    for directory in plugin_directories() {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(format!(
                    "cannot read kernel plugin directory {}: {error}",
                    directory.display()
                ))
            }
        };
        for entry in entries {
            let entry = entry.map_err(|error| {
                format!("cannot read entry in {}: {error}", directory.display())
            })?;
            let path = entry.path();
            if !path.is_file() || !is_plugin_file(&path) {
                continue;
            }
            let canonical = fs::canonicalize(&path)
                .map_err(|error| format!("cannot resolve {}: {error}", path.display()))?;
            if seen.insert(canonical.clone()) {
                plugins.push(canonical);
            }
        }
    }

    plugins.sort();
    Ok(plugins)
}

fn load_one(path: &Path) -> Result<(), String> {
    let library = Arc::new(
        unsafe { Library::new(path) }
            .map_err(|error| format!("cannot load kernel plugin {}: {error}", path.display()))?,
    );
    // dlopen runs constructors. Retain the DSO before resolving symbols or calling plugin code,
    // since constructors/ABI probes must not be able to leave registry pointers into an unloaded DSO.
    retain_plugin_library(Arc::clone(&library));

    let abi_version = unsafe {
        *library
            .get::<AbiVersionFn>(b"lmflow_kernel_plugin_abi_version\0")
            .map_err(|error| {
                format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_abi_version: {error}",
                    path.display()
                )
            })?
    };
    let register = unsafe {
        *library
            .get::<RegisterFn>(b"lmflow_kernel_plugin_register\0")
            .map_err(|error| {
                format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_register: {error}",
                    path.display()
                )
            })?
    };

    let version = unsafe { abi_version() };
    if version != PLUGIN_ABI_VERSION {
        return Err(format!(
            "kernel plugin {} has ABI version {version}, expected {PLUGIN_ABI_VERSION}",
            path.display()
        ));
    }

    last_error::take();
    PLUGIN_ERROR.with(|slot| *slot.borrow_mut() = None);
    let api = KernelPluginApi {
        struct_size: std::mem::size_of::<KernelPluginApi>() as u32,
        abi_version: PLUGIN_ABI_VERSION,
        register_kernel,
        register_type,
        set_error: set_plugin_error,
    };
    let status = unsafe { register(&api) };
    if status != code::OK {
        let detail = PLUGIN_ERROR.with(|slot| slot.borrow_mut().take());
        let detail = detail.or_else(|| {
            let message = last_error::take();
            (!message.is_empty()).then_some(message)
        });
        let detail = detail.unwrap_or_else(|| "no diagnostic provided".to_string());
        return Err(format!(
            "kernel plugin {} failed to register (status {status}): {detail}",
            path.display()
        ));
    }

    Ok(())
}

pub fn load_kernel_plugins() -> Result<PluginLibraries, String> {
    let paths = discover_plugin_paths()?;
    let staging_guard = StagingGuard::begin()?;
    for path in paths {
        load_one(&path)?;
    }

    let staging = staging_guard.finish();
    lmflow::ffi::register_plugin_batch(staging.kernels, staging.types)
        .map_err(|error| format!("failed to publish plugin registration batch: {error}"))?;
    Ok(PluginLibraries)
}

#[cfg(test)]
mod tests {
    use super::is_plugin_file_for_os;
    use std::path::Path;

    #[test]
    fn recognizes_platform_plugin_suffixes() {
        assert!(is_plugin_file_for_os(
            Path::new("liblmflow_audio.so"),
            "linux"
        ));
        assert!(is_plugin_file_for_os(
            Path::new("liblmflow_audio.so.1"),
            "linux"
        ));
        assert!(is_plugin_file_for_os(
            Path::new("liblmflow_audio.dylib"),
            "macos"
        ));
        assert!(is_plugin_file_for_os(
            Path::new("lmflow_audio.DLL"),
            "windows"
        ));
        assert!(!is_plugin_file_for_os(Path::new("lmflow_audio.a"), "linux"));
        assert!(!is_plugin_file_for_os(Path::new("README.md"), "linux"));
    }

    #[test]
    fn plugin_callbacks_stage_registrations_without_mutating_global_registry() {
        use super::{register_kernel, register_type, StagingGuard};
        use lmflow::kernel::lookup;
        use std::ffi::CString;

        unsafe extern "C" fn process(
            _instance: *mut std::ffi::c_void,
            _ctx: *mut lmflow::ffi::LMFlowContext,
        ) -> i32 {
            0
        }

        let kernel_name = CString::new("__cli_staged_kernel_callback_test__").unwrap();
        let type_name = CString::new("lmflow.test.CliStagedTypeCallback").unwrap();
        let vtable = super::LMFlowKernelVTable {
            create: None,
            get_contract: None,
            open: None,
            process: Some(process),
            close: None,
            destroy: None,
        };

        let guard = StagingGuard::begin().unwrap();
        assert_eq!(
            unsafe { register_kernel(kernel_name.as_ptr(), &vtable, std::ptr::null_mut(), 2) },
            lmflow::status::code::OK
        );
        let type_id = lmflow::packet::fnv1a_type_id(type_name.to_str().unwrap());
        assert_eq!(
            unsafe { register_type(type_id, type_name.as_ptr(), 8, 8) },
            lmflow::status::code::OK
        );

        assert!(lookup(kernel_name.to_str().unwrap()).is_none());
        let staged = guard.finish();
        assert_eq!(staged.kernels.len(), 1);
        assert_eq!(staged.types.len(), 1);
        assert!(lookup(kernel_name.to_str().unwrap()).is_none());
    }
}
