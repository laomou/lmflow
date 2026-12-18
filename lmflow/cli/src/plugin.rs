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
use lmflow::ffi::{LMFlowKernelV5Table, LMFlowKernelVTable};
use lmflow::runtime::last_error;
use lmflow::status::code;

const PLUGIN_ABI_VERSION: u32 = 2;
const PLUGIN_ABI_VERSION_V5: u32 = 3;

thread_local! {
    static PLUGIN_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static ACTIVE_STAGING: RefCell<Option<StagingRegistry>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct StagingRegistry {
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    kernels_v5: Vec<(String, LMFlowKernelV5Table, *mut c_void, u32)>,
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

/// Plugin ABI 3 adds an explicit core-v5 marker and v5 registration callback.
/// The v2 struct above remains unchanged.
#[repr(C)]
struct KernelPluginApiV3 {
    struct_size: u32,
    abi_version: u32,
    register_kernel:
        unsafe extern "C" fn(*const c_char, *const LMFlowKernelVTable, *mut c_void, u32) -> i32,
    register_type: unsafe extern "C" fn(u64, *const c_char, usize, usize) -> i32,
    set_error: unsafe extern "C" fn(*const c_char),
    register_kernel_v5:
        unsafe extern "C" fn(*const c_char, *const LMFlowKernelV5Table, *mut c_void, u32) -> i32,
    core_abi_v5: unsafe extern "C" fn() -> u32,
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

unsafe extern "C" fn register_kernel_v5(
    name: *const c_char,
    vtable: *const LMFlowKernelV5Table,
    factory: *mut c_void,
    language: u32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if name.is_null() || vtable.is_null() {
            set_plugin_error(c"v5 kernel registration received a null name or vtable".as_ptr());
            return code::INVALID_ARG;
        }
        let name = match CStr::from_ptr(name).to_str() {
            Ok(name) => name,
            Err(_) => {
                set_plugin_error(c"v5 kernel name is not valid UTF-8".as_ptr());
                return code::INVALID_ARG;
            }
        };
        let vtable = *vtable;
        ACTIVE_STAGING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(staging) = slot.as_mut() else {
                set_plugin_error(c"v5 kernel registration called outside plugin load".as_ptr());
                return code::INVALID_ARG;
            };
            staging
                .kernels_v5
                .push((name.to_string(), vtable, factory, language));
            code::OK
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            set_plugin_error(c"panic while staging v5 kernel registration".as_ptr());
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

fn load_one(path: &Path, minimum_plugin_abi: u32) -> Result<(), String> {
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
    let version =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { abi_version() }))
            .map_err(|_| {
                format!(
                    "kernel plugin {} panicked while reporting its ABI version",
                    path.display()
                )
            })?;
    if version < minimum_plugin_abi
        || (version != PLUGIN_ABI_VERSION && version != PLUGIN_ABI_VERSION_V5)
    {
        return Err(format!(
            "kernel plugin {} has ABI version {version}, incompatible with required minimum {minimum_plugin_abi} (supported: {PLUGIN_ABI_VERSION}, {PLUGIN_ABI_VERSION_V5})",
            path.display()
        ));
    }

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

    // Plugin ABI and core ABI are independent. The v3 API receives a host-owned marker
    // function; no plugin-supplied symbol or version can weaken this check.
    if version == PLUGIN_ABI_VERSION_V5
        && lmflow::ffi::lmflow_kernel_abi_version_v5() != lmflow::ffi::ABI_VERSION_V5
    {
        return Err(format!(
            "kernel plugin {} requested incompatible core v5 ABI",
            path.display()
        ));
    }

    last_error::take();
    PLUGIN_ERROR.with(|slot| *slot.borrow_mut() = None);
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if version == PLUGIN_ABI_VERSION_V5 {
            let api = KernelPluginApiV3 {
                struct_size: std::mem::size_of::<KernelPluginApiV3>() as u32,
                abi_version: PLUGIN_ABI_VERSION_V5,
                register_kernel,
                register_type,
                set_error: set_plugin_error,
                register_kernel_v5,
                core_abi_v5: lmflow::ffi::lmflow_kernel_abi_version_v5,
            };
            let register_v3: unsafe extern "C" fn(*const KernelPluginApiV3) -> i32 =
                unsafe { std::mem::transmute(register) };
            unsafe { register_v3(&api) }
        } else {
            let api = KernelPluginApi {
                struct_size: std::mem::size_of::<KernelPluginApi>() as u32,
                abi_version: PLUGIN_ABI_VERSION,
                register_kernel,
                register_type,
                set_error: set_plugin_error,
            };
            unsafe { register(&api) }
        }
    }))
    .map_err(|_| {
        format!(
            "kernel plugin {} panicked during registration",
            path.display()
        )
    })?;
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
    load_kernel_plugins_requiring(PLUGIN_ABI_VERSION)
}

/// Load only lifecycle-v5-capable plugins. Version negotiation completes before
/// the plugin registration callback or any kernel vtable callback is invoked.
pub fn load_kernel_plugins_v5() -> Result<PluginLibraries, String> {
    load_kernel_plugins_requiring(PLUGIN_ABI_VERSION_V5)
}

fn load_kernel_plugins_requiring(minimum_plugin_abi: u32) -> Result<PluginLibraries, String> {
    let paths = discover_plugin_paths()?;
    let staging_guard = StagingGuard::begin()?;
    for path in paths {
        load_one(&path, minimum_plugin_abi)?;
    }

    let staging = staging_guard.finish();
    lmflow::ffi::register_plugin_batch_mixed(staging.kernels, staging.kernels_v5, staging.types)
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

    #[test]
    fn mixed_v4_v5_batch_is_atomic_and_rolls_back_duplicates() {
        use super::*;
        use lmflow::kernel::{lookup, lookup_v5};
        use std::ffi::CString;
        use std::ptr::null_mut;

        unsafe extern "C" fn process(
            _instance: *mut std::ffi::c_void,
            _ctx: *mut lmflow::ffi::LMFlowContext,
        ) -> i32 {
            0
        }

        let v4 = LMFlowKernelVTable {
            create: None,
            get_contract: None,
            open: None,
            process: Some(process),
            close: None,
            destroy: None,
        };
        let v5 = LMFlowKernelV5Table {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: Some(process),
            end_run: None,
            shutdown: None,
            destroy: None,
        };
        let first = CString::new("__cli_mixed_v4__").unwrap();
        let second = CString::new("__cli_mixed_v5__").unwrap();
        let type_name = CString::new("lmflow.test.CliMixedBatch").unwrap();
        let type_id = lmflow::packet::fnv1a_type_id(type_name.to_str().unwrap());

        let guard = StagingGuard::begin().unwrap();
        assert_eq!(
            unsafe { register_kernel(first.as_ptr(), &v4, null_mut(), 4) },
            code::OK
        );
        assert_eq!(
            unsafe { register_kernel_v5(second.as_ptr(), &v5, null_mut(), 4) },
            code::OK
        );
        assert_eq!(
            unsafe { register_type(type_id, type_name.as_ptr(), 8, 8) },
            code::OK
        );
        assert!(lookup(first.to_str().unwrap()).is_none());
        assert!(lookup_v5(second.to_str().unwrap()).is_none());
        let staged = guard.finish();
        assert_eq!(staged.kernels.len(), 1);
        assert_eq!(staged.kernels_v5.len(), 1);
        assert_eq!(staged.types.len(), 1);

        lmflow::ffi::register_plugin_batch_mixed(
            staged.kernels.clone(),
            staged.kernels_v5.clone(),
            staged.types.clone(),
        )
        .unwrap();
        assert!(lookup(first.to_str().unwrap()).is_some());
        assert!(lookup_v5(second.to_str().unwrap()).is_some());

        let rollback_v4 = first.clone();
        let rollback_v5 = CString::new("__cli_rollback_v5__").unwrap();
        let rollback_type = CString::new("lmflow.test.CliRollbackBatch").unwrap();
        let rollback_type_id = lmflow::packet::fnv1a_type_id(rollback_type.to_str().unwrap());
        assert!(lmflow::ffi::register_plugin_batch_mixed(
            vec![(rollback_v4.to_str().unwrap().into(), v4, null_mut(), 4,)],
            vec![(rollback_v5.to_str().unwrap().into(), v5, null_mut(), 4,)],
            vec![(
                rollback_type_id,
                rollback_type.to_str().unwrap().into(),
                8,
                8
            )],
        )
        .is_err());
        assert!(
            lookup(rollback_v4.to_str().unwrap()).is_some(),
            "existing registration must survive rollback"
        );
        assert!(lookup_v5(rollback_v5.to_str().unwrap()).is_none());
        assert!(lmflow::packet::type_descriptor(rollback_type_id).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn c_v3_plugin_loads_both_families_and_failed_load_keeps_dso() {
        use super::*;
        use lmflow::kernel::{lookup, lookup_v5};
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        fn compile_plugin(name: &str, source: &str) -> PathBuf {
            let nonce =
                std::process::id() as u64 * 1_000_003 + NEXT.fetch_add(1, Ordering::Relaxed);
            let directory = std::env::temp_dir().join(format!("lmflow-plugin-test-{name}-{nonce}"));
            fs::create_dir_all(&directory).unwrap();
            let source_path = directory.join("plugin.c");
            let output = directory.join(if cfg!(target_os = "macos") {
                "plugin.dylib"
            } else {
                "plugin.so"
            });
            fs::write(&source_path, source).unwrap();
            let include = Path::new(env!("CARGO_MANIFEST_DIR")).join("../core/../include");
            let status = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
                .arg("-shared")
                .arg("-fPIC")
                .arg("-std=c11")
                .arg(source_path)
                .arg(format!("-I{}", include.display()))
                .arg("-o")
                .arg(&output)
                .status()
                .expect("system C compiler is required for plugin ABI tests");
            assert!(status.success(), "C plugin compilation failed");
            // The test owns this exact unique temp directory and only removes files it created.
            assert_eq!(output.parent(), Some(directory.as_path()));
            output
        }

        let prefix = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
static LMFlowStatus process(void *self, LMFlowContext *ctx) { (void)self; (void)ctx; return LMFLOW_OK; }
static LMFlowKernelVTable v4 = { NULL, NULL, NULL, process, NULL, NULL };
static LMFlowKernelV5Table v5 = { NULL, NULL, NULL, NULL, process, NULL, NULL, NULL };
"#;
        let success_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION_V5; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *legacy) {{
  const LMFlowKernelPluginApiV3 *api = (const LMFlowKernelPluginApiV3 *)legacy;
  if (api == NULL || api->struct_size < sizeof(*api) || api->core_abi_v5 == NULL ||
      api->core_abi_v5() != LMFLOW_KERNEL_ABI_VERSION_V5) return LMFLOW_ERR_ABI;
  if (api->register_kernel("c-plugin-loaded-v4", &v4, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  if (api->register_kernel_v5("c-plugin-loaded-v5", &v5, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_OK;
}}
"#
        );
        let loaded = compile_plugin("mixed", &success_source);
        let success_guard = StagingGuard::begin().unwrap();
        load_one(&loaded, PLUGIN_ABI_VERSION).unwrap();
        assert!(lookup("c-plugin-loaded-v4").is_none());
        assert!(lookup_v5("c-plugin-loaded-v5").is_none());
        let staged = success_guard.finish();
        lmflow::ffi::register_plugin_batch_mixed(staged.kernels, staged.kernels_v5, staged.types)
            .unwrap();
        assert!(lookup("c-plugin-loaded-v4").is_some());
        assert!(lookup_v5("c-plugin-loaded-v5").is_some());

        let failed_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION_V5; }}
uint32_t retained_probe(void) {{ return 417u; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *legacy) {{
  const LMFlowKernelPluginApiV3 *api = (const LMFlowKernelPluginApiV3 *)legacy;
  if (api->register_kernel("c-plugin-failed-staged", &v4, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_ERR_KERNEL;
}}
"#
        );
        // This function deliberately uses the v3 signature in its own plugin TU; the
        // host only ever calls it through the negotiated common-prefix ABI.
        let failed = compile_plugin("failed", &failed_source);
        let failed_guard = StagingGuard::begin().unwrap();
        assert!(load_one(&failed, PLUGIN_ABI_VERSION).is_err());
        drop(failed_guard);
        assert!(
            lookup("c-plugin-failed-staged").is_none(),
            "failed batch must be invisible"
        );
        let libraries = PLUGIN_MANAGER.get().unwrap().lock().unwrap();
        let library = libraries.libraries.iter().find_map(|library| unsafe {
            library
                .get::<unsafe extern "C" fn() -> u32>(b"retained_probe\0")
                .ok()
        });
        let probe = *library.expect("failed plugin DSO must remain retained");
        assert_eq!(unsafe { probe() }, 417);
        drop(libraries);

        let v4_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }}
static int register_calls;
int retained_register_calls(void) {{ return register_calls; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{
  ++register_calls;
  return api->register_kernel("c-plugin-v4-only", &v4, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}}
"#
        );
        let v4 = compile_plugin("v4-only", &v4_source);
        let error = load_one(&v4, PLUGIN_ABI_VERSION_V5).unwrap_err();
        assert!(
            error.contains("incompatible with required minimum"),
            "{error}"
        );
        let libraries = PLUGIN_MANAGER.get().unwrap().lock().unwrap();
        let calls = libraries.libraries.iter().find_map(|library| unsafe {
            library
                .get::<unsafe extern "C" fn() -> i32>(b"retained_register_calls\0")
                .ok()
        });
        assert_eq!(
            unsafe { (*calls.expect("rejected DSO is retained"))() },
            0,
            "v5-only loading must reject a v4 plugin before its register callback"
        );
    }
}
