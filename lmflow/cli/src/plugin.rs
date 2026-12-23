//! Runtime discovery and loading for out-of-tree LMFlow kernel plugins.
//!
//! Plugins are loaded in deterministic order from:
//! 1. the executable-adjacent `kernels/` directory,
//! 2. directories listed in `LMFLOW_KERNEL_PATH`, and
//! 3. host-compatible plugins installed in `$LMFLOW_PLUGIN_HOME`.
//!
//! The current working directory is deliberately never searched.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use lmflow::ffi::{LMFlowKernelHooks, LMFlowKernelVTable};
use lmflow::runtime::last_error;
use lmflow::status::code;

pub const PLUGIN_ABI_VERSION: u32 = 3;

thread_local! {
    static PLUGIN_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static ACTIVE_STAGING: RefCell<Option<StagingRegistry>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct StagingRegistry {
    kernels: Vec<(String, LMFlowKernelVTable, *mut c_void, u32)>,
    types: Vec<(u64, String, usize, usize)>,
    hooks: Vec<(String, LMFlowKernelHooks)>,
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
    core_abi_version: unsafe extern "C" fn() -> u32,
    register_kernel_hooks: unsafe extern "C" fn(*const c_char, *const LMFlowKernelHooks) -> i32,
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

unsafe extern "C" fn register_kernel_hooks(
    name: *const c_char,
    hooks: *const LMFlowKernelHooks,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if name.is_null() || hooks.is_null() {
            set_plugin_error(c"kernel hooks registration received a null name or hooks".as_ptr());
            return code::INVALID_ARG;
        }
        let name = CStr::from_ptr(name).to_str();
        let Ok(name) = name else {
            set_plugin_error(c"kernel name for hooks is not valid UTF-8".as_ptr());
            return code::INVALID_ARG;
        };
        if name.is_empty() {
            set_plugin_error(c"kernel name for hooks must not be empty".as_ptr());
            return code::INVALID_ARG;
        }
        let min_size = std::mem::offset_of!(LMFlowKernelHooks, on_options_updated)
            + std::mem::size_of::<Option<lmflow::ffi::LMFlowOnOptionsUpdatedFn>>();
        // Read only struct_size first so a short/corrupt struct never reads out of bounds.
        let declared = std::ptr::addr_of!((*hooks).struct_size).read() as usize;
        if declared < min_size {
            set_plugin_error(c"LMFlowKernelHooks.struct_size is too small".as_ptr());
            return code::ABI;
        }
        let copy_len = declared.min(std::mem::size_of::<LMFlowKernelHooks>());
        let mut copied = LMFlowKernelHooks::default();
        std::ptr::copy_nonoverlapping(
            hooks as *const u8,
            &mut copied as *mut LMFlowKernelHooks as *mut u8,
            copy_len,
        );
        copied.struct_size = copy_len as u32;
        ACTIVE_STAGING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(staging) = slot.as_mut() else {
                set_plugin_error(c"kernel hooks registration called outside plugin load".as_ptr());
                return code::INVALID_ARG;
            };
            staging.hooks.push((name.to_string(), copied));
            code::OK
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            set_plugin_error(c"panic while staging kernel hooks registration".as_ptr());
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

    // 1 & 2: executable-adjacent kernels/ and LMFLOW_KERNEL_PATH (sorted per directory).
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
        let mut dir_plugins = Vec::new();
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
                dir_plugins.push(canonical);
            }
        }
        dir_plugins.sort();
        plugins.extend(dir_plugins);
    }

    // 3: locally installed plugins in $LMFLOW_PLUGIN_HOME/installed.json (never downloads).
    let mut store_plugins = Vec::new();
    for path in crate::plugin_store::installed_shared_plugin_paths()? {
        let canonical = fs::canonicalize(&path)
            .map_err(|error| format!("cannot resolve {}: {error}", path.display()))?;
        if seen.insert(canonical.clone()) {
            store_plugins.push(canonical);
        }
    }
    store_plugins.sort();
    plugins.extend(store_plugins);

    Ok(plugins)
}

#[cfg(windows)]
fn open_plugin_library(path: &Path) -> Result<Library, String> {
    use libloading::os::windows::{
        Library as WindowsLibrary, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };
    // Search only the plugin's own directory plus the normal application/user/system
    // directories. In particular, do not add the process CWD or raw PATH entries.
    let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    unsafe { WindowsLibrary::load_with_flags(path, flags) }
        .map(Into::into)
        .map_err(|error| format!("cannot load kernel plugin {}: {error}", path.display()))
}

#[cfg(not(windows))]
fn open_plugin_library(path: &Path) -> Result<Library, String> {
    unsafe { Library::new(path) }
        .map_err(|error| format!("cannot load kernel plugin {}: {error}", path.display()))
}

// Windows satisfies same-basename dependencies from the first loaded module before it
// consults the next plugin directory. Reject ambiguous private DLL layouts up front so
// two plugins cannot silently bind different versions of the same dependency.
#[cfg(any(windows, test))]
fn validate_private_dll_basenames(paths: &[PathBuf]) -> Result<(), String> {
    use std::collections::BTreeMap;

    let mut owners: BTreeMap<String, PathBuf> = BTreeMap::new();
    for plugin in paths {
        let Some(directory) = plugin.parent() else {
            continue;
        };
        let entries = fs::read_dir(directory).map_err(|error| {
            format!(
                "cannot read kernel plugin directory {}: {error}",
                directory.display()
            )
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                format!("cannot read entry in {}: {error}", directory.display())
            })?;
            let path = entry.path();
            if !path.is_file() || !is_plugin_file_for_os(&path, "windows") {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| format!("private DLL name is not valid UTF-8: {}", path.display()))?
                .to_ascii_lowercase();
            let canonical = fs::canonicalize(&path)
                .map_err(|error| format!("cannot resolve {}: {error}", path.display()))?;
            if let Some(previous) = owners.insert(name.clone(), canonical.clone()) {
                if previous != canonical {
                    return Err(format!(
                        "private DLL basename `{name}` is not process-unique: {} and {}",
                        previous.display(),
                        canonical.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

fn load_one(path: &Path) -> Result<bool, String> {
    let library = Arc::new(open_plugin_library(path)?);
    // dlopen runs constructors. Retain the DSO before resolving symbols or calling plugin code,
    // since constructors/ABI probes must not be able to leave registry pointers into an unloaded DSO.
    retain_plugin_library(Arc::clone(&library));

    let abi_version =
        match unsafe { library.get::<AbiVersionFn>(b"lmflow_kernel_plugin_abi_version\0") } {
            Ok(symbol) => *symbol,
            Err(error) => {
                // Windows plugin directories may also contain private dependency DLLs. They are
                // loaded and retained above, but only DLLs exporting the plugin ABI marker are
                // registration candidates. Other platforms keep strict missing-entrypoint errors.
                if cfg!(windows) {
                    return Ok(false);
                }
                return Err(format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_abi_version: {error}",
                    path.display()
                ));
            }
        };
    let version =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { abi_version() }))
            .map_err(|_| {
                format!(
                    "kernel plugin {} panicked while reporting its ABI version",
                    path.display()
                )
            })?;
    if version != PLUGIN_ABI_VERSION {
        return Err(format!(
            "kernel plugin {} has ABI version {version}, incompatible with required version {PLUGIN_ABI_VERSION}",
            path.display()
        ));
    }

    // Plugin ABI and core ABI are independent. Require the plugin to declare the core ABI it
    // was built against before resolving register, so an incompatible v5 plugin cannot enter its
    // registration callback (or any kernel callback) merely because plugin ABI 3 is unchanged.
    let core_abi_version = unsafe {
        *library
            .get::<AbiVersionFn>(b"lmflow_kernel_plugin_core_abi_version\0")
            .map_err(|error| {
                format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_core_abi_version: {error}",
                    path.display()
                )
            })?
    };
    let core_version = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        core_abi_version()
    }))
    .map_err(|_| {
        format!(
            "kernel plugin {} panicked while reporting its core ABI version",
            path.display()
        )
    })?;
    if core_version != lmflow::ffi::ABI_VERSION {
        return Err(format!(
            "kernel plugin {} requires core ABI version {core_version}, incompatible with host core ABI version {}",
            path.display(),
            lmflow::ffi::ABI_VERSION
        ));
    }
    if lmflow::ffi::lmflow_kernel_abi_version() != lmflow::ffi::ABI_VERSION {
        return Err(format!(
            "kernel plugin {} requested incompatible core ABI",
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

    last_error::take();
    PLUGIN_ERROR.with(|slot| *slot.borrow_mut() = None);
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let api = KernelPluginApi {
            struct_size: std::mem::size_of::<KernelPluginApi>() as u32,
            abi_version: PLUGIN_ABI_VERSION,
            register_kernel,
            register_type,
            set_error: set_plugin_error,
            core_abi_version: lmflow::ffi::lmflow_kernel_abi_version,
            register_kernel_hooks,
        };
        unsafe { register(&api) }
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

    Ok(true)
}

/// Probe a plugin shared library for dynamic-link readiness and Plugin ABI v3 / Core ABI v6
/// compatibility without invoking `lmflow_kernel_plugin_register`.
pub fn verify_plugin_binary(path: &Path) -> Result<(u32, u32), String> {
    let library = Arc::new(open_plugin_library(path)?);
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
    let plugin_abi =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { abi_version() }))
            .map_err(|_| {
                format!(
                    "kernel plugin {} panicked while reporting its ABI version",
                    path.display()
                )
            })?;
    if plugin_abi != PLUGIN_ABI_VERSION {
        return Err(format!(
            "kernel plugin {} has ABI version {plugin_abi}, incompatible with required version {PLUGIN_ABI_VERSION}",
            path.display()
        ));
    }

    let core_abi_version = unsafe {
        *library
            .get::<AbiVersionFn>(b"lmflow_kernel_plugin_core_abi_version\0")
            .map_err(|error| {
                format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_core_abi_version: {error}",
                    path.display()
                )
            })?
    };
    let core_abi = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        core_abi_version()
    }))
    .map_err(|_| {
        format!(
            "kernel plugin {} panicked while reporting its core ABI version",
            path.display()
        )
    })?;
    if core_abi != lmflow::ffi::ABI_VERSION {
        return Err(format!(
            "kernel plugin {} requires core ABI version {core_abi}, incompatible with host core ABI version {}",
            path.display(),
            lmflow::ffi::ABI_VERSION
        ));
    }

    unsafe {
        library
            .get::<RegisterFn>(b"lmflow_kernel_plugin_register\0")
            .map_err(|error| {
                format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_register: {error}",
                    path.display()
                )
            })?;
    }

    Ok((plugin_abi, core_abi))
}

/// Version negotiation completes before the plugin registration callback or any kernel
/// vtable callback is invoked. Every loaded DSO is retained for process lifetime.
pub fn load_kernel_plugins() -> Result<PluginLibraries, String> {
    let paths = discover_plugin_paths()?;
    #[cfg(windows)]
    validate_private_dll_basenames(&paths)?;
    let staging_guard = StagingGuard::begin()?;
    for path in paths {
        if !load_one(&path)? {
            continue;
        }
    }

    let staging = staging_guard.finish();
    // SAFETY: every staged vtable/factory came from a plugin DSO retained by PluginManager for
    // process lifetime, and the plugin ABI requires its callbacks and factory storage to stay valid.
    let staged = unsafe {
        lmflow::ffi::register_plugin_batch_with_hooks(staging.kernels, staging.types, staging.hooks)
    };
    staged.map_err(|error| format!("failed to publish plugin registration batch: {error}"))?;
    Ok(PluginLibraries)
}

#[cfg(test)]
mod tests {
    use super::is_plugin_file_for_os;
    use std::path::Path;

    #[test]
    fn rejects_ambiguous_private_dll_basenames() {
        use super::validate_private_dll_basenames;
        use std::fs;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = std::process::id() as u64 * 1_000_003 + NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("lmflow-private-dll-test-{nonce}"));
        let first = root.join("first");
        let second = root.join("second");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        fs::write(first.join("plugin_one.dll"), b"").unwrap();
        fs::write(second.join("plugin_two.dll"), b"").unwrap();
        fs::write(first.join("shared.dll"), b"first").unwrap();
        fs::write(second.join("shared.dll"), b"second").unwrap();

        let paths = vec![first.join("plugin_one.dll"), second.join("plugin_two.dll")];
        let error = validate_private_dll_basenames(&paths).unwrap_err();
        assert!(
            error.contains("shared.dll"),
            "unexpected diagnostic: {error}"
        );
        assert!(
            error.contains("not process-unique"),
            "unexpected diagnostic: {error}"
        );

        fs::remove_dir_all(root).unwrap();
    }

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
            initialize: None,
            begin_run: None,
            process: Some(process),
            end_run: None,
            shutdown: None,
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
    fn plugin_batch_is_atomic_and_rolls_back_duplicates() {
        use super::*;
        use lmflow::kernel::lookup;
        use lmflow::packet::type_descriptor;
        use std::ffi::CString;
        use std::ptr::null_mut;

        unsafe extern "C" fn process(
            _instance: *mut std::ffi::c_void,
            _ctx: *mut lmflow::ffi::LMFlowContext,
        ) -> i32 {
            0
        }

        let vtable = LMFlowKernelVTable {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: Some(process),
            end_run: None,
            shutdown: None,
            destroy: None,
        };
        let first = CString::new("__cli_atomic_first__").unwrap();
        let second = CString::new("__cli_atomic_second__").unwrap();
        let type_name = CString::new("lmflow.test.CliAtomicBatch").unwrap();
        let type_id = lmflow::packet::fnv1a_type_id(type_name.to_str().unwrap());

        let guard = StagingGuard::begin().unwrap();
        for name in [&first, &second] {
            assert_eq!(
                unsafe { register_kernel(name.as_ptr(), &vtable, null_mut(), 4) },
                code::OK
            );
        }
        assert_eq!(
            unsafe { register_type(type_id, type_name.as_ptr(), 8, 8) },
            code::OK
        );
        assert!(lookup(first.to_str().unwrap()).is_none());
        assert!(lookup(second.to_str().unwrap()).is_none());
        let staged = guard.finish();
        assert_eq!(staged.kernels.len(), 2);
        assert_eq!(staged.types.len(), 1);

        // SAFETY: the test vtable contains only a static callback and a null factory.
        unsafe { lmflow::ffi::register_plugin_batch(staged.kernels.clone(), staged.types.clone()) }
            .unwrap();
        assert!(lookup(first.to_str().unwrap()).is_some());
        assert!(lookup(second.to_str().unwrap()).is_some());
        assert!(type_descriptor(type_id).is_some());

        let rollback_new = CString::new("__cli_atomic_rollback_new__").unwrap();
        let rollback_type = CString::new("lmflow.test.CliRollbackBatch").unwrap();
        let rollback_type_id = lmflow::packet::fnv1a_type_id(rollback_type.to_str().unwrap());
        // SAFETY: both entries use the same static callback and a null factory.
        assert!(unsafe {
            lmflow::ffi::register_plugin_batch(
                vec![
                    (rollback_new.to_str().unwrap().into(), vtable, null_mut(), 4),
                    (first.to_str().unwrap().into(), vtable, null_mut(), 4),
                ],
                vec![(
                    rollback_type_id,
                    rollback_type.to_str().unwrap().into(),
                    8,
                    8,
                )],
            )
        }
        .is_err());
        assert!(
            lookup(first.to_str().unwrap()).is_some(),
            "existing registration must survive rollback"
        );
        assert!(lookup(rollback_new.to_str().unwrap()).is_none());
        assert!(type_descriptor(rollback_type_id).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn c_abi3_plugin_loads_and_failed_load_keeps_dso() {
        use super::*;
        use lmflow::kernel::lookup;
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
            let include = Path::new(env!("CARGO_MANIFEST_DIR")).join("../include");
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
            assert_eq!(output.parent(), Some(directory.as_path()));
            output
        }

        let prefix = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
static LMFlowStatus process(void *self, LMFlowContext *ctx) { (void)self; (void)ctx; return LMFLOW_OK; }
static LMFlowKernelVTable v6 = { NULL, NULL, NULL, NULL, process, NULL, NULL, NULL };
"#;
        let success_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }}
uint32_t lmflow_kernel_plugin_core_abi_version(void) {{ return LMFLOW_ABI_VERSION; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{
  if (api == NULL || api->struct_size < sizeof(*api) || api->abi_version != 3 ||
      api->core_abi_version == NULL || api->core_abi_version() != LMFLOW_ABI_VERSION) return LMFLOW_ERR_ABI;
  if (api->register_kernel("c-plugin-loaded-first", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  if (api->register_kernel("c-plugin-loaded-second", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_OK;
}}
"#
        );
        let loaded = compile_plugin("success", &success_source);
        let success_guard = StagingGuard::begin().unwrap();
        load_one(&loaded).unwrap();
        assert!(lookup("c-plugin-loaded-first").is_none());
        assert!(lookup("c-plugin-loaded-second").is_none());
        let staged = success_guard.finish();
        // SAFETY: the compiled plugin DSO is retained for process lifetime and its static
        // callbacks use a null factory.
        unsafe { lmflow::ffi::register_plugin_batch(staged.kernels, staged.types) }.unwrap();
        assert!(lookup("c-plugin-loaded-first").is_some());
        assert!(lookup("c-plugin-loaded-second").is_some());

        let failed_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }}
uint32_t lmflow_kernel_plugin_core_abi_version(void) {{ return LMFLOW_ABI_VERSION; }}
uint32_t retained_probe(void) {{ return 417u; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{
  if (api->register_kernel("c-plugin-failed-staged", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_ERR_KERNEL;
}}
"#
        );
        let failed = compile_plugin("failed", &failed_source);
        let failed_guard = StagingGuard::begin().unwrap();
        assert!(load_one(&failed).is_err());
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

        let old_source = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
uint32_t lmflow_kernel_plugin_abi_version(void) { return 2u; }
static int register_calls;
int retained_register_calls(void) { return register_calls; }
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  (void)api;
  ++register_calls;
  return LMFLOW_OK;
}
"#;
        let old = compile_plugin("old", old_source);
        let error = load_one(&old).unwrap_err();
        assert!(
            error.contains("incompatible with required version 3"),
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
            "plugin ABI mismatch must reject before the register callback"
        );
        drop(libraries);

        let legacy_core_source = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }
uint32_t lmflow_kernel_plugin_core_abi_version(void) { return 5u; }
static int register_calls;
int legacy_core_register_calls(void) { return register_calls; }
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  (void)api;
  ++register_calls;
  return LMFLOW_OK;
}
"#;
        let legacy_core = compile_plugin("legacy-core-v5", legacy_core_source);
        let error = load_one(&legacy_core).unwrap_err();
        assert!(
            error.contains("requires core ABI version 5")
                && error.contains("host core ABI version 6"),
            "{error}"
        );
        let libraries = PLUGIN_MANAGER.get().unwrap().lock().unwrap();
        let calls = libraries.libraries.iter().find_map(|library| unsafe {
            library
                .get::<unsafe extern "C" fn() -> i32>(b"legacy_core_register_calls\0")
                .ok()
        });
        assert_eq!(
            unsafe { (*calls.expect("rejected v5 DSO is retained"))() },
            0,
            "core ABI mismatch must reject before the register callback"
        );
        drop(libraries);

        let missing_core_source = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }
static int register_calls;
int missing_core_register_calls(void) { return register_calls; }
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  (void)api;
  ++register_calls;
  return LMFLOW_OK;
}
"#;
        let missing_core = compile_plugin("missing-core-abi", missing_core_source);
        let error = load_one(&missing_core).unwrap_err();
        assert!(
            error.contains("does not export lmflow_kernel_plugin_core_abi_version"),
            "{error}"
        );
        let libraries = PLUGIN_MANAGER.get().unwrap().lock().unwrap();
        let calls = libraries.libraries.iter().find_map(|library| unsafe {
            library
                .get::<unsafe extern "C" fn() -> i32>(b"missing_core_register_calls\0")
                .ok()
        });
        assert_eq!(
            unsafe { (*calls.expect("rejected legacy DSO is retained"))() },
            0,
            "a missing core ABI export must reject before the register callback"
        );
    }
}
