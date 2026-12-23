//! Unified process-wide host for out-of-tree Plugin ABI v3 / Core ABI v6 shared libraries.
//!
//! All LMFlow hosts — Rust, C/C++ (via `lmflow_load_plugin*`), Python (`lmflow.load_plugin`),
//! and the `lmflow` CLI — share this single loader so ABI negotiation, transactional staging,
//! atomic registry publication, canonical-path idempotence, POSIX `RTLD_GLOBAL` core symbol
//! promotion, and process-lifetime DSO retention behave identically everywhere.
//!
//! Zero external crate dependencies: dynamic library operations bind directly to POSIX
//! `dlopen`/`dlsym`/`dlerror`/`dladdr` on Unix and `kernel32` `LoadLibrary*`/`GetProcAddress`
//! on Windows.

use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::ffi::{
    lmflow_abi_version, lmflow_kernel_abi_version, register_plugin_batch_with_hooks,
    LMFlowKernelHooks, LMFlowKernelVTable, LMFlowOnOptionsUpdatedFn, ABI_VERSION,
};
use crate::runtime::last_error;
use crate::status::{code, Error, Result};

/// Plugin ABI version supported by this host (matches `LMFLOW_KERNEL_PLUGIN_ABI_VERSION`).
pub const PLUGIN_ABI_VERSION: u32 = 3;

/// Validated ABI versions reported by a plugin binary via [`verify_plugin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginAbiInfo {
    pub plugin_abi: u32,
    pub core_abi: u32,
}

/// Host options controlling platform-specific plugin discovery/loading behavior.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadPluginOptions {
    /// Windows only: use standard `LoadLibraryW` search order instead of
    /// `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`.
    /// Useful for bundled plugins whose transitive dependencies live on `PATH` or in
    /// host-registered DLL directories. Ignored on Unix.
    pub use_default_dll_search: bool,
    /// Windows only: when scanning a plugin directory that may also contain private
    /// dependency DLLs, silently skip DLLs that do not export
    /// `lmflow_kernel_plugin_abi_version` (while still retaining the loaded handle).
    /// Explicit single-plugin loads should leave this `false`.
    pub skip_non_plugin_dlls_on_windows: bool,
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

fn is_staging_active() -> bool {
    ACTIVE_STAGING.with(|slot| slot.borrow().is_some())
}

struct StagingGuard;

impl StagingGuard {
    fn begin() -> Result<Self> {
        ACTIVE_STAGING.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_some() {
                return Err(Error::State(
                    "nested plugin registration batches are not supported".into(),
                ));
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

/// Process-lifetime handle to a loaded dynamic library.
///
/// The kernel registry stores raw function and factory pointers supplied by plugin DSOs.
/// Handles are retained immediately after `dlopen`/`LoadLibrary` succeeds and intentionally
/// never unloaded, because static constructors or ABI probes may have already registered
/// callbacks or retained pointers into the DSO.
#[derive(Clone, Copy)]
struct RetainedHandle(*mut c_void);

// SAFETY: OS dynamic library handles (dlopen handle / Windows HMODULE) are opaque
// process-global tokens that may be passed across threads and queried with dlsym/GetProcAddress.
unsafe impl Send for RetainedHandle {}
unsafe impl Sync for RetainedHandle {}

struct PluginHostState {
    handles: Vec<RetainedHandle>,
    loaded_canonical_paths: HashSet<PathBuf>,
    core_symbols_promoted: bool,
}

impl PluginHostState {
    fn new() -> Self {
        Self {
            handles: Vec::new(),
            loaded_canonical_paths: HashSet::new(),
            core_symbols_promoted: false,
        }
    }

    fn retain(&mut self, handle: RetainedHandle) {
        if !handle.0.is_null() {
            self.handles.push(handle);
        }
    }

    fn ensure_core_symbols_promoted(&mut self) {
        if self.core_symbols_promoted {
            return;
        }
        // Promote the already-mapped host core DSO to RTLD_GLOBAL on POSIX so plugins built
        // against lmflow::plugin (with unresolved lmflow_* symbols) resolve C ABI entry points
        // identically across CLI, Python, and C/C++ hosts.
        if let Some(handle) =
            os::promote_core_symbols(lmflow_abi_version as *const () as *const c_void)
        {
            self.retain(handle);
            self.core_symbols_promoted = true;
        }
    }
}

static PLUGIN_HOST: OnceLock<Mutex<PluginHostState>> = OnceLock::new();

fn plugin_host() -> &'static Mutex<PluginHostState> {
    PLUGIN_HOST.get_or_init(|| Mutex::new(PluginHostState::new()))
}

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
        let Ok(name) = CStr::from_ptr(name).to_str() else {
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
        let Ok(name) = CStr::from_ptr(name).to_str() else {
            set_plugin_error(c"kernel name for hooks is not valid UTF-8".as_ptr());
            return code::INVALID_ARG;
        };
        if name.is_empty() {
            set_plugin_error(c"kernel name for hooks must not be empty".as_ptr());
            return code::INVALID_ARG;
        }
        let min_size = std::mem::offset_of!(LMFlowKernelHooks, on_options_updated)
            + std::mem::size_of::<Option<LMFlowOnOptionsUpdatedFn>>();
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
        let Ok(name) = CStr::from_ptr(name).to_str() else {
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

/// Splits an Android Bionic APK zip-entry path (`<archive.apk>!/<entry>`).
#[cfg(any(target_os = "android", test))]
fn split_android_apk_entry(raw: &str) -> Option<(&str, &str)> {
    raw.split_once("!/")
}

fn validate_regular_file(path: &Path, kind: &str) -> Result<PathBuf> {
    let metadata = match fs::metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(Error::NotFound(format!(
                "{kind} does not exist: {}",
                path.display()
            )));
        }
        Err(error) => {
            return Err(Error::InvalidArg(format!(
                "cannot access {kind} {}: {error}",
                path.display()
            )));
        }
    };
    if !metadata.is_file() {
        return Err(Error::InvalidArg(format!(
            "{kind} path is not a regular file: {}",
            path.display()
        )));
    }
    fs::canonicalize(path).map_err(|error| {
        Error::InvalidArg(format!("cannot resolve {kind} {}: {error}", path.display()))
    })
}

fn validate_plugin_path(path: &Path) -> Result<PathBuf> {
    if path.as_os_str().is_empty() {
        return Err(Error::InvalidArg(
            "kernel plugin path must not be empty".into(),
        ));
    }
    // On Android (extractNativeLibs="false", the default for 16 KB page-aligned APKs),
    // Bionic dlopen() natively maps uncompressed libraries directly from APK archives via
    // "<path/to/base.apk>!/lib/<abi>/lib<name>.so". Validate and canonicalize the enclosing
    // archive file while preserving the zip entry suffix for dlopen and idempotent dedup.
    #[cfg(target_os = "android")]
    if let Some(raw) = path.to_str() {
        if let Some((archive, entry)) = split_android_apk_entry(raw) {
            if archive.is_empty() || entry.is_empty() || entry.starts_with('/') {
                return Err(Error::InvalidArg(format!(
                    "invalid Android APK plugin specifier: {}",
                    path.display()
                )));
            }
            let canonical_archive =
                validate_regular_file(Path::new(archive), "kernel plugin archive")?;
            return Ok(PathBuf::from(format!(
                "{}!/{entry}",
                canonical_archive.display()
            )));
        }
    }
    validate_regular_file(path, "kernel plugin")
}

struct ProbedPlugin {
    abi_info: PluginAbiInfo,
    register: RegisterFn,
}

enum ProbeOutcome {
    SkippedNonPlugin,
    Ready(ProbedPlugin),
}

fn probe_plugin_unlocked(
    state: &mut PluginHostState,
    path: &Path,
    options: LoadPluginOptions,
) -> Result<ProbeOutcome> {
    state.ensure_core_symbols_promoted();
    let handle = os::open_library(path, options.use_default_dll_search)?;
    // dlopen/LoadLibrary runs static constructors. Retain the DSO immediately before resolving
    // symbols or calling plugin code, so no constructor or probe can leave dangling pointers
    // into an unloaded library.
    state.retain(handle);

    let abi_sym = match os::resolve_symbol(handle, c"lmflow_kernel_plugin_abi_version") {
        Ok(ptr) => ptr,
        Err(error) => {
            if cfg!(windows) && options.skip_non_plugin_dlls_on_windows {
                return Ok(ProbeOutcome::SkippedNonPlugin);
            }
            return Err(Error::Abi(format!(
                "kernel plugin {} does not export lmflow_kernel_plugin_abi_version: {error}",
                path.display()
            )));
        }
    };
    // SAFETY: symbol resolved from a retained plugin DSO matching Plugin ABI v3 signature.
    let abi_version: AbiVersionFn = unsafe { std::mem::transmute(abi_sym) };
    let plugin_abi = catch_unwind(AssertUnwindSafe(|| unsafe { abi_version() })).map_err(|_| {
        Error::Panic(format!(
            "kernel plugin {} panicked while reporting its ABI version",
            path.display()
        ))
    })?;
    if plugin_abi != PLUGIN_ABI_VERSION {
        return Err(Error::Abi(format!(
            "kernel plugin {} has ABI version {plugin_abi}, incompatible with required version {PLUGIN_ABI_VERSION}",
            path.display()
        )));
    }

    // Plugin ABI and core ABI are independent. Require the plugin to declare the core ABI it
    // was built against before resolving register, so an incompatible v5 plugin cannot enter its
    // registration callback (or any kernel callback) merely because plugin ABI 3 is unchanged.
    let core_abi_sym = os::resolve_symbol(handle, c"lmflow_kernel_plugin_core_abi_version")
        .map_err(|error| {
            Error::Abi(format!(
                "kernel plugin {} does not export lmflow_kernel_plugin_core_abi_version: {error}",
                path.display()
            ))
        })?;
    // SAFETY: symbol resolved from a retained plugin DSO matching Plugin ABI v3 signature.
    let core_abi_version: AbiVersionFn = unsafe { std::mem::transmute(core_abi_sym) };
    let core_abi =
        catch_unwind(AssertUnwindSafe(|| unsafe { core_abi_version() })).map_err(|_| {
            Error::Panic(format!(
                "kernel plugin {} panicked while reporting its core ABI version",
                path.display()
            ))
        })?;
    if core_abi != ABI_VERSION {
        return Err(Error::Abi(format!(
            "kernel plugin {} requires core ABI version {core_abi}, incompatible with host core ABI version {ABI_VERSION}",
            path.display()
        )));
    }
    if lmflow_kernel_abi_version() != ABI_VERSION {
        return Err(Error::Abi(format!(
            "kernel plugin {} requested incompatible core ABI",
            path.display()
        )));
    }

    let register_sym =
        os::resolve_symbol(handle, c"lmflow_kernel_plugin_register").map_err(|error| {
            Error::Abi(format!(
                "kernel plugin {} does not export lmflow_kernel_plugin_register: {error}",
                path.display()
            ))
        })?;
    // SAFETY: symbol resolved from a retained plugin DSO matching Plugin ABI v3 signature.
    let register: RegisterFn = unsafe { std::mem::transmute(register_sym) };

    Ok(ProbeOutcome::Ready(ProbedPlugin {
        abi_info: PluginAbiInfo {
            plugin_abi,
            core_abi,
        },
        register,
    }))
}

fn invoke_plugin_register(path: &Path, register: RegisterFn) -> Result<()> {
    last_error::take();
    PLUGIN_ERROR.with(|slot| *slot.borrow_mut() = None);

    let api = KernelPluginApi {
        struct_size: std::mem::size_of::<KernelPluginApi>() as u32,
        abi_version: PLUGIN_ABI_VERSION,
        register_kernel,
        register_type,
        set_error: set_plugin_error,
        core_abi_version: lmflow_kernel_abi_version,
        register_kernel_hooks,
    };
    let status = catch_unwind(AssertUnwindSafe(|| unsafe { register(&api) })).map_err(|_| {
        Error::Panic(format!(
            "kernel plugin {} panicked during registration",
            path.display()
        ))
    })?;
    if status != code::OK {
        let detail = PLUGIN_ERROR
            .with(|slot| slot.borrow_mut().take())
            .filter(|message| !message.is_empty())
            .or_else(|| {
                let message = last_error::take();
                (!message.is_empty()).then_some(message)
            })
            .unwrap_or_else(|| "no diagnostic provided".to_string());
        let message = format!(
            "{} failed to register kernel plugin (status {status}): {detail}",
            path.display()
        );
        return Err(match status {
            code::ABI => Error::Abi(message),
            code::INVALID_ARG => Error::InvalidArg(message),
            code::NOT_FOUND => Error::NotFound(message),
            code::PANIC => Error::Panic(message),
            code::STATE => Error::State(message),
            code::UNSUPPORTED => Error::Unsupported(message),
            _ => Error::Kernel(message),
        });
    }
    Ok(())
}

/// Probe a plugin shared library for dynamic-link readiness and Plugin ABI v3 / Core ABI v6
/// compatibility without invoking `lmflow_kernel_plugin_register`.
///
/// The opened DSO handle is retained for process lifetime (since `dlopen`/`LoadLibrary` runs
/// static constructors), while the plugin is not registered and not marked as loaded.
pub fn verify_plugin(path: impl AsRef<Path>) -> Result<PluginAbiInfo> {
    if is_staging_active() {
        return Err(Error::State(
            "nested plugin verification is not supported during plugin registration".into(),
        ));
    }
    let canonical = validate_plugin_path(path.as_ref())?;
    let mut state = plugin_host()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match probe_plugin_unlocked(&mut state, &canonical, LoadPluginOptions::default())? {
        ProbeOutcome::Ready(probed) => Ok(probed.abi_info),
        ProbeOutcome::SkippedNonPlugin => unreachable!("verify_plugin never skips non-plugin DLLs"),
    }
}

/// Load a single Plugin ABI v3 / Core ABI v6 shared library atomically.
///
/// Reloading an already-loaded canonical file path (or a symlink resolving to it) is an
/// idempotent no-op. Any missing file, ABI mismatch, missing symbol, or registration conflict
/// leaves the global kernel and type registries unchanged while retaining any opened DSO handle.
pub fn load_plugin(path: impl AsRef<Path>) -> Result<()> {
    load_plugin_with_options(path, LoadPluginOptions::default())
}

/// Load a single Plugin ABI v3 / Core ABI v6 shared library with explicit platform options.
pub fn load_plugin_with_options(path: impl AsRef<Path>, options: LoadPluginOptions) -> Result<()> {
    if is_staging_active() {
        return Err(Error::State(
            "nested plugin loads are not supported during plugin registration".into(),
        ));
    }
    let canonical = validate_plugin_path(path.as_ref())?;
    let mut state = plugin_host()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.loaded_canonical_paths.contains(&canonical) {
        return Ok(());
    }

    let staging_guard = StagingGuard::begin()?;
    let probed = match probe_plugin_unlocked(&mut state, &canonical, options)? {
        ProbeOutcome::Ready(probed) => probed,
        ProbeOutcome::SkippedNonPlugin => return Ok(()),
    };
    invoke_plugin_register(&canonical, probed.register)?;

    let staging = staging_guard.finish();
    // SAFETY: the plugin DSO handle is already retained in PluginHostState for process lifetime,
    // and the plugin ABI requires its callbacks and factory storage to remain valid.
    unsafe { register_plugin_batch_with_hooks(staging.kernels, staging.types, staging.hooks) }
        .map_err(|error| {
            error.context(format!(
                "failed to register kernel plugin {}",
                canonical.display()
            ))
        })?;

    state.loaded_canonical_paths.insert(canonical);
    Ok(())
}

/// Load multiple Plugin ABI v3 / Core ABI v6 shared libraries in a single atomic transaction.
///
/// All newly discovered plugins stage their kernels, custom types, and optional hooks into one
/// batch that is either published together or rolled back completely on any failure. Canonical
/// paths already loaded earlier in this process (or duplicated within `paths`) are skipped.
pub fn load_plugin_batch<P: AsRef<Path>>(paths: &[P], options: LoadPluginOptions) -> Result<()> {
    if is_staging_active() {
        return Err(Error::State(
            "nested plugin batch loads are not supported during plugin registration".into(),
        ));
    }
    if paths.is_empty() {
        return Ok(());
    }

    let mut canonical_paths = Vec::with_capacity(paths.len());
    let mut batch_seen = HashSet::new();
    for path in paths {
        let canonical = validate_plugin_path(path.as_ref())?;
        if batch_seen.insert(canonical.clone()) {
            canonical_paths.push(canonical);
        }
    }

    let mut state = plugin_host()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let staging_guard = StagingGuard::begin()?;
    let mut newly_loaded = Vec::new();
    for canonical in canonical_paths {
        if state.loaded_canonical_paths.contains(&canonical) {
            continue;
        }
        let probed = match probe_plugin_unlocked(&mut state, &canonical, options)? {
            ProbeOutcome::Ready(probed) => probed,
            ProbeOutcome::SkippedNonPlugin => continue,
        };
        invoke_plugin_register(&canonical, probed.register)?;
        newly_loaded.push(canonical);
    }

    let staging = staging_guard.finish();
    if !staging.kernels.is_empty() || !staging.types.is_empty() || !staging.hooks.is_empty() {
        // SAFETY: every staged DSO handle is already retained in PluginHostState for process
        // lifetime, and the plugin ABI requires its callbacks and factory storage to remain valid.
        unsafe { register_plugin_batch_with_hooks(staging.kernels, staging.types, staging.hooks) }
            .map_err(|error| error.context("failed to publish plugin registration batch"))?;
    }

    for canonical in newly_loaded {
        state.loaded_canonical_paths.insert(canonical);
    }
    Ok(())
}

// ---------------------------------------------------------------- OS dynamic loader

#[cfg(unix)]
mod os {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use super::RetainedHandle;
    use crate::status::{Error, Result};

    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }

    #[cfg_attr(any(target_os = "linux", target_os = "android"), link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    // Platform-specific RTLD_* flags verified against Linux glibc/musl, Android 32/64-bit Bionic,
    // Apple Darwin (macOS/iOS), and BSD <dlfcn.h>.
    #[cfg(all(target_os = "android", target_pointer_width = "32"))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(all(target_os = "android", target_pointer_width = "32"))]
    const RTLD_NOW: c_int = 0x0;
    #[cfg(all(target_os = "android", target_pointer_width = "32"))]
    const RTLD_GLOBAL: c_int = 0x2;
    #[cfg(all(target_os = "android", target_pointer_width = "32"))]
    const RTLD_NOLOAD: Option<c_int> = Some(0x4);

    #[cfg(all(target_os = "android", target_pointer_width = "64"))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(all(target_os = "android", target_pointer_width = "64"))]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(all(target_os = "android", target_pointer_width = "64"))]
    const RTLD_NOLOAD: Option<c_int> = Some(0x4);
    #[cfg(all(target_os = "android", target_pointer_width = "64"))]
    const RTLD_GLOBAL: c_int = 0x100;

    #[cfg(target_vendor = "apple")]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(target_vendor = "apple")]
    const RTLD_LOCAL: c_int = 0x4;
    #[cfg(target_vendor = "apple")]
    const RTLD_GLOBAL: c_int = 0x8;
    #[cfg(target_vendor = "apple")]
    const RTLD_NOLOAD: Option<c_int> = Some(0x10);

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const RTLD_GLOBAL: c_int = 0x4;
    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const RTLD_NOLOAD: Option<c_int> = Some(0x8);

    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "mips", target_arch = "mips64"))
    ))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "mips", target_arch = "mips64"))
    ))]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "mips", target_arch = "mips64"))
    ))]
    const RTLD_NOLOAD: Option<c_int> = Some(0x4);
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "mips", target_arch = "mips64"))
    ))]
    const RTLD_GLOBAL: c_int = 0x100;

    #[cfg(any(target_os = "freebsd", target_os = "dragonfly"))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(any(target_os = "freebsd", target_os = "dragonfly"))]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(any(target_os = "freebsd", target_os = "dragonfly"))]
    const RTLD_GLOBAL: c_int = 0x100;
    #[cfg(any(target_os = "freebsd", target_os = "dragonfly"))]
    const RTLD_NOLOAD: Option<c_int> = Some(0x2000);

    #[cfg(target_os = "netbsd")]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(target_os = "netbsd")]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(target_os = "netbsd")]
    const RTLD_GLOBAL: c_int = 0x100;
    #[cfg(target_os = "netbsd")]
    const RTLD_NOLOAD: Option<c_int> = Some(0x4);

    #[cfg(not(any(
        target_os = "android",
        target_vendor = "apple",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
    )))]
    const RTLD_LOCAL: c_int = 0x0;
    #[cfg(not(any(
        target_os = "android",
        target_vendor = "apple",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
    )))]
    const RTLD_NOW: c_int = 0x2;
    #[cfg(not(any(
        target_os = "android",
        target_vendor = "apple",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
    )))]
    const RTLD_GLOBAL: c_int = 0x100;
    #[cfg(not(any(
        target_os = "android",
        target_vendor = "apple",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
    )))]
    const RTLD_NOLOAD: Option<c_int> = None;

    unsafe fn take_dlerror() -> Option<String> {
        let err = dlerror();
        if err.is_null() {
            None
        } else {
            Some(CStr::from_ptr(err).to_string_lossy().into_owned())
        }
    }

    pub(super) fn promote_core_symbols(anchor: *const c_void) -> Option<RetainedHandle> {
        let noload = RTLD_NOLOAD?;
        // SAFETY: dladdr inspects an existing static function address in this image;
        // dlopen with RTLD_NOLOAD promotes the already-mapped object without loading a new one.
        unsafe {
            let mut info = DlInfo {
                dli_fname: std::ptr::null(),
                dli_fbase: std::ptr::null_mut(),
                dli_sname: std::ptr::null(),
                dli_saddr: std::ptr::null_mut(),
            };
            if dladdr(anchor, &mut info) != 0 && !info.dli_fname.is_null() && *info.dli_fname != 0 {
                let _ = take_dlerror();
                let handle = dlopen(info.dli_fname, RTLD_NOW | RTLD_GLOBAL | noload);
                if !handle.is_null() {
                    return Some(RetainedHandle(handle));
                }
                let _ = take_dlerror();
            }
        }
        None
    }

    pub(super) fn open_library(
        path: &Path,
        _use_default_dll_search: bool,
    ) -> Result<RetainedHandle> {
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            Error::InvalidArg(format!(
                "kernel plugin path contains interior NUL byte: {}",
                path.display()
            ))
        })?;
        // SAFETY: c_path is a valid NUL-terminated path; RTLD_NOW | RTLD_LOCAL isolates
        // plugin symbols from the process-global namespace.
        unsafe {
            let _ = take_dlerror();
            let handle = dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL);
            if handle.is_null() {
                let detail = take_dlerror().unwrap_or_else(|| "unknown dlopen error".to_string());
                return Err(Error::InvalidArg(format!(
                    "cannot load kernel plugin {}: {detail}",
                    path.display()
                )));
            }
            Ok(RetainedHandle(handle))
        }
    }

    pub(super) fn resolve_symbol(
        handle: RetainedHandle,
        symbol: &CStr,
    ) -> std::result::Result<*mut c_void, String> {
        // SAFETY: handle is a valid retained dlopen handle; symbol is NUL-terminated.
        unsafe {
            let _ = take_dlerror();
            let ptr = dlsym(handle.0, symbol.as_ptr());
            if let Some(detail) = take_dlerror() {
                return Err(detail);
            }
            if ptr.is_null() {
                return Err(format!(
                    "symbol {} resolved to null",
                    symbol.to_string_lossy()
                ));
            }
            Ok(ptr)
        }
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_void, CStr};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use super::RetainedHandle;
    use crate::status::{Error, Result};

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
        fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
    }

    struct ThreadErrorModeGuard {
        previous: u32,
        restored: bool,
    }

    impl ThreadErrorModeGuard {
        fn suppress_critical_errors() -> Self {
            let mut previous: u32 = 0;
            // SAFETY: SetThreadErrorMode writes the prior thread error mode into `previous`.
            let ok = unsafe { SetThreadErrorMode(SEM_FAILCRITICALERRORS, &mut previous) != 0 };
            Self {
                previous,
                restored: !ok,
            }
        }
    }

    impl Drop for ThreadErrorModeGuard {
        fn drop(&mut self) {
            if !self.restored {
                let mut ignored: u32 = 0;
                // SAFETY: restores the prior thread error mode captured on entry.
                unsafe {
                    let _ = SetThreadErrorMode(self.previous, &mut ignored);
                }
            }
        }
    }

    fn encode_windows_path(path: &Path) -> Result<Vec<u16>> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return Err(Error::InvalidArg(format!(
                "kernel plugin path contains interior NUL: {}",
                path.display()
            )));
        }
        // Rust's fs::canonicalize returns verbatim `\\?\C:\...` paths. Strip the prefix
        // for short drive paths so LoadLibraryW / LoadLibraryExW resolves sibling DLLs
        // consistently with standard Win32 path parsing.
        const VERBATIM_PREFIX: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
        const VERBATIM_UNC: [u16; 8] = [
            b'\\' as u16,
            b'\\' as u16,
            b'?' as u16,
            b'\\' as u16,
            b'U' as u16,
            b'N' as u16,
            b'C' as u16,
            b'\\' as u16,
        ];
        if wide.len() < 260
            && wide.starts_with(&VERBATIM_PREFIX)
            && !wide.starts_with(&VERBATIM_UNC)
        {
            wide.drain(..4);
        }
        wide.push(0);
        Ok(wide)
    }

    pub(super) fn promote_core_symbols(_anchor: *const c_void) -> Option<RetainedHandle> {
        None
    }

    pub(super) fn open_library(
        path: &Path,
        use_default_dll_search: bool,
    ) -> Result<RetainedHandle> {
        let wide = encode_windows_path(path)?;
        let _err_mode = ThreadErrorModeGuard::suppress_critical_errors();
        // SAFETY: wide is NUL-terminated UTF-16. By default we search only the plugin's own
        // directory plus standard directories (never CWD or raw PATH).
        let handle = unsafe {
            if use_default_dll_search {
                LoadLibraryW(wide.as_ptr())
            } else {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
            }
        };
        if handle.is_null() {
            let err_code = unsafe { GetLastError() };
            return Err(Error::InvalidArg(format!(
                "cannot load kernel plugin {} (Windows error {err_code})",
                path.display()
            )));
        }
        Ok(RetainedHandle(handle))
    }

    pub(super) fn resolve_symbol(
        handle: RetainedHandle,
        symbol: &CStr,
    ) -> std::result::Result<*mut c_void, String> {
        // SAFETY: handle is a valid retained HMODULE; symbol is NUL-terminated ASCII.
        let ptr = unsafe { GetProcAddress(handle.0, symbol.as_ptr()) };
        if ptr.is_null() {
            let err_code = unsafe { GetLastError() };
            return Err(format!("Windows error {err_code}"));
        }
        Ok(ptr)
    }
}

#[cfg(not(any(unix, windows)))]
mod os {
    use std::ffi::{c_void, CStr};
    use std::path::Path;

    use super::RetainedHandle;
    use crate::status::{Error, Result};

    pub(super) fn promote_core_symbols(_anchor: *const c_void) -> Option<RetainedHandle> {
        None
    }

    pub(super) fn open_library(
        _path: &Path,
        _use_default_dll_search: bool,
    ) -> Result<RetainedHandle> {
        Err(Error::Unsupported(
            "dynamic plugin loading is not supported on this platform".into(),
        ))
    }

    pub(super) fn resolve_symbol(
        _handle: RetainedHandle,
        _symbol: &CStr,
    ) -> std::result::Result<*mut c_void, String> {
        Err("dynamic plugin loading is not supported on this platform".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::lookup;
    use crate::packet::type_descriptor;
    use std::ffi::CString;
    use std::ptr::null_mut;

    unsafe extern "C" fn noop_process(
        _instance: *mut c_void,
        _ctx: *mut crate::ffi::LMFlowContext,
    ) -> i32 {
        code::OK
    }

    fn noop_vtable() -> LMFlowKernelVTable {
        LMFlowKernelVTable {
            create: None,
            get_contract: None,
            initialize: None,
            begin_run: None,
            process: Some(noop_process),
            end_run: None,
            shutdown: None,
            destroy: None,
        }
    }

    #[test]
    fn plugin_api_layout_matches_v3_contract() {
        let base_size = std::mem::offset_of!(KernelPluginApi, core_abi_version)
            + std::mem::size_of::<unsafe extern "C" fn() -> u32>();
        assert!(std::mem::size_of::<KernelPluginApi>() > base_size);
        assert_eq!(
            std::mem::offset_of!(KernelPluginApi, register_kernel_hooks),
            base_size
        );
    }

    #[test]
    fn staging_callbacks_isolate_registrations_and_reject_nested_batches() {
        let kernel_name = CString::new("__core_plugin_host_staged_kernel__").unwrap();
        let type_name = CString::new("lmflow.test.CorePluginHostStagedType").unwrap();
        let vtable = noop_vtable();

        let guard = StagingGuard::begin().unwrap();
        assert!(matches!(StagingGuard::begin(), Err(Error::State(_))));
        assert!(matches!(load_plugin(""), Err(Error::State(_))));
        assert!(matches!(verify_plugin(""), Err(Error::State(_))));

        assert_eq!(
            unsafe { register_kernel(kernel_name.as_ptr(), &vtable, null_mut(), 4) },
            code::OK
        );
        let type_id = crate::packet::fnv1a_type_id(type_name.to_str().unwrap());
        assert_eq!(
            unsafe { register_type(type_id, type_name.as_ptr(), 8, 8) },
            code::OK
        );

        assert!(lookup(kernel_name.to_str().unwrap()).is_none());
        assert!(type_descriptor(type_id).is_none());

        let staged = guard.finish();
        assert_eq!(staged.kernels.len(), 1);
        assert_eq!(staged.types.len(), 1);
        assert!(lookup(kernel_name.to_str().unwrap()).is_none());
    }

    #[test]
    fn register_kernel_hooks_validates_and_clamps_struct_size() {
        #[repr(C)]
        struct OversizedHooks {
            base: LMFlowKernelHooks,
            future_field: usize,
        }

        let name = CString::new("__core_plugin_host_hooks_test__").unwrap();
        let empty = CString::new("").unwrap();
        let guard = StagingGuard::begin().unwrap();

        assert_eq!(
            unsafe { register_kernel_hooks(std::ptr::null(), std::ptr::null()) },
            code::INVALID_ARG
        );
        let valid = LMFlowKernelHooks {
            struct_size: std::mem::size_of::<LMFlowKernelHooks>() as u32,
            on_options_updated: Some(noop_process),
        };
        assert_eq!(
            unsafe { register_kernel_hooks(empty.as_ptr(), &valid) },
            code::INVALID_ARG
        );

        // Short struct_size must be rejected via addr_of! without reading beyond struct_size.
        let short_size: u32 = 4;
        assert_eq!(
            unsafe {
                register_kernel_hooks(
                    name.as_ptr(),
                    (&short_size as *const u32).cast::<LMFlowKernelHooks>(),
                )
            },
            code::ABI
        );

        // Oversized future struct must be clamped to sizeof(LMFlowKernelHooks).
        let oversized = OversizedHooks {
            base: LMFlowKernelHooks {
                struct_size: std::mem::size_of::<OversizedHooks>() as u32,
                on_options_updated: Some(noop_process),
            },
            future_field: 0xDEAD_BEEF,
        };
        assert_eq!(
            unsafe {
                register_kernel_hooks(
                    name.as_ptr(),
                    (&oversized as *const OversizedHooks).cast::<LMFlowKernelHooks>(),
                )
            },
            code::OK
        );

        let staged = guard.finish();
        assert_eq!(staged.hooks.len(), 1);
        assert_eq!(
            staged.hooks[0].1.struct_size as usize,
            std::mem::size_of::<LMFlowKernelHooks>()
        );
        assert!(staged.hooks[0].1.on_options_updated.is_some());
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires host filesystem access")]
    fn rejects_empty_missing_and_directory_paths() {
        let err = load_plugin("").unwrap_err();
        assert!(
            matches!(err, Error::InvalidArg(ref m) if m.contains("must not be empty")),
            "unexpected error: {err:?}"
        );

        let dir = std::env::temp_dir();
        let err = load_plugin(&dir).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArg(ref m) if m.contains("not a regular file")),
            "unexpected error: {err:?}"
        );

        let missing = dir.join("lmflow_definitely_missing_plugin_dso_12345.so");
        let err = load_plugin(&missing).unwrap_err();
        assert!(
            matches!(err, Error::NotFound(ref m) if m.contains("does not exist")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn android_apk_entry_splitter_handles_zip_specifiers() {
        assert_eq!(
            split_android_apk_entry("/data/app/base.apk!/lib/arm64-v8a/libsmoke.so"),
            Some(("/data/app/base.apk", "lib/arm64-v8a/libsmoke.so"))
        );
        assert_eq!(split_android_apk_entry("/data/app/libsmoke.so"), None);
        assert_eq!(
            split_android_apk_entry("!/lib/arm64-v8a/libsmoke.so"),
            Some(("", "lib/arm64-v8a/libsmoke.so"))
        );
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(miri, ignore = "requires host C compiler and dynamic loader")]
    fn c_abi3_plugin_load_idempotence_verify_rollback_and_dso_retention() {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        fn compile_plugin(name: &str, source: &str) -> PathBuf {
            let nonce =
                std::process::id() as u64 * 1_000_003 + NEXT.fetch_add(1, Ordering::Relaxed);
            let directory =
                std::env::temp_dir().join(format!("lmflow-core-plugin-host-{name}-{nonce}"));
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
                .arg(&source_path)
                .arg(format!("-I{}", include.display()))
                .arg("-o")
                .arg(&output)
                .status()
                .expect("system C compiler is required for plugin ABI tests");
            assert!(status.success(), "C plugin compilation failed");
            output
        }

        let prefix = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
static LMFlowStatus process(void *self, LMFlowContext *ctx) { (void)self; (void)ctx; return LMFLOW_OK; }
static LMFlowStatus on_opts(void *self, LMFlowContext *ctx) { (void)self; (void)ctx; return LMFLOW_OK; }
static LMFlowKernelVTable v6 = { NULL, NULL, NULL, NULL, process, NULL, NULL, NULL };
static LMFlowKernelHooks hooks = { (uint32_t)sizeof(LMFlowKernelHooks), on_opts };
"#;

        // 1. Verify + load + idempotent reload (same path + symlink) + hooks attached.
        let success_source = format!(
            r#"{prefix}
static int register_calls = 0;
int core_host_success_register_calls(void) {{ return register_calls; }}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }}
uint32_t lmflow_kernel_plugin_core_abi_version(void) {{ return LMFLOW_ABI_VERSION; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{
  ++register_calls;
  if (api == NULL || api->struct_size < sizeof(*api) || api->abi_version != 3 ||
      api->core_abi_version == NULL || api->core_abi_version() != LMFLOW_ABI_VERSION ||
      api->register_kernel_hooks == NULL) return LMFLOW_ERR_ABI;
  if (api->register_kernel("core-host-loaded-first", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  if (api->register_kernel_hooks("core-host-loaded-first", &hooks) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  if (api->register_kernel("core-host-loaded-second", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  return LMFLOW_OK;
}}
"#
        );
        let loaded = compile_plugin("success", &success_source);
        let abi = verify_plugin(&loaded).unwrap();
        assert_eq!(
            abi,
            PluginAbiInfo {
                plugin_abi: PLUGIN_ABI_VERSION,
                core_abi: ABI_VERSION
            }
        );
        assert!(lookup("core-host-loaded-first").is_none());

        load_plugin(&loaded).unwrap();
        assert!(lookup("core-host-loaded-first").is_some());
        assert!(lookup("core-host-loaded-second").is_some());
        assert!(lookup("core-host-loaded-first")
            .unwrap()
            .hooks
            .on_options_updated
            .is_some());

        // Idempotent reload via direct path and symlink must not invoke register again.
        load_plugin(&loaded).unwrap();
        let symlink = loaded.parent().unwrap().join("alias_plugin.so");
        std::os::unix::fs::symlink(&loaded, &symlink).unwrap();
        load_plugin(&symlink).unwrap();
        {
            let state = plugin_host().lock().unwrap();
            let calls_sym = state
                .handles
                .iter()
                .find_map(|h| os::resolve_symbol(*h, c"core_host_success_register_calls").ok())
                .expect("loaded plugin DSO must be retained");
            let calls_fn: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(calls_sym) };
            assert_eq!(unsafe { calls_fn() }, 1);
        }

        // 2. Failed registration rolls back staged entries while retaining DSO.
        let failed_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }}
uint32_t lmflow_kernel_plugin_core_abi_version(void) {{ return LMFLOW_ABI_VERSION; }}
uint32_t core_host_retained_probe(void) {{ return 417u; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{
  if (api->register_kernel("core-host-failed-staged", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C) != LMFLOW_OK) return LMFLOW_ERR_INVALID_ARG;
  api->set_error("deliberate plugin failure");
  return LMFLOW_ERR_KERNEL;
}}
"#
        );
        let failed = compile_plugin("failed", &failed_source);
        let err = load_plugin(&failed).unwrap_err().to_string();
        assert!(err.contains("failed to register kernel plugin"), "{err}");
        assert!(err.contains("deliberate plugin failure"), "{err}");
        assert!(lookup("core-host-failed-staged").is_none());
        {
            let state = plugin_host().lock().unwrap();
            let probe_sym = state
                .handles
                .iter()
                .find_map(|h| os::resolve_symbol(*h, c"core_host_retained_probe").ok())
                .expect("failed plugin DSO must remain retained");
            let probe_fn: unsafe extern "C" fn() -> u32 = unsafe { std::mem::transmute(probe_sym) };
            assert_eq!(unsafe { probe_fn() }, 417);
        }

        // 3. Plugin ABI v2 rejected before register runs; DSO retained.
        let old_source = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
uint32_t lmflow_kernel_plugin_abi_version(void) { return 2u; }
static int register_calls;
int core_host_old_register_calls(void) { return register_calls; }
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  (void)api;
  ++register_calls;
  return LMFLOW_OK;
}
"#;
        let old = compile_plugin("old", old_source);
        let err = load_plugin(&old).unwrap_err().to_string();
        assert!(
            err.contains("incompatible with required version 3"),
            "{err}"
        );
        {
            let state = plugin_host().lock().unwrap();
            let calls_sym = state
                .handles
                .iter()
                .find_map(|h| os::resolve_symbol(*h, c"core_host_old_register_calls").ok())
                .expect("rejected DSO must remain retained");
            let calls_fn: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(calls_sym) };
            assert_eq!(unsafe { calls_fn() }, 0);
        }

        // 4. Core ABI v5 rejected before register runs; DSO retained.
        let legacy_core_source = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }
uint32_t lmflow_kernel_plugin_core_abi_version(void) { return 5u; }
static int register_calls;
int core_host_legacy_core_register_calls(void) { return register_calls; }
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  (void)api;
  ++register_calls;
  return LMFLOW_OK;
}
"#;
        let legacy_core = compile_plugin("legacy-core-v5", legacy_core_source);
        let err = load_plugin(&legacy_core).unwrap_err().to_string();
        assert!(
            err.contains("requires core ABI version 5") && err.contains("host core ABI version 6"),
            "{err}"
        );
        {
            let state = plugin_host().lock().unwrap();
            let calls_sym = state
                .handles
                .iter()
                .find_map(|h| os::resolve_symbol(*h, c"core_host_legacy_core_register_calls").ok())
                .expect("rejected v5 DSO must remain retained");
            let calls_fn: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(calls_sym) };
            assert_eq!(unsafe { calls_fn() }, 0);
        }

        // 5. Missing core ABI export rejected before register runs.
        let missing_core_source = r#"
#include "lmflow/flow.h"
#include "lmflow/plugin.h"
uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }
static int register_calls;
int core_host_missing_core_register_calls(void) { return register_calls; }
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  (void)api;
  ++register_calls;
  return LMFLOW_OK;
}
"#;
        let missing_core = compile_plugin("missing-core-abi", missing_core_source);
        let err = load_plugin(&missing_core).unwrap_err().to_string();
        assert!(
            err.contains("does not export lmflow_kernel_plugin_core_abi_version"),
            "{err}"
        );
        {
            let state = plugin_host().lock().unwrap();
            let calls_sym = state
                .handles
                .iter()
                .find_map(|h| os::resolve_symbol(*h, c"core_host_missing_core_register_calls").ok())
                .expect("rejected legacy DSO must remain retained");
            let calls_fn: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(calls_sym) };
            assert_eq!(unsafe { calls_fn() }, 0);
        }

        // 6. Multi-plugin batch is atomic: if plugin B fails, plugin A is NOT published,
        //    and plugin A can still load cleanly afterwards.
        let batch_a_source = format!(
            r#"{prefix}
uint32_t lmflow_kernel_plugin_abi_version(void) {{ return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }}
uint32_t lmflow_kernel_plugin_core_abi_version(void) {{ return LMFLOW_ABI_VERSION; }}
LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{
  return api->register_kernel("core-host-batch-a", &v6, NULL, LMFLOW_KERNEL_LANGUAGE_C);
}}
"#
        );
        let batch_a = compile_plugin("batch-a", &batch_a_source);
        let batch_err = load_plugin_batch(&[&batch_a, &failed], LoadPluginOptions::default())
            .unwrap_err()
            .to_string();
        assert!(
            batch_err.contains("deliberate plugin failure"),
            "{batch_err}"
        );
        assert!(
            lookup("core-host-batch-a").is_none(),
            "failed batch must not publish earlier plugin"
        );
        // Because batch rolled back, batch_a was not recorded as loaded and can now succeed.
        load_plugin_batch(&[&batch_a], LoadPluginOptions::default()).unwrap();
        assert!(lookup("core-host-batch-a").is_some());
    }
}
