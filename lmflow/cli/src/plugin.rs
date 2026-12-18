//! Runtime discovery and loading for out-of-tree LMFlow kernel plugins.
//!
//! Plugins are loaded only from the executable-adjacent kernels/ directory
//! and directories listed in LMFLOW_KERNEL_PATH. The current working
//! directory is deliberately never searched.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use lmflow::ffi::LMFlowKernelVTable;
use lmflow::kernel::{KernelRegistrationGuard, RegistrationTransaction};
use lmflow::runtime::last_error;
use lmflow::status::code;

const PLUGIN_ABI_VERSION: u32 = 1;

thread_local! {
    static PLUGIN_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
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

/// Loaded plugin handles.
///
/// Dropping this value unregisters every kernel owned by this load from the
/// global registry before releasing the backing dynamic libraries. Live
/// `KernelInstance`s created before the drop retain a clone of the library
/// lifetime handle through `destroy`.
pub struct PluginLibraries {
    // Field drop order is declaration order:
    // 1. `_registration` drops first, unregistering all owned kernels from REGISTRY.
    // 2. `_libraries` drops second, unloading libraries only after registry entries
    //    and live instances have released their references.
    _registration: Option<KernelRegistrationGuard>,
    _libraries: Arc<dyn Any + Send + Sync>,
}

unsafe extern "C" fn set_plugin_error(message: *const c_char) {
    if message.is_null() {
        return;
    }
    let message = CStr::from_ptr(message).to_string_lossy().into_owned();
    PLUGIN_ERROR.with(|slot| *slot.borrow_mut() = Some(message));
}

unsafe extern "C" fn register_kernel(
    name: *const c_char,
    vtable: *const LMFlowKernelVTable,
    factory: *mut c_void,
    language: u32,
) -> i32 {
    if name.is_null() || vtable.is_null() {
        set_plugin_error(c"kernel registration received a null name or vtable".as_ptr());
        return code::INVALID_ARG;
    }
    lmflow::ffi::lmflow_register_kernel_with_language(name, vtable, factory, language)
}

unsafe extern "C" fn register_type(
    type_id: u64,
    name: *const c_char,
    size: usize,
    align: usize,
) -> i32 {
    if name.is_null() {
        set_plugin_error(c"type registration received a null name".as_ptr());
        return code::INVALID_ARG;
    }
    lmflow::ffi::lmflow_register_type_descriptor(type_id, name, size, align)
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

fn load_one(path: &Path, libraries: &mut Vec<Library>) -> Result<(), String> {
    let library = unsafe { Library::new(path) }
        .map_err(|error| format!("cannot load kernel plugin {}: {error}", path.display()))?;
    // Transfer ownership to the batch container immediately so that on any failure
    // the caller aborts the active registration transaction strictly before unloading
    // this or any earlier library.
    libraries.push(library);
    let library = libraries
        .last()
        .expect("library just pushed into vector must be present");

    let abi_version = unsafe {
        library
            .get::<AbiVersionFn>(b"lmflow_kernel_plugin_abi_version\0")
            .map_err(|error| {
                format!(
                    "kernel plugin {} does not export lmflow_kernel_plugin_abi_version: {error}",
                    path.display()
                )
            })?
    };
    let register = unsafe {
        library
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

struct ReverseDropVec<T>(Vec<T>);

impl<T> Drop for ReverseDropVec<T> {
    fn drop(&mut self) {
        while self.0.pop().is_some() {}
    }
}

fn load_plugin_batch_with<T, L, F>(items: &[T], mut load_item: F) -> Result<PluginLibraries, String>
where
    L: Any + Send + Sync + 'static,
    F: FnMut(&T, &mut Vec<L>) -> Result<(), String>,
{
    if items.is_empty() {
        return Ok(PluginLibraries {
            _registration: None,
            _libraries: Arc::new(ReverseDropVec::<Library>(Vec::new())),
        });
    }

    // Declare `libraries` before `tx` so even on unwind `tx` drops (aborts)
    // strictly before any opened library is dropped/unloaded.
    let mut libraries = ReverseDropVec::<L>(Vec::with_capacity(items.len()));
    let tx = RegistrationTransaction::begin()
        .map_err(|error| format!("cannot start kernel plugin registration transaction: {error}"))?;
    for item in items {
        if let Err(error) = load_item(item, &mut libraries.0) {
            tx.abort();
            drop(libraries);
            return Err(error);
        }
    }

    let libraries: Arc<dyn Any + Send + Sync> = Arc::new(libraries);
    let registration = match tx.commit_with_lifetime(Arc::clone(&libraries)) {
        Ok(guard) => guard,
        Err(error) => {
            drop(libraries);
            return Err(format!(
                "failed to commit kernel plugin registrations: {error}"
            ));
        }
    };
    Ok(PluginLibraries {
        _registration: Some(registration),
        _libraries: libraries,
    })
}

pub(crate) fn load_plugin_paths(paths: &[PathBuf]) -> Result<PluginLibraries, String> {
    load_plugin_batch_with(paths, |path, libraries| load_one(path, libraries))
}

pub fn load_kernel_plugins() -> Result<PluginLibraries, String> {
    let paths = discover_plugin_paths()?;
    load_plugin_paths(&paths)
}

#[cfg(test)]
mod tests {
    use super::{is_plugin_file_for_os, load_plugin_batch_with};
    use lmflow::kernel::{self, KernelInstance, KernelLanguage, KernelVTable};
    use lmflow::packet;
    use lmflow::{KernelRunner, Timestamp};
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    unsafe extern "C" fn noop_process(_self_ptr: *mut c_void, _ctx: *mut c_void) -> i32 {
        0
    }

    fn noop_vtable() -> KernelVTable {
        KernelVTable {
            create: None,
            get_contract: None,
            open: None,
            process: Some(noop_process),
            close: None,
            destroy: None,
        }
    }

    struct FakeLibrary {
        name: &'static str,
        events: Arc<Mutex<Vec<String>>>,
        check_absent_on_drop: Vec<&'static str>,
    }

    impl Drop for FakeLibrary {
        fn drop(&mut self) {
            for kernel_name in &self.check_absent_on_drop {
                assert!(
                    kernel::lookup(kernel_name).is_none(),
                    "kernel {kernel_name} was still registered when {} unloaded",
                    self.name
                );
            }
            self.events
                .lock()
                .unwrap()
                .push(format!("unload:{}", self.name));
        }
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
    fn trigger_a_partial_plugin_registration_rolls_back_before_unload() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let type_name = "lmflow.cli.test.trigger_a.type";
        let type_id = packet::fnv1a_type_id(type_name);

        let result = load_plugin_batch_with(&["partial"], |&item, libs| {
            libs.push(FakeLibrary {
                name: item,
                events: Arc::clone(&events),
                check_absent_on_drop: vec!["CliTriggerAFirst"],
            });
            packet::register_type_descriptor(type_id, type_name, 8, 8)
                .map_err(|e| e.to_string())?;
            kernel::register_with_language(
                "CliTriggerAFirst",
                noop_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )
            .map_err(|e| e.to_string())?;
            // Second kernel collides with first kernel inside the same plugin.
            kernel::register_with_language(
                "CliTriggerAFirst",
                noop_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )
            .map_err(|e| e.to_string())
        });

        let err = result.err().expect("Trigger A load must fail");
        assert!(err.contains("already registered"), "{err}");
        assert!(kernel::lookup("CliTriggerAFirst").is_none());
        assert!(packet::type_descriptor(type_id).is_none());
        assert_eq!(*events.lock().unwrap(), vec!["unload:partial".to_string()]);

        // Subsequent valid load recovers cleanly.
        let ok = load_plugin_batch_with(&["recovered"], |&item, libs| {
            libs.push(FakeLibrary {
                name: item,
                events: Arc::clone(&events),
                check_absent_on_drop: vec!["CliTriggerAFirst"],
            });
            packet::register_type_descriptor(type_id, type_name, 8, 8)
                .map_err(|e| e.to_string())?;
            kernel::register_with_language(
                "CliTriggerAFirst",
                noop_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )
            .map_err(|e| e.to_string())
        })
        .expect("recovery load must succeed");
        assert!(kernel::lookup("CliTriggerAFirst").is_some());
        assert!(packet::type_descriptor(type_id).is_some());
        drop(ok);
        assert!(kernel::lookup("CliTriggerAFirst").is_none());
    }

    #[test]
    fn trigger_b_later_plugin_failure_rolls_back_earlier_plugin_and_preserves_prior_loads() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let type_a = "lmflow.cli.test.trigger_b.type_a";
        let type_a_id = packet::fnv1a_type_id(type_a);
        let type_b = "lmflow.cli.test.trigger_b.type_b";
        let type_b_id = packet::fnv1a_type_id(type_b);

        // Load 1: commit plugin A successfully.
        let loaded_a = load_plugin_batch_with(&["plugin_a"], |&item, libs| {
            libs.push(FakeLibrary {
                name: item,
                events: Arc::clone(&events),
                check_absent_on_drop: vec!["CliTriggerBKernelA"],
            });
            packet::register_type_descriptor(type_a_id, type_a, 16, 8)
                .map_err(|e| e.to_string())?;
            kernel::register_with_language(
                "CliTriggerBKernelA",
                noop_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )
            .map_err(|e| e.to_string())
        })
        .expect("initial load of plugin A must succeed");

        // Load 2 (Trigger B): plugin B registers cleanly, then plugin C fails by colliding
        // with plugin A. Both B and C must roll back and unload in reverse order while
        // plugin A remains registered and live.
        let failed = load_plugin_batch_with(&["plugin_b", "plugin_c"], |&item, libs| {
            libs.push(FakeLibrary {
                name: item,
                events: Arc::clone(&events),
                check_absent_on_drop: vec!["CliTriggerBKernelB"],
            });
            if item == "plugin_b" {
                packet::register_type_descriptor(type_b_id, type_b, 8, 8)
                    .map_err(|e| e.to_string())?;
                kernel::register_with_language(
                    "CliTriggerBKernelB",
                    noop_vtable(),
                    std::ptr::null_mut(),
                    KernelLanguage::Cpp,
                )
                .map_err(|e| e.to_string())
            } else {
                kernel::register_with_language(
                    "CliTriggerBKernelA",
                    noop_vtable(),
                    std::ptr::null_mut(),
                    KernelLanguage::Cpp,
                )
                .map_err(|e| e.to_string())
            }
        });
        assert!(failed.is_err());
        assert!(kernel::lookup("CliTriggerBKernelB").is_none());
        assert!(packet::type_descriptor(type_b_id).is_none());
        assert!(kernel::lookup("CliTriggerBKernelA").is_some());
        assert_eq!(
            *events.lock().unwrap(),
            vec!["unload:plugin_c".to_string(), "unload:plugin_b".to_string()]
        );

        // Previously committed plugin A is still instantiable.
        let instance_a = KernelInstance::create("CliTriggerBKernelA")
            .expect("previously loaded plugin A must remain usable");

        // Load 3: subsequent valid load of plugin B recovers cleanly.
        let loaded_b = load_plugin_batch_with(&["plugin_b_ok"], |&item, libs| {
            libs.push(FakeLibrary {
                name: item,
                events: Arc::clone(&events),
                check_absent_on_drop: vec!["CliTriggerBKernelB"],
            });
            packet::register_type_descriptor(type_b_id, type_b, 8, 8).map_err(|e| e.to_string())?;
            kernel::register_with_language(
                "CliTriggerBKernelB",
                noop_vtable(),
                std::ptr::null_mut(),
                KernelLanguage::Cpp,
            )
            .map_err(|e| e.to_string())
        })
        .expect("subsequent valid plugin load must succeed");
        assert!(kernel::lookup("CliTriggerBKernelB").is_some());

        // Dropping `loaded_a` while `instance_a` is live unregisters the kernel
        // immediately, yet defers unloading `plugin_a` until `instance_a` drops.
        drop(loaded_a);
        assert!(kernel::lookup("CliTriggerBKernelA").is_none());
        assert!(!events
            .lock()
            .unwrap()
            .iter()
            .any(|e| e == "unload:plugin_a"));
        drop(instance_a);
        assert!(events
            .lock()
            .unwrap()
            .iter()
            .any(|e| e == "unload:plugin_a"));

        drop(loaded_b);
        assert!(kernel::lookup("CliTriggerBKernelB").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn real_dso_plugin_paths_rolls_back_triggers_a_and_b_and_recovers() {
        use super::load_plugin_paths;
        use std::process::Command;

        let unique = format!(
            "lmflow-cli-plugin-tx-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../include");
        let compile = |name: &str, source: &str| -> std::path::PathBuf {
            let src = dir.join(format!("{name}.c"));
            let ext = if cfg!(target_os = "macos") {
                "dylib"
            } else {
                "so"
            };
            let out = dir.join(format!("lib{name}.{ext}"));
            std::fs::write(&src, source).unwrap();
            let status = Command::new("cc")
                .arg("-shared")
                .arg("-fPIC")
                .arg(format!("-I{}", include_dir.display()))
                .arg(&src)
                .arg("-o")
                .arg(&out)
                .status()
                .expect("failed to invoke C compiler for real-DSO plugin test");
            assert!(status.success(), "compiling {name} failed");
            out
        };

        let partial_src = [
            "#include \"lmflow/plugin.h\"",
            "static LMFlowStatus p_proc(void* s, LMFlowContext* c) { (void)s; (void)c; return LMFLOW_OK; }",
            "static const LMFlowKernelVTable VT = { NULL, NULL, NULL, p_proc, NULL, NULL };",
            "LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }",
            "LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi* api) {",
            "    LMFlowStatus st = api->register_kernel(\"CliRealPartialFirst\", &VT, NULL, LMFLOW_KERNEL_LANGUAGE_C);",
            "    if (st != LMFLOW_OK) return st;",
            "    return api->register_kernel(\"CliRealPartialFirst\", &VT, NULL, LMFLOW_KERNEL_LANGUAGE_C);",
            "}",
        ].join("\n");
        let valid_a_src = [
            "#include \"lmflow/plugin.h\"",
            "#include <stdlib.h>",
            "static void* a_create(void* f) { (void)f; int* v = (int*)malloc(sizeof(int)); *v = 77; return v; }",
            "static LMFlowStatus a_proc(void* s, LMFlowContext* c) { (void)c; return (*(int*)s == 77) ? LMFLOW_OK : LMFLOW_ERR_KERNEL; }",
            "static void a_destroy(void* s) { free(s); }",
            "static const LMFlowKernelVTable VT = { a_create, NULL, NULL, a_proc, NULL, a_destroy };",
            "LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }",
            "LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi* api) {",
            "    return api->register_kernel(\"CliRealValidA\", &VT, NULL, LMFLOW_KERNEL_LANGUAGE_C);",
            "}",
        ].join("\n");
        let valid_b_src = [
            "#include \"lmflow/plugin.h\"",
            "static LMFlowStatus b_proc(void* s, LMFlowContext* c) { (void)s; (void)c; return LMFLOW_OK; }",
            "static const LMFlowKernelVTable VT = { NULL, NULL, NULL, b_proc, NULL, NULL };",
            "LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) { return LMFLOW_KERNEL_PLUGIN_ABI_VERSION; }",
            "LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi* api) {",
            "    return api->register_kernel(\"CliRealValidB\", &VT, NULL, LMFLOW_KERNEL_LANGUAGE_C);",
            "}",
        ].join("\n");

        let partial_so = compile("real_partial", &partial_src);
        let valid_a_so = compile("real_valid_a", &valid_a_src);
        let valid_b_so = compile("real_valid_b", &valid_b_src);

        // Trigger A: single real DSO fails on second kernel; dlclose unmaps it and registry is clean.
        assert!(load_plugin_paths(std::slice::from_ref(&partial_so)).is_err());
        assert!(kernel::lookup("CliRealPartialFirst").is_none());

        // Trigger B (same batch): valid_a then partial_so -> both unloaded and rolled back.
        assert!(load_plugin_paths(&[valid_a_so.clone(), partial_so.clone()]).is_err());
        assert!(kernel::lookup("CliRealValidA").is_none());
        assert!(kernel::lookup("CliRealPartialFirst").is_none());

        // Trigger B (across loads): valid_a committed, later failing batch does not invalidate valid_a.
        let libs_a = load_plugin_paths(&[valid_a_so]).expect("valid_a must load");
        assert!(load_plugin_paths(&[valid_b_so.clone(), partial_so]).is_err());
        assert!(kernel::lookup("CliRealValidB").is_none());
        let mut runner_a = KernelRunner::new("CliRealValidA", 0, 0)
            .expect("valid_a must remain usable after failed later batch");
        runner_a.process(vec![], Timestamp(0)).unwrap();

        // Recovery: subsequent valid load of valid_b succeeds cleanly.
        let libs_b = load_plugin_paths(&[valid_b_so]).expect("valid_b recovery load must succeed");
        let mut runner_b = KernelRunner::new("CliRealValidB", 0, 0).unwrap();
        runner_b.process(vec![], Timestamp(0)).unwrap();
        runner_b.close().unwrap();

        // Dropping libs_a while runner_a is alive keeps the DSO mapped until runner_a drops (destroy).
        drop(libs_a);
        assert!(kernel::lookup("CliRealValidA").is_none());
        runner_a.process(vec![], Timestamp(1)).unwrap();
        runner_a.close().unwrap();
        drop(runner_a);

        drop(runner_b);
        drop(libs_b);
        assert!(kernel::lookup("CliRealValidB").is_none());
    }
}
