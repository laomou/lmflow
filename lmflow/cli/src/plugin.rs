//! Runtime discovery for out-of-tree LMFlow kernel plugins.
//!
//! Plugins are discovered in deterministic order from:
//! 1. the executable-adjacent `kernels/` directory,
//! 2. directories listed in `LMFLOW_KERNEL_PATH`, and
//! 3. host-compatible plugins installed in `$LMFLOW_PLUGIN_HOME`.
//!
//! The current working directory is deliberately never searched. Actual DSO loading,
//! Plugin ABI v3 / Core ABI v6 verification, transactional staging, atomic registry
//! publication, canonical-path idempotence, and process-lifetime DSO retention live in
//! `lmflow::plugin_host`.

use std::fs;
use std::path::{Path, PathBuf};

pub use lmflow::PLUGIN_ABI_VERSION;

/// Marker returned after plugin discovery. `lmflow::plugin_host` owns the loaded DSO handles.
pub struct PluginLibraries;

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

fn executable_kernel_directories(executable: &Path) -> Vec<PathBuf> {
    let mut directories = Vec::new();
    if let Some(parent) = executable.parent() {
        directories.push(parent.join("kernels"));
    }
    // On macOS (and symlinked installs such as Homebrew's /opt/homebrew/bin/lmflow ->
    // ../Cellar/lmflow/<ver>/libexec/bin/lmflow), current_exe() may return the symlink
    // path rather than the resolved binary path. Check both so bundled kernels/ adjacent
    // to the real executable are always discovered.
    if let Ok(canonical) = fs::canonicalize(executable) {
        if let Some(parent) = canonical.parent() {
            let candidate = parent.join("kernels");
            if !directories.iter().any(|existing| existing == &candidate) {
                directories.push(candidate);
            }
        }
    }
    directories
}

fn plugin_directories() -> Vec<PathBuf> {
    let mut directories = Vec::new();
    if let Ok(executable) = std::env::current_exe() {
        directories.extend(executable_kernel_directories(&executable));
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

#[cfg(any(windows, test))]
fn explicit_dll_directories_from_env(raw: &std::ffi::OsStr) -> Vec<PathBuf> {
    // Only accept explicit absolute directories; never add CWD or relative paths.
    std::env::split_paths(raw)
        .filter(|dir| !dir.as_os_str().is_empty() && dir.is_absolute())
        .collect()
}

#[cfg(windows)]
fn register_explicit_dll_directories() {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::Once;

    #[link(name = "kernel32")]
    extern "system" {
        fn AddDllDirectory(new_directory: *const u16) -> *mut c_void;
    }

    static REGISTER_ONCE: Once = Once::new();
    REGISTER_ONCE.call_once(|| {
        let Some(raw) = std::env::var_os("LMFLOW_FFMPEG_LIBRARY_DIR") else {
            return;
        };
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
        for dir in explicit_dll_directories_from_env(&raw) {
            if !dir.is_dir() {
                continue;
            }
            let resolved = fs::canonicalize(&dir).unwrap_or(dir);
            let mut wide: Vec<u16> = resolved.as_os_str().encode_wide().collect();
            if wide.contains(&0) {
                continue;
            }
            if wide.len() < 260
                && wide.starts_with(&VERBATIM_PREFIX)
                && !wide.starts_with(&VERBATIM_UNC)
            {
                wide.drain(..4);
            }
            wide.push(0);
            // SAFETY: wide is a valid NUL-terminated UTF-16 directory path. The returned
            // cookie is intentionally retained for process lifetime because loaded plugins
            // may resolve transitive FFmpeg DLLs throughout execution.
            unsafe {
                let _ = AddDllDirectory(wide.as_ptr());
            }
        }
    });
}

/// Probe a plugin shared library for dynamic-link readiness and Plugin ABI v3 / Core ABI v6
/// compatibility without invoking `lmflow_kernel_plugin_register`.
pub fn verify_plugin_binary(path: &Path) -> Result<(u32, u32), String> {
    #[cfg(windows)]
    register_explicit_dll_directories();
    let info = lmflow::verify_plugin(path).map_err(|error| error.to_string())?;
    Ok((info.plugin_abi, info.core_abi))
}

/// Discover and atomically load all CLI-configured kernel plugins.
///
/// Version negotiation completes before any plugin registration callback or kernel vtable
/// callback is invoked. Every loaded DSO is retained by `lmflow::plugin_host` for process
/// lifetime.
pub fn load_kernel_plugins() -> Result<PluginLibraries, String> {
    let paths = discover_plugin_paths()?;
    #[cfg(windows)]
    {
        validate_private_dll_basenames(&paths)?;
        register_explicit_dll_directories();
    }
    let options = lmflow::LoadPluginOptions {
        use_default_dll_search: false,
        // Windows plugin directories may also contain private dependency DLLs.
        skip_non_plugin_dlls_on_windows: true,
    };
    lmflow::load_plugin_batch(&paths, options).map_err(|error| error.to_string())?;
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
    fn explicit_dll_directories_ignores_relative_and_empty_entries() {
        use super::explicit_dll_directories_from_env;
        use std::path::PathBuf;

        let abs = std::env::temp_dir().join("lmflow-ffmpeg-bin");
        let joined = std::env::join_paths([
            PathBuf::new(),
            PathBuf::from("."),
            PathBuf::from("relative/bin"),
            abs.clone(),
        ])
        .unwrap();
        assert_eq!(explicit_dll_directories_from_env(&joined), vec![abs]);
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

    #[cfg(unix)]
    #[test]
    fn executable_kernel_directories_follows_symlinks() {
        use super::executable_kernel_directories;
        use std::fs;
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = std::process::id() as u64 * 1_000_033 + NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("lmflow-symlink-exe-test-{nonce}"));
        let real_bin_dir = root.join("libexec").join("bin");
        let link_bin_dir = root.join("bin");
        fs::create_dir_all(&real_bin_dir).unwrap();
        fs::create_dir_all(&link_bin_dir).unwrap();
        let real_exe = real_bin_dir.join("lmflow");
        let link_exe = link_bin_dir.join("lmflow");
        fs::write(&real_exe, b"").unwrap();
        symlink(&real_exe, &link_exe).unwrap();

        let dirs = executable_kernel_directories(&link_exe);
        let canonical_real_kernels = fs::canonicalize(&real_bin_dir).unwrap().join("kernels");
        assert!(dirs.iter().any(|d| d == &link_bin_dir.join("kernels")));
        assert!(dirs.iter().any(|d| d == &canonical_real_kernels));

        let _ = fs::remove_dir_all(&root);
    }
}
