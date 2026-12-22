//! Out-of-tree plugin catalog, installation, verification, and local store management.
//!
//! Installed plugins live under `$LMFLOW_PLUGIN_HOME` (defaulting to
//! `$XDG_DATA_HOME/lmflow/plugins` or `~/.lmflow/plugins` on Unix, and
//! `%LOCALAPPDATA%\lmflow\plugins` on Windows). Normal graph commands
//! (`run`, `check-config`, `kernels`) only read the local `installed.json`
//! manifest and never perform network I/O.

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::plugin;

pub const DEFAULT_REGISTRY_URL: &str = "https://lmflow-ai.github.io/lmflow/plugins.json";
const DEFAULT_GITHUB_BASE_URL: &str = "https://github.com";
const PLUGIN_HOME_ENV: &str = "LMFLOW_PLUGIN_HOME";
const PLUGIN_REGISTRY_ENV: &str = "LMFLOW_PLUGIN_REGISTRY";
const GITHUB_BASE_ENV: &str = "LMFLOW_GITHUB_BASE_URL";
const STORE_SCHEMA_VERSION: u32 = 1;
const HTTP_TIMEOUT_SECS: u64 = 60;
const MAX_METADATA_BYTES: usize = 8 * 1024 * 1024;

static STAGING_NONCE: AtomicU64 = AtomicU64::new(0);

pub fn host_target() -> String {
    match (env::consts::OS, env::consts::ARCH) {
        ("linux", "x86_64") => "linux-x86_64".to_string(),
        ("linux", "aarch64") => "linux-aarch64".to_string(),
        ("macos", "aarch64") => "macos-arm64".to_string(),
        ("macos", "x86_64") => "macos-x86_64".to_string(),
        ("windows", "x86_64") => "windows-x86_64".to_string(),
        ("windows", "aarch64") => "windows-arm64".to_string(),
        (os, arch) => format!("{os}-{arch}"),
    }
}

pub fn plugin_home() -> Result<PathBuf, String> {
    if let Some(value) = env::var_os(PLUGIN_HOME_ENV) {
        if !value.is_empty() {
            return Ok(PathBuf::from(value));
        }
    }
    #[cfg(windows)]
    {
        if let Some(local) = env::var_os("LOCALAPPDATA") {
            if !local.is_empty() {
                return Ok(PathBuf::from(local).join("lmflow").join("plugins"));
            }
        }
        if let Some(profile) = env::var_os("USERPROFILE") {
            if !profile.is_empty() {
                return Ok(PathBuf::from(profile).join(".lmflow").join("plugins"));
            }
        }
        Err("cannot determine plugin home: set LMFLOW_PLUGIN_HOME or LOCALAPPDATA".into())
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME") {
            if !xdg.is_empty() {
                return Ok(PathBuf::from(xdg).join("lmflow").join("plugins"));
            }
        }
        if let Some(home) = env::var_os("HOME") {
            if !home.is_empty() {
                return Ok(PathBuf::from(home).join(".lmflow").join("plugins"));
            }
        }
        Err("cannot determine plugin home: set LMFLOW_PLUGIN_HOME or HOME".into())
    }
}

fn manifest_path(home: &Path) -> PathBuf {
    home.join("installed.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CatalogIndex {
    schema_version: u32,
    #[serde(default)]
    generated_at: Option<String>,
    #[serde(default)]
    core_abi: Option<u32>,
    #[serde(default)]
    plugin_abi: Option<u32>,
    plugins: Vec<CatalogPlugin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CatalogPlugin {
    name: String,
    repo: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    license: String,
    latest: String,
    #[serde(default)]
    kernels: Vec<String>,
    #[serde(default)]
    releases: BTreeMap<String, CatalogRelease>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CatalogRelease {
    #[serde(default)]
    core_abi: Option<u32>,
    #[serde(default)]
    plugin_abi: Option<u32>,
    #[serde(default)]
    targets: BTreeMap<String, CatalogTarget>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CatalogTarget {
    #[serde(default = "default_shared_kind")]
    kind: String,
    url: String,
    sha256: String,
    #[serde(default)]
    size_bytes: Option<u64>,
}

fn default_shared_kind() -> String {
    "shared_plugin".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BundleManifest {
    schema_version: u32,
    name: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    tag: String,
    target: String,
    kind: String,
    core_abi: u32,
    plugin_abi: u32,
    #[serde(default)]
    entrypoint: Option<String>,
    #[serde(default)]
    kernels: Vec<String>,
    #[serde(default)]
    description: String,
    #[serde(default)]
    license: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InstalledStore {
    schema_version: u32,
    #[serde(default)]
    plugins: BTreeMap<String, InstalledPlugin>,
}

impl Default for InstalledStore {
    fn default() -> Self {
        Self {
            schema_version: STORE_SCHEMA_VERSION,
            plugins: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InstalledPlugin {
    name: String,
    version: String,
    tag: String,
    target: String,
    kind: String,
    core_abi: u32,
    plugin_abi: u32,
    #[serde(default)]
    entrypoint: Option<String>,
    #[serde(default)]
    kernels: Vec<String>,
    source: String,
    sha256: String,
    install_dir: String,
}

/// Returns host-compatible shared-plugin library paths from `$LMFLOW_PLUGIN_HOME/installed.json`.
///
/// Purely local: if the store or `installed.json` does not exist, returns an empty list without
/// creating directories or performing network access.
pub fn installed_shared_plugin_paths() -> Result<Vec<PathBuf>, String> {
    let Ok(home) = plugin_home() else {
        return Ok(Vec::new());
    };
    let path = manifest_path(&home);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let store = load_store(&home)?;
    let current_target = host_target();
    let mut results = Vec::new();
    for entry in store.plugins.values() {
        if entry.kind != "shared_plugin" || entry.target != current_target {
            continue;
        }
        let Some(entrypoint) = &entry.entrypoint else {
            return Err(format!(
                "installed plugin `{}` is missing an entrypoint in {}; run `lmflow plugin remove {}` or reinstall",
                entry.name,
                path.display(),
                entry.name
            ));
        };
        let install_rel = validate_safe_relative_path(Path::new(&entry.install_dir))
            .map_err(|err| format!("invalid install_dir for plugin `{}`: {err}", entry.name))?;
        let entry_rel = validate_safe_relative_path(Path::new(entrypoint))
            .map_err(|err| format!("invalid entrypoint for plugin `{}`: {err}", entry.name))?;
        let lib_path = home.join(install_rel).join(entry_rel);
        if !lib_path.is_file() {
            return Err(format!(
                "installed plugin `{}` entrypoint not found at {}; run `lmflow plugin verify` or `lmflow plugin remove {}`",
                entry.name,
                lib_path.display(),
                entry.name
            ));
        }
        results.push(lib_path);
    }
    Ok(results)
}

fn load_store(home: &Path) -> Result<InstalledStore, String> {
    let path = manifest_path(home);
    let raw = match fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(InstalledStore::default())
        }
        Err(error) => {
            return Err(format!(
                "cannot read plugin store manifest {}: {error}",
                path.display()
            ))
        }
    };
    let store: InstalledStore = serde_json::from_str(&raw).map_err(|error| {
        format!(
            "cannot parse plugin store manifest {}: {error}",
            path.display()
        )
    })?;
    if store.schema_version != STORE_SCHEMA_VERSION {
        return Err(format!(
            "unsupported plugin store schema_version {} in {} (expected {STORE_SCHEMA_VERSION})",
            store.schema_version,
            path.display()
        ));
    }
    Ok(store)
}

fn save_store_atomic(home: &Path, store: &InstalledStore) -> Result<(), String> {
    fs::create_dir_all(home)
        .map_err(|error| format!("cannot create plugin home {}: {error}", home.display()))?;
    let target = manifest_path(home);
    let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = home.join(format!("installed.json.tmp.{}.{nonce}", std::process::id()));
    let serialized = serde_json::to_string_pretty(store)
        .map_err(|error| format!("cannot serialize plugin store manifest: {error}"))?;
    {
        let mut file = File::create(&tmp)
            .map_err(|error| format!("cannot create {}: {error}", tmp.display()))?;
        file.write_all(serialized.as_bytes())
            .and_then(|_| file.write_all(b"\n"))
            .and_then(|_| file.sync_all())
            .map_err(|error| format!("cannot write {}: {error}", tmp.display()))?;
    }
    #[cfg(windows)]
    if target.exists() {
        let _ = fs::remove_file(&target);
    }
    fs::rename(&tmp, &target).map_err(|error| {
        let _ = fs::remove_file(&tmp);
        format!(
            "cannot replace plugin store manifest {}: {error}",
            target.display()
        )
    })
}

fn validate_identifier(label: &str, value: &str) -> Result<(), String> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!("invalid {label} `{value}`"));
    }
    Ok(())
}

fn validate_safe_relative_path(path: &Path) -> Result<PathBuf, String> {
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("unsafe path `{}`", path.display()));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("empty relative path".into());
    }
    Ok(clean)
}

fn validate_sha256_hex(hex: &str) -> Result<String, String> {
    let normalized = hex.trim().to_ascii_lowercase();
    if normalized.len() != 64 || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid SHA-256 digest `{hex}` (expected 64 hex characters)"
        ));
    }
    Ok(normalized)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
        .user_agent(concat!("lmflow-cli/", env!("CARGO_PKG_VERSION")))
        .build()
}

fn read_text_source(source: &str) -> Result<String, String> {
    if source.starts_with("http://") || source.starts_with("https://") {
        let response = http_agent()
            .get(source)
            .call()
            .map_err(|error| format!("HTTP GET {source} failed: {error}"))?;
        let mut buf = Vec::new();
        response
            .into_reader()
            .take((MAX_METADATA_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|error| format!("failed reading response from {source}: {error}"))?;
        if buf.len() > MAX_METADATA_BYTES {
            return Err(format!(
                "response from {source} exceeded {MAX_METADATA_BYTES} bytes"
            ));
        }
        String::from_utf8(buf)
            .map_err(|error| format!("response from {source} is not valid UTF-8: {error}"))
    } else {
        let path = strip_file_scheme(source);
        fs::read_to_string(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))
    }
}

fn strip_file_scheme(source: &str) -> PathBuf {
    if let Some(rest) = source.strip_prefix("file://") {
        PathBuf::from(rest)
    } else {
        PathBuf::from(source)
    }
}

fn download_and_hash(source: &str, dest: &Path) -> Result<(String, u64), String> {
    let mut out =
        File::create(dest).map_err(|error| format!("cannot create {}: {error}", dest.display()))?;
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;

    if source.starts_with("http://") || source.starts_with("https://") {
        let response = http_agent()
            .get(source)
            .call()
            .map_err(|error| format!("HTTP GET {source} failed: {error}"))?;
        let mut reader = response.into_reader();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|error| format!("download failed for {source}: {error}"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])
                .map_err(|error| format!("cannot write {}: {error}", dest.display()))?;
            total += n as u64;
        }
    } else {
        let src_path = strip_file_scheme(source);
        let mut input = File::open(&src_path)
            .map_err(|error| format!("cannot open {}: {error}", src_path.display()))?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = input
                .read(&mut buf)
                .map_err(|error| format!("cannot read {}: {error}", src_path.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])
                .map_err(|error| format!("cannot write {}: {error}", dest.display()))?;
            total += n as u64;
        }
    }
    out.flush()
        .map_err(|error| format!("cannot flush {}: {error}", dest.display()))?;
    Ok((bytes_to_hex(&hasher.finalize()), total))
}

fn parse_sha256sums(contents: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for (idx, line) in contents.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(digest) = parts.next() else {
            continue;
        };
        let Some(name_raw) = parts.next() else {
            return Err(format!("malformed SHA256SUMS.txt line {}", idx + 1));
        };
        let digest = validate_sha256_hex(digest)?;
        let file_name = name_raw.trim_start_matches('*');
        map.insert(file_name.to_string(), digest);
    }
    Ok(map)
}

fn verify_symlink_stays_inside_root(entry_rel: &Path, link_target: &Path) -> Result<(), String> {
    if link_target.is_absolute() {
        return Err(format!(
            "archive symlink `{}` uses forbidden absolute target `{}`",
            entry_rel.display(),
            link_target.display()
        ));
    }
    let mut depth: isize = entry_rel
        .parent()
        .map(|parent| {
            parent
                .components()
                .filter(|c| matches!(c, Component::Normal(_)))
                .count() as isize
        })
        .unwrap_or(0);
    for component in link_target.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!(
                        "archive symlink `{}` escapes archive root via `{}`",
                        entry_rel.display(),
                        link_target.display()
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "archive symlink `{}` uses forbidden target `{}`",
                    entry_rel.display(),
                    link_target.display()
                ));
            }
        }
    }
    Ok(())
}

fn extract_tar_gz(archive_path: &Path, dest: &Path) -> Result<(), String> {
    let file = File::open(archive_path)
        .map_err(|error| format!("cannot open archive {}: {error}", archive_path.display()))?;
    let decoder = GzDecoder::new(file);
    let mut archive = tar::Archive::new(decoder);
    let entries = archive
        .entries()
        .map_err(|error| format!("invalid tar.gz archive {}: {error}", archive_path.display()))?;

    for entry in entries {
        let mut entry = entry.map_err(|error| format!("cannot read tar entry: {error}"))?;
        let raw_path = entry
            .path()
            .map_err(|error| format!("cannot read tar entry path: {error}"))?
            .into_owned();
        if raw_path.as_os_str() == "." || raw_path.as_os_str() == "./" {
            continue;
        }
        let rel = validate_safe_relative_path(&raw_path)
            .map_err(|err| format!("archive path rejected: {err}"))?;
        let out_path = dest.join(&rel);
        let entry_type = entry.header().entry_type();

        if entry_type.is_dir() {
            fs::create_dir_all(&out_path).map_err(|error| {
                format!("cannot create directory {}: {error}", out_path.display())
            })?;
        } else if entry_type.is_file() {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!("cannot create directory {}: {error}", parent.display())
                })?;
            }
            let mut out = File::create(&out_path)
                .map_err(|error| format!("cannot create file {}: {error}", out_path.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|error| format!("cannot extract {}: {error}", out_path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(mode) = entry.header().mode() {
                    let safe_mode = mode & 0o755;
                    if safe_mode != 0 {
                        let _ =
                            fs::set_permissions(&out_path, fs::Permissions::from_mode(safe_mode));
                    }
                }
            }
        } else if entry_type.is_symlink() {
            let link_target = entry
                .link_name()
                .map_err(|error| {
                    format!("cannot read symlink target for {}: {error}", rel.display())
                })?
                .ok_or_else(|| format!("symlink {} missing target", rel.display()))?
                .into_owned();
            verify_symlink_stays_inside_root(&rel, &link_target)?;
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!("cannot create directory {}: {error}", parent.display())
                })?;
            }
            #[cfg(unix)]
            {
                if out_path.symlink_metadata().is_ok() {
                    let _ = fs::remove_file(&out_path);
                }
                std::os::unix::fs::symlink(&link_target, &out_path).map_err(|error| {
                    format!(
                        "cannot create symlink {} -> {}: {error}",
                        out_path.display(),
                        link_target.display()
                    )
                })?;
            }
            #[cfg(not(unix))]
            {
                return Err(format!(
                    "archive symlink `{}` is not supported on this platform",
                    rel.display()
                ));
            }
        } else if entry_type.is_pax_global_extensions() || entry_type.is_pax_local_extensions() {
            continue;
        } else {
            return Err(format!(
                "archive contains unsupported entry type {:?} at `{}`",
                entry_type,
                rel.display()
            ));
        }
    }
    Ok(())
}

fn extract_zip(archive_path: &Path, dest: &Path) -> Result<(), String> {
    let file = File::open(archive_path).map_err(|error| {
        format!(
            "cannot open zip archive {}: {error}",
            archive_path.display()
        )
    })?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|error| format!("invalid zip archive {}: {error}", archive_path.display()))?;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|error| format!("cannot read zip entry #{idx}: {error}"))?;
        let raw_name = entry.name().to_string();
        if raw_name.is_empty() || raw_name == "." || raw_name == "./" {
            continue;
        }
        let rel = validate_safe_relative_path(Path::new(&raw_name))
            .map_err(|err| format!("zip entry path rejected: {err}"))?;
        let out_path = dest.join(&rel);

        if entry.is_dir() {
            fs::create_dir_all(&out_path).map_err(|error| {
                format!("cannot create directory {}: {error}", out_path.display())
            })?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!("cannot create directory {}: {error}", parent.display())
                })?;
            }
            let mut out = File::create(&out_path)
                .map_err(|error| format!("cannot create file {}: {error}", out_path.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|error| format!("cannot extract {}: {error}", out_path.display()))?;
        }
    }
    Ok(())
}

fn extract_archive(
    archive_path: &Path,
    archive_hint: &str,
    dest: &Path,
) -> Result<PathBuf, String> {
    fs::create_dir_all(dest)
        .map_err(|error| format!("cannot create extraction dir {}: {error}", dest.display()))?;
    let lower = archive_hint.to_ascii_lowercase();
    if lower.ends_with(".zip") {
        extract_zip(archive_path, dest)?;
    } else if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        extract_tar_gz(archive_path, dest)?;
    } else {
        // Default to tar.gz, fall back to zip only if magic bytes match PK.
        let mut magic = [0u8; 4];
        let mut f = File::open(archive_path)
            .map_err(|error| format!("cannot open archive {}: {error}", archive_path.display()))?;
        let n = f.read(&mut magic).unwrap_or(0);
        if n == 4 && &magic == b"PK\x03\x04" {
            extract_zip(archive_path, dest)?;
        } else {
            extract_tar_gz(archive_path, dest)?;
        }
    }

    if dest.join("plugin.json").is_file() {
        return Ok(dest.to_path_buf());
    }
    let mut top_dirs = Vec::new();
    let entries = fs::read_dir(dest).map_err(|error| {
        format!(
            "cannot inspect extracted archive {}: {error}",
            dest.display()
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| format!("cannot read extracted entry: {error}"))?;
        let path = entry.path();
        if path.is_dir() {
            top_dirs.push(path);
        }
    }
    if top_dirs.len() == 1 && top_dirs[0].join("plugin.json").is_file() {
        return Ok(top_dirs.remove(0));
    }
    Err(
        "extracted plugin archive does not contain plugin.json at root or top-level directory"
            .into(),
    )
}

struct StagingGuardDir {
    path: PathBuf,
}

impl StagingGuardDir {
    fn new(home: &Path) -> Result<Self, String> {
        fs::create_dir_all(home)
            .map_err(|error| format!("cannot create plugin home {}: {error}", home.display()))?;
        let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
        let path = home.join(format!(".staging-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&path)
            .map_err(|error| format!("cannot create staging dir {}: {error}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for StagingGuardDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn validate_bundle(bundle_dir: &Path) -> Result<BundleManifest, String> {
    let meta_path = bundle_dir.join("plugin.json");
    let raw = fs::read_to_string(&meta_path)
        .map_err(|error| format!("cannot read {}: {error}", meta_path.display()))?;
    let manifest: BundleManifest = serde_json::from_str(&raw)
        .map_err(|error| format!("cannot parse {}: {error}", meta_path.display()))?;
    if manifest.schema_version != STORE_SCHEMA_VERSION {
        return Err(format!(
            "unsupported plugin.json schema_version {} (expected {STORE_SCHEMA_VERSION})",
            manifest.schema_version
        ));
    }
    validate_identifier("plugin name", &manifest.name)?;
    let tag_val = if !manifest.tag.is_empty() {
        manifest.tag.as_str()
    } else {
        manifest.version.as_str()
    };
    validate_identifier("plugin tag/version", tag_val)?;
    if manifest.core_abi != lmflow::ffi::ABI_VERSION {
        return Err(format!(
            "plugin `{}` targets core ABI {} but this lmflow CLI uses core ABI {}",
            manifest.name,
            manifest.core_abi,
            lmflow::ffi::ABI_VERSION
        ));
    }
    if manifest.plugin_abi != plugin::PLUGIN_ABI_VERSION {
        return Err(format!(
            "plugin `{}` targets plugin ABI {} but this lmflow CLI requires plugin ABI {}",
            manifest.name,
            manifest.plugin_abi,
            plugin::PLUGIN_ABI_VERSION
        ));
    }
    match manifest.kind.as_str() {
        "shared_plugin" => {
            let entrypoint = manifest.entrypoint.as_deref().ok_or_else(|| {
                format!(
                    "shared_plugin bundle `{}` is missing `entrypoint` in plugin.json",
                    manifest.name
                )
            })?;
            let rel = validate_safe_relative_path(Path::new(entrypoint))
                .map_err(|err| format!("invalid entrypoint in plugin.json: {err}"))?;
            let lib_path = bundle_dir.join(&rel);
            if !lib_path.is_file() {
                return Err(format!(
                    "plugin `{}` entrypoint `{}` not found in extracted archive",
                    manifest.name,
                    rel.display()
                ));
            }
        }
        "static_lib" => {}
        other => {
            return Err(format!(
                "unsupported plugin kind `{other}` in plugin.json (expected shared_plugin or static_lib)"
            ));
        }
    }
    Ok(manifest)
}

fn probe_plugin_abi_isolated(entrypoint: &Path) -> Result<(), String> {
    let exe = env::current_exe()
        .map_err(|error| format!("cannot locate lmflow executable for ABI probe: {error}"))?;
    let output = Command::new(exe)
        .args(["plugin", "--probe-abi"])
        .arg(entrypoint)
        .output()
        .map_err(|error| format!("failed spawning ABI probe subprocess: {error}"))?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let detail = if stderr.is_empty() {
        format!("probe exited with status {}", output.status)
    } else {
        stderr
    };
    Err(detail)
}

fn load_catalog(registry: &str) -> Result<CatalogIndex, String> {
    let raw = read_text_source(registry)?;
    let catalog: CatalogIndex = serde_json::from_str(&raw)
        .map_err(|error| format!("cannot parse plugin catalog {registry}: {error}"))?;
    if catalog.schema_version != STORE_SCHEMA_VERSION {
        return Err(format!(
            "unsupported plugin catalog schema_version {} from {registry} (expected {STORE_SCHEMA_VERSION})",
            catalog.schema_version
        ));
    }
    Ok(catalog)
}

fn resolve_registry_url(explicit: Option<&str>) -> String {
    if let Some(url) = explicit {
        return url.to_string();
    }
    if let Some(env_url) = env::var_os(PLUGIN_REGISTRY_ENV) {
        if !env_url.is_empty() {
            return env_url.to_string_lossy().into_owned();
        }
    }
    DEFAULT_REGISTRY_URL.to_string()
}

fn github_base_url() -> String {
    if let Some(env_url) = env::var_os(GITHUB_BASE_ENV) {
        if !env_url.is_empty() {
            return env_url.to_string_lossy().trim_end_matches('/').to_string();
        }
    }
    DEFAULT_GITHUB_BASE_URL.to_string()
}

#[derive(Debug, Clone)]
struct ResolvedInstallSource {
    archive_url: String,
    expected_sha256: Option<String>,
    source_label: String,
    expected_name: Option<String>,
    expected_tag: Option<String>,
}

fn resolve_github_spec(spec: &str, target: &str) -> Result<ResolvedInstallSource, String> {
    let rest = spec
        .strip_prefix("github:")
        .ok_or_else(|| format!("expected github:<owner>/<repo>@<tag>, got `{spec}`"))?;
    let (repo_part, tag) = rest.split_once('@').ok_or_else(|| {
        format!("github plugin spec `{spec}` must pin a release tag: github:<owner>/<repo>@<tag>")
    })?;
    let (owner, repo) = repo_part.split_once('/').ok_or_else(|| {
        format!("github plugin spec `{spec}` must use github:<owner>/<repo>@<tag>")
    })?;
    validate_identifier("GitHub owner", owner)?;
    validate_identifier("GitHub repo", repo)?;
    validate_identifier("release tag", tag)?;
    if repo.contains('/') {
        return Err(format!("invalid GitHub repo in `{spec}`"));
    }

    let base = github_base_url();
    let release_base = format!("{base}/{owner}/{repo}/releases/download/{tag}");
    let sums_url = format!("{release_base}/SHA256SUMS.txt");
    let sums_text = read_text_source(&sums_url)
        .map_err(|error| format!("cannot fetch release checksums {sums_url}: {error}"))?;
    let sums = parse_sha256sums(&sums_text)?;

    let candidates = if target.starts_with("windows-") {
        vec![
            format!("{repo}-{tag}-{target}.zip"),
            format!("{repo}-{tag}-{target}.tar.gz"),
        ]
    } else {
        vec![
            format!("{repo}-{tag}-{target}.tar.gz"),
            format!("{repo}-{tag}-{target}.zip"),
        ]
    };

    for file_name in &candidates {
        if let Some(sha) = sums.get(file_name) {
            return Ok(ResolvedInstallSource {
                archive_url: format!("{release_base}/{file_name}"),
                expected_sha256: Some(sha.clone()),
                source_label: format!("github:{owner}/{repo}@{tag}"),
                expected_name: Some(repo.to_string()),
                expected_tag: Some(tag.to_string()),
            });
        }
    }

    let available: Vec<&str> = sums.keys().map(String::as_str).collect();
    Err(format!(
        "no prebuilt archive for target `{target}` in {sums_url} (tried {}; available: {})",
        candidates.join(", "),
        if available.is_empty() {
            "none".to_string()
        } else {
            available.join(", ")
        }
    ))
}

fn is_local_archive_spec(spec: &str) -> bool {
    spec.starts_with("file://")
        || spec.ends_with(".tar.gz")
        || spec.ends_with(".tgz")
        || spec.ends_with(".zip")
        || Path::new(spec).is_file()
}

fn resolve_install_spec(
    spec: &str,
    registry: &str,
    target: &str,
    explicit_sha256: Option<&str>,
) -> Result<ResolvedInstallSource, String> {
    if spec.starts_with("github:") {
        let resolved = resolve_github_spec(spec, target)?;
        if let Some(sha) = explicit_sha256 {
            let expected = validate_sha256_hex(sha)?;
            if resolved.expected_sha256.as_deref() != Some(expected.as_str()) {
                return Err(format!(
                    "--sha256 {expected} does not match release SHA256SUMS.txt digest {}",
                    resolved.expected_sha256.as_deref().unwrap_or("<missing>")
                ));
            }
        }
        return Ok(resolved);
    }

    if is_local_archive_spec(spec) {
        let expected_sha256 = match explicit_sha256 {
            Some(sha) => Some(validate_sha256_hex(sha)?),
            None => None,
        };
        let canonical = fs::canonicalize(strip_file_scheme(spec))
            .map_err(|error| format!("cannot access local archive `{spec}`: {error}"))?;
        return Ok(ResolvedInstallSource {
            archive_url: canonical.to_string_lossy().into_owned(),
            expected_sha256,
            source_label: format!("file:{}", canonical.display()),
            expected_name: None,
            expected_tag: None,
        });
    }

    let (name, requested_tag) = match spec.split_once('@') {
        Some((n, t)) => (n, Some(t)),
        None => (spec, None),
    };
    validate_identifier("plugin name", name)?;
    if let Some(tag) = requested_tag {
        validate_identifier("plugin tag", tag)?;
    }

    let catalog = load_catalog(registry)?;
    let plugin = catalog
        .plugins
        .iter()
        .find(|p| p.name == name)
        .ok_or_else(|| {
            format!(
                "plugin `{name}` not found in catalog {registry}; run `lmflow plugin search` to list official plugins or install directly with `github:<owner>/<repo>@<tag>`"
            )
        })?;
    let tag = requested_tag.unwrap_or(plugin.latest.as_str());

    if let Some(release) = plugin.releases.get(tag) {
        if let Some(core_abi) = release.core_abi {
            if core_abi != lmflow::ffi::ABI_VERSION {
                return Err(format!(
                    "plugin `{name}@{tag}` targets core ABI {core_abi}, incompatible with host core ABI {}",
                    lmflow::ffi::ABI_VERSION
                ));
            }
        }
        if let Some(plugin_abi) = release.plugin_abi {
            if plugin_abi != plugin::PLUGIN_ABI_VERSION {
                return Err(format!(
                    "plugin `{name}@{tag}` targets plugin ABI {plugin_abi}, incompatible with host plugin ABI {}",
                    plugin::PLUGIN_ABI_VERSION
                ));
            }
        }
        let target_entry = release.targets.get(target).ok_or_else(|| {
            let supported: Vec<&str> = release.targets.keys().map(String::as_str).collect();
            format!(
                "plugin `{name}@{tag}` has no prebuilt archive for target `{target}` (available: {})",
                if supported.is_empty() {
                    "none".to_string()
                } else {
                    supported.join(", ")
                }
            )
        })?;
        let sha = validate_sha256_hex(&target_entry.sha256)?;
        if let Some(explicit) = explicit_sha256 {
            let explicit = validate_sha256_hex(explicit)?;
            if explicit != sha {
                return Err(format!(
                    "--sha256 {explicit} does not match catalog SHA-256 {sha} for `{name}@{tag}`"
                ));
            }
        }
        return Ok(ResolvedInstallSource {
            archive_url: target_entry.url.clone(),
            expected_sha256: Some(sha),
            source_label: format!("registry:{name}@{tag}"),
            expected_name: Some(plugin.name.clone()),
            expected_tag: Some(tag.to_string()),
        });
    }

    // Requested a pinned tag not cached in plugins.json: resolve directly from its repo.
    let gh_spec = format!("github:{}@{tag}", plugin.repo);
    resolve_github_spec(&gh_spec, target)
}

pub fn plugin_usage() -> &'static str {
    "usage: lmflow plugin search [query] [--json] [--registry <url-or-path>]
            lmflow plugin install <name[@tag]|github:owner/repo@tag|archive> [--json] [--registry <url-or-path>] [--target <target>] [--sha256 <hex>] [--force]
            lmflow plugin list [--json]
            lmflow plugin remove <name> [--json]
            lmflow plugin verify [name] [--json]"
}

fn emit_plugin_error(subcommand: &str, json_output: bool, message: &str, code: u8) -> ExitCode {
    eprintln!("lmflow plugin {subcommand}: {message}");
    if json_output {
        println!(
            "{}",
            json!({
                "ok": false,
                "command": subcommand,
                "error": message,
            })
        );
    }
    ExitCode::from(code)
}

pub fn run_plugin_command(args: &[String]) -> ExitCode {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        println!("{}", plugin_usage());
        return if args.is_empty() {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
    }

    match args[0].as_str() {
        "--probe-abi" => cmd_probe_abi(&args[1..]),
        "search" => cmd_search(&args[1..]),
        "install" => cmd_install(&args[1..]),
        "list" => cmd_list(&args[1..]),
        "remove" => cmd_remove(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        other => {
            eprintln!("{}", plugin_usage());
            eprintln!("lmflow plugin: unknown subcommand `{other}`");
            ExitCode::from(2)
        }
    }
}

fn cmd_probe_abi(args: &[String]) -> ExitCode {
    if args.len() != 1 {
        eprintln!("lmflow plugin --probe-abi: expected a single library path");
        return ExitCode::from(2);
    }
    match plugin::verify_plugin_binary(Path::new(&args[0])) {
        Ok(_) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(1)
        }
    }
}

fn cmd_search(args: &[String]) -> ExitCode {
    let mut query: Option<String> = None;
    let mut json_output = false;
    let mut registry_opt: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_output = true,
            "--registry" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("{}", plugin_usage());
                    eprintln!("lmflow plugin search: missing value for --registry");
                    return ExitCode::from(2);
                };
                registry_opt = Some(val.clone());
                i += 1;
            }
            arg if arg.starts_with("--registry=") => {
                registry_opt = Some(arg["--registry=".len()..].to_string());
            }
            arg if arg.starts_with('-') => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin search: unexpected option `{arg}`");
                return ExitCode::from(2);
            }
            arg if query.is_none() => query = Some(arg.to_string()),
            arg => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin search: unexpected argument `{arg}`");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let registry = resolve_registry_url(registry_opt.as_deref());
    let catalog = match load_catalog(&registry) {
        Ok(catalog) => catalog,
        Err(error) => return emit_plugin_error("search", json_output, &error, 1),
    };

    let current_target = host_target();
    let needle = query.as_deref().map(|q| q.to_ascii_lowercase());
    let matches: Vec<&CatalogPlugin> = catalog
        .plugins
        .iter()
        .filter(|plugin| match &needle {
            None => true,
            Some(q) => {
                plugin.name.to_ascii_lowercase().contains(q)
                    || plugin.description.to_ascii_lowercase().contains(q)
                    || plugin
                        .kernels
                        .iter()
                        .any(|k| k.to_ascii_lowercase().contains(q))
            }
        })
        .collect();

    if json_output {
        let items: Vec<Value> = matches
            .iter()
            .map(|p| {
                let targets: Vec<String> = p
                    .releases
                    .get(&p.latest)
                    .map(|rel| rel.targets.keys().cloned().collect())
                    .unwrap_or_default();
                let host_supported = targets.iter().any(|t| t == &current_target);
                json!({
                    "name": p.name,
                    "repo": p.repo,
                    "latest": p.latest,
                    "description": p.description,
                    "license": p.license,
                    "kernels": p.kernels,
                    "targets": targets,
                    "host_supported": host_supported,
                })
            })
            .collect();
        println!(
            "{}",
            json!({
                "ok": true,
                "schema_version": STORE_SCHEMA_VERSION,
                "registry": registry,
                "host_target": current_target,
                "plugins": items,
            })
        );
    } else if matches.is_empty() {
        println!("no plugins matched");
    } else {
        for p in matches {
            let targets: Vec<String> = p
                .releases
                .get(&p.latest)
                .map(|rel| rel.targets.keys().cloned().collect())
                .unwrap_or_default();
            let host_mark = if targets.iter().any(|t| t == &current_target) {
                " [host]"
            } else {
                ""
            };
            println!(
                "{:<18} {:<10} targets=[{}]{}",
                p.name,
                p.latest,
                targets.join(", "),
                host_mark
            );
            if !p.kernels.is_empty() {
                println!("  kernels: {}", p.kernels.join(", "));
            }
            if !p.description.is_empty() {
                println!("  {}", p.description);
            }
        }
    }
    ExitCode::SUCCESS
}

fn cmd_install(args: &[String]) -> ExitCode {
    let mut spec: Option<String> = None;
    let mut json_output = false;
    let mut registry_opt: Option<String> = None;
    let mut target_opt: Option<String> = None;
    let mut sha256_opt: Option<String> = None;
    let mut force = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_output = true,
            "--force" => force = true,
            "--registry" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("{}", plugin_usage());
                    eprintln!("lmflow plugin install: missing value for --registry");
                    return ExitCode::from(2);
                };
                registry_opt = Some(val.clone());
                i += 1;
            }
            arg if arg.starts_with("--registry=") => {
                registry_opt = Some(arg["--registry=".len()..].to_string());
            }
            "--target" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("{}", plugin_usage());
                    eprintln!("lmflow plugin install: missing value for --target");
                    return ExitCode::from(2);
                };
                target_opt = Some(val.clone());
                i += 1;
            }
            arg if arg.starts_with("--target=") => {
                target_opt = Some(arg["--target=".len()..].to_string());
            }
            "--sha256" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("{}", plugin_usage());
                    eprintln!("lmflow plugin install: missing value for --sha256");
                    return ExitCode::from(2);
                };
                sha256_opt = Some(val.clone());
                i += 1;
            }
            arg if arg.starts_with("--sha256=") => {
                sha256_opt = Some(arg["--sha256=".len()..].to_string());
            }
            arg if arg.starts_with('-') => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin install: unexpected option `{arg}`");
                return ExitCode::from(2);
            }
            arg if spec.is_none() => spec = Some(arg.to_string()),
            arg => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin install: unexpected argument `{arg}`");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(spec) = spec else {
        eprintln!("{}", plugin_usage());
        eprintln!("lmflow plugin install: missing <spec>");
        return ExitCode::from(2);
    };

    let target = target_opt.unwrap_or_else(host_target);
    let registry = resolve_registry_url(registry_opt.as_deref());

    match perform_install(&spec, &registry, &target, sha256_opt.as_deref(), force) {
        Ok((home, installed)) => {
            let full_dir = home.join(&installed.install_dir);
            if json_output {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "plugin_home": home.display().to_string(),
                        "plugin": installed,
                        "install_path": full_dir.display().to_string(),
                    })
                );
            } else {
                println!(
                    "installed {} {} ({}, {}) -> {}",
                    installed.name,
                    installed.tag,
                    installed.target,
                    installed.kind,
                    full_dir.display()
                );
                if !installed.kernels.is_empty() {
                    println!("  kernels: {}", installed.kernels.join(", "));
                }
                println!("  sha256:  {}", installed.sha256);
            }
            ExitCode::SUCCESS
        }
        Err(error) => emit_plugin_error("install", json_output, &error, 1),
    }
}

fn perform_install(
    spec: &str,
    registry: &str,
    target: &str,
    explicit_sha256: Option<&str>,
    force: bool,
) -> Result<(PathBuf, InstalledPlugin), String> {
    let home = plugin_home()?;
    let resolved = resolve_install_spec(spec, registry, target, explicit_sha256)?;
    let is_remote =
        resolved.archive_url.starts_with("http://") || resolved.archive_url.starts_with("https://");
    if is_remote && resolved.expected_sha256.is_none() {
        return Err("refusing remote plugin install without an expected SHA-256 checksum".into());
    }

    let staging = StagingGuardDir::new(&home)?;
    let archive_file = staging.path.join("download.archive");
    let (actual_sha256, _bytes) = download_and_hash(&resolved.archive_url, &archive_file)?;
    if let Some(expected) = &resolved.expected_sha256 {
        if actual_sha256 != *expected {
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected}, got {actual_sha256}",
                resolved.archive_url
            ));
        }
    }

    let extract_dir = staging.path.join("extracted");
    let bundle_root = extract_archive(&archive_file, &resolved.archive_url, &extract_dir)?;
    let manifest = validate_bundle(&bundle_root)?;

    if let Some(expected_name) = &resolved.expected_name {
        if manifest.name != *expected_name {
            return Err(format!(
                "archive plugin.json name `{}` does not match requested plugin `{expected_name}`",
                manifest.name
            ));
        }
    }
    let tag = if !manifest.tag.is_empty() {
        manifest.tag.clone()
    } else if let Some(expected_tag) = &resolved.expected_tag {
        expected_tag.clone()
    } else {
        manifest.version.clone()
    };
    validate_identifier("plugin tag", &tag)?;

    if manifest.kind == "shared_plugin" && manifest.target == host_target() {
        if let Some(entrypoint) = &manifest.entrypoint {
            let entry_path = bundle_root.join(entrypoint);
            probe_plugin_abi_isolated(&entry_path).map_err(|error| {
                format!(
                    "ABI verification failed for `{}` ({}): {error}",
                    manifest.name,
                    entry_path.display()
                )
            })?;
        }
    }

    let mut store = load_store(&home)?;
    let previous_dir = if let Some(existing) = store.plugins.get(&manifest.name) {
        if existing.tag == tag && existing.target == manifest.target && !force {
            return Err(format!(
                "plugin `{}` ({} / {}) is already installed; pass --force to reinstall",
                manifest.name, tag, manifest.target
            ));
        }
        Some(home.join(&existing.install_dir))
    } else {
        None
    };

    let rel_install_dir = format!("{}/{tag}", manifest.name);
    let final_parent = home.join(&manifest.name);
    let final_dir = home.join(&rel_install_dir);
    fs::create_dir_all(&final_parent)
        .map_err(|error| format!("cannot create {}: {error}", final_parent.display()))?;
    if final_dir.exists() {
        fs::remove_dir_all(&final_dir)
            .map_err(|error| format!("cannot replace {}: {error}", final_dir.display()))?;
    }
    fs::rename(&bundle_root, &final_dir).map_err(|error| {
        format!(
            "cannot move staged plugin into {}: {error}",
            final_dir.display()
        )
    })?;

    let installed = InstalledPlugin {
        name: manifest.name.clone(),
        version: if manifest.version.is_empty() {
            tag.trim_start_matches('v').to_string()
        } else {
            manifest.version
        },
        tag,
        target: manifest.target,
        kind: manifest.kind,
        core_abi: manifest.core_abi,
        plugin_abi: manifest.plugin_abi,
        entrypoint: manifest.entrypoint,
        kernels: manifest.kernels,
        source: resolved.source_label,
        sha256: actual_sha256,
        install_dir: rel_install_dir,
    };

    store
        .plugins
        .insert(installed.name.clone(), installed.clone());
    save_store_atomic(&home, &store)?;

    if let Some(old_dir) = previous_dir {
        if old_dir != final_dir && old_dir.exists() {
            let _ = fs::remove_dir_all(&old_dir);
        }
    }

    Ok((home, installed))
}

fn cmd_list(args: &[String]) -> ExitCode {
    let mut json_output = false;
    for arg in args {
        match arg.as_str() {
            "--json" if !json_output => json_output = true,
            _ => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin list: unexpected argument `{arg}`");
                return ExitCode::from(2);
            }
        }
    }

    let home = match plugin_home() {
        Ok(home) => home,
        Err(error) => return emit_plugin_error("list", json_output, &error, 1),
    };
    let store = match load_store(&home) {
        Ok(store) => store,
        Err(error) => return emit_plugin_error("list", json_output, &error, 1),
    };

    if json_output {
        let items: Vec<Value> = store
            .plugins
            .values()
            .map(|p| {
                let dir = home.join(&p.install_dir);
                let present = match &p.entrypoint {
                    Some(entry) => dir.join(entry).is_file(),
                    None => dir.join("plugin.json").is_file(),
                };
                json!({
                    "name": p.name,
                    "version": p.version,
                    "tag": p.tag,
                    "target": p.target,
                    "kind": p.kind,
                    "core_abi": p.core_abi,
                    "plugin_abi": p.plugin_abi,
                    "entrypoint": p.entrypoint,
                    "kernels": p.kernels,
                    "source": p.source,
                    "sha256": p.sha256,
                    "install_dir": dir.display().to_string(),
                    "present": present,
                })
            })
            .collect();
        println!(
            "{}",
            json!({
                "ok": true,
                "schema_version": STORE_SCHEMA_VERSION,
                "plugin_home": home.display().to_string(),
                "plugins": items,
            })
        );
    } else if store.plugins.is_empty() {
        println!("no plugins installed in {}", home.display());
    } else {
        for p in store.plugins.values() {
            let dir = home.join(&p.install_dir);
            let present = match &p.entrypoint {
                Some(entry) => dir.join(entry).is_file(),
                None => dir.join("plugin.json").is_file(),
            };
            let status = if present { "ok" } else { "missing" };
            println!(
                "{:<18} {:<10} {:<16} {:<14} [{}]",
                p.name, p.tag, p.target, p.kind, status
            );
            if !p.kernels.is_empty() {
                println!("  kernels: {}", p.kernels.join(", "));
            }
        }
    }
    ExitCode::SUCCESS
}

fn cmd_remove(args: &[String]) -> ExitCode {
    let mut name: Option<String> = None;
    let mut json_output = false;
    for arg in args {
        match arg.as_str() {
            "--json" if !json_output => json_output = true,
            a if a.starts_with('-') => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin remove: unexpected option `{a}`");
                return ExitCode::from(2);
            }
            a if name.is_none() => name = Some(a.to_string()),
            a => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin remove: unexpected argument `{a}`");
                return ExitCode::from(2);
            }
        }
    }
    let Some(name) = name else {
        eprintln!("{}", plugin_usage());
        eprintln!("lmflow plugin remove: missing <name>");
        return ExitCode::from(2);
    };
    if let Err(error) = validate_identifier("plugin name", &name) {
        return emit_plugin_error("remove", json_output, &error, 1);
    }

    let home = match plugin_home() {
        Ok(home) => home,
        Err(error) => return emit_plugin_error("remove", json_output, &error, 1),
    };
    let mut store = match load_store(&home) {
        Ok(store) => store,
        Err(error) => return emit_plugin_error("remove", json_output, &error, 1),
    };

    let Some(removed) = store.plugins.remove(&name) else {
        return emit_plugin_error(
            "remove",
            json_output,
            &format!("plugin `{name}` is not installed"),
            1,
        );
    };
    if let Err(error) = save_store_atomic(&home, &store) {
        return emit_plugin_error("remove", json_output, &error, 1);
    }

    let plugin_dir = home.join(&name);
    if plugin_dir.exists() {
        if let Err(error) = fs::remove_dir_all(&plugin_dir) {
            return emit_plugin_error(
                "remove",
                json_output,
                &format!(
                    "removed manifest entry for `{name}`, but failed deleting {}: {error}",
                    plugin_dir.display()
                ),
                1,
            );
        }
    }

    if json_output {
        println!(
            "{}",
            json!({
                "ok": true,
                "removed": removed.name,
                "tag": removed.tag,
                "plugin_home": home.display().to_string(),
            })
        );
    } else {
        println!("removed {} ({})", removed.name, removed.tag);
    }
    ExitCode::SUCCESS
}

fn cmd_verify(args: &[String]) -> ExitCode {
    let mut filter_name: Option<String> = None;
    let mut json_output = false;
    for arg in args {
        match arg.as_str() {
            "--json" if !json_output => json_output = true,
            a if a.starts_with('-') => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin verify: unexpected option `{a}`");
                return ExitCode::from(2);
            }
            a if filter_name.is_none() => filter_name = Some(a.to_string()),
            a => {
                eprintln!("{}", plugin_usage());
                eprintln!("lmflow plugin verify: unexpected argument `{a}`");
                return ExitCode::from(2);
            }
        }
    }

    let home = match plugin_home() {
        Ok(home) => home,
        Err(error) => return emit_plugin_error("verify", json_output, &error, 1),
    };
    let store = match load_store(&home) {
        Ok(store) => store,
        Err(error) => return emit_plugin_error("verify", json_output, &error, 1),
    };

    let targets: Vec<&InstalledPlugin> = if let Some(name) = &filter_name {
        match store.plugins.get(name) {
            Some(entry) => vec![entry],
            None => {
                return emit_plugin_error(
                    "verify",
                    json_output,
                    &format!("plugin `{name}` is not installed"),
                    1,
                );
            }
        }
    } else {
        store.plugins.values().collect()
    };

    let current_target = host_target();
    let mut all_ok = true;
    let mut results = Vec::new();
    for entry in targets {
        let dir = home.join(&entry.install_dir);
        let outcome = verify_installed_entry(&dir, entry, &current_target);
        match outcome {
            Ok(detail) => {
                results.push(json!({
                    "name": entry.name,
                    "tag": entry.tag,
                    "target": entry.target,
                    "ok": true,
                    "detail": detail,
                }));
                if !json_output {
                    println!("ok: {} ({}) — {detail}", entry.name, entry.tag);
                }
            }
            Err(error) => {
                all_ok = false;
                results.push(json!({
                    "name": entry.name,
                    "tag": entry.tag,
                    "target": entry.target,
                    "ok": false,
                    "error": error,
                }));
                if !json_output {
                    eprintln!("FAIL: {} ({}) — {error}", entry.name, entry.tag);
                }
            }
        }
    }

    if json_output {
        println!(
            "{}",
            json!({
                "ok": all_ok,
                "plugin_home": home.display().to_string(),
                "results": results,
            })
        );
    } else if results.is_empty() {
        println!("no plugins installed in {}", home.display());
    }

    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn verify_installed_entry(
    dir: &Path,
    entry: &InstalledPlugin,
    current_target: &str,
) -> Result<String, String> {
    if !dir.is_dir() {
        return Err(format!(
            "install directory {} does not exist",
            dir.display()
        ));
    }
    let manifest = validate_bundle(dir)?;
    if manifest.name != entry.name {
        return Err(format!(
            "plugin.json name `{}` does not match store entry `{}`",
            manifest.name, entry.name
        ));
    }
    if manifest.kind == "shared_plugin" && manifest.target == current_target {
        let entrypoint = manifest
            .entrypoint
            .as_deref()
            .ok_or_else(|| "missing entrypoint in plugin.json".to_string())?;
        let lib_path = dir.join(entrypoint);
        probe_plugin_abi_isolated(&lib_path)?;
        Ok(format!(
            "ABI v{}/core v{} verified ({})",
            manifest.plugin_abi, manifest.core_abi, entrypoint
        ))
    } else {
        Ok(format!(
            "bundle metadata valid ({}, target={})",
            manifest.kind, manifest.target
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sha256sums_lines_and_rejects_bad_hex() {
        let text = concat!(
            "# release checksums
",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  lmflow-onnx-v0.6.0-linux-x86_64.tar.gz
",
            "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB *lmflow-onnx-v0.6.0-macos-arm64.tar.gz
",
        );
        let parsed = parse_sha256sums(text).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(
            parsed["lmflow-onnx-v0.6.0-linux-x86_64.tar.gz"],
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        );
        assert_eq!(
            parsed["lmflow-onnx-v0.6.0-macos-arm64.tar.gz"],
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        );

        assert!(parse_sha256sums(
            "short  file.tar.gz
"
        )
        .is_err());
        assert!(parse_sha256sums(
            "onlyonefield
"
        )
        .is_err());
    }

    #[test]
    fn rejects_path_traversal_and_escaping_symlinks() {
        assert!(validate_safe_relative_path(Path::new("../escape.so")).is_err());
        assert!(validate_safe_relative_path(Path::new("a/../../escape.so")).is_err());
        assert!(validate_safe_relative_path(Path::new("/etc/passwd")).is_err());
        assert_eq!(
            validate_safe_relative_path(Path::new("./deps/libfoo.so")).unwrap(),
            PathBuf::from("deps/libfoo.so")
        );

        assert!(verify_symlink_stays_inside_root(
            Path::new("deps/libfoo.so"),
            Path::new("libfoo.so.1.2")
        )
        .is_ok());
        assert!(verify_symlink_stays_inside_root(
            Path::new("deps/libfoo.so"),
            Path::new("../libbar.so")
        )
        .is_ok());
        assert!(verify_symlink_stays_inside_root(
            Path::new("deps/libfoo.so"),
            Path::new("../../escape.so")
        )
        .is_err());
        assert!(verify_symlink_stays_inside_root(
            Path::new("deps/libfoo.so"),
            Path::new("/usr/lib/libc.so")
        )
        .is_err());
    }

    #[test]
    fn rejects_tar_gz_path_traversal_entries() {
        use flate2::write::GzEncoder;
        use flate2::Compression;

        let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "lmflow-tar-slip-test-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let archive_path = dir.join("evil.tar.gz");
        {
            let file = File::create(&archive_path).unwrap();
            let enc = GzEncoder::new(file, Compression::default());
            let mut builder = tar::Builder::new(enc);
            let payload = b"owned";
            let mut header = tar::Header::new_gnu();
            header.set_size(payload.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            // Craft a raw header path bypassing tar::Builder's safe append_data check.
            let name_bytes = b"../evil.txt";
            header.as_gnu_mut().unwrap().name[..name_bytes.len()].copy_from_slice(name_bytes);
            header.set_cksum();
            builder.append(&header, &payload[..]).unwrap();
            builder.into_inner().unwrap().finish().unwrap();
        }

        let extract_dest = dir.join("out");
        let err = extract_archive(&archive_path, "evil.tar.gz", &extract_dest).unwrap_err();
        assert!(err.contains("rejected") || err.contains("unsafe"), "{err}");
        assert!(!dir.join("evil.txt").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
