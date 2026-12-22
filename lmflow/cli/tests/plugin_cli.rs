use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::json;
use sha2::{Digest, Sha256};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let nonce = std::process::id() as u64 * 1_000_003 + NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("lmflow-{prefix}-{nonce}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(unix)]
fn host_target() -> String {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "linux-x86_64".to_string(),
        ("linux", "aarch64") => "linux-aarch64".to_string(),
        ("macos", "aarch64") => "macos-arm64".to_string(),
        ("macos", "x86_64") => "macos-x86_64".to_string(),
        ("windows", "x86_64") => "windows-x86_64".to_string(),
        ("windows", "aarch64") => "windows-arm64".to_string(),
        (os, arch) => format!("{os}-{arch}"),
    }
}

fn sha256_file(path: &Path) -> String {
    let bytes = fs::read(path).unwrap();
    let digest = Sha256::digest(&bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[cfg(unix)]
fn compile_c_plugin(dir: &Path, lib_name: &str, kernel_name: &str, plugin_abi: u32) -> PathBuf {
    let src_path = dir.join(format!("{lib_name}.c"));
    let out_path = dir.join(lib_name);
    let source = format!(
        "#include \"lmflow/flow.h\"\n\
         #include \"lmflow/plugin.h\"\n\
         static LMFlowStatus process(void *self, LMFlowContext *ctx) {{ (void)self; (void)ctx; return LMFLOW_OK; }}\n\
         static LMFlowKernelVTable vtable = {{ NULL, NULL, NULL, NULL, process, NULL, NULL, NULL }};\n\
         uint32_t lmflow_kernel_plugin_abi_version(void) {{ return {plugin_abi}u; }}\n\
         uint32_t lmflow_kernel_plugin_core_abi_version(void) {{ return LMFLOW_ABI_VERSION; }}\n\
         LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {{\n\
           if (api == NULL || api->struct_size < sizeof(*api)) return LMFLOW_ERR_ABI;\n\
           return api->register_kernel(\"{kernel_name}\", &vtable, NULL, LMFLOW_KERNEL_LANGUAGE_C);\n\
         }}\n"
    );
    fs::write(&src_path, source).unwrap();
    let include = Path::new(env!("CARGO_MANIFEST_DIR")).join("../include");
    let status = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .arg("-shared")
        .arg("-fPIC")
        .arg("-std=c11")
        .arg(&src_path)
        .arg(format!("-I{}", include.display()))
        .arg("-o")
        .arg(&out_path)
        .status()
        .expect("system C compiler required");
    assert!(status.success(), "failed compiling test plugin C DSO");
    out_path
}

#[cfg(unix)]
fn build_tar_gz_bundle(
    out_path: &Path,
    stem: &str,
    manifest: &serde_json::Value,
    files: &[(&str, &[u8])],
) {
    let file = File::create(out_path).unwrap();
    let enc = GzEncoder::new(file, Compression::default());
    let mut builder = tar::Builder::new(enc);

    let manifest_bytes = serde_json::to_vec_pretty(manifest).unwrap();
    let mut header = tar::Header::new_gnu();
    header.set_size(manifest_bytes.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    builder
        .append_data(
            &mut header,
            format!("{stem}/plugin.json"),
            &manifest_bytes[..],
        )
        .unwrap();

    for (rel, data) in files {
        let mut h = tar::Header::new_gnu();
        h.set_size(data.len() as u64);
        h.set_mode(0o755);
        h.set_cksum();
        builder
            .append_data(&mut h, format!("{stem}/{rel}"), *data)
            .unwrap();
    }
    builder.into_inner().unwrap().finish().unwrap();
}

fn build_zip_bundle(
    out_path: &Path,
    stem: &str,
    manifest: &serde_json::Value,
    files: &[(&str, &[u8])],
) {
    let file = File::create(out_path).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);

    let manifest_bytes = serde_json::to_vec_pretty(manifest).unwrap();
    writer
        .start_file(format!("{stem}/plugin.json"), options)
        .unwrap();
    writer.write_all(&manifest_bytes).unwrap();

    for (rel, data) in files {
        writer.start_file(format!("{stem}/{rel}"), options).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap();
}

#[cfg(unix)]
#[test]
fn plugin_cli_full_lifecycle_search_install_discover_verify_remove() {
    let work = temp_dir("plugin-cli-e2e");
    let home = work.join("plugin-home");
    let build_dir = work.join("build");
    fs::create_dir_all(&build_dir).unwrap();

    let target = host_target();
    let lib_name = if cfg!(target_os = "macos") {
        "liblmflow_demo.dylib"
    } else {
        "liblmflow_demo.so"
    };
    let good_dso = compile_c_plugin(&build_dir, lib_name, "DemoInstalledKernel", 3);
    let good_bytes = fs::read(&good_dso).unwrap();

    let stem = format!("demo-plugin-v1.0.0-{target}");
    let archive_name = format!("{stem}.tar.gz");
    let archive_path = work.join(&archive_name);
    let manifest = json!({
        "schema_version": 1,
        "name": "demo-plugin",
        "version": "1.0.0",
        "tag": "v1.0.0",
        "target": target,
        "kind": "shared_plugin",
        "core_abi": 6,
        "plugin_abi": 3,
        "entrypoint": lib_name,
        "kernels": ["DemoInstalledKernel"],
        "license": "Apache-2.0",
        "description": "End-to-end test plugin"
    });
    build_tar_gz_bundle(&archive_path, &stem, &manifest, &[(lib_name, &good_bytes)]);
    let archive_sha = sha256_file(&archive_path);
    let archive_bytes = fs::read(&archive_path).unwrap();

    let bad_lib = if cfg!(target_os = "macos") {
        "liblmflow_bad.dylib"
    } else {
        "liblmflow_bad.so"
    };
    let bad_dso = compile_c_plugin(&build_dir, bad_lib, "BadAbiKernel", 2);
    let bad_bytes = fs::read(&bad_dso).unwrap();
    let bad_archive_path = work.join("bad-plugin-v1.0.0.tar.gz");
    let bad_manifest = json!({
        "schema_version": 1,
        "name": "bad-plugin",
        "version": "1.0.0",
        "tag": "v1.0.0",
        "target": target,
        "kind": "shared_plugin",
        "core_abi": 6,
        "plugin_abi": 3,
        "entrypoint": bad_lib,
        "kernels": ["BadAbiKernel"]
    });
    build_tar_gz_bundle(
        &bad_archive_path,
        "bad-plugin-v1.0.0",
        &bad_manifest,
        &[(bad_lib, &bad_bytes)],
    );
    let bad_sha = sha256_file(&bad_archive_path);
    let bad_archive_bytes = fs::read(&bad_archive_path).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let catalog = json!({
        "schema_version": 1,
        "core_abi": 6,
        "plugin_abi": 3,
        "plugins": [
            {
                "name": "demo-plugin",
                "repo": "lmflow-ai/demo-plugin",
                "description": "Demo vision inference plugin",
                "license": "Apache-2.0",
                "latest": "v1.0.0",
                "kernels": ["DemoInstalledKernel"],
                "releases": {
                    "v1.0.0": {
                        "core_abi": 6,
                        "plugin_abi": 3,
                        "targets": {
                            &target: {
                                "kind": "shared_plugin",
                                "url": format!("{base_url}/archives/good.tar.gz"),
                                "sha256": archive_sha
                            }
                        }
                    }
                }
            },
            {
                "name": "tampered-plugin",
                "repo": "lmflow-ai/demo-plugin",
                "description": "Plugin with wrong digest",
                "latest": "v1.0.0",
                "kernels": ["TamperedKernel"],
                "releases": {
                    "v1.0.0": {
                        "core_abi": 6,
                        "plugin_abi": 3,
                        "targets": {
                            &target: {
                                "kind": "shared_plugin",
                                "url": format!("{base_url}/archives/good.tar.gz"),
                                "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                            }
                        }
                    }
                }
            },
            {
                "name": "bad-plugin",
                "repo": "lmflow-ai/bad-plugin",
                "description": "Plugin with ABI v2 DSO",
                "latest": "v1.0.0",
                "kernels": ["BadAbiKernel"],
                "releases": {
                    "v1.0.0": {
                        "core_abi": 6,
                        "plugin_abi": 3,
                        "targets": {
                            &target: {
                                "kind": "shared_plugin",
                                "url": format!("{base_url}/archives/bad.tar.gz"),
                                "sha256": bad_sha
                            }
                        }
                    }
                }
            }
        ]
    });

    let mut routes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    routes.insert(
        "/plugins.json".to_string(),
        serde_json::to_vec(&catalog).unwrap(),
    );
    routes.insert("/archives/good.tar.gz".to_string(), archive_bytes.clone());
    routes.insert("/archives/bad.tar.gz".to_string(), bad_archive_bytes);
    routes.insert(
        format!("/lmflow-ai/demo-plugin/releases/download/v1.0.0/{archive_name}"),
        archive_bytes,
    );
    routes.insert(
        "/lmflow-ai/demo-plugin/releases/download/v1.0.0/SHA256SUMS.txt".to_string(),
        format!("{archive_sha}  {archive_name}\n").into_bytes(),
    );

    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        while !stop_flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mut req = [0u8; 4096];
                    let n = stream.read(&mut req).unwrap_or(0);
                    let text = String::from_utf8_lossy(&req[..n]);
                    let path = text
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("/")
                        .to_string();
                    if let Some(body) = routes.get(&path) {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                    } else {
                        let header = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
                        let _ = stream.write_all(header.as_bytes());
                    }
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let registry_url = format!("{base_url}/plugins.json");
    let exe = env!("CARGO_BIN_EXE_lmflow");

    // 1. Search catalog
    let out = Command::new(exe)
        .args([
            "plugin",
            "search",
            "vision",
            "--registry",
            &registry_url,
            "--json",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["ok"], true);
    assert_eq!(val["plugins"].as_array().unwrap().len(), 1);
    assert_eq!(val["plugins"][0]["name"], "demo-plugin");
    assert_eq!(val["plugins"][0]["host_supported"], true);

    // 2. Tampered SHA-256 fails closed
    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            "tampered-plugin",
            "--registry",
            &registry_url,
            "--json",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["ok"], false);
    assert!(val["error"].as_str().unwrap().contains("SHA-256 mismatch"));

    // 3. Incompatible ABI v2 DSO fails closed via isolated ABI probe
    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            "bad-plugin",
            "--registry",
            &registry_url,
            "--json",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["ok"], false);
    assert!(val["error"].as_str().unwrap().contains("ABI"));

    // 4. Install valid plugin from registry
    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            "demo-plugin",
            "--registry",
            &registry_url,
            "--json",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["ok"], true);
    assert_eq!(val["plugin"]["name"], "demo-plugin");
    assert_eq!(val["plugin"]["sha256"], archive_sha);

    // 5. Duplicate install without --force fails; with --force succeeds
    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            "demo-plugin",
            "--registry",
            &registry_url,
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            "demo-plugin",
            "--registry",
            &registry_url,
            "--force",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");

    // 6. lmflow kernels auto-discovers plugin from LMFLOW_PLUGIN_HOME alone
    let out = Command::new(exe)
        .args(["kernels", "--json", "--contracts"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .env_remove("LMFLOW_KERNEL_PATH")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(val["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k["name"] == "DemoInstalledKernel"));

    // 7. list & verify
    let out = Command::new(exe)
        .args(["plugin", "list", "--json"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["plugins"].as_array().unwrap().len(), 1);
    assert_eq!(val["plugins"][0]["present"], true);

    let out = Command::new(exe)
        .args(["plugin", "verify", "--json"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["ok"], true);

    // 8. Remove plugin -> kernels no longer sees it
    let out = Command::new(exe)
        .args(["plugin", "remove", "demo-plugin", "--json"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let out = Command::new(exe)
        .args(["kernels", "--json"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .env_remove("LMFLOW_KERNEL_PATH")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(!val["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k["name"] == "DemoInstalledKernel"));

    // 9. Direct github:owner/repo@tag install via SHA256SUMS.txt
    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            "github:lmflow-ai/demo-plugin@v1.0.0",
            "--json",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .env("LMFLOW_GITHUB_BASE_URL", &base_url)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        val["plugin"]["source"],
        "github:lmflow-ai/demo-plugin@v1.0.0"
    );

    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn plugin_cli_installs_and_verifies_local_zip_static_bundle() {
    let work = temp_dir("plugin-cli-zip");
    let home = work.join("plugin-home");
    let zip_path = work.join("demo-zip-static.zip");
    let zip_manifest = json!({
        "schema_version": 1,
        "name": "demo-zip-static",
        "version": "0.1.0",
        "tag": "v0.1.0",
        "target": "android-arm64",
        "kind": "static_lib",
        "core_abi": 6,
        "plugin_abi": 3,
        "kernels": ["StaticDemoKernel"]
    });
    build_zip_bundle(
        &zip_path,
        "demo-zip-v0.1.0",
        &zip_manifest,
        &[("lib/libdemo.a", b"!<arch>\n")],
    );
    let zip_sha = sha256_file(&zip_path);
    let exe = env!("CARGO_BIN_EXE_lmflow");

    let out = Command::new(exe)
        .args([
            "plugin",
            "install",
            zip_path.to_str().unwrap(),
            "--sha256",
            &zip_sha,
            "--json",
        ])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["plugin"]["name"], "demo-zip-static");
    assert_eq!(val["plugin"]["kind"], "static_lib");

    let out = Command::new(exe)
        .args(["plugin", "verify", "demo-zip-static", "--json"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["ok"], true);

    let out = Command::new(exe)
        .args(["plugin", "remove", "demo-zip-static", "--json"])
        .env("LMFLOW_PLUGIN_HOME", &home)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let _ = fs::remove_dir_all(&work);
}
