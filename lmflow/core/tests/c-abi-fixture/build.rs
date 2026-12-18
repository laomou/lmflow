use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(command: &mut Command, description: &str) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("failed to execute {description}: {error}"));
    assert!(status.success(), "{description} failed with {status}");
}

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let include = root.join("../../../include");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("fixture.o");
    let archive = out.join("liblmflow_c_abi_fixture.a");
    let target = env::var("TARGET").unwrap();

    println!("cargo:rerun-if-changed=fixture.c");
    println!(
        "cargo:rerun-if-changed={}",
        include.join("lmflow/flow.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        include.join("lmflow/plugin.h").display()
    );
    println!("cargo:rerun-if-env-changed=CC");

    if target.contains("msvc") {
        // A developer shell with the MSVC toolchain on PATH supplies INCLUDE/LIB.
        // Cargo test users on Windows must run from that shell, as for any native crate.
        let cl = env::var_os("CC").unwrap_or_else(|| "cl.exe".into());
        run(
            Command::new(cl)
                .args(["/nologo", "/std:c11", "/W4", "/c"])
                .arg(root.join("fixture.c"))
                .arg(format!("/I{}", include.display()))
                .arg(format!("/Fo{}", object.display()))
                .arg(format!("/Fd{}", out.join("fixture.pdb").display())),
            "MSVC C compilation",
        );
        let lib = env::var_os("AR").unwrap_or_else(|| "lib.exe".into());
        run(
            Command::new(lib)
                .arg("/NOLOGO")
                .arg(format!("/OUT:{}", archive.display()))
                .arg(&object),
            "MSVC static archive",
        );
    } else {
        let cc = env::var_os("CC").unwrap_or_else(|| "cc".into());
        run(
            Command::new(cc)
                .args(["-std=c11", "-Wall", "-Wextra", "-fPIC", "-c"])
                .arg(root.join("fixture.c"))
                .arg(format!("-I{}", include.display()))
                .arg("-o")
                .arg(&object),
            "C compilation",
        );
        let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
        run(
            Command::new(ar).arg("crs").arg(&archive).arg(&object),
            "C static archive",
        );
    }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=lmflow_c_abi_fixture");
}
