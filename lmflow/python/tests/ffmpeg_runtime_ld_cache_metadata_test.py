#!/usr/bin/env python3
"""Regression tests for the bounded glibc ld.so.cache preflight lookup."""

from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


def run(command, expected=0):
    result = subprocess.run(
        [str(part) for part in command],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if result.returncode != expected:
        raise AssertionError(
            "command failed (expected {}, got {}): {}\nstdout:{}\nstderr:{}".format(
                expected, result.returncode, command, result.stdout, result.stderr
            )
        )
    return result.stdout.strip()


def expect_rejected(cli, name, cache, data, label):
    cache.write_bytes(data)
    run([cli, "find", name, cache], expected=2)
    print("rejected malformed cache: " + label)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: ffmpeg_runtime_ld_cache_metadata_test.py <test-cli> <fixture-dso>"
        )
    cli = Path(sys.argv[1]).resolve()
    fixture = Path(sys.argv[2]).resolve()
    ldconfig = shutil.which("ldconfig") or shutil.which("ldconfig.real")
    if ldconfig is None:
        raise SystemExit("ldconfig is required for loader-cache regressions")

    soname = "liblmflow_ffmpeg_runtime_cache_fixture.so.1"
    with tempfile.TemporaryDirectory(prefix="lmflow-ld-cache-") as temporary:
        root = Path(temporary)
        libdir = root / "custom-lib"
        libdir.mkdir()
        library = libdir / soname
        shutil.copyfile(str(fixture), str(library))
        conf = root / "ld.so.conf"
        conf.write_text(str(libdir) + "\n", encoding="utf-8")

        for cache_format in ("new", "old", "compat"):
            cache = root / ("ld.so.cache." + cache_format)
            run(
                [
                    ldconfig,
                    "-C",
                    cache,
                    "-f",
                    conf,
                    "-X",
                    "-c",
                    cache_format,
                ]
            )
            found = Path(run([cli, "find", soname, cache]))
            if found.resolve() != library.resolve():
                raise AssertionError(
                    "{} cache resolved {} instead of {}".format(
                        cache_format, found, library
                    )
                )
            run([cli, "missing", "liblmflow_cache_does_not_exist.so", cache])
            print("validated {} loader cache".format(cache_format))

        new_cache = root / "ld.so.cache.new"
        new_data = new_cache.read_bytes()
        expect_rejected(
            cli, soname, new_cache, bytearray(new_data[:32]), "truncated header"
        )

        data = bytearray(new_data)
        data[0] ^= 0xFF
        expect_rejected(cli, soname, new_cache, data, "bad magic")

        data = bytearray(new_data)
        struct.pack_into("<I", data, 20, 0xFFFFFFFF)
        expect_rejected(cli, soname, new_cache, data, "new entry count")

        data = bytearray(new_data)
        struct.pack_into("<I", data, 24, 0xFFFFFFFF)
        expect_rejected(cli, soname, new_cache, data, "new string table size")

        data = bytearray(new_data)
        data[28] = 1
        expect_rejected(cli, soname, new_cache, data, "foreign byte order")

        entry_count = struct.unpack_from("<I", new_data, 20)[0]
        data = bytearray(new_data)
        for index in range(entry_count):
            struct.pack_into("<I", data, 48 + index * 24 + 4, 0xFFFFFFFF)
        expect_rejected(cli, soname, new_cache, data, "bad key offsets")

        data = bytearray(new_data)
        for index in range(entry_count):
            struct.pack_into("<I", data, 48 + index * 24 + 8, 0xFFFFFFFF)
        expect_rejected(cli, soname, new_cache, data, "bad value offsets")

        old_cache = root / "ld.so.cache.old"
        data = bytearray(old_cache.read_bytes())
        struct.pack_into("<I", data, 12, 0xFFFFFFFF)
        expect_rejected(cli, soname, old_cache, data, "old entry count")

    system_cache = Path("/etc/ld.so.cache")
    if system_cache.is_file():
        found = Path(run([cli, "find", "libm.so.6", system_cache]))
        if not found.is_file():
            raise AssertionError("system cache returned a missing path: " + str(found))
        print("validated system loader cache entry: " + str(found))

    print("ffmpeg_runtime_ld_cache_metadata_test: passed")


if __name__ == "__main__":
    main()
