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

        # Multilib regression: a foreign-ABI entry (bits 8..15 altered) must be skipped
        # in favor of the host-ABI entry, and a cache with only foreign-ABI entries rejected.
        entry_count = struct.unpack_from("<I", new_data, 20)[0]
        if entry_count >= 1:
            host_flags = struct.unpack_from("<i", new_data, 48)[0]
            foreign_arch = 0x0000 if (host_flags & 0xFF00) != 0 else 0x0300
            foreign_flags = (host_flags & 0x00FF) | foreign_arch

            # Cache containing only a foreign-arch entry must not match.
            foreign_only = bytearray(new_data)
            for index in range(entry_count):
                struct.pack_into("<i", foreign_only, 48 + index * 24, foreign_flags)
            expect_rejected(cli, soname, new_cache, foreign_only, "foreign arch flags only")

            # Synthetic new-format cache with foreign-arch entry BEFORE host-arch entry.
            key_bytes = soname.encode("utf-8") + b"\x00"
            bad_val = b"/nonexistent/wrong-arch/" + key_bytes
            good_val = str(library).encode("utf-8") + b"\x00"
            strtab = key_bytes + bad_val + good_val
            header = bytearray(48)
            header[0:20] = b"glibc-ld.so.cache1.1"
            struct.pack_into("<II", header, 20, 2, len(strtab))
            header[28] = 2 if sys.byteorder == "little" else 3
            # Exact 24-byte glibc file_entry_new layout: (int32 flags, uint32 key, uint32 value, uint32 osversion, uint64 hwcap).
            entries = bytearray(2 * 24)
            key_off = 48 + 2 * 24
            bad_off = key_off + len(key_bytes)
            good_off = bad_off + len(bad_val)
            struct.pack_into("<iIIIQ", entries, 0, foreign_flags, key_off, bad_off, 0, 0)
            struct.pack_into("<iIIIQ", entries, 24, host_flags, key_off, good_off, 0, 0)
            multilib_cache = root / "ld.so.cache.multilib"
            multilib_cache.write_bytes(bytes(header) + bytes(entries) + strtab)
            found = Path(run([cli, "find", soname, multilib_cache]))
            if found.resolve() != library.resolve():
                raise AssertionError(
                    "multilib cache resolved {} instead of {}".format(found, library)
                )
            print("validated multilib arch-flag filtering")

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
