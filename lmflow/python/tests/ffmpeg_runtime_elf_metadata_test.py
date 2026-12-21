#!/usr/bin/env python3
"""Exercise the ELF preflight validator and its fail-closed metadata walks."""

import argparse
import contextlib
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

DT_NULL = 0
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_STRSZ = 10
DT_SYMENT = 11
DT_SONAME = 14
DT_DEBUG = 21
DT_GNU_HASH = 0x6FFFFEF5
DT_VERSYM = 0x6FFFFFF0
DT_VERDEF = 0x6FFFFFFC
PT_LOAD = 1
PT_DYNAMIC = 2
SHN_UNDEF = 0
STV_PROTECTED = 3


class Elf64:
    def __init__(self, path):
        self.path = Path(path)
        self.data = bytearray(self.path.read_bytes())
        if self.data[:6] != b"\x7fELF\x02\x01":
            raise AssertionError(f"{path} is not a little-endian ELF64 file")
        self.phoff = self.u64(32)
        self.phentsize = self.u16(54)
        self.phnum = self.u16(56)
        self.phdrs = []
        for index in range(self.phnum):
            offset = self.phoff + index * self.phentsize
            self.phdrs.append(
                {
                    "index": index,
                    "offset": offset,
                    "type": self.u32(offset),
                    "file_offset": self.u64(offset + 8),
                    "vaddr": self.u64(offset + 16),
                    "filesz": self.u64(offset + 32),
                    "memsz": self.u64(offset + 40),
                }
            )
        dynamic = next((p for p in self.phdrs if p["type"] == PT_DYNAMIC), None)
        if dynamic is None:
            raise AssertionError(f"{path} has no PT_DYNAMIC")
        self.dynamic = []
        offset = dynamic["file_offset"]
        end = offset + dynamic["filesz"]
        while offset + 16 <= end:
            tag, value = struct.unpack_from("<qQ", self.data, offset)
            self.dynamic.append((offset, tag, value))
            if tag == DT_NULL:
                break
            offset += 16
        else:
            raise AssertionError(f"{path} has no DT_NULL")

    def u16(self, offset):
        return struct.unpack_from("<H", self.data, offset)[0]

    def u32(self, offset):
        return struct.unpack_from("<I", self.data, offset)[0]

    def u64(self, offset):
        return struct.unpack_from("<Q", self.data, offset)[0]

    def write16(self, offset, value):
        struct.pack_into("<H", self.data, offset, value)

    def write32(self, offset, value):
        struct.pack_into("<I", self.data, offset, value)

    def write64(self, offset, value):
        struct.pack_into("<Q", self.data, offset, value)

    def dynamic_value(self, tag):
        values = [value for _, entry_tag, value in self.dynamic if entry_tag == tag]
        if len(values) != 1:
            raise AssertionError(f"{self.path}: expected one dynamic tag {tag:#x}")
        return values[0]

    def set_dynamic_value(self, tag, value):
        entries = [offset for offset, entry_tag, _ in self.dynamic if entry_tag == tag]
        if len(entries) != 1:
            raise AssertionError(f"{self.path}: expected one dynamic tag {tag:#x}")
        self.write64(entries[0] + 8, value)

    def vaddr_to_offset(self, address, size=1):
        for segment in self.phdrs:
            if segment["type"] != PT_LOAD or address < segment["vaddr"]:
                continue
            delta = address - segment["vaddr"]
            if delta + size > segment["filesz"]:
                continue
            offset = segment["file_offset"] + delta
            if offset + size > len(self.data):
                continue
            return offset
        raise AssertionError(f"{self.path}: virtual address {address:#x} is unmapped")

    def segment_for_offset(self, offset):
        for segment in self.phdrs:
            start = segment["file_offset"]
            if segment["type"] == PT_LOAD and start <= offset < start + segment["filesz"]:
                return segment
        raise AssertionError(f"{self.path}: file offset {offset:#x} is not in PT_LOAD")

    def string(self, offset):
        start = self.vaddr_to_offset(self.dynamic_value(DT_STRTAB)) + offset
        end = self.data.index(0, start)
        return self.data[start:end].decode()

    def sysv_hash(self):
        address = self.dynamic_value(DT_HASH)
        offset = self.vaddr_to_offset(address, 8)
        buckets = self.u32(offset)
        chains = self.u32(offset + 4)
        return offset, buckets, chains

    def gnu_hash(self):
        address = self.dynamic_value(DT_GNU_HASH)
        offset = self.vaddr_to_offset(address, 16)
        buckets = self.u32(offset)
        symbol_offset = self.u32(offset + 4)
        bloom_size = self.u32(offset + 8)
        bloom_bytes = bloom_size * 8
        buckets_offset = offset + 16 + bloom_bytes
        chains_offset = buckets_offset + buckets * 4
        return offset, buckets, symbol_offset, buckets_offset, chains_offset

    def symbols(self):
        if any(tag == DT_HASH for _, tag, _ in self.dynamic):
            count = self.sysv_hash()[2]
        else:
            _, _, symbol_offset, _, chains_offset = self.gnu_hash()
            max_index = symbol_offset - 1
            for bucket in range(self.gnu_hash()[1]):
                index = self.u32(self.gnu_hash()[3] + bucket * 4)
                while index:
                    chain_index = index - symbol_offset
                    hash_value = self.u32(chains_offset + chain_index * 4)
                    max_index = max(max_index, index)
                    if hash_value & 1:
                        break
                    index += 1
            count = max_index + 1
        symtab = self.vaddr_to_offset(self.dynamic_value(DT_SYMTAB), count * 24)
        return symtab, count

    def find_defined_symbol(self, name=None):
        symtab, count = self.symbols()
        for index in range(count):
            offset = symtab + index * 24
            name_offset = self.u32(offset)
            section = self.u16(offset + 6)
            if section == SHN_UNDEF or name_offset == 0:
                continue
            symbol_name = self.string(name_offset)
            if name is None or symbol_name == name:
                return index, offset, symbol_name
        raise AssertionError(f"{self.path}: symbol {name!r} was not found")

    def save(self):
        self.path.write_bytes(self.data)


@contextlib.contextmanager
def mutated(source, mutator):
    with tempfile.TemporaryDirectory(prefix="lmflow-elf-test-") as directory:
        target = Path(directory) / Path(source).name
        shutil.copyfile(source, target)
        elf = Elf64(target)
        mutator(elf)
        elf.save()
        yield target


def run(exe, arguments, success, contains=None):
    result = subprocess.run([str(exe), *map(str, arguments)], text=True, capture_output=True)
    output = result.stdout + result.stderr
    if (result.returncode == 0) != success:
        raise AssertionError(
            f"unexpected exit {result.returncode} for {arguments}: {output.strip()}"
        )
    if contains is not None and contains not in output:
        raise AssertionError(f"missing {contains!r} in output for {arguments}: {output.strip()}")


def validate(exe, path, host=None, success=True, contains=None):
    soname = Path(path).name
    if host is None:
        arguments = ["validate", path, soname]
    else:
        arguments = ["preload", host, "validate", path, soname]
    run(exe, arguments, success, contains)


def expect_mutation(exe, source, mutator, error):
    with mutated(source, mutator) as path:
        validate(exe, path, success=False, contains=error)


def mutate_sysv_bucket(elf):
    offset, _, chains = elf.sysv_hash()
    elf.write32(offset + 8, chains)


def mutate_sysv_chain(elf):
    offset, buckets, chains = elf.sysv_hash()
    for bucket in range(buckets):
        index = elf.u32(offset + 8 + bucket * 4)
        if index:
            elf.write32(offset + 8 + buckets * 4 + index * 4, chains)
            return
    raise AssertionError(f"{elf.path}: SysV table has no nonempty bucket")


def mutate_sysv_chain_past_odd_index(elf):
    offset, buckets, chains = elf.sysv_hash()
    # Pick an unused odd symbol index so the chain walks bucket -> index -> odd -> OOB.
    # A validator confusing SysV DT_HASH with GNU hash stops at (odd & 1) and misses OOB.
    bucket_heads = {
        elf.u32(offset + 8 + b * 4)
        for b in range(buckets)
        if elf.u32(offset + 8 + b * 4) != 0
    }
    odd_hop = next(
        (idx for idx in range(1, chains, 2) if idx not in bucket_heads),
        None,
    )
    if odd_hop is None:
        raise AssertionError(f"{elf.path}: no spare odd symbol index in SysV table")
    for bucket in range(buckets):
        index = elf.u32(offset + 8 + bucket * 4)
        if index and index != odd_hop:
            elf.write32(offset + 8 + buckets * 4 + index * 4, odd_hop)
            elf.write32(offset + 8 + buckets * 4 + odd_hop * 4, chains)
            return
    raise AssertionError(f"{elf.path}: SysV table has no nonempty bucket")


def mutate_gnu_bucket(elf):
    _, _, _, buckets_offset, _ = elf.gnu_hash()
    elf.write32(buckets_offset, 0xFFFFFF00)


def mutate_gnu_bloom_count(elf):
    offset, _, _, _, _ = elf.gnu_hash()
    elf.write32(offset + 8, 0)


def mutate_gnu_unterminated(elf):
    _, _, _, _, chains_offset = elf.gnu_hash()
    segment = elf.segment_for_offset(chains_offset)
    end = segment["file_offset"] + segment["filesz"]
    for offset in range(chains_offset, end - 3, 4):
        elf.write32(offset, elf.u32(offset) & ~1)


def mutate_bad_string(elf):
    _, symbol_offset, _ = elf.find_defined_symbol()
    elf.write32(symbol_offset, elf.dynamic_value(DT_STRSZ))


def mutate_bad_version_index(elf):
    index, _, _ = elf.find_defined_symbol("lmflow_elf_versioned_probe")
    versym = elf.vaddr_to_offset(elf.dynamic_value(DT_VERSYM))
    elf.write16(versym + index * 2, 0x7FFF)


def mutate_unversioned(elf):
    versym = elf.vaddr_to_offset(elf.dynamic_value(DT_VERSYM))
    _, count = elf.symbols()
    for index in range(count):
        elf.write16(versym + index * 2, 1)


def mutate_bad_version_definition(elf):
    verdef = elf.vaddr_to_offset(elf.dynamic_value(DT_VERDEF))
    elf.write32(verdef + 16, 0xFFFFFFFF)


def mutate_missing_versym(elf):
    entries = [offset for offset, tag, _ in elf.dynamic if tag == DT_VERSYM]
    if len(entries) != 1:
        raise AssertionError(f"{elf.path}: expected one DT_VERSYM tag")
    elf.write64(entries[0], DT_DEBUG)


def mutate_unaligned_symtab(elf):
    elf.set_dynamic_value(DT_SYMTAB, elf.dynamic_value(DT_SYMTAB) + 1)


def mutate_unaligned_hash(elf):
    elf.set_dynamic_value(DT_HASH, elf.dynamic_value(DT_HASH) + 1)


def mutate_unaligned_gnu_hash(elf):
    elf.set_dynamic_value(DT_GNU_HASH, elf.dynamic_value(DT_GNU_HASH) + 1)


def mutate_unaligned_dynamic(elf):
    dynamic = next(p for p in elf.phdrs if p["type"] == PT_DYNAMIC)
    elf.write64(dynamic["offset"] + 8, dynamic["file_offset"] + 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("elf_test", type=Path)
    parser.add_argument("gnu", type=Path)
    parser.add_argument("sysv", type=Path)
    parser.add_argument("both", type=Path)
    parser.add_argument("version_a", type=Path)
    parser.add_argument("version_b", type=Path)
    parser.add_argument("version_a_copy", type=Path)
    parser.add_argument("unversioned", type=Path)
    parser.add_argument("absolute_same", type=Path)
    parser.add_argument("absolute_different", type=Path)
    parser.add_argument("protected_host", type=Path)
    parser.add_argument("protected_candidate", type=Path)
    parser.add_argument("protected_consumer", type=Path)
    args = parser.parse_args()

    for fixture in (args.gnu, args.sysv, args.both):
        validate(args.elf_test, fixture)

    expect_mutation(args.elf_test, args.sysv, mutate_sysv_bucket, "invalid symbol index")
    expect_mutation(args.elf_test, args.sysv, mutate_sysv_chain, "invalid symbol index")
    expect_mutation(
        args.elf_test, args.sysv, mutate_sysv_chain_past_odd_index, "invalid symbol index"
    )
    expect_mutation(args.elf_test, args.gnu, mutate_gnu_bucket, "GNU hash chain is out of bounds")
    expect_mutation(args.elf_test, args.gnu, mutate_gnu_bloom_count, "GNU hash table is malformed")
    expect_mutation(args.elf_test, args.gnu, mutate_gnu_unterminated, "unterminated chain")
    expect_mutation(args.elf_test, args.both, mutate_bad_string, "dynamic string table is malformed")
    expect_mutation(args.elf_test, args.version_a, mutate_bad_version_index, "symbol version table is malformed")
    expect_mutation(args.elf_test, args.version_a, mutate_bad_version_definition, "version definition table")
    expect_mutation(args.elf_test, args.version_a, mutate_missing_versym,
                    "dynamic symbol table is incomplete or unsupported")
    expect_mutation(args.elf_test, args.both, mutate_unaligned_symtab, "out of bounds or unaligned")
    expect_mutation(args.elf_test, args.both, mutate_unaligned_hash, "out of bounds or unaligned")
    expect_mutation(args.elf_test, args.gnu, mutate_unaligned_gnu_hash, "out of bounds or unaligned")
    expect_mutation(args.elf_test, args.gnu, mutate_unaligned_dynamic, "dynamic segment is missing or malformed")

    # Exact-version lookup must agree with the loader's relocation binding.
    validate(args.elf_test, args.version_a)
    validate(args.elf_test, args.version_b)
    validate(args.elf_test, args.version_a_copy)
    # Use a distinct object with the same SONAME/version: loading the exact same
    # file twice is deduplicated by the loader and cannot demonstrate interposition.
    validate(args.elf_test, args.version_a_copy, host=args.version_a, success=False,
             contains="host FFmpeg symbol 'lmflow_elf_versioned_calls'")
    validate(args.elf_test, args.version_b, host=args.version_a)
    run(args.elf_test,
        ["reject-before-load", args.version_a, args.version_a_copy,
         "lmflow_elf_versioned_calls"], True)
    run(args.elf_test,
        ["bind", args.version_a, args.version_b, "LMFLOW_ELF_A", "LMFLOW_ELF_B", 0, 1], True)
    # Negative control: direct dlopen binds the same-version host symbol, which
    # is precisely the constructor-time side effect preflight must prevent.
    run(args.elf_test,
        ["bind", args.version_a, args.version_a_copy, "LMFLOW_ELF_A", "LMFLOW_ELF_A", 1, 0], True)

    # A versioned reference can fall back to an unversioned host definition, and
    # an unversioned reference can bind to a hidden versioned host definition.
    # Exact-version dlvsym alone misses both constructor-time interposition paths.
    validate(args.elf_test, args.unversioned)
    run(args.elf_test,
        ["reject-before-load", args.version_a, args.unversioned, "*"], True)
    run(args.elf_test,
        ["reject-before-load", args.unversioned, args.version_a, "*", ""], True)
    run(args.elf_test,
        ["bind", args.unversioned, args.version_a, "", "LMFLOW_ELF_A", 1, 0], True)
    run(args.elf_test,
        ["bind", args.version_a, args.unversioned, "LMFLOW_ELF_A", "", 1, 0], True)

    # Absolute exports cannot be attributed with dladdr. Equal st_value values
    # are safe whether or not the object is already loaded; differing values
    # are conflicts.
    validate(args.elf_test, args.absolute_same)
    validate(args.elf_test, args.absolute_same, host=args.absolute_same)
    validate(args.elf_test, args.absolute_same, host=args.absolute_different,
             success=False, contains="host FFmpeg symbol 'lmflow_elf_absolute'")
    validate(args.elf_test, args.absolute_different, host=args.absolute_same,
             success=False, contains="host FFmpeg symbol 'lmflow_elf_absolute'")

    # Protected definitions are preemptible by dependent DSOs even though
    # references inside the defining object bind locally. Verify both binding
    # directions and that preflight rejects the conflicting host definition
    # before the candidate constructor can run.
    protected_candidate = Elf64(args.protected_candidate)
    _, symbol_offset, _ = protected_candidate.find_defined_symbol(
        "lmflow_elf_protected_probe")
    visibility = protected_candidate.data[symbol_offset + 5] & 0x3
    if visibility != STV_PROTECTED:
        raise AssertionError(
            f"{args.protected_candidate}: protected probe has visibility {visibility}")
    validate(args.elf_test, args.protected_candidate)
    run(args.elf_test,
        ["protected-conflict", args.protected_host, args.protected_candidate], True)
    run(args.elf_test,
        ["bind-protected", args.protected_host, args.protected_candidate,
         args.protected_consumer, 0, 1, 1, 1], True)
    print("ELF metadata, version, relocation, SHN_ABS, and STV_PROTECTED checks passed")


if __name__ == "__main__":
    main()
