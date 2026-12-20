#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <features.h>
#endif

#if defined(__linux__) && defined(__GLIBC__)

#include "ffmpeg_runtime_elf.h"

#include <dlfcn.h>
#include <elf.h>
#include <link.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lmflow::ffmpeg_runtime::detail {
namespace {

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) *error = message;
  return false;
}

bool SameFile(const std::string& left, const std::string& right) {
  struct stat left_stat {};
  struct stat right_stat {};
  return ::stat(left.c_str(), &left_stat) == 0 &&
         ::stat(right.c_str(), &right_stat) == 0 &&
         left_stat.st_dev == right_stat.st_dev &&
         left_stat.st_ino == right_stat.st_ino;
}

std::string HostSymbolConflictError(const char* name, void* host_symbol) {
  Dl_info host_info{};
  ::dladdr(host_symbol, &host_info);
  return std::string("host FFmpeg symbol '") + name +
         "' conflicts with the selected runtime library (" +
         (host_info.dli_fname != nullptr ? host_info.dli_fname
                                         : "unknown host object") +
         "); cannot safely disable RTLD_DEEPBIND while allocator or "
         "sanitizer interposition is active";
}

class MappedElf {
 public:
  MappedElf(const std::string& path, std::string* error) : path_(path) {
    if (!Map(error)) valid_ = false;
  }

  ~MappedElf() {
    if (mapping_ != MAP_FAILED) ::munmap(mapping_, size_);
  }

  MappedElf(const MappedElf&) = delete;
  MappedElf& operator=(const MappedElf&) = delete;

  bool valid() const { return valid_; }
  const std::vector<ElfW(Phdr)>& program_headers() const {
    return program_headers_;
  }
  const unsigned char* mapping() const {
    return static_cast<const unsigned char*>(mapping_);
  }

  bool Read(size_t offset, size_t size, const void** result) const {
    if (offset > size_ || size > size_ - offset) return false;
    *result = static_cast<const unsigned char*>(mapping_) + offset;
    return true;
  }

  bool VaddrToOffset(ElfW(Addr) address, size_t size, size_t* offset,
                     size_t* available = nullptr) const {
    for (const ElfW(Phdr) & segment : program_headers_) {
      if (segment.p_type != PT_LOAD || address < segment.p_vaddr) continue;
      const ElfW(Addr) delta = address - segment.p_vaddr;
      if (delta > segment.p_filesz || size > segment.p_filesz - delta) {
        continue;
      }
      if (segment.p_offset > size_ || delta > size_ - segment.p_offset) {
        continue;
      }
      const size_t file_offset = segment.p_offset + static_cast<size_t>(delta);
      if (file_offset > size_ || size > size_ - file_offset) continue;
      *offset = file_offset;
      if (available != nullptr) {
        *available = static_cast<size_t>(segment.p_filesz - delta);
      }
      return true;
    }
    return false;
  }

 private:
  bool Map(std::string* error) {
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      return Fail(error, "could not open ELF file: " +
                             std::string(std::strerror(errno)));
    }
    struct stat file_stat {};
    if (::fstat(fd, &file_stat) != 0) {
      const int saved_errno = errno;
      ::close(fd);
      return Fail(error, "could not stat ELF file: " +
                             std::string(std::strerror(saved_errno)));
    }
    if (!S_ISREG(file_stat.st_mode) || file_stat.st_size < 0 ||
        static_cast<uint64_t>(file_stat.st_size) >
            std::numeric_limits<size_t>::max()) {
      ::close(fd);
      return Fail(error, "ELF input is not a supported regular file");
    }
    size_ = static_cast<size_t>(file_stat.st_size);
    if (size_ < sizeof(ElfW(Ehdr))) {
      ::close(fd);
      return Fail(error, "ELF file is too small");
    }
    mapping_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int mapped_errno = errno;
    ::close(fd);
    if (mapping_ == MAP_FAILED) {
      return Fail(error, "could not map ELF file: " +
                             std::string(std::strerror(mapped_errno)));
    }

    const void* header_data = nullptr;
    if (!Read(0, sizeof(ElfW(Ehdr)), &header_data)) {
      return Fail(error, "could not read ELF header");
    }
    std::memcpy(&header_, header_data, sizeof(header_));
    if (std::memcmp(header_.e_ident, ELFMAG, SELFMAG) != 0 ||
#if __SIZEOF_POINTER__ == 8
        header_.e_ident[EI_CLASS] != ELFCLASS64 ||
#else
        header_.e_ident[EI_CLASS] != ELFCLASS32 ||
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        header_.e_ident[EI_DATA] != ELFDATA2LSB ||
#else
        header_.e_ident[EI_DATA] != ELFDATA2MSB ||
#endif
        header_.e_ident[EI_VERSION] != EV_CURRENT ||
        header_.e_version != EV_CURRENT || header_.e_type != ET_DYN ||
        header_.e_ehsize != sizeof(ElfW(Ehdr)) ||
        header_.e_phentsize != sizeof(ElfW(Phdr)) ||
        header_.e_phnum == PN_XNUM) {
      return Fail(error, "ELF header is malformed or unsupported");
    }
    if (header_.e_phoff > size_ ||
        header_.e_phnum > (size_ - static_cast<size_t>(header_.e_phoff)) /
                              sizeof(ElfW(Phdr))) {
      return Fail(error, "ELF program header table is out of bounds");
    }
    const size_t phdr_bytes =
        static_cast<size_t>(header_.e_phnum) * sizeof(ElfW(Phdr));
    const void* phdr_data = nullptr;
    if (!Read(static_cast<size_t>(header_.e_phoff), phdr_bytes, &phdr_data)) {
      return Fail(error, "could not read ELF program headers");
    }
    program_headers_.resize(header_.e_phnum);
    std::memcpy(program_headers_.data(), phdr_data, phdr_bytes);
    for (const ElfW(Phdr) & segment : program_headers_) {
      if (segment.p_offset > size_ ||
          segment.p_filesz > size_ - static_cast<size_t>(segment.p_offset)) {
        return Fail(error, "ELF segment is outside the file");
      }
      if (segment.p_filesz > segment.p_memsz ||
          segment.p_memsz >
              std::numeric_limits<ElfW(Addr)>::max() - segment.p_vaddr) {
        return Fail(error, "ELF segment has an invalid memory range");
      }
    }
    valid_ = true;
    return true;
  }

  std::string path_;
  bool valid_ = false;
  void* mapping_ = MAP_FAILED;
  size_t size_ = 0;
  ElfW(Ehdr) header_ {};
  std::vector<ElfW(Phdr)> program_headers_;
};

bool AddOverflow(ElfW(Addr) base, uint64_t amount, ElfW(Addr) * result) {
  if (amount > std::numeric_limits<ElfW(Addr)>::max() - base) return false;
  *result = base + static_cast<ElfW(Addr)>(amount);
  return true;
}

bool StringAt(const char* strings, size_t string_size, uint64_t offset,
              std::string* result, std::string* error) {
  if (offset >= string_size ||
      std::memchr(strings + offset, '\0', string_size - offset) == nullptr) {
    return Fail(error, "the ELF dynamic string table is malformed (offset " +
                           std::to_string(offset) + ", size " +
                           std::to_string(string_size) + ")");
  }
  *result = strings + offset;
  return true;
}

bool ParseVersionDefinitions(
    const MappedElf& elf, ElfW(Addr) address, ElfW(Word) count,
    const char* strings, size_t string_size,
    std::unordered_map<ElfW(Half), std::string>* versions, std::string* error) {
  size_t current_offset = 0;
  size_t available = 0;
  if (!elf.VaddrToOffset(address, sizeof(ElfW(Verdef)), &current_offset,
                         &available)) {
    return Fail(error, "the ELF version definition table is out of bounds");
  }
  for (ElfW(Word) i = 0; i < count; ++i) {
    if (sizeof(ElfW(Verdef)) > available) {
      return Fail(error, "the ELF version definition table is truncated");
    }
    ElfW(Verdef) definition{};
    std::memcpy(&definition, elf.mapping() + current_offset,
                sizeof(definition));
    if (definition.vd_ndx == 0 || definition.vd_cnt == 0 ||
        versions->count(definition.vd_ndx) != 0) {
      return Fail(error, "the ELF version definition table is malformed");
    }

    size_t aux_offset = definition.vd_aux;
    std::string version_name;
    for (ElfW(Half) j = 0; j < definition.vd_cnt; ++j) {
      if (aux_offset > available ||
          sizeof(ElfW(Verdaux)) > available - aux_offset) {
        return Fail(error, "the ELF version auxiliary table is truncated");
      }
      ElfW(Verdaux) auxiliary{};
      std::memcpy(&auxiliary, elf.mapping() + current_offset + aux_offset,
                  sizeof(auxiliary));
      if (j == 0 && !StringAt(strings, string_size, auxiliary.vda_name,
                              &version_name, error)) {
        return false;
      }
      if (j + 1 < definition.vd_cnt) {
        if (auxiliary.vda_next == 0 ||
            auxiliary.vda_next > available - aux_offset) {
          return Fail(error, "the ELF version auxiliary table is malformed");
        }
        aux_offset += auxiliary.vda_next;
      }
    }
    if (version_name.empty()) {
      return Fail(error, "the ELF version definition has no name");
    }
    (*versions)[definition.vd_ndx] = std::move(version_name);

    if (i + 1 < count) {
      if (definition.vd_next == 0 || definition.vd_next > available ||
          sizeof(ElfW(Verdef)) > available - definition.vd_next) {
        return Fail(error, "the ELF version definition table is malformed");
      }
      current_offset += definition.vd_next;
      available -= definition.vd_next;
    } else if (definition.vd_next != 0) {
      return Fail(error, "the ELF version definition table is not terminated");
    }
  }
  return true;
}

bool ParseVersionNeeds(const MappedElf& elf, ElfW(Addr) address,
                       ElfW(Word) count, const char* strings,
                       size_t string_size,
                       std::unordered_map<ElfW(Half), std::string>* versions,
                       std::string* error) {
  size_t current_offset = 0;
  size_t available = 0;
  if (!elf.VaddrToOffset(address, sizeof(ElfW(Verneed)), &current_offset,
                         &available)) {
    return Fail(error, "the ELF version requirement table is out of bounds");
  }
  for (ElfW(Word) i = 0; i < count; ++i) {
    if (sizeof(ElfW(Verneed)) > available) {
      return Fail(error, "the ELF version requirement table is truncated");
    }
    ElfW(Verneed) need{};
    std::memcpy(&need, elf.mapping() + current_offset, sizeof(need));
    std::string needed_file;
    if (!StringAt(strings, string_size, need.vn_file, &needed_file, error)) {
      return false;
    }
    if (needed_file.empty() || need.vn_cnt == 0) {
      return Fail(error, "the ELF version requirement table is malformed");
    }

    size_t aux_offset = need.vn_aux;
    for (ElfW(Half) j = 0; j < need.vn_cnt; ++j) {
      if (aux_offset > available ||
          sizeof(ElfW(Vernaux)) > available - aux_offset) {
        return Fail(error, "the ELF version auxiliary table is truncated");
      }
      ElfW(Vernaux) auxiliary{};
      std::memcpy(&auxiliary, elf.mapping() + current_offset + aux_offset,
                  sizeof(auxiliary));
      const ElfW(Half) index = auxiliary.vna_other & 0x7fffu;
      std::string version_name;
      if (index <= 1 || versions->count(index) != 0 ||
          !StringAt(strings, string_size, auxiliary.vna_name, &version_name,
                    error)) {
        return Fail(error, "the ELF version requirement table is malformed");
      }
      if (version_name.empty()) {
        return Fail(error, "the ELF version requirement has no name");
      }
      (*versions)[index] = std::move(version_name);
      if (j + 1 < need.vn_cnt) {
        if (auxiliary.vna_next == 0 ||
            auxiliary.vna_next > available - aux_offset) {
          return Fail(error, "the ELF version auxiliary table is malformed");
        }
        aux_offset += auxiliary.vna_next;
      }
    }

    if (i + 1 < count) {
      if (need.vn_next == 0 || need.vn_next > available ||
          sizeof(ElfW(Verneed)) > available - need.vn_next) {
        return Fail(error, "the ELF version requirement table is malformed");
      }
      current_offset += need.vn_next;
      available -= need.vn_next;
    } else if (need.vn_next != 0) {
      return Fail(error, "the ELF version requirement table is not terminated");
    }
  }
  return true;
}

bool LoadedRange(const dl_phdr_info* info, ElfW(Addr) address, size_t size,
                 size_t* available) {
  for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr)& segment = info->dlpi_phdr[i];
    if (segment.p_type != PT_LOAD ||
        segment.p_vaddr >
            std::numeric_limits<ElfW(Addr)>::max() - info->dlpi_addr) {
      continue;
    }
    const ElfW(Addr) base = info->dlpi_addr + segment.p_vaddr;
    if (address < base) continue;
    const ElfW(Addr) delta = address - base;
    if (delta > segment.p_memsz || size > segment.p_memsz - delta) continue;
    *available = static_cast<size_t>(segment.p_memsz - delta);
    return true;
  }
  return false;
}

bool LoadedPointer(const dl_phdr_info* info, ElfW(Addr) value,
                   const void** pointer) {
  size_t available = 0;
  if (value >= info->dlpi_addr && LoadedRange(info, value, 1, &available)) {
    *pointer = reinterpret_cast<const void*>(static_cast<uintptr_t>(value));
    return true;
  }
  if (value > std::numeric_limits<ElfW(Addr)>::max() - info->dlpi_addr) {
    return false;
  }
  const ElfW(Addr) address = info->dlpi_addr + value;
  if (!LoadedRange(info, address, 1, &available)) return false;
  *pointer = reinterpret_cast<const void*>(static_cast<uintptr_t>(address));
  return true;
}

struct LoadedVersionNames {
  std::vector<std::string> names;
  bool ok = true;
};

int CollectLoadedVersionNames(dl_phdr_info* info, size_t, void* data) {
  auto* result = static_cast<LoadedVersionNames*>(data);
  const ElfW(Phdr)* dynamic_segment = nullptr;
  for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
    if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
      dynamic_segment = &info->dlpi_phdr[i];
      break;
    }
  }
  if (dynamic_segment == nullptr) return 0;
  if (dynamic_segment->p_filesz < sizeof(ElfW(Dyn)) ||
      dynamic_segment->p_filesz % sizeof(ElfW(Dyn)) != 0 ||
      dynamic_segment->p_vaddr >
          std::numeric_limits<ElfW(Addr)>::max() - info->dlpi_addr) {
    result->ok = false;
    return 1;
  }
  const auto dynamic_address =
      info->dlpi_addr + static_cast<ElfW(Addr)>(dynamic_segment->p_vaddr);
  size_t dynamic_available = 0;
  if (!LoadedRange(info, dynamic_address, dynamic_segment->p_filesz,
                   &dynamic_available)) {
    result->ok = false;
    return 1;
  }
  const auto* dynamic = reinterpret_cast<const ElfW(Dyn)*>(
      static_cast<uintptr_t>(dynamic_address));
  const size_t dynamic_count = dynamic_segment->p_filesz / sizeof(ElfW(Dyn));
  ElfW(Addr) strings_address = 0;
  ElfW(Addr) definitions_address = 0;
  ElfW(Xword) string_size = 0;
  ElfW(Xword) definition_count = 0;
  bool has_strings = false;
  bool has_string_size = false;
  bool has_definitions = false;
  bool has_definition_count = false;
  bool terminated = false;
  for (size_t i = 0; i < dynamic_count; ++i) {
    const ElfW(Dyn)& entry = dynamic[i];
    if (entry.d_tag == DT_NULL) {
      terminated = true;
      break;
    }
    switch (entry.d_tag) {
      case DT_STRTAB:
        strings_address = entry.d_un.d_ptr;
        has_strings = true;
        break;
      case DT_STRSZ:
        string_size = entry.d_un.d_val;
        has_string_size = true;
        break;
      case DT_VERDEF:
        definitions_address = entry.d_un.d_ptr;
        has_definitions = true;
        break;
      case DT_VERDEFNUM:
        definition_count = entry.d_un.d_val;
        has_definition_count = true;
        break;
      default:
        break;
    }
  }
  if (!terminated || !has_definitions) return 0;
  if (!has_definition_count || definition_count == 0 ||
      definition_count > std::numeric_limits<ElfW(Word)>::max() ||
      has_definitions != has_definition_count || !has_strings ||
      !has_string_size || string_size == 0 ||
      string_size > std::numeric_limits<size_t>::max()) {
    result->ok = false;
    return 1;
  }

  const char* strings = nullptr;
  const ElfW(Verdef)* definitions = nullptr;
  size_t strings_available = 0;
  size_t definitions_available = 0;
  if (!LoadedPointer(info, strings_address,
                     reinterpret_cast<const void**>(&strings)) ||
      !LoadedRange(info, reinterpret_cast<uintptr_t>(strings),
                   static_cast<size_t>(string_size), &strings_available) ||
      !LoadedPointer(info, definitions_address,
                     reinterpret_cast<const void**>(&definitions)) ||
      !LoadedRange(info, reinterpret_cast<uintptr_t>(definitions),
                   sizeof(ElfW(Verdef)), &definitions_available) ||
      strings[0] != '\0') {
    result->ok = false;
    return 1;
  }

  const auto* current = definitions;
  size_t available = definitions_available;
  for (ElfW(Word) i = 0; i < definition_count; ++i) {
    if (sizeof(ElfW(Verdef)) > available) {
      result->ok = false;
      return 1;
    }
    ElfW(Verdef) definition{};
    std::memcpy(&definition, current, sizeof(definition));
    if (definition.vd_ndx == 0 || definition.vd_cnt == 0 ||
        definition.vd_aux > available ||
        sizeof(ElfW(Verdaux)) > available - definition.vd_aux) {
      result->ok = false;
      return 1;
    }
    ElfW(Verdaux) auxiliary{};
    std::memcpy(
        &auxiliary,
        reinterpret_cast<const unsigned char*>(current) + definition.vd_aux,
        sizeof(auxiliary));
    std::string name;
    if (!StringAt(strings, static_cast<size_t>(string_size), auxiliary.vda_name,
                  &name, nullptr) ||
        name.empty()) {
      result->ok = false;
      return 1;
    }
    result->names.push_back(std::move(name));
    if (i + 1 < definition_count) {
      if (definition.vd_next < sizeof(ElfW(Verdef)) ||
          definition.vd_next > available ||
          sizeof(ElfW(Verdef)) > available - definition.vd_next) {
        result->ok = false;
        return 1;
      }
      current = reinterpret_cast<const ElfW(Verdef)*>(
          reinterpret_cast<const unsigned char*>(current) + definition.vd_next);
      available -= definition.vd_next;
    } else if (definition.vd_next != 0) {
      result->ok = false;
      return 1;
    }
  }
  return 0;
}

bool LoadHostVersionNames(std::vector<std::string>* names, std::string* error) {
  LoadedVersionNames result;
  if (::dl_iterate_phdr(CollectLoadedVersionNames, &result) != 0 ||
      !result.ok) {
    return Fail(error, "could not inspect loaded host symbol versions");
  }
  std::sort(result.names.begin(), result.names.end());
  result.names.erase(std::unique(result.names.begin(), result.names.end()),
                     result.names.end());
  *names = std::move(result.names);
  return true;
}

}  // namespace

bool ValidateElfLibrary(const std::string& path,
                        const std::string& expected_soname,
                        std::string* error) {
  MappedElf elf(path, error);
  if (!elf.valid()) return false;

  size_t dynamic_offset = 0;
  size_t dynamic_size = 0;
  bool found_dynamic = false;
  for (const ElfW(Phdr) & segment : elf.program_headers()) {
    if (segment.p_type != PT_DYNAMIC) continue;
    dynamic_offset = static_cast<size_t>(segment.p_offset);
    dynamic_size = static_cast<size_t>(segment.p_filesz);
    found_dynamic = true;
    break;
  }
  if (!found_dynamic || dynamic_size < sizeof(ElfW(Dyn)) ||
      dynamic_size % sizeof(ElfW(Dyn)) != 0 ||
      dynamic_offset % alignof(ElfW(Dyn)) != 0) {
    return Fail(error, "ELF dynamic segment is missing or malformed");
  }

  bool has_symtab = false;
  bool has_strtab = false;
  bool has_strsz = false;
  bool has_syment = false;
  bool has_hash = false;
  bool has_gnu_hash = false;
  bool has_versym = false;
  bool has_verdef = false;
  bool has_verdefnum = false;
  bool has_verneed = false;
  bool has_verneednum = false;
  bool has_soname = false;
  ElfW(Addr) symtab_address = 0;
  ElfW(Addr) strtab_address = 0;
  ElfW(Addr) hash_address = 0;
  ElfW(Addr) gnu_hash_address = 0;
  ElfW(Addr) versym_address = 0;
  ElfW(Addr) verdef_address = 0;
  ElfW(Addr) verneed_address = 0;
  ElfW(Xword) string_size_value = 0;
  ElfW(Xword) symbol_entry_size = 0;
  ElfW(Xword) verdef_count = 0;
  ElfW(Xword) verneed_count = 0;
  ElfW(Xword) soname_offset = 0;
  const ElfW(Dyn)* dynamic = nullptr;
  if (!elf.Read(dynamic_offset, dynamic_size,
                reinterpret_cast<const void**>(&dynamic))) {
    return Fail(error, "could not read ELF dynamic segment");
  }
  const size_t dynamic_count = dynamic_size / sizeof(ElfW(Dyn));
  bool found_terminator = false;
  for (size_t i = 0; i < dynamic_count; ++i) {
    const ElfW(Dyn)& entry = dynamic[i];
    if (entry.d_tag == DT_NULL) {
      found_terminator = true;
      break;
    }
    switch (entry.d_tag) {
      case DT_SYMTAB:
        has_symtab = true;
        symtab_address = entry.d_un.d_ptr;
        break;
      case DT_STRTAB:
        has_strtab = true;
        strtab_address = entry.d_un.d_ptr;
        break;
      case DT_STRSZ:
        has_strsz = true;
        string_size_value = entry.d_un.d_val;
        break;
      case DT_SYMENT:
        has_syment = true;
        symbol_entry_size = entry.d_un.d_val;
        break;
      case DT_HASH:
        has_hash = true;
        hash_address = entry.d_un.d_ptr;
        break;
      case DT_GNU_HASH:
        has_gnu_hash = true;
        gnu_hash_address = entry.d_un.d_ptr;
        break;
      case DT_VERSYM:
        has_versym = true;
        versym_address = entry.d_un.d_ptr;
        break;
      case DT_VERDEF:
        has_verdef = true;
        verdef_address = entry.d_un.d_ptr;
        break;
      case DT_VERDEFNUM:
        has_verdefnum = true;
        verdef_count = entry.d_un.d_val;
        break;
      case DT_VERNEED:
        has_verneed = true;
        verneed_address = entry.d_un.d_ptr;
        break;
      case DT_VERNEEDNUM:
        has_verneednum = true;
        verneed_count = entry.d_un.d_val;
        break;
      case DT_SONAME:
        has_soname = true;
        soname_offset = entry.d_un.d_val;
        break;
      default:
        break;
    }
  }
  if (!found_terminator || !has_symtab || !has_strtab || !has_strsz ||
      !has_syment || string_size_value == 0 ||
      string_size_value > std::numeric_limits<size_t>::max() ||
      symbol_entry_size != sizeof(ElfW(Sym)) || (has_verdef != has_verdefnum) ||
      (has_verneed != has_verneednum) ||
      ((has_verdef || has_verneed) && !has_versym)) {
    return Fail(error,
                "the ELF dynamic symbol table is incomplete or unsupported");
  }
  const size_t string_size = static_cast<size_t>(string_size_value);
  size_t strings_offset = 0;
  if (!elf.VaddrToOffset(strtab_address, string_size, &strings_offset)) {
    return Fail(error, "the ELF dynamic string table is out of bounds");
  }
  const char* strings =
      reinterpret_cast<const char*>(elf.mapping()) + strings_offset;
  if (strings[0] != '\0') {
    return Fail(error, "the ELF dynamic string table has no null prefix");
  }

  size_t symbol_count = 0;
  if (has_hash) {
    size_t hash_offset = 0;
    if (!elf.VaddrToOffset(hash_address, 2 * sizeof(ElfW(Word)),
                           &hash_offset) ||
        hash_offset % alignof(ElfW(Word)) != 0) {
      return Fail(error,
                  "the ELF SysV hash table is out of bounds or unaligned");
    }
    const ElfW(Word)* hash =
        reinterpret_cast<const ElfW(Word)*>(elf.mapping()) +
        hash_offset / sizeof(ElfW(Word));
    const ElfW(Word) bucket_count = hash[0];
    const ElfW(Word) chain_count = hash[1];
    if (bucket_count == 0 || chain_count == 0 ||
        bucket_count > std::numeric_limits<size_t>::max() - 2 ||
        chain_count > std::numeric_limits<size_t>::max() - 2 - bucket_count) {
      return Fail(error, "the ELF SysV hash table is malformed");
    }
    const size_t hash_words =
        static_cast<size_t>(2) + bucket_count + chain_count;
    if (hash_words > std::numeric_limits<size_t>::max() / sizeof(ElfW(Word)) ||
        !elf.VaddrToOffset(hash_address, hash_words * sizeof(ElfW(Word)),
                           &hash_offset)) {
      return Fail(error, "the ELF SysV hash table is out of bounds");
    }
    hash = reinterpret_cast<const ElfW(Word)*>(elf.mapping()) +
           hash_offset / sizeof(ElfW(Word));
    std::vector<bool> visited(chain_count, false);
    for (size_t i = 0; i < bucket_count; ++i) {
      ElfW(Word) index = hash[2 + i];
      while (index != 0) {
        if (index >= chain_count || visited[index]) {
          return Fail(error,
                      "the ELF SysV hash table has an invalid symbol index (" +
                          std::to_string(index) + ")");
        }
        visited[index] = true;
        const ElfW(Word) chain = hash[2 + bucket_count + index];
        if ((chain & 1u) != 0) break;
        index = chain;
      }
    }
    symbol_count = chain_count;
  }

  if (has_gnu_hash) {
    size_t gnu_offset = 0;
    if (!elf.VaddrToOffset(gnu_hash_address, 4 * sizeof(ElfW(Word)),
                           &gnu_offset) ||
        gnu_offset % alignof(ElfW(Word)) != 0) {
      return Fail(error,
                  "the ELF GNU hash table is out of bounds or unaligned");
    }
    const ElfW(Word)* gnu_hash =
        reinterpret_cast<const ElfW(Word)*>(elf.mapping()) +
        gnu_offset / sizeof(ElfW(Word));
    const ElfW(Word) bucket_count = gnu_hash[0];
    const ElfW(Word) symbol_offset = gnu_hash[1];
    const ElfW(Word) bloom_count = gnu_hash[2];
    if (bucket_count == 0 || symbol_offset == 0 || bloom_count == 0 ||
        bloom_count >
            (std::numeric_limits<size_t>::max() - 4 * sizeof(ElfW(Word))) /
                sizeof(ElfW(Addr))) {
      return Fail(error, "the ELF GNU hash table is malformed");
    }
    const size_t bloom_bytes = bloom_count * sizeof(ElfW(Addr));
    ElfW(Addr) bloom_address = 0;
    ElfW(Addr) buckets_address = 0;
    ElfW(Addr) chains_address = 0;
    if (!AddOverflow(gnu_hash_address, 4 * sizeof(ElfW(Word)),
                     &bloom_address) ||
        !AddOverflow(bloom_address, bloom_bytes, &buckets_address) ||
        bucket_count >
            std::numeric_limits<size_t>::max() / sizeof(ElfW(Word)) ||
        !AddOverflow(buckets_address, bucket_count * sizeof(ElfW(Word)),
                     &chains_address)) {
      return Fail(error, "the ELF GNU hash table is malformed");
    }
    size_t bloom_offset = 0;
    size_t buckets_offset = 0;
    size_t chains_offset = 0;
    size_t chains_available = 0;
    if (!elf.VaddrToOffset(bloom_address, bloom_bytes, &bloom_offset) ||
        !elf.VaddrToOffset(buckets_address, bucket_count * sizeof(ElfW(Word)),
                           &buckets_offset) ||
        buckets_offset % alignof(ElfW(Word)) != 0) {
      return Fail(error,
                  "the ELF GNU hash table is out of bounds or unaligned");
    }
    (void)bloom_offset;
    const ElfW(Word)* buckets =
        reinterpret_cast<const ElfW(Word)*>(elf.mapping()) +
        buckets_offset / sizeof(ElfW(Word));
    if (!elf.VaddrToOffset(chains_address, sizeof(ElfW(Word)), &chains_offset,
                           &chains_available) ||
        chains_offset % alignof(ElfW(Word)) != 0) {
      return Fail(error,
                  "the ELF GNU hash chains are out of bounds or unaligned");
    }
    const ElfW(Word)* chains =
        reinterpret_cast<const ElfW(Word)*>(elf.mapping()) +
        chains_offset / sizeof(ElfW(Word));
    const size_t chain_words = chains_available / sizeof(ElfW(Word));
    ElfW(Word) max_index = 0;
    bool found_symbol = false;
    for (ElfW(Word) bucket = 0; bucket < bucket_count; ++bucket) {
      ElfW(Word) index = buckets[bucket];
      if (index == 0) continue;
      if (index < symbol_offset) {
        return Fail(error,
                    "the ELF GNU hash table has an invalid symbol index");
      }
      for (;;) {
        const size_t chain_index = static_cast<size_t>(index - symbol_offset);
        if (chain_index >= chain_words) {
          return Fail(error, "the ELF GNU hash chain is out of bounds");
        }
        const ElfW(Word) hash = chains[chain_index];
        if (!found_symbol || index > max_index) max_index = index;
        found_symbol = true;
        if ((hash & 1u) != 0) break;
        if (index == std::numeric_limits<ElfW(Word)>::max() ||
            chain_index + 1 >= chain_words) {
          return Fail(error,
                      "the ELF GNU hash table has an unterminated chain");
        }
        ++index;
      }
    }
    if (found_symbol && max_index == std::numeric_limits<ElfW(Word)>::max()) {
      return Fail(error, "the ELF GNU hash table has too many symbols");
    }
    const ElfW(Word) gnu_symbol_count =
        found_symbol ? max_index + 1 : symbol_offset;
    if (has_hash) {
      if (symbol_offset > symbol_count || gnu_symbol_count > symbol_count) {
        return Fail(error, "the ELF hash tables disagree on symbol counts");
      }
    } else {
      symbol_count = gnu_symbol_count;
    }
  } else if (!has_hash) {
    return Fail(error,
                "the ELF dynamic symbol table has no supported hash table");
  }

  if (symbol_count == 0 ||
      symbol_count > std::numeric_limits<size_t>::max() / sizeof(ElfW(Sym))) {
    return Fail(error, "the ELF dynamic symbol table has an invalid size");
  }
  size_t symbols_offset = 0;
  if (!elf.VaddrToOffset(symtab_address, symbol_count * sizeof(ElfW(Sym)),
                         &symbols_offset) ||
      symbols_offset % alignof(ElfW(Sym)) != 0) {
    return Fail(error,
                "the ELF dynamic symbol table is out of bounds or unaligned");
  }
  const ElfW(Sym)* symbols =
      reinterpret_cast<const ElfW(Sym)*>(elf.mapping() + symbols_offset);

  std::unordered_map<ElfW(Half), std::string> defined_versions;
  std::unordered_map<ElfW(Half), std::string> needed_versions;
  if (has_verdef) {
    if (verdef_count == 0 ||
        verdef_count > std::numeric_limits<ElfW(Word)>::max() ||
        !ParseVersionDefinitions(elf, verdef_address,
                                 static_cast<ElfW(Word)>(verdef_count), strings,
                                 string_size, &defined_versions, error)) {
      return false;
    }
  }
  if (has_verneed) {
    if (verneed_count == 0 ||
        verneed_count > std::numeric_limits<ElfW(Word)>::max() ||
        !ParseVersionNeeds(elf, verneed_address,
                           static_cast<ElfW(Word)>(verneed_count), strings,
                           string_size, &needed_versions, error)) {
      return false;
    }
  }

  const ElfW(Half)* versions = nullptr;
  if (has_versym) {
    if (symbol_count >
        std::numeric_limits<size_t>::max() / sizeof(ElfW(Half))) {
      return Fail(error, "the ELF symbol version table is too large");
    }
    size_t versions_offset = 0;
    if (!elf.VaddrToOffset(versym_address, symbol_count * sizeof(ElfW(Half)),
                           &versions_offset) ||
        versions_offset % alignof(ElfW(Half)) != 0) {
      return Fail(error,
                  "the ELF symbol version table is out of bounds or unaligned");
    }
    versions = reinterpret_cast<const ElfW(Half)*>(elf.mapping()) +
               versions_offset / sizeof(ElfW(Half));
  }

  std::vector<std::string> host_versions;
  bool host_versions_ready = false;
  for (size_t i = 0; i < symbol_count; ++i) {
    const ElfW(Sym)& symbol = symbols[i];
    if (symbol.st_name >= string_size ||
        std::memchr(strings + symbol.st_name, '\0',
                    string_size - symbol.st_name) == nullptr) {
      return Fail(error, "the ELF dynamic string table is malformed (symbol " +
                             std::to_string(i) + ", offset " +
                             std::to_string(symbol.st_name) + ", size " +
                             std::to_string(string_size) + ")");
    }
    if (symbol.st_shndx == SHN_XINDEX) {
      return Fail(error, "ELF extended symbol section indices are unsupported");
    }
    const bool defined = symbol.st_shndx != SHN_UNDEF;
    ElfW(Half) version_index = 0;
    if (versions != nullptr) {
      version_index = versions[i] & 0x7fffu;
    }
    if (version_index > 1) {
      const auto& table = defined ? defined_versions : needed_versions;
      if (table.count(version_index) == 0) {
        return Fail(error, "the ELF symbol version table is malformed");
      }
    }

    const unsigned bind = symbol.st_info >> 4;
    const unsigned visibility = symbol.st_other & 0x3u;
    // STV_PROTECTED is externally visible to dependent DSOs even though
    // references inside the defining DSO bind locally. A dependent relocation
    // can therefore still reach a conflicting host definition, so validate
    // protected exports just like default-visibility exports. Hidden/internal
    // visibility remains excluded because those names are not lookup-eligible.
    if (!defined || (bind != STB_GLOBAL && bind != STB_WEAK) ||
        (visibility != STV_DEFAULT && visibility != STV_PROTECTED) ||
        symbol.st_name == 0) {
      continue;
    }
    const char* name = strings + symbol.st_name;
    if (name[0] == '\0') continue;

    dlerror();
    void* host_symbol = nullptr;
    if (version_index > 1) {
      const std::string& version = defined_versions.at(version_index);
      host_symbol = ::dlvsym(RTLD_DEFAULT, name, version.c_str());
      if (host_symbol == nullptr) {
        // glibc can bind a versioned relocation to an unversioned definition.
        // dlsym prefers that definition over a different version, so
        // distinguish it by matching the result against every loaded version
        // definition.
        void* fallback = ::dlsym(RTLD_DEFAULT, name);
        if (fallback != nullptr) {
          if (!host_versions_ready) {
            if (!LoadHostVersionNames(&host_versions, error)) return false;
            host_versions_ready = true;
          }
          bool fallback_is_versioned = false;
          for (const std::string& host_version : host_versions) {
            dlerror();
            if (::dlvsym(RTLD_DEFAULT, name, host_version.c_str()) ==
                fallback) {
              fallback_is_versioned = true;
              break;
            }
          }
          (void)dlerror();
          if (!fallback_is_versioned) host_symbol = fallback;
        }
      }
    } else {
      host_symbol = ::dlsym(RTLD_DEFAULT, name);
      if (host_symbol == nullptr) {
        // An unversioned relocation can also bind a non-default (hidden)
        // versioned definition that dlsym intentionally does not return.
        if (!host_versions_ready) {
          if (!LoadHostVersionNames(&host_versions, error)) return false;
          host_versions_ready = true;
        }
        for (const std::string& host_version : host_versions) {
          dlerror();
          host_symbol = ::dlvsym(RTLD_DEFAULT, name, host_version.c_str());
          if (host_symbol != nullptr) break;
        }
      }
    }
    (void)dlerror();
    if (host_symbol == nullptr) continue;

    if (symbol.st_shndx == SHN_ABS) {
      // dladdr cannot attribute an absolute symbol to its defining object. The
      // loader exposes its st_value directly, so equal values are harmless even
      // when this exact file is already present in the global scope.
      if (reinterpret_cast<uintptr_t>(host_symbol) ==
          static_cast<uintptr_t>(symbol.st_value)) {
        continue;
      }
    } else {
      Dl_info host_info{};
      const bool have_host_info = ::dladdr(host_symbol, &host_info) != 0;
      if (have_host_info && host_info.dli_fname != nullptr &&
          SameFile(host_info.dli_fname, path)) {
        continue;
      }
    }
    return Fail(error, HostSymbolConflictError(name, host_symbol));
  }

  if (!expected_soname.empty()) {
    if (!has_soname) {
      return Fail(error, "ELF runtime library has no SONAME");
    }
    std::string soname;
    if (!StringAt(strings, string_size, soname_offset, &soname, error)) {
      return false;
    }
    if (soname != expected_soname) {
      return Fail(error, "ELF runtime library has SONAME '" + soname +
                             "', expected '" + expected_soname + "'");
    }
  }
  return true;
}

}  // namespace lmflow::ffmpeg_runtime::detail

#endif  // defined(__linux__) && defined(__GLIBC__)
