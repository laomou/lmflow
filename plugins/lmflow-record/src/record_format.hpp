#ifndef LMFLOW_RECORD_FORMAT_HPP_
#define LMFLOW_RECORD_FORMAT_HPP_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

#include <lmflow/flow.h>
#include <lmflow/flow.hpp>

namespace lmflow_record {

inline constexpr std::array<char, 8> kFileMagic = {'L', 'M', 'R', 'E', 'C', '0', '1', '\0'};
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kRecordMagic = 0x31434552u;  // "REC1" little-endian
inline constexpr uint32_t kEosMagic = 0x31534F45u;     // "EOS1" little-endian
inline constexpr uint64_t kMaxRecordBodyBytes = uint64_t{512} * 1024u * 1024u;  // 512 MiB sanity cap
inline constexpr uint32_t kMaxPorts = 4096u;
inline constexpr uint32_t kMaxMetadataEntries = 65536u;

enum class RecordTypeKind : uint8_t {
  Empty = 0,
  Bytes = 1,
  I64 = 2,
  F64 = 3,
  Bool = 4,
  Str = 5,
  Buffer = 6,
  CustomRaw = 7,
};

enum class MetadataKind : uint8_t {
  I64 = 1,
  F64 = 2,
  Bool = 3,
  Str = 4,
};

struct MetadataEntry {
  std::string key;
  MetadataKind kind = MetadataKind::I64;
  int64_t i64_val = 0;
  double f64_val = 0.0;
  bool bool_val = false;
  std::string str_val;
};

struct RecordedPort {
  uint32_t index = 0;
  std::string name;
};

struct RecordingHeader {
  uint32_t version = kFormatVersion;
  uint32_t flags = 0;
  int64_t created_unix_us = 0;
  std::vector<RecordedPort> ports;
};

struct RecordedPacket {
  uint32_t port_index = 0;
  int64_t timestamp = LMFLOW_TS_UNSET;
  RecordTypeKind kind = RecordTypeKind::Empty;

  // Scalar values (valid per kind)
  int64_t i64_val = 0;
  double f64_val = 0.0;
  bool bool_val = false;

  // Buffer metadata (valid when kind == Buffer)
  int32_t buf_ndim = 0;
  int32_t buf_dtype = 0;
  int32_t buf_device = LMFLOW_DEVICE_CPU;
  std::array<int64_t, LMFLOW_MAX_DIMS> buf_shape{};

  // Custom type descriptor (valid when kind == CustomRaw)
  uint64_t custom_type_id = 0;
  std::string custom_type_name;
  uint64_t custom_type_size = 0;
  uint64_t custom_type_align = 0;

  // Dense payload bytes (Bytes, Str UTF-8 without NUL, Buffer dense row-major, CustomRaw)
  std::vector<uint8_t> payload;

  // Sorted lexicographically by key
  std::vector<MetadataEntry> metadata;
};

inline const char* TypeKindName(RecordTypeKind kind) {
  switch (kind) {
    case RecordTypeKind::Empty:
      return "Empty";
    case RecordTypeKind::Bytes:
      return "Bytes";
    case RecordTypeKind::I64:
      return "I64";
    case RecordTypeKind::F64:
      return "F64";
    case RecordTypeKind::Bool:
      return "Bool";
    case RecordTypeKind::Str:
      return "Str";
    case RecordTypeKind::Buffer:
      return "Buffer";
    case RecordTypeKind::CustomRaw:
      return "CustomRaw";
  }
  return "Unknown";
}

inline const char* DTypeName(int32_t dtype) {
  switch (dtype) {
    case LMFLOW_DTYPE_U8:
      return "u8";
    case LMFLOW_DTYPE_I8:
      return "i8";
    case LMFLOW_DTYPE_U16:
      return "u16";
    case LMFLOW_DTYPE_I16:
      return "i16";
    case LMFLOW_DTYPE_I32:
      return "i32";
    case LMFLOW_DTYPE_I64:
      return "i64";
    case LMFLOW_DTYPE_F16:
      return "f16";
    case LMFLOW_DTYPE_F32:
      return "f32";
    case LMFLOW_DTYPE_F64:
      return "f64";
    default:
      return "unknown";
  }
}

inline uint32_t ComputeCrc32(const uint8_t* data, size_t len) {
  static const std::array<uint32_t, 256> kTable = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
      }
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
  }
  return crc ^ 0xFFFFFFFFu;
}

inline void AppendU8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }

inline void AppendU32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

inline void AppendU64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  }
}

inline void AppendI32(std::vector<uint8_t>& out, int32_t v) {
  AppendU32(out, static_cast<uint32_t>(v));
}

inline void AppendI64(std::vector<uint8_t>& out, int64_t v) {
  AppendU64(out, static_cast<uint64_t>(v));
}

inline void AppendF64(std::vector<uint8_t>& out, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  AppendU64(out, bits);
}

inline void AppendString(std::vector<uint8_t>& out, std::string_view s) {
  AppendU32(out, static_cast<uint32_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}

class ByteCursor {
 public:
  ByteCursor(const uint8_t* data, size_t size) : data_(data), size_(size), pos_(0) {}

  size_t remaining() const { return size_ - pos_; }
  bool at_end() const { return pos_ == size_; }

  bool ReadU8(uint8_t* out) {
    if (remaining() < 1) return false;
    *out = data_[pos_++];
    return true;
  }

  bool ReadU32(uint32_t* out) {
    if (remaining() < 4) return false;
    *out = static_cast<uint32_t>(data_[pos_]) |
           (static_cast<uint32_t>(data_[pos_ + 1]) << 8u) |
           (static_cast<uint32_t>(data_[pos_ + 2]) << 16u) |
           (static_cast<uint32_t>(data_[pos_ + 3]) << 24u);
    pos_ += 4;
    return true;
  }

  bool ReadU64(uint64_t* out) {
    if (remaining() < 8) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<uint64_t>(data_[pos_ + i]) << (i * 8);
    }
    pos_ += 8;
    *out = v;
    return true;
  }

  bool ReadI32(int32_t* out) {
    uint32_t v = 0;
    if (!ReadU32(&v)) return false;
    *out = static_cast<int32_t>(v);
    return true;
  }

  bool ReadI64(int64_t* out) {
    uint64_t v = 0;
    if (!ReadU64(&v)) return false;
    *out = static_cast<int64_t>(v);
    return true;
  }

  bool ReadF64(double* out) {
    uint64_t bits = 0;
    if (!ReadU64(&bits)) return false;
    std::memcpy(out, &bits, sizeof(bits));
    return true;
  }

  bool ReadString(std::string* out, size_t max_len = 16u * 1024u * 1024u) {
    uint32_t len = 0;
    if (!ReadU32(&len)) return false;
    if (len > max_len || remaining() < len) return false;
    out->assign(reinterpret_cast<const char*>(data_ + pos_), len);
    pos_ += len;
    return true;
  }

  bool ReadBytes(std::vector<uint8_t>* out, uint64_t len) {
    if (len > remaining()) return false;
    out->assign(data_ + pos_, data_ + pos_ + static_cast<size_t>(len));
    pos_ += static_cast<size_t>(len);
    return true;
  }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_;
};

inline bool CopyStridedBufferToDense(const LMFlowBuffer& buf, int32_t dim, const uint8_t* base,
                                     size_t elem_size, std::vector<uint8_t>& dst) {
  const int64_t count = buf.shape[dim];
  const int64_t stride = buf.strides[dim];
  if (dim == buf.ndim - 1) {
    if (stride == static_cast<int64_t>(elem_size)) {
      const size_t row_bytes = static_cast<size_t>(count) * elem_size;
      dst.insert(dst.end(), base, base + row_bytes);
    } else {
      for (int64_t i = 0; i < count; ++i) {
        const uint8_t* ptr = base + i * stride;
        dst.insert(dst.end(), ptr, ptr + elem_size);
      }
    }
    return true;
  }
  for (int64_t i = 0; i < count; ++i) {
    if (!CopyStridedBufferToDense(buf, dim + 1, base + i * stride, elem_size, dst)) {
      return false;
    }
  }
  return true;
}

inline bool ComputeBufferElementCount(int32_t ndim, const int64_t* shape, uint64_t* out_elems) {
  if (ndim < 1 || ndim > LMFLOW_MAX_DIMS) return false;
  uint64_t elems = 1;
  for (int32_t d = 0; d < ndim; ++d) {
    if (shape[d] < 0) return false;
    const uint64_t dim = static_cast<uint64_t>(shape[d]);
    if (dim != 0 && elems > std::numeric_limits<uint64_t>::max() / dim) return false;
    elems *= dim;
  }
  *out_elems = elems;
  return true;
}

inline bool EncodePacket(uint32_t port_index, const LMFlowPacket& pkt, bool allow_custom_types,
                         RecordedPacket* out, std::string* err) {
  RecordedPacket rec;
  rec.port_index = port_index;
  rec.timestamp = pkt.timestamp;

  // Capture metadata deterministically sorted by key.
  const size_t meta_count = lmflow_packet_metadata_count(&pkt);
  std::vector<std::string> keys;
  keys.reserve(meta_count);
  for (size_t i = 0; i < meta_count; ++i) {
    const char* key = lmflow_packet_metadata_key_at(&pkt, i);
    if (!key) {
      if (err) *err = std::string("failed to read packet metadata key: ") + lmflow_last_error();
      return false;
    }
    keys.emplace_back(key);
  }
  std::sort(keys.begin(), keys.end());
  rec.metadata.reserve(keys.size());
  for (const std::string& key : keys) {
    MetadataEntry entry;
    entry.key = key;
    int64_t iv = 0;
    double fv = 0.0;
    bool bv = false;
    const char* sv = nullptr;
    if (lmflow_packet_metadata_i64(&pkt, key.c_str(), &iv)) {
      entry.kind = MetadataKind::I64;
      entry.i64_val = iv;
    } else if (lmflow_packet_metadata_f64(&pkt, key.c_str(), &fv)) {
      entry.kind = MetadataKind::F64;
      entry.f64_val = fv;
    } else if (lmflow_packet_metadata_bool(&pkt, key.c_str(), &bv)) {
      entry.kind = MetadataKind::Bool;
      entry.bool_val = bv;
    } else if (lmflow_packet_metadata_str(&pkt, key.c_str(), &sv) && sv != nullptr) {
      entry.kind = MetadataKind::Str;
      entry.str_val = sv;
    } else {
      if (err) *err = "unsupported or unreadable metadata value for key '" + key + "'";
      return false;
    }
    rec.metadata.push_back(std::move(entry));
  }

  // Capture payload by type_id.
  if (pkt.payload == nullptr || pkt.type_id == LMFLOW_TYPE_NONE) {
    rec.kind = RecordTypeKind::Empty;
  } else if (pkt.type_id == LMFLOW_TYPE_BYTES) {
    const void* data = nullptr;
    size_t len = 0;
    if (!lmflow_packet_as_bytes(&pkt, &data, &len)) {
      if (err) *err = "failed to read Bytes packet payload";
      return false;
    }
    rec.kind = RecordTypeKind::Bytes;
    if (len > 0 && data != nullptr) {
      const auto* bytes = static_cast<const uint8_t*>(data);
      rec.payload.assign(bytes, bytes + len);
    }
  } else if (pkt.type_id == LMFLOW_TYPE_I64) {
    int64_t v = 0;
    if (!lmflow_packet_as_i64(&pkt, &v)) {
      if (err) *err = "failed to read I64 packet payload";
      return false;
    }
    rec.kind = RecordTypeKind::I64;
    rec.i64_val = v;
  } else if (pkt.type_id == LMFLOW_TYPE_F64) {
    double v = 0.0;
    if (!lmflow_packet_as_f64(&pkt, &v)) {
      if (err) *err = "failed to read F64 packet payload";
      return false;
    }
    rec.kind = RecordTypeKind::F64;
    rec.f64_val = v;
  } else if (pkt.type_id == LMFLOW_TYPE_BOOL) {
    bool v = false;
    if (!lmflow_packet_as_bool(&pkt, &v)) {
      if (err) *err = "failed to read Bool packet payload";
      return false;
    }
    rec.kind = RecordTypeKind::Bool;
    rec.bool_val = v;
  } else if (pkt.type_id == LMFLOW_TYPE_STR) {
    const char* s = nullptr;
    if (!lmflow_packet_as_str(&pkt, &s) || s == nullptr) {
      if (err) *err = "failed to read Str packet payload";
      return false;
    }
    rec.kind = RecordTypeKind::Str;
    const size_t len = std::strlen(s);
    rec.payload.assign(reinterpret_cast<const uint8_t*>(s),
                       reinterpret_cast<const uint8_t*>(s) + len);
  } else if (pkt.type_id == LMFLOW_TYPE_BUFFER) {
    LMFlowBuffer buf{};
    if (!lmflow_packet_as_buffer(&pkt, &buf)) {
      if (err) *err = "failed to read Buffer packet payload";
      return false;
    }
    if (buf.device != LMFLOW_DEVICE_CPU) {
      if (err) *err = "only CPU LMFlowBuffer packets can be serialized directly";
      return false;
    }
    const size_t elem_size = lmflow_dtype_size(buf.dtype);
    uint64_t elems = 0;
    if (elem_size == 0 || !ComputeBufferElementCount(buf.ndim, buf.shape, &elems)) {
      if (err) *err = "invalid LMFlowBuffer layout";
      return false;
    }
    if (elems > 0 && elem_size > kMaxRecordBodyBytes / elems) {
      if (err) *err = "LMFlowBuffer exceeds maximum recording record size";
      return false;
    }
    rec.kind = RecordTypeKind::Buffer;
    rec.buf_ndim = buf.ndim;
    rec.buf_dtype = buf.dtype;
    rec.buf_device = buf.device;
    rec.buf_shape.fill(0);
    for (int32_t d = 0; d < buf.ndim; ++d) rec.buf_shape[d] = buf.shape[d];
    rec.payload.reserve(static_cast<size_t>(elems * elem_size));
    if (elems > 0) {
      if (buf.data == nullptr) {
        if (err) *err = "non-empty LMFlowBuffer has null data pointer";
        return false;
      }
      CopyStridedBufferToDense(buf, 0, static_cast<const uint8_t*>(buf.data), elem_size,
                               rec.payload);
    }
  } else if (pkt.type_id >= 16u) {
    if (!allow_custom_types) {
      if (err) {
        *err = std::string("custom packet type '") + lmflow_type_name(pkt.type_id) +
               "' rejected because allow_custom_types=false";
      }
      return false;
    }
    const size_t tsize = lmflow_type_size(pkt.type_id);
    const size_t talign = lmflow_type_align(pkt.type_id);
    const char* tname = lmflow_type_name(pkt.type_id);
    if (tsize == 0 || talign == 0 || !tname || tname[0] == '\0') {
      if (err) {
        *err = "cannot serialize unregistered custom type_id " + std::to_string(pkt.type_id);
      }
      return false;
    }
    rec.kind = RecordTypeKind::CustomRaw;
    rec.custom_type_id = pkt.type_id;
    rec.custom_type_name = tname;
    rec.custom_type_size = static_cast<uint64_t>(tsize);
    rec.custom_type_align = static_cast<uint64_t>(talign);
    const auto* raw = static_cast<const uint8_t*>(pkt.payload);
    rec.payload.assign(raw, raw + tsize);
  } else {
    if (err) *err = "unsupported reserved packet type_id " + std::to_string(pkt.type_id);
    return false;
  }

  *out = std::move(rec);
  return true;
}

inline void* AllocAligned(size_t size, size_t align) {
  const size_t eff_size = size == 0 ? 1u : size;
#ifdef _WIN32
  return _aligned_malloc(eff_size, align < sizeof(void*) ? sizeof(void*) : align);
#else
  void* ptr = nullptr;
  const size_t eff_align = align < sizeof(void*) ? sizeof(void*) : align;
  if (posix_memalign(&ptr, eff_align, eff_size) != 0) return nullptr;
  return ptr;
#endif
}

inline void FreeAligned(void* ptr) {
  if (!ptr) return;
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

inline bool DecodePacketToLmFlow(const RecordedPacket& rec, lmflow::Packet* out_packet,
                                 std::string* err) {
  LMFlowPacket raw{};
  raw.timestamp = rec.timestamp;

  switch (rec.kind) {
    case RecordTypeKind::Empty:
      *out_packet = lmflow::Packet();
      return true;
    case RecordTypeKind::Bytes:
      raw = lmflow_packet_from_bytes(rec.payload.empty() ? nullptr : rec.payload.data(),
                                     rec.payload.size(), rec.timestamp);
      if (!raw.owner) {
        if (err) *err = std::string("lmflow_packet_from_bytes failed: ") + lmflow_last_error();
        return false;
      }
      break;
    case RecordTypeKind::I64:
      raw = lmflow_packet_from_i64(rec.i64_val, rec.timestamp);
      if (!raw.owner) {
        if (err) *err = std::string("lmflow_packet_from_i64 failed: ") + lmflow_last_error();
        return false;
      }
      break;
    case RecordTypeKind::F64:
      raw = lmflow_packet_from_f64(rec.f64_val, rec.timestamp);
      if (!raw.owner) {
        if (err) *err = std::string("lmflow_packet_from_f64 failed: ") + lmflow_last_error();
        return false;
      }
      break;
    case RecordTypeKind::Bool:
      raw = lmflow_packet_from_bool(rec.bool_val, rec.timestamp);
      if (!raw.owner) {
        if (err) *err = std::string("lmflow_packet_from_bool failed: ") + lmflow_last_error();
        return false;
      }
      break;
    case RecordTypeKind::Str: {
      std::string text(reinterpret_cast<const char*>(rec.payload.data()), rec.payload.size());
      if (text.find('\0') != std::string::npos) {
        if (err) *err = "recorded Str payload contains embedded NUL byte";
        return false;
      }
      raw = lmflow_packet_from_str(text.c_str(), rec.timestamp);
      if (!raw.owner) {
        if (err) *err = std::string("lmflow_packet_from_str failed: ") + lmflow_last_error();
        return false;
      }
      break;
    }
    case RecordTypeKind::Buffer: {
      const size_t elem_size = lmflow_dtype_size(rec.buf_dtype);
      uint64_t elems = 0;
      if (elem_size == 0 || !ComputeBufferElementCount(rec.buf_ndim, rec.buf_shape.data(), &elems)) {
        if (err) *err = "invalid recorded Buffer shape or dtype";
        return false;
      }
      if (elems * elem_size != rec.payload.size()) {
        if (err) {
          *err = "recorded Buffer byte length mismatch: expected " +
                 std::to_string(elems * elem_size) + ", got " + std::to_string(rec.payload.size());
        }
        return false;
      }
      LMFlowBuffer view{};
      raw = lmflow_packet_new_buffer(rec.buf_ndim, rec.buf_shape.data(), rec.buf_dtype,
                                     rec.timestamp, &view);
      if (!raw.owner) {
        if (err) *err = std::string("lmflow_packet_new_buffer failed: ") + lmflow_last_error();
        return false;
      }
      if (!rec.payload.empty()) {
        std::memcpy(view.data, rec.payload.data(), rec.payload.size());
      }
      break;
    }
    case RecordTypeKind::CustomRaw: {
      if (rec.custom_type_name.empty()) {
        if (err) *err = "recorded custom packet has empty type_name";
        return false;
      }
      const uint64_t expected_id = lmflow_type_id(rec.custom_type_name.c_str());
      if (expected_id < 16u || expected_id != rec.custom_type_id) {
        if (err) {
          *err = "recorded custom type '" + rec.custom_type_name + "' type_id mismatch (" +
                 std::to_string(rec.custom_type_id) + " vs " + std::to_string(expected_id) + ")";
        }
        return false;
      }
      const size_t reg_size = lmflow_type_size(expected_id);
      const size_t reg_align = lmflow_type_align(expected_id);
      if (reg_size == 0 || reg_align == 0) {
        if (err) {
          *err = "custom type '" + rec.custom_type_name +
                 "' is not registered in this process; register its descriptor before replaying";
        }
        return false;
      }
      if (reg_size != rec.custom_type_size || reg_align != rec.custom_type_align ||
          rec.payload.size() != reg_size) {
        if (err) {
          *err = "custom type '" + rec.custom_type_name + "' ABI layout mismatch (recorded size=" +
                 std::to_string(rec.custom_type_size) + ", align=" +
                 std::to_string(rec.custom_type_align) + "; registered size=" +
                 std::to_string(reg_size) + ", align=" + std::to_string(reg_align) + ")";
        }
        return false;
      }
      void* mem = AllocAligned(reg_size, reg_align);
      if (!mem) {
        if (err) *err = "aligned allocation failed for custom type '" + rec.custom_type_name + "'";
        return false;
      }
      std::memcpy(mem, rec.payload.data(), reg_size);
      raw = lmflow_packet_from_custom(mem, expected_id, rec.timestamp, &FreeAligned);
      if (!raw.owner) {
        FreeAligned(mem);
        if (err) *err = std::string("lmflow_packet_from_custom failed: ") + lmflow_last_error();
        return false;
      }
      break;
    }
  }

  for (const MetadataEntry& meta : rec.metadata) {
    LMFlowStatus st = LMFLOW_OK;
    switch (meta.kind) {
      case MetadataKind::I64:
        st = lmflow_packet_set_metadata_i64(&raw, meta.key.c_str(), meta.i64_val);
        break;
      case MetadataKind::F64:
        st = lmflow_packet_set_metadata_f64(&raw, meta.key.c_str(), meta.f64_val);
        break;
      case MetadataKind::Bool:
        st = lmflow_packet_set_metadata_bool(&raw, meta.key.c_str(), meta.bool_val);
        break;
      case MetadataKind::Str:
        st = lmflow_packet_set_metadata_str(&raw, meta.key.c_str(), meta.str_val.c_str());
        break;
    }
    if (st != LMFLOW_OK) {
      lmflow_packet_drop(&raw);
      if (err) {
        *err = "failed to restore metadata key '" + meta.key + "': " + lmflow_last_error();
      }
      return false;
    }
  }

  *out_packet = lmflow::Packet::Adopt(raw);
  return true;
}

class RecordingWriter {
 public:
  bool Open(const std::string& path, const std::vector<std::string>& port_names, bool flush_each,
            std::string* err) {
    Close(nullptr);
    flush_each_ = flush_each;
    records_written_ = 0;
    bytes_written_ = 0;

    if (port_names.empty() || port_names.size() > kMaxPorts) {
      if (err) *err = "invalid port_names count for recording";
      return false;
    }

    out_.open(path, std::ios::binary | std::ios::trunc);
    if (!out_.is_open()) {
      if (err) *err = "failed to open recording file for writing: " + path;
      return false;
    }

    const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();

    std::vector<uint8_t> hdr;
    hdr.reserve(64 + port_names.size() * 16);
    hdr.insert(hdr.end(), kFileMagic.begin(), kFileMagic.end());
    AppendU32(hdr, kFormatVersion);
    AppendU32(hdr, 0u);  // flags
    AppendU32(hdr, static_cast<uint32_t>(port_names.size()));
    AppendI64(hdr, now_us);
    AppendU32(hdr, 0u);  // reserved
    for (uint32_t i = 0; i < static_cast<uint32_t>(port_names.size()); ++i) {
      AppendU32(hdr, i);
      AppendString(hdr, port_names[i]);
    }

    out_.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    if (flush_each_) out_.flush();
    if (!out_.good()) {
      if (err) *err = "failed to write recording header: " + path;
      out_.close();
      return false;
    }
    bytes_written_ += hdr.size();
    return true;
  }

  bool WriteRecord(const RecordedPacket& rec, uint64_t* bytes_out, std::string* err) {
    if (!out_.is_open()) {
      if (err) *err = "recording writer is not open";
      return false;
    }

    std::vector<uint8_t> body;
    body.reserve(64 + rec.payload.size());
    AppendU32(body, rec.port_index);
    AppendI64(body, rec.timestamp);
    AppendU8(body, static_cast<uint8_t>(rec.kind));

    AppendU32(body, static_cast<uint32_t>(rec.metadata.size()));
    for (const MetadataEntry& meta : rec.metadata) {
      AppendString(body, meta.key);
      AppendU8(body, static_cast<uint8_t>(meta.kind));
      switch (meta.kind) {
        case MetadataKind::I64:
          AppendI64(body, meta.i64_val);
          break;
        case MetadataKind::F64:
          AppendF64(body, meta.f64_val);
          break;
        case MetadataKind::Bool:
          AppendU8(body, meta.bool_val ? 1u : 0u);
          break;
        case MetadataKind::Str:
          AppendString(body, meta.str_val);
          break;
      }
    }

    switch (rec.kind) {
      case RecordTypeKind::Empty:
        break;
      case RecordTypeKind::Bytes:
      case RecordTypeKind::Str:
        AppendU64(body, static_cast<uint64_t>(rec.payload.size()));
        body.insert(body.end(), rec.payload.begin(), rec.payload.end());
        break;
      case RecordTypeKind::I64:
        AppendI64(body, rec.i64_val);
        break;
      case RecordTypeKind::F64:
        AppendF64(body, rec.f64_val);
        break;
      case RecordTypeKind::Bool:
        AppendU8(body, rec.bool_val ? 1u : 0u);
        break;
      case RecordTypeKind::Buffer:
        AppendI32(body, rec.buf_ndim);
        AppendI32(body, rec.buf_dtype);
        AppendI32(body, rec.buf_device);
        for (int32_t d = 0; d < rec.buf_ndim; ++d) AppendI64(body, rec.buf_shape[d]);
        AppendU64(body, static_cast<uint64_t>(rec.payload.size()));
        body.insert(body.end(), rec.payload.begin(), rec.payload.end());
        break;
      case RecordTypeKind::CustomRaw:
        AppendU64(body, rec.custom_type_id);
        AppendString(body, rec.custom_type_name);
        AppendU64(body, rec.custom_type_size);
        AppendU64(body, rec.custom_type_align);
        AppendU64(body, static_cast<uint64_t>(rec.payload.size()));
        body.insert(body.end(), rec.payload.begin(), rec.payload.end());
        break;
    }

    if (body.size() > kMaxRecordBodyBytes) {
      if (err) *err = "serialized record exceeds maximum size limit";
      return false;
    }

    const uint32_t crc = ComputeCrc32(body.data(), body.size());
    std::vector<uint8_t> frame;
    frame.reserve(16);
    AppendU32(frame, kRecordMagic);
    AppendU64(frame, static_cast<uint64_t>(body.size()));
    AppendU32(frame, crc);

    out_.write(reinterpret_cast<const char*>(frame.data()),
               static_cast<std::streamsize>(frame.size()));
    out_.write(reinterpret_cast<const char*>(body.data()),
               static_cast<std::streamsize>(body.size()));
    if (flush_each_) out_.flush();
    if (!out_.good()) {
      if (err) *err = "I/O error writing recording record";
      return false;
    }

    const uint64_t written = frame.size() + body.size();
    bytes_written_ += written;
    ++records_written_;
    if (bytes_out) *bytes_out = written;
    return true;
  }

  bool Close(std::string* err) {
    if (!out_.is_open()) return true;
    std::vector<uint8_t> eos;
    eos.reserve(12);
    AppendU32(eos, kEosMagic);
    AppendU64(eos, records_written_);
    out_.write(reinterpret_cast<const char*>(eos.data()), static_cast<std::streamsize>(eos.size()));
    out_.flush();
    const bool ok = out_.good();
    out_.close();
    if (ok) bytes_written_ += eos.size();
    if (!ok && err) *err = "I/O error flushing recording trailer";
    return ok;
  }

  bool is_open() const { return out_.is_open(); }
  uint64_t records_written() const { return records_written_; }
  uint64_t bytes_written() const { return bytes_written_; }

 private:
  std::ofstream out_;
  bool flush_each_ = false;
  uint64_t records_written_ = 0;
  uint64_t bytes_written_ = 0;
};

class RecordingReader {
 public:
  bool Open(const std::string& path, bool verify_crc, bool allow_truncated, std::string* err) {
    Close();
    verify_crc_ = verify_crc;
    allow_truncated_ = allow_truncated;
    records_read_ = 0;
    bytes_read_ = 0;
    eof_reached_ = false;
    eos_found_ = false;

    in_.open(path, std::ios::binary);
    if (!in_.is_open()) {
      if (err) *err = "failed to open recording file for reading: " + path;
      return false;
    }

    std::array<uint8_t, 32> fixed{};
    in_.read(reinterpret_cast<char*>(fixed.data()), static_cast<std::streamsize>(fixed.size()));
    if (in_.gcount() != static_cast<std::streamsize>(fixed.size())) {
      if (err) *err = "recording file is truncated in header: " + path;
      Close();
      return false;
    }
    bytes_read_ += fixed.size();

    if (std::memcmp(fixed.data(), kFileMagic.data(), kFileMagic.size()) != 0) {
      if (err) *err = "invalid recording magic header (expected LMREC01): " + path;
      Close();
      return false;
    }

    ByteCursor cur(fixed.data() + 8, fixed.size() - 8);
    uint32_t port_count = 0;
    uint32_t reserved = 0;
    if (!cur.ReadU32(&header_.version) || !cur.ReadU32(&header_.flags) ||
        !cur.ReadU32(&port_count) || !cur.ReadI64(&header_.created_unix_us) ||
        !cur.ReadU32(&reserved)) {
      if (err) *err = "failed to decode recording header";
      Close();
      return false;
    }
    if (header_.version != kFormatVersion) {
      if (err) {
        *err = "unsupported recording format version " + std::to_string(header_.version) +
               " (supported: " + std::to_string(kFormatVersion) + ")";
      }
      Close();
      return false;
    }
    if (port_count == 0 || port_count > kMaxPorts) {
      if (err) *err = "invalid recording port count " + std::to_string(port_count);
      Close();
      return false;
    }

    header_.ports.clear();
    header_.ports.reserve(port_count);
    for (uint32_t i = 0; i < port_count; ++i) {
      std::array<uint8_t, 8> p_hdr{};
      in_.read(reinterpret_cast<char*>(p_hdr.data()), static_cast<std::streamsize>(p_hdr.size()));
      if (in_.gcount() != 8) {
        if (err) *err = "recording file truncated in port table";
        Close();
        return false;
      }
      bytes_read_ += 8;
      ByteCursor pcur(p_hdr.data(), p_hdr.size());
      uint32_t idx = 0;
      uint32_t name_len = 0;
      if (!pcur.ReadU32(&idx) || !pcur.ReadU32(&name_len) || name_len > 65536u) {
        if (err) *err = "invalid port table entry in recording";
        Close();
        return false;
      }
      std::string name(name_len, '\0');
      if (name_len > 0) {
        in_.read(name.data(), static_cast<std::streamsize>(name_len));
        if (in_.gcount() != static_cast<std::streamsize>(name_len)) {
          if (err) *err = "recording file truncated reading port name";
          Close();
          return false;
        }
        bytes_read_ += name_len;
      }
      if (idx != i) {
        if (err) *err = "non-sequential port index in recording header";
        Close();
        return false;
      }
      header_.ports.push_back(RecordedPort{idx, std::move(name)});
    }
    return true;
  }

  enum class ReadStatus {
    Ok,
    Eof,
    Error,
  };

  ReadStatus ReadNext(RecordedPacket* out, uint64_t* bytes_consumed, std::string* err) {
    if (bytes_consumed) *bytes_consumed = 0;
    if (eof_reached_) return ReadStatus::Eof;
    if (!in_.is_open()) {
      if (err) *err = "recording reader is not open";
      return ReadStatus::Error;
    }

    std::array<uint8_t, 4> magic_buf{};
    in_.read(reinterpret_cast<char*>(magic_buf.data()), 4);
    const std::streamsize got_magic = in_.gcount();
    if (got_magic == 0) {
      eof_reached_ = true;
      if (!eos_found_ && !allow_truncated_) {
        if (err) {
          *err = "recording file ended without EOS1 trailer (set allow_truncated=true to recover)";
        }
        return ReadStatus::Error;
      }
      return ReadStatus::Eof;
    }
    if (got_magic < 4) {
      eof_reached_ = true;
      if (allow_truncated_) return ReadStatus::Eof;
      if (err) *err = "truncated record magic at end of recording";
      return ReadStatus::Error;
    }

    uint32_t magic = 0;
    ByteCursor mcur(magic_buf.data(), 4);
    mcur.ReadU32(&magic);

    if (magic == kEosMagic) {
      std::array<uint8_t, 8> count_buf{};
      in_.read(reinterpret_cast<char*>(count_buf.data()), 8);
      if (in_.gcount() != 8) {
        eof_reached_ = true;
        if (allow_truncated_) return ReadStatus::Eof;
        if (err) *err = "truncated EOS1 trailer";
        return ReadStatus::Error;
      }
      uint64_t declared_total = 0;
      ByteCursor ccur(count_buf.data(), 8);
      ccur.ReadU64(&declared_total);
      bytes_read_ += 12;
      if (bytes_consumed) *bytes_consumed = 12;
      eos_found_ = true;
      eof_reached_ = true;
      if (declared_total != records_read_) {
        if (err) {
          *err = "EOS1 record count mismatch: header says " + std::to_string(declared_total) +
                 ", read " + std::to_string(records_read_);
        }
        return ReadStatus::Error;
      }
      return ReadStatus::Eof;
    }

    if (magic != kRecordMagic) {
      if (err) *err = "corrupted record framing: unexpected magic " + std::to_string(magic);
      return ReadStatus::Error;
    }

    std::array<uint8_t, 12> frame_rest{};
    in_.read(reinterpret_cast<char*>(frame_rest.data()), 12);
    if (in_.gcount() != 12) {
      eof_reached_ = true;
      if (allow_truncated_) return ReadStatus::Eof;
      if (err) *err = "truncated record frame header";
      return ReadStatus::Error;
    }
    uint64_t body_len = 0;
    uint32_t expected_crc = 0;
    ByteCursor fcur(frame_rest.data(), 12);
    fcur.ReadU64(&body_len);
    fcur.ReadU32(&expected_crc);
    if (body_len == 0 || body_len > kMaxRecordBodyBytes) {
      if (err) *err = "invalid record body length " + std::to_string(body_len);
      return ReadStatus::Error;
    }

    std::vector<uint8_t> body(static_cast<size_t>(body_len));
    in_.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body_len));
    if (static_cast<uint64_t>(in_.gcount()) != body_len) {
      eof_reached_ = true;
      if (allow_truncated_) return ReadStatus::Eof;
      if (err) *err = "truncated record body (expected " + std::to_string(body_len) + " bytes)";
      return ReadStatus::Error;
    }

    if (verify_crc_) {
      const uint32_t actual_crc = ComputeCrc32(body.data(), body.size());
      if (actual_crc != expected_crc) {
        if (err) {
          *err = "CRC32 mismatch on record #" + std::to_string(records_read_) + " (expected " +
                 std::to_string(expected_crc) + ", got " + std::to_string(actual_crc) + ")";
        }
        return ReadStatus::Error;
      }
    }

    ByteCursor bcur(body.data(), body.size());
    RecordedPacket rec;
    uint8_t kind_u8 = 0;
    uint32_t meta_count = 0;
    if (!bcur.ReadU32(&rec.port_index) || !bcur.ReadI64(&rec.timestamp) || !bcur.ReadU8(&kind_u8) ||
        !bcur.ReadU32(&meta_count)) {
      if (err) *err = "corrupted record header fields";
      return ReadStatus::Error;
    }
    if (rec.port_index >= header_.ports.size()) {
      if (err) *err = "record port_index out of range: " + std::to_string(rec.port_index);
      return ReadStatus::Error;
    }
    if (kind_u8 > static_cast<uint8_t>(RecordTypeKind::CustomRaw)) {
      if (err) *err = "unknown record type_kind " + std::to_string(kind_u8);
      return ReadStatus::Error;
    }
    if (meta_count > kMaxMetadataEntries) {
      if (err) *err = "excessive metadata entries in record";
      return ReadStatus::Error;
    }
    rec.kind = static_cast<RecordTypeKind>(kind_u8);

    rec.metadata.reserve(meta_count);
    for (uint32_t m = 0; m < meta_count; ++m) {
      MetadataEntry entry;
      uint8_t mkind = 0;
      if (!bcur.ReadString(&entry.key) || !bcur.ReadU8(&mkind)) {
        if (err) *err = "corrupted metadata header";
        return ReadStatus::Error;
      }
      switch (static_cast<MetadataKind>(mkind)) {
        case MetadataKind::I64:
          entry.kind = MetadataKind::I64;
          if (!bcur.ReadI64(&entry.i64_val)) {
            if (err) *err = "corrupted metadata i64";
            return ReadStatus::Error;
          }
          break;
        case MetadataKind::F64:
          entry.kind = MetadataKind::F64;
          if (!bcur.ReadF64(&entry.f64_val)) {
            if (err) *err = "corrupted metadata f64";
            return ReadStatus::Error;
          }
          break;
        case MetadataKind::Bool: {
          entry.kind = MetadataKind::Bool;
          uint8_t bv = 0;
          if (!bcur.ReadU8(&bv) || bv > 1u) {
            if (err) *err = "corrupted metadata bool";
            return ReadStatus::Error;
          }
          entry.bool_val = (bv != 0u);
          break;
        }
        case MetadataKind::Str:
          entry.kind = MetadataKind::Str;
          if (!bcur.ReadString(&entry.str_val)) {
            if (err) *err = "corrupted metadata str";
            return ReadStatus::Error;
          }
          break;
        default:
          if (err) *err = "unknown metadata kind " + std::to_string(mkind);
          return ReadStatus::Error;
      }
      rec.metadata.push_back(std::move(entry));
    }

    switch (rec.kind) {
      case RecordTypeKind::Empty:
        break;
      case RecordTypeKind::Bytes:
      case RecordTypeKind::Str: {
        uint64_t len = 0;
        if (!bcur.ReadU64(&len) || !bcur.ReadBytes(&rec.payload, len)) {
          if (err) *err = "corrupted Bytes/Str payload";
          return ReadStatus::Error;
        }
        break;
      }
      case RecordTypeKind::I64:
        if (!bcur.ReadI64(&rec.i64_val)) {
          if (err) *err = "corrupted I64 payload";
          return ReadStatus::Error;
        }
        break;
      case RecordTypeKind::F64:
        if (!bcur.ReadF64(&rec.f64_val)) {
          if (err) *err = "corrupted F64 payload";
          return ReadStatus::Error;
        }
        break;
      case RecordTypeKind::Bool: {
        uint8_t bv = 0;
        if (!bcur.ReadU8(&bv) || bv > 1u) {
          if (err) *err = "corrupted Bool payload";
          return ReadStatus::Error;
        }
        rec.bool_val = (bv != 0u);
        break;
      }
      case RecordTypeKind::Buffer: {
        if (!bcur.ReadI32(&rec.buf_ndim) || !bcur.ReadI32(&rec.buf_dtype) ||
            !bcur.ReadI32(&rec.buf_device)) {
          if (err) *err = "corrupted Buffer descriptor";
          return ReadStatus::Error;
        }
        if (rec.buf_ndim < 1 || rec.buf_ndim > LMFLOW_MAX_DIMS) {
          if (err) *err = "invalid Buffer ndim in recording";
          return ReadStatus::Error;
        }
        rec.buf_shape.fill(0);
        for (int32_t d = 0; d < rec.buf_ndim; ++d) {
          if (!bcur.ReadI64(&rec.buf_shape[d])) {
            if (err) *err = "corrupted Buffer shape";
            return ReadStatus::Error;
          }
        }
        uint64_t len = 0;
        if (!bcur.ReadU64(&len) || !bcur.ReadBytes(&rec.payload, len)) {
          if (err) *err = "corrupted Buffer payload";
          return ReadStatus::Error;
        }
        break;
      }
      case RecordTypeKind::CustomRaw: {
        uint64_t len = 0;
        if (!bcur.ReadU64(&rec.custom_type_id) || !bcur.ReadString(&rec.custom_type_name) ||
            !bcur.ReadU64(&rec.custom_type_size) || !bcur.ReadU64(&rec.custom_type_align) ||
            !bcur.ReadU64(&len) || !bcur.ReadBytes(&rec.payload, len)) {
          if (err) *err = "corrupted CustomRaw payload";
          return ReadStatus::Error;
        }
        break;
      }
    }

    if (!bcur.at_end()) {
      if (err) *err = "unexpected trailing bytes inside record body";
      return ReadStatus::Error;
    }

    const uint64_t total_frame_bytes = 16u + body_len;
    bytes_read_ += total_frame_bytes;
    ++records_read_;
    if (bytes_consumed) *bytes_consumed = total_frame_bytes;
    *out = std::move(rec);
    return ReadStatus::Ok;
  }

  void Close() {
    if (in_.is_open()) in_.close();
  }

  const RecordingHeader& header() const { return header_; }
  uint64_t records_read() const { return records_read_; }
  uint64_t bytes_read() const { return bytes_read_; }
  bool eos_found() const { return eos_found_; }

 private:
  std::ifstream in_;
  RecordingHeader header_;
  bool verify_crc_ = true;
  bool allow_truncated_ = false;
  uint64_t records_read_ = 0;
  uint64_t bytes_read_ = 0;
  bool eof_reached_ = false;
  bool eos_found_ = false;
};

}  // namespace lmflow_record

#endif  // LMFLOW_RECORD_FORMAT_HPP_
