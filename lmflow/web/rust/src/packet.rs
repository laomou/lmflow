//! Packet and zero-copy linear-memory buffer bindings for `@lmflow/web`.

use lmflow::metadata::MetadataValue;
use lmflow::packet::{BufferData, Builtin};
use lmflow::{Packet, Timestamp};
use wasm_bindgen::prelude::*;

use crate::{js_error, map_err};

/// Ownership-tracked Packet handle exposed to JavaScript.
#[wasm_bindgen]
pub struct WasmPacket {
    inner: Option<Packet>,
}

impl WasmPacket {
    pub(crate) fn from_core(packet: Packet) -> Self {
        Self {
            inner: Some(packet),
        }
    }

    pub(crate) fn as_core(&self) -> Result<&Packet, JsValue> {
        self.inner.as_ref().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "Packet has already been moved/consumed",
            )
        })
    }

    pub(crate) fn as_core_mut(&mut self) -> Result<&mut Packet, JsValue> {
        self.inner.as_mut().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "Packet has already been moved/consumed",
            )
        })
    }

    pub(crate) fn take_core(&mut self) -> Result<Packet, JsValue> {
        self.inner.take().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "Packet has already been moved/consumed",
            )
        })
    }

    pub(crate) fn clone_core(&self) -> Result<Packet, JsValue> {
        Ok(self.as_core()?.clone())
    }
}

#[wasm_bindgen]
impl WasmPacket {
    pub fn empty() -> Self {
        Self::from_core(Packet::empty())
    }

    pub fn from_i64(value: i64, ts: Option<i64>) -> Self {
        let pkt = Packet::from_i64(value);
        Self::from_core(apply_ts(pkt, ts))
    }

    pub fn from_f64(value: f64, ts: Option<i64>) -> Self {
        let pkt = Packet::from_f64(value);
        Self::from_core(apply_ts(pkt, ts))
    }

    pub fn from_bool(value: bool, ts: Option<i64>) -> Self {
        let pkt = Packet::from_bool(value);
        Self::from_core(apply_ts(pkt, ts))
    }

    pub fn from_string(value: &str, ts: Option<i64>) -> Self {
        let pkt = Packet::from_string(value);
        Self::from_core(apply_ts(pkt, ts))
    }

    pub fn from_bytes(bytes: &[u8], ts: Option<i64>) -> Self {
        let pkt = Packet::from_bytes(bytes.to_vec());
        Self::from_core(apply_ts(pkt, ts))
    }

    /// Allocate a contiguous N-dimensional buffer packet and copy `bytes` into it.
    ///
    /// For zero-copy input writes directly into WASM linear memory, prefer [`WasmBuffer::alloc`]
    /// followed by [`WasmBuffer::into_packet`].
    pub fn from_buffer_copy(
        shape: &[i32],
        dtype: i32,
        bytes: &[u8],
        ts: Option<i64>,
    ) -> Result<WasmPacket, JsValue> {
        let shape_i64: Vec<i64> = shape.iter().map(|&d| i64::from(d)).collect();
        let mut buf = BufferData::new(&shape_i64, dtype).map_err(map_err)?;
        if bytes.len() != buf.bytes.len() {
            return Err(js_error(
                lmflow::status::code::INVALID_ARG,
                format!(
                    "buffer byte length mismatch: expected {} bytes for shape {:?}, got {}",
                    buf.bytes.len(),
                    shape,
                    bytes.len()
                ),
            ));
        }
        buf.bytes.copy_from_slice(bytes);
        let pkt = Packet::from_builtin(Builtin::Buffer(buf));
        Ok(Self::from_core(apply_ts(pkt, ts)))
    }

    /// Cheap reference-counted shallow clone of this packet (no payload copy).
    pub fn clone_packet(&self) -> Result<WasmPacket, JsValue> {
        Ok(Self::from_core(self.clone_core()?))
    }

    pub fn is_consumed(&self) -> bool {
        self.inner.is_none()
    }

    pub fn is_empty(&self) -> Result<bool, JsValue> {
        Ok(self.as_core()?.is_empty())
    }

    pub fn type_id(&self) -> Result<u64, JsValue> {
        Ok(self.as_core()?.type_id())
    }

    pub fn type_name(&self) -> Result<String, JsValue> {
        Ok(lmflow::packet::type_name(self.as_core()?.type_id()))
    }

    pub fn timestamp(&self) -> Result<i64, JsValue> {
        Ok(self.as_core()?.timestamp().0)
    }

    pub fn set_timestamp(&mut self, ts: i64) -> Result<(), JsValue> {
        self.as_core_mut()?.set_timestamp(Timestamp(ts));
        Ok(())
    }

    pub fn byte_size(&self) -> Result<f64, JsValue> {
        Ok(self.as_core()?.byte_size() as f64)
    }

    pub fn ref_count(&self) -> Result<usize, JsValue> {
        Ok(self.as_core()?.ref_count())
    }

    pub fn as_i64(&self) -> Result<Option<i64>, JsValue> {
        Ok(self.as_core()?.as_i64())
    }

    pub fn as_f64(&self) -> Result<Option<f64>, JsValue> {
        Ok(self.as_core()?.as_f64())
    }

    pub fn as_bool(&self) -> Result<Option<bool>, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Bool(v)) => Some(*v),
            _ => None,
        })
    }

    pub fn as_string(&self) -> Result<Option<String>, JsValue> {
        Ok(self.as_core()?.as_str().map(str::to_owned))
    }

    /// Copy raw payload bytes (for `BYTES` or `BUFFER` packets) into a new JS `Uint8Array`.
    pub fn copy_bytes(&self) -> Result<Option<Vec<u8>>, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Bytes(v)) => Some(v.clone()),
            Some(Builtin::Buffer(b)) => Some(b.bytes.to_vec()),
            _ => None,
        })
    }

    /// Byte pointer into WASM linear memory for `BYTES` or `BUFFER` payloads (0 otherwise).
    ///
    /// Valid while this packet remains alive and before any `WebAssembly.Memory.grow()`.
    pub fn buffer_ptr(&self) -> Result<usize, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Bytes(v)) => v.as_ptr() as usize,
            Some(Builtin::Buffer(b)) => b.bytes.as_ptr() as usize,
            _ => 0,
        })
    }

    /// Byte length of the linear-memory slice pointed to by [`Self::buffer_ptr`].
    pub fn buffer_len(&self) -> Result<usize, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Bytes(v)) => v.len(),
            Some(Builtin::Buffer(b)) => b.bytes.len(),
            _ => 0,
        })
    }

    /// Element dtype code (`LMFLOW_DTYPE_*`) for `BUFFER` packets, or `-1` for non-buffers.
    pub fn buffer_dtype(&self) -> Result<i32, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Buffer(b)) => b.dtype,
            _ => -1,
        })
    }

    /// Shape dimensions for `BUFFER` packets (empty for non-buffers).
    pub fn buffer_shape(&self) -> Result<Vec<i32>, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Buffer(b)) => b.shape_slice().iter().map(|&d| d as i32).collect(),
            _ => Vec::new(),
        })
    }

    /// Byte strides for `BUFFER` packets (empty for non-buffers).
    pub fn buffer_strides(&self) -> Result<Vec<i32>, JsValue> {
        Ok(match self.as_core()?.as_builtin() {
            Some(Builtin::Buffer(b)) => b.strides[..b.ndim as usize]
                .iter()
                .map(|&s| s as i32)
                .collect(),
            _ => Vec::new(),
        })
    }

    /// Prepare a `BYTES` or `BUFFER` packet for in-place zero-copy mutation (copy-on-write if
    /// shared, zero copies when `ref_count() == 1`). Returns the writable byte pointer.
    pub fn make_mutable_ptr(&mut self) -> Result<usize, JsValue> {
        let builtin = self
            .as_core_mut()?
            .make_mutable_builtin()
            .map_err(map_err)?;
        match builtin {
            Builtin::Bytes(v) => Ok(v.as_mut_ptr() as usize),
            Builtin::Buffer(b) => Ok(b.bytes.as_mut_ptr() as usize),
            _ => Err(js_error(
                lmflow::status::code::INVALID_ARG,
                "make_mutable_ptr requires a BYTES or BUFFER packet",
            )),
        }
    }

    pub fn set_metadata_bool(&mut self, key: &str, value: bool) -> Result<(), JsValue> {
        self.as_core_mut()?
            .set_metadata(key, MetadataValue::Bool(value));
        Ok(())
    }

    pub fn set_metadata_i64(&mut self, key: &str, value: i64) -> Result<(), JsValue> {
        self.as_core_mut()?
            .set_metadata(key, MetadataValue::I64(value));
        Ok(())
    }

    pub fn set_metadata_f64(&mut self, key: &str, value: f64) -> Result<(), JsValue> {
        self.as_core_mut()?
            .set_metadata(key, MetadataValue::F64(value));
        Ok(())
    }

    pub fn set_metadata_string(&mut self, key: &str, value: &str) -> Result<(), JsValue> {
        self.as_core_mut()?
            .set_metadata(key, MetadataValue::String(value.to_string()));
        Ok(())
    }

    pub fn has_metadata(&self, key: &str) -> Result<bool, JsValue> {
        Ok(self.as_core()?.has_metadata(key))
    }

    pub fn remove_metadata(&mut self, key: &str) -> Result<bool, JsValue> {
        Ok(self.as_core_mut()?.remove_metadata(key).is_some())
    }

    pub fn metadata_keys(&self) -> Result<Vec<String>, JsValue> {
        Ok(self.as_core()?.metadata_keys().map(str::to_owned).collect())
    }

    pub fn metadata_json(&self, key: &str) -> Result<Option<String>, JsValue> {
        Ok(self.as_core()?.metadata_value(key).map(|v| match v {
            MetadataValue::Bool(b) => serde_json::json!({ "type": "bool", "value": b }).to_string(),
            MetadataValue::I64(i) => {
                serde_json::json!({ "type": "int", "value": i.to_string() }).to_string()
            }
            MetadataValue::F64(f) => serde_json::json!({ "type": "float", "value": f }).to_string(),
            MetadataValue::String(s) => {
                serde_json::json!({ "type": "str", "value": s }).to_string()
            }
        }))
    }
}

/// Zero-copy staging buffer backed by LMFlow's 8-byte-aligned `BufferData` in WASM linear memory.
///
/// Write directly into `new Uint8Array(wasmMemory().buffer, buf.ptr(), buf.byte_len())` (or
/// `Uint8ClampedArray` / `Float32Array`), then call [`WasmBuffer::into_packet`] to move ownership
/// into a `WasmPacket` with **zero memory copies**.
#[wasm_bindgen]
pub struct WasmBuffer {
    inner: Option<BufferData>,
}

#[wasm_bindgen]
impl WasmBuffer {
    pub fn alloc(shape: &[i32], dtype: i32) -> Result<WasmBuffer, JsValue> {
        let shape_i64: Vec<i64> = shape.iter().map(|&d| i64::from(d)).collect();
        let buf = BufferData::new(&shape_i64, dtype).map_err(map_err)?;
        Ok(Self { inner: Some(buf) })
    }

    pub fn ptr(&self) -> Result<usize, JsValue> {
        let buf = self.inner.as_ref().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "WasmBuffer has already been moved into a Packet",
            )
        })?;
        Ok(buf.bytes.as_ptr() as usize)
    }

    pub fn byte_len(&self) -> Result<usize, JsValue> {
        let buf = self.inner.as_ref().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "WasmBuffer has already been moved into a Packet",
            )
        })?;
        Ok(buf.bytes.len())
    }

    pub fn dtype(&self) -> Result<i32, JsValue> {
        let buf = self.inner.as_ref().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "WasmBuffer has already been moved into a Packet",
            )
        })?;
        Ok(buf.dtype)
    }

    pub fn shape(&self) -> Result<Vec<i32>, JsValue> {
        let buf = self.inner.as_ref().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "WasmBuffer has already been moved into a Packet",
            )
        })?;
        Ok(buf.shape_slice().iter().map(|&d| d as i32).collect())
    }

    /// Move ownership of this linear-memory buffer into a `WasmPacket` with zero copies.
    pub fn into_packet(&mut self, ts: Option<i64>) -> Result<WasmPacket, JsValue> {
        let buf = self.inner.take().ok_or_else(|| {
            js_error(
                lmflow::status::code::STATE,
                "WasmBuffer has already been moved into a Packet",
            )
        })?;
        let pkt = Packet::from_builtin(Builtin::Buffer(buf));
        Ok(WasmPacket::from_core(apply_ts(pkt, ts)))
    }
}

fn apply_ts(pkt: Packet, ts: Option<i64>) -> Packet {
    match ts {
        Some(v) => pkt.at(Timestamp(v)),
        None => pkt,
    }
}
