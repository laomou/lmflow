"""Zero-copy DLPack interoperability tests for LMFlowBuffer and LMFlowGpuBuffer."""

from __future__ import annotations

import ctypes
import gc
import threading
import weakref

import numpy as np
import pytest

import lmflow


DLPACK_MAJOR_VERSION = 1
DLPACK_MINOR_VERSION = 0
DLPACK_FLAG_READ_ONLY = 1 << 0
DLPACK_FLAG_IS_COPIED = 1 << 1

K_DL_CPU = 1
K_DL_CUDA = 2
K_DL_CUDA_HOST = 3
K_DL_VULKAN = 7
K_DL_ROCM_HOST = 11

K_DL_INT = 0
K_DL_UINT = 1
K_DL_FLOAT = 2
K_DL_BOOL = 6


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_LEGACY_DELETER_T = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _LEGACY_DELETER_T),
]


class _DLManagedTensorVersioned(ctypes.Structure):
    pass


_VERSIONED_DELETER_T = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensorVersioned))
_DLManagedTensorVersioned._fields_ = [
    ("version", _DLPackVersion),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _VERSIONED_DELETER_T),
    ("flags", ctypes.c_uint64),
    ("dl_tensor", _DLTensor),
]


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

_PyCapsule_GetName = ctypes.pythonapi.PyCapsule_GetName
_PyCapsule_GetName.restype = ctypes.c_char_p
_PyCapsule_GetName.argtypes = [ctypes.py_object]

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.restype = ctypes.c_void_p
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def _dltype_for_numpy(dtype: np.dtype) -> _DLDataType:
    dt = np.dtype(dtype)
    if dt == np.bool_:
        return _DLDataType(K_DL_BOOL, 8, 1)
    if dt.kind == "i":
        return _DLDataType(K_DL_INT, dt.itemsize * 8, 1)
    if dt.kind == "u":
        return _DLDataType(K_DL_UINT, dt.itemsize * 8, 1)
    if dt.kind == "f":
        return _DLDataType(K_DL_FLOAT, dt.itemsize * 8, 1)
    raise ValueError(f"unsupported dtype in test helper: {dt}")


class _CustomDLPackProducer:
    """Minimal framework-agnostic DLPack producer with deterministic deleter tracking."""

    def __init__(
        self,
        array: np.ndarray,
        *,
        device_type: int = K_DL_CPU,
        device_id: int = 0,
        versioned: bool = False,
        omit_strides: bool = False,
        byte_offset: int = 0,
        override_strides: tuple[int, ...] | None = None,
        override_dtype: _DLDataType | None = None,
        legacy_only_signature: bool = False,
    ) -> None:
        self._array = array
        self.device_type = device_type
        self.device_id = device_id
        self.versioned = versioned
        self.omit_strides = omit_strides
        self.byte_offset = byte_offset
        self.override_strides = override_strides
        self.override_dtype = override_dtype
        self.legacy_only_signature = legacy_only_signature
        self.deleter_calls = 0
        self.deleter_threads: list[int] = []
        self._live_holders: list[object] = []

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self.device_type, self.device_id)

    def __dlpack__(self, *args, **kwargs):
        if self.legacy_only_signature and ("max_version" in kwargs or args):
            raise TypeError("legacy producer does not accept max_version")

        arr = self._array
        shape_arr = (ctypes.c_int64 * arr.ndim)(*arr.shape)
        if self.omit_strides:
            strides_arr = None
            strides_ptr = ctypes.POINTER(ctypes.c_int64)()
        else:
            if self.override_strides is not None:
                elem_strides = self.override_strides
            else:
                elem_strides = tuple(s // arr.itemsize for s in arr.strides)
            strides_arr = (ctypes.c_int64 * arr.ndim)(*elem_strides)
            strides_ptr = strides_arr

        base_ptr = arr.__array_interface__["data"][0] - self.byte_offset
        dl_tensor = _DLTensor(
            data=base_ptr,
            device=_DLDevice(self.device_type, self.device_id),
            ndim=arr.ndim,
            dtype=self.override_dtype or _dltype_for_numpy(arr.dtype),
            shape=shape_arr,
            strides=strides_ptr,
            byte_offset=self.byte_offset,
        )

        holder = {"arr": arr, "shape": shape_arr, "strides": strides_arr}
        use_v1 = self.versioned and kwargs.get("max_version") is not None

        if use_v1:
            def _on_delete(_ptr) -> None:
                self.deleter_calls += 1
                self.deleter_threads.append(threading.get_ident())
                if holder in self._live_holders:
                    self._live_holders.remove(holder)

            cb = _VERSIONED_DELETER_T(_on_delete)
            managed = _DLManagedTensorVersioned(
                version=_DLPackVersion(DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION),
                manager_ctx=None,
                deleter=cb,
                flags=DLPACK_FLAG_READ_ONLY,
                dl_tensor=dl_tensor,
            )
            holder["cb"] = cb
            holder["managed"] = managed
            self._live_holders.append(holder)
            return _PyCapsule_New(ctypes.addressof(managed), b"dltensor_versioned", None)

        def _on_delete_legacy(_ptr) -> None:
            self.deleter_calls += 1
            self.deleter_threads.append(threading.get_ident())
            if holder in self._live_holders:
                self._live_holders.remove(holder)

        cb = _LEGACY_DELETER_T(_on_delete_legacy)
        managed = _DLManagedTensor(
            dl_tensor=dl_tensor,
            manager_ctx=None,
            deleter=cb,
        )
        holder["cb"] = cb
        holder["managed"] = managed
        self._live_holders.append(holder)
        return _PyCapsule_New(ctypes.addressof(managed), b"dltensor", None)


@pytest.mark.parametrize(
    "dtype",
    [
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
    ],
)
def test_packet_export_dlpack_all_dtypes_zero_copy(dtype):
    src = np.arange(12, dtype=dtype).reshape(3, 4)
    pkt = lmflow.Packet.from_numpy(src, ts=7)
    assert pkt.__dlpack_device__() == (K_DL_CPU, 0)

    view = np.from_dlpack(pkt)
    assert view.dtype == src.dtype
    assert view.shape == src.shape
    np.testing.assert_array_equal(view, src)
    assert view.__array_interface__["data"][0] == src.__array_interface__["data"][0]


def test_packet_export_dlpack_legacy_and_versioned_capsules():
    src = np.arange(8, dtype=np.float32).reshape(2, 4)
    pkt = lmflow.Packet.from_numpy(src)

    cap_legacy = pkt.__dlpack__()
    assert _PyCapsule_GetName(cap_legacy) == b"dltensor"
    pkt2 = lmflow.Packet.from_dlpack(cap_legacy)
    assert _PyCapsule_GetName(cap_legacy) == b"used_dltensor"
    assert pkt2.as_numpy().__array_interface__["data"][0] == src.__array_interface__["data"][0]
    with pytest.raises(ValueError, match="already been consumed"):
        lmflow.Packet.from_dlpack(cap_legacy)

    cap_v1 = pkt.__dlpack__(max_version=(1, 0))
    assert _PyCapsule_GetName(cap_v1) == b"dltensor_versioned"
    ptr_v1 = _PyCapsule_GetPointer(cap_v1, b"dltensor_versioned")
    managed_v1 = _DLManagedTensorVersioned.from_address(ptr_v1)
    assert (managed_v1.version.major, managed_v1.version.minor) == (1, 0)
    assert managed_v1.flags & DLPACK_FLAG_READ_ONLY
    assert not (managed_v1.flags & DLPACK_FLAG_IS_COPIED)
    pkt3 = lmflow.Packet.from_dlpack(cap_v1)
    assert pkt3.as_numpy().__array_interface__["data"][0] == src.__array_interface__["data"][0]

    cap_copy = pkt.__dlpack__(max_version=(1, 0), copy=True)
    ptr_copy = _PyCapsule_GetPointer(cap_copy, b"dltensor_versioned")
    managed_copy = _DLManagedTensorVersioned.from_address(ptr_copy)
    assert managed_copy.flags & DLPACK_FLAG_READ_ONLY
    assert managed_copy.flags & DLPACK_FLAG_IS_COPIED
    assert managed_copy.dl_tensor.data != src.__array_interface__["data"][0]
    pkt_copy = lmflow.Packet.from_dlpack(cap_copy)
    np.testing.assert_array_equal(pkt_copy.as_numpy(), src)


def test_unconsumed_capsule_destructor_releases_packet():
    src = np.arange(16, dtype=np.int32)
    pkt = lmflow.Packet.from_numpy(src)
    assert not src.flags.writeable

    cap_legacy = pkt.__dlpack__()
    cap_v1 = pkt.__dlpack__(max_version=(1, 0))
    del pkt
    gc.collect()
    assert not src.flags.writeable

    del cap_legacy
    del cap_v1
    gc.collect()
    assert src.flags.writeable


def test_dlpack_export_revokes_mutable_views_and_rejects_invalid_requests():
    src = np.arange(6, dtype=np.float32)
    pkt = lmflow.Packet.from_numpy(src.copy())
    mutable = pkt.make_mutable()
    assert mutable.flags.writeable

    view = np.from_dlpack(pkt)
    assert not mutable.flags.writeable
    np.testing.assert_array_equal(view, src)

    with pytest.raises(BufferError, match="cross-device"):
        pkt.__dlpack__(dl_device=(K_DL_CUDA, 0))

    p_int = lmflow.Packet.from_int(42)
    with pytest.raises(BufferError):
        p_int.__dlpack_device__()
    with pytest.raises(BufferError):
        p_int.__dlpack__()

    with pytest.raises(BufferError):
        lmflow.Packet().__dlpack__()


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize("omit_strides", [False, True])
def test_from_dlpack_zero_copy_and_deleter_lifetime(versioned, omit_strides):
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    expected_addr = arr.__array_interface__["data"][0]
    producer = _CustomDLPackProducer(arr, versioned=versioned, omit_strides=omit_strides)
    ref = weakref.ref(arr)

    pkt = lmflow.from_dlpack(producer, ts=100)
    assert pkt.timestamp == 100
    assert producer.deleter_calls == 0

    del arr
    gc.collect()
    assert ref() is not None

    view = np.from_dlpack(pkt)
    assert view.__array_interface__["data"][0] == expected_addr
    assert view.shape == (2, 3, 4)
    np.testing.assert_array_equal(view, np.arange(24, dtype=np.float32).reshape(2, 3, 4))

    del pkt
    gc.collect()
    assert producer.deleter_calls == 0
    np.testing.assert_array_equal(view, np.arange(24, dtype=np.float32).reshape(2, 3, 4))

    del view
    gc.collect()
    assert producer.deleter_calls == 1


def test_from_dlpack_legacy_signature_byte_offset_and_host_pinned():
    raw = np.arange(32, dtype=np.float32)
    sliced = raw[4:16].reshape(3, 4)
    producer = _CustomDLPackProducer(
        sliced,
        device_type=K_DL_CUDA_HOST,
        byte_offset=16,
        legacy_only_signature=True,
    )
    pkt = lmflow.Packet.from_dlpack(producer, ts=5)
    view = pkt.as_numpy()
    assert view.__array_interface__["data"][0] == sliced.__array_interface__["data"][0]
    np.testing.assert_array_equal(view, sliced)
    del view, pkt
    gc.collect()
    assert producer.deleter_calls == 1


def test_from_dlpack_non_contiguous_strided_and_misaligned_copy():
    base = np.arange(48, dtype=np.float32).reshape(6, 8)
    strided = base[::2, ::2]
    pkt = lmflow.from_dlpack(strided)
    out = np.from_dlpack(pkt)
    assert out.__array_interface__["data"][0] == strided.__array_interface__["data"][0]
    np.testing.assert_array_equal(out, strided)

    raw_bytes = np.zeros(32, dtype=np.uint8)
    misaligned = np.ndarray((4,), dtype=np.float32, buffer=raw_bytes.data, offset=1)
    misaligned[:] = [1.5, 2.5, 3.5, 4.5]
    producer = _CustomDLPackProducer(misaligned)
    pkt_aligned = lmflow.from_dlpack(producer)
    assert producer.deleter_calls == 1
    out_aligned = pkt_aligned.as_numpy()
    assert out_aligned.__array_interface__["data"][0] % 4 == 0
    np.testing.assert_array_equal(out_aligned, misaligned)


def test_from_dlpack_error_paths_always_invoke_deleter():
    arr = np.arange(8, dtype=np.float32)
    for dev in (K_DL_CUDA, K_DL_VULKAN):
        prod = _CustomDLPackProducer(arr, device_type=dev)
        with pytest.raises(BufferError, match="host-accessible"):
            lmflow.from_dlpack(prod)
        assert prod.deleter_calls == 1

    prod_neg = _CustomDLPackProducer(arr, override_strides=(-1,))
    with pytest.raises(ValueError, match="negative DLPack strides"):
        lmflow.from_dlpack(prod_neg)
    assert prod_neg.deleter_calls == 1

    prod_bool = _CustomDLPackProducer(np.array([True, False], dtype=np.bool_))
    with pytest.raises(ValueError, match="unsupported DLPack dtype"):
        lmflow.from_dlpack(prod_bool)
    assert prod_bool.deleter_calls == 1


def test_gpu_buffer_dlpack_roundtrip_preserves_metadata_and_address():
    arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    addr = arr.__array_interface__["data"][0]
    producer = _CustomDLPackProducer(arr, device_type=K_DL_CPU, versioned=True)

    pkt = lmflow.Packet.from_dlpack_gpu(producer, ts=42)
    assert pkt.timestamp == 42
    assert pkt.is_gpu_buffer is True
    assert pkt.type_name == "lmflow.gpu.Buffer"
    assert pkt.__dlpack_device__() == (K_DL_CPU, 0)

    info = pkt.gpu_buffer_info()
    assert info is not None
    assert info["handle_kind"] == "host_buffer"
    assert info["memory_space"] == "host_pinned"
    assert info["format"] == "tensor"
    assert info["layout"] == "linear"
    assert info["shape"] == (2, 3, 4)
    assert info["ndim"] == 3
    assert info["byte_size"] == arr.nbytes
    assert info["has_host_access"] is True
    assert info["sync_kind"] == "none"

    plain = lmflow.Packet.from_numpy(arr.copy())
    assert plain.is_gpu_buffer is False
    assert plain.gpu_buffer_info() is None

    view = np.from_dlpack(pkt)
    assert view.__array_interface__["data"][0] == addr
    np.testing.assert_array_equal(view, arr)

    del pkt
    gc.collect()
    assert producer.deleter_calls == 0

    del view
    gc.collect()
    assert producer.deleter_calls == 1


def test_gpu_buffer_from_dlpack_rejects_non_contiguous_and_releases():
    strided = np.arange(16, dtype=np.float32).reshape(4, 4)[::2, ::2]
    prod = _CustomDLPackProducer(strided)
    with pytest.raises(BufferError, match="C-contiguous"):
        lmflow.Packet.from_dlpack_gpu(prod)
    assert prod.deleter_calls == 1


def test_dlpack_through_multithreaded_graph_and_auto_send():
    seen_addrs: list[int] = []

    @lmflow.kernel("TestDlpackAddOne")
    class TestDlpackAddOne(lmflow.Kernel):
        @staticmethod
        def get_contract(c):
            c.input_set_any(0)
            c.output_set_any(0)

        def process(self, cc):
            pkt = cc.input(0)
            arr = np.from_dlpack(pkt)
            seen_addrs.append(arr.__array_interface__["data"][0])
            out = (arr + 1.0).astype(np.float32)
            cc.emit(0, _CustomDLPackProducer(out, versioned=True))

    cfg = """
input_ports: [x]
output_ports: [y]
nodes:
  - name: add
    kernel: TestDlpackAddOne
    input_ports: [x]
    output_ports: [y]
"""
    src = np.arange(12, dtype=np.float32).reshape(3, 4)
    src_addr = src.__array_interface__["data"][0]
    in_prod = _CustomDLPackProducer(src, versioned=True)

    with lmflow.Graph.from_yaml(cfg) as g:
        poller = g.add_poller("y")
        g.start()
        g.input("x").send(in_prod, ts=10)
        gpu_src = np.arange(12, dtype=np.float32).reshape(3, 4) * 2.0
        gpu_addr = gpu_src.__array_interface__["data"][0]
        gpu_prod = _CustomDLPackProducer(gpu_src, versioned=True)
        g.input("x").send(lmflow.Packet.from_dlpack_gpu(gpu_prod, ts=20))
        g.close_all_inputs()

        p1 = poller.next()
        p2 = poller.next()
        assert poller.next() is None
        g.wait_done()

    assert seen_addrs == [src_addr, gpu_addr]
    np.testing.assert_array_equal(np.from_dlpack(p1), src + 1.0)
    np.testing.assert_array_equal(np.from_dlpack(p2), gpu_src + 1.0)

    del p1, p2
    gc.collect()
    assert in_prod.deleter_calls == 1
    assert gpu_prod.deleter_calls == 1


def test_optional_pytorch_dlpack_interop():
    torch = pytest.importorskip("torch")
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    pkt = lmflow.from_dlpack(t, ts=1)
    t_back = torch.from_dlpack(pkt)
    assert t_back.data_ptr() == t.data_ptr()
    assert torch.equal(t_back, t)

    pkt_gpu = lmflow.Packet.from_dlpack_gpu(t, ts=2)
    t_gpu_back = torch.from_dlpack(pkt_gpu)
    assert t_gpu_back.data_ptr() == t.data_ptr()
    assert torch.equal(t_gpu_back, t)
