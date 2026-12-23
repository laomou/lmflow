"""Zero-copy DLPack interoperability tests for LMFlowBuffer and LMFlowGpuBuffer."""

from __future__ import annotations

import ctypes
import gc
import threading
import unittest
import weakref

import numpy as np

import lmflow

try:
    import torch as _TORCH
except ImportError:
    _TORCH = None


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


class TestDLPackInterop(unittest.TestCase):
    def test_packet_export_dlpack_all_dtypes_zero_copy(self):
        for dtype in (
            np.uint8,
            np.int8,
            np.uint16,
            np.int16,
            np.int32,
            np.int64,
            np.float16,
            np.float32,
            np.float64,
        ):
            with self.subTest(dtype=dtype):
                src = np.arange(12, dtype=dtype).reshape(3, 4)
                pkt = lmflow.Packet.from_numpy(src, ts=7)
                self.assertEqual(pkt.__dlpack_device__(), (K_DL_CPU, 0))

                view = np.from_dlpack(pkt)
                self.assertEqual(view.dtype, src.dtype)
                self.assertEqual(view.shape, src.shape)
                np.testing.assert_array_equal(view, src)
                self.assertEqual(
                    view.__array_interface__["data"][0],
                    src.__array_interface__["data"][0],
                )

    def test_packet_export_dlpack_legacy_and_versioned_capsules(self):
        src = np.arange(8, dtype=np.float32).reshape(2, 4)
        pkt = lmflow.Packet.from_numpy(src)

        cap_legacy = pkt.__dlpack__()
        self.assertEqual(_PyCapsule_GetName(cap_legacy), b"dltensor")
        pkt2 = lmflow.Packet.from_dlpack(cap_legacy)
        self.assertEqual(_PyCapsule_GetName(cap_legacy), b"used_dltensor")
        self.assertEqual(
            pkt2.as_numpy().__array_interface__["data"][0],
            src.__array_interface__["data"][0],
        )
        with self.assertRaisesRegex(ValueError, "already been consumed"):
            lmflow.Packet.from_dlpack(cap_legacy)

        cap_v1 = pkt.__dlpack__(max_version=(1, 0))
        self.assertEqual(_PyCapsule_GetName(cap_v1), b"dltensor_versioned")
        ptr_v1 = _PyCapsule_GetPointer(cap_v1, b"dltensor_versioned")
        managed_v1 = _DLManagedTensorVersioned.from_address(ptr_v1)
        self.assertEqual((managed_v1.version.major, managed_v1.version.minor), (1, 0))
        self.assertTrue(managed_v1.flags & DLPACK_FLAG_READ_ONLY)
        self.assertFalse(managed_v1.flags & DLPACK_FLAG_IS_COPIED)
        pkt3 = lmflow.Packet.from_dlpack(cap_v1)
        self.assertEqual(
            pkt3.as_numpy().__array_interface__["data"][0],
            src.__array_interface__["data"][0],
        )

        cap_copy = pkt.__dlpack__(max_version=(1, 0), copy=True)
        ptr_copy = _PyCapsule_GetPointer(cap_copy, b"dltensor_versioned")
        managed_copy = _DLManagedTensorVersioned.from_address(ptr_copy)
        self.assertTrue(managed_copy.flags & DLPACK_FLAG_READ_ONLY)
        self.assertTrue(managed_copy.flags & DLPACK_FLAG_IS_COPIED)
        self.assertNotEqual(
            managed_copy.dl_tensor.data, src.__array_interface__["data"][0]
        )
        pkt_copy = lmflow.Packet.from_dlpack(cap_copy)
        np.testing.assert_array_equal(pkt_copy.as_numpy(), src)

    def test_unconsumed_capsule_destructor_releases_packet(self):
        src = np.arange(16, dtype=np.int32)
        pkt = lmflow.Packet.from_numpy(src)
        self.assertFalse(src.flags.writeable)

        cap_legacy = pkt.__dlpack__()
        cap_v1 = pkt.__dlpack__(max_version=(1, 0))
        del pkt
        gc.collect()
        self.assertFalse(src.flags.writeable)

        del cap_legacy
        del cap_v1
        gc.collect()
        self.assertTrue(src.flags.writeable)

    def test_dlpack_export_revokes_mutable_views_and_rejects_invalid_requests(self):
        src = np.arange(6, dtype=np.float32)
        pkt = lmflow.Packet.from_numpy(src.copy())
        mutable = pkt.make_mutable()
        self.assertTrue(mutable.flags.writeable)

        view = np.from_dlpack(pkt)
        self.assertFalse(mutable.flags.writeable)
        np.testing.assert_array_equal(view, src)

        with self.assertRaisesRegex(BufferError, "cross-device"):
            pkt.__dlpack__(dl_device=(K_DL_CUDA, 0))

        p_int = lmflow.Packet.from_int(42)
        with self.assertRaises(BufferError):
            p_int.__dlpack_device__()
        with self.assertRaises(BufferError):
            p_int.__dlpack__()

        with self.assertRaises(BufferError):
            lmflow.Packet().__dlpack__()

    def test_from_dlpack_zero_copy_and_deleter_lifetime(self):
        for versioned in (False, True):
            for omit_strides in (False, True):
                with self.subTest(versioned=versioned, omit_strides=omit_strides):
                    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
                    expected_addr = arr.__array_interface__["data"][0]
                    producer = _CustomDLPackProducer(
                        arr, versioned=versioned, omit_strides=omit_strides
                    )
                    ref = weakref.ref(arr)

                    pkt = lmflow.from_dlpack(producer, ts=100)
                    self.assertEqual(pkt.timestamp, 100)
                    self.assertEqual(producer.deleter_calls, 0)

                    del arr
                    gc.collect()
                    self.assertIsNotNone(ref())

                    view = np.from_dlpack(pkt)
                    self.assertEqual(view.__array_interface__["data"][0], expected_addr)
                    self.assertEqual(view.shape, (2, 3, 4))
                    np.testing.assert_array_equal(
                        view, np.arange(24, dtype=np.float32).reshape(2, 3, 4)
                    )

                    del pkt
                    gc.collect()
                    self.assertEqual(producer.deleter_calls, 0)
                    np.testing.assert_array_equal(
                        view, np.arange(24, dtype=np.float32).reshape(2, 3, 4)
                    )

                    del view
                    gc.collect()
                    self.assertEqual(producer.deleter_calls, 1)

    def test_from_dlpack_legacy_signature_byte_offset_and_host_pinned(self):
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
        self.assertEqual(
            view.__array_interface__["data"][0], sliced.__array_interface__["data"][0]
        )
        np.testing.assert_array_equal(view, sliced)
        del view, pkt
        gc.collect()
        self.assertEqual(producer.deleter_calls, 1)

    def test_from_dlpack_non_contiguous_strided_and_misaligned_copy(self):
        base = np.arange(48, dtype=np.float32).reshape(6, 8)
        strided = base[::2, ::2]
        pkt = lmflow.from_dlpack(strided)
        out = np.from_dlpack(pkt)
        self.assertEqual(
            out.__array_interface__["data"][0], strided.__array_interface__["data"][0]
        )
        np.testing.assert_array_equal(out, strided)

        raw_bytes = np.zeros(32, dtype=np.uint8)
        misaligned = np.ndarray((4,), dtype=np.float32, buffer=raw_bytes.data, offset=1)
        misaligned[:] = [1.5, 2.5, 3.5, 4.5]
        producer = _CustomDLPackProducer(misaligned)
        pkt_aligned = lmflow.from_dlpack(producer)
        self.assertEqual(producer.deleter_calls, 1)
        out_aligned = pkt_aligned.as_numpy()
        self.assertEqual(out_aligned.__array_interface__["data"][0] % 4, 0)
        np.testing.assert_array_equal(out_aligned, misaligned)

    def test_from_dlpack_error_paths_always_invoke_deleter(self):
        arr = np.arange(8, dtype=np.float32)
        for dev in (K_DL_CUDA, K_DL_VULKAN):
            prod = _CustomDLPackProducer(arr, device_type=dev)
            with self.assertRaisesRegex(BufferError, "host-accessible"):
                lmflow.from_dlpack(prod)
            self.assertEqual(prod.deleter_calls, 1)

        prod_neg = _CustomDLPackProducer(arr, override_strides=(-1,))
        with self.assertRaisesRegex(ValueError, "negative DLPack strides"):
            lmflow.from_dlpack(prod_neg)
        self.assertEqual(prod_neg.deleter_calls, 1)

        prod_bool = _CustomDLPackProducer(np.array([True, False], dtype=np.bool_))
        with self.assertRaisesRegex(ValueError, "unsupported DLPack dtype"):
            lmflow.from_dlpack(prod_bool)
        self.assertEqual(prod_bool.deleter_calls, 1)

    def test_gpu_buffer_dlpack_roundtrip_preserves_metadata_and_address(self):
        arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        addr = arr.__array_interface__["data"][0]
        producer = _CustomDLPackProducer(arr, device_type=K_DL_CPU, versioned=True)

        pkt = lmflow.Packet.from_dlpack_gpu(producer, ts=42)
        self.assertEqual(pkt.timestamp, 42)
        self.assertTrue(pkt.is_gpu_buffer)
        self.assertEqual(pkt.type_name, "lmflow.gpu.Buffer")
        self.assertEqual(pkt.__dlpack_device__(), (K_DL_CPU, 0))

        info = pkt.gpu_buffer_info()
        self.assertIsNotNone(info)
        self.assertEqual(info["handle_kind"], "host_buffer")
        self.assertEqual(info["memory_space"], "host_pinned")
        self.assertEqual(info["format"], "tensor")
        self.assertEqual(info["layout"], "linear")
        self.assertEqual(info["shape"], (2, 3, 4))
        self.assertEqual(info["ndim"], 3)
        self.assertEqual(info["byte_size"], arr.nbytes)
        self.assertTrue(info["has_host_access"])
        self.assertEqual(info["sync_kind"], "none")

        plain = lmflow.Packet.from_numpy(arr.copy())
        self.assertFalse(plain.is_gpu_buffer)
        self.assertIsNone(plain.gpu_buffer_info())

        view = np.from_dlpack(pkt)
        self.assertEqual(view.__array_interface__["data"][0], addr)
        np.testing.assert_array_equal(view, arr)

        del pkt
        gc.collect()
        self.assertEqual(producer.deleter_calls, 0)

        del view
        gc.collect()
        self.assertEqual(producer.deleter_calls, 1)

    def test_gpu_buffer_from_dlpack_rejects_non_contiguous_and_releases(self):
        strided = np.arange(16, dtype=np.float32).reshape(4, 4)[::2, ::2]
        prod = _CustomDLPackProducer(strided)
        with self.assertRaisesRegex(BufferError, "C-contiguous"):
            lmflow.Packet.from_dlpack_gpu(prod)
        self.assertEqual(prod.deleter_calls, 1)

    def test_dlpack_through_multithreaded_graph_and_auto_send(self):
        seen_addrs = []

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
            self.assertIsNone(poller.next())
            g.wait_done()

        self.assertEqual(seen_addrs, [src_addr, gpu_addr])
        np.testing.assert_array_equal(np.from_dlpack(p1), src + 1.0)
        np.testing.assert_array_equal(np.from_dlpack(p2), gpu_src + 1.0)

        del p1, p2
        gc.collect()
        self.assertEqual(in_prod.deleter_calls, 1)
        self.assertEqual(gpu_prod.deleter_calls, 1)

    @unittest.skipUnless(_TORCH is not None, "PyTorch not installed")
    def test_optional_pytorch_dlpack_interop(self):
        t = _TORCH.arange(12, dtype=_TORCH.float32).reshape(3, 4)
        pkt = lmflow.from_dlpack(t, ts=1)
        t_back = _TORCH.from_dlpack(pkt)
        self.assertEqual(t_back.data_ptr(), t.data_ptr())
        self.assertTrue(_TORCH.equal(t_back, t))

        pkt_gpu = lmflow.Packet.from_dlpack_gpu(t, ts=2)
        t_gpu_back = _TORCH.from_dlpack(pkt_gpu)
        self.assertEqual(t_gpu_back.data_ptr(), t.data_ptr())
        self.assertTrue(_TORCH.equal(t_gpu_back, t))


if __name__ == "__main__":
    unittest.main()
