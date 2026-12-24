"""lmflow — Python interface to the dataflow-graph engine.

Computation is described as a **directed graph**: nodes are **kernels**, and
**timestamped packets** flow along the edges. Kernels may be written in Python
or C++ and are referenced identically in YAML — the engine does not distinguish.

Minimal example
---------------
>>> import lmflow
>>> @lmflow.kernel("Double")
... class Double(lmflow.Kernel):
...     def process(self, cc):
...         cc.emit(0, cc.input(0).as_int() * 2)
>>> with lmflow.Graph.from_yaml('''
... nodes:
...   - { name: d, kernel: Double, input_ports: [in], output_ports: [out] }
... input_ports: [in]
... output_ports: [out]
... ''') as g:
...     out = g.add_poller("out")
...     g.start()
...     g.input("in").send(21, ts=0)
...     print(out.next().as_int())
42

Three things you must know
--------------------------
**Lifecycle** — the graph must be stopped *before* the interpreter begins tearing
down, otherwise engine threads may call back into a dying interpreter and crash.
Always use ``with lmflow.Graph.from_yaml(...) as g:``, or call ``g.close()``
explicitly. ``__del__`` is only a fallback and its timing is not guaranteed.

**GIL** — a node with no ``executor`` runs on the **default executor**, which is a
thread pool sized to the CPU count. So by default Python kernels *do* contend for
the GIL and cannot truly run in parallel; heavy compute belongs in C++ kernels.

To get back the contention-free behaviour, declare a ``DelegatingExecutor`` and point
the Python kernels at it::

    executors:
      - { name: "host", type: "DelegatingExecutor" }
      - { name: "cpu",  type: "ThreadPoolExecutor", num_threads: 4 }
    nodes:
      - { name: resize, kernel: PyResize, executor: "host" }   # Python: no GIL contention
      - { name: invert, kernel: Invert,   executor: "cpu"  }   # C++:真并行

Kernels on ``host`` run serially on whichever host thread enters the engine. In the
usual case where the Python main thread calls ``wait_done`` / ``poller.next`` or
``pump_step``, they run on that main thread and can overlap with C++ kernels on a pool.
The tradeoff is that a delegating executor only advances while a host thread is inside
a blocking call (``wait_done`` / ``wait_until_idle`` / ``poller.next`` / blocking
``send``), explicitly calls ``pump_step``, or runs ``await graph.run_async()``. The async path
uses an engine wakeup callback and ``asyncio.call_soon_threadsafe``; it does not poll.

The default executor itself is engine-owned and not configurable — ``default`` is a
reserved name in ``executors``.

Every potentially blocking call (``poller.next`` / ``wait_done`` / ``send``) releases
the GIL while waiting.

**Data types** — Python kernels may only send/receive **builtin types**: int /
float / bool / str / bytes, plus N-dimensional numeric buffers (``as_numpy()`` /
``new_buffer()``). You cannot put a dict, list, or custom class instance straight
into the dataflow — such a packet can only travel within a pure-Python subgraph;
reaching a C++ kernel it becomes an unreadable pointer. For structured data use:
numeric collections → an N×K numpy buffer (zero-copy, readable directly by C++);
arbitrary metadata → a JSON string; config parameters → node ``options``.

Passing an owned ``Packet`` to ``send``, ``emit``, or a runner transfers it once:
the original wrapper becomes empty, and submitting it again raises ``ValueError``.
Packets returned by ``Context.input``, ``Context.input_at``,
``Context.side_packet``, and ``Graph.observe`` retain an engine reference and remain
readable after the callback or graph teardown. They keep borrowed transfer semantics:
forwarding clones a reference, while mutation still requires ``Context.take_input`` or
``Context.take_input_at``. Under the ``batch`` policy, ``Context.input``,
``Context.take_input``, and ``Context.forward`` address item zero only; use the
corresponding ``*_at`` methods to access or transfer another item without losing the rest
of the batch.
The ``Context`` object itself is callback-scoped; using a saved context after its
callback returns raises ``ValueError``.

Passing an ndarray to ``send`` or ``Packet.from_numpy`` is zero-copy. The supplied
array is marked read-only while any Packet reference retains it, then its original
writeability is restored. Do not mutate the same allocation through another alias
while the graph owns it. Kernels that request a writable packet view use copy-on-write,
so Python-owned input storage is never modified by the engine.

**Kernel-side API** — ``lmflow/__init__.pyi`` declares the methods available inside
``process(cc)``. Notably, ``cc.side_packet(name)`` reads host-injected constants, while
``cc.input_timestamp`` and ``cc.input(i).timestamp`` expose timestamps for correlating
multiple in-flight data units. The default ``sync`` policy aligns all inputs; use
``sync_set`` only when independent groups must not wait for each other.
"""

from __future__ import annotations

import json
import math
import operator
import os
import sys
import asyncio
import threading
import warnings
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Iterator, Sequence

try:
    from . import _lmflow as _native
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "lmflow native extension is not built. Run `python python/build.py` (or pip install -e .)."
    ) from exc

_disable_ffmpeg = os.environ.get("LMFLOW_DISABLE_FFMPEG_KERNELS", "").lower() in {
    "1", "true", "yes", "on",
}
_native.load_kernels(os.path.dirname(__file__), not _disable_ffmpeg)
_ffmpeg_kernel_error = (
    "FFmpeg kernels disabled by LMFLOW_DISABLE_FFMPEG_KERNELS"
    if _disable_ffmpeg
    else _native.ffmpeg_kernel_load_error()
)

__all__ = [
    "Kernel",
    "kernel",
    "Graph",
    "KernelRunner",
    "Packet",
    "from_dlpack",
    "Context",
    "Contract",
    "Input",
    "Poller",
    "OutputEvent",
    "PacketEvent",
    "TimestampBoundEvent",
    "DoneEvent",
    "AsyncOutputEvents",
    "LogLevel",
    "TerminationKind",
    "OptionsUpdateMode",
    "GraphState",
    "NodeStats",
    "InputQueueStats",
    "DotView",
    "Timeout",
    "KernelError",
    "load_plugin",
    "has_ffmpeg_kernels",
    "ffmpeg_kernel_load_error",
    "has_cv_test_kernels",
    "register_cv_test_kernels",
    "type_id",
    "type_name",
    "set_log_callback",
    "TS_UNSET",
    "TS_PRE_STREAM",
    "TS_POST_STREAM",
    "TS_DONE",
    "INVALID_ID",
]

# 从原生扩展直接复用的类型
Packet = _native.Packet
from_dlpack = _native.from_dlpack
Context = _native.Context
Contract = _native.Contract
Input = _native.Input
Poller = _native.Poller
KernelRunner = _native.KernelRunner

TS_UNSET = _native.TS_UNSET
TS_PRE_STREAM = _native.TS_PRE_STREAM
TS_POST_STREAM = _native.TS_POST_STREAM
TS_DONE = _native.TS_DONE
INVALID_ID = _native.INVALID_ID


class Timeout(TimeoutError):
    """Raised by timeout-bearing calls when they time out."""


#: Raised when the graph failed to execute — a kernel raised, returned a failure status,
#: emitted a packet of the wrong type, or the graph could not make progress.
#:
#: Subclasses :class:`RuntimeError`, so code that already caught ``RuntimeError`` keeps
#: working; catch this instead to tell an execution failure apart from a cancellation or a
#: bad-state error, which both remain plain :class:`RuntimeError`.
#:
#: Note the engine reports graph *stalls* with the same status code as kernel failures, so a
#: deadlocked or unsatisfiable graph also surfaces here. Read ``str(exc)`` to tell them apart:
#: a genuine kernel failure reads ``kernel failed: [node] ...``, whereas a stall reads
#: ``wait_done: ...`` / ``wait_until_idle: ...``.
KernelError = _native.KernelError


class LogLevel:
    """Log level constants (matching the C ABI)."""

    ERROR = 0
    WARN = 1
    INFO = 2
    DEBUG = 3


class TerminationKind:
    """Why a kernel's ``end_run`` fired — use it to decide whether to emit results."""

    NORMAL = _native.TERMINATION_NORMAL
    ERROR = _native.TERMINATION_ERROR
    CANCELLED = _native.TERMINATION_CANCELLED


class OptionsUpdateMode:
    """Mode constants accepted by :meth:`Graph.update_node_options` and :meth:`KernelRunner.update_options`."""

    MERGE_PATCH = _native.OPTIONS_MERGE_PATCH
    REPLACE = _native.OPTIONS_REPLACE


def _coerce_options_mode(mode: str | int) -> int:
    if isinstance(mode, str):
        normalized = mode.strip().lower()
        if normalized in ("merge", "merge_patch"):
            return OptionsUpdateMode.MERGE_PATCH
        if normalized == "replace":
            return OptionsUpdateMode.REPLACE
        raise ValueError(f"unknown options update mode: {mode!r} (expected 'merge' or 'replace')")
    return operator.index(mode)


def _encode_options_json(options: Any) -> str:
    if isinstance(options, str):
        return options
    return json.dumps(options)


class GraphState:
    """Graph state constants (see :attr:`Graph.state`)."""

    CREATED = 0
    INITIALIZED = 1
    RUNNING = 2
    DRAINING = 3
    TERMINATED = 4


@dataclass(frozen=True)
class NodeStats:
    """Read-only counters and current state for one graph node.

    Durations are integer microseconds. The snapshot is collected from engine
    atomics, so counters can advance between individual field reads.
    """

    node_name: str
    kernel_name: str
    running: bool
    running_for_us: int
    processed: int
    errors: int
    total_process_us: int
    max_process_us: int
    packets_in: int
    packets_out: int
    peak_queue_depth: int
    queued: int


@dataclass(frozen=True)
class InputQueueStats:
    """Read-only depth, capacity, and backpressure stats for one input port.

    ``producer_name`` identifies the upstream node when the graph can determine
    it. Durations are integer microseconds.
    """

    node_name: str
    port_name: str
    producer_name: str
    packet_capacity: int
    queued_packets: int
    queued_bytes: int
    reserved_packets: int
    peak_queued_packets: int
    peak_queued_bytes: int
    blocked: bool
    blocked_for_us: int
    block_events: int
    total_blocked_us: int


def _stats_index(value: int, name: str) -> int:
    try:
        index = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if index < 0:
        raise IndexError(f"{name} must be non-negative")
    return index


class DotView:
    """Graphviz detail levels accepted by :meth:`Graph.to_dot`."""

    TOPOLOGY = "topology"
    COMPACT = "compact"
    DIAGNOSTICS = "diagnostics"


class OutputEvent:
    """Base class for typed events yielded by :meth:`Graph.events`."""


@dataclass(frozen=True)
class PacketEvent(OutputEvent):
    """A graph output packet."""

    packet: Packet

    @property
    def timestamp(self) -> int:
        return self.packet.timestamp


@dataclass(frozen=True)
class TimestampBoundEvent(OutputEvent):
    """No later packet on this output can have a timestamp below ``timestamp``."""

    timestamp: int


@dataclass(frozen=True)
class DoneEvent(OutputEvent):
    """The output stream has reached its final timestamp bound."""

    timestamp: int = TS_DONE


class _AsyncGraphDriver:
    """Own the graph-global native wakeup slot and broadcast progress to async waiters."""

    _NEW = "new"
    _RUNNING = "running"
    _CLOSING = "closing"
    _CLOSED = "closed"

    def __init__(self, graph: Graph) -> None:
        self._graph = graph
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wakeup: asyncio.Event | None = None
        # Defer asyncio.Event construction until a running loop exists (Python 3.8/3.9
        # calls get_event_loop() inside asyncio.Event.__init__).
        self._changed: asyncio.Event | None = None
        self._generation = 0
        self._task: asyncio.Task[None] | None = None
        # This gate coordinates Python pump admission with close intent. It is not
        # a second native admission/drain barrier: Rust still owns operation lifetime.
        self._condition = threading.Condition(threading.RLock())
        self._state = self._NEW
        self._state_before_close = self._NEW
        self._starting = False
        self._starting_thread: int | None = None

    def is_closing_or_closed(self) -> bool:
        with self._condition:
            return self._state in (self._CLOSING, self._CLOSED)

    def _publish(self) -> None:
        changed = self._changed
        self._generation += 1
        self._changed = asyncio.Event() if self._loop is not None else None
        if changed is not None:
            changed.set()

    def _signal_loop(self) -> None:
        loop = self._loop
        wakeup = self._wakeup
        if loop is None or wakeup is None:
            return
        try:
            loop.call_soon_threadsafe(wakeup.set)
        except RuntimeError:
            pass

    def ensure_running(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            with self._condition:
                if self._state == self._CLOSING:
                    raise RuntimeError("graph is closing")
                if self._state == self._CLOSED:
                    raise RuntimeError("graph is closed")
                if self._starting:
                    if self._starting_thread == threading.get_ident():
                        raise RuntimeError(
                            "async driver setup cannot be reentered on the same thread"
                        )
                    self._condition.wait()
                    continue
                if self._task is not None and not self._task.done():
                    if self._loop is not loop:
                        raise RuntimeError("a graph cannot be driven by two asyncio event loops")
                    return

                state = self._graph.state
                if state not in (
                    GraphState.INITIALIZED,
                    GraphState.RUNNING,
                    GraphState.DRAINING,
                    GraphState.TERMINATED,
                ):
                    raise RuntimeError(
                        "async graph APIs require an initialized, running, draining, or terminated graph"
                    )

                previous_state = self._state
                previous_loop = self._loop
                previous_wakeup = self._wakeup
                previous_changed = self._changed
                self._starting = True
                self._starting_thread = threading.get_ident()
                self._state = self._RUNNING
                self._loop = loop
                self._wakeup = asyncio.Event()
                self._changed = asyncio.Event()
                break

        def notify_loop() -> None:
            self._signal_loop()

        try:
            # Native calls may invoke Python callbacks. Never hold the Python pump
            # gate across them: close intent must be able to cancel and drain in Rust.
            self._graph._g.set_wakeup_callback(notify_loop)
            if state == GraphState.INITIALIZED:
                self._graph.start()
            with self._condition:
                if self._state == self._CLOSING:
                    raise RuntimeError("graph is closing")
                if self._state == self._CLOSED:
                    raise RuntimeError("graph is closed")
                if self._state != self._RUNNING:
                    raise RuntimeError("async driver setup was interrupted by close")
                self._task = asyncio.create_task(self._drive())
        except BaseException:
            # Setup can fail in a kernel open callback or while installing the
            # native wakeup slot. Do not leave a half-started driver marked RUNNING.
            try:
                self._graph._g.set_wakeup_callback(None)
            except RuntimeError:
                pass
            with self._condition:
                if self._state == self._RUNNING:
                    self._state = previous_state
                    self._loop = previous_loop
                    self._wakeup = previous_wakeup
                    self._changed = previous_changed
                elif self._state == previous_state:
                    # Close already rolled back while native setup was in flight.
                    self._loop = previous_loop
                    self._wakeup = previous_wakeup
                    self._changed = previous_changed
                elif self._state == self._CLOSING:
                    # If close later rolls back, it must not resume a driver whose
                    # setup failed. Preserve the pre-setup state and loop handles.
                    self._state_before_close = previous_state
                    self._loop = previous_loop
                    self._wakeup = previous_wakeup
                    self._changed = previous_changed
                self._starting = False
                self._starting_thread = None
                self._condition.notify_all()
            raise
        else:
            with self._condition:
                self._starting = False
                self._starting_thread = None
                self._condition.notify_all()

    def _pump_step(self) -> bool:
        with self._condition:
            if self._state != self._RUNNING:
                return False
        # The gate only decides whether a new pump may start. Rust admission and
        # close own the lifetime of this call, so do not hold a Python drain barrier.
        try:
            return self._graph.pump_step()
        except RuntimeError as error:
            # Close can win after the RUNNING check but before the native call
            # acquires its handle. That rejection is normal shutdown, not a driver
            # failure; any other error must still reach async waiters.
            with self._condition:
                closing = self._state != self._RUNNING
            if closing and str(error) == "graph is closed":
                return False
            raise

    def _terminated(self) -> bool:
        with self._condition:
            if self._state != self._RUNNING:
                return False
        try:
            return self._graph.state == GraphState.TERMINATED
        except RuntimeError as error:
            # As with pump_step, close can win after the state check. Let the
            # drive loop observe CLOSING/CLOSED and wake its waiters cleanly.
            with self._condition:
                closing = self._state != self._RUNNING
            if closing and str(error) == "graph is closed":
                return False
            raise

    async def _drive(self) -> None:
        wakeup = self._wakeup
        assert wakeup is not None
        loop = asyncio.get_running_loop()
        try:
            while True:
                wakeup.clear()
                with self._condition:
                    state = self._state
                if state == self._CLOSED:
                    raise asyncio.CancelledError()
                if state == self._CLOSING:
                    # Close may be running on another thread. Do not block the event
                    # loop on a threading condition; rollback/commit signals this event.
                    await wakeup.wait()
                    continue

                # Bound each turn by work count and elapsed time. Individual synchronous
                # kernel callbacks cannot be preempted, but a backlog must not monopolize
                # the loop and starve timers, consumers, or cancellation.
                deadline = loop.time() + 0.005
                exhausted = False
                for _ in range(64):
                    if not self._pump_step():
                        break
                    if loop.time() >= deadline:
                        exhausted = True
                        break
                else:
                    exhausted = True
                self._publish()
                with self._condition:
                    state = self._state
                if state == self._CLOSED:
                    raise asyncio.CancelledError()
                if state == self._CLOSING:
                    continue
                if self._terminated():
                    return
                if exhausted:
                    # Keep driving: the native wakeup slot remains latched until a pump
                    # finds no work, so waiting for another notification can deadlock.
                    await asyncio.sleep(0)
                    continue
                if wakeup.is_set():
                    continue
                await wakeup.wait()
        finally:
            self._publish()
            try:
                self._graph._g.set_wakeup_callback(None)
            except RuntimeError:
                pass

    def prepare_close(self) -> bool:
        """Stop new pumps and claim the single close intent.

        Returns False when the driver is already closed. Concurrent closers wait
        for the owner to commit or roll back, then report the resulting state.
        """
        with self._condition:
            while self._state == self._CLOSING:
                self._condition.wait()
            if self._state == self._CLOSED:
                return False
            self._state_before_close = self._state
            self._state = self._CLOSING
            self._condition.notify_all()
        self._signal_loop()
        return True

    def rollback_close(self) -> None:
        """Resume pumping after native close rejected the close intent."""
        with self._condition:
            if self._state != self._CLOSING:
                return
            self._state = self._state_before_close
            self._condition.notify_all()
        self._signal_loop()

    def finish_close(self) -> None:
        """Commit close after native teardown and stop the shared driver task."""
        with self._condition:
            self._state = self._CLOSED
            task = self._task
            self._condition.notify_all()
        self._signal_loop()
        if task is not None and not task.done():
            loop = self._loop
            if loop is not None and loop.is_running():
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    pass
            else:
                task.cancel()

    def wake_waiters(self) -> None:
        """Wake local async subscribers without cancelling the shared driver."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._publish)
        except RuntimeError:
            pass

    async def wait_for_change(self, generation: int) -> int:
        self.ensure_running()
        while self._generation == generation:
            changed = self._changed
            if changed is None:
                changed = asyncio.Event()
                self._changed = changed
            if self._generation != generation:
                break
            await changed.wait()
        return self._generation

    async def wait_terminated(self) -> None:
        self.ensure_running()
        task = self._task
        assert task is not None
        await asyncio.shield(task)

    @property
    def generation(self) -> int:
        return self._generation


class AsyncOutputEvents(AsyncIterator[OutputEvent]):
    """An asynchronous, typed stream for one graph output port.

    The subscription is local to this object. Use ``async with`` or :meth:`aclose` when
    stopping early so queued packets and NumPy owners are released deterministically.
    Cancelling one :meth:`__anext__` wait does not close the subscription.
    """

    def __init__(self, graph: Graph, poller: Poller) -> None:
        self._graph = graph
        self._poller = poller
        self._done = False

    def __aiter__(self) -> AsyncOutputEvents:
        return self

    async def __aenter__(self) -> AsyncOutputEvents:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _close_local(self) -> None:
        if self._done:
            return
        self._done = True
        self._poller.close()

    async def aclose(self) -> None:
        """Close only this subscription and wake any pending ``anext`` waiter.

        This is idempotent. It deliberately leaves the graph and its shared asynchronous
        driver running so other ports and :meth:`Graph.run_async` can continue.
        """
        if self._done:
            return
        self._close_local()
        driver = self._graph._async_driver
        if driver is not None:
            driver.wake_waiters()

    def _handle_packet(self, packet: Packet) -> OutputEvent:
        if not packet.is_empty:
            return PacketEvent(packet)
        if packet.timestamp == TS_DONE:
            # The final bound belongs to this output, not to the whole graph.
            # The queue is now drained; a nonblocking read surfaces any error
            # already recorded without waiting for unrelated output streams.
            try:
                self._poller.try_next()
            finally:
                self._close_local()
            if not self._graph._is_closing_or_closed():
                try:
                    if self._graph.state == GraphState.TERMINATED:
                        self._graph.wait_done()
                except RuntimeError as error:
                    if not (
                        self._graph._is_closing_or_closed()
                        and str(error) == "graph is closed"
                    ):
                        raise
            return DoneEvent()
        return TimestampBoundEvent(packet.timestamp)

    async def __anext__(self) -> OutputEvent:
        if self._done:
            raise StopAsyncIteration
        while True:
            if self._done:
                raise StopAsyncIteration
            driver = self._graph._async_driver
            generation = driver.generation if driver is not None else -1
            try:
                packet = self._poller.try_next()
            except BaseException:
                self._close_local()
                raise
            if packet is not None:
                return self._handle_packet(packet)
            if self._graph._is_closing_or_closed():
                self._close_local()
                raise asyncio.CancelledError()
            try:
                terminated = self._graph.state == GraphState.TERMINATED
            except RuntimeError as error:
                self._close_local()
                if (
                    self._graph._is_closing_or_closed()
                    and str(error) == "graph is closed"
                ):
                    raise asyncio.CancelledError() from None
                raise
            if terminated:
                # Re-poll after observing TERMINATED: packets and DoneEvent emitted
                # between the first try_next() and state == TERMINATED happen-before
                # termination and must still be drained instead of discarded.
                try:
                    packet = self._poller.try_next()
                except BaseException:
                    self._close_local()
                    raise
                if packet is not None:
                    return self._handle_packet(packet)
                self._close_local()
                if not self._graph._is_closing_or_closed():
                    try:
                        self._graph.wait_done()
                    except RuntimeError as error:
                        if not (
                            self._graph._is_closing_or_closed()
                            and str(error) == "graph is closed"
                        ):
                            raise
                raise StopAsyncIteration
            if driver is None:
                try:
                    driver = self._graph._get_async_driver()
                    driver.ensure_running()
                except RuntimeError as error:
                    if self._graph._is_closing_or_closed() and str(error) in (
                        "graph is closed",
                        "graph is closing",
                    ):
                        self._close_local()
                        raise asyncio.CancelledError() from None
                    raise
                continue
            try:
                await driver.wait_for_change(generation)
            except RuntimeError as error:
                if self._graph._is_closing_or_closed() and str(error) in (
                    "graph is closed",
                    "graph is closing",
                ):
                    self._close_local()
                    raise asyncio.CancelledError() from None
                raise


# ---------------------------------------------------------------- 算子


class Kernel:
    """Base class for Python kernels.

    Subclasses implement ``process`` (required), optionally ``initialize`` / ``begin_run`` / ``end_run`` / ``shutdown``,
    and optionally a static ``get_contract(c)`` to declare port types and required
    side packets.

    Lifecycle is engine-managed: one instance per graph node; ``initialize`` runs once,
    ``begin_run`` and ``end_run`` bracket every run, ``process`` runs once per packet,
    and ``shutdown`` runs once at final teardown.

    These methods run synchronously on an engine callback thread. The ``Context``
    passed to a callback is valid only until that callback returns; saving and using
    it later raises ``ValueError``. Packets obtained from it remain valid. Do not call
    :meth:`Graph.close` from inside them: closing waits for the callback to return and
    would deadlock. Such calls raise ``RuntimeError`` and leave the graph open; close it
    from the owning thread after the callback has returned.

    Exceptions raised in these methods are caught, turned into a kernel failure, and
    folded into the graph-level error — they never cross the FFI boundary and crash.
    """

    def initialize(self, cc: Context) -> None:
        """Called once per instance. Read options and acquire long-lived resources here."""

    def process(self, cc: Context) -> None:
        """Called once per packet. Must be implemented."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement process(self, cc)"
        )

    def begin_run(self, cc: Context) -> None:
        """Called before every run. Acquire or reset per-run resources here."""

    def on_options_updated(self, cc: Context) -> None:
        """Called exclusively on a worker thread before the first ``process`` observing live option updates.

        Raising an exception rolls back that update without dropping in-flight packets or failing the graph.
        """

    def end_run(self, cc: Context) -> None:
        """Called once per run. Emit final results only for normal termination."""

    def shutdown(self, cc: Context) -> None:
        """Called once at final teardown, after failed initialization too."""


def kernel(name: str) -> Callable[[type], type]:
    """Register a :class:`Kernel` subclass so YAML can reference it by ``name``.

    Registration happens **when the decorator runs** (i.e. at import time), so make
    sure the import completes before :meth:`Graph.from_yaml`. Registering a duplicate
    name raises. Sequential full interpreter reinitialization is supported;
    subinterpreters and concurrent interpreters cannot register or call these kernels.
    """

    def decorator(cls: type) -> type:
        if not issubclass(cls, Kernel):
            raise TypeError(f"{cls.__name__} must subclass lmflow.Kernel")
        _native.register_kernel(name, cls)
        return cls

    return decorator


def load_plugin(path: str | os.PathLike[str]) -> None:
    """Load an out-of-tree native kernel plugin shared library (``.so`` / ``.dylib`` / ``.dll``).

    The plugin must implement Plugin ABI v3 and Core ABI v6 (for example, built against
    CMake ``lmflow::plugin`` / ``lmflow_add_plugin`` and ``lmflow/plugin.hpp``). Loading
    the same canonical file path more than once is an idempotent no-op. Loaded plugin
    handles remain resident for the lifetime of the process; any missing file, ABI
    mismatch, symbol error, or registration conflict raises :class:`RuntimeError` and
    leaves core registries unchanged.
    """
    _native.load_plugin(os.fspath(path))


def has_ffmpeg_kernels() -> bool:
    """Whether the optional FFmpeg audio/video kernels were loaded.

    Linux and macOS wheels include plugins that load a compatible FFmpeg 7.x
    runtime from the host system. If it is missing or incompatible, import still
    succeeds and only the media kernels are unavailable.
    """

    return bool(_native.has_ffmpeg_kernels())


def ffmpeg_kernel_load_error() -> str:
    """Diagnostic for why the optional FFmpeg kernels were not loaded.

    Returns an empty string when all attempted plugins loaded or no plugin was
    attempted. A non-empty result can also describe a partial load when only one
    of the audio/video plugins was registered.
    """

    return _ffmpeg_kernel_error


def has_cv_test_kernels() -> bool:
    """Whether the extension bundles the CV test kernel (built with ``python build.py --with-cv-test``).

    The production extension ships **without** OpenCV (ADR #14), so this is False by
    default; only a switch-built extension exposes ``CvInvertTest`` for Python.
    """
    return hasattr(_native, "register_cv_test_kernels")


def register_cv_test_kernels() -> None:
    """Test-only: register the CV kernel ``CvInvertTest``. Available only when the extension was built with ``--with-cv-test``."""
    fn = getattr(_native, "register_cv_test_kernels", None)
    if fn is None:
        raise RuntimeError("extension was not built with CV test kernels. Use: python python/build.py --with-cv-test")
    fn()


def set_log_callback(fn: Callable[[int, str], Any] | None) -> None:
    """Set the log callback ``fn(level, message)``; pass ``None`` to go silent.

    The callback may run on any worker thread (the engine holds no internal lock
    while calling it). Replacing or clearing it waits for in-flight callbacks to
    finish and releases the GIL while waiting, so native workers can complete.
    The previous callable is released only after that quiescence point. An installed
    callback is also cleared during interpreter shutdown.
    """
    _native.set_log_callback(fn)


def type_name(type_id: int) -> str:
    """Human-readable name of a type_id (for diagnostics)."""
    return _native.type_name(type_id)


def type_id(stable_name: str) -> int:
    """Return the canonical custom type id for ``stable_name``."""
    return _native.type_id(stable_name)


# ---------------------------------------------------------------- 图


class Graph:
    """A computation graph.

    **Always use it as a context manager**: the graph must be stopped before the
    interpreter is destroyed (see the module docstring).
    """

    def __init__(self) -> None:
        self._g = _native.Graph()
        self._closed = False
        self._closing = False
        self._driver_lock = threading.Lock()
        self._async_driver: _AsyncGraphDriver | None = None
        self._close_state = threading.local()

    # ---- 构造 ----

    @classmethod
    def from_yaml(cls, text: str) -> Graph:
        """Build a graph from YAML text."""
        g = cls()
        g._g.init_from_yaml(text)
        return g

    @classmethod
    def from_yaml_file(cls, path: str | os.PathLike[str]) -> Graph:
        """Build a graph from a YAML file."""
        g = cls()
        g._g.init_from_yaml_file(os.fspath(path))
        return g

    # ---- 上下文管理 ----

    def __enter__(self) -> Graph:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop the graph and release resources. Cancels unfinished work; idempotent.

        Calling this from one of this graph's Python kernel lifecycle callbacks
        (``create`` / ``get_contract`` / ``destroy`` / ``open`` / ``process`` / ``close``),
        observers, or wakeup callbacks raises ``RuntimeError`` and leaves the graph open,
        because native close must wait for the callback itself to return. Close the graph
        from outside the callback after it returns.
        """
        if self._closed:
            return
        # Reject same-graph callback close before waiting for another closer or
        # acquiring the driver gate: native close must wait for this callback to return.
        if self._g._in_callback():
            self._g.close()  # raises the canonical RuntimeError
        if getattr(self._close_state, "active", False):
            # Native close drops callback objects after teardown. A callable finalizer
            # can reenter this wrapper on the same thread; the C++ adapter has already
            # published its closed state by then, so this is a safe idempotent no-op.
            self._g.close()
            return

        with self._driver_lock:
            if self._closed:
                return
            driver = self._async_driver
            claimed_no_driver = driver is None and not self._closing
            if claimed_no_driver:
                self._closing = True
        prepared = driver.prepare_close() if driver is not None else False
        self._close_state.active = True
        try:
            try:
                # Keep the wrapper and driver open if native close rejects the intent.
                self._g.close()
            except BaseException:
                if prepared:
                    driver.rollback_close()
                elif claimed_no_driver:
                    with self._driver_lock:
                        self._closing = False
                raise
            with self._driver_lock:
                self._closed = True
                self._closing = False
                driver = self._async_driver
            if driver is not None:
                driver.finish_close()
        finally:
            self._close_state.active = False

    def __del__(self) -> None:  # pragma: no cover - 兜底,时机不保证
        try:
            self.close()
        except Exception:
            pass

    # ---- 启动前 ----

    def set_side_packet(self, name: str, value: Any) -> None:
        """Inject a constant input (model handle, calibration params…). Must be before :meth:`start`."""
        self._g.set_side_packet(name, value)

    def update_node_options(
        self,
        node: str,
        options: dict[str, Any] | str,
        *,
        mode: str | int = "merge",
        effective_ts: int | None = None,
    ) -> int:
        """Zero-downtime live update of a node's options (or a ``type: route`` node's rules).

        ``options`` may be a JSON object string or a Python ``dict``. ``mode`` is ``"merge"``
        (RFC 7396 JSON Merge Patch, default) or ``"replace"``. Pass ``effective_ts`` to schedule
        the switch deterministically at ``input_timestamp >= effective_ts``; omit for immediate.
        Block stages may be addressed as ``"<block>/<stage>"``. Returns the assigned version.
        """
        return self._g.update_node_options(
            node,
            _encode_options_json(options),
            _coerce_options_mode(mode),
            effective_ts,
        )

    def node_options_json(self, node: str) -> str:
        """Return the active options JSON string for ``node``."""
        text, _ = self._g.node_options_json(node)
        return text

    def node_options_version(self, node: str) -> int:
        """Return the active options version for ``node`` (0 for initial YAML options)."""
        _, version = self._g.node_options_json(node)
        return version

    def add_poller(self, port: str, *, observe_timestamp_bounds: bool = False) -> Poller:
        """Pull-mode subscription to a graph output port. Must be before :meth:`start`.

        With ``observe_timestamp_bounds=True``, the poller also receives empty packets whose
        timestamp is a monotonically advancing bound: no later data packet can have a timestamp
        below that value. ``TS_DONE`` is the final bound. Call :meth:`Poller.close` when stopping
        early to release this local subscription deterministically.
        """
        return self._g.add_poller(port, observe_timestamp_bounds)

    def events(self, port: str) -> AsyncOutputEvents:
        """Subscribe to typed asynchronous output events. Must be called before :meth:`start`.

        Iteration starts the graph when needed and yields :class:`PacketEvent`,
        :class:`TimestampBoundEvent`, then :class:`DoneEvent`. It shares the graph's single native
        wakeup callback with :meth:`run_async`, so several ports can be consumed concurrently
        without polling or displacing one another. ``DoneEvent`` ends only this output;
        await :meth:`run_async` separately for whole-graph completion and failures on other
        branches that occur after this stream has ended. Use ``async with`` or await
        :meth:`AsyncOutputEvents.aclose` when stopping early; cancelling one ``anext`` wait does
        not close the subscription or cancel the shared driver.
        """
        return AsyncOutputEvents(
            self, self.add_poller(port, observe_timestamp_bounds=True)
        )

    def observe(
        self,
        port: str,
        fn: Callable[[Packet], Any],
        *,
        observe_timestamp_bounds: bool = False,
    ) -> None:
        """Push-mode subscription. Must be before :meth:`start`, and **cannot be removed** once
        registered — it lives as long as the graph.

        The callback runs on **the thread that dispatched the packet**, with no buffering in
        between, so a slow callback holds up that worker. The packet retains an engine reference
        and remains readable after the callback returns. Do not call this graph's lifecycle
        methods from inside it; same-graph ``close()`` raises ``RuntimeError``.

        Several pollers and observers may share one port — each gets its own reference to the same
        packet, with no payload copy. Prefer :meth:`add_poller` unless the callback is trivial:
        a poller is buffered and participates in backpressure, an observer does neither.
        Set ``observe_timestamp_bounds=True`` to also receive empty-packet bound events.
        """
        self._g.observe(port, fn, observe_timestamp_bounds)

    def start(self) -> None:
        """Start the graph and begin scheduling. After this you cannot add_poller / set_side_packet / observe."""
        self._g.start()

    def reset(self) -> None:
        """Reset a finished graph so it can be started again, **keeping initialized
        kernel instances** — avoids rebuilding the graph and re-running ``initialize`` (e.g.
        reloading a model) for every session.

        The graph must be Terminated and idle (call :meth:`wait_done` first), else raises.
        Queues / stats / timestamp state are cleared; injected side packets and registered
        pollers/observers are kept, so you can reuse the same poller for the next run.
        """
        self._g.reset()

    # ---- 运行时 ----

    def input(self, port: str) -> Input:
        """Get an input-port handle (avoids per-packet name lookup on the hot path)."""
        return self._g.input(port)

    def send(self, port: str, value: Any, ts: int | None = None) -> None:
        """Convenience send (looks the port up internally). For high frequency, get a handle via :meth:`input`."""
        self._g.input(port).send(value, ts)

    def new_buffer(self, shape: Sequence[int], dtype: Any) -> tuple[Packet, Any]:
        """Have the **engine** allocate a buffer; returns ``(packet, writable numpy view)``.

        Use this when producing data directly into engine-owned memory. Existing
        ndarrays can instead be passed directly to ``send`` without copying.
        """
        return self._g.new_buffer(list(shape), dtype)

    def close_input(self, port: str) -> None:
        """Close one input port (tell upstream there is no more data on it)."""
        self._g.close_input(port)

    def close_all_inputs(self) -> None:
        """Close all input ports — lets the graph drain, finish, and terminate."""
        self._g.close_all_inputs()

    def cancel(self) -> None:
        """Cancel immediately: stop scheduling, drop in-flight packets. Does **not** interrupt a kernel callback already running."""
        self._g.cancel()

    def pause(self) -> None:
        """Pause scheduling: in-flight packets stop dispatching; ``send`` can still enqueue."""
        self._g.pause()

    def resume(self) -> None:
        """Resume scheduling paused by :meth:`pause`."""
        self._g.resume()

    def wait_done(self, timeout: float | None = None) -> None:
        """Wait for the graph to finish (close the inputs first). Releases the GIL while waiting.

        Raises :class:`Timeout` on expiry, :class:`KernelError` if the run failed, and plain
        ``RuntimeError`` if the graph was cancelled or is in the wrong state.
        """
        try:
            self._g.wait_done(timeout)
        except TimeoutError as e:
            raise Timeout(str(e)) from None

    def wait_until_idle(self, timeout: float | None = None) -> None:
        """Wait until in-flight packets are all processed, but **do not end the graph** (batch mode)."""
        try:
            self._g.wait_until_idle(timeout)
        except TimeoutError as e:
            raise Timeout(str(e)) from None

    def pump_step(self) -> bool:
        """Run at most one delegated host callback on the calling host thread.

        A callback is one ``Process`` or one ``Close`` attempt; both share the
        same graph-wide serial token. Event-loop hosts can call this repeatedly
        to advance ``DelegatingExecutor`` nodes without entering a blocking wait.
        """
        return bool(self._g.pump_step())

    def pump_steps(self, max_steps: int) -> int:
        """Run at most ``max_steps`` delegated host callbacks or close-progress steps.

        This bounds callback count, not wall-clock time or thread-pool work.
        """
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        return int(self._g.pump_steps(max_steps))

    async def run_async(
        self,
        *,
        timeout: float | None = None,
        cancel_grace: float = 0.0,
    ) -> None:
        """Run the graph without blocking the current asyncio event loop.

        If the graph is initialized, this method starts it. Engine threads signal the loop through
        a coalesced wakeup callback; delegated tasks are then drained on the event-loop thread.
        Pool-only graphs also wake the loop on completion or failure, so no polling timer is used.

        The graph must eventually terminate: close its inputs, let a source call
        :meth:`Context.source_done`, or call :meth:`cancel`. Cancelling the asyncio task cancels the
        graph and gives it up to ``cancel_grace`` seconds to terminate before re-raising
        :class:`asyncio.CancelledError`. ``timeout`` applies the same graph cancellation and
        cleanup policy, then raises :class:`Timeout`. A second task cancellation abandons a
        graceful wait immediately. The default ``cancel_grace=0.0`` does not wait; pass a positive
        grace when termination before :meth:`reset` matters. :meth:`close` remains the final
        synchronous cleanup fallback.
        """
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be finite and non-negative, or None")
        if not math.isfinite(cancel_grace) or cancel_grace < 0:
            raise ValueError("cancel_grace must be finite and non-negative")
        driver = self._get_async_driver()

        async def cancel_and_wait(reason: str) -> None:
            # Graph.close() commits or begins closing the wrapper before cancelling the
            # shared driver. Its waiters must preserve CancelledError/Timeout instead of
            # failing with "graph is closed" / "graph is closing".
            if self._is_closing_or_closed():
                return
            try:
                self.cancel()
            except RuntimeError as error:
                if self._is_closing_or_closed() and str(error) == "graph is closed":
                    return
                raise
            if self._is_closing_or_closed():
                return
            cleanup_coro = driver.wait_terminated()
            try:
                cleanup = asyncio.create_task(cleanup_coro)
            except RuntimeError:
                cleanup_coro.close()
                return
            try:
                await asyncio.wait_for(asyncio.shield(cleanup), timeout=cancel_grace)
            except RuntimeError as error:
                if self._is_closing_or_closed() and str(error) in (
                    "graph is closed",
                    "graph is closing",
                ):
                    return
                raise
            except asyncio.TimeoutError:
                warnings.warn(
                    f"run_async {reason} grace expired before the graph terminated; "
                    "Graph.close() will complete synchronous cleanup",
                    RuntimeWarning,
                    stacklevel=3,
                )
                cleanup.cancel()
                try:
                    await cleanup
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                cleanup.cancel()
                try:
                    await cleanup
                except asyncio.CancelledError:
                    pass
                raise

        try:
            if timeout is None:
                await driver.wait_terminated()
            else:
                await asyncio.wait_for(driver.wait_terminated(), timeout=timeout)
            # Close commits the driver as CLOSED before the scheduled task
            # cancellation is delivered. The drive task can therefore finish
            # normally in this race; preserve the same CancelledError contract
            # instead of querying the already-freed native graph.
            if self._is_closing_or_closed():
                raise asyncio.CancelledError()
            try:
                self.wait_done()
            except RuntimeError as error:
                if self._is_closing_or_closed() and str(error) == "graph is closed":
                    raise asyncio.CancelledError() from None
                raise
        except asyncio.TimeoutError as timed_out:
            await cancel_and_wait("timeout")
            raise Timeout(f"run_async timed out after {timeout} seconds") from timed_out
        except asyncio.CancelledError as cancelled:
            current = asyncio.current_task()
            uncancel = getattr(current, "uncancel", None)
            try:
                await cancel_and_wait("cancellation")
            except asyncio.CancelledError:
                if uncancel is not None:
                    uncancel()
            raise cancelled

    def _is_closing_or_closed(self) -> bool:
        if self._closed or self._closing:
            return True
        driver = self._async_driver
        return driver is not None and driver.is_closing_or_closed()

    def _get_async_driver(self) -> _AsyncGraphDriver:
        with self._driver_lock:
            if self._closed:
                raise RuntimeError("graph is closed")
            if self._closing:
                raise RuntimeError("graph is closing")
            if self._async_driver is None:
                self._async_driver = _AsyncGraphDriver(self)
            return self._async_driver

    # ---- 内省 ----

    @property
    def state(self) -> int:
        """Current graph state (values in :class:`GraphState`)."""
        return self._g.state

    def node_count(self) -> int:
        """Number of nodes in the graph (zero before YAML initialization)."""
        return self._g.node_count()

    def node_input_port_count(self, node: int) -> int:
        """Number of input ports on ``node``.

        Raises :class:`IndexError` when the node index is out of range and
        :class:`TypeError` when it is not an integer.
        """
        return self._g.node_input_port_count(_stats_index(node, "node index"))

    def node_stats(self, node: int) -> NodeStats:
        """Return a read-only :class:`NodeStats` snapshot for ``node``.

        This reads the engine's existing atomic counters and does not add work to
        the scheduler hot path. Raises :class:`IndexError` for an out-of-range
        node and :class:`TypeError` for a non-integer index.
        """
        return NodeStats(**self._g.node_stats(_stats_index(node, "node index")))

    def input_queue_stats(self, node: int, port: int) -> InputQueueStats:
        """Return read-only :class:`InputQueueStats` for one input port.

        Raises :class:`IndexError` when either index is out of range and
        :class:`TypeError` when an index is not an integer.
        """
        node_index = _stats_index(node, "node index")
        port_index = _stats_index(port, "input port index")
        return InputQueueStats(
            **self._g.input_queue_stats(node_index, port_index)
        )

    def to_dot(self, view: str = DotView.TOPOLOGY) -> str:
        """Graphviz DOT of the topology (pipe to ``dot -Tsvg``).

        Subgraph namespaces are restored as nested clusters; each node is
        coloured by the thread pool it runs on, and a legend lists every
        executor's thread count, pinned CPU cores (affinity), and realtime
        priority. Compact/diagnostics views also show queued, running,
        peak-queued, completed, total wait/execution time, saturation duration,
        and the main queued nodes. A saturated executor is orange, turning red
        after its ready queue remains non-empty for one second.

        ``view="compact"`` adds node state plus core throughput/latency counters
        without per-port and Poller diagnostics. ``view="diagnostics"`` adds the
        full queue/backpressure detail. Waiting source nodes show
        ``WAITING_SOURCE``, remaining wakeup time, yield count, and whether the
        delay came from ``rate``, ``source_yield``, or both. Node state uses the
        border colour while the fill remains the latency heat map.
        """
        views = {
            DotView.TOPOLOGY: 0,
            DotView.COMPACT: 1,
            DotView.DIAGNOSTICS: 2,
        }
        try:
            native_view = views[view]
        except KeyError:
            raise ValueError(
                "view must be 'topology', 'compact', or 'diagnostics'"
            ) from None
        return self._g.to_dot_view(native_view)

    def to_chrome_trace(self) -> str:
        """Per-invocation execution trace as Chrome Trace Event Format JSON.

        Open ``chrome://tracing`` (or perfetto) and load the string to see a
        timeline of which node ran when, on which worker thread, and for how
        long — detail the aggregate stats (total/max/percentile) cannot show.

        Requires ``trace_capacity: N`` (a bounded event-ring size, 0 = off) at
        the top level of the graph YAML; enabling it forces stats to ``full``
        (per-call timing is needed). When tracing is off this returns a valid
        empty trace (``{"traceEvents": [], ...}``).
        """
        return self._g.to_chrome_trace()

    def last_error(self) -> str:
        """Graph-level error text — the only place to get a worker-thread kernel's failure reason."""
        return self._g.last_error()

    def dropped_count(self, port: str) -> int:
        """Cumulative packets dropped on that edge (only the fixed_size policy drops)."""
        return self._g.dropped_count(port)

    def counter_value(self, name: str) -> int:
        """Current value of a kernel-reported counter."""
        return self._g.counter_value(name)

    def __repr__(self) -> str:
        state = GraphState.TERMINATED if self._closed else self.state
        return f"<lmflow.Graph state={state}>"


def _poller_iter(self: Poller) -> Iterator[Packet]:
    """Let a poller be iterated directly with ``for``: it stops when the graph ends."""
    while True:
        pkt = self.next()
        if pkt is None:
            return
        yield pkt


Poller.__iter__ = _poller_iter  # type: ignore[attr-defined]

# 版本信息
ABI_VERSION = _native.ABI_VERSION
__version__ = "0.10.0"

if sys.version_info < (3, 8):  # pragma: no cover
    raise RuntimeError("lmflow requires Python 3.8+")
