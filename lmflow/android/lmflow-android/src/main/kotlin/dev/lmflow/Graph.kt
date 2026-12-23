package dev.lmflow

import java.util.concurrent.atomic.AtomicLong

/** Internal JNI observer trampoline interface invoked from native worker threads. */
interface PacketObserver {
    fun onNativePacket(nativePacketHandle: Long)
}

/** Hot-path handle for pushing packets into a Graph input port. */
class Input internal constructor(nativeHandle: Long) : AutoCloseable {
    private val handle = AtomicLong(nativeHandle)

    private fun requireHandle(): Long {
        val h = handle.get()
        if (h == 0L) throw LmFlowException(StatusCode.STATE.code, "Input handle is closed")
        return h
    }

    /** Blocks until the packet is accepted, transferring ownership of [packet]. */
    fun send(packet: Packet) {
        NativeBridge.inputSend(requireHandle(), packet.takeHandle())
    }

    /**
     * Non-blocking send. Always consumes [packet].
     * Returns `true` if queued, or `false` if the input watermark is currently full (`WOULD_BLOCK`).
     */
    fun trySend(packet: Packet): Boolean =
        NativeBridge.inputTrySend(requireHandle(), packet.takeHandle())

    /** Signals EOF on this input port without releasing the handle yet. */
    fun closeInput() {
        NativeBridge.inputClose(requireHandle())
    }

    override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            NativeBridge.inputFree(h)
        }
    }
}

/** Pull-mode output reader for a Graph output port. */
class Poller internal constructor(nativeHandle: Long) : AutoCloseable {
    private val handle = AtomicLong(nativeHandle)

    private fun requireHandle(): Long {
        val h = handle.get()
        if (h == 0L) throw LmFlowException(StatusCode.STATE.code, "Poller is closed")
        return h
    }

    /** Blocks until the next packet arrives, or returns `null` when the stream closes/cancels. */
    fun next(): Packet? {
        val p = NativeBridge.pollerNext(requireHandle())
        return if (p == 0L) null else Packet(p)
    }

    /** Non-blocking poll; returns `null` if no packet is ready or the stream ended. */
    fun tryNext(): Packet? {
        val p = NativeBridge.pollerTryNext(requireHandle())
        return if (p == 0L) null else Packet(p)
    }

    /** Blocks up to [timeoutMs] milliseconds; returns `null` on timeout or stream end. */
    fun nextTimeout(timeoutMs: Long): Packet? {
        val p = NativeBridge.pollerNextTimeout(requireHandle(), timeoutMs)
        return if (p == 0L) null else Packet(p)
    }

    /** Cumulative packets dropped due to a bounded lossy overflow policy. */
    val droppedCount: Long get() = NativeBridge.pollerDroppedCount(requireHandle())

    override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            NativeBridge.pollerFree(h)
        }
    }
}

/**
 * Thin, resource-safe Kotlin wrapper around an LMFlow dataflow [Graph].
 *
 * Supports the full LMFlow lifecycle (`fromYaml`, `start`, `input`, `addPoller`, `observe`,
 * `reset`, `pause`/`resume`, `cancel`, `waitDone`, diagnostics) while sharing the exact same
 * `liblmflow.so` kernel & type registry as any Prefab C++ native code in the app.
 */
class Graph private constructor(nativeHandle: Long) : AutoCloseable {
    private val handle = AtomicLong(nativeHandle)

    private fun requireHandle(): Long {
        val h = handle.get()
        if (h == 0L) throw LmFlowException(StatusCode.STATE.code, "Graph is closed")
        return h
    }

    val isClosed: Boolean get() = handle.get() == 0L
    val state: GraphState get() = GraphState.fromRaw(NativeBridge.graphState(requireHandle()))
    val totalQueued: Long get() = NativeBridge.graphTotalQueued(requireHandle())
    val inputPorts: List<String> get() = NativeBridge.graphInputPorts(requireHandle()).toList()
    val outputPorts: List<String> get() = NativeBridge.graphOutputPorts(requireHandle()).toList()
    val nodeNames: List<String> get() = NativeBridge.graphNodeNames(requireHandle()).toList()

    fun start() = NativeBridge.graphStart(requireHandle())
    fun reset() = NativeBridge.graphReset(requireHandle())

    /**
     * Applies a live options update to [node] (or `"<block>/<stage>"` for an inline block stage)
     * without tearing down or pausing the graph.
     *
     * Pass [effectiveTs] = [LmFlow.TS_UNSET] (default) to activate immediately on the next
     * scheduled invocation, or a stream timestamp to activate deterministically for invocations
     * with `input_timestamp >= effectiveTs`.
     *
     * @return the assigned monotonic options version for this update.
     */
    @JvmOverloads
    fun updateNodeOptions(
        node: String,
        optionsJson: String,
        mode: OptionsUpdateMode = OptionsUpdateMode.MERGE_PATCH,
        effectiveTs: Long = LmFlow.TS_UNSET,
    ): Long = NativeBridge.graphUpdateNodeOptions(
        requireHandle(),
        node,
        optionsJson,
        mode.rawValue,
        effectiveTs,
    )

    /** Reads back [node]'s currently active options JSON and monotonic revision. */
    fun nodeOptions(node: String): NodeOptions =
        NativeBridge.graphNodeOptions(requireHandle(), node)

    /** Reads back [node]'s currently active options JSON string. */
    fun nodeOptionsJson(node: String): String =
        NativeBridge.graphNodeOptions(requireHandle(), node).json
    fun pause() = NativeBridge.graphPause(requireHandle())
    fun resume() = NativeBridge.graphResume(requireHandle())
    fun cancel() = NativeBridge.graphCancel(requireHandle())
    fun shutdown() = NativeBridge.graphShutdown(requireHandle())
    fun waitDone() = NativeBridge.graphWaitDone(requireHandle())
    fun waitDoneTimeout(timeoutMs: Long): Boolean = NativeBridge.graphWaitDoneTimeout(requireHandle(), timeoutMs)
    fun waitUntilIdle() = NativeBridge.graphWaitIdle(requireHandle())
    fun waitUntilIdleTimeout(timeoutMs: Long): Boolean = NativeBridge.graphWaitIdleTimeout(requireHandle(), timeoutMs)
    fun closeInput(port: String) = NativeBridge.graphCloseInput(requireHandle(), port)
    fun closeAllInputs() = NativeBridge.graphCloseAllInputs(requireHandle())

    fun setSidePacket(name: String, packet: Packet) {
        NativeBridge.graphSetSidePacket(requireHandle(), name, packet.takeHandle())
    }

    fun input(port: String): Input = Input(NativeBridge.graphInputOpen(requireHandle(), port))

    /**
     * Attaches a pull-mode [Poller] to [port].
     * Pass `capacity > 0` for a bounded poller using [overflowPolicy].
     */
    @JvmOverloads
    fun addPoller(
        port: String,
        capacity: Int = 0,
        overflowPolicy: PollerOverflow = PollerOverflow.DROP_OLDEST,
    ): Poller = Poller(NativeBridge.graphAddPoller(requireHandle(), port, capacity, overflowPolicy.rawValue))

    /**
     * Registers a push-mode observer callback on [port].
     * The callback receives an owned [Packet] and is invoked on an LMFlow worker thread;
     * close the packet inside the callback (or transfer it for later closing).
     */
    fun observe(port: String, callback: (Packet) -> Unit) {
        val bridge = object : PacketObserver {
            override fun onNativePacket(nativePacketHandle: Long) {
                callback(Packet(nativePacketHandle))
            }
        }
        NativeBridge.graphObserve(requireHandle(), port, bridge)
    }

    fun nodeStats(nodeIndex: Int): NodeStats = NativeBridge.graphNodeStats(requireHandle(), nodeIndex)

    fun allNodeStats(): List<NodeStats> {
        val h = requireHandle()
        val count = NativeBridge.graphNodeNames(h).size
        return List(count) { i -> NativeBridge.graphNodeStats(h, i) }
    }

    fun counterValue(name: String): Long = NativeBridge.graphCounterValue(requireHandle(), name)
    fun counterNames(): List<String> = NativeBridge.graphCounterNames(requireHandle()).toList()
    fun dump(): String = NativeBridge.graphDump(requireHandle())

    @JvmOverloads
    fun toDot(view: DotView = DotView.DIAGNOSTICS): String =
        NativeBridge.graphToDot(requireHandle(), view.rawValue)

    fun toChromeTrace(): String = NativeBridge.graphToChromeTrace(requireHandle())

    override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            NativeBridge.graphFree(h)
        }
    }

    companion object {
        @JvmStatic
        fun fromYaml(yaml: String): Graph = Graph(NativeBridge.graphFromYaml(yaml))

        @JvmStatic
        fun fromYamlFile(path: String): Graph = Graph(NativeBridge.graphFromYamlFile(path))
    }
}
