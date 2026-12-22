package dev.lmflow

/** Status codes returned by the LMFlow Core C ABI v6. */
enum class StatusCode(val code: Int) {
    OK(0),
    INVALID_ARG(1),
    NOT_FOUND(2),
    KERNEL(3),
    PANIC(4),
    WOULD_BLOCK(5),
    TIMEOUT(6),
    CANCELLED(7),
    CLOSED(8),
    ABI(9),
    UNSUPPORTED(10),
    STATE(11),
    UNKNOWN(-1);

    companion object {
        @JvmStatic
        fun fromCode(code: Int): StatusCode = entries.firstOrNull { it.code == code } ?: UNKNOWN
    }
}

/** Exception thrown when an LMFlow C ABI call returns a non-OK status. */
class LmFlowException(
    val statusCode: Int,
    message: String,
) : RuntimeException(message) {
    val status: StatusCode get() = StatusCode.fromCode(statusCode)
}

/** Log severity matching LMFlowLogLevel. */
enum class LogLevel(val rawValue: Int) {
    ERROR(0),
    WARN(1),
    INFO(2),
    DEBUG(3);

    companion object {
        @JvmStatic
        fun fromRaw(raw: Int): LogLevel = entries.firstOrNull { it.rawValue == raw } ?: DEBUG
    }
}

/** Callback interface receiving native LMFlow engine logs. */
fun interface LogCallback {
    fun onLog(levelRaw: Int, message: String)
}

/** Buffer element data type matching LMFLOW_DTYPE_*. */
enum class DType(val rawValue: Int, val byteSize: Int) {
    U8(0, 1),
    I8(1, 1),
    U16(2, 2),
    I16(3, 2),
    I32(4, 4),
    I64(5, 8),
    F16(6, 2),
    F32(7, 4),
    F64(8, 8);

    companion object {
        @JvmStatic
        fun fromRaw(raw: Int): DType =
            entries.firstOrNull { it.rawValue == raw }
                ?: throw IllegalArgumentException("Unknown LMFlow DType raw value: $raw")
    }
}

/** Lifecycle state of a Graph, matching LMFlowGraphState. */
enum class GraphState(val rawValue: Int) {
    CREATED(0),
    INITIALIZED(1),
    RUNNING(2),
    DRAINING(3),
    TERMINATED(4);

    companion object {
        @JvmStatic
        fun fromRaw(raw: Int): GraphState = entries.firstOrNull { it.rawValue == raw } ?: TERMINATED
    }
}

/** Overflow policy for bounded output pollers, matching LMFLOW_POLLER_*. */
enum class PollerOverflow(val rawValue: Int) {
    BLOCK(0),
    DROP_OLDEST(1),
    DROP_NEWEST(2),
    LATEST(3),
}

/** Graphviz DOT export view matching LMFlowDotView. */
enum class DotView(val rawValue: Int) {
    TOPOLOGY(0),
    COMPACT(1),
    DIAGNOSTICS(2),
}

/** Per-node execution statistics snapshot from lmflow_graph_node_stats. */
data class NodeStats(
    val nodeName: String,
    val kernelName: String,
    val running: Boolean,
    val runningForUs: Long,
    val processed: Long,
    val errors: Long,
    val totalProcessUs: Long,
    val maxProcessUs: Long,
    val packetsIn: Long,
    val packetsOut: Long,
    val peakQueueDepth: Long,
    val queued: Long,
)

/** Global LMFlow runtime utilities and ABI constants. */
object LmFlow {
    const val TYPE_NONE: Long = 0L
    const val TYPE_BYTES: Long = 1L
    const val TYPE_I64: Long = 2L
    const val TYPE_F64: Long = 3L
    const val TYPE_BOOL: Long = 4L
    const val TYPE_STR: Long = 5L
    const val TYPE_BUFFER: Long = 6L
    const val TYPE_HOST_OBJECT: Long = 7L

    /** Returns the Core C ABI version compiled into liblmflow.so (currently 6). */
    @JvmStatic
    fun abiVersion(): Int = NativeBridge.abiVersion()

    /** Routes LMFlow core and kernel logs into Android logcat under tag "lmflow". */
    @JvmStatic
    fun installPlatformLogSink() = NativeBridge.installPlatformLogSink()

    /** Installs a custom log callback, or clears it when null. */
    @JvmStatic
    fun setLogCallback(callback: ((LogLevel, String) -> Unit)?) {
        if (callback == null) {
            NativeBridge.setLogCallback(null)
        } else {
            NativeBridge.setLogCallback { raw, msg -> callback(LogLevel.fromRaw(raw), msg) }
        }
    }

    /** Computes the stable FNV-1a type ID for a custom type name (e.g. "lmflow.gpu.Buffer"). */
    @JvmStatic
    fun typeId(stableName: String): Long = NativeBridge.typeId(stableName)

    /** Resolves a human-readable type name for a built-in or registered custom type ID. */
    @JvmStatic
    fun typeName(typeId: Long): String = NativeBridge.typeName(typeId)
}
