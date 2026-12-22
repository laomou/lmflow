package dev.lmflow

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong

/** Contiguous CPU copy of an LMFLOW_TYPE_BUFFER packet payload. */
class BufferData(
    val bytes: ByteArray,
    val shape: LongArray,
    val dtypeRaw: Int,
) {
    val dtype: DType get() = DType.fromRaw(dtypeRaw)
    val ndim: Int get() = shape.size

    /** Decodes little-endian F32 buffer contents into a FloatArray. */
    fun toFloatArray(): FloatArray {
        require(dtype == DType.F32) { "Expected F32 buffer, got $dtype" }
        val count = bytes.size / 4
        val out = FloatArray(count)
        ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer().get(out)
        return out
    }

    /** Decodes native-endian I32 buffer contents into an IntArray. */
    fun toIntArray(): IntArray {
        require(dtype == DType.I32) { "Expected I32 buffer, got $dtype" }
        val count = bytes.size / 4
        val out = IntArray(count)
        ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asIntBuffer().get(out)
        return out
    }
}

/**
 * Resource-managed LMFlow data packet.
 *
 * Sending a packet via [Input.send], [Input.trySend], or [Graph.setSidePacket]
 * transfers ownership into the native engine and closes this wrapper.
 * Always close received packets (e.g. via Kotlin `.use { ... }`).
 */
class Packet internal constructor(nativeHandle: Long) : AutoCloseable {
    private val handle = AtomicLong(nativeHandle)

    private fun requireHandle(): Long {
        val h = handle.get()
        if (h == 0L) throw LmFlowException(StatusCode.STATE.code, "Packet has already been closed or moved")
        return h
    }

    internal fun takeHandle(): Long {
        val h = handle.getAndSet(0L)
        if (h == 0L) throw LmFlowException(StatusCode.STATE.code, "Packet has already been closed or moved")
        return h
    }

    val isClosed: Boolean get() = handle.get() == 0L
    val timestamp: Long get() = NativeBridge.packetTimestamp(requireHandle())
    val typeId: Long get() = NativeBridge.packetTypeId(requireHandle())

    fun asLong(): Long = NativeBridge.packetAsI64(requireHandle())
    fun asDouble(): Double = NativeBridge.packetAsF64(requireHandle())
    fun asBoolean(): Boolean = NativeBridge.packetAsBool(requireHandle())
    fun asString(): String = NativeBridge.packetAsString(requireHandle())
    fun asBytes(): ByteArray = NativeBridge.packetAsBytes(requireHandle())
    fun asBuffer(): BufferData = NativeBridge.packetAsBuffer(requireHandle())

    fun setMetadata(key: String, value: String): Packet = apply {
        NativeBridge.packetSetMetadataStr(requireHandle(), key, value)
    }

    fun setMetadata(key: String, value: Long): Packet = apply {
        NativeBridge.packetSetMetadataI64(requireHandle(), key, value)
    }

    fun setMetadata(key: String, value: Double): Packet = apply {
        NativeBridge.packetSetMetadataF64(requireHandle(), key, value)
    }

    fun setMetadata(key: String, value: Boolean): Packet = apply {
        NativeBridge.packetSetMetadataBool(requireHandle(), key, value)
    }

    fun metadataString(key: String): String? = NativeBridge.packetMetadataStr(requireHandle(), key)
    fun metadataLong(key: String): Long? = NativeBridge.packetMetadataI64(requireHandle(), key)
    fun metadataDouble(key: String): Double? = NativeBridge.packetMetadataF64(requireHandle(), key)
    fun metadataBoolean(key: String): Boolean? = NativeBridge.packetMetadataBool(requireHandle(), key)

    /** Zero-copy shallow clone (increments native Arc reference count). */
    fun clonePacket(): Packet = Packet(NativeBridge.packetClone(requireHandle()))

    fun debugString(): String = NativeBridge.packetDebugString(handle.get())

    override fun toString(): String = debugString()

    override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            NativeBridge.packetDrop(h)
        }
    }

    companion object {
        @JvmStatic
        fun fromLong(value: Long, timestamp: Long = 0L): Packet =
            Packet(NativeBridge.packetFromI64(value, timestamp))

        @JvmStatic
        fun fromDouble(value: Double, timestamp: Long = 0L): Packet =
            Packet(NativeBridge.packetFromF64(value, timestamp))

        @JvmStatic
        fun fromBoolean(value: Boolean, timestamp: Long = 0L): Packet =
            Packet(NativeBridge.packetFromBool(value, timestamp))

        @JvmStatic
        fun fromString(value: String, timestamp: Long = 0L): Packet =
            Packet(NativeBridge.packetFromString(value, timestamp))

        @JvmStatic
        fun fromBytes(data: ByteArray, timestamp: Long = 0L): Packet =
            Packet(NativeBridge.packetFromBytes(data, timestamp))

        @JvmStatic
        fun fromBuffer(data: ByteArray, shape: LongArray, dtype: DType, timestamp: Long = 0L): Packet =
            Packet(NativeBridge.packetFromBuffer(data, shape, dtype.rawValue, timestamp))

        @JvmStatic
        fun fromFloatBuffer(values: FloatArray, shape: LongArray, timestamp: Long = 0L): Packet {
            val buf = ByteBuffer.allocate(values.size * 4).order(ByteOrder.nativeOrder())
            buf.asFloatBuffer().put(values)
            return fromBuffer(buf.array(), shape, DType.F32, timestamp)
        }
    }
}
