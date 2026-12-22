package dev.lmflow.camerax

import android.graphics.Bitmap
import android.graphics.PixelFormat
import androidx.camera.core.ImageProxy
import org.json.JSONObject
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

data class VisionMetrics(
    val timestampUs: Long,
    val width: Int,
    val height: Int,
    val luma: Double,
    val edgeDensity: Double,
    val motion: Double,
    val kernelUs: Long,
    val frameIndex: Long,
)

data class TelemetrySnapshot(
    val hasMetrics: Boolean,
    val hasOverlay: Boolean,
    val session: Long,
    val submitted: Long,
    val processed: Long,
    val ingressDrops: Long,
    val pollerDrops: Long,
    val queued: Long,
    val activeLeases: Long,
    val preprocessAvgUs: Double,
    val preprocessMaxUs: Long,
    val analyzeAvgUs: Double,
    val analyzeMaxUs: Long,
    val metrics: VisionMetrics?,
)

enum class SubmitResult(val code: Int) {
    ACCEPTED(0),
    DROPPED(1),
    NOT_ADOPTED(2);

    companion object {
        fun fromCode(code: Int): SubmitResult = entries.firstOrNull { it.code == code } ?: NOT_ADOPTED
    }
}

/**
 * JNI wrapper over LMFlow's native VisionEngine.
 *
 * Zero-copy ImageProxy ownership contract:
 *  - On ACCEPTED or DROPPED, native adopted the DirectByteBuffer via lmflow_packet_adopt_buffer()
 *    and guarantees ImageProxy.close() is called from ReleaseImageProxyLease().
 *  - On NOT_ADOPTED, packet adoption did not happen, so this wrapper closes imageProxy immediately.
 */
class LmFlowVisionEngine private constructor() : AutoCloseable {

    private var nativeHandle: Long = 0L

    // Shared read lock allows lock-free concurrency across submitImageProxy/pollLatest/pause/resume
    // while writeLock guarantees close() never destroys the native handle during an in-flight JNI call.
    private val handleLock = ReentrantReadWriteLock()

    companion object {
        init {
            System.loadLibrary("lmflow_camerax_jni")
        }

        fun create(graphYaml: String): LmFlowVisionEngine {
            val engine = LmFlowVisionEngine()
            val handle = engine.nativeCreate(graphYaml, ImageProxy::class.java)
            check(handle != 0L) {
                "Failed to initialize native LMFlow VisionEngine — check logcat tag 'lmflow' / 'LMFlowCameraX'"
            }
            engine.nativeHandle = handle
            return engine
        }
    }

    fun submitImageProxy(imageProxy: ImageProxy): SubmitResult = handleLock.read {
        val handle = nativeHandle
        if (handle == 0L || imageProxy.format != PixelFormat.RGBA_8888 || imageProxy.planes.isEmpty()) {
            imageProxy.close()
            return@read SubmitResult.NOT_ADOPTED
        }

        val plane = imageProxy.planes[0]
        val buffer = plane.buffer
        if (!buffer.isDirect) {
            imageProxy.close()
            return@read SubmitResult.NOT_ADOPTED
        }

        val timestampUs = imageProxy.imageInfo.timestamp / 1000L
        val code = nativeSubmitFrame(
            handle = handle,
            imageProxy = imageProxy,
            directBuffer = buffer,
            bufferPos = buffer.position(),
            bufferLimit = buffer.limit(),
            width = imageProxy.width,
            height = imageProxy.height,
            rowStride = plane.rowStride,
            pixelStride = plane.pixelStride,
            timestampUs = timestampUs,
        )
        val result = SubmitResult.fromCode(code)
        if (result == SubmitResult.NOT_ADOPTED) {
            imageProxy.close()
        }
        result
    }

    fun pollLatest(overlayBitmap: Bitmap): TelemetrySnapshot? = handleLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read null
        val jsonText = nativePollFrame(handle, overlayBitmap) ?: return@read null
        parseTelemetry(jsonText)
    }

    fun pause(): Boolean = handleLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read false
        nativePause(handle)
    }

    fun resume(): Boolean = handleLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read false
        nativeResume(handle)
    }

    /**
     * Applies a zero-downtime live option patch to a running graph node (e.g., "preprocess"
     * or "analyze") without pausing or rebuilding the graph. Returns the queued options
     * version (> 0) on success, or 0 on validation/state failure.
     */
    fun updateNodeOptions(
        nodeName: String,
        optionsJson: String,
        replace: Boolean = false,
        effectiveTsUs: Long = Long.MIN_VALUE,
    ): Long = handleLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read 0L
        nativeUpdateNodeOptions(
            handle = handle,
            nodeName = nodeName,
            optionsJson = optionsJson,
            mode = if (replace) 1 else 0,
            effectiveTs = effectiveTsUs,
        )
    }

    fun nodeOptionsJson(nodeName: String): String? = handleLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read null
        nativeNodeOptionsJson(handle, nodeName)
    }

    override fun close() = handleLock.write {
        val handle = nativeHandle
        if (handle != 0L) {
            nativeHandle = 0L
            nativeDestroy(handle)
        }
    }

    private fun parseTelemetry(jsonText: String): TelemetrySnapshot {
        val root = JSONObject(jsonText)
        val mObj = root.optJSONObject("metrics")
        val metrics = mObj?.let {
            VisionMetrics(
                timestampUs = it.optLong("ts_us"),
                width = it.optInt("width"),
                height = it.optInt("height"),
                luma = it.optDouble("luma"),
                edgeDensity = it.optDouble("edge_density"),
                motion = it.optDouble("motion"),
                kernelUs = it.optLong("kernel_us"),
                frameIndex = it.optLong("frame_index"),
            )
        }
        return TelemetrySnapshot(
            hasMetrics = root.optBoolean("has_metrics"),
            hasOverlay = root.optBoolean("has_overlay"),
            session = root.optLong("session"),
            submitted = root.optLong("submitted"),
            processed = root.optLong("processed"),
            ingressDrops = root.optLong("ingress_drops"),
            pollerDrops = root.optLong("poller_drops"),
            queued = root.optLong("queued"),
            activeLeases = root.optLong("active_leases"),
            preprocessAvgUs = root.optDouble("preprocess_avg_us"),
            preprocessMaxUs = root.optLong("preprocess_max_us"),
            analyzeAvgUs = root.optDouble("analyze_avg_us"),
            analyzeMaxUs = root.optLong("analyze_max_us"),
            metrics = metrics,
        )
    }

    private external fun nativeCreate(graphYaml: String, imageProxyClass: Class<*>): Long

    private external fun nativeSubmitFrame(
        handle: Long,
        imageProxy: ImageProxy,
        directBuffer: java.nio.ByteBuffer,
        bufferPos: Int,
        bufferLimit: Int,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        timestampUs: Long,
    ): Int

    private external fun nativePollFrame(handle: Long, overlayBitmap: Bitmap): String?
    private external fun nativePause(handle: Long): Boolean
    private external fun nativeResume(handle: Long): Boolean
    private external fun nativeUpdateNodeOptions(
        handle: Long,
        nodeName: String,
        optionsJson: String,
        mode: Int,
        effectiveTs: Long,
    ): Long
    private external fun nativeNodeOptionsJson(handle: Long, nodeName: String): String?
    private external fun nativeDestroy(handle: Long)
}
