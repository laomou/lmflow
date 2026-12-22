package dev.lmflow.smoke

import android.app.Activity
import android.os.Bundle
import android.util.Log
import android.widget.TextView
import dev.lmflow.DType
import dev.lmflow.DotView
import dev.lmflow.Graph
import dev.lmflow.LmFlow
import dev.lmflow.LmFlowException
import dev.lmflow.Packet
import java.util.Collections

class SmokeActivity : Activity() {
    companion object {
        private const val TAG = "LmFlowSmoke"

        init {
            System.loadLibrary("smoke_native")
        }

        @JvmStatic
        external fun nativeGpuBufferTypeId(): Long
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val tv = TextView(this).apply { textSize = 14f }
        setContentView(tv)

        val summary = try {
            runSmokeSuite()
        } catch (t: Throwable) {
            val msg = "LMFLOW_SMOKE_RESULT: FAIL: ${t::class.java.simpleName}: ${t.message}"
            Log.e(TAG, msg, t)
            msg
        }
        tv.text = summary
    }

    private fun runSmokeSuite(): String {
        LmFlow.installPlatformLogSink()
        check(LmFlow.abiVersion() == 6) { "Expected ABI 6, got ${LmFlow.abiVersion()}" }

        val nativeGpuTid = nativeGpuBufferTypeId()
        val kotlinGpuTid = LmFlow.typeId("lmflow.gpu.Buffer")
        check(nativeGpuTid != 0L && nativeGpuTid == kotlinGpuTid) {
            "GpuBuffer typeId mismatch: native=$nativeGpuTid kotlin=$kotlinGpuTid"
        }

        // 1. Packet round-trips (including supplementary Unicode & F32 tensor)
        Packet.fromLong(-42_000L, 100L).use { p ->
            check(p.asLong() == -42_000L && p.timestamp == 100L)
        }
        Packet.fromBoolean(true, 101L).use { p ->
            check(p.asBoolean())
        }
        val unicode = "LMFlow 🚀 Android Prefab 跨语言测试"
        Packet.fromString(unicode, 102L).use { p ->
            p.setMetadata("tag", "kotlin-🚀")
            p.setMetadata("seq", 9L)
            p.setMetadata("ratio", 0.75)
            p.setMetadata("ok", true)
            check(p.asString() == unicode)
            check(p.metadataString("tag") == "kotlin-🚀")
            check(p.metadataLong("seq") == 9L)
            check(kotlin.math.abs((p.metadataDouble("ratio") ?: 0.0) - 0.75) < 1e-9)
            check(p.metadataBoolean("ok") == true)
            p.clonePacket().use { cloned ->
                check(cloned.asString() == unicode)
            }
        }
        val rawBytes = byteArrayOf(0, 127, -128, -1)
        Packet.fromBytes(rawBytes, 103L).use { p ->
            check(p.asBytes().contentEquals(rawBytes))
        }
        val floats = floatArrayOf(1.5f, -2.25f, 3.0f, 4.5f, 5.0f, 6.25f)
        Packet.fromFloatBuffer(floats, longArrayOf(2L, 3L), 104L).use { p ->
            val buf = p.asBuffer()
            check(buf.dtype == DType.F32)
            check(buf.shape.contentEquals(longArrayOf(2L, 3L)))
            check(buf.toFloatArray().contentEquals(floats))
        }

        // 2. Hybrid Graph: built-in ScaleKernel (inside liblmflow.so) -> custom Prefab C++
        //    SmokeAddOffset (inside libsmoke_native.so), driven from Kotlin with Poller + Observer.
        val yaml = """
            stats: "full"
            trace_capacity: 256
            input_ports: ["x"]
            output_ports: ["y"]
            nodes:
              - name: "scale"
                kernel: "ScaleKernel"
                input_ports: ["x"]
                output_ports: ["scaled"]
                options: { factor: 2 }
              - name: "offset"
                kernel: "SmokeAddOffset"
                input_ports: ["scaled"]
                output_ports: ["y"]
                options: { offset: 10 }
        """.trimIndent()

        val observed = Collections.synchronizedList(mutableListOf<Long>())
        val polled = mutableListOf<Long>()

        Graph.fromYaml(yaml).use { g ->
            g.addPoller("y").use { poller ->
                g.observe("y") { pkt ->
                    observed.add(pkt.asLong())
                }
                g.start()
                g.input("x").use { inp ->
                    for (i in 1..4) {
                        inp.send(Packet.fromLong(i.toLong(), i * 10L))
                    }
                    inp.closeInput()
                }
                while (true) {
                    val p = poller.next() ?: break
                    p.use { polled.add(it.asLong()) }
                }
                g.waitDone()
            }

            check(polled == listOf(12L, 14L, 16L, 18L)) { "Polled mismatch: $polled" }
            check(observed == listOf(12L, 14L, 16L, 18L)) { "Observed mismatch: $observed" }

            val dot = g.toDot(DotView.DIAGNOSTICS)
            check(dot.contains("scale") && dot.contains("offset"))
            val trace = g.toChromeTrace()
            check(trace.contains("traceEvents"))
            val stats = g.allNodeStats()
            check(stats.size == 2 && stats.all { it.processed == 4L })

            // 3. Warm Graph.reset() reuse
            g.reset()
            g.addPoller("y").use { poller2 ->
                g.start()
                g.input("x").use { inp2 ->
                    inp2.send(Packet.fromLong(50L, 100L))
                    inp2.closeInput()
                }
                val out2 = poller2.next() ?: error("Missing session-2 output")
                out2.use { check(it.asLong() == 110L) { "Session-2 got ${it.asLong()}" } }
                check(poller2.next() == null)
                g.waitDone()
            }
        }

        // 4. Typed error on invalid YAML
        var gotExpectedError = false
        try {
            Graph.fromYaml("nodes: [{ name: bad, kernel: MissingKernel }]").close()
        } catch (e: LmFlowException) {
            gotExpectedError = e.statusCode != 0 && (e.message?.isNotEmpty() == true)
        }
        check(gotExpectedError) { "Expected LmFlowException for missing kernel" }

        val msg = "LMFLOW_SMOKE_RESULT: PASS abi=6 gpu_tid=$nativeGpuTid polled=$polled observed=$observed reset_ok=true"
        Log.i(TAG, msg)
        return msg
    }
}
