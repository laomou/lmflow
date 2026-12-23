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
import dev.lmflow.OptionsUpdateMode
import dev.lmflow.Packet
import dev.lmflow.StatusCode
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

        // 5. Runtime Control Plane: live MERGE_PATCH, REPLACE, scheduled effectiveTs, and rollback
        val liveOutputs = mutableListOf<Long>()
        Graph.fromYaml(yaml).use { g ->
            val initialScale = g.nodeOptions("scale")
            check(initialScale.version == 0L && initialScale.json.contains("2")) {
                "Unexpected initial scale options: $initialScale"
            }
            check(g.nodeOptionsJson("offset").contains("10")) {
                "Unexpected initial offset JSON: ${g.nodeOptionsJson("offset")}"
            }

            g.addPoller("y").use { poller ->
                g.start()
                g.input("x").use { inp ->
                    // ts=10: factor=2, offset=10 -> 1*2 + 10 = 12
                    inp.send(Packet.fromLong(1L, 10L))
                    val o1 = poller.next() ?: error("Missing live output 1")
                    o1.use { liveOutputs.add(it.asLong()) }

                    // Immediate MERGE_PATCH on scale + scheduled effectiveTs=30 on offset
                    val v1 = g.updateNodeOptions("scale", """{"factor": 5}""")
                    check(v1 == 1L) { "Expected scale version 1, got $v1" }
                    val offV1 = g.updateNodeOptions(
                        "offset",
                        """{"offset": 100}""",
                        OptionsUpdateMode.MERGE_PATCH,
                        30L,
                    )
                    check(offV1 == 1L) { "Expected offset version 1, got $offV1" }

                    // ts=20 (< 30): factor=5, offset=10 -> 2*5 + 10 = 20
                    inp.send(Packet.fromLong(2L, 20L))
                    val o2 = poller.next() ?: error("Missing live output 2")
                    o2.use { liveOutputs.add(it.asLong()) }

                    // ts=30 (>= 30): factor=5, offset=100 -> 3*5 + 100 = 115
                    inp.send(Packet.fromLong(3L, 30L))
                    val o3 = poller.next() ?: error("Missing live output 3")
                    o3.use { liveOutputs.add(it.asLong()) }

                    // REPLACE mode on scale: factor=10
                    val v2 = g.updateNodeOptions("scale", """{"factor": 10}""", OptionsUpdateMode.REPLACE)
                    check(v2 == 2L) { "Expected scale version 2, got $v2" }
                    inp.send(Packet.fromLong(4L, 40L))
                    val o4 = poller.next() ?: error("Missing live output 4")
                    o4.use { liveOutputs.add(it.asLong()) }

                    // Synchronous invalid JSON / unknown node must fail and preserve active options
                    var invalidJsonRejected = false
                    try {
                        g.updateNodeOptions("scale", "{not-json")
                    } catch (e: LmFlowException) {
                        invalidJsonRejected = e.status == StatusCode.INVALID_ARG
                    }
                    check(invalidJsonRejected) { "Expected INVALID_ARG on malformed JSON" }

                    var unknownNodeRejected = false
                    try {
                        g.nodeOptions("no_such_node")
                    } catch (e: LmFlowException) {
                        unknownNodeRejected = e.status == StatusCode.NOT_FOUND
                    }
                    check(unknownNodeRejected) { "Expected NOT_FOUND on unknown node" }

                    val afterScale = g.nodeOptions("scale")
                    check(afterScale.version == 2L && afterScale.json.contains("10")) {
                        "Active scale options corrupted after invalid update: $afterScale"
                    }
                    val afterOffset = g.nodeOptions("offset")
                    check(afterOffset.version == 1L && afterOffset.json.contains("100")) {
                        "Active offset options mismatch: $afterOffset"
                    }

                    inp.closeInput()
                }
                check(poller.next() == null)
                g.waitDone()
            }
        }
        check(liveOutputs == listOf(12L, 20L, 115L, 140L)) { "Live outputs mismatch: $liveOutputs" }

        // 5b. Kernel-rejected OnOptionsUpdated zero-downtime atomic rollback
        val rollbackYaml = """
            input_ports: ["x"]
            output_ports: ["y"]
            nodes:
              - name: "offset"
                kernel: "SmokeAddOffset"
                input_ports: ["x"]
                output_ports: ["y"]
                options: { offset: 7 }
        """.trimIndent()
        Graph.fromYaml(rollbackYaml).use { g ->
            g.addPoller("y").use { poller ->
                g.start()
                g.input("x").use { inp ->
                    inp.send(Packet.fromLong(10L, 10L))
                    poller.next()!!.use { check(it.asLong() == 17L) }

                    // SmokeAddOffset rejects offset < 0; rollback preserves offset=7 without dropping frames
                    val pendingVer = g.updateNodeOptions("offset", """{"offset": -5}""")
                    check(pendingVer == 1L)
                    inp.send(Packet.fromLong(10L, 20L))
                    poller.next()!!.use { check(it.asLong() == 17L) { "ts=20 rollback got ${it.asLong()}" } }
                    val rolledBack = g.nodeOptions("offset")
                    check(rolledBack.version == 0L && rolledBack.json.contains("7") && !rolledBack.json.contains("-5")) {
                        "Options did not roll back: $rolledBack"
                    }
                    inp.send(Packet.fromLong(10L, 30L))
                    poller.next()!!.use { check(it.asLong() == 17L) { "ts=30 rollback got ${it.asLong()}" } }
                    inp.closeInput()
                }
                check(poller.next() == null)
                g.waitDone()
            }
        }

        // 6. Unified Plugin Host: verifyPlugin & loadPlugin error handling + real DSO load
        var emptyPluginRejected = false
        try {
            LmFlow.verifyPlugin("")
        } catch (e: LmFlowException) {
            emptyPluginRejected = e.status == StatusCode.INVALID_ARG && (e.message?.contains("empty") == true)
        }
        check(emptyPluginRejected) { "Expected INVALID_ARG for empty plugin path" }

        var missingPluginRejected = false
        try {
            LmFlow.loadPlugin("/nonexistent/liblmflow_missing.so")
        } catch (e: LmFlowException) {
            missingPluginRejected = e.statusCode != 0 && (e.message?.contains("does not exist") == true)
        }
        check(missingPluginRejected) { "Expected error for missing plugin path" }

        val pluginPath = LmFlow.resolvePluginPath(applicationInfo, "smoke_plugin")
        val pluginInfo = LmFlow.verifyPlugin(pluginPath)
        check(pluginInfo.pluginAbi == 3 && pluginInfo.coreAbi == 6) {
            "Unexpected plugin ABI info: $pluginInfo"
        }
        LmFlow.loadPlugin(pluginPath)
        // Idempotent second load by canonical path must succeed cleanly
        LmFlow.loadPlugin(pluginPath)

        val pluginYaml = """
            input_ports: ["x"]
            output_ports: ["y"]
            nodes:
              - name: "plug"
                kernel: "SmokePluginDouble"
                input_ports: ["x"]
                output_ports: ["y"]
                options: { multiplier: 2 }
        """.trimIndent()
        val pluginOutputs = mutableListOf<Long>()
        Graph.fromYaml(pluginYaml).use { g ->
            g.addPoller("y").use { poller ->
                g.start()
                g.input("x").use { inp ->
                    inp.send(Packet.fromLong(21L, 10L))
                    poller.next()!!.use { pluginOutputs.add(it.asLong()) }
                    g.updateNodeOptions("plug", """{"multiplier": 3}""")
                    inp.send(Packet.fromLong(21L, 20L))
                    poller.next()!!.use { pluginOutputs.add(it.asLong()) }
                    inp.closeInput()
                }
                check(poller.next() == null)
                g.waitDone()
            }
        }
        check(pluginOutputs == listOf(42L, 63L)) { "Plugin outputs mismatch: $pluginOutputs" }

        val msg = "LMFLOW_SMOKE_RESULT: PASS abi=6 gpu_tid=$nativeGpuTid polled=$polled observed=$observed live=$liveOutputs plugin=$pluginOutputs reset_ok=true"
        Log.i(TAG, msg)
        return msg
    }
}
