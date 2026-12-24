import Foundation
import XCTest
@testable import LmFlow

private final class LockedValues<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [T] = []

    func append(_ value: T) {
        lock.lock()
        storage.append(value)
        lock.unlock()
    }

    func snapshot() -> [T] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

final class LmFlowTests: XCTestCase {
    func testAbiAndBuiltinKernels() {
        XCTAssertEqual(LmFlow.abiVersion, 6)
        XCTAssertGreaterThan(LmFlow.kernelAbiVersion, 0)
        XCTAssertTrue(LmFlow.isKernelRegistered("PassThroughKernel"))
        XCTAssertTrue(LmFlow.isKernelRegistered("ScaleKernel"))
        XCTAssertTrue(LmFlow.isKernelRegistered("GpuBufferFromHost"))
        XCTAssertTrue(LmFlow.isKernelRegistered("GpuBufferToHost"))
        XCTAssertFalse(LmFlow.isKernelRegistered("__NoSuchKernel__"))
        XCTAssertFalse(LmFlow.isKernelRegistered(""))

        let gpuTypeId = LmFlow.typeId(forName: "lmflow.gpu.Buffer")
        XCTAssertNotEqual(gpuTypeId, 0)
        XCTAssertEqual(LmFlow.typeName(for: gpuTypeId), "lmflow.gpu.Buffer")
    }

    func testPacketRoundTripsAndMetadata() throws {
        let i64Pkt = try Packet(int64: -42_000, timestamp: 100)
        XCTAssertEqual(try i64Pkt.int64Value(), -42_000)
        XCTAssertEqual(i64Pkt.timestamp, 100)

        let f64Pkt = try Packet(double: 3.14159, timestamp: 101)
        XCTAssertEqual(try f64Pkt.doubleValue(), 3.14159, accuracy: 1e-9)

        let boolPkt = try Packet(bool: true, timestamp: 102)
        XCTAssertEqual(try boolPkt.boolValue(), true)

        let unicode = "LMFlow 🚀 跨平台移动端 SDK"
        let strPkt = try Packet(string: unicode, timestamp: 103)
        try strPkt.setMetadata("lang", string: "swift-🚀")
        try strPkt.setMetadata("seq", int64: 7)
        try strPkt.setMetadata("score", double: 0.95)
        try strPkt.setMetadata("ok", bool: true)
        XCTAssertEqual(try strPkt.stringValue(), unicode)
        XCTAssertEqual(strPkt.metadataString(forKey: "lang"), "swift-🚀")
        XCTAssertEqual(strPkt.metadataInt64(forKey: "seq"), 7)
        XCTAssertEqual(strPkt.metadataDouble(forKey: "score") ?? 0, 0.95, accuracy: 1e-9)
        XCTAssertEqual(strPkt.metadataBool(forKey: "ok"), true)

        let cloned = try strPkt.clone()
        strPkt.close()
        XCTAssertFalse(strPkt.isValid)
        XCTAssertEqual(try cloned.stringValue(), unicode)

        let rawBytes = Data([0x00, 0x7F, 0x80, 0xFF])
        let bytesPkt = try Packet(bytes: rawBytes, timestamp: 104)
        XCTAssertEqual(try bytesPkt.bytesValue(), rawBytes)

        let floats: [Float] = [1.0, 2.5, -3.25, 4.0, 5.5, 6.0]
        let floatData = floats.withUnsafeBufferPointer { Data(buffer: $0) }
        let bufPkt = try Packet(buffer: floatData, dtype: .f32, shape: [2, 3], timestamp: 105)
        let extracted = try bufPkt.bufferValue()
        XCTAssertEqual(extracted.dtype, .f32)
        XCTAssertEqual(extracted.shape, [2, 3])
        XCTAssertEqual(extracted.data, floatData)
    }

    func testAdoptBufferZeroCopyReleaseSemanticsAndStridedRead() throws {
        // 2x3 U8 buffer embedded inside a padded 2x4 row-strided allocation (stride=[4, 1]).
        let rawStorage = UnsafeMutablePointer<UInt8>.allocate(capacity: 8)
        rawStorage[0] = 10; rawStorage[1] = 20; rawStorage[2] = 30; rawStorage[3] = 0xAA
        rawStorage[4] = 40; rawStorage[5] = 50; rawStorage[6] = 60; rawStorage[7] = 0xBB

        let releaseCount = LockedValues<Int>()
        let adopted = try Packet(
            adoptingBuffer: UnsafeMutableRawPointer(rawStorage),
            dtype: .u8,
            shape: [2, 3],
            strides: [4, 1],
            readOnly: true,
            timestamp: 200
        ) {
            rawStorage.deallocate()
            releaseCount.append(1)
        }

        // Clones share the adopted memory; release fires exactly once after the LAST clone closes.
        let clone = try adopted.clone()
        adopted.close()
        XCTAssertTrue(releaseCount.snapshot().isEmpty)

        let extracted = try clone.bufferValue()
        XCTAssertEqual(extracted.dtype, .u8)
        XCTAssertEqual(extracted.shape, [2, 3])
        XCTAssertEqual(extracted.strides, [4, 1])
        XCTAssertEqual(Array(extracted.data), [10, 20, 30, 40, 50, 60])

        clone.close()
        XCTAssertEqual(releaseCount.snapshot().count, 1)

        // Failed adoption must NOT invoke onRelease (caller retains ownership).
        let failCount = LockedValues<Int>()
        let dummy = UnsafeMutablePointer<UInt8>.allocate(capacity: 4)
        defer { dummy.deallocate() }
        XCTAssertThrowsError(
            try Packet(
                adoptingBuffer: UnsafeMutableRawPointer(dummy),
                dtype: .u8,
                shape: [],
                timestamp: 201
            ) {
                failCount.append(1)
            }
        )
        XCTAssertTrue(failCount.snapshot().isEmpty)
    }

    func testGraphPollerObserverResetAndDiagnostics() throws {
        let yaml = """
        stats: "full"
        trace_capacity: 256
        input_ports: ["x"]
        output_ports: ["y"]
        nodes:
          - name: "scale"
            kernel: "ScaleKernel"
            input_ports: ["x"]
            output_ports: ["y"]
            options: { factor: 3 }
        """

        let graph = try Graph(yaml: yaml)
        defer { graph.close() }

        let poller = try graph.addPoller("y")
        defer { poller.close() }

        let observed = LockedValues<Int64>()
        try graph.observe("y") { pkt in
            if let v = try? pkt.int64Value() {
                observed.append(v)
            }
        }

        try graph.start()
        let input = try graph.input("x")
        for i in 1...4 {
            try input.send(try Packet(int64: Int64(i), timestamp: Int64(i * 10)))
        }
        input.closeInput()
        input.close()

        var polled: [Int64] = []
        while let pkt = try poller.next() {
            polled.append(try pkt.int64Value())
        }
        try graph.waitDone()

        XCTAssertEqual(polled, [3, 6, 9, 12])
        XCTAssertEqual(observed.snapshot(), [3, 6, 9, 12])

        let dot = try graph.toDot(view: .diagnostics)
        XCTAssertTrue(dot.contains("scale"))
        let trace = try graph.toChromeTrace()
        XCTAssertTrue(trace.contains("traceEvents"))

        let stats = try graph.nodeStats()
        XCTAssertEqual(stats.count, 1)
        XCTAssertEqual(stats[0].nodeName, "scale")
        XCTAssertEqual(stats[0].processed, 4)

        // Warm Graph::reset() reuse.
        try graph.reset()
        let poller2 = try graph.addPoller("y")
        defer { poller2.close() }
        try graph.start()
        let input2 = try graph.input("x")
        try input2.send(try Packet(int64: 10, timestamp: 100))
        input2.closeInput()
        input2.close()
        let out2 = try poller2.next()
        XCTAssertEqual(try out2?.int64Value(), 30)
        XCTAssertNil(try poller2.next())
        try graph.waitDone()
    }

    func testInvalidYamlThrowsTypedError() {
        XCTAssertThrowsError(try Graph(yaml: "nodes: [ { name: a, kernel: NoSuchKernel } ]")) { err in
            guard let lmErr = err as? LmFlowError else {
                XCTFail("Expected LmFlowError, got \(err)")
                return
            }
            XCTAssertNotEqual(lmErr.status, .ok)
            XCTAssertFalse(lmErr.message.isEmpty)
        }
    }

    func testLiveNodeOptionsScheduledUpdatesAndRollback() throws {
        let yaml = """
        input_ports: ["x"]
        output_ports: ["y"]
        nodes:
          - name: "scale"
            kernel: "ScaleKernel"
            input_ports: ["x"]
            output_ports: ["y"]
            options: { factor: 2 }
        """

        let graph = try Graph(yaml: yaml)
        defer { graph.close() }

        let initial = try graph.nodeOptions("scale")
        XCTAssertEqual(initial.version, 0)
        XCTAssertTrue(initial.json.contains("2"))
        XCTAssertEqual(try graph.nodeOptionsJSON("scale"), initial.json)

        let poller = try graph.addPoller("y")
        defer { poller.close() }
        try graph.start()

        let input = try graph.input("x")
        defer { input.close() }

        // ts=10 -> factor=2 => 10
        try input.send(try Packet(int64: 5, timestamp: 10))
        XCTAssertEqual(try poller.next()?.int64Value(), 10)

        // Immediate MERGE_PATCH: factor=4
        let v1 = try graph.updateNodeOptions("scale", optionsJSON: #"{"factor": 4}"#)
        XCTAssertEqual(v1, 1)
        try input.send(try Packet(int64: 5, timestamp: 20))
        XCTAssertEqual(try poller.next()?.int64Value(), 20)
        let snap1 = try graph.nodeOptions("scale")
        XCTAssertEqual(snap1.version, 1)
        XCTAssertTrue(snap1.json.contains("4"))

        // Scheduled REPLACE at effectiveTimestamp=40: factor=10
        let v2 = try graph.updateNodeOptions(
            "scale",
            optionsJSON: #"{"factor": 10}"#,
            mode: .replace,
            effectiveTimestamp: 40
        )
        XCTAssertEqual(v2, 2)

        // ts=30 (< 40) still uses factor=4
        try input.send(try Packet(int64: 5, timestamp: 30))
        XCTAssertEqual(try poller.next()?.int64Value(), 20)

        // ts=40 (>= 40) switches deterministically to factor=10
        try input.send(try Packet(int64: 5, timestamp: 40))
        XCTAssertEqual(try poller.next()?.int64Value(), 50)
        let snap2 = try graph.nodeOptions("scale")
        XCTAssertEqual(snap2.version, 2)
        XCTAssertTrue(snap2.json.contains("10"))

        // Malformed JSON, non-object JSON, unknown node, and backward effectiveTimestamp
        // must fail synchronously with typed errors while leaving active options untouched.
        XCTAssertThrowsError(try graph.updateNodeOptions("scale", optionsJSON: "{bad-json")) { err in
            let lmErr = err as? LmFlowError
            XCTAssertEqual(lmErr?.status, .invalidArg)
            XCTAssertFalse(lmErr?.message.isEmpty ?? true)
        }
        XCTAssertThrowsError(try graph.updateNodeOptions("scale", optionsJSON: "[1, 2]")) { err in
            XCTAssertEqual((err as? LmFlowError)?.status, .invalidArg)
        }
        XCTAssertThrowsError(try graph.updateNodeOptions("missing", optionsJSON: "{}")) { err in
            XCTAssertEqual((err as? LmFlowError)?.status, .notFound)
        }
        XCTAssertThrowsError(try graph.nodeOptions("missing")) { err in
            XCTAssertEqual((err as? LmFlowError)?.status, .notFound)
        }
        XCTAssertThrowsError(
            try graph.updateNodeOptions("scale", optionsJSON: #"{"factor": 99}"#, effectiveTimestamp: 10)
        ) { err in
            XCTAssertEqual((err as? LmFlowError)?.status, .state)
        }
        XCTAssertEqual(try graph.nodeOptions("scale"), snap2)

        input.closeInput()
        XCTAssertNil(try poller.next())
        try graph.waitDone()

        // Kernel OnOptionsUpdated rejection zero-downtime rollback via built-in ClampKernel (min > max)
        let clampYaml = """
        input_ports: ["x"]
        output_ports: ["y"]
        nodes:
          - name: "clamp"
            kernel: "ClampKernel"
            input_ports: ["x"]
            output_ports: ["y"]
            options: { min: 0.0, max: 10.0 }
        """
        let clampGraph = try Graph(yaml: clampYaml)
        defer { clampGraph.close() }
        let clampPoller = try clampGraph.addPoller("y")
        defer { clampPoller.close() }
        try clampGraph.start()
        let clampIn = try clampGraph.input("x")
        defer { clampIn.close() }

        let sample: [Float] = [-5.0, 25.0]
        let sampleData = sample.withUnsafeBufferPointer { Data(buffer: $0) }
        try clampIn.send(try Packet(buffer: sampleData, dtype: .f32, shape: [2], timestamp: 10))
        let out1 = try XCTUnwrap(try clampPoller.next()).bufferValue()
        let vals1 = out1.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(vals1, [0.0, 10.0])

        // Invalid clamp bounds (min > max) fail inside OnOptionsUpdated and roll back atomically
        // without dropping frames or advancing active options version.
        let rejectedTargetVer = try clampGraph.updateNodeOptions("clamp", optionsJSON: #"{"min": 50.0, "max": 10.0}"#)
        XCTAssertEqual(rejectedTargetVer, 1)
        try clampIn.send(try Packet(buffer: sampleData, dtype: .f32, shape: [2], timestamp: 20))
        let out2 = try XCTUnwrap(try clampPoller.next()).bufferValue()
        let vals2 = out2.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(vals2, [0.0, 10.0])

        let rolledBack = try clampGraph.nodeOptions("clamp")
        XCTAssertEqual(rolledBack.version, 0)
        XCTAssertFalse(rolledBack.json.contains("50"))

        try clampIn.send(try Packet(buffer: sampleData, dtype: .f32, shape: [2], timestamp: 30))
        let out3 = try XCTUnwrap(try clampPoller.next()).bufferValue()
        let vals3 = out3.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(vals3, [0.0, 10.0])

        clampIn.closeInput()
        XCTAssertNil(try clampPoller.next())
        try clampGraph.waitDone()
    }

    func testPluginVerifyAndLoadErrors() throws {
        XCTAssertThrowsError(try LmFlow.verifyPlugin(at: "")) { err in
            let lmErr = err as? LmFlowError
            XCTAssertEqual(lmErr?.status, .invalidArg)
            XCTAssertTrue(lmErr?.message.contains("empty") == true)
        }
        XCTAssertThrowsError(try LmFlow.loadPlugin(at: "")) { err in
            let lmErr = err as? LmFlowError
            XCTAssertEqual(lmErr?.status, .invalidArg)
            XCTAssertTrue(lmErr?.message.contains("empty") == true)
        }

        let missingPath = "/nonexistent/path/liblmflow_missing_plugin.dylib"
        XCTAssertThrowsError(try LmFlow.verifyPlugin(at: missingPath)) { err in
            let lmErr = err as? LmFlowError
            XCTAssertNotEqual(lmErr?.status, .ok)
            XCTAssertTrue(lmErr?.message.contains("does not exist") == true)
        }
        XCTAssertThrowsError(try LmFlow.loadPlugin(at: URL(fileURLWithPath: missingPath))) { err in
            let lmErr = err as? LmFlowError
            XCTAssertNotEqual(lmErr?.status, .ok)
            XCTAssertTrue(lmErr?.message.contains("does not exist") == true)
        }

        let tempDir = FileManager.default.temporaryDirectory
        XCTAssertThrowsError(try LmFlow.verifyPlugin(at: tempDir)) { err in
            let lmErr = err as? LmFlowError
            XCTAssertEqual(lmErr?.status, .invalidArg)
            XCTAssertTrue(lmErr?.message.contains("not a regular file") == true)
        }

        let bogusFile = tempDir.appendingPathComponent("lmflow_not_a_plugin_\(UUID().uuidString).dylib")
        try Data("not-a-mach-o".utf8).write(to: bogusFile)
        defer { try? FileManager.default.removeItem(at: bogusFile) }
        XCTAssertThrowsError(try LmFlow.verifyPlugin(at: bogusFile)) { err in
            let lmErr = err as? LmFlowError
            XCTAssertNotEqual(lmErr?.status, .ok)
            XCTAssertFalse(lmErr?.message.isEmpty ?? true)
        }
    }
}
