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
}
