import CLmFlow
import Foundation

/// Owned handle to an immutable LMFlow packet.
///
/// Packets are automatically released on deinit. Sending a packet into a
/// GraphInput or Graph.setSidePacket consumes its native handle (zero-copy
/// ownership transfer). Call clone() beforehand if you need to keep a copy.
private final class AdoptedBufferReleaseBox: @unchecked Sendable {
    private let release: @Sendable () -> Void

    init(_ release: @escaping @Sendable () -> Void) {
        self.release = release
    }

    func invoke() {
        release()
    }
}

private func lmflowAdoptedBufferReleaseTrampoline(_ userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    let box = Unmanaged<AdoptedBufferReleaseBox>.fromOpaque(userData).takeRetainedValue()
    box.invoke()
}

public final class Packet: @unchecked Sendable {
    private let lock = NSLock()
    private var raw: LMFlowPacket
    private var owned: Bool

    init(takingOwnership raw: LMFlowPacket) {
        self.raw = raw
        self.owned = raw.type_id != 0 || raw.owner != nil || raw.payload != nil
    }

    deinit {
        close()
    }

    /// Explicitly drops the underlying packet handle. Idempotent.
    public func close() {
        lock.lock()
        defer { lock.unlock() }
        if owned {
            lmflow_packet_drop(&raw)
            raw = LMFlowPacket()
            owned = false
        }
    }

    /// true if this Swift wrapper still owns an active native packet.
    public var isValid: Bool {
        lock.lock()
        defer { lock.unlock() }
        return owned
    }

    /// Transfers ownership of the underlying LMFlowPacket to a consuming C API.
    func takeHandle() throws -> LMFlowPacket {
        lock.lock()
        defer { lock.unlock() }
        guard owned else {
            throw LmFlowError(code: LMFLOW_ERR_STATE, message: "Packet has already been consumed or closed")
        }
        let moved = raw
        raw = LMFlowPacket()
        owned = false
        return moved
    }

    private func withRaw<T>(_ body: (inout LMFlowPacket) throws -> T) throws -> T {
        lock.lock()
        defer { lock.unlock() }
        guard owned else {
            throw LmFlowError(code: LMFLOW_ERR_STATE, message: "Packet has already been consumed or closed")
        }
        return try body(&raw)
    }

    // MARK: - Factories

    public convenience init(int64 value: Int64, timestamp: Int64 = 0) throws {
        let pkt = lmflow_packet_from_i64(value, timestamp)
        guard pkt.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        self.init(takingOwnership: pkt)
    }

    public convenience init(double value: Double, timestamp: Int64 = 0) throws {
        let pkt = lmflow_packet_from_f64(value, timestamp)
        guard pkt.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        self.init(takingOwnership: pkt)
    }

    public convenience init(bool value: Bool, timestamp: Int64 = 0) throws {
        let pkt = lmflow_packet_from_bool(value, timestamp)
        guard pkt.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        self.init(takingOwnership: pkt)
    }

    public convenience init(string value: String, timestamp: Int64 = 0) throws {
        let pkt = value.withCString { lmflow_packet_from_str($0, timestamp) }
        guard pkt.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        self.init(takingOwnership: pkt)
    }

    public convenience init(bytes data: Data, timestamp: Int64 = 0) throws {
        let pkt: LMFlowPacket = data.withUnsafeBytes { rawBuf in
            var dummy: UInt8 = 0
            if let base = rawBuf.baseAddress {
                return lmflow_packet_from_bytes(base, rawBuf.count, timestamp)
            }
            return lmflow_packet_from_bytes(&dummy, 0, timestamp)
        }
        guard pkt.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        self.init(takingOwnership: pkt)
    }

    /// Creates a dense C-contiguous LMFLOW_TYPE_BUFFER packet copying data.
    public convenience init(
        buffer data: Data,
        dtype: LmFlowDType,
        shape: [Int],
        timestamp: Int64 = 0
    ) throws {
        guard !shape.isEmpty, shape.count <= Int(LMFLOW_MAX_DIMS) else {
            throw LmFlowError(
                code: LMFLOW_ERR_INVALID_ARG,
                message: "Buffer shape must have 1..\(LMFLOW_MAX_DIMS) dimensions"
            )
        }
        var elemCount = 1
        var cShape: [Int64] = []
        cShape.reserveCapacity(shape.count)
        for dim in shape {
            guard dim >= 0 else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Negative buffer dimension \(dim)")
            }
            let (prod, overflow) = elemCount.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Buffer element count overflow")
            }
            elemCount = prod
            cShape.append(Int64(dim))
        }
        let elemSize = dtype.byteSize
        guard elemSize > 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Unsupported dtype \(dtype)")
        }
        let (expectedBytes, byteOverflow) = elemCount.multipliedReportingOverflow(by: elemSize)
        guard !byteOverflow, data.count == expectedBytes else {
            throw LmFlowError(
                code: LMFLOW_ERR_INVALID_ARG,
                message: "Buffer byte length \(data.count) does not match shape \(shape) x \(elemSize) bytes"
            )
        }

        var outBuf = LMFlowBuffer()
        let pkt = cShape.withUnsafeBufferPointer { shapePtr in
            lmflow_packet_new_buffer_uninit(
                Int32(shapePtr.count),
                shapePtr.baseAddress,
                dtype.rawValue,
                timestamp,
                &outBuf
            )
        }
        guard pkt.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        if expectedBytes > 0 {
            guard let dst = outBuf.data else {
                var dropPkt = pkt
                lmflow_packet_drop(&dropPkt)
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Allocated buffer has null data pointer")
            }
            data.withUnsafeBytes { src in
                if let base = src.baseAddress {
                    memcpy(dst, base, expectedBytes)
                }
            }
        }
        self.init(takingOwnership: pkt)
    }

    /// Zero-copy adopts an externally owned CPU buffer (for example a locked `CVPixelBuffer` plane).
    ///
    /// When the packet and all its shared clones are dropped, `onRelease` is invoked exactly once
    /// (potentially on an LMFlow worker thread).
    ///
    /// On error, `onRelease` is **not** invoked and ownership remains with the caller, matching
    /// `lmflow_packet_adopt_buffer` C ABI semantics.
    public convenience init(
        adoptingBuffer baseAddress: UnsafeMutableRawPointer,
        dtype: LmFlowDType,
        shape: [Int],
        strides: [Int]? = nil,
        readOnly: Bool = true,
        timestamp: Int64 = 0,
        onRelease: @escaping @Sendable () -> Void
    ) throws {
        guard !shape.isEmpty, shape.count <= Int(LMFLOW_MAX_DIMS) else {
            throw LmFlowError(
                code: LMFLOW_ERR_INVALID_ARG,
                message: "Buffer shape must have 1..\(LMFLOW_MAX_DIMS) dimensions"
            )
        }
        let elemSize = dtype.byteSize
        guard elemSize > 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Unsupported dtype \(dtype)")
        }
        for dim in shape where dim < 0 {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Negative buffer dimension \(dim)")
        }

        let resolvedStrides: [Int]
        if let explicitStrides = strides {
            guard explicitStrides.count == shape.count else {
                throw LmFlowError(
                    code: LMFLOW_ERR_INVALID_ARG,
                    message: "Buffer strides count \(explicitStrides.count) does not match shape rank \(shape.count)"
                )
            }
            resolvedStrides = explicitStrides
        } else {
            var computed = Array(repeating: 0, count: shape.count)
            var currentStride = elemSize
            for axis in stride(from: shape.count - 1, through: 0, by: -1) {
                computed[axis] = currentStride
                let (next, overflow) = currentStride.multipliedReportingOverflow(by: max(shape[axis], 1))
                guard !overflow else {
                    throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Buffer stride overflow")
                }
                currentStride = next
            }
            resolvedStrides = computed
        }

        var buf = LMFlowBuffer()
        buf.data = baseAddress
        buf.ndim = Int32(shape.count)
        buf.dtype = dtype.rawValue
        buf.flags = readOnly ? UInt32(LMFLOW_BUF_FLAG_READONLY) : UInt32(LMFLOW_BUF_FLAG_NONE)
        buf.device = Int32(LMFLOW_DEVICE_CPU)
        withUnsafeMutablePointer(to: &buf.shape) { tuplePtr in
            tuplePtr.withMemoryRebound(to: Int64.self, capacity: Int(LMFLOW_MAX_DIMS)) { ptr in
                for i in 0..<shape.count {
                    ptr[i] = Int64(shape[i])
                }
            }
        }
        withUnsafeMutablePointer(to: &buf.strides) { tuplePtr in
            tuplePtr.withMemoryRebound(to: Int64.self, capacity: Int(LMFLOW_MAX_DIMS)) { ptr in
                for i in 0..<resolvedStrides.count {
                    ptr[i] = Int64(resolvedStrides[i])
                }
            }
        }

        let boxPtr = Unmanaged.passRetained(AdoptedBufferReleaseBox(onRelease)).toOpaque()
        let pkt = lmflow_packet_adopt_buffer(&buf, timestamp, lmflowAdoptedBufferReleaseTrampoline, boxPtr)
        guard pkt.type_id != 0 else {
            Unmanaged<AdoptedBufferReleaseBox>.fromOpaque(boxPtr).release()
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        self.init(takingOwnership: pkt)
    }

    // MARK: - Inspection & Cloning

    public var typeId: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return owned ? raw.type_id : 0
    }

    public var typeName: String {
        LmFlow.typeName(for: typeId)
    }

    public var timestamp: Int64 {
        lock.lock()
        defer { lock.unlock() }
        return owned ? raw.timestamp : Int64.min
    }

    /// Creates a cheap ref-counted clone sharing the same immutable payload.
    public func clone() throws -> Packet {
        let cloned = try withRaw { pkt in
            lmflow_packet_clone(&pkt)
        }
        guard cloned.type_id != 0 else {
            throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG)
        }
        return Packet(takingOwnership: cloned)
    }

    public var debugDescription: String {
        (try? withRaw { pkt -> String in
            guard let ptr = lmflow_packet_debug_string(&pkt) else { return "<packet>" }
            return String(cString: ptr)
        }) ?? "<consumed packet>"
    }

    // MARK: - Typed Getters

    public func int64Value() throws -> Int64 {
        try withRaw { pkt in
            var out: Int64 = 0
            guard lmflow_packet_as_i64(&pkt, &out) else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Packet is not an i64 (type=\(LmFlow.typeName(for: pkt.type_id)))")
            }
            return out
        }
    }

    public func doubleValue() throws -> Double {
        try withRaw { pkt in
            var out: Double = 0
            guard lmflow_packet_as_f64(&pkt, &out) else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Packet is not an f64 (type=\(LmFlow.typeName(for: pkt.type_id)))")
            }
            return out
        }
    }

    public func boolValue() throws -> Bool {
        try withRaw { pkt in
            var out = false
            guard lmflow_packet_as_bool(&pkt, &out) else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Packet is not a bool (type=\(LmFlow.typeName(for: pkt.type_id)))")
            }
            return out
        }
    }

    public func stringValue() throws -> String {
        try withRaw { pkt in
            var ptr: UnsafePointer<CChar>?
            guard lmflow_packet_as_str(&pkt, &ptr), let ptr else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Packet is not a string (type=\(LmFlow.typeName(for: pkt.type_id)))")
            }
            return String(cString: ptr)
        }
    }

    public func bytesValue() throws -> Data {
        try withRaw { pkt in
            var ptr: UnsafeRawPointer?
            var len: Int = 0
            guard lmflow_packet_as_bytes(&pkt, &ptr, &len) else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Packet is not bytes (type=\(LmFlow.typeName(for: pkt.type_id)))")
            }
            guard len > 0, let ptr else { return Data() }
            return Data(bytes: ptr, count: len)
        }
    }

    public func bufferValue() throws -> LmFlowBufferData {
        try withRaw { pkt in
            var buf = LMFlowBuffer()
            guard lmflow_packet_as_buffer(&pkt, &buf) else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Packet is not a buffer (type=\(LmFlow.typeName(for: pkt.type_id)))")
            }
            guard let dtype = LmFlowDType(rawValue: buf.dtype) else {
                throw LmFlowError(code: LMFLOW_ERR_UNSUPPORTED, message: "Unknown buffer dtype \(buf.dtype)")
            }
            let ndim = Int(buf.ndim)
            guard ndim >= 1, ndim <= Int(LMFLOW_MAX_DIMS) else {
                throw LmFlowError(code: LMFLOW_ERR_INVALID_ARG, message: "Invalid buffer ndim \(ndim)")
            }
            let shape: [Int] = withUnsafePointer(to: &buf.shape) { tuplePtr in
                tuplePtr.withMemoryRebound(to: Int64.self, capacity: Int(LMFLOW_MAX_DIMS)) { ptr in
                    (0..<ndim).map { Int(ptr[$0]) }
                }
            }
            let strides: [Int] = withUnsafePointer(to: &buf.strides) { tuplePtr in
                tuplePtr.withMemoryRebound(to: Int64.self, capacity: Int(LMFLOW_MAX_DIMS)) { ptr in
                    (0..<ndim).map { Int(ptr[$0]) }
                }
            }
            let elemSize = dtype.byteSize
            var totalElems = 1
            for d in shape { totalElems *= d }
            let byteCount = totalElems * elemSize

            var expectedStride = elemSize
            var isContiguous = true
            for axis in stride(from: ndim - 1, through: 0, by: -1) {
                if shape[axis] > 1 && strides[axis] != expectedStride {
                    isContiguous = false
                    break
                }
                expectedStride *= max(shape[axis], 1)
            }

            let outData: Data
            if byteCount == 0 || buf.data == nil {
                outData = Data()
            } else if isContiguous {
                outData = Data(bytes: buf.data!, count: byteCount)
            } else {
                var packed = Data(count: byteCount)
                packed.withUnsafeMutableBytes { dstRaw in
                    let srcBase = UnsafeRawPointer(buf.data!).assumingMemoryBound(to: UInt8.self)
                    let dstBase = dstRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    var coords = Array(repeating: 0, count: ndim)
                    for idx in 0..<totalElems {
                        var srcOffset = 0
                        for axis in 0..<ndim {
                            srcOffset += coords[axis] * strides[axis]
                        }
                        memcpy(dstBase + idx * elemSize, srcBase + srcOffset, elemSize)
                        for axis in stride(from: ndim - 1, through: 0, by: -1) {
                            coords[axis] += 1
                            if coords[axis] < shape[axis] { break }
                            coords[axis] = 0
                        }
                    }
                }
                outData = packed
            }

            return LmFlowBufferData(data: outData, dtype: dtype, shape: shape, strides: strides)
        }
    }

    // MARK: - Metadata

    public func setMetadata(_ key: String, string value: String) throws {
        try withRaw { pkt in
            let rc = key.withCString { k in
                value.withCString { v in lmflow_packet_set_metadata_str(&pkt, k, v) }
            }
            try LmFlowError.check(rc)
        }
    }

    public func setMetadata(_ key: String, int64 value: Int64) throws {
        try withRaw { pkt in
            let rc = key.withCString { lmflow_packet_set_metadata_i64(&pkt, $0, value) }
            try LmFlowError.check(rc)
        }
    }

    public func setMetadata(_ key: String, double value: Double) throws {
        try withRaw { pkt in
            let rc = key.withCString { lmflow_packet_set_metadata_f64(&pkt, $0, value) }
            try LmFlowError.check(rc)
        }
    }

    public func setMetadata(_ key: String, bool value: Bool) throws {
        try withRaw { pkt in
            let rc = key.withCString { lmflow_packet_set_metadata_bool(&pkt, $0, value) }
            try LmFlowError.check(rc)
        }
    }

    public func metadataString(forKey key: String) -> String? {
        try? withRaw { pkt in
            var ptr: UnsafePointer<CChar>?
            let found = key.withCString { lmflow_packet_metadata_str(&pkt, $0, &ptr) }
            guard found, let ptr else { return nil }
            return String(cString: ptr)
        }
    }

    public func metadataInt64(forKey key: String) -> Int64? {
        try? withRaw { pkt in
            var out: Int64 = 0
            let found = key.withCString { lmflow_packet_metadata_i64(&pkt, $0, &out) }
            return found ? out : nil
        }
    }

    public func metadataDouble(forKey key: String) -> Double? {
        try? withRaw { pkt in
            var out: Double = 0
            let found = key.withCString { lmflow_packet_metadata_f64(&pkt, $0, &out) }
            return found ? out : nil
        }
    }

    public func metadataBool(forKey key: String) -> Bool? {
        try? withRaw { pkt in
            var out = false
            let found = key.withCString { lmflow_packet_metadata_bool(&pkt, $0, &out) }
            return found ? out : nil
        }
    }
}
