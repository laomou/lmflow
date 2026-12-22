import CLmFlow
import Foundation

/// Top-level LMFlow runtime utilities and ABI constants.
public enum LmFlow {
    /// Core C ABI version compiled into CLmFlow (currently 6).
    public static var abiVersion: UInt32 {
        lmflow_abi_version()
    }

    /// Kernel VTable ABI version compiled into CLmFlow.
    public static var kernelAbiVersion: UInt32 {
        lmflow_kernel_abi_version()
    }

    /// Stable FNV-1a type identifier for a custom C++ packet type name
    /// (for example "lmflow.gpu.Buffer"). Returns 0 on invalid input.
    public static func typeId(forName stableName: String) -> UInt64 {
        stableName.withCString { lmflow_type_id($0) }
    }

    /// Human-readable name registered for typeId, or "type#<id>".
    public static func typeName(for typeId: UInt64) -> String {
        guard let ptr = lmflow_type_name(typeId) else {
            return "type#\(typeId)"
        }
        return String(cString: ptr)
    }

    /// Byte size of a built-in LmFlowDType.
    public static func dtypeSize(_ dtype: LmFlowDType) -> Int {
        Int(lmflow_dtype_size(dtype.rawValue))
    }

    /// Returns true if a kernel with name is registered in this process.
    public static func isKernelRegistered(_ name: String) -> Bool {
        guard !name.isEmpty, !name.contains("\0") else { return false }
        if let runner = name.withCString({ lmflow_kernel_runner_new($0, 0, 0) }) {
            lmflow_kernel_runner_free(runner)
            return true
        }
        return !lastError.hasPrefix("not found: kernel `\(name)` not registered")
    }

    /// Thread-local diagnostic message for the last failed C API call.
    public static var lastError: String {
        guard let ptr = lmflow_last_error() else { return "" }
        return String(cString: ptr)
    }
}

/// C ABI status codes (LMFLOW_OK and LMFLOW_ERR_*).
public enum LmFlowStatus: Int32, Sendable, Equatable, Hashable {
    case ok = 0
    case invalidArg = 1
    case notFound = 2
    case kernel = 3
    case panic = 4
    case wouldBlock = 5
    case timeout = 6
    case cancelled = 7
    case closed = 8
    case abi = 9
    case unsupported = 10
    case state = 11
    case unknown = -1

    public init(cStatus: Int32) {
        self = LmFlowStatus(rawValue: cStatus) ?? .unknown
    }
}

/// Error thrown by LMFlow Swift wrappers when a C API call returns a non-zero status.
public struct LmFlowError: Error, LocalizedError, Equatable, Sendable {
    public let status: LmFlowStatus
    public let rawCode: Int32
    public let message: String

    public init(code: Int32, message: String? = nil) {
        self.status = LmFlowStatus(cStatus: code)
        self.rawCode = code
        let detail = (message?.isEmpty == false) ? message! : LmFlow.lastError
        self.message = detail.isEmpty ? "LMFlow error \(code) (\(self.status))" : detail
    }

    public var errorDescription: String? { message }

    @inline(__always)
    static func check(_ code: Int32, graphError: String? = nil) throws {
        if code != LMFLOW_OK {
            throw LmFlowError(code: code, message: graphError)
        }
    }
}

/// Built-in multi-dimensional buffer element types (LMFLOW_DTYPE_*).
public enum LmFlowDType: Int32, Sendable, Equatable, Hashable {
    case u8 = 0
    case i8 = 1
    case u16 = 2
    case i16 = 3
    case i32 = 4
    case i64 = 5
    case f16 = 6
    case f32 = 7
    case f64 = 8

    public var byteSize: Int {
        Int(lmflow_dtype_size(rawValue))
    }
}

/// Lifecycle state of an LMFlow Graph.
public enum LmFlowGraphState: Int32, Sendable, Equatable, Hashable {
    case created = 0
    case initialized = 1
    case running = 2
    case draining = 3
    case terminated = 4

    init(cState: LMFlowGraphState) {
        switch cState {
        case LMFLOW_STATE_CREATED: self = .created
        case LMFLOW_STATE_INITIALIZED: self = .initialized
        case LMFLOW_STATE_RUNNING: self = .running
        case LMFLOW_STATE_DRAINING: self = .draining
        case LMFLOW_STATE_TERMINATED: self = .terminated
        default: self = .terminated
        }
    }
}

/// Overflow policy for bounded GraphPoller queues (LMFLOW_POLLER_*).
public enum LmFlowPollerOverflow: Int32, Sendable, Equatable, Hashable {
    case block = 0
    case dropOldest = 1
    case dropNewest = 2
    case latest = 3
}

/// Detail level for Graphviz DOT export (LMFlowDotView).
public enum LmFlowDotView: Int32, Sendable, Equatable, Hashable {
    case topology = 0
    case compact = 1
    case diagnostics = 2

    var cValue: LMFlowDotView {
        switch self {
        case .topology: return LMFLOW_DOT_TOPOLOGY
        case .compact: return LMFLOW_DOT_COMPACT
        case .diagnostics: return LMFLOW_DOT_DIAGNOSTICS
        }
    }
}

/// Per-node runtime statistics snapshot from Graph.nodeStats().
public struct LmFlowNodeStats: Sendable, Equatable {
    public let nodeName: String
    public let kernelName: String
    public let running: Bool
    public let runningForUs: Int64
    public let processed: UInt64
    public let errors: UInt64
    public let totalProcessUs: Int64
    public let maxProcessUs: Int64
    public let packetsIn: UInt64
    public let packetsOut: UInt64
    public let peakQueueDepth: Int
    public let queued: Int
}

/// Copy of a contiguous N-dimensional buffer extracted from a Packet.
public struct LmFlowBufferData: Sendable, Equatable {
    public let data: Data
    public let dtype: LmFlowDType
    public let shape: [Int]
    public let strides: [Int]
}
