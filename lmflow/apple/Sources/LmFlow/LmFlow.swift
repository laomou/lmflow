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

    /// Dynamically loads and registers an out-of-tree Plugin ABI v3 kernel library at `path`.
    ///
    /// Registration is atomic and idempotent by canonical path; on failure the kernel and type
    /// registries remain unchanged and `LmFlowError` carries the native diagnostic.
    public static func loadPlugin(at path: String) throws {
        let rc = path.withCString { lmflow_load_plugin($0) }
        try LmFlowError.check(rc)
    }

    /// Dynamically loads and registers an out-of-tree Plugin ABI v3 kernel library at `url`.
    public static func loadPlugin(at url: URL) throws {
        try loadPlugin(at: url.path)
    }

    /// Verifies dynamic-link readiness and Plugin ABI v3 / Core ABI v6 compatibility for a
    /// plugin library at `path` without invoking registration.
    public static func verifyPlugin(at path: String) throws -> LmFlowPluginInfo {
        var pluginAbi: UInt32 = 0
        var coreAbi: UInt32 = 0
        let rc = path.withCString { lmflow_verify_plugin($0, &pluginAbi, &coreAbi) }
        try LmFlowError.check(rc)
        return LmFlowPluginInfo(pluginAbiVersion: pluginAbi, coreAbiVersion: coreAbi)
    }

    /// Verifies dynamic-link readiness and ABI compatibility for a plugin library at `url`.
    public static func verifyPlugin(at url: URL) throws -> LmFlowPluginInfo {
        try verifyPlugin(at: url.path)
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

/// Mode for live node options updates (LMFLOW_OPTIONS_*).
public enum LmFlowOptionsUpdateMode: UInt32, Sendable, Equatable, Hashable {
    /// RFC 7396 JSON Merge Patch (recursive object merge; null deletes keys).
    case mergePatch = 0
    /// Replace the entire node options object with the supplied JSON object.
    case replace = 1
}

/// Snapshot of a node's currently active options JSON and monotonic revision.
public struct LmFlowNodeOptions: Sendable, Equatable {
    public let json: String
    public let version: UInt64
}

/// ABI compatibility metadata returned by `LmFlow.verifyPlugin(at:)`.
public struct LmFlowPluginInfo: Sendable, Equatable {
    public let pluginAbiVersion: UInt32
    public let coreAbiVersion: UInt32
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
