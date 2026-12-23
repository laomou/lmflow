import CLmFlow
import Foundation

private final class ObserverBox {
    let handler: @Sendable (Packet) -> Void
    init(_ handler: @escaping @Sendable (Packet) -> Void) {
        self.handler = handler
    }
}

/// Owned handle to a compiled LMFlow execution graph.
public final class Graph: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?
    private var observerBoxes: [Unmanaged<ObserverBox>] = []

    /// Builds and validates a graph from an inline YAML configuration string.
    public init(yaml: String) throws {
        guard let g = lmflow_graph_new() else {
            throw LmFlowError(code: LMFLOW_ERR_KERNEL)
        }
        let rc = yaml.withCString { lmflow_graph_init_from_yaml(g, $0) }
        if rc != LMFLOW_OK {
            let msg = Self.extractGraphError(g)
            lmflow_graph_free(g)
            throw LmFlowError(code: rc, message: msg)
        }
        self.handle = g
    }

    /// Builds and validates a graph from a YAML file URL.
    public init(yamlFile url: URL) throws {
        guard let g = lmflow_graph_new() else {
            throw LmFlowError(code: LMFLOW_ERR_KERNEL)
        }
        let rc = url.path.withCString { lmflow_graph_init_from_yaml_file(g, $0) }
        if rc != LMFLOW_OK {
            let msg = Self.extractGraphError(g)
            lmflow_graph_free(g)
            throw LmFlowError(code: rc, message: msg)
        }
        self.handle = g
    }

    deinit {
        close()
    }

    /// Stops and frees the underlying native graph and all registered observer boxes. Idempotent.
    public func close() {
        let g: OpaquePointer?
        let boxes: [Unmanaged<ObserverBox>]
        lock.lock()
        g = handle
        handle = nil
        boxes = observerBoxes
        observerBoxes.removeAll()
        lock.unlock()

        if let g {
            // lmflow_graph_free stops and joins all observer callbacks before returning.
            lmflow_graph_free(g)
        }
        for box in boxes {
            box.release()
        }
    }

    private func requireHandle() throws -> OpaquePointer {
        lock.lock()
        defer { lock.unlock() }
        guard let g = handle else {
            throw LmFlowError(code: LMFLOW_ERR_STATE, message: "Graph has been closed")
        }
        return g
    }

    private static func extractGraphError(_ g: OpaquePointer) -> String? {
        if let ptr = lmflow_graph_last_error(g) {
            let s = String(cString: ptr)
            if !s.isEmpty { return s }
        }
        return nil
    }

    // MARK: - Setup (Inputs, Outputs, Side Packets)

    /// Opens a fast-path input handle for port.
    public func input(_ port: String) throws -> GraphInput {
        let g = try requireHandle()
        guard let inp = port.withCString({ lmflow_graph_input(g, $0) }) else {
            throw LmFlowError(code: LMFLOW_ERR_NOT_FOUND, message: Self.extractGraphError(g))
        }
        return GraphInput(handle: inp)
    }

    /// Attaches a pull-based output poller to port.
    public func addPoller(
        _ port: String,
        capacity: Int = 0,
        overflow: LmFlowPollerOverflow = .block
    ) throws -> GraphPoller {
        let g = try requireHandle()
        let poller: OpaquePointer? = port.withCString { cPort in
            if capacity > 0 {
                return lmflow_graph_add_poller_bounded(g, cPort, capacity, overflow.rawValue)
            }
            return lmflow_graph_add_poller(g, cPort)
        }
        guard let poller else {
            throw LmFlowError(code: LMFLOW_ERR_NOT_FOUND, message: Self.extractGraphError(g))
        }
        return GraphPoller(handle: poller)
    }

    /// Attaches a push-based callback observer to port.
    ///
    /// Each delivered Packet is an independent ref-counted clone owned by the callback.
    public func observe(_ port: String, handler: @escaping @Sendable (Packet) -> Void) throws {
        let g = try requireHandle()
        let retained = Unmanaged.passRetained(ObserverBox(handler))
        let cb: @convention(c) (UnsafeMutableRawPointer?, LMFlowPacket) -> Void = { user, borrowed in
            guard let user else { return }
            let box = Unmanaged<ObserverBox>.fromOpaque(user).takeUnretainedValue()
            var mutableCopy = borrowed
            let cloned = lmflow_packet_clone(&mutableCopy)
            if cloned.type_id != 0 {
                box.handler(Packet(takingOwnership: cloned))
            }
        }
        let rc = port.withCString { lmflow_graph_observe(g, $0, cb, retained.toOpaque()) }
        if rc != LMFLOW_OK {
            retained.release()
            throw LmFlowError(code: rc, message: Self.extractGraphError(g))
        }
        lock.lock()
        if handle != nil {
            observerBoxes.append(retained)
            lock.unlock()
        } else {
            lock.unlock()
            retained.release()
        }
    }

    /// Supplies a side packet before start(). Consumes packet ownership.
    public func setSidePacket(_ name: String, packet: Packet) throws {
        let g = try requireHandle()
        let raw = try packet.takeHandle()
        let rc = name.withCString { lmflow_graph_set_side_packet(g, $0, raw) }
        try LmFlowError.check(rc, graphError: Self.extractGraphError(g))
    }

    // MARK: - Lifecycle

    public func start() throws {
        let g = try requireHandle()
        try LmFlowError.check(lmflow_graph_start(g), graphError: Self.extractGraphError(g))
    }

    /// Resets the graph for a fresh warm run while preserving kernel state (weights/caches).
    public func reset() throws {
        let g = try requireHandle()
        try LmFlowError.check(lmflow_graph_reset(g), graphError: Self.extractGraphError(g))
    }

    // MARK: - Runtime Control Plane (Live Options)

    /// Applies a live options update to `node` (or `"<block>/<stage>"` for an inline block stage)
    /// without tearing down or pausing the graph.
    ///
    /// - Parameters:
    ///   - node: Target node name (or `"<block>/<stage>"`).
    ///   - optionsJSON: JSON object string containing the merge patch or replacement options.
    ///   - mode: `.mergePatch` (RFC 7396 merge patch, default) or `.replace`.
    ///   - effectiveTimestamp: Optional deterministic activation boundary (`nil` applies immediately
    ///     to the next scheduled invocation; non-nil activates on invocations with
    ///     `input_timestamp >= effectiveTimestamp`).
    /// - Returns: Assigned monotonic options version for this update.
    @discardableResult
    public func updateNodeOptions(
        _ node: String,
        optionsJSON: String,
        mode: LmFlowOptionsUpdateMode = .mergePatch,
        effectiveTimestamp: Int64? = nil
    ) throws -> UInt64 {
        let g = try requireHandle()
        var version: UInt64 = 0
        let ts = effectiveTimestamp ?? Int64.min // LMFLOW_TS_UNSET
        let rc = node.withCString { cNode in
            optionsJSON.withCString { cJSON in
                lmflow_graph_update_node_options_ex(g, cNode, cJSON, mode.rawValue, ts, &version)
            }
        }
        try LmFlowError.check(rc)
        return version
    }

    /// Reads back a node's currently active options JSON and monotonic revision.
    public func nodeOptions(_ node: String) throws -> LmFlowNodeOptions {
        let g = try requireHandle()
        var jsonPtr: UnsafePointer<CChar>? = nil
        var version: UInt64 = 0
        let rc = node.withCString { cNode in
            lmflow_graph_node_options_json(g, cNode, &jsonPtr, &version)
        }
        try LmFlowError.check(rc)
        let json = jsonPtr.map { String(cString: $0) } ?? "{}"
        return LmFlowNodeOptions(json: json, version: version)
    }

    /// Reads back a node's currently active options JSON string.
    public func nodeOptionsJSON(_ node: String) throws -> String {
        try nodeOptions(node).json
    }

    public func closeInput(_ port: String) throws {
        let g = try requireHandle()
        let rc = port.withCString { lmflow_graph_close_input(g, $0) }
        try LmFlowError.check(rc, graphError: Self.extractGraphError(g))
    }

    public func closeAllInputs() throws {
        let g = try requireHandle()
        lmflow_graph_close_all_inputs(g)
    }

    public func waitDone() throws {
        let g = try requireHandle()
        try LmFlowError.check(lmflow_graph_wait_done(g), graphError: Self.extractGraphError(g))
    }

    /// Waits for termination up to timeoutMs. Returns true if terminated, false on timeout.
    public func waitDone(timeoutMs: Int64) throws -> Bool {
        let g = try requireHandle()
        let rc = lmflow_graph_wait_done_timeout(g, timeoutMs)
        if rc == LMFLOW_OK { return true }
        if rc == LMFLOW_ERR_TIMEOUT { return false }
        throw LmFlowError(code: rc, message: Self.extractGraphError(g))
    }

    public func waitUntilIdle() throws {
        let g = try requireHandle()
        try LmFlowError.check(lmflow_graph_wait_until_idle(g), graphError: Self.extractGraphError(g))
    }

    public func cancel() {
        guard let g = try? requireHandle() else { return }
        lmflow_graph_cancel(g)
    }

    public func pause() {
        guard let g = try? requireHandle() else { return }
        lmflow_graph_pause(g)
    }

    public func resume() {
        guard let g = try? requireHandle() else { return }
        lmflow_graph_resume(g)
    }

    public func shutdown() throws {
        let g = try requireHandle()
        try LmFlowError.check(lmflow_graph_shutdown(g), graphError: Self.extractGraphError(g))
    }

    // MARK: - Introspection & Diagnostics

    public var state: LmFlowGraphState {
        guard let g = try? requireHandle() else { return .terminated }
        return LmFlowGraphState(cState: lmflow_graph_state(g))
    }

    public var lastError: String {
        guard let g = try? requireHandle() else { return "" }
        return Self.extractGraphError(g) ?? ""
    }

    public var totalQueued: Int {
        guard let g = try? requireHandle() else { return 0 }
        return Int(lmflow_graph_total_queued(g))
    }

    public var totalQueuedBytes: UInt64 {
        guard let g = try? requireHandle() else { return 0 }
        return lmflow_graph_total_queued_bytes(g)
    }

    public func counterValue(_ name: String) -> Int64 {
        guard let g = try? requireHandle() else { return 0 }
        return name.withCString { lmflow_graph_counter_value(g, $0) }
    }

    public func queueDepth(port: String) -> Int {
        guard let g = try? requireHandle() else { return 0 }
        return Int(port.withCString { lmflow_graph_queue_depth(g, $0) })
    }

    public func droppedCount(port: String) -> UInt64 {
        guard let g = try? requireHandle() else { return 0 }
        return port.withCString { lmflow_graph_dropped_count(g, $0) }
    }

    public func toDot(view: LmFlowDotView = .diagnostics) throws -> String {
        let g = try requireHandle()
        guard let ptr = lmflow_graph_to_dot_view(g, view.cValue) else {
            throw LmFlowError(code: LMFLOW_ERR_KERNEL, message: Self.extractGraphError(g))
        }
        return String(cString: ptr)
    }

    public func toChromeTrace() throws -> String {
        let g = try requireHandle()
        guard let ptr = lmflow_graph_to_chrome_trace(g) else {
            throw LmFlowError(code: LMFLOW_ERR_KERNEL, message: Self.extractGraphError(g))
        }
        return String(cString: ptr)
    }

    public func dump() throws -> String {
        let g = try requireHandle()
        guard let ptr = lmflow_graph_dump(g) else {
            throw LmFlowError(code: LMFLOW_ERR_KERNEL, message: Self.extractGraphError(g))
        }
        return String(cString: ptr)
    }

    public func nodeStats() throws -> [LmFlowNodeStats] {
        let g = try requireHandle()
        let count = Int(lmflow_graph_num_nodes(g))
        var result: [LmFlowNodeStats] = []
        result.reserveCapacity(count)
        for idx in 0..<count {
            var st = LMFlowNodeStats()
            st.struct_size = UInt32(MemoryLayout<LMFlowNodeStats>.size)
            if lmflow_graph_node_stats(g, idx, &st) {
                result.append(LmFlowNodeStats(
                    nodeName: st.node_name.map { String(cString: $0) } ?? "",
                    kernelName: st.kernel_name.map { String(cString: $0) } ?? "",
                    running: st.running,
                    runningForUs: st.running_for_us,
                    processed: st.processed,
                    errors: st.errors,
                    totalProcessUs: st.total_process_us,
                    maxProcessUs: st.max_process_us,
                    packetsIn: st.packets_in,
                    packetsOut: st.packets_out,
                    peakQueueDepth: Int(st.peak_queue_depth),
                    queued: Int(st.queued)
                ))
            }
        }
        return result
    }
}

/// Fast-path handle for feeding packets into a graph input port.
public final class GraphInput: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    init(handle: OpaquePointer) {
        self.handle = handle
    }

    deinit {
        close()
    }

    /// Sends packet (blocking if global backpressure applies). Consumes packet.
    public func send(_ packet: Packet) throws {
        let h = try requireHandle()
        let raw = try packet.takeHandle()
        try LmFlowError.check(lmflow_input_send(h, raw))
    }

    /// Non-blocking send. Returns false if backpressure returned LMFLOW_ERR_WOULD_BLOCK.
    /// Always consumes packet ownership (matching lmflow_input_try_send).
    public func trySend(_ packet: Packet) throws -> Bool {
        let h = try requireHandle()
        let raw = try packet.takeHandle()
        let rc = lmflow_input_try_send(h, raw)
        if rc == LMFLOW_OK { return true }
        if rc == LMFLOW_ERR_WOULD_BLOCK { return false }
        throw LmFlowError(code: rc)
    }

    /// Signals end-of-stream (EOF) on this input port.
    ///
    /// Note that `close()` and `deinit` only release the native handle without
    /// signaling EOF (matching C++ / Python / Kotlin bindings); call `closeInput()`
    /// or `graph.closeAllInputs()` when done sending packets.
    public func closeInput() {
        lock.lock()
        let h = handle
        lock.unlock()
        if let h {
            lmflow_input_close(h)
        }
    }

    /// Releases the native input handle without signaling EOF on the stream. Idempotent.
    public func close() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h {
            lmflow_input_free(h)
        }
    }

    private func requireHandle() throws -> OpaquePointer {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else {
            throw LmFlowError(code: LMFLOW_ERR_STATE, message: "GraphInput has been closed")
        }
        return h
    }
}

/// Pull-based handle for draining packets from a graph output port.
public final class GraphPoller: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    init(handle: OpaquePointer) {
        self.handle = handle
    }

    deinit {
        close()
    }

    /// Blocks until the next packet arrives, or returns nil once the port closes/cancels cleanly.
    public func next() throws -> Packet? {
        let h = try requireHandle()
        var out = LMFlowPacket()
        let rc = lmflow_poller_next_status(h, &out)
        if rc == LMFLOW_OK { return Packet(takingOwnership: out) }
        if rc == LMFLOW_ERR_CLOSED || rc == LMFLOW_ERR_CANCELLED { return nil }
        throw LmFlowError(code: rc)
    }

    /// Non-blocking poll. Returns nil when no packet is currently queued or when closed.
    public func tryNext() throws -> Packet? {
        let h = try requireHandle()
        var out = LMFlowPacket()
        let rc = lmflow_poller_try_next_status(h, &out)
        if rc == LMFLOW_OK { return Packet(takingOwnership: out) }
        if rc == LMFLOW_ERR_WOULD_BLOCK || rc == LMFLOW_ERR_CLOSED || rc == LMFLOW_ERR_CANCELLED {
            return nil
        }
        throw LmFlowError(code: rc)
    }

    /// Blocks up to timeoutMs. Returns nil on timeout or clean port close.
    public func next(timeoutMs: Int64) throws -> Packet? {
        let h = try requireHandle()
        var out = LMFlowPacket()
        let rc = lmflow_poller_next_timeout(h, &out, timeoutMs)
        if rc == LMFLOW_OK { return Packet(takingOwnership: out) }
        if rc == LMFLOW_ERR_TIMEOUT || rc == LMFLOW_ERR_CLOSED || rc == LMFLOW_ERR_CANCELLED {
            return nil
        }
        throw LmFlowError(code: rc)
    }

    public var droppedCount: UInt64 {
        lock.lock()
        let h = handle
        lock.unlock()
        guard let h else { return 0 }
        return lmflow_poller_dropped_count(h)
    }

    public func close() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h {
            lmflow_poller_free(h)
        }
    }

    private func requireHandle() throws -> OpaquePointer {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else {
            throw LmFlowError(code: LMFLOW_ERR_STATE, message: "GraphPoller has been closed")
        }
        return h
    }
}
