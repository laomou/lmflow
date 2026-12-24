import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import LmFlow
import LmFlowVisionCore
import SwiftUI

enum VisionDemoMode: String, CaseIterable, Identifiable {
    case edges
    case motion
    case thermal
    case luma
    case passthrough

    var id: String { rawValue }

    var title: String {
        switch self {
        case .edges: return "Edges"
        case .motion: return "Motion"
        case .thermal: return "Thermal"
        case .luma: return "Luma"
        case .passthrough: return "Color"
        }
    }
}

enum CameraPixelFormatChoice: String, CaseIterable, Identifiable {
    case nv12
    case bgra

    var id: String { rawValue }

    var title: String {
        switch self {
        case .nv12: return "NV12 Y-Plane"
        case .bgra: return "32BGRA"
        }
    }

    var cvPixelFormat: OSType {
        switch self {
        case .nv12: return kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        case .bgra: return kCVPixelFormatType_32BGRA
        }
    }
}

enum ResizePreset: String, CaseIterable, Identifiable {
    case qvga = "320x240"
    case hvga = "480x360"
    case vga = "640x480"

    var id: String { rawValue }

    var dimensions: (width: Int32, height: Int32) {
        switch self {
        case .qvga: return (320, 240)
        case .hvga: return (480, 360)
        case .vga: return (640, 480)
        }
    }
}

struct VisionMetricsPayload: Decodable, Sendable {
    let width: Int
    let height: Int
    let channels: Int
    let timestamp_us: Int64
    let mode: String
    let mean_luma: Double
    let edge_ratio: Double
    let motion_score: Double
    let roi_peak_x: Int
    let roi_peak_y: Int
}

/// Thread-safe handle around the C++ VisionEngine (which synchronizes submit/poll/lifecycle internally).
final class VisionEngineHandle: @unchecked Sendable {
    let raw: OpaquePointer

    init?() {
        guard let ptr = lmflow_ios_vision_create() else { return nil }
        self.raw = ptr
    }

    deinit {
        lmflow_ios_vision_stop(raw)
        lmflow_ios_vision_destroy(raw)
    }
}

/// CoreVideo zero-copy release callback invoked by LMFlow's worker thread when the last
/// reference to an adopted CVPixelBuffer packet drops (or immediately on backpressure drop).
private func lmflowReleaseCVPixelBuffer(_ userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    let pixelBuffer = Unmanaged<CVPixelBuffer>.fromOpaque(userData).takeRetainedValue()
    CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
}

/// Owns AVCaptureSession and runs on a dedicated high-priority serial queue so UI never stalls.
private final class CaptureSessionBridge: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let engine: VisionEngineHandle
    private let session = AVCaptureSession()
    private let captureQueue = DispatchQueue(label: "ai.lmflow.ios.vision.capture", qos: .userInteractive)
    private let stateLock = NSLock()
    private var pixelFormat: CameraPixelFormatChoice = .nv12
    private var cameraPosition: AVCaptureDevice.Position = .back

    init(engine: VisionEngineHandle) {
        self.engine = engine
        super.init()
    }

    func start(
        position: AVCaptureDevice.Position,
        format: CameraPixelFormatChoice,
        completion: @escaping @Sendable (Result<Void, Error>) -> Void
    ) {
        captureQueue.async { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            self.cameraPosition = position
            self.pixelFormat = format
            self.stateLock.unlock()

            do {
                try self.configureSessionLocked(position: position, format: format)
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                completion(.success(()))
            } catch {
                completion(.failure(error))
            }
        }
    }

    func stop() {
        captureQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    private func configureSessionLocked(
        position: AVCaptureDevice.Position,
        format: CameraPixelFormatChoice
    ) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        for input in session.inputs {
            session.removeInput(input)
        }
        for output in session.outputs {
            session.removeOutput(output)
        }

        if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
            ?? AVCaptureDevice.default(for: .video)
        else {
            throw NSError(
                domain: "ai.lmflow.ios.vision",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No physical camera device available"]
            )
        }

        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            throw NSError(
                domain: "ai.lmflow.ios.vision",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Unable to attach camera input to AVCaptureSession"]
            )
        }
        session.addInput(input)

        let videoOutput = AVCaptureVideoDataOutput()
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: NSNumber(value: format.cvPixelFormat)
        ]
        videoOutput.setSampleBufferDelegate(self, queue: captureQueue)
        guard session.canAddOutput(videoOutput) else {
            throw NSError(
                domain: "ai.lmflow.ios.vision",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Unable to attach AVCaptureVideoDataOutput"]
            )
        }
        session.addOutput(videoOutput)

        if let connection = videoOutput.connection(with: .video) {
            if #available(iOS 17.0, *) {
                if connection.isVideoRotationAngleSupported(90) {
                    connection.videoRotationAngle = 90
                }
            } else {
                if connection.isVideoOrientationSupported {
                    connection.videoOrientation = .portrait
                }
            }
            if connection.isVideoMirroringSupported {
                connection.isVideoMirrored = (position == .front)
            }
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let timestampUs: Int64
        if pts.isValid && pts.isNumeric && pts.timescale > 0 {
            timestampUs = Int64(CMTimeGetSeconds(pts) * 1_000_000.0)
        } else {
            timestampUs = -1
        }

        let lockResult = CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        guard lockResult == kCVReturnSuccess else { return }

        let pixelType = CVPixelBufferGetPixelFormatType(pixelBuffer)
        if pixelType == kCVPixelFormatType_32BGRA {
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
                CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
                return
            }
            let width = Int32(CVPixelBufferGetWidth(pixelBuffer))
            let height = Int32(CVPixelBufferGetHeight(pixelBuffer))
            let stride = Int64(CVPixelBufferGetBytesPerRow(pixelBuffer))
            let retained = Unmanaged.passRetained(pixelBuffer).toOpaque()
            _ = lmflow_ios_vision_submit_color4_zero_copy(
                engine.raw,
                base.assumingMemoryBound(to: UInt8.self),
                width,
                height,
                stride,
                true,
                timestampUs,
                lmflowReleaseCVPixelBuffer,
                retained,
                nil,
                0
            )
        } else {
            let planeCount = CVPixelBufferGetPlaneCount(pixelBuffer)
            let basePtr = planeCount > 0
                ? CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0)
                : CVPixelBufferGetBaseAddress(pixelBuffer)
            guard let base = basePtr else {
                CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
                return
            }
            let width = Int32(planeCount > 0 ? CVPixelBufferGetWidthOfPlane(pixelBuffer, 0) : CVPixelBufferGetWidth(pixelBuffer))
            let height = Int32(planeCount > 0 ? CVPixelBufferGetHeightOfPlane(pixelBuffer, 0) : CVPixelBufferGetHeight(pixelBuffer))
            let stride = Int64(planeCount > 0 ? CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0) : CVPixelBufferGetBytesPerRow(pixelBuffer))
            let retained = Unmanaged.passRetained(pixelBuffer).toOpaque()
            _ = lmflow_ios_vision_submit_luma_zero_copy(
                engine.raw,
                base.assumingMemoryBound(to: UInt8.self),
                width,
                height,
                stride,
                timestampUs,
                lmflowReleaseCVPixelBuffer,
                retained,
                nil,
                0
            )
        }
    }
}

@MainActor
final class CameraPipelineController: ObservableObject {
    @Published var previewImage: CGImage?
    @Published var mode: VisionDemoMode = .edges
    @Published var pixelFormat: CameraPixelFormatChoice = .nv12
    @Published var resizePreset: ResizePreset = .qvga
    @Published var edgeThreshold: Double = 48
    @Published var contrast: Double = 1.0
    @Published var isPaused: Bool = false
    @Published var useFrontCamera: Bool = false
    @Published var useSyntheticFeed: Bool = false

    @Published var sourceLabel: String = "Initializing…"
    @Published var statusBanner: String?
    @Published var measuredFps: Double = 0.0
    @Published var latencyMs: Double = 0.0
    @Published var submittedCount: UInt64 = 0
    @Published var droppedCount: UInt64 = 0
    @Published var optionsVersion: UInt64 = 0
    @Published var resizeVersion: UInt64 = 0
    @Published var latestMetrics: VisionMetricsPayload?

    let coreAbiVersion: UInt32 = LmFlow.abiVersion

    private var engine: VisionEngineHandle?
    private var captureBridge: CaptureSessionBridge?
    private var pollTimer: Timer?
    private var syntheticTimer: Timer?
    private var fpsWindowStart = CFAbsoluteTimeGetCurrent()
    private var fpsFrameCount = 0

    func startPipeline() {
        guard engine == nil else { return }
        guard let handle = VisionEngineHandle() else {
            statusBanner = "Failed to allocate LMFlow VisionEngine"
            return
        }
        guard let yaml = loadPipelineYaml() else {
            statusBanner = "Missing Resources/vision_pipeline.yaml in app bundle"
            return
        }

        var errBuf = [CChar](repeating: 0, count: 512)
        let started = yaml.withCString { cYaml in
            lmflow_ios_vision_start(handle.raw, cYaml, &errBuf, errBuf.count)
        }
        guard started else {
            statusBanner = "Engine start failed: \(String(cString: errBuf))"
            return
        }

        self.engine = handle
        self.captureBridge = CaptureSessionBridge(engine: handle)
        startPollTimer()
        configureSource()
    }

    func stopPipeline() {
        pollTimer?.invalidate()
        pollTimer = nil
        syntheticTimer?.invalidate()
        syntheticTimer = nil
        captureBridge?.stop()
        if let engine {
            lmflow_ios_vision_stop(engine.raw)
        }
        engine = nil
        captureBridge = nil
    }

    func togglePause() {
        guard let engine else { return }
        var errBuf = [CChar](repeating: 0, count: 256)
        if isPaused {
            let ok = lmflow_ios_vision_resume(engine.raw, &errBuf, errBuf.count)
            if ok {
                isPaused = false
                statusBanner = nil
            } else {
                statusBanner = "Resume failed: \(String(cString: errBuf))"
            }
        } else {
            let ok = lmflow_ios_vision_pause(engine.raw, &errBuf, errBuf.count)
            if ok {
                isPaused = true
            } else {
                statusBanner = "Pause failed: \(String(cString: errBuf))"
            }
        }
    }

    func toggleCameraPosition() {
        useFrontCamera.toggle()
        if !useSyntheticFeed {
            startPhysicalCamera()
        }
    }

    func setPixelFormat(_ newFormat: CameraPixelFormatChoice) {
        pixelFormat = newFormat
        if !useSyntheticFeed {
            startPhysicalCamera()
        }
    }

    func toggleSyntheticFeed() {
        useSyntheticFeed.toggle()
        configureSource()
    }

    func applyAnalyzeOptions() {
        guard let engine else { return }
        let threshold = Int(edgeThreshold.rounded())
        let contrastRounded = (contrast * 100.0).rounded() / 100.0
        let json = """
        {"mode":"\(mode.rawValue)","edge_threshold":\(threshold),"contrast":\(contrastRounded)}
        """
        var ver: UInt64 = 0
        var errBuf = [CChar](repeating: 0, count: 256)
        let ok = json.withCString { cJson in
            lmflow_ios_vision_update_analyze_options(engine.raw, cJson, &ver, &errBuf, errBuf.count)
        }
        if ok {
            optionsVersion = ver
            statusBanner = nil
        } else {
            statusBanner = "Live option update failed: \(String(cString: errBuf))"
        }
    }

    func applyResizePreset(_ preset: ResizePreset) {
        resizePreset = preset
        guard let engine else { return }
        let dims = preset.dimensions
        var ver: UInt64 = 0
        var errBuf = [CChar](repeating: 0, count: 256)
        let ok = lmflow_ios_vision_update_resize(engine.raw, dims.width, dims.height, &ver, &errBuf, errBuf.count)
        if ok {
            resizeVersion = ver
            statusBanner = nil
        } else {
            statusBanner = "Live resize failed: \(String(cString: errBuf))"
        }
    }

    private func configureSource() {
        #if targetEnvironment(simulator)
        useSyntheticFeed = true
        startSyntheticFeed(reason: "iOS Simulator · Synthetic 720p")
        #else
        if useSyntheticFeed {
            captureBridge?.stop()
            startSyntheticFeed(reason: "Synthetic 720p Benchmark Feed")
        } else {
            stopSyntheticFeed()
            requestCameraPermissionAndStart()
        }
        #endif
    }

    private func requestCameraPermissionAndStart() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startPhysicalCamera()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if granted {
                        self.startPhysicalCamera()
                    } else {
                        self.useSyntheticFeed = true
                        self.startSyntheticFeed(reason: "Camera Denied · Synthetic 720p Fallback")
                    }
                }
            }
        default:
            useSyntheticFeed = true
            startSyntheticFeed(reason: "Camera Unavailable · Synthetic 720p Fallback")
        }
    }

    private func startPhysicalCamera() {
        guard let captureBridge else { return }
        stopSyntheticFeed()
        let position: AVCaptureDevice.Position = useFrontCamera ? .front : .back
        let fmt = pixelFormat
        captureBridge.start(position: position, format: fmt) { [weak self] result in
            Task { @MainActor [weak self] in
                guard let self else { return }
                switch result {
                case .success:
                    let lens = position == .front ? "Front" : "Back"
                    self.sourceLabel = "AVFoundation \(lens) · \(fmt.title) Zero-Copy"
                    self.statusBanner = nil
                case .failure(let err):
                    self.useSyntheticFeed = true
                    self.statusBanner = err.localizedDescription
                    self.startSyntheticFeed(reason: "Synthetic 720p Fallback")
                }
            }
        }
    }

    private func startSyntheticFeed(reason: String) {
        sourceLabel = reason
        syntheticTimer?.invalidate()
        syntheticTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let engine = self.engine, !self.isPaused else { return }
                let isColor = (self.pixelFormat == .bgra)
                _ = lmflow_ios_vision_submit_synthetic_frame(engine.raw, 1280, 720, isColor, nil, 0)
            }
        }
    }

    private func stopSyntheticFeed() {
        syntheticTimer?.invalidate()
        syntheticTimer = nil
    }

    private func startPollTimer() {
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.pollOnce()
            }
        }
    }

    private func pollOnce() {
        guard let engine else { return }
        var frame = LMFlowIosVisionFrame()
        if lmflow_ios_vision_poll_latest(engine.raw, &frame, nil, 0) {
            defer { lmflow_ios_vision_frame_free(&frame) }
            if let rgbaPtr = frame.rgba_bytes, frame.rgba_byte_count > 0 {
                let data = Data(bytes: rgbaPtr, count: frame.rgba_byte_count)
                if let img = PreviewRenderer.makeImage(
                    rgbaData: data,
                    width: Int(frame.width),
                    height: Int(frame.height)
                ) {
                    previewImage = img
                }
            }
            if let cJson = frame.metrics_json {
                let jsonData = Data(String(cString: cJson).utf8)
                if let decoded = try? JSONDecoder().decode(VisionMetricsPayload.self, from: jsonData) {
                    latestMetrics = decoded
                }
            }

            fpsFrameCount += 1
            let now = CFAbsoluteTimeGetCurrent()
            let elapsed = now - fpsWindowStart
            if elapsed >= 0.5 {
                measuredFps = Double(fpsFrameCount) / elapsed
                fpsFrameCount = 0
                fpsWindowStart = now
            }
        }

        let stats = lmflow_ios_vision_stats(engine.raw)
        submittedCount = stats.submitted
        droppedCount = stats.dropped_backpressure
        optionsVersion = stats.options_version
        resizeVersion = stats.resize_version
        latencyMs = stats.last_latency_ms
    }

    private func loadPipelineYaml() -> String? {
        if let url = Bundle.main.url(forResource: "vision_pipeline", withExtension: "yaml"),
           let text = try? String(contentsOf: url, encoding: .utf8) {
            return text
        }
        return Self.fallbackPipelineYaml
    }

    private static let fallbackPipelineYaml = """
    executors:
      - name: vision_pool
        type: ThreadPoolExecutor
        num_threads: 2
    max_queue_size: 2
    max_queued_packets: 4
    buffer_pool_max_bytes: 8388608
    stats: full
    nodes:
      - name: preprocess
        kernel: ResizeKernel
        executor: vision_pool
        input_ports: [camera_frame]
        output_ports: [resized_frame]
        input_policy: { type: fixed_size, capacity: 2 }
        options: { width: 320, height: 240, interpolation: nearest }
      - name: analyze
        kernel: CameraVisionKernel
        executor: vision_pool
        input_ports: [resized_frame]
        output_ports: [metrics_json, overlay_rgba]
        input_policy: { type: fixed_size, capacity: 2 }
        on_error: skip
        options: { mode: edges, edge_threshold: 48, motion_threshold: 22, overlay_alpha: 190, contrast: 1.0, input_format: bgra }
    input_ports: [camera_frame]
    output_ports: [metrics_json, overlay_rgba]
    """
}
