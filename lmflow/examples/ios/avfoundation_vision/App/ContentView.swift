import SwiftUI

struct ContentView: View {
    @StateObject private var controller = CameraPipelineController()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 12) {
                headerHUD
                previewCanvas
                controlsPanel
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
        }
        .preferredColorScheme(.dark)
        .onAppear { controller.startPipeline() }
        .onDisappear { controller.stopPipeline() }
    }

    private var headerHUD: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("LMFlow iOS Vision")
                        .font(.headline)
                        .foregroundColor(.white)
                    Text(controller.sourceLabel)
                        .font(.caption2)
                        .foregroundColor(.cyan)
                }
                Spacer()
                Text("ABI v\(controller.coreAbiVersion)")
                    .font(.caption2.monospaced())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.white.opacity(0.12))
                    .cornerRadius(6)
            }

            HStack(spacing: 10) {
                metricPill(title: "FPS", value: String(format: "%.1f", controller.measuredFps))
                metricPill(title: "LAT", value: String(format: "%.1fms", controller.latencyMs))
                metricPill(title: "DROP", value: "\(controller.droppedCount)")
                metricPill(title: "OPT v", value: "\(controller.optionsVersion)")
                if let m = controller.latestMetrics {
                    metricPill(title: "EDGE", value: String(format: "%.0f%%", m.edge_ratio * 100.0))
                }
            }

            if let banner = controller.statusBanner {
                Text(banner)
                    .font(.caption2)
                    .foregroundColor(.orange)
                    .lineLimit(2)
            }
        }
        .padding(10)
        .background(Color.white.opacity(0.08))
        .cornerRadius(12)
    }

    private func metricPill(title: String, value: String) -> some View {
        VStack(spacing: 2) {
            Text(title)
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .foregroundColor(.gray)
            Text(value)
                .font(.system(size: 12, weight: .bold, design: .monospaced))
                .foregroundColor(.white)
        }
        .frame(maxWidth: .infinity)
    }

    private var previewCanvas: some View {
        GeometryReader { geo in
            ZStack {
                RoundedRectangle(cornerRadius: 14)
                    .fill(Color.white.opacity(0.06))

                if let cgImage = controller.previewImage {
                    Image(decorative: cgImage, scale: 1.0, orientation: .up)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: geo.size.width, maxHeight: geo.size.height)
                        .cornerRadius(12)
                } else {
                    VStack(spacing: 8) {
                        ProgressView()
                            .tint(.cyan)
                        Text("Starting LMFlow graph…")
                            .font(.caption)
                            .foregroundColor(.gray)
                    }
                }
            }
        }
        .frame(minHeight: 240)
    }

    private var controlsPanel: some View {
        VStack(spacing: 10) {
            Picker("Mode", selection: $controller.mode) {
                ForEach(VisionDemoMode.allCases) { m in
                    Text(m.title).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .onChange(of: controller.mode) { _ in
                controller.applyAnalyzeOptions()
            }

            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Edge Threshold: \(Int(controller.edgeThreshold))")
                        .font(.caption2.monospaced())
                        .foregroundColor(.gray)
                    Slider(value: $controller.edgeThreshold, in: 10...160, step: 2)
                        .onChange(of: controller.edgeThreshold) { _ in
                            controller.applyAnalyzeOptions()
                        }
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(String(format: "Contrast: %.2fx", controller.contrast))
                        .font(.caption2.monospaced())
                        .foregroundColor(.gray)
                    Slider(value: $controller.contrast, in: 0.5...2.5, step: 0.05)
                        .onChange(of: controller.contrast) { _ in
                            controller.applyAnalyzeOptions()
                        }
                }
            }

            HStack(spacing: 8) {
                Menu {
                    ForEach(ResizePreset.allCases) { preset in
                        Button(preset.rawValue) {
                            controller.applyResizePreset(preset)
                        }
                    }
                } label: {
                    Label(controller.resizePreset.rawValue, systemImage: "aspectratio")
                        .font(.caption)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Menu {
                    ForEach(CameraPixelFormatChoice.allCases) { fmt in
                        Button(fmt.title) {
                            controller.setPixelFormat(fmt)
                        }
                    }
                } label: {
                    Label(controller.pixelFormat.rawValue.uppercased(), systemImage: "camera.filters")
                        .font(.caption)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button {
                    controller.toggleCameraPosition()
                } label: {
                    Image(systemName: "arrow.triangle.2.circlepath.camera")
                }
                .buttonStyle(.bordered)
                .disabled(controller.useSyntheticFeed)

                Button {
                    controller.toggleSyntheticFeed()
                } label: {
                    Image(systemName: controller.useSyntheticFeed ? "waveform.path.ecg" : "video")
                }
                .buttonStyle(.bordered)

                Button {
                    controller.togglePause()
                } label: {
                    Image(systemName: controller.isPaused ? "play.fill" : "pause.fill")
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(12)
        .background(Color.white.opacity(0.08))
        .cornerRadius(12)
    }
}
