import CoreGraphics
import Foundation

enum PreviewRenderer {
    private static let colorSpace = CGColorSpaceCreateDeviceRGB()

    /// Creates a CGImage from packed [H, W, 4] RGBA8888 bytes emitted by CameraVisionKernel.
    static func makeImage(rgbaData: Data, width: Int, height: Int) -> CGImage? {
        guard width > 0, height > 0 else { return nil }
        let bytesPerRow = width * 4
        guard rgbaData.count >= bytesPerRow * height else { return nil }
        guard let provider = CGDataProvider(data: rgbaData as CFData) else { return nil }

        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }
}
