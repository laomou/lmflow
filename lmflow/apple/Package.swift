// swift-tools-version: 5.9
//
// LMFlow Apple SDK (iOS arm64, iOS Simulator arm64, macOS arm64).
//
// Local build & test:
//   ./scripts/build_apple_xcframework.sh --install-package-xcframework
//   swift test --package-path lmflow/apple
//
// For release consumption from GitHub Releases, replace the local path target
// below with:
//   .binaryTarget(
//       name: "CLmFlow",
//       url: "https://github.com/lmflow-ai/lmflow/releases/download/<tag>/CLmFlow-<tag>.xcframework.zip",
//       checksum: "<sha256-from-SHA256SUMS.txt>"
//   )

import PackageDescription

let package = Package(
    name: "LmFlow",
    platforms: [
        .iOS(.v15),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "LmFlow",
            targets: ["LmFlow"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "CLmFlow",
            path: "CLmFlow.xcframework"
        ),
        .target(
            name: "LmFlow",
            dependencies: ["CLmFlow"],
            path: "Sources/LmFlow"
        ),
        .testTarget(
            name: "LmFlowTests",
            dependencies: ["LmFlow"],
            path: "Tests/LmFlowTests"
        ),
    ]
)
