// swift-tools-version: 6.2
import PackageDescription
import Foundation

let localMetal = FileManager.default.fileExists(
    atPath: "../../swift-metal/Sources/SwiftMetal/AffineExpertGEMV.swift")

let package = Package(
    name: "BadgerSwift",
    platforms: [.macOS(.v15)],
    dependencies: (localMetal ? [.package(path: "../../swift-metal")] : []) + [
        .package(url: "https://github.com/ml-explore/mlx-swift-lm.git", revision: "e1862000dc1abe22317b907bf56ca84e1d23ee01"),
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.1"))
    ],
    targets: [.executableTarget(name: "BadgerSwift", dependencies: (localMetal ? [.product(name: "SwiftMetal", package: "swift-metal")] : []) + [
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLX", package: "mlx-swift")
    ])]
)
