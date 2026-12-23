// swift-tools-version: 6.2
import PackageDescription
let package = Package(
    name: "BadgerSwift",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift-lm.git", revision: "e1862000dc1abe22317b907bf56ca84e1d23ee01"),
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.1"))
    ],
    targets: [.executableTarget(name: "BadgerSwift", dependencies: [
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLX", package: "mlx-swift")
    ])]
)
