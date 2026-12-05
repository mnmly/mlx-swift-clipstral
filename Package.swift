// swift-tools-version: 6.1
//
// mlx-swift-clipstral — Apple-Silicon port of Mistral Multimodal Embed ("Clipstral") on mlx-swift.
//
// A dual encoder mapping multilingual text, images and videos into one 1024-d L2-normalized space:
// a causal Mistral-style text tower (EOS pooling), a 2D-RoPE ViT with 2×2 patch merging and amax
// pooling, and a 4-layer 3D-RoPE temporal encoder for video. Ported from the HF remote code of
// mistralai/Mistral-Multimodal-Embed-1B at revision bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff
// (github.com/mistral/mistral-multimodal-embed at efb6abb3).

import PackageDescription

let package = Package(
    name: "mlx-swift-clipstral",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "MLXClipstral", targets: ["MLXClipstral"]),
        .executable(name: "clipstral", targets: ["clipstral"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "MLXClipstral",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
            ],
            path: "Sources/MLXClipstral"
        ),
        .executableTarget(
            name: "clipstral",
            dependencies: [
                "MLXClipstral",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Examples/clipstral"
        ),
        .testTarget(
            name: "MLXClipstralTests",
            dependencies: ["MLXClipstral"],
            path: "Tests/MLXClipstralTests"
        ),
    ]
)

// Pull in swift-docc-plugin only when generating documentation, so normal builds and downstream
// consumers don't have to resolve an extra dependency (Scripts/build_docs.sh sets the gate).
if Context.environment["SPI_GENERATE_DOCS"] == "1" || Context.environment["BUILD_DOC"] == "1" {
    package.dependencies.append(
        .package(url: "https://github.com/swiftlang/swift-docc-plugin", from: "1.4.3")
    )
}
