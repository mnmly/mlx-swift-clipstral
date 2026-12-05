import Foundation
import MLX
import XCTest

@testable import MLXClipstral

/// Network parity against the upstream PyTorch remote code (CPU, float32 and bfloat16), fed the
/// reference's own tokens / pixels so preprocessing is isolated. `Tools/gen_fixtures.py` writes
/// the fixtures; the checkpoint must be in (or is downloaded to) the HF hub cache.
final class ModelParityTests: XCTestCase {
    override class func setUp() { disableTF32() }

    // MARK: float32 (logic): should agree to float32 noise.

    func testTextFloat32() async throws {
        let f = try Fixtures.load("text")
        let model = try await Models.load(dtype: .float32)
        let raw = try model.textEmbeddings(inputIds: f["input_ids"]!, attentionMask: f["attention_mask"]!, normalize: false)
        assertClose(raw, f["text_raw_f32"]!, minCosine: 0.99999, "text raw f32")
        let got = try model.textEmbeddings(inputIds: f["input_ids"]!, attentionMask: f["attention_mask"]!)
        assertClose(got, f["text_embeds_f32"]!, minCosine: 0.99999, "text f32")
    }

    func testVisionStagesFloat32() async throws {
        let f = try Fixtures.load("image")
        let model = try await Models.load(dtype: .float32)
        let vm = model.visionModel!
        let pixels = f["pixel_values.0"]!.expandedDimensions(axis: 0)
        var x = vm.patchConv(pixels)
        let (gh, gw) = (x.dim(1), x.dim(2))
        x = vm.lnPre!(x.reshaped(1, gh * gw, -1))
        assertClose(x, f["stage.ln_pre"]!, minCosine: 0.999999, "ln_pre")
        let rope = RotaryTable.grid(dim: vm.headDim, height: gh, width: gw, theta: vm.ropeTheta)
        for (i, layer) in vm.layers.enumerated() {
            x = layer(x, rope: rope, mask: nil)
            if i == 0 { assertClose(x, f["stage.layer0"]!, minCosine: 0.99999, "layer0") }
        }
        assertClose(x, f["stage.layer23"]!, minCosine: 0.9999, "layer23")
        x = vm.patchMerger(vm.preMMProjectorNorm(x), gridH: gh, gridW: gw)
        assertClose(x, f["stage.patch_merger"]!, minCosine: 0.9999, "patch_merger")
    }

    func testImagesFloat32() async throws {
        let f = try Fixtures.load("image")
        let model = try await Models.load(dtype: .float32)
        let images = (0 ..< 3).map { f["pixel_values.\($0)"]! }
        assertClose(try model.imageEmbeddings(images), f["image_embeds_f32"]!, minCosine: 0.99999, "images f32")
        assertClose(
            try model.imageEmbeddings(f["batch.pixel_values"]!), f["batch.image_embeds_f32"]!,
            minCosine: 0.99999, "dense batch f32")
    }

    func testVideoFloat32() async throws {
        let f = try Fixtures.load("video")
        let model = try await Models.load(dtype: .float32)
        let vm = model.visionModel!
        let (tokens, gh, gw) = vm.encodePatches(f["pixel_values"]!)
        assertClose(model.temporalEncoder!(tokens, gridH: gh, gridW: gw), f["stage.temporal"]!, minCosine: 0.9999, "temporal")
        assertClose(try model.videoEmbeddings([f["pixel_values"]!]), f["video_embeds_f32"]!, minCosine: 0.99999, "video f32")
        assertClose(
            try model.videoEmbeddings([f["short.pixel_values"]!]), f["short.video_embeds_f32"]!,
            minCosine: 0.99999, "short video f32")
    }

    // MARK: bfloat16 (shipping): bounded by the reference's own bf16-vs-f32 agreement
    // (text ≥ 0.99997, images ≥ 0.9996, video ≥ 0.9993 on these inputs).

    func testTextBF16() async throws {
        let f = try Fixtures.load("text")
        let model = try await Models.load()
        let got = try model.textEmbeddings(inputIds: f["input_ids"]!, attentionMask: f["attention_mask"]!)
        assertClose(got, f["text_embeds_f32"]!, minCosine: 0.9999, "text bf16 vs ref f32")
        assertClose(got, f["text_embeds_bf16"]!, minCosine: 0.9999, "text bf16 vs ref bf16")
    }

    func testImagesBF16() async throws {
        let f = try Fixtures.load("image")
        let model = try await Models.load()
        let got = try model.imageEmbeddings((0 ..< 3).map { f["pixel_values.\($0)"]! })
        assertClose(got, f["image_embeds_f32"]!, minCosine: 0.999, "images bf16 vs ref f32")
        assertClose(got, f["image_embeds_bf16"]!, minCosine: 0.999, "images bf16 vs ref bf16")
    }

    func testVideoBF16() async throws {
        let f = try Fixtures.load("video")
        let model = try await Models.load()
        let got = try model.videoEmbeddings([f["pixel_values"]!])
        assertClose(got, f["video_embeds_f32"]!, minCosine: 0.998, "video bf16 vs ref f32")
        assertClose(got, f["video_embeds_bf16"]!, minCosine: 0.998, "video bf16 vs ref bf16")
    }
}
