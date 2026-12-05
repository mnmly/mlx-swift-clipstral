import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXClipstral

/// nativ-community MLX conversions (mlx-vlm layout, same keys as the official checkpoint): bf16 and
/// quantized text towers. Each variant is skipped unless it is already in the HF cache
/// (`hf download nativ-community/Mistral-Multimodal-Embed-1B-<variant>`).
final class QuantizedCheckpointTests: XCTestCase {
    override class func setUp() { disableTF32() }

    /// (variant, min text cosine vs reference float32, min demo-retrieval top-1 agreement /42).
    /// Measured on M5 Max: 0.99991 / 0.99971 / 0.99838 / 0.99889 / 0.99607 / 0.97402 / 0.97108 /
    /// 0.96073, all 42/42. The 4-bit formats' weight error is 9–12 %, so ~0.96–0.97 is the
    /// quantization cost, not a port defect (`testLoaderMatchesInProcessQuantization` proves that).
    static let variants: [(String, Float, Int)] = [
        ("bf16", 0.9999, 42),
        ("8bit", 0.9995, 41), ("mxfp8", 0.998, 41),
        ("6bit", 0.998, 41), ("5bit", 0.995, 41),
        ("4bit", 0.97, 41), ("mxfp4", 0.965, 41), ("nvfp4", 0.955, 41),
    ]

    func directory(_ variant: String) throws -> URL {
        let hub = URL(filePath: NSHomeDirectory()).appending(path: ".cache/huggingface/hub")
        let snapshots = hub.appending(path: "models--nativ-community--Mistral-Multimodal-Embed-1B-\(variant)/snapshots")
        guard let snap = try? FileManager.default.contentsOfDirectory(at: snapshots, includingPropertiesForKeys: nil).first,
            FileManager.default.fileExists(atPath: snap.appending(path: "model.safetensors").path())
        else { throw XCTSkip("nativ-community \(variant) not in the HF cache") }
        return snap
    }

    func testVariants() async throws {
        let text = try Fixtures.load("text"), image = try Fixtures.load("image"), retrieval = try Fixtures.load("retrieval")
        let refAssets = concatenated([retrieval["images"]!, retrieval["videos"]!], axis: 0)
        let refTop = argMax(matmul(retrieval["descriptions"]!, refAssets.T), axis: 1).asArray(Int32.self)
        var tested = 0
        for (variant, minCos, minAgree) in Self.variants {
            guard let dir = try? directory(variant) else { print("[quant] \(variant): not cached, skipped"); continue }
            tested += 1
            let model = try ClipstralModel.load(directory: dir)
            let bytes = model.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }

            let t = try model.textEmbeddings(inputIds: text["input_ids"]!, attentionMask: text["attention_mask"]!)
            let c = compare(t, text["text_embeds_f32"]!)
            // Vision is unquantized in every variant: images must match the official bf16 path.
            let i = try model.imageEmbeddings((0 ..< 3).map { image["pixel_values.\($0)"]! })
            let ci = compare(i, image["image_embeds_f32"]!)

            // Captions through the quantized text tower vs the reference's asset embeddings.
            let session = try await ClipstralSession.load({
                var c = ClipstralSessionConfiguration(); c.directory = dir; c.towers = .text; return c
            }())
            let captions = try await session.embed(texts: try Fixtures.index()["retrieval"].flatMap { ($0 as! [String: Any])["descriptions"] as? [String] } ?? [])
            let top = argMax(matmul(MLXArray(captions.flatMap { $0 }, [captions.count, 1024]), refAssets.T), axis: 1).asArray(Int32.self)
            let agree = zip(top, refTop).filter { $0 == $1 }.count
            print(String(format: "[quant] %@: %.0f MB params · text minCos %.5f · image minCos %.5f · retrieval top-1 agreement %d/%d",
                         variant, Double(bytes) / 1_048_576, c.minCosine, ci.minCosine, agree, top.count))
            XCTAssertGreaterThanOrEqual(c.minCosine, minCos, "\(variant) text")
            XCTAssertGreaterThanOrEqual(ci.minCosine, 0.999, "\(variant) image")
            XCTAssertGreaterThanOrEqual(agree, minAgree, "\(variant) retrieval")
            Memory.clearCache()
        }
        if tested == 0 { throw XCTSkip("no nativ-community variant cached") }
    }

    /// The loader is exact: the official bf16 checkpoint quantized in process (same filter and
    /// settings as mlx-vlm: every text-tower Linear/Embedding except `text_projection`) gives the
    /// same embeddings as the nativ-community 4-bit checkpoint loaded from disk.
    func testLoaderMatchesInProcessQuantization() async throws {
        let dir = try directory("4bit")
        let text = try Fixtures.load("text")
        let loaded = try ClipstralModel.load(directory: dir, towers: .text)
        let reference = try ClipstralModel.load(directory: try await resolveModelDirectory(), towers: .text)
        quantize(model: reference) { path, module in
            path.hasPrefix("text_model.") && path != "text_model.text_projection"
                && (module is Linear || module is Embedding) ? (64, 4, .affine) : nil
        }
        let a = try loaded.textEmbeddings(inputIds: text["input_ids"]!, attentionMask: text["attention_mask"]!)
        let b = try reference.textEmbeddings(inputIds: text["input_ids"]!, attentionMask: text["attention_mask"]!)
        let c = compare(a, b)
        print(String(format: "[quant] loaded 4bit vs in-process 4bit: minCos %.7f maxAbs %.2e", c.minCosine, c.maxAbs))
        XCTAssertGreaterThanOrEqual(c.minCosine, 0.99999)
    }
}
