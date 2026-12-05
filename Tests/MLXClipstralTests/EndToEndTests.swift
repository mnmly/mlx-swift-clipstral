import Foundation
import MLX
import XCTest

@testable import MLXClipstral

/// The user-facing path: files decoded by ``MediaLoader`` (ImageIO / AVFoundation), the session's
/// own tokenizer + preprocessing, bf16 weights, compared with the reference's float32 embeddings
/// (PIL / OpenCV decoding). The release gate.
final class EndToEndTests: XCTestCase {
    nonisolated(unsafe) static var session: ClipstralSession?

    override class func setUp() { disableTF32() }

    func loadSession() async throws -> ClipstralSession {
        if let session = Self.session { return session }
        let session = try await ClipstralSession.load()
        Self.session = session
        return session
    }

    func testTexts() async throws {
        let f = try Fixtures.load("text")
        let texts = try Fixtures.index()["texts"] as! [String]
        let session = try await loadSession()
        let got = try await session.embed(texts: texts)
        assertClose(MLXArray(got.flatMap { $0 }, [texts.count, 1024]), f["text_embeds_f32"]!, minCosine: 0.9999, "e2e texts")
    }

    func testImageFiles() async throws {
        let f = try Fixtures.load("image"), pre = try Fixtures.load("preprocess")
        let session = try await loadSession()
        for (i, name) in ["image_00", "image_05"].enumerated() {
            let decoded = try MediaLoader.image(Fixtures.directory.appending(path: "media/images/\(name).jpg"))
            let pil = pre["rgb.\(name)"]!.asArray(UInt8.self)
            XCTAssertEqual(decoded.pixels.count, pil.count)
            let diffs = zip(decoded.pixels, pil).map { abs(Int($0) - Int($1)) }
            print("[decode] \(name) ImageIO vs PIL: max \(diffs.max()!) mean \(Double(diffs.reduce(0, +)) / Double(diffs.count))")
            // PIL's bytes through the Swift pipeline: preprocessing + bf16 network only.
            let viaPIL = try await session.embed(images: [RGBImage(width: decoded.width, height: decoded.height, pixels: pil)])[0]
            assertClose(MLXArray(viaPIL, [1, 1024]), f["image_embeds_f32"]![i ..< i + 1], minCosine: 0.999, "e2e \(name) (PIL bytes)")
            // ImageIO's bytes: Apple's JPEG decoder differs from libjpeg-turbo (chroma upsampling),
            // and the model is input-sensitive: sub-LSB noise (σ = 0.5 levels) already moves the
            // *reference* embedding of these images to cosine 0.999 / 0.996. Measured 0.980 / 0.991;
            // retrieval is gated in testDemoRetrieval instead.
            let got = try await session.embed(images: [decoded])[0]
            assertClose(MLXArray(got, [1, 1024]), f["image_embeds_f32"]![i ..< i + 1], minCosine: 0.97, "e2e \(name) (ImageIO)")
        }
    }

    func testVideoFile() async throws {
        let f = try Fixtures.load("video")
        let session = try await loadSession()
        let frames = try await MediaLoader.video(Fixtures.directory.appending(path: "media/videos/video_02.mp4"))
        XCTAssertEqual(frames.count, 16)
        let reference = f["frames"]!
        XCTAssertEqual([frames[0].height, frames[0].width, 3], Array(reference.shape.dropFirst()))
        let ref = reference.asArray(UInt8.self)
        let ours = frames.flatMap(\.pixels)
        if ours.count == ref.count {
            let diffs = zip(ours, ref).map { abs(Int($0) - Int($1)) }
            print("[decode] video AVFoundation vs OpenCV: max \(diffs.max()!) mean \(Double(diffs.reduce(0, +)) / Double(diffs.count))")
        }
        // Reference frames through our preprocessing + model isolates decoding from the rest.
        let refFrames = (0 ..< 16).map { t in
            RGBImage(width: reference.dim(2), height: reference.dim(1), pixels: reference[t].asArray(UInt8.self))
        }
        let viaRefFrames = try await session.embed(videos: [refFrames])[0]
        assertClose(MLXArray(viaRefFrames, [1, 1024]), f["video_embeds_f32"]!, minCosine: 0.998, "e2e video (OpenCV frames)")
        let got = try await session.embed(videos: [frames])[0]
        assertClose(MLXArray(got, [1, 1024]), f["video_embeds_f32"]!, minCosine: 0.995, "e2e video (AVFoundation frames)")
    }

    /// The demo's retrieval set (27 images + 15 videos with descriptions): every asset decoded by
    /// MediaLoader and embedded in bf16 must rank like the reference (PIL / OpenCV, float32).
    func testDemoRetrieval() async throws {
        let f = try Fixtures.load("retrieval")
        let meta = try Fixtures.index()["retrieval"] as! [String: Any]
        let session = try await loadSession()
        let media = Fixtures.directory.appending(path: "media")
        let images = meta["images"] as! [String], videos = meta["videos"] as! [String]
        var assets: [[Float]] = try await session.embed(images: images.map { try MediaLoader.image(media.appending(path: $0)) })
        for v in videos { assets += try await session.embed(videos: [try await MediaLoader.video(media.appending(path: v))]) }
        let descriptions = try await session.embed(texts: meta["descriptions"] as! [String])
        let queries = try await session.embed(texts: meta["queries"] as! [String])
        let cities = try await session.embed(texts: meta["cities"] as! [String])

        func matrix(_ rows: [[Float]]) -> MLXArray { MLXArray(rows.flatMap { $0 }, [rows.count, rows[0].count]) }
        let refAssets = concatenated([f["images"]!, f["videos"]!], axis: 0)
        let n = refAssets.dim(0)
        // Per-asset cosine is bounded by decoding, not the port: the reference itself, fed the
        // ImageIO-decoded bytes, moves by the same amount (image_06 0.954, image_09 0.958,
        // image_00 0.981 vs PIL; measured 2026-12-05). Ranking agreement below is the gate.
        assertClose(matrix(assets), refAssets, minCosine: 0.93, "demo assets (MediaLoader, bf16)")
        let perAsset = (matrix(assets) * refAssets).sum(axis: 1).asArray(Float.self)
        for (i, cos) in perAsset.enumerated() where cos < 0.99 {
            print("[retrieval] low cosine \((images + videos)[i]): \(cos)")
        }

        let ours = matmul(matrix(descriptions), matrix(assets).T), ref = matmul(f["descriptions"]!, refAssets.T)
        let simDiff = MLX.abs(ours - ref)
        print("[retrieval] caption×asset cosine |Δ| max \(simDiff.max().item(Float.self)) mean \(simDiff.mean().item(Float.self))")
        let oursTop = argMax(ours, axis: 1).asArray(Int32.self), refTop = argMax(ref, axis: 1).asArray(Int32.self)
        let oursR1 = zip(oursTop, 0...).filter { $0 == $1 }.count, refR1 = zip(refTop, 0...).filter { $0 == $1 }.count
        print("[retrieval] caption→asset R@1 swift \(oursR1)/\(n) reference \(refR1)/\(n); top-1 agreement \(zip(oursTop, refTop).filter { $0 == $1 }.count)/\(n)")
        XCTAssertGreaterThanOrEqual(oursR1, refR1 - 1)
        XCTAssertGreaterThanOrEqual(zip(oursTop, refTop).filter { $0 == $1 }.count, n - 1)

        let q = argMax(matmul(matrix(queries), matrix(assets).T), axis: 1).asArray(Int32.self)
        let qRef = argMax(matmul(f["queries"]!, refAssets.T), axis: 1).asArray(Int32.self)
        XCTAssertEqual(q, qRef, "query top-1")

        let examples = (meta["classification_examples"] as! [String]).map { images.firstIndex(of: $0)! }
        let cls = argMax(matmul(matrix(examples.map { assets[$0] }), matrix(cities).T), axis: 1).asArray(Int32.self)
        let clsRef = argMax(matmul(refAssets[MLXArray(examples.map(Int32.init))], f["cities"]!.T), axis: 1).asArray(Int32.self)
        print("[retrieval] city classification swift \(cls) reference \(clsRef)")
        XCTAssertEqual(cls, clsRef, "city classification top-1")
    }

    func testEvenlySpacedIndicesMatchNumpy() {
        // np.linspace(0, 299, 16).round().astype(int)
        XCTAssertEqual(
            MediaLoader.evenlySpacedIndices(frameCount: 300, count: 16),
            [0, 20, 40, 60, 80, 100, 120, 140, 159, 179, 199, 219, 239, 259, 279, 299])
        XCTAssertEqual(MediaLoader.evenlySpacedIndices(frameCount: 5, count: 16).count, 16)
    }
}
