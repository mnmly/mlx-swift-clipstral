// Copyright © 2026

import Foundation
import MLX

/// One item to embed. Each input is embedded on its own (no joint text+image encoding).
public enum ClipstralInput: Sendable {
    case text(String)
    case image(RGBImage)
    /// Frames in temporal order (16 evenly spaced frames upstream; see ``MediaLoader/video(_:frameCount:)``).
    case video([RGBImage])
}

/// All knobs for a session. The defaults reproduce the upstream processor and model card.
public struct ClipstralSessionConfiguration: Sendable {
    /// Hugging Face repo, resolved through the hub cache (downloaded if missing).
    public var repo: String = ClipstralModel.defaultRepo
    /// Explicit checkpoint directory; overrides ``repo``.
    public var directory: URL?
    /// Towers to load: a text-only search index can skip the 459M-parameter vision side.
    public var towers: ClipstralTowers = .all
    /// Weight dtype override (`nil` keeps the checkpoint's bfloat16).
    public var dtype: DType?

    /// Image fit mode and size (`preprocessor_config.json`: keep_ratio at 448).
    public var imageTransform: ImageTransform = .keepRatio
    /// Target image side in pixels (the longest side for ``ImageTransform/keepRatio``).
    public var imageSize = 448
    /// Video frames: keep_ratio at 224, as `MistralContrastiveVideoProcessor`.
    public var videoSize = 224
    /// Truncate texts longer than this many tokens (keeping `</s>`); `nil` = no limit, as upstream.
    public var maxTextTokens: Int?

    /// Most texts per forward pass.
    public var textBatchSize = 64
    /// Most padded positions per text forward pass (`texts × longest`).
    public var maxBatchTokens = 16_384
    /// Most same-sized images per forward pass.
    public var imageBatchSize = 16
    /// Inputs loaded and preprocessed ahead of the GPU in ``ClipstralSession/embed(count:load:onResult:)``.
    public var lookahead = 128
    /// Concurrent loads + preprocessing (`nil` = active processor count).
    public var parallelism: Int?
    /// Bound on MLX's reusable buffer cache in bytes (`nil` = MLX default, which grows with every
    /// new input shape).
    public var cacheLimit: Int? = 1 << 30

    /// The defaults.
    public init() {}
}

/// Loads Clipstral once and embeds text, images and videos into one 1024-d space.
///
/// The shared driver behind the `clipstral` CLI and any app frontend: it owns the model, the
/// tokenizer, preprocessing and batching, and takes *materialized* media (``RGBImage``, decoded
/// frames), never paths. Frontends decode files with ``MediaLoader`` after establishing any sandbox
/// access they need. Every embedding is an L2-normalized `[Float]`, so ``similarity(_:_:)`` is a
/// cosine.
///
/// `@unchecked Sendable`: one driver at a time (a CLI's main task or an app's single worker task).
/// Do not call `embed` concurrently from two tasks.
public final class ClipstralSession: @unchecked Sendable {
    /// The settings the session was loaded with.
    public let configuration: ClipstralSessionConfiguration
    /// The loaded network.
    public let model: ClipstralModel
    /// Tokenizer for text inputs.
    public let text: TextProcessor
    /// Preprocessing for images.
    public let image: ImageProcessor
    /// Preprocessing for video frames.
    public let video: ImageProcessor

    /// Embedding width (1024).
    public var dimension: Int { model.configuration.projectionDim }

    private init(configuration: ClipstralSessionConfiguration, model: ClipstralModel, text: TextProcessor) throws {
        self.configuration = configuration
        self.model = model
        self.text = text
        self.image = ImageProcessor(transform: configuration.imageTransform, size: configuration.imageSize)
        self.video = ImageProcessor(transform: .keepRatio, size: configuration.videoSize)
        try image.validate()
        try video.validate()
    }

    /// Resolves the checkpoint (downloading it on first use), loads weights and the tokenizer.
    public static func load(_ configuration: ClipstralSessionConfiguration = .init()) async throws -> ClipstralSession {
        if let limit = configuration.cacheLimit { Memory.cacheLimit = limit }
        let directory: URL
        if let explicit = configuration.directory {
            directory = explicit
        } else {
            directory = try await resolveModelDirectory(repo: configuration.repo)
        }
        let model = try ClipstralModel.load(directory: directory, towers: configuration.towers, dtype: configuration.dtype)
        let text = try await TextProcessor.load(directory: directory, eosTokenId: model.configuration.eosTokenId)
        return try ClipstralSession(configuration: configuration, model: model, text: text)
    }

    // MARK: - Preparation (CPU, thread-safe)

    /// An input after tokenization / preprocessing, ready to batch.
    public enum PreparedInput: Sendable {
        /// Token ids with `<s>` and `</s>`.
        case text([Int])
        /// Normalized pixels of one image.
        case image(PixelValues)
        /// Normalized pixels of each frame, all the same size.
        case video([PixelValues])

        var byteCount: Int {
            switch self {
            case .text(let ids): ids.count * 4
            case .image(let p): p.values.count * 4
            case .video(let frames): frames.reduce(0) { $0 + $1.values.count * 4 }
            }
        }
    }

    /// Tokenizes or preprocesses one input (pure CPU; safe to call concurrently).
    public func prepare(_ input: ClipstralInput) throws -> PreparedInput {
        switch input {
        case .text(let string):
            return .text(text.encode(string, maxTokens: configuration.maxTextTokens))
        case .image(let rgb):
            return .image(image(rgb))
        case .video(let frames):
            guard !frames.isEmpty else { throw ClipstralError.invalidInput("video has no frames") }
            let processed = frames.map { video($0) }
            guard Set(processed.map { [$0.height, $0.width] }).count == 1 else {
                throw ClipstralError.invalidInput("all frames of a video must have the same size")
            }
            return .video(processed)
        }
    }

    // MARK: - Embedding

    /// Embeds `inputs`, returning one unit vector per input in input order.
    public func embed(_ inputs: [ClipstralInput]) async throws -> [[Float]] {
        var out = [Result<[Float], any Error>?](repeating: nil, count: inputs.count)
        try await embed(count: inputs.count, load: { inputs[$0] }) { out[$0] = $1 }
        return try out.map { try $0!.get() }
    }

    /// Embeds texts (queries, captions, class prompts).
    public func embed(texts: [String]) async throws -> [[Float]] {
        try await embed(texts.map { .text($0) })
    }

    /// Embeds images.
    public func embed(images: [RGBImage]) async throws -> [[Float]] {
        try await embed(images.map { .image($0) })
    }

    /// Embeds videos, each given as its frames in temporal order.
    public func embed(videos: [[RGBImage]]) async throws -> [[Float]] {
        try await embed(videos.map { .video($0) })
    }

    /// Loads one input on demand; called concurrently, roughly one lookahead window ahead of the GPU.
    public typealias InputLoader = @Sendable (_ index: Int) async throws -> ClipstralInput

    /// Embeds `count` inputs produced lazily by `load`, streaming results as batches finish.
    ///
    /// Built for indexing large collections: only a lookahead window is decoded in memory, CPU
    /// loading/preprocessing of the next window overlaps GPU work on the current one, inputs are
    /// batched by modality (texts by length, images by size), and a failing input is reported for
    /// its index without stopping the run.
    ///
    /// - Parameters:
    ///   - count: Number of inputs; `load` is called once for each index in `0 ..< count`.
    ///   - load: Produces input `index` (e.g. decodes a file with ``MediaLoader``).
    ///   - onResult: Called once per index, in completion order, with the unit vector or the error.
    /// - Throws: `CancellationError` if the calling task is cancelled.
    public func embed(
        count: Int, load: @escaping InputLoader,
        onResult: (_ index: Int, _ result: Result<[Float], any Error>) -> Void
    ) async throws {
        let window = max(1, configuration.lookahead)
        let parallelism = configuration.parallelism ?? ProcessInfo.processInfo.activeProcessorCount
        func startWindow(_ start: Int) -> Task<[(Int, Result<PreparedInput, any Error>)], Never>? {
            guard start < count else { return nil }
            let range = start ..< min(start + window, count)
            return Task.detached(priority: .userInitiated) { [self] in
                await loadWindow(range, parallelism: parallelism, load: load)
            }
        }

        var start = 0
        var next = startWindow(start)
        var pending: (indices: [Int], embeddings: MLXArray)?
        while let current = next {
            let loaded = await current.value
            start += window
            next = startWindow(start)  // prefetch while this window runs on the GPU

            var ready: [(Int, PreparedInput)] = []
            for (index, result) in loaded {
                switch result {
                case .success(let item): ready.append((index, item))
                case .failure(let error): onResult(index, .failure(error))
                }
            }
            for batch in pack(ready) {
                try Task.checkCancellation()
                do {
                    let embeddings = try forward(batch.map(\.1))
                    asyncEval(embeddings)
                    if let pending { deliver(pending, onResult) }
                    pending = (batch.map(\.0), embeddings)
                } catch {
                    for (index, _) in batch { onResult(index, .failure(error)) }
                }
            }
        }
        if let pending { deliver(pending, onResult) }
    }

    /// One forward pass over a homogeneous batch of prepared inputs: all texts, same-sized images,
    /// or videos (each clip encoded on its own). Returns lazy `[N, 1024]` unit vectors.
    ///
    /// Lower-level than ``embed(_:)``, which batches mixed inputs for you; useful for timing.
    ///
    /// - Parameter batch: Inputs from ``prepare(_:)``, all of the same kind (and size, for images).
    public func forward(_ batch: [PreparedInput]) throws -> MLXArray {
        switch batch.first {
        case .text:
            let ids = batch.compactMap { if case .text(let ids) = $0 { ids } else { nil } }
            let b = text.batch(ids)
            let padded = ids.contains { $0.count != b.length }
            return try model.textEmbeddings(
                inputIds: b.inputIdsArray, attentionMask: padded ? b.attentionMaskArray : nil)
        case .image:
            let images = batch.compactMap { if case .image(let p) = $0 { p } else { nil } }
            let first = images[0]
            var values: [Float] = []
            values.reserveCapacity(images.count * first.values.count)
            for p in images { values += p.values }
            return try model.imageEmbeddings(MLXArray(values, [images.count, first.height, first.width, 3]))
        case .video:
            let clips = batch.compactMap { input -> MLXArray? in
                guard case .video(let frames) = input else { return nil }
                let f = frames[0]
                return MLXArray(frames.flatMap(\.values), [frames.count, f.height, f.width, 3])
            }
            return try model.videoEmbeddings(clips)
        case nil:
            throw ClipstralError.invalidInput("empty batch")
        }
    }

    /// Homogeneous batches within the configured budgets, similar inputs together.
    func pack(_ items: [(Int, PreparedInput)]) -> [[(Int, PreparedInput)]] {
        let c = configuration
        var texts: [(Int, PreparedInput, Int)] = []
        var images: [[Int]: [(Int, PreparedInput)]] = [:]
        var imageOrder: [[Int]] = []
        var batches: [[(Int, PreparedInput)]] = []
        for item in items {
            switch item.1 {
            case .text(let ids): texts.append((item.0, item.1, ids.count))
            case .image(let p):
                let key = [p.height, p.width]
                if images[key] == nil { imageOrder.append(key) }
                images[key, default: []].append(item)
            case .video: batches.append([item])
            }
        }
        texts.sort { $0.2 < $1.2 }
        var batch: [(Int, PreparedInput)] = []
        var longest = 0
        for (index, input, length) in texts {
            let fits = batch.count < c.textBatchSize && (batch.count + 1) * max(longest, length) <= c.maxBatchTokens
            if !fits, !batch.isEmpty {
                batches.append(batch)
                batch = []
                longest = 0
            }
            batch.append((index, input))
            longest = max(longest, length)
        }
        if !batch.isEmpty { batches.append(batch) }
        for key in imageOrder {
            let group = images[key]!
            for start in stride(from: 0, to: group.count, by: max(1, c.imageBatchSize)) {
                batches.append(Array(group[start ..< min(start + c.imageBatchSize, group.count)]))
            }
        }
        return batches
    }

    private func loadWindow(
        _ range: Range<Int>, parallelism: Int, load: @escaping InputLoader
    ) async -> [(Int, Result<PreparedInput, any Error>)] {
        var results: [(Int, Result<PreparedInput, any Error>)] = []
        var next = range.lowerBound
        while next < range.upperBound {
            let chunk = next ..< min(next + max(1, parallelism), range.upperBound)
            next = chunk.upperBound
            await withTaskGroup(of: (Int, Result<PreparedInput, any Error>).self) { group in
                for index in chunk {
                    group.addTask { [self] in
                        do { return (index, .success(try prepare(try await load(index)))) }
                        catch { return (index, .failure(error)) }
                    }
                }
                for await result in group { results.append(result) }
            }
        }
        return results
    }

    private func deliver(
        _ batch: (indices: [Int], embeddings: MLXArray), _ onResult: (Int, Result<[Float], any Error>) -> Void
    ) {
        let d = batch.embeddings.dim(1)
        let flat = batch.embeddings.asArray(Float.self)
        for (row, index) in batch.indices.enumerated() {
            onResult(index, .success(Array(flat[(row * d) ..< ((row + 1) * d)])))
        }
    }

    // MARK: - Zero-shot helpers

    /// A class prototype from several prompts: raw text projections averaged, then L2-normalized,
    /// as the upstream zero-shot evaluator builds them.
    public func prototype(prompts: [String]) throws -> [Float] {
        guard !prompts.isEmpty else { throw ClipstralError.invalidInput("no prompts") }
        let b = text.batch(prompts.map { text.encode($0, maxTokens: configuration.maxTextTokens) })
        let raw = try model.textEmbeddings(
            inputIds: b.inputIdsArray, attentionMask: b.attentionMaskArray, normalize: false)
        return l2Normalize(raw.asType(.float32).mean(axis: 0)).asArray(Float.self)
    }

    /// Releases MLX's cached buffers (call between large jobs).
    public func clearCache() { Memory.clearCache() }

    /// Dot product of two unit vectors (their cosine similarity).
    public static func similarity(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
    }

    /// Candidate indices sorted by descending similarity to `query`.
    public static func rank(query: [Float], candidates: [[Float]]) -> [(index: Int, score: Float)] {
        candidates.enumerated().map { ($0.offset, similarity(query, $0.element)) }.sorted { $0.score > $1.score }
    }

    /// Softmax over `temperature · cosine`, the model's calibrated zero-shot probabilities.
    public func probabilities(query: [Float], candidates: [[Float]]) -> [Float] {
        let t = model.temperature
        let logits = candidates.map { t * Self.similarity(query, $0) }
        let m = logits.max() ?? 0
        let e = logits.map { Foundation.exp($0 - m) }
        let s = e.reduce(0, +)
        return e.map { $0 / s }
    }
}
