// Copyright © 2026
//
// clipstral — embed, search and classify text, images and videos with Mistral Multimodal Embed.

import ArgumentParser
import Foundation
import MLX
import MLXClipstral

@main
struct ClipstralCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "clipstral",
        abstract: "Text, image and video embeddings with Mistral Multimodal Embed (Clipstral) on MLX.",
        discussion: """
            ITEMs are file paths (images and videos are recognized by extension) or literal text \
            prefixed with "text:". Each item is embedded on its own into one shared 1024-d space.
            """,
        subcommands: [Embed.self, Search.self, Classify.self, Bench.self],
        defaultSubcommand: Search.self)
}

struct ModelOptions: ParsableArguments {
    @Option(help: "Checkpoint directory (overrides --repo).")
    var model: String?

    @Option(help: """
        Hugging Face repo, resolved through the hub cache (downloaded if missing). Also accepts MLX \
        conversions with the same keys, e.g. nativ-community/Mistral-Multimodal-Embed-1B-4bit.
        """)
    var repo: String = ClipstralModel.defaultRepo

    @Option(help: "Image fit: keep_ratio, squash or center_crop.")
    var transform: String = ImageTransform.keepRatio.rawValue

    @Option(help: "Image size in pixels (keep_ratio: longest side).")
    var size: Int = 448

    @Option(help: "Frames sampled per video.")
    var frames: Int = 16

    @Flag(help: "Run in float32 (reference precision; 2× memory, slower).")
    var float32 = false

    func session(towers: ClipstralTowers) async throws -> ClipstralSession {
        var config = ClipstralSessionConfiguration()
        config.directory = model.map { URL(filePath: $0) }
        config.repo = repo
        config.towers = towers
        guard let transform = ImageTransform(rawValue: transform) else {
            throw ValidationError("--transform must be keep_ratio, squash or center_crop")
        }
        config.imageTransform = transform
        config.imageSize = size
        config.dtype = float32 ? .float32 : nil
        return try await ClipstralSession.load(config)
    }
}

/// Decodes an ITEM: `text:…` or an image/video path.
func parseItem(_ item: String, frames: Int) async throws -> ClipstralInput {
    if item.hasPrefix("text:") { return .text(String(item.dropFirst(5))) }
    let url = URL(filePath: item)
    switch MediaLoader.kind(of: url) {
    case .image: return .image(try MediaLoader.image(url))
    case .video: return .video(try await MediaLoader.video(url, frameCount: frames))
    case nil: throw ValidationError("Unrecognized file type: \(item) (prefix literal text with \"text:\")")
    }
}

func towers(for items: [String]) -> ClipstralTowers {
    var t: ClipstralTowers = []
    if items.contains(where: { $0.hasPrefix("text:") }) { t.insert(.text) }
    if items.contains(where: { !$0.hasPrefix("text:") }) { t.insert(.vision) }
    return t
}

/// Prints to stderr (progress and per-item failures), keeping stdout for results.
func log(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

struct Embed: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Stream one JSON line per ITEM: {\"index\", \"item\", \"embedding\"}.",
        discussion: """
            Built for large jobs: items are decoded lazily, batched (texts by length, images by size), \
            and written as each batch finishes (completion order; use "index" to restore input order). \
            Failing items are reported on stderr and skipped. Read many items with --items-file (one \
            ITEM per line, "-" for stdin).
            """)

    @OptionGroup var options: ModelOptions
    @Option(help: "File with one ITEM per line (\"-\" for stdin).") var itemsFile: String?
    @Argument(help: "Items to embed.") var items: [String] = []

    func run() async throws {
        var all = items
        if let itemsFile {
            let text = itemsFile == "-"
                ? String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
                : try String(contentsOfFile: itemsFile, encoding: .utf8)
            all += text.split(whereSeparator: \.isNewline).map(String.init).filter { !$0.isEmpty }
        }
        guard !all.isEmpty else { throw ValidationError("No items: pass ITEMs or --items-file.") }

        let session = try await options.session(towers: towers(for: all))
        let frames = options.frames
        let total = all.count
        var done = 0, failed = 0
        let start = ContinuousClock.now
        try await session.embed(count: total, load: { [all] i in try await parseItem(all[i], frames: frames) }) { index, result in
            done += 1
            switch result {
            case .success(let vector):
                let json = try? JSONSerialization.data(withJSONObject: ["index": index, "item": all[index], "embedding": vector])
                if let json { print(String(decoding: json, as: UTF8.self)) }
            case .failure(let error):
                failed += 1
                log("error: item \(index) (\(all[index].prefix(80))): \(error.localizedDescription)")
            }
            if done % 100 == 0 || done == total {
                let seconds = (ContinuousClock.now - start) / .seconds(1)
                log(String(format: "embedded %d/%d (%d failed) · %.1f items/s", done, total, failed, Double(done) / seconds))
            }
        }
    }
}

struct Search: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Rank ITEMs by similarity to each query.")

    @OptionGroup var options: ModelOptions
    @Option(name: .shortAndLong, help: "A query ITEM, e.g. \"text:a gothic cathedral\" or a file. Repeatable.")
    var query: [String]
    @Option(help: "Show only the best N matches per query.") var top: Int?
    @Argument(help: "Items to rank.") var items: [String]

    func run() async throws {
        guard !query.isEmpty else { throw ValidationError("Pass at least one --query.") }
        let session = try await options.session(towers: towers(for: items + query))
        var inputs: [ClipstralInput] = []
        for item in query + items { inputs.append(try await parseItem(item, frames: options.frames)) }
        let vectors = try await session.embed(inputs)
        let queries = Array(vectors.prefix(query.count)), candidates = Array(vectors.dropFirst(query.count))
        for (q, qv) in zip(query, queries) {
            if query.count > 1 { print("\n\(q)") }
            let hits = ClipstralSession.rank(query: qv, candidates: candidates)
            for (rank, hit) in hits.prefix(top ?? hits.count).enumerated() {
                print(String(format: "%2d  %.4f  %@", rank + 1, hit.score, items[hit.index]))
            }
        }
    }
}

struct Classify: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Zero-shot classification of images or videos against text labels.",
        discussion: "Probabilities are softmax(exp(logit_scale) · cosine), the model's trained temperature.")

    @OptionGroup var options: ModelOptions
    @Option(help: "Comma-separated class names.") var labels: String
    @Option(help: "Prompt template; {} is replaced by the label.") var prompt: String = "a photo of {}"
    @Argument(help: "Image or video files.") var files: [String]

    func run() async throws {
        let names = labels.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        guard names.count >= 2 else { throw ValidationError("Pass at least two --labels.") }
        let session = try await options.session(towers: .all)
        let classes = try await session.embed(texts: names.map { prompt.replacingOccurrences(of: "{}", with: $0) })
        var inputs: [ClipstralInput] = []
        for file in files { inputs.append(try await parseItem(file, frames: options.frames)) }
        for (file, vector) in zip(files, try await session.embed(inputs)) {
            let probs = session.probabilities(query: vector, candidates: classes)
            let ranked = zip(names, probs).sorted { $0.1 > $1.1 }
            print("\(file): " + ranked.prefix(3).map { String(format: "%@ %.1f%%", $0.0, $0.1 * 100) }.joined(separator: ", "))
        }
    }
}

struct Bench: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Time text, image and video embedding, and check memory stays flat across runs.")

    @OptionGroup var options: ModelOptions
    @Option(help: "Timed iterations per case.") var iterations: Int = 20
    @Option(help: "Iterations of the memory (leak) loop.") var memoryIterations: Int = 30

    func run() async throws {
        let t0 = ContinuousClock.now
        let session = try await options.session(towers: .all)
        print(String(format: "load: %.2f s", (ContinuousClock.now - t0) / .seconds(1)))

        var rng = SystemRandomNumberGenerator()
        func noise(_ w: Int, _ h: Int) -> RGBImage {
            RGBImage(width: w, height: h, pixels: (0 ..< w * h * 3).map { _ in UInt8.random(in: 0 ... 255, using: &rng) })
        }
        let photo = noise(1024, 768)  // keep_ratio 448 → 448×336
        let frame = noise(640, 360)  // video keep_ratio 224 → 224×140
        let clip = Array(repeating: frame, count: options.frames)
        let query = "a statue in a sunny square"
        let caption = String(repeating: "A long, detailed caption of a busy street scene at dusk. ", count: 10)  // ≈130 tok

        // Forward-only cases (inputs prepared once), synchronized with eval.
        let cases: [(String, [ClipstralInput])] = [
            ("text query ×1", [.text(query)]),
            ("text query ×64", Array(repeating: .text(query), count: 64)),
            ("text 130 tok ×16", Array(repeating: .text(caption), count: 16)),
            ("image 1024×768 ×1", [.image(photo)]),
            ("image 1024×768 ×8", Array(repeating: .image(photo), count: 8)),
            ("video 16×640×360 ×1", [.video(clip)]),
        ]
        print("\ncase                  preprocess ms  forward ms  per-item ms")
        func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
        for (name, inputs) in cases {
            _ = try session.forward(inputs.map { try session.prepare($0) }).asArray(Float.self)  // warm-up
            var prep: [Double] = [], forward: [Double] = []
            for _ in 0 ..< iterations {
                let a = ContinuousClock.now
                let prepared = try inputs.map { try session.prepare($0) }
                let b = ContinuousClock.now
                eval(try session.forward(prepared))
                let c = ContinuousClock.now
                prep.append((b - a) / .milliseconds(1))
                forward.append((c - b) / .milliseconds(1))
            }
            print(name.padding(toLength: 22, withPad: " ", startingAt: 0)
                + String(format: " %13.2f  %10.2f  %11.2f", median(prep), median(forward),
                         (median(prep) + median(forward)) / Double(inputs.count)))
        }

        // Streaming throughput (lazy load, batching, overlapped preprocessing).
        let captions = (0 ..< 2000).map { "caption \($0): " + String(repeating: "a scenic view ", count: 1 + $0 % 20) }
        let streams: [(String, Int, ClipstralSession.InputLoader)] = [
            ("2000 texts, mixed length", 2000, { .text(captions[$0]) }),
            ("256 images 1024×768", 256, { _ in .image(photo) }),
            ("16 videos ×16 frames", 16, { _ in .video(clip) }),
        ]
        print("\nstreaming                 items/s   total s")
        for (name, count, load) in streams {
            let start = ContinuousClock.now
            var ok = 0
            try await session.embed(count: count, load: load) { _, result in if case .success = result { ok += 1 } }
            let seconds = (ContinuousClock.now - start) / .seconds(1)
            precondition(ok == count, "\(count - ok) inputs failed")
            print(name.padding(toLength: 25, withPad: " ", startingAt: 0) + String(format: " %7.1f  %8.2f", Double(count) / seconds, seconds))
        }

        // Leak check: flat activeMemory across repeated mixed runs = no retained arrays.
        print("\nmemory loop (MB)   active    cache     peak")
        let mixed: [ClipstralInput] = [.text(query), .text(caption), .image(photo), .image(noise(800, 1200)), .video(clip)]
        Memory.peakMemory = 0
        for i in 0 ..< memoryIterations {
            _ = try await session.embed(mixed)
            if i == 0 || (i + 1) % 10 == 0 {
                func mb(_ b: Int) -> String { String(format: "%8.0f", Double(b) / 1_048_576) }
                print("iter \(String(i + 1).padding(toLength: 4, withPad: " ", startingAt: 0))      "
                    + "\(mb(Memory.activeMemory)) \(mb(Memory.cacheMemory)) \(mb(Memory.peakMemory))")
            }
        }
    }
}
