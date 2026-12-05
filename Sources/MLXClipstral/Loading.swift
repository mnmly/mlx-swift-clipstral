// Copyright © 2026

import Foundation
import Hub
import MLX
import MLXNN

extension ClipstralModel {
    /// Hugging Face repo of the official checkpoint (PyTorch layout, bfloat16; loaded as-is).
    public static let defaultRepo = "mistralai/Mistral-Multimodal-Embed-1B"
    /// Revision this port was verified against.
    public static let verifiedRevision = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"

    /// Loads `config.json` + `*.safetensors` from a checkpoint directory.
    ///
    /// Accepts the official PyTorch-layout checkpoint and MLX conversions with the same key names
    /// (already-NHWC patch conv), including quantized ones: when `config.json` has `quantization`,
    /// every module the checkpoint ships `.scales` for becomes a quantized layer before loading.
    ///
    /// - Parameters:
    ///   - directory: The model snapshot.
    ///   - towers: Towers to build; the others' weights are skipped.
    ///   - dtype: Cast floating-point weights to this dtype, or `nil` to keep the checkpoint's
    ///     bfloat16. `.float32` reproduces the reference's CPU precision (2× memory, slower).
    public static func load(
        directory: URL, towers: ClipstralTowers = .all, dtype: DType? = nil
    ) throws -> ClipstralModel {
        let config = try JSONDecoder().decode(
            ClipstralConfiguration.self, from: Data(contentsOf: directory.appending(path: "config.json")))
        let model = ClipstralModel(config, towers: towers)

        var weights: [String: MLXArray] = [:]
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        for file in files {
            try weights.merge(MLX.loadArrays(url: file)) { a, _ in a }
        }
        weights = model.sanitize(weights)
        if let q = config.quantization {
            quantize(model: model) { path, module in
                weights["\(path).scales"] != nil ? (q.groupSize, q.bits, q.mode) : nil
            }
        }
        if let dtype {
            // Packed weights are integer and untouched; mx/nv-fp scales are uint8 and untouched too.
            weights = weights.mapValues { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
        }
        // `logit_scale` stays float32, as upstream keeps it.
        if let scale = weights["logit_scale"] { weights["logit_scale"] = scale.asType(.float32) }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return model
    }
}

/// Newest complete snapshot of `repo` in the Hugging Face hub cache
/// (`$HF_HUB_CACHE`, `$HF_HOME/hub` or `~/.cache/huggingface/hub`), downloading it there if missing.
public func resolveModelDirectory(repo: String = ClipstralModel.defaultRepo) async throws -> URL {
    let env = ProcessInfo.processInfo.environment
    let hubCache = env["HF_HUB_CACHE"].map { URL(filePath: $0) }
        ?? env["HF_HOME"].map { URL(filePath: $0).appending(path: "hub") }
        ?? URL(filePath: NSHomeDirectory()).appending(path: ".cache/huggingface/hub")
    // Hub folder names keep the repo's case; match case-insensitively (the repo id is often
    // written in lowercase).
    let wanted = "models--\(repo.replacingOccurrences(of: "/", with: "--"))".lowercased()
    let repoDirs = ((try? FileManager.default.contentsOfDirectory(at: hubCache, includingPropertiesForKeys: nil)) ?? [])
        .filter { $0.lastPathComponent.lowercased() == wanted }
    let candidates = repoDirs.flatMap {
        (try? FileManager.default.contentsOfDirectory(
            at: $0.appending(path: "snapshots"), includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    }
    let complete = candidates.filter { snapshot in
        ["config.json", "tokenizer.json", "model.safetensors"].allSatisfy { name in
            FileManager.default.fileExists(atPath: snapshot.appending(path: name).path())
        }
    }
    func modified(_ url: URL) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }
    if let newest = complete.max(by: { modified($0) < modified($1) }) { return newest }

    return try await HubApi(downloadBase: hubCache).snapshot(
        from: repo, matching: ["*.json", "*.safetensors"])
}
