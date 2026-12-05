// Copyright © 2026
//
// Port of `MistralContrastiveModel`: text, image and video entry points, all returning
// L2-normalized float32 embeddings in one shared space.

import Foundation
import MLX
import MLXNN

/// Which towers to build and load. Dropped towers' weights are never materialized.
public struct ClipstralTowers: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    /// The text tower (783M parameters).
    public static let text = ClipstralTowers(rawValue: 1 << 0)
    /// The ViT plus the temporal encoder (459M parameters), for images and video.
    public static let vision = ClipstralTowers(rawValue: 1 << 1)
    /// Both towers.
    public static let all: ClipstralTowers = [.text, .vision]
}

/// Errors from the model and session.
public enum ClipstralError: LocalizedError {
    /// The call needs a tower the model was loaded without (see ``ClipstralTowers``).
    case towerNotLoaded(String)
    /// The input is malformed (empty batch, wrong shape, bad configuration).
    case invalidInput(String)

    public var errorDescription: String? {
        switch self {
        case .towerNotLoaded(let tower): "The \(tower) tower was not loaded."
        case .invalidInput(let message): message
        }
    }
}

/// The Clipstral dual encoder (Mistral Multimodal Embed).
///
/// Inputs are already tokenized / preprocessed; see ``ClipstralSession`` for the end-to-end API.
/// Every method returns `[N, 1024]` float32 unit vectors, so a dot product is a cosine similarity.
public final class ClipstralModel: Module {
    /// Hyperparameters from `config.json`.
    public let configuration: ClipstralConfiguration
    /// The towers that were built and loaded.
    public let towers: ClipstralTowers

    @ModuleInfo(key: "text_model") var textModel: ClipstralTextModel?
    @ModuleInfo(key: "vision_model") var visionModel: ClipstralVisionModel?
    @ModuleInfo(key: "temporal_encoder") var temporalEncoder: TemporalTokenEncoder?
    @ParameterInfo(key: "logit_scale") var logitScale: MLXArray

    /// Builds an unloaded model; use ``load(directory:towers:dtype:)`` to read a checkpoint.
    ///
    /// - Parameters:
    ///   - configuration: Hyperparameters.
    ///   - towers: Towers to build.
    public init(_ configuration: ClipstralConfiguration, towers: ClipstralTowers = .all) {
        self.configuration = configuration
        self.towers = towers
        _textModel.wrappedValue = towers.contains(.text) ? ClipstralTextModel(configuration) : nil
        _visionModel.wrappedValue = towers.contains(.vision) ? ClipstralVisionModel(configuration) : nil
        _temporalEncoder.wrappedValue =
            towers.contains(.vision) && configuration.temporalNumHiddenLayers > 0
            ? TemporalTokenEncoder(configuration) : nil
        _logitScale.wrappedValue = MLXArray([configuration.logitScaleInit])
        super.init()
    }

    /// The trained CLIP temperature, `exp(logit_scale)`, for turning cosines into logits.
    public var temperature: Float { MLX.exp(logitScale).item(Float.self) }

    /// Whether the checkpoint has a temporal encoder (video support).
    public var supportsVideo: Bool { temporalEncoder != nil }

    /// Text embeddings (`get_text_features`).
    ///
    /// - Parameters:
    ///   - inputIds: `[B, L]` token ids, right-padded; each row must contain the EOS token.
    ///   - attentionMask: `[B, L]`, 1 for tokens and 0 for padding; `nil` when no row is padded.
    ///   - normalize: `false` returns the raw projection (e.g. to average several prompt
    ///     projections into a class prototype before normalizing).
    public func textEmbeddings(inputIds: MLXArray, attentionMask: MLXArray? = nil, normalize: Bool = true) throws
        -> MLXArray
    {
        guard let textModel else { throw ClipstralError.towerNotLoaded("text") }
        return textModel(inputIds.asType(.int32), attentionMask: attentionMask, normalize: normalize)
    }

    /// Image embeddings for a batch of same-sized images (dense path).
    ///
    /// - Parameter pixelValues: `[B, H, W, 3]` normalized pixels; `H` and `W` multiples of 28.
    public func imageEmbeddings(_ pixelValues: MLXArray) throws -> MLXArray {
        guard let visionModel else { throw ClipstralError.towerNotLoaded("vision") }
        return visionModel(pixelValues)
    }

    /// Image embeddings for images of any (per-image) size, in input order.
    ///
    /// Same-sized images are batched together, as upstream `forward_packed`, which is exactly the
    /// block-diagonal attention of the packed reference.
    ///
    /// - Parameter images: `[H, W, 3]` (or `[1, H, W, 3]`) normalized pixels.
    public func imageEmbeddings(_ images: [MLXArray]) throws -> MLXArray {
        guard !images.isEmpty else { throw ClipstralError.invalidInput("no images") }
        let images = images.map { $0.ndim == 3 ? $0.expandedDimensions(axis: 0) : $0 }
        var groups: [[Int]: [Int]] = [:]
        var order: [[Int]] = []
        for (i, image) in images.enumerated() {
            let key = [image.dim(1), image.dim(2)]
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(i)
        }
        var rows = [MLXArray?](repeating: nil, count: images.count)
        for key in order {
            let indices = groups[key]!
            let batch = try imageEmbeddings(concatenated(indices.map { images[$0] }, axis: 0))
            for (j, i) in indices.enumerated() { rows[i] = batch[j] }
        }
        return stacked(rows.map { $0! }, axis: 0)
    }

    /// Video embeddings, one per clip (`get_video_features`).
    ///
    /// - Parameter clips: Each `[T, H, W, 3]` normalized frames, in temporal order.
    public func videoEmbeddings(_ clips: [MLXArray]) throws -> MLXArray {
        guard let visionModel else { throw ClipstralError.towerNotLoaded("vision") }
        guard let temporalEncoder else { throw ClipstralError.towerNotLoaded("temporal") }
        guard !clips.isEmpty else { throw ClipstralError.invalidInput("no videos") }
        let pooled = try clips.map { frames in
            guard frames.ndim == 4, frames.dim(0) > 0 else {
                throw ClipstralError.invalidInput("each video must be [T, H, W, 3] with T > 0, got \(frames.shape)")
            }
            let (tokens, gh, gw) = visionModel.encodePatches(frames)
            let x = visionModel.contrastivePreNorm(temporalEncoder(tokens, gridH: gh, gridW: gw))
            return x.max(axis: 0)
        }
        return l2Normalize(visionModel.visualProjection(stacked(pooled, axis: 0)))
    }

    /// Maps checkpoint keys/layouts to this module tree: PyTorch OIHW patch conv → OHWI, and drops
    /// weights of towers that weren't built.
    func sanitize(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in weights {
            if key.hasPrefix("text_model."), textModel == nil { continue }
            if key.hasPrefix("vision_model."), visionModel == nil { continue }
            if key.hasPrefix("temporal_encoder."), temporalEncoder == nil { continue }
            if key == "vision_model.patch_conv.weight", value.ndim == 4, value.dim(1) == configuration.numChannels {
                out[key] = value.transposed(0, 2, 3, 1)
            } else {
                out[key] = value
            }
        }
        return out
    }
}
