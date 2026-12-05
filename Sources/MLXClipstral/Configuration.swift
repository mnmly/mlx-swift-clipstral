// Copyright © 2026
//
// Port of `configuration_mistral_contrastive.MistralContrastiveConfig` (config.json).

import Foundation
import MLX

/// Hyperparameters of the Clipstral dual encoder, decoded from the checkpoint's `config.json`.
public struct ClipstralConfiguration: Codable, Sendable {
    /// Shared embedding width (1024).
    public var projectionDim: Int
    /// Token id the text embedding is read from (`</s>`).
    public var eosTokenId: Int

    public var textDim: Int
    public var textHeadDim: Int
    public var textIntermediateSize: Int
    public var textNormEps: Float
    public var textNumAttentionHeads: Int
    public var textNumHiddenLayers: Int
    public var textRopeTheta: Float
    public var textVocabSize: Int

    public var numChannels: Int
    public var patchSize: Int
    public var spatialMergeSize: Int
    public var lnPre: Bool
    public var visionDim: Int
    public var visionHeadDim: Int
    public var visionIntermediateSize: Int
    public var visionNormEps: Float
    public var visionNumAttentionHeads: Int
    public var visionNumHiddenLayers: Int
    public var visionRopeTheta: Float

    public var temporalMlpRatio: Float
    public var temporalNumAttentionHeads: Int
    /// 0 for checkpoints without a video encoder.
    public var temporalNumHiddenLayers: Int
    public var temporalRopeTheta: Float

    public var logitScaleInit: Float

    /// Present in MLX quantized conversions (e.g. nativ-community's 4/5/6/8-bit, mxfp4/8, nvfp4).
    public var quantization: Quantization?

    /// `config.json` `quantization`: applies to every module the checkpoint ships `.scales` for.
    public struct Quantization: Codable, Sendable {
        /// Weights per scale (64 affine, 32 mx-fp, 16 nv-fp).
        public var groupSize: Int
        /// Bits per weight.
        public var bits: Int
        /// `affine` (default), `mxfp4`, `mxfp8` or `nvfp4`.
        public var mode: QuantizationMode

        enum CodingKeys: String, CodingKey {
            case groupSize = "group_size"
            case bits, mode
        }

        public init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            groupSize = try c.decode(Int.self, forKey: .groupSize)
            bits = try c.decode(Int.self, forKey: .bits)
            mode = try c.decodeIfPresent(QuantizationMode.self, forKey: .mode) ?? .affine
        }
    }

    enum CodingKeys: String, CodingKey {
        case projectionDim = "projection_dim"
        case eosTokenId = "eos_token_id"
        case textDim = "text_dim"
        case textHeadDim = "text_head_dim"
        case textIntermediateSize = "text_intermediate_size"
        case textNormEps = "text_norm_eps"
        case textNumAttentionHeads = "text_num_attention_heads"
        case textNumHiddenLayers = "text_num_hidden_layers"
        case textRopeTheta = "text_rope_theta"
        case textVocabSize = "text_vocab_size"
        case numChannels = "num_channels"
        case patchSize = "patch_size"
        case spatialMergeSize = "spatial_merge_size"
        case lnPre = "ln_pre"
        case visionDim = "vision_dim"
        case visionHeadDim = "vision_head_dim"
        case visionIntermediateSize = "vision_intermediate_size"
        case visionNormEps = "vision_norm_eps"
        case visionNumAttentionHeads = "vision_num_attention_heads"
        case visionNumHiddenLayers = "vision_num_hidden_layers"
        case visionRopeTheta = "vision_rope_theta"
        case temporalMlpRatio = "temporal_mlp_ratio"
        case temporalNumAttentionHeads = "temporal_num_attention_heads"
        case temporalNumHiddenLayers = "temporal_num_hidden_layers"
        case temporalRopeTheta = "temporal_rope_theta"
        case logitScaleInit = "logit_scale_init"
        case quantization
    }

    /// Image sides must be multiples of this (`patchSize · spatialMergeSize` = 28).
    public var gridUnit: Int { patchSize * spatialMergeSize }
}
