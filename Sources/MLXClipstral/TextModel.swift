// Copyright © 2026
//
// Port of `MistralContrastiveTextModel`: causal Mistral-style decoder stack, final RMSNorm,
// pooling at the first EOS token, linear projection.

import Foundation
import MLX
import MLXNN

final class ClipstralTextModel: Module {
    let eosTokenId: Int
    let headDim: Int
    let ropeTheta: Float

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [TransformerBlock]
    @ModuleInfo(key: "norm") var norm: ClipstralRMSNorm
    @ModuleInfo(key: "text_projection") var textProjection: Linear

    init(_ c: ClipstralConfiguration) {
        eosTokenId = c.eosTokenId
        headDim = c.textHeadDim
        ropeTheta = c.textRopeTheta
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.textVocabSize, dimensions: c.textDim)
        _layers.wrappedValue = (0 ..< c.textNumHiddenLayers).map { _ in
            TransformerBlock(
                dim: c.textDim, heads: c.textNumAttentionHeads, headDim: c.textHeadDim,
                hiddenDim: c.textIntermediateSize, eps: c.textNormEps)
        }
        _norm.wrappedValue = ClipstralRMSNorm(dimensions: c.textDim, eps: c.textNormEps)
        _textProjection.wrappedValue = Linear(c.textDim, c.projectionDim, bias: false)
        super.init()
    }

    /// - Parameters:
    ///   - inputIds: `[B, L]` int32; every row must contain `eosTokenId`.
    ///   - attentionMask: `[B, L]` (1 = token, 0 = right padding), or `nil` for unpadded rows.
    ///   - normalize: L2-normalize in float32 (`false` returns the raw projection, e.g. to average
    ///     prompt projections into class prototypes).
    func callAsFunction(_ inputIds: MLXArray, attentionMask: MLXArray?, normalize: Bool = true) -> MLXArray {
        let (b, l) = (inputIds.dim(0), inputIds.dim(1))
        var x = embedTokens(inputIds)
        let rope = RotaryTable.linear(dim: headDim, length: l, theta: ropeTheta)

        let positions = MLXArray(0 ..< l)
        var mask = (positions[0..., .newAxis] .>= positions[.newAxis, 0...])[.newAxis, .newAxis]  // [1,1,L,L]
        if let attentionMask {
            mask = mask .&& (attentionMask .!= 0)[0..., .newAxis, .newAxis, 0...]  // [B,1,L,L]
        }
        for layer in layers {
            x = layer(x, rope: rope, mask: mask)
        }
        x = norm(x)

        // First EOS per row.
        let eosIndex = argMax((inputIds .== Int32(eosTokenId)).asType(.int32), axis: -1)  // [B]
        let pooled = takeAlong(x, broadcast(eosIndex.reshaped(b, 1, 1), to: [b, 1, x.dim(2)]), axis: 1)
            .reshaped(b, x.dim(2))
        let embeds = textProjection(pooled)
        return normalize ? l2Normalize(embeds) : embeds
    }
}
