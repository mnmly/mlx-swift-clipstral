// Copyright © 2026
//
// Port of `MistralContrastiveVisionModel` + `PatchMerger`: 14-px patch conv, RMSNorm, 24
// bidirectional 2D-RoPE blocks, `pre_mm_projector_norm`, 2×2 patch merge, `contrastive_pre_norm`,
// amax over tokens, linear projection. Pixels are NHWC (`[B, H, W, 3]`).

import Foundation
import MLX
import MLXNN

final class PatchMerger: Module {
    let mergeSize: Int
    @ModuleInfo(key: "merging_layer") var mergingLayer: Linear

    init(dim: Int, mergeSize: Int) {
        self.mergeSize = mergeSize
        _mergingLayer.wrappedValue = Linear(dim * mergeSize * mergeSize, dim, bias: false)
        super.init()
    }

    /// `[B, gh·gw, D]` → `[B, (gh/s)·(gw/s), D]`. Features are concatenated in `F.unfold` order:
    /// channel-major, then kernel row, then kernel column.
    func callAsFunction(_ x: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        let (b, d, s) = (x.dim(0), x.dim(2), mergeSize)
        let windows = x.reshaped(b, gridH / s, s, gridW / s, s, d)
            .transposed(0, 1, 3, 5, 2, 4)  // [B, gh/s, gw/s, D, kh, kw]
            .reshaped(b, (gridH / s) * (gridW / s), d * s * s)
        return mergingLayer(windows)
    }
}

final class ClipstralVisionModel: Module {
    let patchSize: Int
    let headDim: Int
    let ropeTheta: Float
    let mergeSize: Int

    @ModuleInfo(key: "patch_conv") var patchConv: Conv2d
    @ModuleInfo(key: "ln_pre") var lnPre: ClipstralRMSNorm?
    @ModuleInfo(key: "layers") var layers: [TransformerBlock]
    @ModuleInfo(key: "pre_mm_projector_norm") var preMMProjectorNorm: ClipstralRMSNorm
    @ModuleInfo(key: "patch_merger") var patchMerger: PatchMerger
    @ModuleInfo(key: "contrastive_pre_norm") var contrastivePreNorm: ClipstralRMSNorm
    @ModuleInfo(key: "visual_projection") var visualProjection: Linear

    init(_ c: ClipstralConfiguration) {
        patchSize = c.patchSize
        headDim = c.visionHeadDim
        ropeTheta = c.visionRopeTheta
        mergeSize = c.spatialMergeSize
        _patchConv.wrappedValue = Conv2d(
            inputChannels: c.numChannels, outputChannels: c.visionDim,
            kernelSize: .init(c.patchSize), stride: .init(c.patchSize), bias: false)
        _lnPre.wrappedValue = c.lnPre ? ClipstralRMSNorm(dimensions: c.visionDim, eps: c.visionNormEps) : nil
        _layers.wrappedValue = (0 ..< c.visionNumHiddenLayers).map { _ in
            TransformerBlock(
                dim: c.visionDim, heads: c.visionNumAttentionHeads, headDim: c.visionHeadDim,
                hiddenDim: c.visionIntermediateSize, eps: c.visionNormEps)
        }
        _preMMProjectorNorm.wrappedValue = ClipstralRMSNorm(dimensions: c.visionDim, eps: c.visionNormEps)
        _patchMerger.wrappedValue = PatchMerger(dim: c.visionDim, mergeSize: c.spatialMergeSize)
        _contrastivePreNorm.wrappedValue = ClipstralRMSNorm(dimensions: c.visionDim, eps: c.visionNormEps)
        _visualProjection.wrappedValue = Linear(c.visionDim, c.projectionDim, bias: false)
        super.init()
    }

    /// `encode_patches`: `[B, H, W, 3]` → merged tokens `[B, (H/28)·(W/28), D]` and the merged grid.
    func encodePatches(_ pixelValues: MLXArray) -> (tokens: MLXArray, gridH: Int, gridW: Int) {
        var x = patchConv(pixelValues.asType(patchConv.weight.dtype))  // [B, gh, gw, D]
        let (b, gh, gw, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        x = x.reshaped(b, gh * gw, d)
        if let lnPre { x = lnPre(x) }

        let rope = RotaryTable.grid(dim: headDim, height: gh, width: gw, theta: ropeTheta)
        for layer in layers {
            x = layer(x, rope: rope, mask: nil)
        }
        x = preMMProjectorNorm(x)
        x = patchMerger(x, gridH: gh, gridW: gw)
        return (x, gh / mergeSize, gw / mergeSize)
    }

    /// Dense path: a batch of same-sized images `[B, H, W, 3]` → `[B, projectionDim]` unit vectors.
    func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        let tokens = encodePatches(pixelValues).tokens
        let pooled = contrastivePreNorm(tokens).max(axis: 1)
        return l2Normalize(visualProjection(pooled))
    }
}
