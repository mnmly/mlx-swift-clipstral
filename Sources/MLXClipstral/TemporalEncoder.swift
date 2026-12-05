// Copyright © 2026
//
// Port of `TemporalTokenEncoder` / `TemporalAttentionBlock`: joint attention over every merged patch
// token of every frame with a rotate-half 3D RoPE (time, row, column), pre-LayerNorm blocks with a
// GELU MLP, final LayerNorm.

import Foundation
import MLX
import MLXNN

/// Rotate-half RoPE tables for `precompute_temporal_rope3d`, `[N, headDim / 2]`.
struct TemporalRotaryTable {
    let cos: MLXArray
    let sin: MLXArray

    init(frames: Int, gridH: Int, gridW: Int, headDim: Int, theta: Float) {
        let half = headDim / 2
        let nH = half / 3, nW = half / 3
        let nT = half - nH - nW
        let patches = gridH * gridW
        let patchIndex = MLXArray(0 ..< patches)
        let t = MLX.repeated(MLXArray(0 ..< frames), count: patches, axis: 0)  // repeat_interleave
        let h = MLX.tiled(floorDivide(patchIndex, gridW), repetitions: [frames])
        let w = MLX.tiled(remainder(patchIndex, gridW), repetitions: [frames])

        func angles(_ positions: MLXArray, _ n: Int) -> MLXArray {
            let exponents = -MLXArray(0 ..< n).asType(.float32) / Float(max(n, 1))
            let freqs = MLX.pow(MLXArray(theta), exponents)
            return positions.asType(.float32)[0..., .newAxis] * freqs
        }
        let phases = concatenated([angles(t, nT), angles(h, nH), angles(w, nW)], axis: -1)
        cos = MLX.cos(phases)
        sin = MLX.sin(phases)
    }

    /// `apply_temporal_rope` on `[B, H, N, D]`; the tables are cast to `x.dtype` first, as upstream.
    func apply(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        let first = x[.ellipsis, ..<half], second = x[.ellipsis, half...]
        let c = cos.asType(x.dtype), s = sin.asType(x.dtype)
        return concatenated([first * c - second * s, first * s + second * c], axis: -1)
    }
}

final class TemporalMLP: Module, UnaryLayer {
    @ModuleInfo(key: "c_fc") var cFc: Linear
    @ModuleInfo(key: "c_proj") var cProj: Linear

    init(dim: Int, hiddenDim: Int) {
        _cFc.wrappedValue = Linear(dim, hiddenDim)
        _cProj.wrappedValue = Linear(hiddenDim, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        cProj(gelu(cFc(x)))  // nn.GELU(): exact erf form
    }
}

final class TemporalAttentionBlock: Module {
    let heads: Int
    let headDim: Int

    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: TemporalMLP

    init(dim: Int, heads: Int, mlpRatio: Float) {
        self.heads = heads
        self.headDim = dim / heads
        _norm1.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
        _qProj.wrappedValue = Linear(dim, dim)
        _kProj.wrappedValue = Linear(dim, dim)
        _vProj.wrappedValue = Linear(dim, dim)
        _outProj.wrappedValue = Linear(dim, dim)
        _norm2.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-5)
        _mlp.wrappedValue = TemporalMLP(dim: dim, hiddenDim: Int(Float(dim) * mlpRatio))
        super.init()
    }

    func callAsFunction(_ x: MLXArray, rope: TemporalRotaryTable) -> MLXArray {
        let (b, n, d) = (x.dim(0), x.dim(1), x.dim(2))
        let h = norm1(x)
        func split(_ proj: Linear) -> MLXArray {
            proj(h).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        }
        let q = rope.apply(split(qProj))
        let k = rope.apply(split(kProj))
        let v = split(vProj)
        let attn = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: nil)
        let y = x + outProj(attn.transposed(0, 2, 1, 3).reshaped(b, n, d))
        return y + mlp(norm2(y))
    }
}

final class TemporalTokenEncoder: Module {
    let headDim: Int
    let ropeTheta: Float

    @ModuleInfo(key: "blocks") var blocks: [TemporalAttentionBlock]
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(_ c: ClipstralConfiguration) {
        precondition(c.visionDim % c.temporalNumAttentionHeads == 0, "vision dim must divide by temporal heads")
        headDim = c.visionDim / c.temporalNumAttentionHeads
        ropeTheta = c.temporalRopeTheta
        _blocks.wrappedValue = (0 ..< c.temporalNumHiddenLayers).map { _ in
            TemporalAttentionBlock(dim: c.visionDim, heads: c.temporalNumAttentionHeads, mlpRatio: c.temporalMlpRatio)
        }
        _norm.wrappedValue = LayerNorm(dimensions: c.visionDim, eps: 1e-5)
        super.init()
    }

    /// `[T, P, D]` merged tokens of one clip → `[T·P, D]`.
    func callAsFunction(_ x: MLXArray, gridH: Int, gridW: Int) -> MLXArray {
        let (t, p, d) = (x.dim(0), x.dim(1), x.dim(2))
        precondition(gridH * gridW == p, "merged grid \(gridH)x\(gridW) does not match \(p) tokens")
        let rope = TemporalRotaryTable(frames: t, gridH: gridH, gridW: gridW, headDim: headDim, theta: ropeTheta)
        var sequence = x.reshaped(1, t * p, d)
        for block in blocks {
            sequence = block(sequence, rope: rope)
        }
        return norm(sequence).reshaped(t * p, d)
    }
}
