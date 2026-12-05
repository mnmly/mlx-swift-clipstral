// Copyright © 2026
//
// Shared building blocks of `modeling_mistral_contrastive.py`: RMSNorm, SwiGLU MLP, RoPE attention
// and the pre-norm transformer block used by both the text tower and the ViT.

import Foundation
import MLX
import MLXNN

/// RMSNorm as the reference: normalize in float32, cast back to the input dtype, then scale.
final class ClipstralRMSNorm: Module, UnaryLayer {
    let eps: Float
    var weight: MLXArray

    init(dimensions: Int, eps: Float) {
        self.eps = eps
        self.weight = MLXArray.ones([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Fused kernel (float32 accumulation). The reference rounds to x.dtype *before* the weight
        // multiply, this rounds once after it: identical in float32, ≤ 1 bf16 ulp otherwise, and
        // ~10% faster on the ViT. Parity is unchanged (ModelParityTests; see `referenceForward`).
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }

    /// The reference's op order, kept for parity tests.
    func referenceForward(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let normed = xf * MLX.rsqrt((xf * xf).mean(axis: -1, keepDims: true) + eps)
        return normed.asType(x.dtype) * weight
    }
}

final class SwiGLUMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dim: Int, hiddenDim: Int) {
        _gateProj.wrappedValue = Linear(dim, hiddenDim, bias: false)
        _upProj.wrappedValue = Linear(dim, hiddenDim, bias: false)
        _downProj.wrappedValue = Linear(hiddenDim, dim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

/// Interleaved (adjacent-pair, `view_as_complex`) rotary embedding tables.
struct RotaryTable {
    /// `[L, headDim / 2]` float32.
    let cos: MLXArray
    let sin: MLXArray

    /// `1 / theta^(2i/d)`, `i < d/2`, as `precompute_freqs_cis_*`.
    static func inverseFrequencies(dim: Int, theta: Float) -> MLXArray {
        let exponents = MLXArray(stride(from: 0, to: dim, by: 2).map { Float($0) }) / Float(dim)
        return 1 / MLX.pow(MLXArray(theta), exponents)
    }

    /// `precompute_freqs_cis_1d`: positions `0 ..< length`.
    static func linear(dim: Int, length: Int, theta: Float) -> RotaryTable {
        let freqs = inverseFrequencies(dim: dim, theta: theta)
        let angles = outer(MLXArray(0 ..< length).asType(.float32), freqs)
        return RotaryTable(cos: MLX.cos(angles), sin: MLX.sin(angles))
    }

    /// `precompute_freqs_cis_2d`: even frequencies index rows, odd ones columns, tokens row-major.
    static func grid(dim: Int, height: Int, width: Int, theta: Float) -> RotaryTable {
        let freqs = inverseFrequencies(dim: dim, theta: theta)
        let quarter = dim / 4
        let even = freqs[.stride(by: 2)], odd = freqs[.stride(from: 1, by: 2)]
        let fh = outer(MLXArray(0 ..< height).asType(.float32), even)  // [H, d/4]
        let fw = outer(MLXArray(0 ..< width).asType(.float32), odd)  // [W, d/4]
        let angles = concatenated(
            [
                broadcast(fh[0..., .newAxis, 0...], to: [height, width, quarter]),
                broadcast(fw[.newAxis, 0..., 0...], to: [height, width, quarter]),
            ], axis: -1
        ).reshaped(height * width, 2 * quarter)
        return RotaryTable(cos: MLX.cos(angles), sin: MLX.sin(angles))
    }

    /// `apply_rotary_emb` on `[B, L, H, D]`: rotate adjacent pairs in float32, cast back.
    ///
    /// One fused Metal kernel with exactly the reference's arithmetic (the composed-op version
    /// below costs ~10% of the ViT forward in casts, slices and a stack).
    func apply(_ x: MLXArray) -> MLXArray {
        let pairs = x.size / 2
        return Self.kernel(
            [x, cos, sin], template: [("T", x.dtype)],
            grid: (pairs, 1, 1), threadGroup: (min(256, pairs), 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "clipstral_rope_interleaved",
        inputNames: ["x", "cos_t", "sin_t"], outputNames: ["out"],
        source: """
            uint p = thread_position_in_grid.x;
            int H = x_shape[2], half_d = x_shape[3] / 2, L = x_shape[1];
            int j = p % half_d;
            int l = (p / half_d / H) % L;
            float re = float(x[2 * p]), im = float(x[2 * p + 1]);
            float c = cos_t[l * half_d + j], s = sin_t[l * half_d + j];
            out[2 * p] = T(re * c - im * s);
            out[2 * p + 1] = T(re * s + im * c);
            """)

    /// Composed-op reference of ``apply(_:)``, kept for kernel tests.
    func referenceApply(_ x: MLXArray) -> MLXArray {
        let shape = x.shape
        let pairs = x.asType(.float32).reshaped(Array(shape.dropLast()) + [shape.last! / 2, 2])
        let re = pairs[.ellipsis, 0], im = pairs[.ellipsis, 1]
        let c = cos[0..., .newAxis, 0...], s = sin[0..., .newAxis, 0...]  // [L, 1, D/2]
        let out = stacked([re * c - im * s, re * s + im * c], axis: -1)
        return out.reshaped(shape).asType(x.dtype)
    }
}

final class Attention: Module {
    let heads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(dim: Int, heads: Int, headDim: Int) {
        self.heads = heads
        self.headDim = headDim
        self.scale = 1 / Float(headDim).squareRoot()
        _qProj.wrappedValue = Linear(dim, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, heads * headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, heads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, dim, bias: false)
        super.init()
    }

    /// - Parameter mask: Boolean `[B, 1, L, L]` (true = attend) or `nil` for full attention.
    func callAsFunction(_ x: MLXArray, rope: RotaryTable, mask: MLXArray?) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let q = rope.apply(qProj(x).reshaped(b, l, heads, headDim)).transposed(0, 2, 1, 3)
        let k = rope.apply(kProj(x).reshaped(b, l, heads, headDim)).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
    }
}

final class TransformerBlock: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: ClipstralRMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Attention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: ClipstralRMSNorm
    @ModuleInfo(key: "mlp") var mlp: SwiGLUMLP

    init(dim: Int, heads: Int, headDim: Int, hiddenDim: Int, eps: Float) {
        _inputLayerNorm.wrappedValue = ClipstralRMSNorm(dimensions: dim, eps: eps)
        _selfAttn.wrappedValue = Attention(dim: dim, heads: heads, headDim: headDim)
        _postAttentionLayerNorm.wrappedValue = ClipstralRMSNorm(dimensions: dim, eps: eps)
        _mlp.wrappedValue = SwiGLUMLP(dim: dim, hiddenDim: hiddenDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, rope: RotaryTable, mask: MLXArray?) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), rope: rope, mask: mask)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

/// `F.normalize(x.float(), p=2, dim=-1)`.
func l2Normalize(_ x: MLXArray) -> MLXArray {
    let x = x.asType(.float32)
    let norm = MLX.sqrt((x * x).sum(axis: -1, keepDims: true))
    return x / MLX.maximum(norm, MLXArray(Float(1e-12)))
}
