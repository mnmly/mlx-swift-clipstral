import Foundation
import MLX
import XCTest

@testable import MLXClipstral

/// The fused RoPE kernel and RMSNorm against their composed-op reference forms.
final class KernelTests: XCTestCase {
    func testRopeKernelMatchesReference() {
        MLXRandom.seed(0)
        for dtype in [DType.float32, .bfloat16] {
            let grid = RotaryTable.grid(dim: 128, height: 12, width: 9, theta: 10_000)
            let x2 = (MLXRandom.normal([2, 108, 8, 128]) * 3).asType(dtype)
            let a = grid.apply(x2).asType(.float32), b = grid.referenceApply(x2).asType(.float32)
            let maxAbs = MLX.abs(a - b).max().item(Float.self)
            print("[kernel] rope2d \(dtype) maxAbs \(maxAbs)")
            XCTAssertLessThanOrEqual(maxAbs, dtype == .float32 ? 1e-5 : 0.07, "\(dtype)")  // bf16: ≤ 1 ulp at |x|≈10
            let line = RotaryTable.linear(dim: 128, length: 37, theta: 1_000_000)
            let x1 = MLXRandom.normal([3, 37, 14, 128]).asType(dtype)
            let c = MLX.abs(line.apply(x1).asType(.float32) - line.referenceApply(x1).asType(.float32)).max().item(Float.self)
            XCTAssertLessThanOrEqual(c, dtype == .float32 ? 1e-5 : 0.02, "\(dtype) 1d")
        }
    }

    func testFusedRMSNormMatchesReference() {
        MLXRandom.seed(1)
        let norm = ClipstralRMSNorm(dimensions: 256, eps: 1e-5)
        norm.weight = MLXRandom.normal([256]) + 1
        let x = MLXRandom.normal([4, 33, 256]) * 5
        XCTAssertLessThan(MLX.abs(norm(x) - norm.referenceForward(x)).max().item(Float.self), 1e-5)
    }
}
