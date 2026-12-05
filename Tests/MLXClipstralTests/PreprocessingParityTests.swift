import Foundation
import MLX
import XCTest

@testable import MLXClipstral

/// Preprocessing parity against the reference processor (PIL-decoded RGB → cv2 INTER_AREA →
/// normalize), for every transform and the three OpenCV INTER_AREA code paths.
final class PreprocessingParityTests: XCTestCase {
    func testTransforms() throws {
        let f = try Fixtures.load("preprocess")
        let cases = try Fixtures.index()["preprocess"] as! [[String: Any]]
        XCTAssertFalse(cases.isEmpty)
        for c in cases {
            let name = c["image"] as! String, key = c["key"] as! String
            let rgb = f["rgb.\(name)"]!
            let image = RGBImage(width: rgb.dim(1), height: rgb.dim(0), pixels: rgb.asArray(UInt8.self))
            let processor = ImageProcessor(
                transform: ImageTransform(rawValue: c["transform"] as! String)!, size: c["size"] as! Int)
            let got = processor(image)
            let expected = f[key]!
            XCTAssertEqual([got.height, got.width, 3], expected.shape, key)
            guard [got.height, got.width, 3] == expected.shape else { continue }
            let maxAbs = MLX.abs(got.array - expected).max().item(Float.self)
            print("[preprocess] \(key) \(expected.shape): maxAbs \(maxAbs)")
            // Measured ≤ 1e-6 (normalized units; std ≈ 0.27). The rest is float32
            // accumulation-order noise, far below one 8-bit level (1/255/0.27 ≈ 0.0146).
            XCTAssertLessThan(maxAbs, 2e-6, key)
        }
    }

    func testKeepRatioRoundsUp() {
        // Documented upstream example: 200x900 at 672 px → 168x672.
        let p = ImageProcessor(transform: .keepRatio, size: 672)
        XCTAssertTrue(p.resizedSize(height: 200, width: 900) == (168, 672))
    }

    func testFixedSizeValidation() {
        XCTAssertThrowsError(try ImageProcessor(transform: .squash, size: 300).validate())
        XCTAssertNoThrow(try ImageProcessor(transform: .keepRatio, size: 300).validate())
    }
}
