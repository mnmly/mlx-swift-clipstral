import Foundation
import XCTest

@testable import MLXClipstral

/// swift-transformers vs transformers `PreTrainedTokenizerFast` on the checkpoint's tokenizer.json.
final class TokenizerParityTests: XCTestCase {
    func testIds() async throws {
        let cases = try Fixtures.index()["tokenizer"] as! [[String: Any]]
        let text = try await TextProcessor.load(directory: try await resolveModelDirectory(), eosTokenId: 2)
        var mismatches = 0
        for c in cases {
            let input = c["text"] as! String, expected = c["ids"] as! [Int]
            let got = text.encode(input)
            if got != expected {
                mismatches += 1
                print("[tokenizer] MISMATCH \(input.debugDescription)\n  swift \(got)\n  ref   \(expected)")
            }
        }
        XCTAssertEqual(mismatches, 0)
        XCTAssertEqual(text.padTokenId, 11)
    }

    func testBatchMatchesReferencePadding() async throws {
        let f = try Fixtures.load("text")
        let texts = try Fixtures.index()["texts"] as! [String]
        let text = try await TextProcessor.load(directory: try await resolveModelDirectory(), eosTokenId: 2)
        let batch = text.batch(texts.map { text.encode($0) })
        XCTAssertEqual(batch.inputIds, f["input_ids"]!.asArray(Int32.self))
        XCTAssertEqual(batch.attentionMask, f["attention_mask"]!.asArray(Int32.self))
    }
}
