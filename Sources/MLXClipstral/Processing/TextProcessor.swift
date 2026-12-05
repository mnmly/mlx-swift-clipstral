// Copyright © 2026
//
// Text side of `MistralContrastiveProcessor`: the checkpoint's byte-level BPE (131k entries)
// adds `<s>` … `</s>` itself; the embedding is read at `</s>`, padding is on the right.

import Foundation
import MLX
import Tokenizers

/// Tokenized, right-padded text batch for ``ClipstralModel/textEmbeddings(inputIds:attentionMask:normalize:)``.
public struct TextBatch: Sendable {
    /// `[B, L]` token ids.
    public var inputIds: [Int32]
    /// `[B, L]`, 1 for tokens and 0 for padding.
    public var attentionMask: [Int32]
    /// Number of sequences.
    public var count: Int
    /// Padded length.
    public var length: Int

    /// `inputIds` as a `[count, length]` array.
    public var inputIdsArray: MLXArray { MLXArray(inputIds, [count, length]) }
    /// `attentionMask` as a `[count, length]` array.
    public var attentionMaskArray: MLXArray { MLXArray(attentionMask, [count, length]) }
}

/// Tokenizer wrapper for Clipstral's text tower.
public struct TextProcessor: Sendable {
    /// The checkpoint's tokenizer (swift-transformers).
    public let tokenizer: any Tokenizer
    /// `</s>` (2): the pooled position; every sequence must contain it.
    public let eosTokenId: Int
    /// `<pad>` (11).
    public let padTokenId: Int

    /// - Parameters:
    ///   - tokenizer: A tokenizer loaded from the checkpoint.
    ///   - eosTokenId: The pooled token id (`</s>`, 2).
    public init(tokenizer: any Tokenizer, eosTokenId: Int) {
        self.tokenizer = tokenizer
        self.eosTokenId = eosTokenId
        self.padTokenId = tokenizer.convertTokenToId("<pad>") ?? tokenizer.eosTokenId ?? eosTokenId
    }

    /// Loads `tokenizer.json` / `tokenizer_config.json` from a checkpoint directory.
    public static func load(directory: URL, eosTokenId: Int) async throws -> TextProcessor {
        TextProcessor(tokenizer: try await AutoTokenizer.from(modelFolder: directory), eosTokenId: eosTokenId)
    }

    /// Token ids with `<s>` and `</s>`, as `tokenizer(text).input_ids`.
    ///
    /// The model has no fixed context limit; `maxTokens` truncates long inputs while keeping the
    /// trailing `</s>` (which the embedding is read from).
    public func encode(_ text: String, maxTokens: Int? = nil) -> [Int] {
        var ids = tokenizer.encode(text: text)
        if ids.last != eosTokenId { ids.append(eosTokenId) }
        if let maxTokens, ids.count > maxTokens, maxTokens >= 2 {
            ids = Array(ids.prefix(maxTokens - 1)) + [eosTokenId]
        }
        return ids
    }

    /// Right-pads token sequences into one batch.
    public func batch(_ sequences: [[Int]]) -> TextBatch {
        let length = sequences.map(\.count).max() ?? 0
        var ids = [Int32](repeating: Int32(padTokenId), count: sequences.count * length)
        var mask = [Int32](repeating: 0, count: sequences.count * length)
        for (row, seq) in sequences.enumerated() {
            for (col, id) in seq.enumerated() {
                ids[row * length + col] = Int32(id)
                mask[row * length + col] = 1
            }
        }
        return TextBatch(inputIds: ids, attentionMask: mask, count: sequences.count, length: length)
    }
}
