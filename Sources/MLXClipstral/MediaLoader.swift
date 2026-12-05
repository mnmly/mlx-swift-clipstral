// Copyright © 2026
//
// File decoding for frontends (ImageIO / AVFoundation). These read from disk, so sandboxed callers
// must hold access to the URL for the duration of the call; the returned values are fully
// materialized and safe to hand to ``ClipstralSession`` later.

import Accelerate
@preconcurrency import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Decodes image and video files into ``RGBImage`` values with ImageIO and AVFoundation.
public enum MediaLoader {
    /// The kinds of media the loader recognizes.
    public enum Kind: Sendable { case image, video }

    /// Decoding failures.
    public enum LoadError: LocalizedError {
        case unreadable(URL)
        case noVideoTrack(URL)
        case noFrames(URL)

        public var errorDescription: String? {
            switch self {
            case .unreadable(let url): "Could not decode \(url.lastPathComponent)."
            case .noVideoTrack(let url): "\(url.lastPathComponent) has no video track."
            case .noFrames(let url): "\(url.lastPathComponent) has no decodable frames."
            }
        }
    }

    /// Media kind from the file's type, or `nil` for anything else.
    public static func kind(of url: URL) -> Kind? {
        guard let type = UTType(filenameExtension: url.pathExtension) else { return nil }
        if type.conforms(to: .image) { return .image }
        if type.conforms(to: .movie) || type.conforms(to: .video) { return .video }
        return nil
    }

    /// Decodes the first image in `url` (EXIF orientation is not applied, like PIL's `open`).
    public static func image(_ url: URL) throws -> RGBImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let cg = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { throw LoadError.unreadable(url) }
        return RGBImage(cg)
    }

    /// Indices of `count` evenly spaced frames out of `frameCount`:
    /// `np.linspace(0, frameCount - 1, count).round()`, as the reference's frame sampler.
    public static func evenlySpacedIndices(frameCount: Int, count: Int) -> [Int] {
        guard frameCount > 0, count > 0 else { return [] }
        if count == 1 { return [0] }
        let stop = Double(frameCount - 1)
        let step = stop / Double(count - 1)
        return (0 ..< count).map { i in
            let value = i == count - 1 ? stop : Double(i) * step
            return Int(value.rounded(.toNearestOrEven))
        }
    }

    /// Decodes `frameCount` evenly spaced frames (default 16, as upstream training and evaluation).
    ///
    /// Frames are indexed by decode order over the whole track, like OpenCV's `CAP_PROP_POS_FRAMES`
    /// seek in the reference reader; only the selected frames are kept in memory.
    public static func video(_ url: URL, frameCount: Int = 16) async throws -> [RGBImage] {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw LoadError.noVideoTrack(url)
        }
        // Pass 1: count samples without decoding.
        let total = try countSamples(asset: asset, track: track)
        guard total > 0 else { throw LoadError.noFrames(url) }
        let wanted = evenlySpacedIndices(frameCount: total, count: frameCount)

        // Pass 2: decode in presentation order, keep the wanted indices (repeats allowed).
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? LoadError.unreadable(url) }
        var decoded: [Int: RGBImage] = [:]
        let needed = Set(wanted)
        var index = 0
        while decoded.count < needed.count, let sample = output.copyNextSampleBuffer() {
            defer { index += 1 }
            guard needed.contains(index), let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
            decoded[index] = rgb(from: pixels)
        }
        reader.cancelReading()
        // Tracks whose sample table over-counts: fall back to the last decoded frame.
        guard let last = decoded.keys.max() else { throw LoadError.noFrames(url) }
        return wanted.map { decoded[$0] ?? decoded[last]! }
    }

    private static func countSamples(asset: AVAsset, track: AVAssetTrack) throws -> Int {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? AVError(.unknown) }
        var count = 0
        while let sample = output.copyNextSampleBuffer() {
            count += CMSampleBufferGetNumSamples(sample)
        }
        if reader.status == .failed { throw reader.error ?? AVError(.unknown) }
        return count
    }

    private static func rgb(from buffer: CVPixelBuffer) -> RGBImage {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var src = vImage_Buffer(data: CVPixelBufferGetBaseAddress(buffer), height: vImagePixelCount(height),
                                width: vImagePixelCount(width), rowBytes: stride)
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        rgb.withUnsafeMutableBytes { dst in
            var d = vImage_Buffer(data: dst.baseAddress, height: vImagePixelCount(height),
                                  width: vImagePixelCount(width), rowBytes: width * 3)
            _ = vImageConvert_BGRA8888toRGB888(&src, &d, vImage_Flags(kvImageNoFlags))
        }
        return RGBImage(width: width, height: height, pixels: rgb)
    }
}
