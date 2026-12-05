// Copyright © 2026
//
// Port of the HF `image_transforms.py` / `MistralContrastiveImageProcessor`: uint8 → [0, 1],
// resize (`keep_ratio` / `squash` / `center_crop`) with OpenCV INTER_AREA, CLIP mean/std
// normalization. Output is HWC float32, the layout the vision tower takes.

import Accelerate
import CoreGraphics
import Foundation
import MLX

/// An 8-bit RGB raster in row-major `[height, width, 3]` order.
public struct RGBImage: Sendable {
    /// Width in pixels.
    public let width: Int
    /// Height in pixels.
    public let height: Int
    /// `width · height · 3` bytes, row-major RGB.
    public var pixels: [UInt8]

    /// Wraps raw RGB bytes (e.g. decoded elsewhere, for bit-level agreement with another pipeline).
    ///
    /// - Parameters:
    ///   - width: Width in pixels.
    ///   - height: Height in pixels.
    ///   - pixels: `width · height · 3` bytes, row-major RGB.
    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height * 3, "expected width·height·3 bytes")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    /// Decodes `image` into RGB bytes without color conversion when it is already RGB
    /// (matching PIL's `convert("RGB")`), otherwise via sRGB. Alpha is dropped.
    ///
    /// Some RGB spaces can't back an 8-bit bitmap context (input-only ICC profiles, extended-range
    /// spaces); those images are converted to sRGB instead.
    public init(_ image: CGImage) {
        let width = image.width, height = image.height
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        var spaces = [srgb]
        if let own = image.colorSpace, own.model == .rgb, own.supportsOutput { spaces.insert(own, at: 0) }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        rgba.withUnsafeMutableBytes { buffer in
            for space in spaces {
                guard let ctx = CGContext(
                    data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                    bytesPerRow: width * 4, space: space,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
                else { continue }
                ctx.interpolationQuality = .none
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
                return
            }
        }
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        rgba.withUnsafeMutableBytes { src in
            rgb.withUnsafeMutableBytes { dst in
                var s = vImage_Buffer(data: src.baseAddress, height: vImagePixelCount(height),
                                      width: vImagePixelCount(width), rowBytes: width * 4)
                var d = vImage_Buffer(data: dst.baseAddress, height: vImagePixelCount(height),
                                      width: vImagePixelCount(width), rowBytes: width * 3)
                _ = vImageConvert_RGBA8888toRGB888(&s, &d, vImage_Flags(kvImageNoFlags))
            }
        }
        self.init(width: width, height: height, pixels: rgb)
    }
}

/// Normalized pixels for one image, `[height, width, 3]` float32 row-major.
public struct PixelValues: Sendable {
    /// Height in pixels (a multiple of 28).
    public let height: Int
    /// Width in pixels (a multiple of 28).
    public let width: Int
    /// `height · width · 3` normalized values.
    public var values: [Float]

    /// `[height, width, 3]` array for ``ClipstralModel``.
    public var array: MLXArray { MLXArray(values, [height, width, 3]) }
}

/// How an image is fitted to the model's input size.
public enum ImageTransform: String, Sendable, CaseIterable {
    /// Longest side to `size`, aspect ratio kept, each side rounded **up** to a multiple of 28.
    /// The default; per-image sizes vary.
    case keepRatio = "keep_ratio"
    /// Both sides to `size` (aspect ratio distorted). `size` must be a multiple of 28.
    case squash
    /// Shortest side to `size`, then a centered `size × size` crop. `size` must be a multiple of 28.
    case centerCrop = "center_crop"
}

/// Image preprocessing of `MistralContrastiveImageProcessor` (OpenCV INTER_AREA resize).
public struct ImageProcessor: Sendable {
    /// CLIP normalization mean (RGB).
    public static let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    /// CLIP normalization standard deviation (RGB).
    public static let std: [Float] = [0.26862954, 0.26130258, 0.27577711]
    /// `patch_size · spatial_merge_size`.
    public static let gridUnit = 28

    /// Fit mode.
    public var transform: ImageTransform
    /// Target side in pixels.
    public var size: Int

    /// - Parameters:
    ///   - transform: Fit mode; `preprocessor_config.json` uses ``ImageTransform/keepRatio``.
    ///   - size: Target side in pixels (448 for images, 224 for video frames upstream).
    public init(transform: ImageTransform = .keepRatio, size: Int = 448) {
        self.transform = transform
        self.size = size
    }

    /// Video frames: `keep_ratio` at 224 px, as `MistralContrastiveVideoProcessor`.
    public static let video = ImageProcessor(transform: .keepRatio, size: 224)

    /// Validates the configuration (fixed-size transforms must tile the ViT).
    public func validate() throws {
        guard size > 0 else { throw ClipstralError.invalidInput("size must be positive") }
        if transform != .keepRatio, size % Self.gridUnit != 0 {
            throw ClipstralError.invalidInput(
                "\(transform.rawValue) emits \(size)x\(size), which must be a multiple of \(Self.gridUnit)")
        }
    }

    /// Output `(height, width)` for an input of `height × width` (before any crop).
    func resizedSize(height: Int, width: Int) -> (Int, Int) {
        switch transform {
        case .keepRatio:
            let scale = Double(size) / Double(max(height, width))
            func side(_ n: Int) -> Int {
                let r = max(Int((Double(n) * scale).rounded(.toNearestOrEven)), 1)
                return ((r - 1) / Self.gridUnit + 1) * Self.gridUnit
            }
            return (side(height), side(width))
        case .squash:
            return (size, size)
        case .centerCrop:
            let scale = Double(size) / Double(min(height, width))
            return (Int((Double(height) * scale).rounded(.toNearestOrEven)),
                    Int((Double(width) * scale).rounded(.toNearestOrEven)))
        }
    }

    /// Resizes and normalizes `image`.
    public func callAsFunction(_ image: RGBImage) -> PixelValues {
        let scaled = image.pixels.map { Float($0) / 255 }
        let (h, w) = resizedSize(height: image.height, width: image.width)
        var values = AreaResize.resize(
            scaled, height: image.height, width: image.width, channels: 3, newHeight: h, newWidth: w)
        var (outH, outW) = (h, w)
        if transform == .centerCrop {
            // torchvision center_crop: offsets int(round((n - size) / 2)), Python rounding.
            let top = Int((Double(h - size) / 2).rounded(.toNearestOrEven))
            let left = Int((Double(w - size) / 2).rounded(.toNearestOrEven))
            var cropped = [Float](repeating: 0, count: size * size * 3)
            for y in 0 ..< size {
                let src = ((top + y) * w + left) * 3
                cropped[(y * size * 3) ..< ((y + 1) * size * 3)] = values[src ..< src + size * 3]
            }
            values = cropped
            (outH, outW) = (size, size)
        }
        let mean = Self.mean, std = Self.std
        for i in 0 ..< values.count {
            let c = i % 3
            values[i] = (values[i] - mean[c]) / std[c]
        }
        return PixelValues(height: outH, width: outW, values: values)
    }
}
