// Copyright © 2026
//
// OpenCV `cv2.resize(..., interpolation=INTER_AREA)` on float32 interleaved images, ported from
// imgproc/src/resize.cpp (OpenCV 4.x/5.x) so preprocessing matches the reference to float32
// rounding. Three paths, selected exactly as OpenCV does:
//
// - both axes shrink by an exact integer factor: block average (`resizeAreaFast`);
// - both axes shrink (or keep) by other factors: area-weighted tables (`resizeArea`);
// - any axis grows: bilinear with INTER_AREA's coefficient rule (`resizeGeneric_` linear).

import Foundation

enum AreaResize {
    /// Resizes `src` (`[height, width, channels]`, row-major) to `newHeight × newWidth`.
    static func resize(
        _ src: [Float], height: Int, width: Int, channels cn: Int, newHeight: Int, newWidth: Int
    ) -> [Float] {
        precondition(src.count == height * width * cn && newHeight > 0 && newWidth > 0)
        if newHeight == height && newWidth == width { return src }
        let invScaleX = Double(newWidth) / Double(width), invScaleY = Double(newHeight) / Double(height)
        let scaleX = 1 / invScaleX, scaleY = 1 / invScaleY

        if scaleX >= 1 && scaleY >= 1 {
            let iscaleX = Int(scaleX.rounded(.toNearestOrEven)), iscaleY = Int(scaleY.rounded(.toNearestOrEven))
            if abs(scaleX - Double(iscaleX)) < Double.ulpOfOne && abs(scaleY - Double(iscaleY)) < Double.ulpOfOne {
                return areaFast(src, width: width, channels: cn, newHeight: newHeight, newWidth: newWidth,
                                scaleX: iscaleX, scaleY: iscaleY)
            }
            return area(src, height: height, width: width, channels: cn, newHeight: newHeight, newWidth: newWidth,
                        scaleX: scaleX, scaleY: scaleY)
        }
        return linearArea(src, height: height, width: width, channels: cn, newHeight: newHeight, newWidth: newWidth,
                          scaleX: scaleX, scaleY: scaleY, invScaleX: invScaleX, invScaleY: invScaleY)
    }

    // MARK: - resizeAreaFast (generic, non-SIMD path; OpenCV uses SIMD only for 1 or 4 channels)

    private static func areaFast(
        _ src: [Float], width: Int, channels cn: Int, newHeight: Int, newWidth: Int, scaleX: Int, scaleY: Int
    ) -> [Float] {
        let area = scaleX * scaleY
        let scale = 1 / Float(area)
        let step = width * cn
        // Offsets in (row, column) order, as OpenCV's `ofs` table.
        var ofs: [Int] = []
        for sy in 0 ..< scaleY { for sx in 0 ..< scaleX { ofs.append(sy * step + sx * cn) } }
        var dst = [Float](repeating: 0, count: newHeight * newWidth * cn)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                for dy in 0 ..< newHeight {
                    let rowBase = dy * scaleY * step
                    for dx in 0 ..< newWidth {
                        for c in 0 ..< cn {
                            let base = rowBase + dx * scaleX * cn + c
                            var sum: Float = 0
                            var k = 0
                            while k <= area - 4 {
                                sum += s[base + ofs[k]] + s[base + ofs[k + 1]] + s[base + ofs[k + 2]] + s[base + ofs[k + 3]]
                                k += 4
                            }
                            while k < area { sum += s[base + ofs[k]]; k += 1 }
                            d[(dy * newWidth + dx) * cn + c] = sum * scale
                        }
                    }
                }
            }
        }
        return dst
    }

    // MARK: - resizeArea

    private struct Alpha { var di: Int; var si: Int; var alpha: Float }

    /// `computeResizeAreaTab` (indices in pixels, not multiplied by `cn`).
    private static func areaTable(source: Int, destination: Int, scale: Double) -> [Alpha] {
        var tab: [Alpha] = []
        for dx in 0 ..< destination {
            let fsx1 = Double(dx) * scale
            let fsx2 = fsx1 + scale
            let cellWidth = min(scale, Double(source) - fsx1)
            var sx1 = Int(fsx1.rounded(.up)), sx2 = Int(fsx2.rounded(.down))
            sx2 = min(sx2, source - 1)
            sx1 = min(sx1, sx2)
            if Double(sx1) - fsx1 > 1e-3 {
                tab.append(Alpha(di: dx, si: sx1 - 1, alpha: Float((Double(sx1) - fsx1) / cellWidth)))
            }
            for sx in sx1 ..< max(sx1, sx2) {
                tab.append(Alpha(di: dx, si: sx, alpha: Float(1.0 / cellWidth)))
            }
            if fsx2 - Double(sx2) > 1e-3 {
                tab.append(Alpha(di: dx, si: sx2, alpha: Float(min(min(fsx2 - Double(sx2), 1), cellWidth) / cellWidth)))
            }
        }
        return tab
    }

    private static func area(
        _ src: [Float], height: Int, width: Int, channels cn: Int, newHeight: Int, newWidth: Int,
        scaleX: Double, scaleY: Double
    ) -> [Float] {
        let xtab = areaTable(source: width, destination: newWidth, scale: scaleX)
        let ytab = areaTable(source: height, destination: newHeight, scale: scaleY)
        let rowWidth = newWidth * cn
        var dst = [Float](repeating: 0, count: newHeight * rowWidth)
        var buf = [Float](repeating: 0, count: rowWidth)
        var sum = [Float](repeating: 0, count: rowWidth)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                buf.withUnsafeMutableBufferPointer { buf in
                    sum.withUnsafeMutableBufferPointer { sum in
                        var prevDy = ytab.first?.di ?? 0
                        for entry in ytab {
                            let beta = entry.alpha
                            let srcRow = entry.si * width * cn
                            for i in 0 ..< rowWidth { buf[i] = 0 }
                            for x in xtab {
                                let si = srcRow + x.si * cn, di = x.di * cn
                                for c in 0 ..< cn { buf[di + c] = buf[di + c] + s[si + c] * x.alpha }
                            }
                            if entry.di != prevDy {
                                let out = prevDy * rowWidth
                                for i in 0 ..< rowWidth {
                                    d[out + i] = sum[i]
                                    sum[i] = beta * buf[i]
                                }
                                prevDy = entry.di
                            } else {
                                for i in 0 ..< rowWidth { sum[i] += beta * buf[i] }
                            }
                        }
                        let out = prevDy * rowWidth
                        for i in 0 ..< rowWidth { d[out + i] = sum[i] }
                    }
                }
            }
        }
        return dst
    }

    // MARK: - resizeGeneric_ (linear, INTER_AREA coefficients)

    private static func linearArea(
        _ src: [Float], height: Int, width: Int, channels cn: Int, newHeight: Int, newWidth: Int,
        scaleX: Double, scaleY: Double, invScaleX: Double, invScaleY: Double
    ) -> [Float] {
        // Horizontal coefficients.
        var xofs = [Int](repeating: 0, count: newWidth)
        var xalpha = [Float](repeating: 0, count: newWidth * 2)
        var xmax = newWidth
        for dx in 0 ..< newWidth {
            var sx = Int((Double(dx) * scaleX).rounded(.down))
            var fx = Float(Double(dx + 1) - Double(sx + 1) * invScaleX)
            fx = fx <= 0 ? 0 : fx - fx.rounded(.down)
            if sx < 0 { fx = 0; sx = 0 }
            if sx + 1 >= width {
                xmax = min(xmax, dx)
                if sx >= width - 1 { fx = 0; sx = width - 1 }
            }
            xofs[dx] = sx
            xalpha[2 * dx] = 1 - fx
            xalpha[2 * dx + 1] = fx
        }
        // Horizontal pass over every source row (`HResizeLinear`, float: no SIMD).
        let rowWidth = newWidth * cn
        var hbuf = [Float](repeating: 0, count: height * rowWidth)
        src.withUnsafeBufferPointer { s in
            hbuf.withUnsafeMutableBufferPointer { h in
                for y in 0 ..< height {
                    let srow = y * width * cn, hrow = y * rowWidth
                    for dx in 0 ..< newWidth {
                        let sx = xofs[dx] * cn
                        for c in 0 ..< cn {
                            if dx < xmax {
                                h[hrow + dx * cn + c] = s[srow + sx + c] * xalpha[2 * dx] + s[srow + sx + cn + c] * xalpha[2 * dx + 1]
                            } else {
                                h[hrow + dx * cn + c] = s[srow + sx + c]
                            }
                        }
                    }
                }
            }
        }
        // Vertical pass (`VResizeLinear`; NEON computes `fma(S0, b0, S1·b1)`).
        var dst = [Float](repeating: 0, count: newHeight * rowWidth)
        hbuf.withUnsafeBufferPointer { h in
            dst.withUnsafeMutableBufferPointer { d in
                for dy in 0 ..< newHeight {
                    let sy = Int((Double(dy) * scaleY).rounded(.down))
                    var fy = Float(Double(dy + 1) - Double(sy + 1) * invScaleY)
                    fy = fy <= 0 ? 0 : fy - fy.rounded(.down)
                    let b0 = 1 - fy, b1 = fy
                    let r0 = min(max(sy, 0), height - 1) * rowWidth
                    let r1 = min(max(sy + 1, 0), height - 1) * rowWidth
                    let out = dy * rowWidth
                    for i in 0 ..< rowWidth {
                        d[out + i] = (h[r1 + i] * b1).addingProduct(h[r0 + i], b0)
                    }
                }
            }
        }
        return dst
    }
}
