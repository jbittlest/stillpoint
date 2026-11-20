// Shared by sprender and Stillpoint.app (both build scripts compile this file): the export options' math, so the
// app shows exactly the size / frame count the renderer will produce, and one .cube parser.
//
//   ExportGeometry.output(...)  output size + crop rectangle for a size preset and an aspect (web app parity:
//                               web/src/plan.ts outputGeometry; the Mac app crops the stabilised frame, it does not
//                               re-solve the plan for the aspect)
//   FrameSchedule.build(...)    which source frame each output frame shows (frame selection, no blending) and its
//                               output time; slow motion = every source frame played at the output rate
//   CubeLUT.load(...)           Adobe / Resolve .cube 3D LUT (LUT_3D_SIZE, DOMAIN_MIN / DOMAIN_MAX, red fastest)
import Foundation

enum ExportGeometry {
    /// Short side (px) of the 'NNNNp' presets; "2.7k" is a LONG side (2704), like the web app.
    static let shortSide: [String: Int] = ["1440p": 1440, "1080p": 1080, "720p": 720]
    static let long27k = 2704
    static let aspects: [String: (Int, Int)] = ["16:9": (16, 9), "4:3": (4, 3), "1:1": (1, 1), "9:16": (9, 16), "4:5": (4, 5)]

    static func evenFloor(_ x: Double) -> Int { max(2, 2 * Int(floor(x / 2 + 1e-9))) }

    struct Result: Equatable {
        var outW: Int, outH: Int
        /// Crop of the stabilised frame (plan output pixels) that is scaled to outW x outH.
        var cropX: Double, cropY: Double, cropW: Int, cropH: Int
        var upscale: Bool { Double(outW) > Double(cropW) + 1e-9 }
        var isIdentity: Bool { cropX == 0 && cropY == 0 && outW == cropW && outH == cropH }
    }

    /// size: "source" | "2.7k" | "1440p" | "1080p" | "720p" | "w<N>" (custom width); aspect: "source" | "16:9" | ...
    static func output(planW: Int, planH: Int, size: String, aspect: String) -> Result? {
        let sw = evenFloor(Double(planW)), sh = evenFloor(Double(planH))
        let (rn, rd): (Int, Int)
        if aspect == "source" { (rn, rd) = (sw, sh) } else if let a = aspects[aspect] { (rn, rd) = a } else { return nil }
        let portrait = rn < rd
        var refW = sw, refH = sh
        if aspect != "source" {
            if rn * sh >= rd * sw { refW = sw; refH = min(sh, evenFloor(Double(sw * rd) / Double(rn))) }
            else { refH = sh; refW = min(sw, evenFloor(Double(sh * rn) / Double(rd))) }
        }
        var W: Int, H: Int
        if size == "source" { W = refW; H = refH }
        else if size.hasPrefix("w"), let w = Int(size.dropFirst()), w >= 2 {
            W = evenFloor(Double(w)); H = evenFloor(Double(W * rd) / Double(rn))
        } else if size == "2.7k" {
            if portrait { H = long27k; W = evenFloor(Double(long27k * rn) / Double(rd)) }
            else { W = long27k; H = evenFloor(Double(long27k * rd) / Double(rn)) }
        } else if let n = shortSide[size] {
            if portrait { W = n; H = evenFloor(Double(n * rd) / Double(rn)) } else { H = n; W = evenFloor(Double(n * rn) / Double(rd)) }
        } else { return nil }
        guard W >= 2, H >= 2, W <= 8192, H <= 8192 else { return nil }
        // centred crop of the reference rectangle (the plan output is centred on the stabilised view), at an even
        // offset so the 4:2:0 chroma grid lines up (a source-size crop is then an exact copy of those pixels)
        return Result(outW: W, outH: H, cropX: Double(2 * ((planW - refW) / 4)), cropY: Double(2 * ((planH - refH) / 4)),
                      cropW: refW, cropH: refH)
    }
}

enum FrameSchedule {
    /// Rates closer than this (relative) play at the same speed (59.94 <-> 60 is a conform, not slow motion).
    static let sameRateTol = 0.005

    /// NTSC-style rates snap to N·1000/1001.
    static func normalize(_ fps: Double) -> Double {
        let n = (fps * 1.001).rounded()
        let ntsc = n * 1000 / 1001
        if n > 0, abs(fps - ntsc) < 0.005, abs(fps - fps.rounded()) > 0.02 { return ntsc }
        return fps
    }

    struct Result {
        /// Per output frame: the source frame index (into `pts`) it shows, and its time from the first frame (s).
        var source: [Int]
        var time: [Double]
        var fps: Double
        var slowMotion: Bool
        /// Playback speed relative to the source (slow motion < 1).
        var speed: Double
    }

    /// pts: source frame times (presentation order) of the exported window; frameDur: the source frame duration.
    /// slowMotion is only honoured when fps is really below the source rate.
    static func build(pts: [Double], frameDur: Double, fps want: Double, slowMotion: Bool) -> Result {
        let fps = normalize(want)
        let src = 1 / frameDur
        guard let t0 = pts.first, fps > 0 else { return Result(source: [], time: [], fps: fps, slowMotion: false, speed: 1) }
        if slowMotion && fps < src * (1 - sameRateTol) {
            return Result(source: Array(0..<pts.count), time: (0..<pts.count).map { Double($0) / fps }, fps: fps,
                          slowMotion: true, speed: fps / src)
        }
        let duration = (pts.last! - t0) + frameDur
        let n = max(1, Int((duration * fps).rounded()))
        var out: [Int] = [], times: [Double] = []
        out.reserveCapacity(n); times.reserveCapacity(n)
        var k = 0
        for i in 0..<n {
            let T = t0 + Double(i) / fps
            while k + 1 < pts.count && abs(pts[k + 1] - T) < abs(pts[k] - T) - 1e-9 { k += 1 }   // nearest, ties -> earlier
            out.append(k); times.append(Double(i) / fps)
        }
        return Result(source: out, time: times, fps: fps, slowMotion: false, speed: 1)
    }
}

struct CubeLUT {
    var title: String
    var size: Int
    var domainMin: [Float]
    var domainMax: [Float]
    /// size^3 RGB triples, red fastest (the .cube order, = a 3D texture's x / y / z).
    var rgb: [Float]

    struct ParseError: LocalizedError { var errorDescription: String? }

    static func load(_ url: URL) throws -> CubeLUT {
        guard let text = (try? String(contentsOf: url, encoding: .utf8)) ?? (try? String(contentsOf: url, encoding: .isoLatin1)) else {
            throw ParseError(errorDescription: "cannot read \(url.lastPathComponent)")
        }
        return try parse(text, name: url.lastPathComponent)
    }

    static func parse(_ text: String, name: String = "LUT") throws -> CubeLUT {
        var title = "", size = 0
        var dmin: [Float] = [0, 0, 0], dmax: [Float] = [1, 1, 1]
        var vals: [Float] = []
        for raw in text.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            let f = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
            let key = f[0].uppercased()
            switch key {
            case "TITLE": title = line.dropFirst(5).trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            case "LUT_3D_SIZE": size = Int(f.count > 1 ? f[1] : "") ?? 0
            case "LUT_1D_SIZE": throw ParseError(errorDescription: "\(name) is a 1D LUT; Stillpoint applies 3D .cube LUTs only")
            case "DOMAIN_MIN": dmin = f.dropFirst().compactMap { Float($0) }
            case "DOMAIN_MAX": dmax = f.dropFirst().compactMap { Float($0) }
            case "LUT_3D_INPUT_RANGE":
                if f.count >= 3, let a = Float(f[1]), let b = Float(f[2]) { dmin = [a, a, a]; dmax = [b, b, b] }
            default:
                if f.count == 3, let r = Float(f[0]), let g = Float(f[1]), let b = Float(f[2]) { vals += [r, g, b] }
                else if Float(f[0]) == nil { continue }      // unknown keyword (LUT_IN_VIDEO_RANGE etc.)
                else { throw ParseError(errorDescription: "\(name): bad data line '\(line)'") }
            }
        }
        guard size >= 2, size <= 256 else { throw ParseError(errorDescription: "\(name): no LUT_3D_SIZE (or out of range)") }
        guard vals.count == 3 * size * size * size else {
            throw ParseError(errorDescription: "\(name): \(vals.count / 3) entries, LUT_3D_SIZE \(size) needs \(size * size * size)")
        }
        guard dmin.count == 3, dmax.count == 3, zip(dmin, dmax).allSatisfy({ $0 < $1 }) else {
            throw ParseError(errorDescription: "\(name): bad DOMAIN_MIN / DOMAIN_MAX")
        }
        return CubeLUT(title: title.isEmpty ? name : title, size: size, domainMin: dmin, domainMax: dmax, rgb: vals)
    }

    /// RGBA float data for a size^3 3D texture (rgba32Float).
    var rgba: [Float] {
        var o = [Float](repeating: 1, count: 4 * size * size * size)
        for i in 0..<(size * size * size) { o[4 * i] = rgb[3 * i]; o[4 * i + 1] = rgb[3 * i + 1]; o[4 * i + 2] = rgb[3 * i + 2] }
        return o
    }

    /// Kr, Kb of a CoreMedia Y'CbCr matrix name (709 when unknown).
    static func lumaCoefficients(_ matrix: String?) -> (Float, Float) {
        guard let m = matrix else { return (0.2126, 0.0722) }
        if m.contains("601") || m.contains("SMPTE_C") { return (0.299, 0.114) }
        if m.contains("2020") { return (0.2627, 0.0593) }
        return (0.2126, 0.0722)
    }

    /// pp_lut's parameter block (app/renderer/post.metal).
    func params(fullRange: Bool, srcMatrix: String?, outMatrix: String?) -> [Float] {
        let (skr, skb) = Self.lumaCoefficients(srcMatrix), (okr, okb) = Self.lumaCoefficients(outMatrix)
        var L = [Float](repeating: 0, count: 16)
        L[0] = Float(size); L[1] = fullRange ? 1 : 0; L[2] = skr; L[3] = skb; L[4] = okr; L[5] = okb
        L[6] = domainMin[0]; L[7] = domainMin[1]; L[8] = domainMin[2]
        L[9] = domainMax[0]; L[10] = domainMax[1]; L[11] = domainMax[2]
        return L
    }
}
