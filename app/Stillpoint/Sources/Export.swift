// Export options (output size, aspect, frame rate / slow motion, quality, LUT, DJI metadata) and the inspector's
// Export section. The renderer does the work (app/renderer: ExportShared.swift computes the same sizes / frame
// counts there and here); the app passes the options to sprender through `app_bridge render` in the environment
// variable STILLPOINT_SPRENDER_ARGS (a JSON array), so the bridge's own arguments stay unchanged. With the default
// options nothing extra is passed: the export is byte-for-byte what it was before these options existed.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ExportOptions: Codable, Equatable {
    enum Quality: String, Codable, CaseIterable { case high, medium, small }
    var quality: Quality = .high
    var size = "source"              // source | 2.7k | 1440p | 1080p | 720p | custom
    var customWidth = 1600
    var aspect = "source"            // source | 16:9 | 4:3 | 1:1 | 4:5 | 9:16
    var fps: Double = 0              // 0 = the source rate
    var slowMotion = false
    var lutPath: String?
    var lutOn = false
    var lutPreview = true
    var keepDJIMeta = false

    static let sizes: [(String, String)] = [("source", "Source"), ("2.7k", "2.7K"), ("1440p", "1440p"), ("1080p", "1080p"),
                                            ("720p", "720p"), ("custom", "Custom")]
    static let aspects: [(String, String)] = [("source", "Source"), ("16:9", "16:9"), ("4:3", "4:3"), ("1:1", "1:1"),
                                              ("4:5", "4:5"), ("9:16", "9:16 vertical")]
    static let rates: [Double] = [0, 60, 59.94, 50, 30, 29.97, 25, 24, 23.976]

    var sizeArg: String { size == "custom" ? "w\(max(16, customWidth))" : size }
    var lutActive: Bool { lutOn && lutPath != nil }

    /// Output geometry for a plan of planW x planH (nil if the options are invalid).
    func geometry(planW: Int, planH: Int) -> ExportGeometry.Result? {
        ExportGeometry.output(planW: planW, planH: planH, size: sizeArg, aspect: aspect)
    }
    /// The output frame rate, and whether this export plays in slow motion (needs a rate really below the source's).
    func timing(srcFps: Double) -> (fps: Double, slowMotion: Bool, speed: Double) {
        guard fps > 0, srcFps > 0 else { return (srcFps, false, 1) }
        let f = FrameSchedule.normalize(fps)
        if abs(f / srcFps - 1) < FrameSchedule.sameRateTol { return (srcFps, false, 1) }
        let slow = slowMotion && f < srcFps * (1 - FrameSchedule.sameRateTol)
        return (f, slow, slow ? f / srcFps : 1)
    }
    func slowMotionAvailable(srcFps: Double) -> Bool {
        fps > 0 && srcFps > 0 && FrameSchedule.normalize(fps) < srcFps * (1 - FrameSchedule.sameRateTol)
    }

    /// HEVC bitrate: 180 / 100 / 50 Mb/s at the source's pixel rate, scaled by the output's pixel rate (so Source size
    /// at High = the 180 Mb/s of before), never under 8 Mb/s.
    func bitrateMbps(plan: (Int, Int), out: (Int, Int), srcFps: Double, outFps: Double) -> Double {
        let base: Double = quality == .high ? 180 : quality == .medium ? 100 : 50
        let ratio = (Double(out.0 * out.1) * outFps) / max(Double(plan.0 * plan.1) * srcFps, 1)
        let r = base * ratio
        return abs(ratio - 1) < 1e-9 ? base : max(8, (r * 10).rounded() / 10)
    }

    /// sprender arguments for these options (empty for the defaults).
    func sprenderArgs(preset: ExportPreset) -> [String] {
        var a: [String] = []
        if size != "source" { a += ["--out-size", sizeArg] }
        if aspect != "source" { a += ["--aspect", aspect] }
        if fps > 0 { a += ["--fps", String(format: "%.3f", fps)]; if slowMotion { a.append("--slowmo") } }
        if lutActive, let p = lutPath { a += ["--lut", p] }
        if keepDJIMeta { a.append("--keep-dji-meta") }
        if preset == .prores && quality != .high { a += ["--prores-profile", quality == .medium ? "422" : "lt"] }
        return a
    }

    func qualityLabel(_ preset: ExportPreset) -> String { Self.qualityLabel(preset, quality) }
    static func qualityLabel(_ preset: ExportPreset, _ q: Quality) -> String {
        if preset == .prores { return q == .high ? "422 HQ" : q == .medium ? "422" : "422 LT" }
        return q == .high ? "High · 180 Mb/s at source size" : q == .medium ? "Medium · 100 Mb/s" : "Small · 50 Mb/s"
    }
}

/// What an export of `clip` with these options will produce (for the UI line and the job).
struct ExportPlanInfo {
    var width: Int, height: Int
    var fps: Double
    var slowMotion: Bool
    var speed: Double
    var bitrateMbps: Double
    var durationS: Double
    var upscale: Bool
    var expectedBytes: Double
}

extension ExportOptions {
    @MainActor func info(for clip: Clip, preset: ExportPreset) -> ExportPlanInfo? {
        let pw = clip.plan?.outW ?? clip.probe?.width ?? 0, ph = clip.plan?.outH ?? clip.probe?.height ?? 0
        guard pw > 0, ph > 0, let g = geometry(planW: pw, planH: ph) else { return nil }
        let src = clip.probe?.fps ?? clip.plan.map { 1 / max($0.frameDuration, 1e-6) } ?? 59.94
        let t = timing(srcFps: src)
        let dur = (clip.probe?.durationS ?? 0) / t.speed
        let mbps = bitrateMbps(plan: (pw, ph), out: (g.outW, g.outH), srcFps: src, outFps: t.fps)
        let bps: Double
        if preset == .prores {
            let k = quality == .high ? 1.0 : quality == .medium ? 0.67 : 0.47
            bps = 3.55 * Double(g.outW * g.outH) * t.fps * k
        } else { bps = mbps * 1e6 }
        return ExportPlanInfo(width: g.outW, height: g.outH, fps: t.fps, slowMotion: t.slowMotion, speed: t.speed,
                              bitrateMbps: mbps, durationS: dur, upscale: g.upscale, expectedBytes: bps / 8 * dur)
    }
}

// MARK: - Inspector: Export

struct ExportSection: View {
    @EnvironmentObject var model: AppModel
    @ObservedObject var clip: Clip

    var body: some View {
        let o = model.exportOptions
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                SectionLabel(text: "Export")
                let n = model.analyzedClips.count
                if n > 1 {
                    Button("Export all \(n)") { model.export(model.analyzedClips) }
                        .buttonStyle(.plain).font(.system(size: 11, weight: .medium)).foregroundStyle(Theme.accent)
                }
            }
            SPSegmented(options: ExportPreset.allCases.map { ($0, $0.short) }, selection: $model.preset, height: 28)
            ExportOptionsGroup(srcFps: clip.probe?.fps ?? 59.94)
            if let i = o.info(for: clip, preset: model.preset) {
                Text(outputLine(i))
                    .font(.system(size: 11).monospacedDigit()).foregroundStyle(i.upscale ? Theme.warn : Theme.text3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 8) {
                Image(systemName: "folder.fill").font(.system(size: 12)).foregroundStyle(Theme.accent.opacity(0.9))
                Text(abbreviated(model.outputFolder.path)).font(.system(size: 12)).foregroundStyle(Theme.text2)
                    .lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 4)
                Button("Change…") { model.chooseOutputFolder() }.buttonStyle(SecondaryButtonStyle())
            }
            .padding(.leading, 10).padding(.trailing, 4).padding(.vertical, 4)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.black.opacity(0.25)))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Theme.hairline))
            Button { model.export([clip]) } label: {
                HStack(spacing: 6) { Image(systemName: "square.and.arrow.up"); Text("Export Clip") }
            }
            .buttonStyle(PrimaryButtonStyle(enabled: clip.isAnalyzed))
            .disabled(!clip.isAnalyzed)
            if !clip.isAnalyzed {
                Text("Analyze the clip first.").font(.system(size: 11)).foregroundStyle(Theme.text3)
            }
        }
    }

    private func outputLine(_ i: ExportPlanInfo) -> String {
        var s = "\(i.width)×\(i.height) · \(Fmt.fps(i.fps))"
        if i.slowMotion { s += String(format: " · slow motion %.2g× (no sound)", 1 / i.speed) }
        s += model.preset == .prores ? " · ProRes \(model.exportOptions.qualityLabel(.prores))"
                                     : String(format: " · %.0f Mb/s", i.bitrateMbps)
        if i.expectedBytes > 0 { s += " · ≈ \(Fmt.bytes(Int64(i.expectedBytes)))" }
        if i.upscale { s += " · upscaled: more pixels than the stabilised crop has" }
        return s
    }

    private func abbreviated(_ p: String) -> String {
        let home = NSHomeDirectory()
        return p.hasPrefix(home) ? "~" + p.dropFirst(home.count) : p
    }
}

/// Size / aspect / frame rate / quality / LUT / metadata rows (shared by the single-clip and batch inspectors).
struct ExportOptionsGroup: View {
    @EnvironmentObject var model: AppModel
    let srcFps: Double

    var body: some View {
        let o = model.exportOptions
        VStack(alignment: .leading, spacing: 0) {
            row("Size", value: sizeLabel(o)) {
                ForEach(ExportOptions.sizes, id: \.0) { k, t in
                    choice(t, on: o.size == k) { model.exportOptions.size = k }
                }
            }
            if o.size == "custom" {
                HStack {
                    Text("Width").font(.system(size: 11.5)).foregroundStyle(Theme.text3)
                    Spacer()
                    TextField("", value: $model.exportOptions.customWidth, format: .number)
                        .textFieldStyle(.plain).font(.spMono(11.5)).multilineTextAlignment(.trailing).frame(width: 70)
                    Text("px").font(.system(size: 11)).foregroundStyle(Theme.text3)
                }
                .padding(.horizontal, 12).padding(.bottom, 8)
            }
            divider
            row("Aspect", value: ExportOptions.aspects.first { $0.0 == o.aspect }?.1 ?? o.aspect) {
                ForEach(ExportOptions.aspects, id: \.0) { k, t in
                    choice(t, on: o.aspect == k) { model.exportOptions.aspect = k }
                }
            }
            if o.aspect != "source" {
                Text("A centred crop of the stabilised frame (shown in the viewer).")
                    .font(.system(size: 10.5)).foregroundStyle(Theme.text3)
                    .padding(.horizontal, 12).padding(.bottom, 8).padding(.top, -4)
            }
            divider
            row("Frame rate", value: o.fps > 0 ? Fmt.fps(o.fps) : "Source") {
                ForEach(ExportOptions.rates, id: \.self) { f in
                    choice(f == 0 ? "Source (\(Fmt.fps(srcFps)))" : Fmt.fps(f), on: o.fps == f) { model.exportOptions.fps = f }
                }
            }
            if o.slowMotionAvailable(srcFps: srcFps) {
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Slow motion").font(.system(size: 11.5, weight: .medium)).foregroundStyle(Theme.text2)
                        Text(o.slowMotion ? String(format: "Every frame at %@: %.2g× slower, no sound", Fmt.fps(o.fps), srcFps / FrameSchedule.normalize(o.fps))
                                          : "Off: real time, frames picked from the source (no blending)")
                            .font(.system(size: 10.5)).foregroundStyle(Theme.text3)
                    }
                    Spacer()
                    SPToggle(isOn: $model.exportOptions.slowMotion)
                }
                .padding(.horizontal, 12).padding(.bottom, 9)
            }
            divider
            row("Quality", value: model.preset == .prores ? o.qualityLabel(model.preset) : o.quality.rawValue.capitalized) {
                ForEach(ExportOptions.Quality.allCases, id: \.self) { q in
                    choice(ExportOptions.qualityLabel(model.preset, q), on: o.quality == q) { model.exportOptions.quality = q }
                }
            }
            divider
            lutRow
            divider
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Keep DJI metadata").font(.system(size: 11.5, weight: .medium)).foregroundStyle(Theme.text2)
                    Text("Copies the djmd / dbgi telemetry tracks (for overlays and re-analysis); real time only")
                        .font(.system(size: 10.5)).foregroundStyle(Theme.text3).fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                SPToggle(isOn: $model.exportOptions.keepDJIMeta)
            }
            .padding(.horizontal, 12).padding(.vertical, 9)
        }
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.black.opacity(0.22)))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Theme.hairline))
    }

    private var lutRow: some View {
        let o = model.exportOptions
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("LUT").font(.system(size: 11.5, weight: .medium)).foregroundStyle(Theme.text2)
                    Text(o.lutPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "None — e.g. D-Log M to Rec.709 (.cube)")
                        .font(.system(size: 10.5)).foregroundStyle(model.lutError != nil ? Theme.bad : Theme.text3)
                        .lineLimit(2).truncationMode(.middle).fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button(o.lutPath == nil ? "Load…" : "Change…") { model.chooseLUT() }.buttonStyle(SecondaryButtonStyle())
                if o.lutPath != nil { SPToggle(isOn: $model.exportOptions.lutOn) }
            }
            if let e = model.lutError {
                Text(e).font(.system(size: 10.5)).foregroundStyle(Theme.bad).fixedSize(horizontal: false, vertical: true)
            } else if o.lutActive {
                HStack(spacing: 8) {
                    Text("Show in the viewer").font(.system(size: 10.5)).foregroundStyle(Theme.text3)
                    Spacer()
                    SPToggle(isOn: $model.exportOptions.lutPreview)
                }
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 9)
    }

    private func sizeLabel(_ o: ExportOptions) -> String {
        o.size == "custom" ? "\(o.customWidth) px wide" : ExportOptions.sizes.first { $0.0 == o.size }?.1 ?? o.size
    }

    private var divider: some View { Rectangle().fill(Theme.hairline).frame(height: 1).padding(.leading, 12) }

    private func choice(_ t: String, on: Bool, _ action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                Image(systemName: "checkmark").font(.system(size: 10, weight: .bold)).opacity(on ? 1 : 0)
                Text(t).font(.system(size: 12))
                Spacer()
            }
            .padding(.horizontal, 10).padding(.vertical, 5).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func row<C: View>(_ title: String, value: String, @ViewBuilder choices: @escaping () -> C) -> some View {
        DropdownRow(title: title, value: value, choices: choices)
    }
}

/// "Title ........ Value ⌄" — a pure-SwiftUI row (snapshots render it) that opens a popover with the choices.
struct DropdownRow<C: View>: View {
    let title: String
    let value: String
    @ViewBuilder let choices: () -> C
    @State private var open = false

    var body: some View {
        Button { open.toggle() } label: {
            HStack {
                Text(title).font(.system(size: 11.5, weight: .medium)).foregroundStyle(Theme.text2)
                Spacer()
                Text(value).font(.system(size: 11.5)).foregroundStyle(Theme.text)
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 8.5, weight: .semibold)).foregroundStyle(Theme.text3)
            }
            .padding(.horizontal, 12).padding(.vertical, 9).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .popover(isPresented: $open, arrowEdge: .leading) {
            VStack(alignment: .leading, spacing: 0) { choices() }
                .padding(6).frame(minWidth: 170)
                .simultaneousGesture(TapGesture().onEnded { open = false })
        }
    }
}
