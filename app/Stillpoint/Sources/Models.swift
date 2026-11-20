// App state: clips (probe, thumbnail, cached analysis), the analysis queue (one clip at a time, with a stall
// watchdog), pre-flight checks, the export queue.
import AVFoundation
import AppKit
import SwiftUI
import UniformTypeIdentifiers

enum ExportPreset: String, CaseIterable, Identifiable, Codable {
    case hevc10, hevcFast, prores
    var id: String { rawValue }
    var title: String {
        switch self {
        case .hevc10: return "HEVC 10-bit"
        case .hevcFast: return "HEVC Fast"
        case .prores: return "ProRes 422 HQ"
        }
    }
    var short: String {
        switch self {
        case .hevc10: return "HEVC 10-bit"
        case .hevcFast: return "HEVC Fast"
        case .prores: return "ProRes HQ"
        }
    }
    var detail: String {
        switch self {
        case .hevc10: return "180 Mb/s, best quality. For upload and archive."
        case .hevcFast: return "180 Mb/s, speed-priority encoder. Quick turnarounds."
        case .prores: return "Edit-ready intraframe. Large files (≈13 GB/min at 4K60)."
        }
    }
    var codec: String {
        switch self {
        case .hevc10: return "hevc10"
        case .hevcFast: return "hevc10-speed"
        case .prores: return "prores"
        }
    }
}

/// Why an analysis did not finish — shown in the error panel with the engine's last stderr lines.
struct FailureInfo: Equatable {
    var title: String
    var message: String
    var details: [String] = []
    var canRetry = true
}

enum AnalysisPhase: Equatable {
    case idle, queued, running, failed(FailureInfo), cancelled
}

/// What the user sees before starting an analysis.
struct Preflight: Equatable {
    enum Level: Equatable { case info, warn, block }
    struct Item: Equatable, Hashable { var level: Level; var icon: String; var text: String }
    var duration: Double
    var estimate: Double
    var estimateBasis: String
    var freeBytes: Int64?
    var frameCacheBytes: Int64
    var tempBytes: Int64
    var minFreeBytes: Int64
    var frameCacheFits: Bool
    var items: [Item]
    var blocked: Bool { items.contains { $0.level == .block } }
}

@MainActor
final class Clip: ObservableObject, Identifiable {
    let id = UUID()
    let url: URL
    @Published var probe: ProbeInfo?
    @Published var probing = true
    @Published var probeError: String?
    @Published var thumbnail: CGImage?
    @Published var manifest: AnalysisManifest?
    @Published var plan: PlanFile?
    @Published var phase: AnalysisPhase = .idle
    @Published var progress: BridgeProgress?
    @Published var smoothness: Double = 1.0
    @Published var fovDeg: Double = 100
    // engine v5 options (start values: the engine's per-camera defaults from probe, or the cached analysis')
    @Published var horizonLock = false
    @Published var horizonStrength: Double = 1.0
    @Published var rollLimitDeg: Double = 0
    @Published var fill = false
    @Published var maxQuality = false          // mesh residual
    /// Seconds since the running analysis last reported progress (published once it passes the stall threshold).
    @Published var stallSeconds = 0
    /// CPU activity of the engine's process group over the last few seconds (nil = not sampled yet).
    @Published var engineBusy: Bool?
    @Published var notices: [String] = []
    @Published var elapsed: Double = 0
    /// report.json's gyro-health block, if the engine wrote one (feature-detected; nil = show nothing).
    @Published var gyroHealth: GyroHealth?
    /// Source volume facts (removable media warning).
    var volumeName: String?
    var onRemovableMedia = false
    var job: BridgeJob?
    var lastLog: [String] = []
    var runStartedAt: Date?
    var lastProgressAt: Date?
    var runEstimate: Double?
    var runFactor: Double = 1

    init(url: URL) { self.url = url }

    var name: String { url.lastPathComponent }
    /// Short list name: DJI_20260926153751_0005_D.MP4 -> DJI_0005_D (the timestamp is in the tooltip); DJI_0034.MP4 -> DJI_0034.
    var displayName: String {
        let stem = url.deletingPathExtension().lastPathComponent
        let parts = stem.split(separator: "_")
        if parts.count == 4, parts[0] == "DJI", parts[1].count == 14, parts[1].allSatisfy(\.isNumber) {
            return "DJI_\(parts[2])_\(parts[3])"
        }
        return stem
    }
    /// "Sep 26, 15:37" from DJI's timestamped file names.
    var recordedLabel: String? {
        let parts = url.deletingPathExtension().lastPathComponent.split(separator: "_")
        guard parts.count == 4, parts[1].count == 14 else { return nil }
        let f = DateFormatter(); f.dateFormat = "yyyyMMddHHmmss"
        guard let d = f.date(from: String(parts[1])) else { return nil }
        let o = DateFormatter(); o.dateFormat = "MMM d, HH:mm"
        return o.string(from: d)
    }
    var analysisDir: URL { EngineConfig.analysisDir(for: url) }
    var isAnalyzed: Bool { manifest != nil && plan != nil }
    var isBusy: Bool { phase == .running || phase == .queued }
    var isStalled: Bool { phase == .running && stallSeconds >= Int(AppModel.stallThreshold) }
    var failure: FailureInfo? { if case .failed(let f) = phase { return f }; return nil }
    var fovRange: ClosedRange<Double> {
        guard let f = probe?.fov, f.maxDeg > f.minDeg else { return 85...115 }
        return f.minDeg...f.maxDeg
    }
    var settingsChanged: Bool { !changedSettings.isEmpty }
    /// The controls that differ from the cached analysis (the "Settings changed" banner names them).
    var changedSettings: [String] {
        guard let m = manifest else { return [] }
        let p = m.params
        var out: [String] = []
        if abs(p.smoothness - smoothness) > 0.005 { out.append("Smoothness") }
        if abs((p.fovDeg ?? fovDeg) - fovDeg) > 0.05 { out.append("Field of view") }
        let hl = effectiveHorizonLock
        if p.horizonLock != hl {
            out.append("Horizon lock")
        } else if hl {
            let ms = p.horizonStrength ?? 1.0, mr = p.rollLimitDeg ?? 0
            if abs(ms - horizonStrength) > 0.005 || abs(mr - rollLimitDeg) > 0.25 { out.append("Horizon lock") }
        }
        if (p.fill ?? false) != effectiveFill { out.append("Full-frame fill") }
        if (p.mesh ?? false) != effectiveMaxQuality { out.append("Max quality") }
        return out
    }

    // MARK: engine v5 options

    var options: EngineOptions? { probe?.options }
    /// (Before the probe has answered, a cached analysis' settings are taken as valid.)
    var horizonSupported: Bool {
        guard let p = probe else { return true }
        return p.options.map { $0.isSupported("horizon") } ?? (p.horizonLockSupported ?? false)
    }
    var fillSupported: Bool { probe == nil || (options?.isSupported("fill") ?? false) }
    var meshSupported: Bool { probe == nil || (options?.isSupported("mesh") ?? false) }
    /// Per-camera caveat for an option (e.g. horizon lock on the O4 Pro), from the engine.
    func note(_ option: String) -> String? { options?.notes?[option] }
    /// Why an option cannot be switched on now (the engine cannot combine it with one that is on), else nil.
    var fillBlockedBy: String? {
        maxQuality && (options?.excludes("fill", "mesh") ?? true) ? "Max quality" : nil
    }
    var maxQualityBlockedBy: String? {
        fill && (options?.excludes("fill", "mesh") ?? true) ? "Full-frame fill" : nil
    }
    /// What an analysis started now would use.
    var effectiveHorizonLock: Bool { horizonLock && horizonSupported }
    var effectiveFill: Bool { fill && fillSupported }
    var effectiveMaxQuality: Bool { maxQuality && meshSupported && !(effectiveFill && (options?.excludes("fill", "mesh") ?? true)) }

    /// Start values from the engine's defaults for this camera (a clip without a cached analysis).
    func applyDefaults(_ o: EngineOptions?) {
        guard let d = o?.defaults else { return }
        let strength = d.horizonLock ?? 0
        horizonLock = strength > 0
        horizonStrength = (strength > 0 ? strength : (d.horizonStrength ?? 1)).clamped(o?.strengthRange.lowerBound ?? 0.1, 1)
        rollLimitDeg = (d.rollLimitDeg ?? 0).clamped(0, o?.rollLimitRange.upperBound ?? 45)
        fill = d.fill ?? false
        maxQuality = d.mesh ?? false
        if fill && maxQuality && (o?.excludes("fill", "mesh") ?? true) { maxQuality = false }   // engine can't do both
    }

    /// The settings of a cached analysis (fields an older manifest lacks keep their current value).
    func applyParams(_ p: AnalysisParams) {
        smoothness = p.smoothness
        if let f = p.fovDeg { fovDeg = f }
        horizonLock = p.horizonLock
        if p.horizonLock, let s = p.horizonStrength, s > 0 { horizonStrength = s }
        if p.horizonLock, let r = p.rollLimitDeg { rollLimitDeg = r }
        fill = p.fill ?? false
        maxQuality = p.mesh ?? false
    }

    /// Analysis time relative to a run without the options (the engine's factors).
    var optionTimeFactor: Double {
        var f = 1.0
        if effectiveMaxQuality { f *= options?.timeFactor?["mesh"] ?? 1.4 }
        if effectiveFill { f *= options?.timeFactor?["fill"] ?? 1.0 }
        return f
    }

    /// `app_bridge analyze` arguments for the current settings. Every option the app shows is sent explicitly, so
    /// the analysis runs exactly what the panel says; timecal (no control) is left to the engine's default.
    var analyzeArgs: [String] {
        var a = ["analyze", url.path, "--out", analysisDir.path,
                 "--smoothness", String(format: "%.3f", smoothness), "--fov", String(format: "%.2f", fovDeg)]
        if options != nil || horizonSupported {      // explicit 0 when unsupported: never the camera default
            a += ["--horizon-lock", String(format: "%.3f", effectiveHorizonLock ? horizonStrength : 0),
                  "--roll-limit", String(format: "%.2f", effectiveHorizonLock ? rollLimitDeg : 0)]
        }
        if fillSupported { a.append(effectiveFill ? "--fill" : "--no-fill") }
        if meshSupported { a.append(effectiveMaxQuality ? "--mesh" : "--no-mesh") }
        return a
    }
    var canAnalyze: Bool { probe?.supported == true && !isBusy }
    /// Time left: the engine's own ETA once it has one, before that the pre-flight estimate minus elapsed time.
    var etaSeconds: Double? {
        if let e = progress?.eta { return e }
        guard let est = runEstimate, phase == .running else { return nil }
        return max(est - elapsed, 0)
    }
    var etaIsEngine: Bool { progress?.eta != nil }
}

@MainActor
final class ExportJob: ObservableObject, Identifiable {
    enum State: Equatable { case queued, running, done, failed(String), cancelled }
    let id = UUID()
    let clip: Clip
    let preset: ExportPreset
    let output: URL
    let planPath: String
    var options = ExportOptions()
    var info: ExportPlanInfo?
    /// Lines sprender printed about the export options ("META kept djmd 3029 samples, ...").
    @Published var notes: [String] = []
    var isFinished: Bool { state != .queued && state != .running }
    var failureMessage: String? { if case .failed(let m) = state { return m }; return nil }

    /// `app_bridge render` arguments (unchanged from before the export options) and sprender's extra arguments.
    var bridgeArgs: [String] {
        ["render", clip.url.path, "--plan", planPath, "--out", output.path, "--codec", preset.codec,
         "--bitrate-mbps", Fmt.mbps(info?.bitrateMbps ?? 180)]
    }
    var sprenderArgs: [String] { options.sprenderArgs(preset: preset) }
    @Published var state: State = .queued
    @Published var fraction: Double = 0
    @Published var message = ""
    @Published var eta: Double?
    @Published var bytes: Int64?
    @Published var seconds: Double?
    var job: BridgeJob?

    init(clip: Clip, preset: ExportPreset, output: URL, planPath: String) {
        self.clip = clip
        self.preset = preset
        self.output = output
        self.planPath = planPath
    }
}

/// Analysis speed on this Mac: seconds of analysis per second of clip, from the timings of previous runs.
struct SpeedHistory: Codable {
    struct Entry: Codable {
        var durationS: Double; var seconds: Double; var frameCache: Bool?; var date: Date; var clip: String?
        var factor: Double?            // the run's option time factor (Max quality runs are slower by design)
    }
    var entries: [Entry] = []
    static let defaultRatio = 3.0          // measured on the fixed engine: ~160 s per 50 s O3 clip
    static let overhead = 30.0             // fixed start-up / path / write cost of a run (a 4.5 s clip takes ~45 s)
    static let minDuration = 15.0          // shorter clips are dominated by the fixed overhead: they say little about speed

    static func load() -> SpeedHistory {
        guard let d = try? Data(contentsOf: EngineConfig.speedHistory) else { return SpeedHistory() }
        let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
        return (try? dec.decode(SpeedHistory.self, from: d)) ?? SpeedHistory()
    }
    func save() {
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601; enc.outputFormatting = [.prettyPrinted]
        guard let d = try? enc.encode(self) else { return }
        try? FileManager.default.createDirectory(at: EngineConfig.supportRoot, withIntermediateDirectories: true)
        try? d.write(to: EngineConfig.speedHistory, options: .atomic)
    }
    mutating func add(durationS: Double, seconds: Double, frameCache: Bool?, clip: String, factor: Double = 1) {
        guard durationS > 0, seconds > 0 else { return }
        entries.append(Entry(durationS: durationS, seconds: seconds, frameCache: frameCache, date: Date(), clip: clip,
                             factor: factor == 1 ? nil : factor))
        if entries.count > 40 { entries.removeFirst(entries.count - 40) }
    }
    /// Timings of earlier analyses on this Mac (report.json of cached analyses made by the current, frame-cache engine
    /// — reports with timings.decode_s; older engines were 3-10x slower and would mislead).
    static func seedFromReports() -> [Entry] {
        let fm = FileManager.default
        var out: [Entry] = []
        for d in (try? fm.contentsOfDirectory(at: EngineConfig.analyses, includingPropertiesForKeys: nil)) ?? [] {
            guard let data = try? Data(contentsOf: d.appendingPathComponent("report.json")),
                  let r = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let t = r["timings"] as? [String: Any], t["decode_s"] != nil || t["x_realtime"] != nil,
                  let total = t["total_s"] as? Double, let n = r["n_frames"] as? Int, let fps = r["fps"] as? Double, fps > 0
            else { continue }
            let man = (try? Data(contentsOf: d.appendingPathComponent("stillpoint_app.json")))
                .flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] }
            let secs = (man?["seconds"] as? Double) ?? total
            let date = (try? fm.attributesOfItem(atPath: d.appendingPathComponent("report.json").path)[.modificationDate] as? Date) ?? Date()
            out.append(Entry(durationS: Double(n) / fps, seconds: secs, frameCache: true, date: date, clip: d.lastPathComponent))
        }
        return out.sorted { $0.date < $1.date }
    }

    /// (seconds of analysis per clip second beyond the fixed overhead, how many runs it is based on):
    /// median over the latest 6 runs, longer clips first (they measure the per-frame speed best).
    func ratio(frameCache: Bool) -> (Double, Int) {
        let ok = entries.filter { $0.durationS >= Self.minDuration && ($0.frameCache ?? frameCache) == frameCache }
            .suffix(12).sorted { $0.durationS > $1.durationS }.prefix(6)
        guard !ok.isEmpty else { return (Self.defaultRatio, 0) }
        let r = ok.map { max(0.5, ($0.seconds - Self.overhead) / max($0.factor ?? 1, 0.1) / $0.durationS) }.sorted()
        return (r[r.count / 2], ok.count)
    }
    func estimate(duration: Double, frameCache: Bool, factor: Double = 1) -> (Double, Int) {
        let (r, n) = ratio(frameCache: frameCache)
        return (Self.overhead + r * duration * factor, n)
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var clips: [Clip] = []
    @Published var selectedID: UUID? {
        didSet { if oldValue != selectedID { selectionChanged() } }
    }
    @Published var exports: [ExportJob] = []
    @Published var preset: ExportPreset {
        didSet { Self.prefs.set(preset.rawValue, forKey: "exportPreset") }
    }
    @Published var outputFolder: URL {
        didSet { Self.prefs.set(outputFolder.path, forKey: "outputFolder") }
    }
    /// Size / aspect / frame rate / quality / LUT / metadata (Export.swift). Persisted as JSON.
    @Published var exportOptions: ExportOptions {
        didSet {
            if let d = try? JSONEncoder().encode(exportOptions) { Self.prefs.set(d, forKey: "exportOptions") }
            if exportOptions.lutPath != oldValue.lutPath || exportOptions.lutOn != oldValue.lutOn
                || exportOptions.lutPreview != oldValue.lutPreview { updateLUT() }
        }
    }
    @Published private(set) var lutError: String?
    /// The loaded LUT (preview + snapshot); nil when off or unreadable.
    @Published private(set) var previewLUT: PreviewLUT?
    /// Clips picked for a batch (⌘-click / ⇧-click in the list); the inspector shows the batch panel for 2 or more.
    @Published var batchSelection: Set<UUID> = []
    /// The running (or last finished) batch.
    @Published var batch: BatchRun?
    @Published var enginePath: String {
        didSet {
            EngineConfig.rootPath = enginePath
            WarpEngine.reset()
            engineProblems = EngineConfig.problems()
        }
    }
    @Published var engineProblems: [String] = []
    @Published var dropTargeted = false
    /// Snapshot mode only: the still (rendered by the preview kernel) shown in place of the player layer.
    @Published var snapshotFrame: CGImage?
    /// Clips waiting for / running analysis, in order (for the sidebar queue panel).
    @Published private(set) var analysisQueueView: [Clip] = []
    /// The one-time copy of the old iCloud-synced analysis cache has finished.
    @Published private(set) var migrationDone = false
    let player = PlayerController()
    var speed = SpeedHistory.load()

    /// A running analysis that has not reported progress for this long shows the "Still working" banner.
    static var stallThreshold: TimeInterval = 45
    static let minFreeBytes: Int64 = 3_000_000_000
    static let warnFreeBytes: Int64 = 10_000_000_000

    private var probeQueue: [Clip] = []
    private var probesRunning = 0
    private var analysisQueue: [Clip] = []
    private(set) var analysisRunning: Clip?
    private var exportRunning: ExportJob?
    private var watchdog: Timer?
    private var cpuSample: (Date, [pid_t: Double])?
    private var allJobs: [BridgeJob] = []
    /// Headless snapshot/selftest mode: never start processes or players.
    var headless = false

    /// Where the export preset / output folder live. The headless modes (--selftest-app, --snapshot) switch this to a
    /// throwaway suite so a test (even one killed half-way) can never change the user's real settings.
    static var prefs: UserDefaults = .standard
    static func useHeadlessPrefs() {
        let name = "com.jimmybittleston.stillpoint.headless"
        UserDefaults().removePersistentDomain(forName: name)
        prefs = UserDefaults(suiteName: name) ?? .standard
    }

    init(headless: Bool = false) {
        self.headless = headless
        let d = Self.prefs
        preset = ExportPreset(rawValue: d.string(forKey: "exportPreset") ?? "") ?? .hevc10
        let movies = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Movies")
        outputFolder = URL(fileURLWithPath: d.string(forKey: "outputFolder") ?? movies.appendingPathComponent("Stillpoint").path)
        exportOptions = d.data(forKey: "exportOptions").flatMap { try? JSONDecoder().decode(ExportOptions.self, from: $0) } ?? ExportOptions()
        enginePath = EngineConfig.rootPath
        engineProblems = EngineConfig.problems()
        migrateInBackground()
        updateLUT()
    }

    // MARK: LUT

    func chooseLUT() {
        let p = NSOpenPanel()
        p.allowedContentTypes = [UTType(filenameExtension: "cube") ?? .data]
        p.allowsOtherFileTypes = true
        p.prompt = "Use LUT"
        p.message = "Choose a 3D .cube LUT (for example DJI's D-Log M to Rec.709)"
        if let cur = exportOptions.lutPath { p.directoryURL = URL(fileURLWithPath: cur).deletingLastPathComponent() }
        if p.runModal() == .OK, let u = p.url { setLUT(u) }
    }

    func setLUT(_ url: URL?) {
        var o = exportOptions
        o.lutPath = url?.path
        o.lutOn = url != nil
        exportOptions = o
    }

    /// Load the LUT for the viewer (and check it parses: an unreadable LUT is reported, never silently skipped).
    func updateLUT() {
        guard let path = exportOptions.lutPath else { lutError = nil; previewLUT = nil; applyPreviewLUT(); return }
        do {
            let engine = try WarpEngine.shared()
            if previewLUT?.url.path != path { previewLUT = try PreviewLUT(url: URL(fileURLWithPath: path), device: engine.device) }
            lutError = engine.psoLUT == nil ? "app/renderer/post.metal not found: the viewer cannot show the LUT" : nil
        } catch {
            previewLUT = nil
            lutError = "Cannot use this LUT: \(error.localizedDescription)"
        }
        applyPreviewLUT()
    }

    /// The LUT the viewer applies (nil = ungraded).
    var activePreviewLUT: PreviewLUT? {
        exportOptions.lutActive && exportOptions.lutPreview ? previewLUT : nil
    }
    private func applyPreviewLUT() {
        if player.settings.lut !== activePreviewLUT { player.settings.lut = activePreviewLUT }
    }

    var selected: Clip? { clips.first { $0.id == selectedID } }
    var analyzedClips: [Clip] { clips.filter { $0.isAnalyzed } }

    /// Copy analyses from the old iCloud-synced cache (work/app/analyses) once, off the main thread (reading the
    /// synced Desktop can block), then pick them up for clips already in the list.
    private func migrateInBackground() {
        let seedHistory = !FileManager.default.fileExists(atPath: EngineConfig.speedHistory.path)
        Task.detached(priority: .utility) {
            let moved = AnalysisStore.migrateLegacy()
            let seeds = seedHistory ? SpeedHistory.seedFromReports() : []
            await MainActor.run {
                if !seeds.isEmpty && self.speed.entries.isEmpty {
                    self.speed.entries = seeds
                    self.speed.save()
                }
                if moved.isEmpty { self.migrationDone = true }
            }
            guard !moved.isEmpty else { return }
            await MainActor.run {
                for c in self.clips where c.manifest == nil && !c.isBusy { self.loadCachedAnalysis(c) }
                if let c = self.selected, c.isAnalyzed, !self.headless { self.player.setPlan(c.plan) }
                self.migrationDone = true
            }
        }
    }

    // MARK: adding clips

    static let videoExtensions: Set<String> = ["mp4", "mov", "m4v"]

    func add(_ urls: [URL]) {
        var files: [URL] = []
        let fm = FileManager.default
        for u in urls {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: u.path, isDirectory: &isDir) else { continue }
            if isDir.boolValue {
                let items = (try? fm.contentsOfDirectory(at: u, includingPropertiesForKeys: nil)) ?? []
                files += items.filter { Self.videoExtensions.contains($0.pathExtension.lowercased()) && !$0.lastPathComponent.hasPrefix("._") }
                    .sorted { $0.lastPathComponent < $1.lastPathComponent }
            } else if Self.videoExtensions.contains(u.pathExtension.lowercased()) {
                files.append(u)
            }
        }
        var firstNew: Clip?
        for f in files {
            let std = f.standardizedFileURL
            if clips.contains(where: { $0.url.standardizedFileURL == std }) { continue }
            let c = Clip(url: std)
            if let v = try? std.resourceValues(forKeys: [.volumeIsRemovableKey, .volumeIsEjectableKey, .volumeIsInternalKey,
                                                         .volumeLocalizedNameKey, .volumeIsRootFileSystemKey]) {
                c.volumeName = v.volumeLocalizedName
                c.onRemovableMedia = (v.volumeIsRootFileSystem != true)
                    && (v.volumeIsRemovable == true || v.volumeIsEjectable == true || v.volumeIsInternal == false)
            }
            clips.append(c)
            firstNew = firstNew ?? c
            loadCachedAnalysis(c)
            if !headless {
                probeQueue.append(c)
                loadThumbnail(c)
            }
        }
        pumpProbes()
        if let firstNew, selectedID == nil || selected == nil { selectedID = firstNew.id }
    }

    func remove(_ clip: Clip) {
        batchSelection.remove(clip.id)
        cancelAnalysis(clip)
        clips.removeAll { $0.id == clip.id }
        if selectedID == clip.id { selectedID = clips.first?.id }
    }

    func openPanel() {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = true
        p.canChooseDirectories = true
        p.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie, .movie]
        p.prompt = "Add Clips"
        p.message = "Choose DJI clips recorded with EIS off"
        if p.runModal() == .OK { add(p.urls) }
    }

    func chooseOutputFolder() {
        let p = NSOpenPanel()
        p.canChooseFiles = false
        p.canChooseDirectories = true
        p.canCreateDirectories = true
        p.directoryURL = outputFolder
        p.prompt = "Choose"
        if p.runModal() == .OK, let u = p.url { outputFolder = u }
    }

    private func track(_ job: BridgeJob) {
        allJobs.removeAll { !$0.isRunning && !$0.groupAlive }
        allJobs.append(job)
        startedGroups.append(job.pid)
    }
    /// Every process group this model started (tests check none of them survives).
    private(set) var startedGroups: [pid_t] = []

    private func pumpProbes() {
        while probesRunning < 2, !probeQueue.isEmpty {
            let c = probeQueue.removeFirst()
            probesRunning += 1
            let job = BridgeJob(["probe", c.url.path])
            job.onEvent = { [weak c] ev in
                guard let c else { return }
                switch ev {
                case .result(let obj, _):
                    if let p = ProbeInfo.decode(result: obj) {
                        c.probe = p
                        if c.manifest == nil {
                            c.fovDeg = p.fov?.defaultDeg ?? 100
                            c.applyDefaults(p.options)
                        }
                        c.fovDeg = c.fovDeg.clamped(c.fovRange.lowerBound, c.fovRange.upperBound)
                    } else {
                        c.probeError = "Could not read clip info"
                    }
                case .error(_, let msg): c.probeError = msg
                default: break
                }
            }
            job.onExit = { [weak self, weak c] exit in
                guard let self else { return }
                if let c {
                    c.probing = false
                    if !exit.sawTerminal && c.probe == nil {
                        c.probeError = "Engine failed to start (\(exit.describe)). " + (exit.stderrTail.last ?? "")
                    }
                }
                self.probesRunning -= 1
                self.advanceBatch()
                self.pumpProbes()
            }
            do { try job.start(); track(job) } catch {
                c.probing = false
                c.probeError = "Cannot run the engine: \(error.localizedDescription)"
                probesRunning -= 1
            }
        }
    }

    private func loadThumbnail(_ c: Clip) {
        let url = c.url
        Task.detached(priority: .utility) {
            let asset = AVURLAsset(url: url)
            let gen = AVAssetImageGenerator(asset: asset)
            gen.maximumSize = CGSize(width: 480, height: 270)
            gen.appliesPreferredTrackTransform = true
            gen.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 2)
            gen.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 2)
            let dur = (try? await asset.load(.duration).seconds) ?? 0
            let t = CMTime(seconds: min(max(dur * 0.3, 0), 8), preferredTimescale: 600)
            if let (img, _) = try? await gen.image(at: t) {
                await MainActor.run { c.thumbnail = img }
            }
        }
    }

    /// Load a finished analysis from the per-clip cache, if it belongs to this exact file.
    func loadCachedAnalysis(_ c: Clip) {
        guard let m = JSONIO.loadManifest(c.analysisDir), let id = fileIdentity(c.url),
              m.clip.sizeBytes == id.size, m.clip.mtimeNs == id.mtimeNs else { return }
        guard let plan = try? PlanFile(url: URL(fileURLWithPath: m.plan)) else { return }
        c.manifest = m
        c.plan = plan
        c.applyParams(m.params)
        c.gyroHealth = GyroHealth.load(c.analysisDir)
    }

    // MARK: selection / preview

    private func selectionChanged() {
        guard !headless else { return }
        if let c = selected { player.load(url: c.url, plan: c.plan) } else { player.unload() }
    }

    // MARK: pre-flight

    /// Clip length, time estimate from this Mac's measured speed, scratch space and source-volume checks.
    func preflight(_ c: Clip) -> Preflight? {
        guard let p = c.probe else { return nil }
        let free = freeBytes(at: EngineConfig.supportRoot)
        let cache = p.scratch?.frameCacheBytes ?? 0
        let temp = max(p.scratch?.tempBytes ?? 0, cache)
        let minFree = max(p.scratch?.minFreeBytes ?? 0, Self.minFreeBytes)
        let fits = free.map { $0 - cache >= minFree } ?? true
        let (estimate, n) = speed.estimate(duration: p.durationS, frameCache: cache > 0 && fits, factor: c.optionTimeFactor)
        var basis = n > 0 ? "from \(n) recent analys\(n == 1 ? "is" : "es") on this Mac"
                          : "30 s + 3× the clip length until this Mac has timed runs"
        if c.effectiveMaxQuality { basis += "; Max quality adds its extra tracking passes" }
        var items: [Preflight.Item] = []
        if let free {
            if free < minFree {
                items.append(.init(level: .block, icon: "externaldrive.badge.xmark",
                                   text: "Only \(Fmt.gb(free)) free — analysis needs at least \(Fmt.gb(minFree)). Free up disk space first."))
            } else if !fits {
                items.append(.init(level: .warn, icon: "internaldrive",
                                   text: "Not enough room for the \(Fmt.gb(cache)) frame cache (\(Fmt.gb(free)) free): frames will be decoded again for each pass, so it will take longer than estimated."))
                if n == 0 { basis += "; longer without the frame cache" }
            } else if free < Self.warnFreeBytes {
                items.append(.init(level: .warn, icon: "internaldrive",
                                   text: "Disk is nearly full: \(Fmt.gb(free)) free\(temp > 0 ? "; the analysis uses up to \(Fmt.gb(temp)) of it temporarily" : "")."))
            }
        }
        if c.onRemovableMedia {
            items.append(.init(level: .warn, icon: "sdcard",
                               text: "The clip is on \(c.volumeName.map { "“\($0)”" } ?? "removable media"). The analysis reads it directly — keep it connected. Copying the clip to this Mac first is faster."))
        }
        return Preflight(duration: p.durationS, estimate: estimate, estimateBasis: basis, freeBytes: free,
                         frameCacheBytes: cache, tempBytes: temp, minFreeBytes: minFree, frameCacheFits: fits, items: items)
    }

    // MARK: analysis queue

    func analyze(_ c: Clip) {
        guard c.canAnalyze else { return }
        if let pf = preflight(c), pf.blocked {
            c.phase = .failed(FailureInfo(title: "Not enough disk space",
                                          message: pf.items.first { $0.level == .block }?.text ?? "Free up disk space first.",
                                          canRetry: true))
            return
        }
        c.phase = .queued
        c.progress = nil
        c.stallSeconds = 0
        c.notices = []
        analysisQueue.append(c)
        refreshQueueView()
        pumpAnalysis()
    }

    func retry(_ c: Clip) {
        if case .failed = c.phase { c.phase = .idle }
        analyze(c)
    }

    func cancelAnalysis(_ c: Clip) {
        if let i = analysisQueue.firstIndex(where: { $0.id == c.id }) {
            analysisQueue.remove(at: i)
            c.phase = .idle
            refreshQueueView()
        }
        if analysisRunning?.id == c.id { c.job?.cancel() }
    }

    /// Snapshot mode only: show these clips in the queue panel.
    func _snapshotQueue(_ cs: [Clip]) { if headless { analysisQueueView = cs } }

    private func refreshQueueView() {
        analysisQueueView = (analysisRunning.map { [$0] } ?? []) + analysisQueue
    }

    private func pumpAnalysis() {
        guard analysisRunning == nil, !analysisQueue.isEmpty, !headless else { refreshQueueView(); return }
        let c = analysisQueue.removeFirst()
        analysisRunning = c
        c.phase = .running
        c.lastLog = []
        c.runStartedAt = Date()
        c.lastProgressAt = nil
        c.elapsed = 0
        c.stallSeconds = 0
        c.engineBusy = nil
        c.runEstimate = preflight(c)?.estimate
        c.runFactor = c.optionTimeFactor
        let job = BridgeJob(c.analyzeArgs)
        c.job = job
        var failure: (String, String)?
        var cancelled = false
        job.onEvent = { [weak c] ev in
            guard let c else { return }
            switch ev {
            case .progress(let p):
                c.progress = p
                c.lastProgressAt = Date()
                if c.stallSeconds != 0 { c.stallSeconds = 0 }
            case .log(let s):
                c.lastLog.append(s)
                if c.lastLog.count > 60 { c.lastLog.removeFirst() }
            case .notice(_, let m): c.notices.append(m)
            case .result: break
            case .error(let code, let msg): failure = (code, msg)
            case .cancelled: cancelled = true
            }
        }
        job.onExit = { [weak self, weak c, weak job] exit in
            guard let self else { return }
            if let c {
                c.job = nil
                if cancelled || exit.cancelRequested {
                    c.phase = .cancelled
                } else if let (code, msg) = failure {
                    c.phase = .failed(FailureInfo(title: code == "disk_full" ? "Not enough disk space" : "Analysis failed",
                                                  message: msg, details: Array(exit.stderrTail.suffix(14))))
                } else if !exit.succeeded || !exit.sawTerminal {
                    c.phase = .failed(FailureInfo(
                        title: "The engine stopped unexpectedly",
                        message: "The analysis process ended without a result (\(exit.describe)). The last lines it printed are below.",
                        details: Array(exit.stderrTail.suffix(14))))
                } else {
                    c.phase = .idle
                    self.loadCachedAnalysis(c)
                    if !c.isAnalyzed {
                        c.phase = .failed(FailureInfo(title: "Analysis finished but its plan could not be loaded",
                                                      message: c.analysisDir.path, details: Array(exit.stderrTail.suffix(8))))
                    } else {
                        self.recordSpeed(c)
                    }
                    if self.selectedID == c.id { self.player.setPlan(c.plan) }
                }
                c.progress = nil
                c.stallSeconds = 0
                c.engineBusy = nil
            }
            // a killed bridge cannot remove its scratch (temporary job files can be GBs): do it here
            if let pid = job?.pid, pid > 0, !exit.succeeded {
                DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + BridgeJob.killDelay + 1) {
                    for d in EngineConfig.scratchDirs(forBridgePID: pid) { try? FileManager.default.removeItem(at: d) }
                }
            }
            self.analysisRunning = nil
            self.cpuSample = nil
            self.advanceBatch()
            self.pumpAnalysis()
            self.updateWatchdog()
        }
        do {
            try job.start()
            track(job)
        } catch {
            c.phase = .failed(FailureInfo(title: "Cannot run the engine", message: error.localizedDescription))
            c.job = nil
            analysisRunning = nil
            pumpAnalysis()
        }
        refreshQueueView()
        updateWatchdog()
    }

    private func recordSpeed(_ c: Clip) {
        guard let m = c.manifest else { return }
        let dur = m.timing?.durationS ?? c.probe?.durationS ?? 0
        let secs = m.timing?.wallS ?? m.seconds ?? 0
        speed.add(durationS: dur, seconds: secs, frameCache: m.timing?.frameCache, clip: c.name, factor: c.runFactor)
        speed.save()
    }

    // MARK: stall watchdog

    private func updateWatchdog() {
        if analysisRunning != nil && watchdog == nil {
            let t = Timer(timeInterval: 1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.watchdogTick() }
            }
            RunLoop.main.add(t, forMode: .common)
            watchdog = t
        } else if analysisRunning == nil, let t = watchdog {
            t.invalidate()
            watchdog = nil
        }
    }

    private func watchdogTick() {
        guard let c = analysisRunning, c.phase == .running, let start = c.runStartedAt else { return }
        let now = Date()
        c.elapsed = now.timeIntervalSince(start)
        let quiet = now.timeIntervalSince(c.lastProgressAt ?? start)
        let s = quiet >= Self.stallThreshold ? Int(quiet) : 0
        if s != c.stallSeconds { c.stallSeconds = s }
        // CPU activity of the whole process group (bridge, measurement workers, ffmpeg) over ~3 s
        guard let pid = c.job?.pid, pid > 0 else { return }
        if let (t0, before) = cpuSample {
            guard now.timeIntervalSince(t0) >= 3 else { return }
            let after = GroupSpawn.cpuSeconds(pid)
            let used = after.reduce(0.0) { acc, kv in acc + max(0, kv.value - (before[kv.key] ?? kv.value)) }
            let busy = used / now.timeIntervalSince(t0) > 0.05
            if c.engineBusy != busy { c.engineBusy = busy }
            cpuSample = (now, after)
        } else {
            cpuSample = (now, GroupSpawn.cpuSeconds(pid))
        }
    }

    // MARK: export queue

    @discardableResult
    func export(_ cs: [Clip]) -> [ExportJob] {
        let fm = FileManager.default
        try? fm.createDirectory(at: outputFolder, withIntermediateDirectories: true)
        var made: [ExportJob] = []
        let o = exportOptions
        for c in cs where c.isAnalyzed {
            guard let m = c.manifest else { continue }
            let info = o.info(for: c, preset: preset)
            // the default export keeps its old name; other sizes / rates say what they are
            var stem = c.url.deletingPathExtension().lastPathComponent + "_stillpoint"
            if let i = info, o.size != "source" || o.aspect != "source" { stem += "_\(i.width)x\(i.height)" }
            if let i = info, o.fps > 0, abs(i.fps - (c.probe?.fps ?? i.fps)) > 0.01 {
                stem += i.slowMotion ? "_slowmo\(Int(i.fps.rounded()))" : "_\(Fmt.fpsShort(i.fps))fps"
            }
            if o.lutActive { stem += "_lut" }
            var out = outputFolder.appendingPathComponent(stem + ".mov")
            var k = 2
            let reserved = Set(exports.filter { $0.state == .queued || $0.state == .running }.map { $0.output.path })
            while fm.fileExists(atPath: out.path) || reserved.contains(out.path) {
                out = outputFolder.appendingPathComponent("\(stem) \(k).mov")
                k += 1
            }
            let job = ExportJob(clip: c, preset: preset, output: out, planPath: m.plan)
            job.options = o
            job.info = info
            if o.lutActive && previewLUT == nil { job.state = .failed(lutError ?? "The LUT could not be loaded") }
            exports.append(job)
            made.append(job)
        }
        pumpExports()
        return made
    }

    func cancelExport(_ e: ExportJob) {
        if e.state == .queued { e.state = .cancelled; advanceBatch() }
        if e.state == .running { e.job?.cancel() }
    }

    func clearFinishedExports() {
        exports.removeAll { $0.state == .done || $0.state == .cancelled || { if case .failed = $0.state { return true }; return false }($0) }
    }

    func reveal(_ url: URL) { NSWorkspace.shared.activateFileViewerSelecting([url]) }

    private func pumpExports() {
        guard exportRunning == nil, !headless, let e = exports.first(where: { $0.state == .queued }) else { return }
        exportRunning = e
        e.state = .running
        e.message = "Starting the renderer…"
        // free space for this export (the bridge checks too, but not for slow motion's longer output)
        if let need = e.info?.expectedBytes, let free = freeBytes(at: e.output.deletingLastPathComponent()),
           Double(free) < need * 1.1 + 1e9 {
            e.state = .failed("Not enough free space: this export needs about \(Fmt.gb(Int64(need * 1.1))) (+1 GB margin), \(Fmt.gb(free)) free.")
            exportRunning = nil
            advanceBatch()
            pumpExports()
            return
        }
        let job = BridgeJob(e.bridgeArgs)
        let extra = e.sprenderArgs
        if !extra.isEmpty, let d = try? JSONSerialization.data(withJSONObject: extra), let js = String(data: d, encoding: .utf8) {
            job.extraEnv["STILLPOINT_SPRENDER_ARGS"] = js
        }
        e.job = job
        var failure: String?
        var cancelled = false
        job.onEvent = { [weak e] ev in
            guard let e else { return }
            switch ev {
            case .progress(let p):
                e.fraction = p.fraction
                e.message = p.message
                e.eta = p.eta
            case .result(let obj, _):
                e.bytes = (obj["bytes"] as? NSNumber)?.int64Value
                e.seconds = obj["seconds"] as? Double
            case .error(_, let msg): failure = msg
            case .cancelled: cancelled = true
            case .log, .notice: break
            }
        }
        job.onExit = { [weak self, weak e] exit in
            guard let self else { return }
            if let e {
                e.job = nil
                if cancelled || exit.cancelRequested { e.state = .cancelled }
                else if let failure { e.state = .failed(failure) }
                else if !exit.succeeded { e.state = .failed("Renderer stopped (\(exit.describe)). " + (exit.stderrTail.last ?? "")) }
                else { e.state = .done; e.fraction = 1 }
                // sprender's own report lines about the export options (the bridge forwards them to stderr)
                e.notes = exit.stderrTail.compactMap { l in
                    ["[sprender] META ", "[sprender] EXPORT ", "[sprender] export: "].contains { l.hasPrefix($0) }
                        ? String(l.dropFirst("[sprender] ".count)) : nil
                }
            }
            self.exportRunning = nil
            self.advanceBatch()
            self.pumpExports()
        }
        do { try job.start(); track(job) } catch {
            e.state = .failed(error.localizedDescription)
            exportRunning = nil
            advanceBatch()
            pumpExports()
        }
    }

    /// Quit-time cleanup: stop every engine process group we started (SIGTERM, then SIGKILL), remove scratch.
    func shutdown() {
        watchdog?.invalidate()
        watchdog = nil
        let jobs = allJobs.filter { $0.isRunning || $0.groupAlive }
        let group = DispatchGroup()
        for j in jobs {
            DispatchQueue.global().async(group: group) {
                j.terminateNow(grace: 2.5)
                for d in EngineConfig.scratchDirs(forBridgePID: j.pid) where j.pid > 0 { try? FileManager.default.removeItem(at: d) }
            }
        }
        _ = group.wait(timeout: .now() + 5)
    }

    /// For tests: process groups of every job this model started that still have live processes.
    var liveGroups: [pid_t] { allJobs.filter { $0.groupAlive }.map { $0.pid } }
}

// MARK: - Batch: analyze + export many clips with one click

/// One click for many clips: each clip is analysed when it has no analysis for the current settings (one at a time,
/// the normal analysis queue), then exported with the current export options (the export queue runs alongside the
/// next analysis). Progress, cancel, and a summary at the end.
@MainActor
final class BatchRun: ObservableObject, Identifiable {
    enum ItemState: Equatable {
        case waiting, analyzing, exporting, done, failed(String), skipped(String), cancelled
        var isTerminal: Bool {
            switch self { case .waiting, .analyzing, .exporting: return false; default: return true }
        }
    }
    @MainActor final class Item: ObservableObject, Identifiable {
        nonisolated let id: UUID
        let clip: Clip
        @Published var state: ItemState = .waiting
        var export: ExportJob?
        var neededAnalysis = false
        init(clip: Clip) { self.clip = clip; id = clip.id }
    }
    let id = UUID()
    let items: [Item]
    let started = Date()
    @Published var finished: Date?
    @Published var cancelled = false
    init(clips: [Clip]) { items = clips.map { Item(clip: $0) } }

    var isRunning: Bool { finished == nil }
    var doneCount: Int { items.filter { $0.state == .done }.count }
    var failed: [Item] { items.filter { if case .failed = $0.state { return true }; return false } }
    var skipped: [Item] { items.filter { if case .skipped = $0.state { return true }; return false } }
    var cancelledCount: Int { items.filter { $0.state == .cancelled }.count }
    var bytes: Int64 { items.compactMap { $0.state == .done ? $0.export?.bytes : nil }.reduce(0, +) }
    var current: Item? { items.first { $0.state == .analyzing && $0.clip.phase == .running } ?? items.first { $0.state == .exporting && $0.export?.state == .running } }

    /// Overall progress: an analysis counts 3/4 of a clip that needs one, the export the rest.
    var fraction: Double {
        guard !items.isEmpty else { return 1 }
        var sum = 0.0
        for it in items {
            let a = it.neededAnalysis ? 0.75 : 0.0
            switch it.state {
            case .waiting: break
            case .analyzing: sum += a * (it.clip.phase == .running ? (it.clip.progress?.fraction ?? 0) : 0)
            case .exporting: sum += a + (1 - a) * (it.export?.fraction ?? 0)
            default: sum += 1
            }
        }
        return min(1, sum / Double(items.count))
    }
    func status(_ it: Item) -> String {
        switch it.state {
        case .waiting: return it.clip.probe == nil ? "Reading clip…" : "Waiting"
        case .analyzing:
            if it.clip.phase == .running { return "Analyzing \(Int(((it.clip.progress?.fraction ?? 0) * 100).rounded()))%" }
            return "Queued for analysis"
        case .exporting:
            if let e = it.export, e.state == .running { return "Exporting \(Int((e.fraction * 100).rounded()))%" }
            return "Queued for export"
        case .done: return "Exported" + (it.export?.bytes.map { " · " + Fmt.bytes($0) } ?? "")
        case .failed(let m): return m
        case .skipped(let m): return "Skipped: " + m
        case .cancelled: return "Cancelled"
        }
    }
    var summary: String {
        var parts = ["\(doneCount) of \(items.count) exported"]
        if !failed.isEmpty { parts.append("\(failed.count) failed") }
        if !skipped.isEmpty { parts.append("\(skipped.count) skipped") }
        if cancelledCount > 0 { parts.append("\(cancelledCount) cancelled") }
        if bytes > 0 { parts.append(Fmt.bytes(bytes)) }
        if let f = finished { parts.append(Fmt.duration(f.timeIntervalSince(started))) }
        return parts.joined(separator: " · ")
    }
}

extension AppModel {
    /// The clips the batch panel acts on: the ⌘/⇧-clicked set, in list order.
    var batchClips: [Clip] { clips.filter { batchSelection.contains($0.id) } }

    /// List click with modifiers: ⌘ toggles a clip in the batch selection, ⇧ extends it from the selected clip.
    func click(_ c: Clip, command: Bool, shift: Bool) {
        if command {
            if batchSelection.isEmpty, let s = selectedID, s != c.id { batchSelection.insert(s) }
            if batchSelection.contains(c.id) { batchSelection.remove(c.id) } else { batchSelection.insert(c.id) }
            selectedID = c.id
        } else if shift, let s = selectedID, let a = clips.firstIndex(where: { $0.id == s }),
                  let b = clips.firstIndex(where: { $0.id == c.id }) {
            batchSelection.formUnion(clips[min(a, b)...max(a, b)].map(\.id))
            selectedID = c.id
        } else {
            batchSelection = []
            selectedID = c.id
        }
    }
    func selectAllForBatch() { batchSelection = Set(clips.map(\.id)) }

    /// Analyze (where needed) and export every clip, one click.
    func runBatch(_ cs: [Clip]) {
        guard !cs.isEmpty, batch?.isRunning != true else { return }
        let b = BatchRun(clips: cs)
        batch = b
        for it in b.items { start(it) }
        advanceBatch()
    }

    private func start(_ it: BatchRun.Item) {
        let c = it.clip
        if c.probe == nil {
            if let e = c.probeError { it.state = .skipped(e) } else { it.state = .waiting }
            return
        }
        guard c.probe?.supported == true else { it.state = .skipped(c.probe?.gyro.label ?? "not supported"); return }
        if c.isAnalyzed && !c.settingsChanged {
            exportItem(it)
        } else if c.isBusy {
            it.neededAnalysis = true
            it.state = .analyzing                     // already queued / running: wait for it
        } else {
            it.neededAnalysis = true
            analyze(c)
            if case .failed(let f) = c.phase { it.state = .failed(f.title + ": " + f.message) } else { it.state = .analyzing }
        }
    }

    private func exportItem(_ it: BatchRun.Item) {
        guard let job = export([it.clip]).first else { it.state = .failed("No analysis to export"); return }
        it.export = job
        it.state = .exporting
    }

    /// Move every batch item along (called whenever a probe, an analysis or an export ends).
    func advanceBatch() {
        guard let b = batch, b.isRunning else { return }
        for it in b.items where !it.state.isTerminal {
            let c = it.clip
            switch it.state {
            case .waiting:
                if b.cancelled { it.state = .cancelled } else if c.probe != nil || c.probeError != nil {
                    if let e = c.probeError, c.probe == nil { it.state = .skipped(e) } else { start(it) }
                }
            case .analyzing:
                switch c.phase {
                case .running, .queued: break
                case .failed(let f): it.state = .failed(f.title + ": " + f.message)
                case .cancelled: it.state = .cancelled
                case .idle:
                    if b.cancelled { it.state = .cancelled }
                    else if c.isAnalyzed && !c.settingsChanged { exportItem(it) }
                    else { it.state = .failed("Analysis finished without a usable plan") }
                }
            case .exporting:
                guard let e = it.export else { it.state = .failed("export missing"); break }
                switch e.state {
                case .done: it.state = .done
                case .failed(let m): it.state = .failed("Export failed: " + m)
                case .cancelled: it.state = .cancelled
                default: break
                }
            default: break
            }
        }
        if b.items.allSatisfy({ $0.state.isTerminal }) { b.finished = Date() }
        b.objectWillChange.send()
    }

    func cancelBatch() {
        guard let b = batch, b.isRunning else { return }
        b.cancelled = true
        for it in b.items where !it.state.isTerminal {
            switch it.state {
            case .analyzing: cancelAnalysis(it.clip)
            case .exporting: if let e = it.export { cancelExport(e) }
            default: break
            }
            if it.state == .waiting || (it.state == .analyzing && it.clip.phase != .running)
                || (it.state == .exporting && it.export?.state != .running) { it.state = .cancelled }
        }
        advanceBatch()
    }
    func dismissBatch() { if batch?.isRunning != true { batch = nil } }
}

// MARK: - Gyro health (report.json, feature-detected)

/// A gyro-health block in report.json (engine/stillpoint/gyrohealth.py health_summary: the O4 Pro false-burst
/// detector), shown only when the engine wrote one and actually checked the clip (status 'not_checked' = nothing).
/// Accepted keys: report['gyro_health'] (or report['summary']['gyro_health'], 'gyro_bursts', 'imu_health').
/// A dict gives: status / state / verdict, message / detail / summary (or error), the known fields with labels, and
/// other scalar fields as rows; lists (the burst list) are not shown.
struct GyroHealth: Equatable {
    var status: String?
    var message: String?
    var rows: [(String, String)]
    var level: String {           // good | warn | bad | info
        let s = (status ?? "").lowercased()
        if ["ok", "good", "clean", "healthy", "pass", "none"].contains(s) { return "good" }
        if s.contains("repaired") || s.contains("fixed") { return "warn" }
        if ["bad", "fail", "error", "corrupt", "found"].contains(where: { s.contains($0) }) { return "bad" }
        if ["warn", "suspect", "burst", "detected", "repaired", "fixed"].contains(where: { s.contains($0) }) { return "warn" }
        return "info"
    }
    static func == (a: GyroHealth, b: GyroHealth) -> Bool {
        a.status == b.status && a.message == b.message && a.rows.map { $0.0 + "=" + $0.1 } == b.rows.map { $0.0 + "=" + $0.1 }
    }

    static let keys = ["gyro_health", "gyro_bursts", "imu_health"]

    static func load(_ dir: URL) -> GyroHealth? {
        guard let d = try? Data(contentsOf: dir.appendingPathComponent("report.json")),
              let r = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else { return nil }
        return from(report: r)
    }

    static func from(report r: [String: Any]) -> GyroHealth? {
        let summary = r["summary"] as? [String: Any]
        for k in keys {
            if let v = r[k] ?? summary?[k], !(v is NSNull) { return parse(v) }
        }
        return nil
    }

    static func parse(_ v: Any) -> GyroHealth? {
        if let s = v as? String { return GyroHealth(status: nil, message: s, rows: []) }
        if let b = v as? Bool { return GyroHealth(status: b ? "ok" : "warn", message: nil, rows: []) }
        guard let d = v as? [String: Any], !d.isEmpty else { return nil }
        func str(_ ks: [String]) -> String? { ks.lazy.compactMap { d[$0] as? String }.first }
        let status = str(["status", "state", "verdict", "level"])
        if status == "not_checked" { return nil }                  // the engine had nothing to check on this camera
        let message = str(["message", "detail", "summary", "note", "label"]) ?? str(["error"])
        let skip: Set<String> = ["status", "state", "verdict", "level", "message", "detail", "summary", "note", "label",
                                 "error", "checked", "camera", "reason"]
        // gyrohealth.health_summary's fields, in reading order, with labels
        let known: [(String, String, String)] = [("n_bursts", "False bursts", ""), ("bursts_per_min", "Per minute", ""),
                                                 ("false_rotation_deg_total", "False rotation, total", "°"),
                                                 ("max_burst_deg", "Largest burst", "°"),
                                                 ("max_attitude_change_deg", "Largest correction", "°"),
                                                 ("repaired", "Removed before stabilizing", "")]
        var rows: [(String, String)] = []
        for (k, label, unit) in known { if let v = d[k], let s = scalar(v) { rows.append((label, s + unit)) } }
        if let v = d["vision"] as? [String: Any], let c = v["jump_guard_candidates"].flatMap(scalar) {
            rows.append(("Jump guard", "\(v["jump_guard_fixed"].flatMap(scalar) ?? "0") of \(c) jumps fixed"))
        }
        let knownKeys = Set(known.map(\.0) + ["vision"])
        for k in d.keys.sorted() where !skip.contains(k) && !knownKeys.contains(k) && !(d[k] is [Any]) {
            guard rows.count < 8, let s = scalar(d[k]!) else { continue }
            rows.append((humanize(k), s))
        }
        if status == nil && message == nil && rows.isEmpty { return nil }
        return GyroHealth(status: status, message: message, rows: rows)
    }

    static func scalar(_ v: Any) -> String? {
        if let b = v as? Bool { return b ? "yes" : "no" }
        if let n = v as? NSNumber {
            let x = n.doubleValue
            if x == x.rounded() && abs(x) < 1e9 { return String(Int(x)) }
            return abs(x) >= 100 ? String(format: "%.0f", x) : String(format: "%.3g", x)
        }
        if let s = v as? String { return s.count <= 48 ? s : String(s.prefix(47)) + "…" }
        if let a = v as? [Any] { return "\(a.count)" }
        return nil
    }

    /// "n_bursts" -> "Bursts", "max_deg_s" -> "Max (°/s)", "burst_frac" -> "Burst (fraction)".
    static func humanize(_ k: String) -> String {
        var parts = k.split(separator: "_").map(String.init)
        var unit = ""
        let units: [String: String] = ["deg": "°", "dps": "°/s", "s": "s", "ms": "ms", "hz": "Hz", "px": "px", "pct": "%", "frac": "fraction"]
        if parts.count >= 3, parts.suffix(2) == ["deg", "s"] { unit = "°/s"; parts.removeLast(2) }
        else if parts.count >= 2, let u = units[parts.last!.lowercased()] { unit = u; parts.removeLast() }
        if parts.first == "n" && parts.count > 1 { parts.removeFirst() }
        let name = parts.joined(separator: " ").capitalizedFirst
        return unit.isEmpty ? name : "\(name) (\(unit))"
    }
}
