// Headless end-to-end check of the app's own wiring (no window): storage migration -> AppModel -> BridgeJob probe ->
// pre-flight -> engine v5 options (defaults from the engine, round trip through `analyze --dry-run`, exclusivity) ->
// analyze (progress, cache manifest, plan, speed history, timing auto-calibration readout) -> export queue (sprender
// PROGRESS lines) -> re-analysis with Full-frame fill toggled from the camera default (stale flag, FILL plan, preview) ->
// cancel a real re-analysis (the whole process group must be gone, checked with ps) -> a fake bridge that stalls and
// ignores SIGTERM (stall watchdog, SIGKILL after 5 s) -> a fake bridge that crashes (error panel, scratch cleanup,
// Retry) -> a structured engine error -> quit while running (shutdown kills the group) -> no orphans (ps).
// Export options + batch: the default export's command line is unchanged; one batch (a clip that needs analysis +
// a cached long clip) analyses and exports both with 720p 9:16 / 30 fps / LUT / DJI metadata (output checked: size,
// rate, frame count, Rec.709 tag, djmd + dbgi tracks); a second batch cancelled mid-way (analysis and export groups
// gone, no partial files). --batch-clip C picks the cached clip (default DJI_0034; skipped if it has no analysis).
//
//   Stillpoint --selftest-app [--clip CLIP] [--out DIR]
// Run it with STILLPOINT_SUPPORT_DIR=<scratch> to keep its analyses / scratch out of the real Application Support.
import AVFoundation
import AppKit
import Foundation

@MainActor
enum AppFlowTest {
    struct PS { let pid: Int32; let pgid: Int32; let ppid: Int32; let stat: String; let command: String }

    /// `ps` itself (not libproc), so the check is independent of the code under test.
    static func ps() -> [PS] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/ps")
        p.arguments = ["-Ao", "pid=,pgid=,ppid=,stat=,command="]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        guard (try? p.run()) != nil else { return [] }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(decoding: data, as: UTF8.self).split(separator: "\n").compactMap { line in
            let f = line.split(separator: " ", maxSplits: 4, omittingEmptySubsequences: true)
            guard f.count == 5, let a = Int32(f[0]), let b = Int32(f[1]), let c = Int32(f[2]) else { return nil }
            return PS(pid: a, pgid: b, ppid: c, stat: String(f[3]), command: String(f[4]))
        }
    }

    /// The whole process tree under `root` (by parent pid, so it also catches children that left the group) plus
    /// everything in its process group.
    static func tree(_ root: pid_t, in all: [PS]) -> [PS] {
        var ids: Set<Int32> = [root]
        var grew = true
        while grew {
            grew = false
            for p in all where !ids.contains(p.pid) && (ids.contains(p.ppid) || p.pgid == root) { ids.insert(p.pid); grew = true }
        }
        return all.filter { ids.contains($0.pid) }
    }
    /// Processes from `before` that still exist (same pid AND same command, so a recycled pid does not count).
    static func survivors(_ before: [PS]) -> [PS] {
        let now = Dictionary(ps().map { ($0.pid, $0.command) }, uniquingKeysWith: { a, _ in a })
        return before.filter { now[$0.pid] == $0.command }
    }

    static let fakeBridge = #"""
    """Fake app_bridge for Stillpoint --selftest-app:  --mode stall | crash | error"""
    import json, os, signal, subprocess, sys, time
    mode = sys.argv[sys.argv.index('--mode') + 1] if '--mode' in sys.argv else 'stall'
    def emit(o):
        sys.stdout.write(json.dumps(o) + '\n'); sys.stdout.flush()
    wd = os.environ.get('STILLPOINT_WORK_DIR')
    emit(dict(type='start', cmd='analyze', pid=os.getpid(), pgid=os.getpgrp(), protocol=2, work_root=wd))
    emit(dict(type='progress', stage='measure', label='Measuring jitter', fraction=0.31, stage_fraction=0.2,
              message='pass 1 of 3 · 820/2964 frames', elapsed_s=1.0, eta_s=None))
    if mode == 'stall':
        signal.signal(signal.SIGTERM, signal.SIG_IGN)          # a wedged engine that ignores the polite stop ...
        kids = [subprocess.Popen(['/bin/sleep', '600']) for _ in range(2)]    # ... and children that inherit that
        time.sleep(600)
    elif mode == 'crash':
        if wd:
            for d in (os.path.join(wd, 'tmp', f'analyze-{os.getpid()}'),
                      os.path.join(wd, 'jobs', f'analyze-{os.getpid()}-{int(time.time())}')):
                os.makedirs(d, exist_ok=True)
                open(os.path.join(d, 'frames.bin'), 'wb').write(b'\0' * 4096)
        for l in ('[stillpoint] DJI_0026.MP4: DJI O3, 268 frames, imu 2000 Hz', 'Traceback (most recent call last):',
                  '  File "engine/stillpoint/pipeline.py", line 834, in _analyze',
                  'MemoryError: Unable to allocate 16.7 GiB for an array with shape (24120, 720, 960)'):
            sys.stderr.write(l + '\n')
        sys.stderr.flush()
        os._exit(3)
    elif mode == 'error':
        sys.stderr.write('[stillpoint] checking free space\n'); sys.stderr.flush()
        emit(dict(type='error', code='disk_full', message="Only 1.2 GB free on the disk that holds Stillpoint's scratch folder."))
        sys.exit(1)
    """#

    /// Export options + batch (see the header).
    static func batchChecks(model: AppModel, clip: Clip, out: URL, args: [String], check: (Bool, String) -> Void,
                            spin: (Double, () -> Bool) -> Bool) {
        let fm = FileManager.default
        let heroURL = URL(fileURLWithPath: args.firstIndex(of: "--batch-clip").map { args[$0 + 1] } ?? Footage.o3("DJI_0034.MP4"))
        // the hero's analysis from the real Application Support (read-only copy into the test's support dir)
        let realSupport = (fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first ?? URL(fileURLWithPath: "/"))
            .appendingPathComponent("Stillpoint/analyses")
        let src = EngineConfig.analysisDir(for: heroURL, in: realSupport), dst = EngineConfig.analysisDir(for: heroURL)
        if src.path != dst.path, !fm.fileExists(atPath: dst.path), fm.fileExists(atPath: src.path) {
            try? fm.createDirectory(at: dst, withIntermediateDirectories: true)
            for f in ["stillpoint_app.json", "report.json"] { try? fm.copyItem(at: src.appendingPathComponent(f), to: dst.appendingPathComponent(f)) }
        }
        model.add([heroURL])
        guard let hero = model.clips.first(where: { $0.url == heroURL.standardizedFileURL }),
              spin(120, { hero.probe != nil || hero.probeError != nil }), hero.isAnalyzed else {
            print("NOTE batch export checks skipped: \(heroURL.lastPathComponent) has no cached analysis")
            return
        }
        try? fm.createDirectory(at: out, withIntermediateDirectories: true)
        let lut = EngineConfig.scratch.appendingPathComponent("selftest-app/warm.cube")
        SelfTest.writeTestLUT(lut)
        let savedOptions = model.exportOptions, savedPreset = model.preset
        var o = ExportOptions()
        o.size = "720p"; o.aspect = "9:16"; o.fps = 30; o.keepDJIMeta = true
        model.exportOptions = o
        model.setLUT(lut)
        check(model.previewLUT != nil && model.lutError == nil && model.player.settings.lut != nil,
              "LUT loaded for export and shown in the viewer (\(model.lutError ?? "ok"))")
        model.preset = .hevcFast
        let smooth = clip.smoothness
        clip.smoothness = 1.2
        check(clip.settingsChanged, "batch clip 1 (\(clip.name)) needs a new analysis; clip 2 (\(hero.name)) is cached")
        model.batchSelection = [clip.id, hero.id]
        model.runBatch(model.batchClips)
        guard let b = model.batch else { check(false, "batch started"); return }
        let t0 = Date()
        var fr: [Double] = []
        _ = spin(1500) {
            if fr.last.map({ abs($0 - b.fraction) > 0.005 }) ?? true { fr.append(b.fraction) }
            return !b.isRunning
        }
        let outs = b.items.compactMap { $0.export?.output }
        check(!b.isRunning && b.doneCount == 2 && b.items.first?.neededAnalysis == true && b.items.last?.neededAnalysis == false,
              String(format: "batch of 2 (analyze + export, export only) in %.0f s: %@", Date().timeIntervalSince(t0), b.summary))
        check(fr.count >= 5 && zip(fr, fr.dropFirst()).allSatisfy { $1 >= $0 - 0.02 } && (fr.last ?? 0) > 0.99,
              "batch progress rose through \(fr.count) values to \(Int(((fr.last ?? 0) * 100).rounded()))%")
        if let e = b.items.last?.export {
            check(e.sprenderArgs.contains("--aspect") && e.sprenderArgs.contains("--lut") && e.sprenderArgs.contains("--keep-dji-meta")
                  && e.output.lastPathComponent.contains("_720x1280_30fps_lut"),
                  "export options reach sprender: \(e.sprenderArgs.filter { !$0.hasPrefix("/") }.joined(separator: " ")) -> \(e.output.lastPathComponent)")
            check(e.notes.contains { $0.hasPrefix("META kept djmd") }, "sprender kept the DJI tracks: \(e.notes.first { $0.hasPrefix("META") } ?? "no META line")")
            let sem = DispatchSemaphore(value: 0)
            var facts = (0, 0, Float(0), 0.0, "")
            let url = e.output
            Task.detached {
                let a = AVURLAsset(url: url)
                if let t = try? await a.loadTracks(withMediaType: .video).first {
                    let sz = (try? await t.load(.naturalSize)) ?? .zero
                    let r = (try? await t.load(.nominalFrameRate)) ?? 0
                    let d = (try? await t.load(.timeRange))?.duration.seconds ?? 0
                    let fd = try? await t.load(.formatDescriptions).first
                    let trc = fd.flatMap { CMFormatDescriptionGetExtension($0, extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String } ?? "-"
                    facts = (Int(sz.width), Int(sz.height), r, d, trc)
                }
                sem.signal()
            }
            while sem.wait(timeout: .now()) == .timedOut { RunLoop.main.run(until: Date().addingTimeInterval(0.02)) }
            let n = Int((facts.3 * 30).rounded())
            let expect = Int(((hero.probe?.durationS ?? 0) * 30).rounded())
            check(facts.0 == 720 && facts.1 == 1280 && abs(facts.2 - 30) < 0.01 && abs(n - expect) <= 1
                  && facts.4 == (kCMFormatDescriptionTransferFunction_ITU_R_709_2 as String),
                  "export file: \(facts.0)x\(facts.1) at \(facts.2) fps, \(n) frames (clip \(expect) at 30 fps), transfer \(facts.4)")
            let kinds: [String] = {
                guard let (moov, _, _, fh) = try? DJIMeta.readMoov(url) else { return [] }
                try? fh.close()
                let m = DJIMeta.Box(type: "moov", start: 0, header: 8, size: moov.count)
                return DJIMeta.boxes(moov, m.payload).filter { $0.type == "trak" }.compactMap { t in
                    guard let md = DJIMeta.child(moov, t, "mdia"), let mi = DJIMeta.child(moov, md, "minf"),
                          let st = DJIMeta.child(moov, mi, "stbl"), let sd = DJIMeta.child(moov, st, "stsd") else { return nil }
                    return String(bytes: moov[(sd.payload.lowerBound + 12)..<(sd.payload.lowerBound + 16)], encoding: .isoLatin1)
                }
            }()
            check(kinds.contains("djmd") && kinds.contains("dbgi"), "export carries the DJI metadata tracks: \(kinds)")
        }
        for u in outs { try? fm.removeItem(at: u) }

        // a batch cancelled half-way: the analysis and the (parallel) export both stop, nothing left behind
        clip.smoothness = 1.3
        model.runBatch([clip, hero])
        guard let b2 = model.batch, b2 !== b else { check(false, "second batch started"); return }
        _ = spin(300) { (clip.progress?.fraction ?? 0) > 0.05 && (b2.items.last?.export?.state == .running) || !b2.isRunning }
        let groups = [clip.job?.pid, b2.items.last?.export?.job?.pid].compactMap { $0 }
        let before = groups.flatMap { g in ps().filter { $0.pgid == g } }
        model.cancelBatch()
        let stopped = spin(20) { !b2.isRunning }
        _ = spin(8) { groups.allSatisfy { !GroupSpawn.alive($0) } }
        let left = survivors(before)
        let partials = ((try? fm.contentsOfDirectory(atPath: out.path)) ?? []).filter { $0.contains(".partial") || $0.hasSuffix(".mov") }
        check(stopped && b2.cancelledCount == 2 && groups.count == 2 && left.isEmpty && partials.isEmpty,
              "cancelled batch: \(b2.summary); \(groups.count) process groups (analysis + export) gone (\(before.count) processes before, \(left.count) left), no partial files \(partials)")
        check(clip.isAnalyzed && clip.phase == .cancelled, "the clip keeps its previous analysis after the cancel")
        model.dismissBatch()
        model.batchSelection = []
        model.remove(hero)
        clip.smoothness = smooth
        model.exportOptions = savedOptions
        model.preset = savedPreset
        try? fm.removeItem(at: out)
    }

    static func run(args: [String]) -> Int32 {
        func opt(_ n: String) -> String? {
            if let i = args.firstIndex(of: n), i + 1 < args.count { return args[i + 1] }
            return nil
        }
        let clipURL = URL(fileURLWithPath: opt("--clip") ?? Footage.o3("DJI_0026.MP4"))
        let scratch = EngineConfig.scratch.appendingPathComponent("selftest-app", isDirectory: true)
        let out = URL(fileURLWithPath: opt("--out") ?? scratch.appendingPathComponent("export").path)
        let fm = FileManager.default
        try? fm.removeItem(at: out)
        try? fm.createDirectory(at: scratch, withIntermediateDirectories: true)
        var ok = true
        func check(_ c: Bool, _ m: String) { print((c ? "PASS " : "FAIL ") + m); fflush(stdout); if !c { ok = false } }
        func spin(_ timeout: Double, until cond: () -> Bool) -> Bool {
            let end = Date().addingTimeInterval(timeout)
            while !cond() && Date() < end { RunLoop.main.run(until: Date().addingTimeInterval(0.02)) }
            return cond()
        }
        check(AppModel.prefs !== UserDefaults.standard, "test settings go to a throwaway defaults suite, not the user's")
        let userPrefs = { ["outputFolder", "exportPreset"].map { UserDefaults.standard.string(forKey: $0) ?? "-" } }
        let userPrefsBefore = userPrefs()
        defer { EngineConfig.bridgeOverride = nil }
        print("support dir \(EngineConfig.supportRoot.path)")
        print("bridge work dir (STILLPOINT_WORK_DIR) \(EngineConfig.workDir.path)")

        // ---------------------------------------------------------------- storage + probe + pre-flight
        let model = AppModel()
        model.player.player.isMuted = true
        model.outputFolder = out
        model.preset = .hevcFast
        check(model.engineProblems.isEmpty, "engine found at \(EngineConfig.rootPath) \(model.engineProblems)")
        check(spin(60) { model.migrationDone }, "legacy analysis cache migrated off the iCloud-synced Desktop")
        let entries = (try? fm.contentsOfDirectory(at: EngineConfig.analyses, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        var migratedOK = !entries.isEmpty
        for e in entries {
            let files = (try? fm.contentsOfDirectory(atPath: e.path)) ?? []
            if files.contains(where: { $0.hasPrefix(".luma") || $0.hasPrefix(".work-") || $0.contains("migrating") }) { migratedOK = false }
            for f in files {
                let sz = (try? fm.attributesOfItem(atPath: e.appendingPathComponent(f).path)[.size] as? NSNumber)?.int64Value ?? 0
                if sz > AnalysisStore.maxCopyBytes { migratedOK = false }
            }
            if let m = JSONIO.loadManifest(e), !m.plan.hasPrefix(e.path) { migratedOK = false }
        }
        check(migratedOK, "migrated entries: \(entries.map(\.lastPathComponent).sorted()) (small files only, manifest paths rewritten)")

        model.add([clipURL])
        guard let clip = model.clips.first else { print("FAIL no clip"); return 1 }
        check(spin(120) { clip.probe != nil || clip.probeError != nil } && clip.probe != nil,
              "probe via bridge: \(clip.probe?.cameraName ?? "-") · \(clip.probe?.gyro.label ?? clip.probeError ?? "-")")
        check(spin(20) { clip.thumbnail != nil }, "thumbnail generated")
        if let pf = model.preflight(clip) {
            check(pf.duration > 4 && pf.estimate >= 30 && pf.freeBytes != nil && !pf.blocked && pf.minFreeBytes >= 3_000_000_000,
                  String(format: "pre-flight: clip %.1f s, estimate %.0f s (%@), %@ free, needs %@ free, temp %@",
                         pf.duration, pf.estimate, pf.estimateBasis, Fmt.gb(pf.freeBytes ?? 0), Fmt.gb(pf.minFreeBytes), Fmt.gb(pf.tempBytes)))
        } else { check(false, "pre-flight available") }
        check(!clip.onRemovableMedia, "internal-disk source: no removable-media warning")

        // ---------------------------------------------------------------- engine v5 options
        let defaults = clip.probe?.options?.defaults
        if let o = clip.probe?.options, let d = defaults {
            let hl = d.horizonLock ?? 0
            if let m = clip.manifest {
                // a cached analysis of this clip (e.g. migrated from the legacy cache): the panel shows ITS settings,
                // not the camera defaults (which may have changed since, e.g. fill on for the O3 in gate v6)
                check(clip.fill == (m.params.fill ?? false) && clip.maxQuality == (m.params.mesh ?? false)
                      && clip.horizonLock == m.params.horizonLock,
                      "clip with a cached analysis starts from its settings (fill \(clip.fill), max quality \(clip.maxQuality), horizon \(clip.horizonLock)); the engine's defaults for \(clip.probe?.cameraName ?? "?") are fill \(d.fill ?? false), max quality \(d.mesh ?? false), horizon \(hl), timecal \(d.timecal ?? false); exclusive \(o.exclusive ?? [])")
            } else {
                check(clip.fill == (d.fill ?? false) && clip.maxQuality == (d.mesh ?? false) && clip.horizonLock == (hl > 0)
                      && abs(clip.horizonStrength - (hl > 0 ? hl : (d.horizonStrength ?? 1))) < 1e-9
                      && abs(clip.rollLimitDeg - (d.rollLimitDeg ?? 0)) < 1e-9,
                      "clip starts from the engine's defaults for \(clip.probe?.cameraName ?? "?"): fill \(clip.fill), max quality \(clip.maxQuality), horizon \(clip.horizonLock) (strength \(clip.horizonStrength), bank \(clip.rollLimitDeg)°), timecal \(d.timecal ?? false); exclusive \(o.exclusive ?? [])")
            }
            let saved = (clip.horizonLock, clip.horizonStrength, clip.rollLimitDeg, clip.fill, clip.maxQuality)
            let savedManifest = clip.manifest
            clip.horizonLock = true; clip.horizonStrength = 0.6; clip.rollLimitDeg = 15; clip.fill = true; clip.maxQuality = false
            let args = clip.analyzeArgs
            switch BridgeJob.runSync(args + ["--dry-run"], timeout: 120) {
            case .success(let obj):
                let p = (try? JSONSerialization.data(withJSONObject: obj["params"] ?? [:]))
                    .flatMap { try? JSONIO.snake.decode(AnalysisParams.self, from: $0) }
                let ap = obj["analyze_params"] as? [String: Any] ?? [:]
                let fo = ap["fill_overscan"] as? Double ?? -1
                check(p?.horizonLock == true && p?.horizonStrength == 0.6 && p?.rollLimitDeg == 15 && p?.fill == true
                      && p?.mesh == false && ap["horizon_lock"] as? Double == 0.6 && ap["roll_limit_deg"] as? Double == 15
                      && ap["fill"] as? Bool == true && ap["mesh_residual"] as? Bool == false
                      && abs(fo - (d.fillOverscan ?? -2)) < 1e-9 && ap["timecal"] as? Bool == (d.timecal ?? true),
                      "option round trip: \(args.dropFirst(4).joined(separator: " ")) -> engine horizon_lock \(ap["horizon_lock"] ?? "-"), roll_limit_deg \(ap["roll_limit_deg"] ?? "-"), fill \(ap["fill"] ?? "-") (overscan \(fo)), mesh_residual \(ap["mesh_residual"] ?? "-"), timecal \(ap["timecal"] ?? "-")")
                if let p {
                    clip.manifest = AnalysisManifest(clip: ClipIdentityJSON(path: clip.url.path, sizeBytes: 0, mtimeNs: 0),
                                                     params: p, created: nil, seconds: nil, plan: "", timing: nil, summary: nil)
                    let fresh = !clip.settingsChanged
                    clip.horizonStrength = 0.8
                    let s1 = clip.changedSettings
                    clip.horizonStrength = 0.6; clip.rollLimitDeg = 20
                    let s2 = clip.changedSettings
                    clip.rollLimitDeg = 15; clip.fill = false
                    let s3 = clip.changedSettings
                    clip.fill = true; clip.horizonLock = false
                    let s4 = clip.changedSettings
                    clip.horizonLock = true
                    check(fresh && s1 == ["Horizon lock"] && s2 == ["Horizon lock"] && s3 == ["Full-frame fill"]
                          && s4 == ["Horizon lock"] && !clip.settingsChanged,
                          "manifest params read back = the panel (not stale); strength / bank limit / fill / horizon changes flag re-analysis: \([s1, s2, s3, s4])")
                }
            case .failure(let e):
                check(false, "analyze --dry-run with the app's arguments: \(e.localizedDescription)")
            }
            clip.manifest = savedManifest
            // exclusivity: the engine cannot combine fill and mesh -> the other switch is disabled with a hint
            if o.excludes("fill", "mesh") {
                clip.fill = true; clip.maxQuality = false
                let blockA = clip.maxQualityBlockedBy
                clip.maxQuality = true                 // what the disabled switch cannot do: still never both
                let argsA = clip.analyzeArgs
                clip.fill = false
                let blockB = clip.fillBlockedBy, argsB = clip.analyzeArgs
                let eMesh = model.preflight(clip)?.estimate ?? 0
                clip.maxQuality = false
                let ePlain = model.preflight(clip)?.estimate ?? 0
                let factor = o.timeFactor?["mesh"] ?? 1.4          // applies to the per-second part of the estimate
                let o_ = SpeedHistory.overhead
                check(blockA == "Full-frame fill" && blockB == "Max quality" && argsA.contains("--fill") && argsA.contains("--no-mesh")
                      && argsB.contains("--mesh") && argsB.contains("--no-fill") && factor > 1
                      && abs((eMesh - o_) - (ePlain - o_) * factor) < 0.5,
                      String(format: "exclusivity: fill disables Max quality (“%@”) and vice versa (“%@”); forced both -> args ask for fill only; Max quality estimate %.0f s vs %.0f s",
                             blockA ?? "-", blockB ?? "-", eMesh, ePlain))
                if case .failure(let e) = BridgeJob.runSync(Array(clip.analyzeArgs.prefix(4)) + ["--fill", "--mesh", "--dry-run"], timeout: 120) {
                    check(e.localizedDescription.contains("cannot be combined"), "the bridge refuses fill + mesh (bad_args): \(e.localizedDescription.prefix(90))")
                } else {
                    check(false, "the bridge refuses fill + mesh")
                }
            }
            (clip.horizonLock, clip.horizonStrength, clip.rollLimitDeg, clip.fill, clip.maxQuality) = saved
            check(!clip.analyzeArgs.contains("--mesh") || (defaults?.mesh ?? false), "options back to the engine defaults for the analysis")
        } else {
            check(false, "probe reports the engine's options")
        }

        // ---------------------------------------------------------------- fresh analysis through the queue
        let speedBefore = model.speed.entries.count
        var progressSeen: [Double] = []
        var stages = Set<String>()
        model.analyze(clip)
        check(model.analysisQueueView.first?.id == clip.id, "clip shows in the analysis queue panel")
        let t0 = Date()
        var bridgePID: pid_t = 0
        let finished = spin(900) {
            if bridgePID == 0, let p = clip.job?.pid { bridgePID = p }
            if let p = clip.progress { if progressSeen.last != p.fraction { progressSeen.append(p.fraction) }; stages.insert(p.stage) }
            return !clip.isBusy
        }
        check(finished && clip.isAnalyzed && clip.phase == .idle,
              String(format: "analyze via bridge in %.0f s: %d progress updates, stages %@, phase %@", Date().timeIntervalSince(t0),
                     progressSeen.count, stages.sorted().joined(separator: ","), String(describing: clip.phase)))
        check(progressSeen == progressSeen.sorted() && progressSeen.count >= 5, "progress monotonic")
        check(clip.manifest?.plan.hasPrefix(EngineConfig.analyses.path) == true, "analysis cached in \(EngineConfig.analyses.path)")
        let tmpLeft = ((try? fm.contentsOfDirectory(atPath: EngineConfig.workDir.appendingPathComponent("tmp").path)) ?? [])
        check(tmpLeft.isEmpty && fm.fileExists(atPath: EngineConfig.workDir.path), "scratch used \(EngineConfig.workDir.path)/tmp and was cleaned (left: \(tmpLeft))")
        if let s = clip.manifest?.summary {
            let label = s.quality != nil ? "independent (\(s.quality?.method ?? "?"))" : (s.finalMethod ?? "unlabelled")
            check((s.origPx ?? 0) > 0 && s.finalPx != nil && s.finalMethod == "closed-loop residual (self-measured)",
                  String(format: "jitter summary: original (gyro) %.3f px, closed-loop residual %.3f px labelled self-measured", s.origPx ?? -1, s.finalPx ?? -1))
            if let q = s.quality {
                let hf = q.metric("hf")
                check(hf?.original != nil && hf?.stabilized != nil && q.metric("b8_30") != nil,
                      String(format: "independent quality from report.json: HF %.3f -> %.3f px, 8-30 Hz %.3f -> %.3f px, %d windows, jumps>1px %.0f",
                             hf?.original ?? -1, hf?.stabilized ?? -1, q.metric("b8_30")?.original ?? -1, q.metric("b8_30")?.stabilized ?? -1,
                             q.windows?.count ?? 0, q.newJumpsGt1px ?? -1) + " (\(label.prefix(60))…)")
            } else {
                print("NOTE report.json has no 'quality' (engine without the independent check): \(s.qualityError ?? "-")")
            }
        } else { check(false, "manifest summary present") }
        if let t = clip.manifest?.summary?.timecal {
            let tr = TimingReadout(t: t)
            let v = tr.value + (tr.detail.map { " · " + $0 } ?? "")
            check(["applied", "confirmed", "kept", "skipped"].contains(t.state) && !tr.value.isEmpty && clip.manifest?.params.timecal == (defaults?.timecal ?? true),
                  "timing auto-calibration readout: “\(v)” (state \(t.state))")
        } else {
            check(false, "summary carries the timing auto-calibration (engine v5)")
        }
        check(model.speed.entries.count == speedBefore + 1, "analysis time recorded for future estimates (\(model.speed.entries.last.map { String(format: "%.0f s for %.1f s of clip", $0.seconds, $0.durationS) } ?? "-"))")
        check(model.player.hasPlan, "preview player switched to the new plan")

        // ---------------------------------------------------------------- export queue: progress from sprender's frame counter
        model.export([clip])
        guard let job = model.exports.first else { print("FAIL no export job"); return 1 }
        check(job.sprenderArgs.isEmpty && job.bridgeArgs.suffix(4) == ["--codec", "hevc10-speed", "--bitrate-mbps", "180"],
              "default export options: the bridge command line is unchanged (\(job.bridgeArgs.suffix(4).joined(separator: " "))), no extra sprender arguments")
        let t1 = Date()
        var fr: [Double] = []
        var msgs = Set<String>()
        _ = spin(900) {
            if fr.last != job.fraction { fr.append(job.fraction) }
            msgs.insert(job.message)
            return job.state != .queued && job.state != .running
        }
        let size = (try? fm.attributesOfItem(atPath: job.output.path)[.size] as? Int64) ?? 0
        check(job.state == .done && size > 0, String(format: "export %@ (%@) in %.0f s, %d progress updates, %@", job.output.lastPathComponent,
                                                     job.preset.title, Date().timeIntervalSince(t1), fr.count, Fmt.bytes(size)))
        check(fr.count >= 3 && msgs.contains { $0.range(of: #"^\d+/268 frames"#, options: .regularExpression) != nil },
              "export progress from sprender PROGRESS lines (e.g. “\(msgs.filter { $0.contains("/268") }.sorted().last ?? "-")”)")
        try? fm.removeItem(at: out)

        // ---------------------------------------------------------------- re-analysis with Full-frame fill toggled (engine v5)
        if clip.fillSupported {
            // a camera whose default is fill (DJI O3, gate v6): the analysis above already made a FILL plan -> check it,
            // then re-analyse with fill OFF; otherwise re-analyse with fill ON
            let fillDefault = clip.fill
            if fillDefault {
                check(clip.manifest?.params.fill == true && clip.plan?.hasFill == true && clip.manifest?.summary?.fill != nil
                      && model.player.planHasFill,
                      "camera default fill: the default analysis has a FILL section (manifest fill=true) and the preview uses the fill kernels")
            }
            clip.maxQuality = false
            clip.fill = !fillDefault
            check(clip.changedSettings == ["Full-frame fill"], "switching Full-frame fill \(clip.fill ? "on" : "off") flags the analysis for re-analysis: \(clip.changedSettings)")
            let tf = Date()
            model.analyze(clip)
            let done = spin(900) { !clip.isBusy }
            let fs = clip.manifest?.summary?.fill
            let want = clip.fill
            check(done && clip.isAnalyzed && clip.manifest?.params.fill == want && (clip.plan?.hasFill ?? false) == want
                  && !clip.settingsChanged && (fs != nil) == want,
                  String(format: "re-analysis with fill %@ in %.0f s: FILL section %@, manifest fill=%@, %@ of frames filled, not stale",
                         want ? "on" : "off", Date().timeIntervalSince(tf), (clip.plan?.hasFill ?? false) ? "yes" : "no",
                         want ? "true" : "false", fs?.framesFrac.map { Fmt.pct($0) } ?? "-"))
            check(model.player.planHasFill == want && model.player.hasPlan,
                  want ? "preview switched to the fill plan (fill kernels + neighbour frames)" : "preview switched to the plain plan (no fill kernels)")
        }

        batchChecks(model: model, clip: clip, out: out, args: args, check: check, spin: spin)

        // ---------------------------------------------------------------- cancel a real re-analysis: whole group gone
        let planBefore = clip.manifest?.plan
        let smoothBefore = clip.manifest?.params.smoothness ?? 1.0
        clip.smoothness = 1.5
        check(clip.settingsChanged, "changing smoothness flags the analysis as stale")
        model.analyze(clip)
        _ = spin(300) { (clip.progress?.fraction ?? 0) > 0.15 || !clip.isBusy }
        let pg = clip.job?.pid ?? 0
        let before = pg > 0 ? tree(pg, in: ps()) : []
        let tc = Date()
        model.cancelAnalysis(clip)
        let stopped = spin(60) { !clip.isBusy }
        _ = spin(BridgeJob.killDelay + 4) { !GroupSpawn.alive(pg) && survivors(before).isEmpty }
        let after = ps().filter { $0.pgid == pg } + survivors(before).filter { $0.pgid != pg }
        let kinds = Set(before.map { c -> String in
            if c.command.contains("app_bridge") { return "bridge" }
            if c.command.contains("multiprocessing") { return "pool/tracker" }
            if c.command.contains("ffmpeg") { return "ffmpeg" }
            return URL(fileURLWithPath: String(c.command.split(separator: " ").first ?? "")).lastPathComponent
        })
        check(stopped && clip.phase == .cancelled && before.count >= 2 && after.isEmpty,
              String(format: "cancel-kills-group: %d processes in the bridge tree/group %d (%@) -> ps shows %d left after %.1f s (phase %@)",
                     before.count, pg, kinds.sorted().joined(separator: ", "), after.count, Date().timeIntervalSince(tc),
                     String(describing: clip.phase)))
        model.loadCachedAnalysis(clip)
        check(clip.isAnalyzed && clip.manifest?.plan == planBefore && abs((clip.manifest?.params.smoothness ?? 0) - smoothBefore) < 1e-6,
              "previous analysis kept after cancel (smoothness \(clip.manifest?.params.smoothness ?? -1))")
        _ = spin(BridgeJob.killDelay + 3) { !fm.fileExists(atPath: EngineConfig.scratchDir(forBridgePID: pg).path) }
        check(!fm.fileExists(atPath: EngineConfig.scratchDir(forBridgePID: pg).path), "no scratch dir left behind after cancel")

        // ---------------------------------------------------------------- fake bridges
        let fake = scratch.appendingPathComponent("fake_bridge.py")
        try? fakeBridge.write(to: fake, atomically: true, encoding: .utf8)
        let savedThreshold = AppModel.stallThreshold
        AppModel.stallThreshold = 3
        defer { AppModel.stallThreshold = savedThreshold }

        // stall watchdog + SIGTERM-ignoring group -> SIGKILL after killDelay
        EngineConfig.bridgeOverride = [EngineConfig.python.path, fake.path, "--mode", "stall"]
        model.analyze(clip)
        check(spin(20) { clip.isStalled }, "stall watchdog: “Still working — no update for \(clip.stallSeconds) s” after \(Int(AppModel.stallThreshold)) s without progress")
        check(spin(10) { clip.engineBusy != nil } && clip.engineBusy == false, "watchdog reports an idle engine (the fake only sleeps)")
        let spg = clip.job?.pid ?? 0
        let sBefore = spg > 0 ? tree(spg, in: ps()) : []
        let ts = Date()
        model.cancelAnalysis(clip)
        _ = spin(BridgeJob.killDelay + 5) { !GroupSpawn.alive(spg) }
        let dt = Date().timeIntervalSince(ts)
        let sAfter = ps().filter { $0.pgid == spg }
        check(sBefore.count == 3 && sAfter.isEmpty && dt > BridgeJob.killDelay - 0.5 && dt < BridgeJob.killDelay + 3,
              String(format: "SIGTERM ignored by bridge + 2 children -> whole group SIGKILLed after %.1f s; ps shows %d left", dt, sAfter.count))
        _ = spin(10) { !clip.isBusy }
        check(clip.phase == .cancelled && !clip.isStalled, "stalled analysis ends as cancelled")

        // abnormal exit -> error panel with the last stderr lines, scratch cleanup, Retry
        EngineConfig.bridgeOverride = [EngineConfig.python.path, fake.path, "--mode", "crash"]
        model.analyze(clip)
        var cpg: pid_t = 0
        _ = spin(30) { if cpg == 0, let p = clip.job?.pid { cpg = p }; return !clip.isBusy }
        let f1 = clip.failure
        check(f1?.title == "The engine stopped unexpectedly" && f1?.message.contains("exit code 3") == true
              && f1?.details.contains { $0.contains("MemoryError") } == true && f1?.canRetry == true,
              "error panel: “\(f1?.title ?? "-")” · \(f1?.message ?? "-") · last line “\(f1?.details.last ?? "-")”")
        let jobsDir = EngineConfig.workDir.appendingPathComponent("jobs").path
        func leftovers() -> [String] {
            (fm.fileExists(atPath: EngineConfig.scratchDir(forBridgePID: cpg).path) ? ["tmp/analyze-\(cpg)"] : [])
                + ((try? fm.contentsOfDirectory(atPath: jobsDir)) ?? []).filter { $0.contains("-\(cpg)-") }
        }
        _ = spin(BridgeJob.killDelay + 4) { leftovers().isEmpty }
        check(cpg > 0 && leftovers().isEmpty, "scratch of the crashed run (bridge tmp + engine job dir stand-ins) removed by the app")
        let groupsBefore = model.startedGroups.count
        model.retry(clip)
        _ = spin(30) { !clip.isBusy && model.startedGroups.count > groupsBefore }
        check(model.startedGroups.count == groupsBefore + 1 && clip.failure != nil, "Retry re-runs the analysis (fails again with the fake)")

        // structured engine error (e.g. disk full)
        EngineConfig.bridgeOverride = [EngineConfig.python.path, fake.path, "--mode", "error"]
        model.retry(clip)
        _ = spin(30) { !clip.isBusy }
        check(clip.failure?.title == "Not enough disk space" && clip.failure?.message.contains("1.2 GB") == true,
              "engine error event -> “\(clip.failure?.title ?? "-")”: \(clip.failure?.message ?? "-")")

        // quit while an analysis runs: shutdown() stops the whole group
        EngineConfig.bridgeOverride = [EngineConfig.python.path, fake.path, "--mode", "stall"]
        model.retry(clip)
        _ = spin(15) { clip.progress != nil }
        let qpg = clip.job?.pid ?? 0
        let tq = Date()
        model.shutdown()
        let qdt = Date().timeIntervalSince(tq)
        check(qpg > 0 && !GroupSpawn.alive(qpg) && ps().filter { $0.pgid == qpg }.isEmpty && qdt < 5,
              String(format: "app quit (shutdown) killed the running bridge group %d in %.1f s", qpg, qdt))
        EngineConfig.bridgeOverride = nil

        // ---------------------------------------------------------------- no orphans, checked with ps
        _ = spin(8) { model.startedGroups.allSatisfy { !GroupSpawn.alive($0) } }
        let groups = Set(model.startedGroups)
        let me = getpid()
        let orphans = ps().filter { groups.contains($0.pgid) || ($0.ppid == me && $0.command.contains("python")) }
            + survivors(before + sBefore).filter { !groups.contains($0.pgid) }   // children that left their group (python/ffmpeg)
        check(orphans.isEmpty, "no orphan processes from \(groups.count) bridge runs (ps): \(orphans.map { "\($0.pid) \($0.command.prefix(60))" })")
        check(userPrefs() == userPrefsBefore, "user's export folder / preset untouched (\(userPrefs().joined(separator: ", ")))")
        print("RESULT selftest-app \(ok ? "PASS" : "FAIL")")
        return ok ? 0 : 1
    }
}
