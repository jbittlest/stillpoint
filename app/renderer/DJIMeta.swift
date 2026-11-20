// sprender --keep-dji-meta: copy the source's DJI timed-metadata tracks (sample entry 'djmd' = per-frame telemetry,
// 'dbgi' = debug/IMU) into the finished export, so tools that read them (DJI Mimo overlays, gyro re-analysis) still
// find them. AVFoundation does not expose these tracks (no AVAssetTrack for them), so this works on the boxes:
//
//   1. the export must be a .mov/.mp4 whose moov is the last top-level box (AVAssetWriter's default layout)
//   2. the source's djmd / dbgi samples inside the exported window are read with pread (sample tables: stsz, stsc,
//      stco / co64, stts), trimmed to [window start, window end) and re-timed to start at 0 (= the --zero-base output)
//   3. the export's moov is cut off, a new mdat with those samples is appended, then the moov again with one new
//      trak per metadata track: the source's tkhd (new track ID), mdhd, hdlr, media header, dinf and stsd verbatim;
//      new stts / stsc / stsz / co64 (one chunk per track). No sample of the video / audio tracks moves.
// Returns a one-line summary, or throws with the reason (sprender then keeps the export without them).
import Foundation

enum DJIMeta {
    struct Failure: Error, CustomStringConvertible { let description: String }

    struct Box {
        let type: String
        let start: Int          // offset of the box header in its container
        let header: Int
        let size: Int
        var payload: Range<Int> { (start + header)..<(start + size) }
    }

    static func boxes(_ d: Data, _ r: Range<Int>) -> [Box] {
        var out: [Box] = []
        var o = r.lowerBound
        while o + 8 <= r.upperBound {
            var size = Int(be32(d, o)), hl = 8
            let t = String(bytes: d[(o + 4)..<(o + 8)], encoding: .isoLatin1) ?? "????"
            if size == 1 { guard o + 16 <= r.upperBound else { break }; size = Int(be64(d, o + 8)); hl = 16 }
            if size == 0 { size = r.upperBound - o }
            guard size >= hl, o + size <= r.upperBound else { break }
            out.append(Box(type: t, start: o, header: hl, size: size))
            o += size
        }
        return out
    }
    static func child(_ d: Data, _ b: Box, _ t: String) -> Box? { boxes(d, b.payload).first { $0.type == t } }
    static func be32(_ d: Data, _ o: Int) -> UInt32 { d.withUnsafeBytes { UInt32(bigEndian: $0.loadUnaligned(fromByteOffset: o - d.startIndex, as: UInt32.self)) } }
    static func be64(_ d: Data, _ o: Int) -> UInt64 { d.withUnsafeBytes { UInt64(bigEndian: $0.loadUnaligned(fromByteOffset: o - d.startIndex, as: UInt64.self)) } }
    static func u32(_ v: UInt32) -> Data { withUnsafeBytes(of: v.bigEndian) { Data($0) } }
    static func u64(_ v: UInt64) -> Data { withUnsafeBytes(of: v.bigEndian) { Data($0) } }
    static func box(_ t: String, _ payload: Data) -> Data { u32(UInt32(8 + payload.count)) + t.data(using: .isoLatin1)! + payload }
    static func full(_ t: String, _ payload: Data) -> Data { box(t, u32(0) + payload) }

    /// Top-level boxes of a file, reading only their headers.
    static func topLevel(_ fh: FileHandle, size fileSize: Int) throws -> [Box] {
        var out: [Box] = []
        var o = 0
        while o + 8 <= fileSize {
            try fh.seek(toOffset: UInt64(o))
            guard let h = try fh.read(upToCount: 16), h.count >= 8 else { break }
            var size = Int(be32(h, h.startIndex)), hl = 8
            let t = String(bytes: h[(h.startIndex + 4)..<(h.startIndex + 8)], encoding: .isoLatin1) ?? "????"
            if size == 1, h.count >= 16 { size = Int(be64(h, h.startIndex + 8)); hl = 16 }
            if size == 0 { size = fileSize - o }
            guard size >= hl, o + size <= fileSize else { throw Failure(description: "malformed box at \(o)") }
            out.append(Box(type: t, start: o, header: hl, size: size))
            o += size
        }
        return out
    }

    static func readMoov(_ url: URL) throws -> (Data, [Box], Int, FileHandle) {
        let fh = try FileHandle(forReadingFrom: url)
        let size = Int(try fh.seekToEnd())
        let top = try topLevel(fh, size: size)
        guard let m = top.first(where: { $0.type == "moov" }) else { throw Failure(description: "no moov in \(url.lastPathComponent)") }
        try fh.seek(toOffset: UInt64(m.start))
        guard let d = try fh.read(upToCount: m.size), d.count == m.size else { throw Failure(description: "short moov read") }
        return (Data(d), top, size, fh)
    }

    struct Track {
        var kind: String
        var trak: Data              // the source trak box (rebased at 0)
        var timescale: Double
        var sizes: [Int] = []
        var durations: [UInt32] = []
        var data = Data()
    }

    /// The source's djmd / dbgi samples in [t0, t1) (seconds, source timeline).
    static func sourceTracks(_ src: URL, t0: Double, t1: Double) throws -> [Track] {
        let (moov, _, _, fh) = try readMoov(src)
        defer { try? fh.close() }
        let m = Box(type: "moov", start: 0, header: 8, size: moov.count)
        var out: [Track] = []
        for trak in boxes(moov, m.payload) where trak.type == "trak" {
            guard let mdia = child(moov, trak, "mdia"), let mdhd = child(moov, mdia, "mdhd"),
                  let minf = child(moov, mdia, "minf"), let stbl = child(moov, minf, "stbl"),
                  let stsd = child(moov, stbl, "stsd"), stsd.size >= 24 else { continue }
            let fmt = String(bytes: moov[(stsd.payload.lowerBound + 12)..<(stsd.payload.lowerBound + 16)], encoding: .isoLatin1) ?? ""
            guard fmt == "djmd" || fmt == "dbgi" else { continue }
            let mv = moov[mdhd.payload.lowerBound]
            let ts = Double(be32(moov, mdhd.payload.lowerBound + (mv == 1 ? 20 : 12)))
            guard ts > 0, let stsz = child(moov, stbl, "stsz"), let stsc = child(moov, stbl, "stsc"),
                  let stts = child(moov, stbl, "stts") else { continue }
            let co = child(moov, stbl, "stco") ?? child(moov, stbl, "co64")
            guard let co else { continue }
            // sample sizes
            let p = stsz.payload.lowerBound
            let uniform = Int(be32(moov, p + 4)), n = Int(be32(moov, p + 8))
            let sizes = (0..<n).map { uniform != 0 ? uniform : Int(be32(moov, p + 12 + 4 * $0)) }
            // chunk offsets
            let cp = co.payload.lowerBound, nc = Int(be32(moov, cp + 4))
            let chunks: [Int] = (0..<nc).map { co.type == "co64" ? Int(be64(moov, cp + 8 + 8 * $0)) : Int(be32(moov, cp + 8 + 4 * $0)) }
            // sample -> offset through stsc
            let sp = stsc.payload.lowerBound, ns = Int(be32(moov, sp + 4))
            var runs: [(first: Int, per: Int)] = (0..<ns).map { (Int(be32(moov, sp + 8 + 12 * $0)), Int(be32(moov, sp + 12 + 12 * $0))) }
            if runs.isEmpty { runs = [(1, n)] }
            var offsets: [Int] = []
            offsets.reserveCapacity(n)
            var s = 0
            for (ri, r) in runs.enumerated() {
                let lastChunk = ri + 1 < runs.count ? runs[ri + 1].first - 1 : nc
                guard r.first >= 1 else { break }
                for c in r.first...max(r.first, lastChunk) where c <= nc && s < n {
                    var o = chunks[c - 1]
                    for _ in 0..<r.per where s < n { offsets.append(o); o += sizes[s]; s += 1 }
                }
            }
            guard offsets.count == n else { throw Failure(description: "\(fmt): sample table mismatch (\(offsets.count)/\(n))") }
            // durations
            let tp = stts.payload.lowerBound, nt = Int(be32(moov, tp + 4))
            var durs: [UInt32] = []
            durs.reserveCapacity(n)
            for e in 0..<nt {
                let cnt = Int(be32(moov, tp + 8 + 8 * e)), dd = be32(moov, tp + 12 + 8 * e)
                durs += [UInt32](repeating: dd, count: cnt)
            }
            guard durs.count >= n else { throw Failure(description: "\(fmt): stts shorter than stsz") }
            var tr = Track(kind: fmt, trak: Data(moov[trak.start..<(trak.start + trak.size)]), timescale: ts)
            var t: Double = 0
            for i in 0..<n {
                let ti = t / ts
                t += Double(durs[i])
                guard ti >= t0 - 1e-6, ti < t1 - 1e-6 else { continue }
                try fh.seek(toOffset: UInt64(offsets[i]))
                guard let b = try fh.read(upToCount: sizes[i]), b.count == sizes[i] else { throw Failure(description: "\(fmt): short read") }
                tr.data.append(b); tr.sizes.append(sizes[i]); tr.durations.append(durs[i])
            }
            if !tr.sizes.isEmpty { out.append(tr) }
        }
        return out
    }

    /// The source trak rebuilt around new sample tables (chunk at `chunkOffset`).
    static func rebuild(_ tr: Track, trackID: UInt32, movieTS: UInt32, chunkOffset: UInt64) throws -> Data {
        let d = tr.trak
        let trak = Box(type: "trak", start: 0, header: 8, size: d.count)
        guard var tkhd = child(d, trak, "tkhd").map({ Data(d[$0.start..<($0.start + $0.size)]) }),
              let mdia = child(d, trak, "mdia"), let mdhdB = child(d, mdia, "mdhd"), let hdlr = child(d, mdia, "hdlr"),
              let minf = child(d, mdia, "minf"), let stbl = child(d, minf, "stbl"), let stsd = child(d, stbl, "stsd")
        else { throw Failure(description: "\(tr.kind): incomplete trak") }
        let mediaDur = tr.durations.reduce(UInt64(0)) { $0 + UInt64($1) }
        let movieDur = UInt64((Double(mediaDur) * Double(movieTS) / tr.timescale).rounded())
        // tkhd: track ID + duration (movie timescale)
        let tv = tkhd[8]
        func put32(_ data: inout Data, _ o: Int, _ v: UInt32) { data.replaceSubrange(o..<(o + 4), with: u32(v)) }
        func put64(_ data: inout Data, _ o: Int, _ v: UInt64) { data.replaceSubrange(o..<(o + 8), with: u64(v)) }
        if tv == 1 { put32(&tkhd, 8 + 4 + 16, trackID); put64(&tkhd, 8 + 4 + 24, movieDur) }
        else { put32(&tkhd, 8 + 4 + 8, trackID); put32(&tkhd, 8 + 4 + 16, UInt32(min(movieDur, UInt64(UInt32.max)))) }
        var mdhd = Data(d[mdhdB.start..<(mdhdB.start + mdhdB.size)])
        if mdhd[8] == 1 { put64(&mdhd, 8 + 4 + 20, mediaDur) } else { put32(&mdhd, 8 + 4 + 12, UInt32(min(mediaDur, UInt64(UInt32.max)))) }
        // sample tables
        var stts = Data(), runs: [(UInt32, UInt32)] = []
        for x in tr.durations { if let l = runs.last, l.1 == x { runs[runs.count - 1].0 += 1 } else { runs.append((1, x)) } }
        stts.append(u32(UInt32(runs.count))); for r in runs { stts.append(u32(r.0)); stts.append(u32(r.1)) }
        var stsz = u32(0) + u32(UInt32(tr.sizes.count)); for s in tr.sizes { stsz.append(u32(UInt32(s))) }
        let stsc = u32(1) + u32(1) + u32(UInt32(tr.sizes.count)) + u32(1)
        let co64 = u32(1) + u64(chunkOffset)
        let newStbl = box("stbl", Data(d[stsd.start..<(stsd.start + stsd.size)]) + full("stts", stts) + full("stsc", stsc)
                                  + full("stsz", stsz) + full("co64", co64))
        var minfPayload = Data()
        for b in boxes(d, minf.payload) where b.type != "stbl" { minfPayload.append(d[b.start..<(b.start + b.size)]) }
        let newMinf = box("minf", minfPayload + newStbl)
        let newMdia = box("mdia", mdhd + Data(d[hdlr.start..<(hdlr.start + hdlr.size)]) + newMinf)
        return box("trak", tkhd + newMdia)
    }

    /// Append the source's djmd / dbgi tracks over [t0, t1) to `out` (in place). Returns "djmd 3029 samples, ...".
    static func append(source: URL, out: URL, t0: Double, t1: Double) throws -> String {
        let tracks = try sourceTracks(source, t0: t0, t1: t1)
        guard !tracks.isEmpty else { throw Failure(description: "the source has no djmd / dbgi track") }
        let (moov, top, fileSize, fh) = try readMoov(out)
        try? fh.close()
        guard let mb = top.last, mb.type == "moov", mb.start + mb.size == fileSize else {
            throw Failure(description: "the export's moov is not at the end of the file")
        }
        let m = Box(type: "moov", start: 0, header: mb.header, size: moov.count)
        guard mb.header == 8, let mvhd = child(moov, m, "mvhd") else { throw Failure(description: "unexpected moov layout") }
        let mvv = moov[mvhd.payload.lowerBound]
        let movieTS = be32(moov, mvhd.payload.lowerBound + (mvv == 1 ? 20 : 12))
        let nextIDOff = mvhd.start + mvhd.size - 4
        var nextID = be32(moov, nextIDOff)
        // new mdat right where the moov was
        let mdatHeader = 16                                         // 64-bit size header: no 4 GB limit
        let payload = tracks.reduce(0) { $0 + $1.data.count }
        var traks = Data(), off = UInt64(mb.start + mdatHeader)
        for tr in tracks {
            traks.append(try rebuild(tr, trackID: nextID, movieTS: movieTS, chunkOffset: off))
            nextID += 1
            off += UInt64(tr.data.count)
        }
        var newMoov = Data(moov[m.payload])
        newMoov.replaceSubrange((nextIDOff - 8)..<(nextIDOff - 4), with: u32(nextID))
        newMoov = box("moov", newMoov + traks)
        let w = try FileHandle(forWritingTo: out)
        defer { try? w.close() }
        try w.truncate(atOffset: UInt64(mb.start))
        try w.seekToEnd()
        try w.write(contentsOf: u32(1) + "mdat".data(using: .ascii)! + u64(UInt64(mdatHeader + payload)))
        for tr in tracks { try w.write(contentsOf: tr.data) }
        try w.write(contentsOf: newMoov)
        return tracks.map { "\($0.kind) \($0.sizes.count) samples" }.joined(separator: ", ")
    }
}
