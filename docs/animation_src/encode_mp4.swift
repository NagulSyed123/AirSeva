import Foundation
import AVFoundation
import CoreVideo
import CoreGraphics
import ImageIO

// Native macOS AVAssetWriter encoder: reads sequential PNG frames from a directory (frame_%05d.png),
// optionally mixes an audio file (WAV/M4A/AIFF), and writes H.264 High Profile MP4 + AAC 48kHz.
// Usage: encode_mp4 <frames_dir> <fps> <out.mp4> [audio_path] [bitrate_bps]

struct EncoderError: Error, CustomStringConvertible {
    let description: String
}

func makePixelBuffer(from cgImage: CGImage, width: Int, height: Int, pool: CVPixelBufferPool?) throws -> CVPixelBuffer {
    var pixelBuffer: CVPixelBuffer?
    if let pool = pool {
        let status = CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer)
        guard status == kCVReturnSuccess, let pb = pixelBuffer else {
            throw EncoderError(description: "Pool alloc failed: \(status)")
        }
        pixelBuffer = pb
    } else {
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32ARGB, attrs as CFDictionary, &pixelBuffer)
        guard status == kCVReturnSuccess else {
            throw EncoderError(description: "CVPixelBufferCreate failed: \(status)")
        }
    }
    let pb = pixelBuffer!
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    guard let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(pb),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
    ) else {
        throw EncoderError(description: "CGContext failed")
    }
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    return pb
}

func loadCGImage(_ url: URL) throws -> CGImage {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw EncoderError(description: "Failed to load frame: \(url.path)")
    }
    return img
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count >= 4 else {
        throw EncoderError(description: "Usage: encode_mp4 <frames_dir> <fps> <out.mp4> [audio_path] [bitrate_bps]")
    }
    let framesDir = URL(fileURLWithPath: args[1], isDirectory: true)
    let fps = Int32(args[2]) ?? 30
    let outURL = URL(fileURLWithPath: args[3])
    let audioPath = args.count >= 5 && args[4] != "-" && !args[4].isEmpty ? args[4] : nil
    let bitrate = args.count >= 6 ? (Int(args[5]) ?? 8_000_000) : 8_000_000

    let fm = FileManager.default
    let frameFiles = try fm.contentsOfDirectory(at: framesDir, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension.lowercased() == "png" && $0.lastPathComponent.hasPrefix("frame_") }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard !frameFiles.isEmpty else {
        throw EncoderError(description: "No frame_*.png found in \(framesDir.path)")
    }

    let firstImg = try loadCGImage(frameFiles[0])
    let width = firstImg.width
    let height = firstImg.height
    print("Encoding \(frameFiles.count) frames (\(width)x\(height) @ \(fps) fps) -> \(outURL.lastPathComponent)")

    if fm.fileExists(atPath: outURL.path) {
        try fm.removeItem(at: outURL)
    }

    let tempVideoURL = audioPath != nil
        ? outURL.deletingLastPathComponent().appendingPathComponent("_tmp_video_\(UUID().uuidString).mp4")
        : outURL

    let writer = try AVAssetWriter(outputURL: tempVideoURL, fileType: .mp4)
    let videoSettings: [String: Any] = [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: width,
        AVVideoHeightKey: height,
        AVVideoCompressionPropertiesKey: [
            AVVideoAverageBitRateKey: bitrate,
            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            AVVideoMaxKeyFrameIntervalKey: Int(fps * 2),
        ],
    ]
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
    input.expectsMediaDataInRealTime = false
    let pbAttrs: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
        kCVPixelBufferWidthKey as String: width,
        kCVPixelBufferHeightKey as String: height,
    ]
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: pbAttrs)
    writer.add(input)

    guard writer.startWriting() else {
        throw EncoderError(description: "startWriting failed: \(String(describing: writer.error))")
    }
    writer.startSession(atSourceTime: .zero)

    let frameDuration = CMTime(value: 1, timescale: fps)
    for (idx, fileURL) in frameFiles.enumerated() {
        while !input.isReadyForMoreMediaData {
            Thread.sleep(forTimeInterval: 0.002)
        }
        let img = (idx == 0) ? firstImg : try loadCGImage(fileURL)
        let pb = try makePixelBuffer(from: img, width: width, height: height, pool: adaptor.pixelBufferPool)
        let pts = CMTimeMultiply(frameDuration, multiplier: Int32(idx))
        if !adaptor.append(pb, withPresentationTime: pts) {
            throw EncoderError(description: "Append failed at frame \(idx): \(String(describing: writer.error))")
        }
        if idx > 0 && idx % 150 == 0 {
            print("  encoded \(idx)/\(frameFiles.count)")
        }
    }
    input.markAsFinished()
    let vGroup = DispatchGroup()
    vGroup.enter()
    writer.finishWriting { vGroup.leave() }
    vGroup.wait()
    if writer.status != .completed {
        throw EncoderError(description: "Video write failed: \(String(describing: writer.error))")
    }

    guard let aPath = audioPath else {
        print("DONE (video only): \(outURL.path)")
        return
    }

    // Mux H.264 video + audio track cleanly into final MP4 using AVAssetExportSession
    let comp = AVMutableComposition()
    let vAsset = AVURLAsset(url: tempVideoURL)
    let aAsset = AVURLAsset(url: URL(fileURLWithPath: aPath))

    let sem = DispatchSemaphore(value: 0)
    var exportErr: Error?
    Task {
        do {
            let vTracks = try await vAsset.loadTracks(withMediaType: .video)
            let vDur = try await vAsset.load(.duration)
            let compV = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
            try compV.insertTimeRange(CMTimeRange(start: .zero, duration: vDur), of: vTracks[0], at: .zero)

            let aTracks = try await aAsset.loadTracks(withMediaType: .audio)
            let aDur = try await aAsset.load(.duration)
            let useDur = min(vDur, aDur)
            let compA = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
            try compA.insertTimeRange(CMTimeRange(start: .zero, duration: useDur), of: aTracks[0], at: .zero)

            guard let exporter = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetHighestQuality) else {
                throw EncoderError(description: "Failed to create export session")
            }
            exporter.outputURL = outURL
            exporter.outputFileType = .mp4
            exporter.shouldOptimizeForNetworkUse = true
            try await exporter.export(to: outURL, as: .mp4)
        } catch {
            exportErr = error
        }
        sem.signal()
    }
    sem.wait()
    try? fm.removeItem(at: tempVideoURL)
    if let err = exportErr {
        throw err
    }
    print("DONE (video + audio): \(outURL.path)")
}

do {
    try run()
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
