import AVFoundation

extension SpeechEvent {
    func playbackFrames(in file: AVAudioFile) throws -> Range<AVAudioFramePosition> {
        let rate = file.processingFormat.sampleRate
        let duration = Double(file.length) / rate
        guard start.isFinite, end.isFinite, end >= start, file.length > 0 else {
            throw AppProblem(message: "Не удалось определить границы фрагмента.")
        }
        // На короткой записи можно прослушать фразу целиком.
        if duration <= 2 { return 0..<file.length }
        let from = max(0, min(duration, start - 0.45))
        let to = min(duration, max(0, end + 0.65))
        let first = AVAudioFramePosition(floor(from * rate))
        let last = min(file.length, AVAudioFramePosition(ceil(to * rate)))
        guard last > first, last - first <= Int64(UInt32.max) else {
            throw AppProblem(message: "Фрагмент находится за пределами записи.")
        }
        return first..<last
    }
}
