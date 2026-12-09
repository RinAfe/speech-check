import AVFoundation
import SwiftUI

enum Phase { case ready, permission, recording, analyzing }

@MainActor
final class Recorder: NSObject, ObservableObject, AVAudioRecorderDelegate {
    @Published private(set) var phase = Phase.ready
    @Published private(set) var phrase: Phrase?
    @Published private(set) var issue: String?
    @Published private(set) var denied = false
    @Published private(set) var started = Date()

    private var recorder: AVAudioRecorder?
    private var playback: (id: UUID, engine: AVAudioEngine)?
    private var file: URL?
    private let project = Bundle.main.bundleURL.deletingLastPathComponent()

    func toggle() {
        switch phase {
        case .ready:
            stopListening()
            issue = nil
            denied = false
            phase = .permission
            Task {
                let allowed = await AVCaptureDevice.requestAccess(for: .audio)
                guard phase == .permission else { return }
                guard allowed else {
                    denied = true
                    issue = "Разрешите доступ в настройках macOS и нажмите микрофон ещё раз."
                    phase = .ready
                    return
                }
                begin()
            }
        case .recording:
            guard let input = recorder else { return }
            input.stop()
            finish(input, successfully: true)
        case .permission, .analyzing:
            break
        }
    }

    private func begin() {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("phrase-" + UUID().uuidString + ".wav")
        let format: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000,
            AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false
        ]
        do {
            let input = try AVAudioRecorder(url: url, settings: format)
            input.delegate = self
            guard input.record() else {
                throw AppProblem(message: "Запись не началась. Проверьте устройство ввода в настройках звука.")
            }
            discardFile()
            file = url
            recorder = input
            phrase = nil
            started = Date()
            phase = .recording
        } catch {
            try? FileManager.default.removeItem(at: url)
            issue = "Ошибка микрофона. " + error.localizedDescription
            phase = .ready
        }
    }

    // Эти уведомления могут прийти вне главного потока.
    nonisolated func audioRecorderDidFinishRecording(_ input: AVAudioRecorder, successfully ok: Bool) {
        Task { @MainActor in finish(input, successfully: ok) }
    }

    private func finish(_ input: AVAudioRecorder, successfully ok: Bool) {
        guard input === recorder else { return }
        recorder = nil
        guard ok, let url = file else {
            issue = "Запись прервалась. Попробуйте ещё раз."
            phase = .ready
            return
        }
        phase = .analyzing
        let root = project
        Task {
            do {
                let result = try await Task.detached { try Detector.analyze(url, project: root) }.value
                guard file == url else { return }
                phrase = result
            } catch {
                guard file == url else { return }
                issue = error.localizedDescription
            }
            phase = .ready
        }
    }

    nonisolated func audioRecorderEncodeErrorDidOccur(_ input: AVAudioRecorder, error: Error?) {
        Task { @MainActor in
            guard input === recorder else { return }
            recorder = nil
            input.stop()
            issue = "Не удалось сохранить звук с микрофона."
            phase = .ready
        }
    }

    func listen(_ event: SpeechEvent) {
        guard let file else { return }
        stopListening()
        do {
            let audio = try AVAudioFile(forReading: file)
            let frames = try event.playbackFrames(in: audio)
            let engine = AVAudioEngine()
            let node = AVAudioPlayerNode()
            let id = UUID()
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: audio.processingFormat)
            node.scheduleSegment(audio, startingFrame: frames.lowerBound,
                                 frameCount: AVAudioFrameCount(frames.count), at: nil,
                                 completionCallbackType: .dataPlayedBack) { [weak self] _ in
                Task { @MainActor in
                    if self?.playback?.id == id { self?.stopListening() }
                }
            }
            try engine.start()
            playback = (id, engine)
            node.play()
        } catch { issue = error.localizedDescription }
    }

    private func stopListening() {
        let current = playback
        playback = nil
        current?.engine.stop()
    }

    private func discardFile() {
        if let file { try? FileManager.default.removeItem(at: file) }
        file = nil
    }

    func close() {
        recorder?.delegate = nil
        recorder?.stop()
        recorder = nil
        phrase = nil
        phase = .ready
        stopListening()
        discardFile()
    }
}
