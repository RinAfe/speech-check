import Foundation

struct SpeechEvent: Decodable, Hashable {
    let word: String
    let start: Double
    let end: Double
    let status: String
    let text_hit: Bool
    let speaker: Int?
    let alternative: String?
}

struct Segment: Decodable {
    let text: String
    let speaker: Int?
    let events: [SpeechEvent]
}

struct Phrase {
    let segments: [Segment]
    var transcript: String { segments.map(\.text).joined(separator: " ") }
    var events: [SpeechEvent] { segments.flatMap(\.events) }
    var multipleVoices: Bool { Set(segments.compactMap(\.speaker)).count > 1 }

    var headline: String {
        if transcript.isEmpty { return "Речь не распознана" }
        if events.contains(where: { $0.status == "flag" }) { return "Обнаружен мат" }
        if !events.isEmpty { return "Есть сомнительные фрагменты" }
        return "Мат не обнаружен"
    }
}

struct AppProblem: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

enum Detector {
    // Распознаватель уже умеет читать WAV и печатает по строке JSON на сегмент.
    static func analyze(_ wav: URL, project: URL) throws -> Phrase {
        let process = Process()
        process.executableURL = project.appendingPathComponent(".venv/bin/python")
        process.currentDirectoryURL = project
        process.arguments = ["-m", "speechcheck", wav.path]
        let output = Pipe()
        process.standardOutput = output
        try process.run()
        let bytes = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw AppProblem(message: "Не удалось запустить детектор. Проверьте окружение .venv и папку models в проекте.")
        }
        let segments = try bytes.split(separator: 10).map {
            try JSONDecoder().decode(Segment.self, from: Data($0))
        }
        return Phrase(segments: segments)
    }
}
