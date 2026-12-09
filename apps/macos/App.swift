import SwiftUI
import AppKit

@main
struct SpeechApp: App {
    @StateObject private var session = Recorder()
    var body: some Scene {
        Window("Проверка речи", id: "main") {
            PhraseView(session: session)
                .onDisappear { session.close() }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    session.close()
                }
        }
        .defaultSize(width: 520, height: 560)
        .windowResizability(.contentMinSize)
    }
}

struct PhraseView: View {
    @ObservedObject var session: Recorder

    var body: some View {
        VStack(spacing: 18) {
            Spacer(minLength: 4)
            Text("Проверка речи").font(.largeTitle.bold())
            Button(action: session.toggle) {
                Image(systemName: session.phase == .recording ? "stop.fill" : "mic.fill")
                    .font(.system(size: 34, weight: .medium))
                    .foregroundStyle(.white)
                    .frame(width: 84, height: 84)
                    .background(session.phase == .recording ? Color.red : Color.indigo, in: Circle())
            }
            .buttonStyle(.plain)
            .disabled(session.phase == .analyzing || session.phase == .permission)
            .accessibilityLabel(session.phase == .recording ? "Остановить и проверить" : "Записать фразу")
            Group {
                switch session.phase {
                case .ready: Text("Нажмите микрофон и произнесите фразу")
                case .permission: Text("Ожидаем доступ к микрофону…")
                case .analyzing: ProgressView("Проверяем фразу…").controlSize(.small)
                case .recording:
                    HStack {
                        Text(session.started, style: .timer).monospacedDigit()
                        Text("·  Нажмите ещё раз, чтобы закончить")
                    }
                }
            }
            .foregroundStyle(.secondary)
            if let message = session.issue {
                Text(message).foregroundStyle(.red).textSelection(.enabled)
                if session.denied {
                    Link("Открыть настройки микрофона", destination: URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
                }
            }
            if let phrase = session.phrase, session.phase == .ready {
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text(phrase.headline).font(.title2.bold())
                        if phrase.transcript.isEmpty {
                            Text("Попробуйте сказать фразу ещё раз.")
                        } else {
                            Text("Расшифровка").font(.caption).foregroundStyle(.secondary)
                            ForEach(Array(phrase.segments.enumerated()), id: \.offset) { _, segment in
                                if phrase.multipleVoices {
                                    Text(segment.speaker.map { "Голос " + String($0) } ?? "Говорящий не определён")
                                        .font(.caption.bold()).foregroundStyle(.secondary)
                                }
                                Text(segment.text).textSelection(.enabled)
                            }
                        }
                        ForEach(Array(phrase.events.enumerated()), id: \.offset) { _, event in
                            HStack {
                                VStack(alignment: .leading) {
                                    Text(event.text_hit ? "«" + event.word + "»" : "Не удалось уверенно определить слово").bold()
                                    if let alternative = event.alternative {
                                        Text("Вторая версия — «" + alternative + "»").font(.caption)
                                    }
                                    if phrase.multipleVoices, let speaker = event.speaker {
                                        Text("Голос " + String(speaker)).font(.caption)
                                    }
                                    Text(event.status == "flag" ? "Обнаружен мат" : "Стоит прослушать")
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button { session.listen(event) } label: {
                                    Label(String(format: "%.2f–%.2f с", event.start, event.end),
                                          systemImage: "play.fill")
                                }
                                .help("Прослушать слово с небольшим запасом до и после")
                            }
                            .padding(10).background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            Spacer(minLength: 4)
        }
        .padding(28)
        .frame(minWidth: 450, minHeight: 395)
    }
}
