"""Локальный HTTP-интерфейс к тому же детектору, что и у приложения macOS."""
import io
import json
import logging
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vosk import Model, SetLogLevel

from speechcheck.acoustic import AcousticModel, check_wav
from speechcheck.echo import normalize
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.recording import RecordingDetector

STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
MAX_BYTES = 32 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, mime="application/json; charset=utf-8"):
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"ready": True})
        elif self.path in ASSETS:
            name, mime = ASSETS[self.path]
            self.reply(200, (STATIC / name).read_bytes(), mime)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/analyze":
            return self.send_error(404)
        if self.headers.get_content_type() != "audio/wav":
            return self.reply(415, {"error": "Нужен файл WAV."})
        try:
            size = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            return self.reply(411, {"error": "Не указана длина записи."})
        if not 0 < size <= MAX_BYTES:
            return self.reply(413, {"error": "Размер записи должен быть от 1 байта до 32 МиБ."})
        if not self.server.analysis_lock.acquire(blocking=False):
            return self.reply(503, {"error": "Детектор занят другой записью. Повторите проверку."})
        try:
            self.connection.settimeout(30)
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Запись получена не полностью.")
            with wave.open(io.BytesIO(data), "rb") as wav:
                check_wav(wav)
                frames = wav.getnframes()
                pcm = wav.readframes(frames)
                if frames * 2 != len(pcm):
                    raise ValueError("В WAV отсутствует часть звука.")
            segments = self.server.detector.analyze(pcm)
            self.reply(200, {"segments": segments})
        except (wave.Error, EOFError, ValueError) as error:
            self.reply(400, {"error": str(error) or "Повреждённый WAV."})
        except TimeoutError:
            self.reply(408, {"error": "Истекло время загрузки записи."})
        except Exception:
            logging.exception("Ошибка проверки записи")
            self.reply(500, {"error": "Не удалось проверить запись."})
        finally:
            self.server.analysis_lock.release()


if __name__ == "__main__":
    SetLogLevel(-1)
    words = {normalize(word) for word in LEXICON.read_text().split()}
    detector = RecordingDetector(Model(str(PROJECT / "models/vosk-model-small-ru-0.22")),
                                 AcousticModel(PROJECT / "models/voices.npz"), words)
    with ThreadingHTTPServer(("0.0.0.0", 8765), Handler) as server:
        server.detector = detector
        server.analysis_lock = threading.Lock()
        server.serve_forever()
