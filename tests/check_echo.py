"""Проверки правил, таймстемпов и полного детектора на голосе Milena."""
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from vosk import Model, SetLogLevel

from speechcheck.acoustic import AcousticModel
from speechcheck.echo import normalize
from speechcheck.echo import written_echo
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.streaming import analyze, annotate
from training.demo_train import speak

if __name__ == "__main__":
    for form in ("хуестница", "кружка-хуеружка", "ХУЁБУКВА", "хуяблоки", "хуимашина"):
        assert written_echo(form), form
    for form in ("лестница", "подстрахуй", "художник", "пирушка", "хулиган", "хулахуп"):
        assert not written_echo(form), form

    SetLogLevel(-1)
    model = Model(str(PROJECT / "models/vosk-model-small-ru-0.22"))
    audio = AcousticModel(PROJECT / "models/voices.npz")
    lexicon = {normalize(w) for w in LEXICON.read_text().split()}
    # Когда Vosk сохранил новое слово, правило должно отметить именно его интервал.
    result = {"text": "кружка хуеружка", "result": [
        {"word": "кружка", "conf": 1.0, "start": 0.0, "end": 0.4},
        {"word": "хуеружка", "conf": 1.0, "start": 0.4, "end": 1.0},
    ]}
    marks = annotate(result, bytes(32000), 0, lexicon, audio)["events"]
    assert len(marks) == 1 and marks[0]["pattern"] == "written_echo", marks
    assert (marks[0]["start"], marks[0]["end"], marks[0]["status"]) == (0.4, 1.0, "review")
    cases = {
        "лестница хуестница": "spoken_echo",
        "кружка хуеружка": "spoken_echo",
        "машина хуяшина": "spoken_echo",
        "хуестница": "spoken_prefix",
        "хуеружка": "spoken_prefix",
        "лестница лестница": None,
        "кружка кружка": None,
        "кружка подружка": None,
        "сейчас всё выяснится": None,
        "пирушка": None,
    }
    with TemporaryDirectory() as temp:
        path = Path(temp) / "phrase.wav"
        for phrase, expected in cases.items():
            speak(phrase, 175, path)
            with wave.open(str(path), "rb") as reader:
                duration = reader.getnframes() / reader.getframerate()
                blocks = iter(lambda: reader.readframes(4000), b"")
                events = [e for part in analyze(blocks, model, lexicon, audio) for e in part["events"]]
            if expected:
                assert len(events) == 1, (phrase, events)
                event = events[0]
                assert event.get("pattern") == expected and event["status"] == "review", (phrase, events)
                assert 0 <= event["start"] < event["end"] <= duration + 0.03, (phrase, events)
                if expected == "spoken_echo":
                    assert event["start"] > 0.25, (phrase, events)
            else:
                assert not events, (phrase, events)
            print(phrase, events[0]["status"] if events else "без метки")
