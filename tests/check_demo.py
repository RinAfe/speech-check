"""Проверка двух фраз через обычный потоковый распознаватель."""
import wave

from vosk import Model, SetLogLevel

from speechcheck.acoustic import AcousticModel
from speechcheck.echo import normalize
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.streaming import analyze, confirm_single_word, decide


def demo_pcm(name):
    with wave.open(str(PROJECT / "demo" / name), "rb") as reader:
        return reader.readframes(reader.getnframes())


if __name__ == "__main__":
    SetLogLevel(-1)
    asr = Model(str(PROJECT / "models/vosk-model-small-ru-0.22"))
    audio = AcousticModel(PROJECT / "models/voices.npz")
    words = {normalize(w) for w in LEXICON.read_text().split()}
    clean = demo_pcm("negative.wav")
    pause = bytes(2 * 32000)  # Две секунды тишины в PCM16 при 16000 Гц.
    stream = clean + pause + demo_pcm("positive.wav")
    offset = (len(clean) + len(pause)) / 32000
    blocks = (stream[i:i + 8000] for i in range(0, len(stream), 8000))
    events = [event for part in analyze(blocks, asr, words, audio) for event in part["events"]]
    assert len(events) == 1, events
    event = events[0]
    assert event["status"] == "flag" and normalize(event["word"]) in words, event
    assert offset - 0.12 <= event["start"] < event["end"] <= offset + 0.75, event
    assert decide(True, 0.99, "neutral")[0] == "review"
    assert decide(False, 0.99, "obscene")[0] == "review"
    assert decide(True, 0.20, "obscene")[0] == "review"
    # Пограничная уверенность Vosk при близком совпадении с тем же словом.
    word = {"word": "хуй", "conf": 0.48}
    evidence = {"label": "obscene", "nearest": "хуй-195", "distance_db": 2.3, "other_db": 5.75}
    assert confirm_single_word(word, evidence, b"", None)
    assert not confirm_single_word(word, dict(evidence, nearest="хуйня-195"), b"", None)
    assert not confirm_single_word(word, dict(evidence, label="neutral"), b"", None)
    print("Обе фразы, абсолютные таймстемпы и спорные решения прошли проверку.")
