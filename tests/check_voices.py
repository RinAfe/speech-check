"""Измерить срабатывания полного детектора на отложенных записях одного слова."""
import argparse
import json
from collections import Counter
from pathlib import Path

from vosk import Model, SetLogLevel

from speechcheck.acoustic import AcousticModel
from speechcheck.echo import normalize
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.recording import RecordingDetector


def measure(model_path):
    rows = json.loads((PROJECT / "corpus/manifest.json").read_text())
    train_speakers = {r["speaker"] for r in rows if r["split"] == "train"}
    test = [r for r in rows if r["split"] == "test"]
    if train_speakers.intersection(r["speaker"] for r in test):
        raise ValueError("Один и тот же диктор присутствует в обучении и тесте")
    if len({r["pcm_sha256"] for r in rows}) != len(rows):
        raise ValueError("Обнаружены повторяющиеся записи")
    asr = Model(str(PROJECT / "models/vosk-model-small-ru-0.22"))
    audio = AcousticModel(model_path)
    lexicon = {normalize(w) for w in LEXICON.read_text().split()}
    detector = RecordingDetector(asr, audio, lexicon)
    counts = {"obscene": Counter(), "neutral": Counter()}
    details = []
    for row in test:
        parts = detector.read(PROJECT / row["file"])
        events = [event for part in parts for event in part["events"]]
        statuses = {event["status"] for event in events}
        # На каждом клипе одно слово. Любой автоматический флаг отмечает весь клип.
        decision = "clear"
        if "flag" in statuses:
            decision = "flag"
        elif "review" in statuses:
            decision = "review"
        counts[row["label"]][decision] += 1
        details.append({"file": row["file"], "word": row["word"], "speaker": row["speaker"],
                        "expected": row["label"], "decision": decision,
                        "transcript": " ".join(p["text"] for p in parts), "events": events})
    return {"model": model_path.name, "counts": counts, "clips": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic", type=Path, default=PROJECT / "models/voices.npz")
    args = parser.parse_args()
    SetLogLevel(-1)
    print(json.dumps(measure(args.acoustic), ensure_ascii=False, indent=2))
