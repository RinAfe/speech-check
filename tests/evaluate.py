"""Оценка на размеченных человеком WAV. Формат разметки описан в README."""
import argparse
import json
import wave
from pathlib import Path

from vosk import Model, SetLogLevel

from speechcheck.acoustic import AcousticModel, check_wav
from speechcheck.echo import normalize
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.recording import RecordingDetector


def overlap(a, b):
    # IoU — доля пересечения в объединении двух интервалов.
    common = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    span = max(a[1], b[1]) - min(a[0], b[0])
    return common / span


def count_matches(predicted, truth):
    # Сопоставляем неперекрывающиеся слова. Одна метка засчитывается только один раз.
    pending = list(truth)
    hits = 0
    for interval in predicted:
        if pending:
            closest = max(pending, key=lambda ref: overlap(interval, ref))
            if overlap(interval, closest) >= 0.5:
                pending.remove(closest)
                hits += 1
    return hits


def ratio(a, b):
    return round(a / b, 3) if b else None


def main():
    parser = argparse.ArgumentParser(description="Сравнить автоматические флаги с ручной разметкой")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--acoustic", type=Path, default=PROJECT / "models/voices.npz")
    parser.add_argument("--asr", type=Path, default=PROJECT / "models/vosk-model-small-ru-0.22")
    args = parser.parse_args()
    SetLogLevel(-1)
    asr = Model(str(args.asr))
    acoustic = AcousticModel(args.acoustic)
    words = {normalize(w) for w in LEXICON.read_text().split()}
    detector = RecordingDetector(asr, acoustic, words)
    tp = fp = fn = reviews = 0
    rows = json.loads(args.manifest.read_text())
    if not rows:
        raise ValueError("Добавьте тестовые файлы в разметку.")
    for row in rows:
        path = args.manifest.parent / row["file"]
        with wave.open(str(path), "rb") as reader:
            check_wav(reader)
            duration = reader.getnframes() / reader.getframerate()
            truth = sorted(row["intervals"])
            previous_end = 0
            for start, end in truth:
                if not previous_end <= start < end <= duration:
                    raise ValueError(f"{path}: проверьте границы и пересечения интервалов")
                previous_end = end
            parts = detector.analyze(reader.readframes(reader.getnframes()))
            events = [event for part in parts for event in part["events"]]
        flags = [(e["start"], e["end"]) for e in events if e["status"] == "flag"]
        hits = count_matches(flags, truth)
        reviews += len(events) - len(flags)
        tp += hits
        fp += len(flags) - hits
        fn += len(truth) - hits
    print(json.dumps({"files": len(rows), "TP": tp, "FP": fp, "FN": fn, "review": reviews,
                      "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                      "F1": ratio(2 * tp, 2 * tp + fp + fn)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
