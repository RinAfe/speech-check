"""Образцы начала слова для дополнительной проверки созвучных пар."""
import json
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from speechcheck.acoustic import check_wav, features
from speechcheck.echo import ONSET_SAMPLES, written_echo
from speechcheck.paths import PROJECT
from training.demo_train import speak

WORDS = {
    "obscene": "хуесос хуебанан хуедудка хуемуха хуемайка хуёбус хуяшка хуялка хуишка хуюшка",
    "neutral": "худой хуже художник хутор хурма хулахуп хулиган хоккей хворост "
               "кукушка фура уехал ёжик маяк выяснить мир луна лесник подруга кружево",
}


def onset_features(path):
    with wave.open(str(path), "rb") as reader:
        check_wav(reader)
        raw = reader.readframes(reader.getnframes())
    samples = np.frombuffer(raw, dtype="<i2")
    active = np.flatnonzero(np.abs(samples.astype(float)) > 150)
    if active.size:
        start = max(0, int(active[0]) - 80)
        window = samples[start:start + ONSET_SAMPLES]
        if len(window) == ONSET_SAMPLES:
            item = features(window.tobytes())
            if item is not None:
                return item
    raise ValueError(f"Недостаточно звука для образца начала слова: {path}")


def main():
    dataset = {"obscene": [], "neutral": []}
    rows = json.loads((PROJECT / "corpus/manifest.json").read_text())
    for row in rows:
        if row["split"] == "train" and (row["label"] == "neutral" or written_echo(row["word"])):
            dataset[row["label"]].append(onset_features(PROJECT / row["file"]))

    with TemporaryDirectory() as temp:
        path = Path(temp) / "word.wav"
        for label, words in WORDS.items():
            for word in words.split():
                for rate in (145, 200):
                    speak(word, rate, path)
                    dataset[label].append(onset_features(path))
    target = PROJECT / "models/echo-onsets.npz"
    with TemporaryDirectory(dir=target.parent) as temp:
        saved = Path(temp) / "onsets.npz"
        np.savez_compressed(saved, **dataset)
        saved.replace(target)


if __name__ == "__main__":
    main()
