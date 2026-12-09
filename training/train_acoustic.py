"""Обучение классификатора на размеченных WAV."""
import argparse
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from speechcheck.acoustic import AcousticModel, check_wav, features

CLASSES = ("obscene", "neutral")


def train(folder, destination, base=None):
    templates, labels, names = [], [], []
    if base is not None:
        previous = AcousticModel(base)
        templates.extend(previous.templates)
        labels.extend(previous.labels)
        names.extend(previous.names)
    for label in CLASSES:
        paths = sorted((folder / label).glob("*.wav"))
        if not paths:
            raise ValueError(f"Добавьте записи отдельных слов в {folder / label}")
        for path in paths:
            with wave.open(str(path), "rb") as reader:
                check_wav(reader)
                item = features(reader.readframes(reader.getnframes()))
            if item is None:
                raise ValueError(f"Слишком тихая или короткая запись: {path}")
            templates.append(item)
            labels.append(label)
            names.append(path.stem)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        saved = Path(temp) / "model.npz"
        np.savez_compressed(saved, templates=templates, labels=labels, names=names)
        saved.replace(destination)  # Предыдущая модель заменяется после полной записи новой.
    print(f"Сохранено образцов: {len(labels)}. Модель: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучить классификатор ближайшего образца")
    parser.add_argument("folder", type=Path, help="Содержит obscene/ и neutral/")
    parser.add_argument("output", type=Path, help="Куда записать модель .npz")
    parser.add_argument("--base", type=Path, help="Дополнительно сохранить образцы исходной модели")
    args = parser.parse_args()
    train(args.folder, args.output, args.base)
