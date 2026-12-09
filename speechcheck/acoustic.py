"""Акустическая часть. Признаки и классификация отдельного слова."""

import numpy as np

RATE = 16000
FRAME = 400  # При 16 кГц окно из 400 отсчётов занимает 25 мс.
HOP = 160  # Сдвиг окна на 10 мс.
BANDS = 24
STEPS = 22  # Представляем короткие и длинные слова одинаковым числом кадров.


def check_wav(reader):
    if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (RATE, 1, 2):
        raise ValueError("Нужен WAV PCM 16 бит, моно, 16000 Гц. Команда конвертации есть в README.")


def mel_filters():
    # Шкала mel даёт более узкие частотные полосы в низкой части спектра.
    max_mel = 2595 * np.log10(1 + (RATE / 2) / 700)
    mel = np.linspace(0, max_mel, BANDS + 2)
    edges = 700 * (10 ** (mel / 2595) - 1)  # Границы треугольников в герцах.
    hz = np.fft.rfftfreq(512, d=1 / RATE)
    filters = []
    for left, center, right in zip(edges, edges[1:], edges[2:]):
        rising = (hz - left) / (center - left)
        falling = (right - hz) / (right - center)
        filters.append(np.maximum(0, np.minimum(rising, falling)))
    return np.array(filters)


FILTERS = mel_filters()


def features(pcm):
    """Байты одного слова → матрица время × частота. None для тишины."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(float) / 32768
    if len(samples) < FRAME:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    voiced = np.flatnonzero(rms > max(0.001, 0.035 * rms.max()))
    if voiced.size < 3:
        return None
    # Убираем тишину только по краям, сохраняем паузы и тихие согласные внутри.
    windows = windows[max(0, voiced[0] - 2):voiced[-1] + 3]
    spectrum = np.fft.rfft(windows * np.hanning(FRAME), n=512)
    power = np.abs(spectrum) ** 2 @ FILTERS.T
    db = 10 * np.log10(np.maximum(power, 1e-10))
    db = np.maximum(db - db.max(), -65)  # Громкость отсчитываем от пика слова.
    old_time = np.arange(len(db))
    new_time = np.linspace(0, len(db) - 1, STEPS)
    return np.stack([np.interp(new_time, old_time, band) for band in db.T], axis=1)


def aligned_distances(templates, item):
    """DTW растягивает участки слова во времени с сохранением порядка звуков."""
    count, frames, _ = templates.shape
    # Для каждого образца храним цену лучшего пути до каждой пары кадров.
    cost = np.full((count, frames + 1, frames + 1), np.inf)
    cost[:, 0, 0] = 0
    for i in range(1, frames + 1):
        # Одна строка содержит расхождение текущего кадра со всеми кадрами записи.
        difference = templates[:, i - 1, None, :] - item
        row = np.sqrt(np.mean(difference ** 2, axis=-1))
        for j in range(1, frames + 1):
            delta = row[:, j - 1]
            repeat = np.minimum(cost[:, i - 1, j], cost[:, i, j - 1]) + delta
            diagonal = cost[:, i - 1, j - 1] + 2 * delta
            cost[:, i, j] = np.minimum(repeat, diagonal)
    # Каждый путь от начала до конца имеет суммарный вес 2 * frames.
    return cost[:, frames, frames] / (2 * frames)


class AcousticModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.templates = data["templates"]
            self.labels = data["labels"]
            self.names = data["names"]

    def compare(self, pcm):
        item = features(pcm)
        if item is None:
            return {"label": "unknown"}
        distances = aligned_distances(self.templates, item)
        best = int(np.argmin(distances))
        label = self.labels[best]
        distance = float(distances[best])
        other = float(distances[self.labels != label].min())
        # Два условия: абсолютное сходство и отрыв от другого класса.
        # Стартовые пороги для прототипа. Их подбирают на валидационных дикторах.
        close = distance <= 10.0 and distance < 0.90 * other
        return {"label": str(label) if close else "unknown", "nearest": str(self.names[best]),
                "distance_db": round(distance, 2), "other_db": round(other, 2)}
