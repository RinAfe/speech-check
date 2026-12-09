"""Обсценные эхо-слова и поиск их начала при ошибке транскрипции."""
import re
from functools import lru_cache

import numpy as np

from speechcheck.acoustic import RATE, features
from speechcheck.paths import PROJECT

ONSET_SAMPLES = round(0.22 * RATE)


def normalize(word):
    return word.casefold().replace("ё", "е").replace("\u0301", "")


def written_echo(word):
    # Проверяем начало русского слова, в том числе второй компонент через дефис.
    for part in re.split("[-‑–—]", normalize(word)):
        if re.fullmatch(r"ху[еяию][а-я]{2,}", part):
            return True
    return False


def rhyme_stem(word):
    # Две частые разницы письма и звука: лесТница и выясниТЬСя.
    word = normalize(word).replace("стн", "сн").replace("ться", "ца").replace("тся", "ца")
    # Распознаватель может присоединить начальное «х» следующего слова к предыдущему.
    word = word.replace("жк", "шк").replace("чк", "шк")  # ASR может спутать ш и ч перед к.
    return re.sub(r"[аеиоуыэюя]+х?$", "", word)


def rhymes(base, ending):
    first, second = rhyme_stem(base), rhyme_stem(ending)
    return len(first) >= 3 and second.endswith(first[-3:])


@lru_cache(maxsize=1)
def onset_templates():
    with np.load(PROJECT / "models/echo-onsets.npz", allow_pickle=False) as data:
        return data["obscene"], data["neutral"]


def find_onset(pcm, origin, boundary):
    """Ищем начало «хуе/хуя…» около неточной границы слов Vosk."""
    obscene, neutral = onset_templates()
    best = None
    for shift_ms in range(-150, 61, 10):
        start = max(origin // 2, round(RATE * (boundary + shift_ms / 1000)))
        offset = 2 * start - origin
        window = pcm[offset:offset + 2 * ONSET_SAMPLES]
        if len(window) != 2 * ONSET_SAMPLES:
            continue
        item = features(window)
        if item is None:
            continue
        pos = np.sqrt(np.mean((obscene - item) ** 2, axis=(1, 2))).min()
        neg = np.sqrt(np.mean((neutral - item) ** 2, axis=(1, 2))).min()
        if pos <= 8.3 and pos < 0.88 * neg and (best is None or pos < best[0]):
            best = (float(pos), start / RATE, float(neg))
    return best


def rhyme_end(words, i):
    if i == 0 or words[i]["start"] - words[i - 1]["end"] > 0.45:
        return None
    joined = ""
    for j in range(i, min(i + 3, len(words))):
        if j > i and words[j]["start"] - words[j - 1]["end"] > 0.15:
            break
        if words[j]["end"] - words[i]["start"] > 1.4:
            break
        joined += words[j]["word"]
        if rhymes(words[i - 1]["word"], joined):
            return j
    return None


def spoken_echoes(words, pcm, origin):
    for i, word in enumerate(words):
        match = find_onset(pcm, origin, word["start"])
        if match is None:
            continue
        distance, start, other = match
        last = rhyme_end(words, i)
        if last is None:
            # Без парного слова нужны более сильное сходство и место для окончания.
            if distance > 5.0 or distance >= 0.72 * other or word["end"] - start < 0.30:
                continue
            last = i
            pattern = "spoken_prefix"
            reason = "звук начала похож на обсценный образец"
        else:
            pattern = "spoken_echo"
            reason = "созвучное окончание и звук обсценного начала"
        if words[last]["end"] - start < ONSET_SAMPLES / RATE:
            continue
        event = {"start": round(start, 3), "end": words[last]["end"], "status": "review",
                 "word": " ".join(w["word"] for w in words[i:last + 1]),
                 "text_hit": False, "pattern": pattern, "reason": reason,
                 "audio": {"onset_db": round(distance, 2), "neutral_onset_db": round(other, 2)}}
        if pattern == "spoken_echo":
            event["base_word"] = words[i - 1]["word"]
        yield i, last, event
