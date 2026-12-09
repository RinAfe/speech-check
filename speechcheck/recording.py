"""Разбор законченной записи: точная расшифровка, смены голосов, события."""
import re
import wave
from difflib import SequenceMatcher

import numpy as np
import sherpa_onnx as sh

from speechcheck.acoustic import RATE, check_wav
from speechcheck.echo import normalize, written_echo
from speechcheck.paths import PROJECT
from speechcheck.streaming import BLOCK, analyze

WEIGHTS = PROJECT / "models/speech"
WORD = re.compile(r"[^\W_]+(?:[-‑][^\W_]+)*", re.UNICODE)
# Продуктивные основы с ограниченным набором приставок и окончаний.
DERIVED = re.compile(
    r"(?:(?:рас|с|от|на|за|вы|до|про|пере)?пизд[а-я]*|"
    r"бля(?:д(?:ь|ств|ск|ин|ун|ов|ю)[а-я]*|т(?:ь|ск)[а-я]*)|"
    r"(?:за|на|отъ?|подъ?|вы|у|про|пере|разъ|съ|объ|до|при|по)?еб"
    r"(?:а(?:л|т|н|ш|в|к)|ну|уч|ыва|и(?:сь|те|щ|т)|лив|лан|лом|лет|ок|к[аиу]|ень)[а-я]*|"
    r"(?:долбо|мозго|говно|дармо)еб[а-я]*|(?:за|про|вы)еб(?:ы|ов|ом)?|"
    r"(?:на|по|до|ни|о)?ху(?:й|йн|ев|ею|еет|ел|еть|яр|яч)[а-я]*)"
)


def lexical(word, lexicon):
    term = normalize(word)
    return term in lexicon or bool(DERIVED.fullmatch(term)) or written_echo(term)


def blocks(samples):
    """Предел GigaAM — 30 с. Две соседние части читают общий запас звука."""
    left = 0
    while left < len(samples):
        right = min(left + 24 * RATE, len(samples))
        if right < len(samples):
            area = samples[right - 3 * RATE:right].reshape(-1, 320)
            quiet = np.argmin(np.mean(area ** 2, axis=1))
            right = right - 3 * RATE + (int(quiet) * 320) + 160
        first = max(0, left - RATE)
        last = min(len(samples), right + RATE)
        yield samples[first:last], first / RATE, left / RATE, right / RATE
        left = right


def decode_words(recognizer, samples):
    words = []
    for block, origin, left, right in blocks(samples):
        if len(block) < 320 or np.max(np.abs(block)) < 0.001:
            continue
        stream = recognizer.create_stream()
        stream.accept_waveform(RATE, block)
        recognizer.decode_stream(stream)
        result = stream.result
        # Метки CTC относятся к токенам. Один токен может содержать несколько букв.
        letters = "".join(result.tokens)
        times = [origin + t for tok, t in zip(result.tokens, result.timestamps) for _ in tok]
        if len(times) != len(letters):
            raise ValueError("GigaAM вернула неполную разметку времени")
        for match in WORD.finditer(letters):
            begin = max(origin, times[match.start()] - 0.055)
            end = min(origin + len(block) / RATE, times[match.end() - 1] + 0.075)
            if left <= (begin + end) / 2 < right:
                words.append({"word": match.group(), "start": round(begin, 3), "end": round(end, 3)})
    return words


def refine_single(recognizer, words, samples, pcm, acoustic):
    """На короткой записи сверяем второй проход и образец конкретного слова."""
    if len(words) > 1 or len(samples) < 320 or len(samples) > 2 * RATE:
        return words
    evidence = acoustic.compare(pcm)
    if evidence["label"] != "obscene" or evidence["distance_db"] > 4:
        return words
    target = normalize(evidence["nearest"].rsplit("-", 1)[0])
    if words and normalize(words[0]["word"]) == target:
        return words
    pad = round(0.16 * RATE)
    retry = decode_words(recognizer, np.pad(samples, (pad, pad)))
    if len(retry) == 1 and normalize(retry[0]["word"]) == target:
        for field in ("start", "end"):
            retry[0][field] = max(0, round(retry[0][field] - pad / RATE, 3))
        return retry
    return words


def speaker_at(word, turns):
    # При перекрытии голосов один микрофон не всегда позволяет приписать слово.
    coverage = {}
    for start, end, speaker in turns:
        if start >= word["end"]:
            break
        overlap = min(word["end"], end) - max(word["start"], start)
        if overlap > 0:
            coverage[speaker] = coverage.get(speaker, 0) + overlap
    ranked = sorted(coverage, key=coverage.get, reverse=True)
    if ranked and (len(ranked) == 1 or coverage[ranked[1]] < 0.5 * coverage[ranked[0]]):
        return ranked[0]
    return None


def combine_particles(words, lexicon):
    combined = []
    for word in words:
        term = normalize(word["word"])
        if combined and term in {"хуй", "хуя", "хуе", "хуем"}:
            previous = combined[-1]
            particle = normalize(previous["word"])
            joined = particle + term
            if (particle in {"на", "ни", "по", "до"} and joined in lexicon
                    and word["start"] - previous["end"] <= 0.45):
                combined[-1] = dict(word, word=joined, start=previous["start"])
                continue
        combined.append(word)
    return combined


def align_times(words, reference):
    # GigaAM даёт времена появления букв. Совпадающие слова Vosk дают границы звука.
    def timing_key(word):
        term = normalize(word["word"])
        # На конце слова «дь» оглушается. Оба написания обозначают тот же звук.
        return "блять" if term == "блядь" else term

    primary = [timing_key(w) for w in words]
    other = [timing_key(w) for w in reference]
    anchors = {}
    for i, j, count in SequenceMatcher(None, primary, other, autojunk=False).get_matching_blocks():
        for k in range(count):
            if abs(words[i+k]["start"] - reference[j+k]["start"]) < 1.2:
                anchors[i+k] = reference[j+k]
    if not anchors:
        return
    indices = sorted(anchors)
    shifts = [anchors[i]["start"] - words[i]["start"] for i in indices]
    for i, word in enumerate(words):
        if i in anchors:
            word.update(start=anchors[i]["start"], end=anchors[i]["end"])
        else:
            shift = float(np.interp(i, indices, shifts))
            word.update(start=max(0, round(word["start"] + shift, 3)),
                        end=max(0, round(word["end"] + shift, 3)))


def reconcile_forge_phrase(words, reference):
    """Различаем «куй железо» и обсценное созвучие по двум расшифровкам."""
    for left, right in zip(reference, reference[1:]):
        if (normalize(left["word"]) != "куй" or normalize(right["word"]) != "железо"
                or min(left["conf"], right["conf"]) < 0.9):
            continue
        for first, second in zip(words, words[1:]):
            if (normalize(first["word"]) == "хуй" and normalize(second["word"]) in {"железо", "железа"}
                    and abs(first["start"] - left["start"]) < 0.55
                    and abs(second["start"] - right["start"]) < 0.55):
                first.update(word="Куй" if first["word"].istitle() else "куй")
                second.update(word=right["word"])


def reconcile_ball(words, reference):
    """Сверяем конкурирующие чтения одного звукового интервала."""
    result = []
    for word in words:
        term = normalize(word["word"])
        if term not in {"ебал", "ебала", "ебало", "ебали", "ебыл"}:
            result.append(word)
            continue
        nearby = [r for r in reference if intersects(word, r)]
        # При небольшом сдвиге границы в интервал может попасть соседнее слово.
        # Середина слова второй модели должна попасть в проверяемый интервал.
        core = next((r for r in nearby if word["start"] - 0.04 <= (r["start"] + r["end"]) / 2
                     <= word["end"] + 0.04 and normalize(r["word"]) in
                     {"ебал", "бал", "балл", "балу", "был"}), None)
        if core is not None:
            heard = normalize(core["word"])
            before = next((r for r in reversed(nearby) if r["end"] <= core["start"] + 0.005
                           and core["start"] - r["end"] < 0.12), None)
            split_reading = before and normalize(before["word"]) == "и" and heard in {"бал", "балл"}
            if split_reading and not (result and normalize(result[-1]["word"]) == "и"):
                result.extend([dict(before), dict(core)])
                continue
            if heard == "ебал" and term == "ебыл" and core["conf"] >= 0.85:
                word = dict(core, reason="созвучное чтение уточнено по Vosk")
            elif term == "ебал" and heard != "ебал":
                alternate = heard
                if before and normalize(before["word"]) in {"не", "и"}:
                    alternate = before["word"] + " " + heard
                word = dict(word, alternative=alternate)
        result.append(word)
    return result


def text_events(words, lexicon):
    events = []
    for word in words:
        if lexical(word["word"], lexicon):
            conflict = "alternative" in word
            reason = "распознаватели по-разному услышали слово" if conflict else "обсценное слово в расшифровке GigaAM"
            events.append(dict(word, word=normalize(word["word"]), status="review" if conflict else "flag",
                               text_hit=True, reason=word.get("reason", reason)))
    return events


def intersects(a, b):
    return min(a["end"], b["end"]) > max(a["start"], b["start"])


class RecordingDetector:
    def __init__(self, vosk_model, acoustic, lexicon):
        self.vosk = vosk_model
        self.acoustic = acoustic
        self.lexicon = lexicon
        for filename in ("gigaam.onnx", "tokens.txt", "sherpa-onnx-reverb-diarization-v1/model.onnx", "titanet.onnx"):
            if not (WEIGHTS / filename).is_file():
                raise FileNotFoundError(f"Нет {filename}. Выполните sh scripts/get_models.sh")
        self.asr = sh.OfflineRecognizer.from_nemo_ctc(
            model=str(WEIGHTS / "gigaam.onnx"), tokens=str(WEIGHTS / "tokens.txt"),
            feature_dim=64, num_threads=3)
        segmentation = sh.OfflineSpeakerSegmentationModelConfig(
            pyannote=sh.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(WEIGHTS / "sherpa-onnx-reverb-diarization-v1/model.onnx")), num_threads=2)
        config = sh.OfflineSpeakerDiarizationConfig(
            segmentation=segmentation,
            embedding=sh.SpeakerEmbeddingExtractorConfig(model=str(WEIGHTS / "titanet.onnx"), num_threads=2),
            clustering=sh.FastClusteringConfig(threshold=0.5))
        self.diarizer = sh.OfflineSpeakerDiarization(config)

    def analyze(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        words = decode_words(self.asr, samples)
        words = refine_single(self.asr, words, samples, pcm, self.acoustic)
        old = list(analyze((pcm[i:i + 2*BLOCK] for i in range(0, len(pcm), 2*BLOCK)),
                           self.vosk, self.lexicon, self.acoustic, keep_words=True))
        reference = combine_particles([w for part in old for w in part["words"]], self.lexicon)
        words = combine_particles(words, self.lexicon)
        reconcile_forge_phrase(words, reference)
        align_times(words, reference)
        words = reconcile_ball(words, reference)
        duration = len(samples) / RATE
        for word in words:
            word["end"] = min(duration, word["end"])
            word["start"] = min(word["start"], word["end"])
        # Номера действуют в пределах одной записи, в порядке появления голосов.
        turns = []
        ids = {}
        if len(samples) >= 2 * RATE and words:
            for t in self.diarizer.process(samples).sort_by_start_time():
                speaker = ids.setdefault(t.speaker, len(ids) + 1)
                turns.append((t.start, t.end, speaker))
            if not turns and not reference:
                # Ни сегментация речи, ни второй распознаватель не нашли речь.
                return []
        segments = []
        for word in words:
            speaker = speaker_at(word, turns)
            if (not segments or segments[-1]["speaker"] != speaker
                    or word["start"] - segments[-1]["end"] > 1.2):
                segments.append({"speaker": speaker, "start": word["start"], "words": []})
            segments[-1]["words"].append(word)
            segments[-1]["end"] = word["end"]
        for segment in segments:
            segment["text"] = " ".join(w["word"] for w in segment["words"])
            segment["events"] = text_events(segment["words"], self.lexicon)

        for part in old:
            for event in part["events"]:
                # Одного сходства с образцом мата на обычном слове недостаточно.
                pattern = event.get("pattern")
                if not event["text_hit"] and pattern not in {"spoken_echo", "spoken_prefix"}:
                    continue
                target = max(segments, key=lambda s: min(s["end"], event["end"]) -
                             max(s["start"], event["start"]), default=None)
                if target is None or not intersects(target, event):
                    if event["text_hit"] and event["status"] == "flag":
                        segments.append({"speaker": speaker_at(event, turns), "start": event["start"],
                                         "end": event["end"], "text": event["word"], "words": [], "events": [event]})
                    continue
                if any(intersects(e, event) for e in target["events"]):
                    continue
                heard = [normalize(w["word"]) for w in target["words"] if intersects(w, event)]
                if pattern == "spoken_prefix" and normalize(event["word"]) in heard:
                    continue
                audio = event["audio"]
                same_word = normalize(audio.get("nearest", "").rsplit("-", 1)[0]) == normalize(event["word"])
                confirmed = event["status"] == "flag" and same_word and audio.get("label") == "obscene"
                mark = dict(event, status="flag" if confirmed else "review")
                if normalize(event["word"]) == "ебал" and any(w in {"бал", "балл", "балу", "был"} for w in heard):
                    mark.update(status="review", alternative=" ".join(heard),
                                reason="распознаватели по-разному услышали слово")
                target["events"].append(mark)
        for segment in segments:
            del segment["words"]
            for event in segment["events"]:
                event["speaker"] = segment["speaker"]
            segment["events"].sort(key=lambda e: e["start"])
        return sorted(segments, key=lambda s: s["start"])

    def read(self, path):
        with wave.open(str(path), "rb") as reader:
            check_wav(reader)
            return self.analyze(reader.readframes(reader.getnframes()))
