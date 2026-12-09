"""Потоковая разметка речи. На выходе одна JSON-строка на фрагмент речи."""
import argparse
import json
import sys
import wave
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

from acoustic import AcousticModel, PROJECT, RATE, check_wav
from echo import normalize, spoken_echoes, written_echo

BYTES_PER_SECOND = 2 * RATE  # Один отсчёт PCM16 занимает два байта.
BLOCK = 4000  # Четверть секунды в отсчётах, а не в байтах.


def decide(text_hit, confidence, audio_label):
    if text_hit and audio_label == "obscene" and confidence >= 0.5:
        return "flag", "словарь и звук совпали"
    if text_hit:
        return "review", "словарное совпадение требует проверки"
    if audio_label == "obscene":
        return "review", "звук похож на обсценный образец, проверьте транскрипцию"
    return None, None


def confirm_single_word(word, evidence, pcm, model):
    """Дополнительная проверка точного словарного слова в однословном сегменте."""
    label = evidence["label"]
    if label == "neutral" or "nearest" not in evidence:
        return None
    target = normalize(word["word"])
    # Для образцов корпуса имя содержит слово и суффикс с темпом или хешем WAV.
    template_word = normalize(evidence["nearest"].rsplit("-", 1)[0])
    if (label == "obscene" and template_word == target and word["conf"] >= 0.35
            and evidence["distance_db"] <= 7 and evidence["distance_db"] < 0.75 * evidence["other_db"]):
        return "в транскрипции и близком акустическом образце одно и то же слово"

    if model is None or word["conf"] < 0.65:
        return None
    # Повторный проход со всем словарём Vosk. Тишина меняет условия на границах.
    recognizer = KaldiRecognizer(model, RATE)
    recognizer.SetWords(True)
    recognizer.AcceptWaveform(bytes(BYTES_PER_SECOND // 4) + pcm + bytes(BYTES_PER_SECOND // 4))
    again = json.loads(recognizer.FinalResult()).get("result", [])
    if len(again) == 1 and normalize(again[0]["word"]) == target:
        if again[0]["conf"] >= 0.85:
            return "точное словарное слово подтверждено повторным распознаванием"
    return None


def annotate(result, pcm, origin, lexicon, acoustic, model=None, keep_words=False):
    words = result.get("result", [])
    events = {}
    for index, word in enumerate(words):
        # Vosk даёт секунды от начала потока. Буфер начинается с байта origin.
        first = max(0, round(word["start"] * RATE) * 2 - origin)
        last = max(0, round(word["end"] * RATE) * 2 - origin)
        evidence = acoustic.compare(pcm[first:last])
        hit = normalize(word["word"]) in lexicon
        echo_form = not hit and written_echo(word["word"])
        status, reason = decide(hit or echo_form, word["conf"], evidence["label"])
        if status == "review" and not (hit or echo_form):
            # Слабое общее сходство с образцом часто встречается у обычных слов.
            if evidence["distance_db"] > 7 or evidence["distance_db"] >= 0.75 * evidence["other_db"]:
                status = None
        if status == "review" and hit and len(words) == 1:
            margin = round(0.12 * RATE) * 2
            clip = pcm[max(0, first - margin):last + margin]
            confirmation = confirm_single_word(word, evidence, clip, model)
            if confirmation:
                status, reason = "flag", confirmation
        if echo_form:
            reason = "обсценное начало слова в транскрипции"
            if status == "flag":
                reason += ", звук подтверждает обсценный класс"
        if status:
            events[index] = {"start": word["start"], "end": word["end"], "status": status,
                           "word": word["word"], "asr_conf": word["conf"], "text_hit": hit or echo_form,
                           "audio": evidence, "reason": reason}
            if echo_form:
                events[index]["pattern"] = "written_echo"
    occupied = {i for i, event in events.items() if event["text_hit"]}
    for first, last, event in spoken_echoes(words, pcm, origin):
        # Сохраняем более прямое текстовое свидетельство и избегаем двойных меток.
        covered = range(first, last + 1)
        if not occupied.isdisjoint(covered):
            continue
        for i in covered:
            events.pop(i, None)
        events[first] = event
        occupied.update(covered)
    segment = {"text": result.get("text", ""), "events": [events[i] for i in sorted(events)]}
    if keep_words:
        segment["words"] = words
    return segment


def analyze(chunks, model, lexicon, acoustic, keep_words=False):
    recognizer = KaldiRecognizer(model, RATE)
    recognizer.SetWords(True)  # Просим начало, конец и уверенность для каждого слова.
    pcm = bytearray()
    origin = 0
    for chunk in chunks:
        pcm.extend(chunk)
        if recognizer.AcceptWaveform(chunk):
            result = json.loads(recognizer.Result())
            if result.get("result"):
                yield annotate(result, pcm, origin, lexicon, acoustic, model, keep_words)
            # Оставляем запас около границы, остальное уже распознано.
            discard = max(0, len(pcm) - BYTES_PER_SECOND)
            del pcm[:discard]
            origin += discard
    result = json.loads(recognizer.FinalResult())  # Последняя фраза бывает без паузы.
    if result.get("result"):
        yield annotate(result, pcm, origin, lexicon, acoustic, model, keep_words)


def main():
    parser = argparse.ArgumentParser(description="Найти интервалы русской обсценной речи")
    parser.add_argument("source", help="WAV или - для сырого потока PCM16LE 16 кГц моно")
    parser.add_argument("--asr", type=Path, default=PROJECT / "models/vosk-model-small-ru-0.22")
    parser.add_argument("--acoustic", type=Path, default=PROJECT / "models/voices.npz")
    args = parser.parse_args()
    SetLogLevel(-1)
    lexicon = {normalize(w) for w in (PROJECT / "words.txt").read_text().split()}
    acoustic = AcousticModel(args.acoustic)
    model = Model(str(args.asr))

    def emit(chunks):
        for segment in analyze(chunks, model, lexicon, acoustic):
            print(json.dumps(segment, ensure_ascii=False), flush=True)

    if args.source == "-":
        emit(iter(lambda: sys.stdin.buffer.read(BLOCK * 2), b""))
    else:
        from recording import RecordingDetector
        detector = RecordingDetector(model, acoustic, lexicon)
        for segment in detector.read(args.source):
            print(json.dumps(segment, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
