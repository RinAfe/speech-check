"""Полный прогон через движок приложения. Запуск: .venv/bin/python -m tests.qa_recording"""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from vosk import Model, SetLogLevel
import numpy as np

from speechcheck.acoustic import AcousticModel, RATE
from speechcheck.echo import normalize
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.recording import RecordingDetector, WORD, align_times, lexical
from training.demo_train import speak


def read_pcm(path):
    with wave.open(str(path), "rb") as reader:
        return reader.readframes(reader.getnframes())


def edits(reference, hypothesis):
    """Расстояние Левенштейна на последовательностях слов для подсчёта WER."""
    row = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        next_row = [i]
        for j, guess in enumerate(hypothesis, 1):
            next_row.append(min(next_row[-1]+1, row[j]+1, row[j-1]+(word != guess)))
        row = next_row
    return row[-1]


def score(detector, group, text, expected, pcm):
    # Ровно одна эталонная метка на каждое ожидаемое обсценное слово.
    parts = detector.analyze(pcm)
    events = [e for p in parts for e in p["events"]]
    flags = [normalize(e["word"]) for e in events if e["status"] == "flag"]
    truth = [normalize(w) for w in expected]
    hits = sum((Counter(flags) & Counter(truth)).values())
    reference = WORD.findall(normalize(text))
    transcript = " ".join(p["text"] for p in parts)
    return {"group": group, "expected_text": text, "transcript": transcript, "expected_flags": truth,
            "flags": flags, "reviews": [e["word"] for e in events if e["status"] == "review"],
            "TP": hits, "FP": len(flags)-hits, "FN": len(truth)-hits, "words": len(reference),
            "edit_errors": edits(reference, WORD.findall(normalize(transcript)))}


def dialogs(detector, rows):
    names = ["1640max", "Alexander Mikhalenko", "Jordónus"]
    files = [[(r, read_pcm(PROJECT / r["file"])) for r in rows if r["speaker"] == name] for name in names]
    tests = []
    for order in ([0, 0], [0, 1, 0], [0, 1, 2, 0]):
        pcm = bytearray()
        labels = []
        targets = []
        for i, who in enumerate(order):
            clips = files[who]
            # Минимум несколько секунд на реплику. При повторном ходе меняем порядок слов.
            ordered = clips[i:] + clips[:i]
            if sum(len(audio) for _, audio in ordered) < 4 * RATE * 2:
                ordered *= 3
            start = len(pcm) / (RATE * 2)
            for entry, audio in ordered:
                onset = len(pcm) / (RATE * 2)
                pcm.extend(audio)
                if entry["label"] == "obscene":
                    targets.append((onset, len(pcm)/(RATE*2), i))
            labels.append((start, len(pcm)/(RATE*2)))
            pcm.extend(bytes(RATE))  # половина секунды между репликами
        parts = detector.analyze(bytes(pcm))
        guesses = []
        for start, end in labels:
            weights = Counter()
            for p in parts:
                weight = max(0, min(p["end"], end)-max(p["start"], start))
                if weight and p["speaker"] is not None:
                    weights[p["speaker"]] += weight
            guesses.append(weights.most_common(1)[0][0] if weights else None)
        known = sorted({p["speaker"] for p in parts if p["speaker"] is not None})
        stable = all((order[i] == order[j]) == (guesses[i] == guesses[j])
                     for i in range(len(order)) for j in range(len(order)))
        # У каждого исходного файла одно слово. Проверяем попадание центра
        # флага в его файл и отдельно — атрибуцию к голосу реплики.
        events = [e for p in parts for e in p["events"] if e["status"] == "flag"]
        located = attributed = 0
        for start, end, turn in targets:
            hits = [e for e in events if start <= (e["start"]+e["end"])/2 < end]
            located += bool(hits)
            attributed += any(e["speaker"] is not None and e["speaker"] == guesses[turn] for e in hits)
        tests.append({"expected_turns": order, "majority_voice_per_turn": guesses, "detected_ids": known,
                      "obscene_clip_intervals": len(targets), "flag_in_interval": located,
                      "flag_in_interval_with_turn_voice": attributed, "total_flags": len(events),
                      "pass": None not in guesses and stable and len(known) == len(set(order))})
    return tests


def simultaneous(detector, rows):
    """Два полных наложенных голоса с одинаковой средней мощностью."""
    tracks = []
    expected = []
    for who in ("1640max", "Alexander Mikhalenko"):
        clips = [r for r in rows if r["speaker"] == who]
        pcm = b"".join(read_pcm(PROJECT / r["file"]) for r in clips)
        signal = np.frombuffer(pcm, dtype="<i2").astype(float)
        tracks.append(signal / np.sqrt(np.mean(signal**2)))
        expected.extend(r["word"] for r in clips if r["label"] == "obscene")
    mixed = np.zeros(max(map(len, tracks)))
    for track in tracks:
        mixed[:len(track)] += track
    pcm = (mixed / np.max(np.abs(mixed)) * 30000).astype("<i2").tobytes()
    parts = detector.analyze(pcm)
    return {"expected_speakers": 2, "overlap_seconds": min(map(len, tracks))/RATE,
            "detected_ids": sorted({p["speaker"] for p in parts if p["speaker"] is not None}),
            "expected_flags": expected, "segments": parts}


def run():
    # Два произнесения одного слова: каждой метке нужны границы своей реплики.
    primary = [{"word": "блять", "start": t, "end": t + 0.18} for t in (1.0, 5.0)]
    reference = [{"word": "блядь", "start": t, "end": t + 0.55} for t in (1.3, 5.4)]
    align_times(primary, reference)
    assert [(w["start"], w["end"]) for w in primary] == [(w["start"], w["end"]) for w in reference]
    SetLogLevel(-1)
    lexicon = LEXICON.read_text().split()
    detector = RecordingDetector(Model(str(PROJECT / "models/vosk-model-small-ru-0.22")),
                                 AcousticModel(PROJECT / "models/voices.npz"), {normalize(w) for w in lexicon})
    cases = []
    rule_cases = {
        True: ["долбоёбом", "уёбище", "отъебись", "проёб", "ебланами", "хуеружка", "хуестница"],
        False: ["это", "подстрахуй", "гребля", "рубля", "употреблять", "жёванный", "учебка"],
    }
    rule_failures = [w for expected, terms in rule_cases.items() for w in terms
                     if bool(lexical(w, detector.lexicon)) != expected]
    rows = json.loads((PROJECT / "corpus/manifest.json").read_text())
    for r in rows:
        expected = [r["word"]] if r["label"] == "obscene" else []
        cases.append(score(detector, "human_"+r["split"], r["word"], expected, read_pcm(PROJECT / r["file"])))
    with TemporaryDirectory() as temp:
        path = Path(temp) / "phrase.wav"
        for word in lexicon:
            speak(word, 175, path)
            cases.append(score(detector, "dictionary_tts", word, [word], read_pcm(path)))
        neutral = ["это", "вот это да", "зачем это мне", "в рамках задачи", "жёванный крот",
                   "жёны крота", "кружка подружка", "подстрахуй меня", "корабля", "рубля",
                   "бляха", "песец", "потреблять", "художник", "пирушка", "копать",
                   "куй", "куй железо", "худой", "хулиган"]
        mixed = [("это нахуя", ["нахуя"]), ("да на хуя мне это", ["нахуя"]),
                 ("хуй потом пиздец потом блядь", ["хуй","пиздец","блядь"]),
                 ("это ёбаный в рот", ["ёбаный"]), ("это заебало", ["заебало"]),
                 ("хуй железо", ["хуй"])]
        for text, expected in [(s, []) for s in neutral] + mixed:
            for rate in (150, 195):
                speak(text, rate, path)
                cases.append(score(detector, "phrases_tts", text, expected, read_pcm(path)))
        for text, expected in [("я и балл принцесс", []), ("я ебал принцесс", ["ебал"])]:
            for rate in (150, 175, 195):
                speak(text, rate, path)
                case = score(detector, "ball_tts", text, expected, read_pcm(path))
                cases.append(dict(case, rate=rate))
        speak("я и балл принцесс", 175, path)
        first = read_pcm(path)
        speak("потом пиздец", 175, path)
        joined = first + bytes(RATE * 4) + read_pcm(path)
        cases.append(score(detector, "ball_and_swear", "я и балл принцесс потом пиздец", ["пиздец"], joined))
        rng = np.random.default_rng(42)
        for text, expected in [("это обычный разговор", []), ("да нахуя мне это", ["нахуя"])]:
            speak(text, 175, path)
            clean = np.frombuffer(read_pcm(path), dtype="<i2").astype(float)
            for db in (15, 5):
                noise = rng.normal(0, np.sqrt(np.mean(clean**2)) * 10**(-db/20), clean.shape)
                pcm = np.clip(clean+noise,-32768,32767).astype("<i2").tobytes()
                cases.append(score(detector, f"noise_{db}dB", text, expected, pcm))
        for name, pcm in [("silence", bytes(3*RATE*2)), ("empty", b""),
                          ("noise_only", rng.normal(0, 350, 3*RATE).astype("<i2").tobytes())]:
            cases.append(score(detector, name, "", [], pcm))
        for phrase, expected in [("это жёванный крот", []), ("это хуй", ["хуй"])]:
            speak(phrase, 175, path)
            data = np.frombuffer(read_pcm(path), dtype="<i2")
            for gain in (0.1, 3.0):
                pcm = np.clip(data*gain, -32768, 32767).astype("<i2").tobytes()
                cases.append(score(detector, f"gain_{gain}", phrase, expected, pcm))
        speak("это обычный разговор", 175, path)
        unit = read_pcm(path) + bytes(RATE)
        n = 1 + (32 * RATE * 2 // len(unit))
        cases.append(score(detector, "long_recording", " ".join(["это обычный разговор"]*n), [], unit*n))
        for name, text, flags in [("echo-ladder", "лестница хуестница", ["хуестница"]),
                                  ("echo-mug", "кружка хуеружка", ["хуеружка"])]:
            cases.append(score(detector, "echo", text, flags, read_pcm(PROJECT/f"demo/{name}.wav")))
    summary = {}
    for group in dict.fromkeys(r["group"] for r in cases):
        subset = [r for r in cases if r["group"] == group]
        stats = {k:sum(r[k] for r in subset) for k in ("TP","FP","FN","edit_errors","words")}
        stats.update(clips=len(subset), reviews=sum(len(r["reviews"]) for r in subset))
        summary[group] = stats
    conversations = dialogs(detector, rows)
    failures = rule_failures.copy()
    for row in cases:
        if row["group"] == "ball_tts":
            if row["flags"] != row["expected_flags"] or (row["rate"] < 195 and (row["edit_errors"] or row["reviews"])):
                failures.append(f"{row['expected_text']} / {row['rate']}")
        if row["group"] == "ball_and_swear" and (row["FP"] or row["FN"] or row["reviews"]):
            failures.append(row["expected_text"])
        if row["expected_text"] in ("это", "жёванный крот", "хуй") and row["group"] != "human_train":
            if row["FP"] or row["FN"] or row["reviews"] or row["edit_errors"]:
                failures.append(row["group"] + " / " + row["expected_text"])
        if row["group"] in {"empty", "silence", "noise_only"} and (row["transcript"] or row["reviews"] or row["flags"]):
            failures.append(row["group"])
    if not all(d["pass"] for d in conversations):
        failures.append("смена дикторов")
    report = {"summary": summary, "dialogs": conversations, "overlap": simultaneous(detector, rows),
              "word_rule_examples": rule_cases, "failed_word_rules": rule_failures,
              "failed_regressions": failures, "cases": cases}
    (PROJECT / "corpus/app-qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"summary":summary,"dialogs":report["dialogs"]}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit("Не прошли проверки: " + ", ".join(failures))


if __name__ == "__main__":
    run()
