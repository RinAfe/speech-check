"""Восстановить WAV из перечня открытых аудиозаписей Wikimedia Commons."""
import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from speechcheck.acoustic import check_wav
from speechcheck.paths import PROJECT


def pcm_hash(path):
    with wave.open(str(path), "rb") as reader:
        check_wav(reader)
        return hashlib.sha256(reader.readframes(reader.getnframes())).hexdigest()


def restore(row, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        raw = Path(temp) / ("source" + Path(row["title"]).suffix)
        decoded = Path(temp) / "decoded.wav"
        ready = Path(temp) / "ready.wav"
        # curl повторяет временные сбои и учитывает заголовок Retry-After.
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--max-time", "60",
                        "-A", "RuVoiceCorpus/1.0 (educational audio corpus)",
                        "-o", str(raw), row["url"]], check=True)
        if hashlib.sha1(raw.read_bytes()).hexdigest() != row["source_sha1"]:
            raise ValueError(f"Исходная запись изменилась: {row['title']}")
        subprocess.run(["sndfile-convert", "-pcm16", raw, decoded], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                        decoded, ready], check=True)
        if pcm_hash(ready) != row["pcm_sha256"]:
            raise ValueError(f"Проверьте версию конвертера: {row['title']}")
        ready.replace(destination)


if __name__ == "__main__":
    rows = json.loads((PROJECT / "corpus/manifest.json").read_text())
    for row in rows:
        destination = PROJECT / row["file"]
        if destination.exists() and pcm_hash(destination) == row["pcm_sha256"]:
            continue
        restore(row, destination)
        time.sleep(1)
    print(f"Готово. Проверены WAV: {len(rows)}.")
