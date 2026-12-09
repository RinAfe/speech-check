"""Командная строка для WAV и потока PCM16."""
import argparse
import json
import sys
from pathlib import Path

from vosk import Model, SetLogLevel

from speechcheck.acoustic import AcousticModel
from speechcheck.echo import normalize
from speechcheck.paths import LEXICON, PROJECT
from speechcheck.streaming import BLOCK, analyze


def main():
    parser = argparse.ArgumentParser(description="Найти интервалы русской обсценной речи")
    parser.add_argument("source", help="WAV или - для сырого потока PCM16LE 16 кГц моно")
    parser.add_argument("--asr", type=Path, default=PROJECT / "models/vosk-model-small-ru-0.22")
    parser.add_argument("--acoustic", type=Path, default=PROJECT / "models/voices.npz")
    args = parser.parse_args()
    SetLogLevel(-1)
    lexicon = {normalize(w) for w in LEXICON.read_text().split()}
    acoustic = AcousticModel(args.acoustic)
    model = Model(str(args.asr))

    def emit(chunks):
        for segment in analyze(chunks, model, lexicon, acoustic):
            print(json.dumps(segment, ensure_ascii=False), flush=True)

    if args.source == "-":
        emit(iter(lambda: sys.stdin.buffer.read(BLOCK * 2), b""))
    else:
        from speechcheck.recording import RecordingDetector
        detector = RecordingDetector(model, acoustic, lexicon)
        for segment in detector.read(args.source):
            print(json.dumps(segment, ensure_ascii=False), flush=True)
