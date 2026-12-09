#!/bin/sh
# Локальные модели для анализа записи. Загрузка нужна один раз.
set -eu
cd "$(dirname "$0")/.."
dest=models/speech
mkdir -p "$dest"
work=$(mktemp -d "$dest/.download-XXXXXX")
trap 'rm -rf "$work"' EXIT
base=https://huggingface.co/ai-babai/gigaam-v4-onnx/resolve/d39e2a200f596315acef7003d246b65a73e9a327/ctc-e2e
release=https://github.com/k2-fsa/sherpa-onnx/releases/download
seg=sherpa-onnx-reverb-diarization-v1
curl -fLsS --retry 2 "$base/model.int8.onnx" -o "$work/gigaam.onnx"
curl -fLsS --retry 2 "$base/tokens.txt" -o "$work/tokens.txt"
curl -fLsS --retry 2 "$release/speaker-segmentation-models/$seg.tar.bz2" -o "$work/segments.tar.bz2"
tar -xjf "$work/segments.tar.bz2" -C "$work" "$seg/model.onnx" "$seg/LICENSE"
curl -fLsS --retry 2 "$release/speaker-recongition-models/nemo_en_titanet_small.onnx" -o "$work/titanet.onnx"
(cd "$work" && shasum -a 256 -c <<'HASH'
0f61ec8ca69517cb68e24531c5000053b80ab84cf7071cc294571edfae493462  gigaam.onnx
c6a37fab667d53c37e66835c90083808daa116c3993c5e93ce518b5a3896de6e  tokens.txt
8249e2e323f8fb0566a387d94b40a73d0b75d54ee60d02dcd729a56a5ba8ecea  sherpa-onnx-reverb-diarization-v1/model.onnx
ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e  titanet.onnx
HASH
)
mkdir -p "$dest/$seg"
mv "$work/$seg/model.onnx" "$work/$seg/LICENSE" "$dest/$seg/"
mv "$work/gigaam.onnx" "$work/titanet.onnx" "$work/tokens.txt" "$dest/"
