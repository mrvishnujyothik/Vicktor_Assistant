#!/bin/sh
# Downloads Doom's neural voice (Piper en_GB-alan-medium, ~63 MB) from rhasspy/piper-voices on Hugging Face.
set -e
D="$(cd "$(dirname "$0")/.." && pwd)/data/models/piper"; mkdir -p "$D"
B=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium
for f in en_GB-alan-medium.onnx en_GB-alan-medium.onnx.json; do curl -fL -o "$D/$f" "$B/$f"; done
echo "Installed to $D"
