#!/bin/sh
# Installs the offline narrator (Kokoro) and its model. Needs network access for package managers + GitHub.
set -e
pip install --break-system-packages -q kokoro-onnx soundfile >/dev/null 2>&1 || pip install --break-system-packages kokoro-onnx soundfile
mkdir -p /tmp/kokoro
for f in kokoro-v1.0.int8.onnx voices-v1.0.bin; do
  [ -s /tmp/kokoro/$f ] || curl -sSL -o /tmp/kokoro/$f https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f
done
python3 -c "import cv2, PIL, numpy, kokoro_onnx; print('setup ok')"
