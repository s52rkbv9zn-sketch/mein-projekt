#!/bin/sh
# KI-Gewichte (nur Daten, keine Programme) einmalig laden. Ziel: $AI_MODELS (Standard /tmp/ai_models)
# Real-ESRGAN (Hochrechnen/Säubern) und RIFE v4.6 (Zwischenbilder); die ONNX-Netze baut der Python-Code daraus selbst.
D=${AI_MODELS:-/tmp/ai_models}
mkdir -p "$D"
cd "$D" || exit 1
for f in realesr-general-x4v3.pth realesr-general-wdn-x4v3.pth; do
  [ -s "$f" ] || curl -sL -o "$f" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/$f"
done
[ -s flownet_v4.6.pkl ] || curl -sL -o flownet_v4.6.pkl "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.6.pkl"
pip install -q onnx onnxruntime 2>/dev/null
ls -la "$D"
