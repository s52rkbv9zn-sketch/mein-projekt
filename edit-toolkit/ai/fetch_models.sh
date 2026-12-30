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

# Anime-Modelle nur auf Wunsch: sh fetch_models.sh anime  (ca. 6 GB; Ziel $ANIME_MODELS und $SD_ANIME)
if [ "$1" = anime ]; then
  A=${ANIME_MODELS:-$D}; mkdir -p "$A"; X=${SD_ANIME:-$D/sd}; mkdir -p "$X"
  [ -s "$A/v3_ghibli.onnx" ] || curl -sSL -o "$A/v3_ghibli.onnx" https://github.com/TachibanaYoshino/AnimeGANv3_Portrait_Inference/releases/download/1.0/AnimeGANv3_large_Ghibli_c1_e299.onnx
  [ -s "$D/RealESRGAN_x4plus_anime_6B.pth" ] || curl -sSL -o "$D/RealESRGAN_x4plus_anime_6B.pth" https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
  G=https://storage.googleapis.com/ailia-models
  for f in unet.onnx weights.pb text_encoder.onnx vae_encoder.onnx vae_decoder.onnx; do [ -s "$X/$f" ] || curl -sSL --retry 5 -o "$X/$f" "$G/anything_v3/$f"; done
  [ -s "$X/control_net_canny.onnx" ] || curl -sSL --retry 5 -o "$X/control_net_canny.onnx" "$G/control_net/control_net_canny.onnx"
  [ -s "$X/bpe.txt.gz" ] || curl -sSL -o "$X/bpe.txt.gz" https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz
fi
