"""Stimme und Musik trennen (KI, MDX-Net „Kim Vocal 2“ aus dem UVR-Modellarchiv, nur onnxruntime).
python3 separate.py IN.(mp4|wav) MODEL.onnx OUT_DIR   → OUT_DIR/stimme.wav, OUT_DIR/musik.wav (44,1 kHz Stereo)"""
import os
import subprocess
import sys
import wave

import numpy as np

SR = 44100
N_FFT, HOP, DIM_F, DIM_T = 7680, 1024, 3072, 256
COMP = 1.009                      # Ausgleichsfaktor dieses Modells (UVR-Tabelle)


def load(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 's16le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, 2).T.astype(np.float32) / 32768


def save(path, x):
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x.T, -1, 1) * 32767).astype(np.int16).tobytes())


WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)   # periodisches Hann


def stft(x):
    """x: (n,) mit Länge HOP*(DIM_T-1) → (bins, DIM_T) komplex, wie torch.stft(center=True, reflect)"""
    p = np.pad(x, N_FFT // 2, mode='reflect')
    idx = np.arange(DIM_T)[:, None] * HOP + np.arange(N_FFT)[None]
    return np.fft.rfft(p[idx] * WIN, axis=1).T


def istft(S, length):
    fr = np.fft.irfft(S.T, n=N_FFT, axis=1) * WIN
    n = N_FFT + HOP * (S.shape[1] - 1)
    out = np.zeros(n, np.float64)
    wsum = np.zeros(n, np.float64)
    for k in range(S.shape[1]):
        out[k * HOP:k * HOP + N_FFT] += fr[k]
        wsum[k * HOP:k * HOP + N_FFT] += WIN ** 2
    out /= np.maximum(wsum, 1e-8)
    return out[N_FFT // 2:N_FFT // 2 + length]


def separate(mix, model):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    chunk = HOP * (DIM_T - 1)
    trim = N_FFT // 2
    gen = chunk - 2 * trim
    n = mix.shape[1]
    pad = gen - n % gen
    mp = np.concatenate([np.zeros((2, trim), np.float32), mix, np.zeros((2, pad + trim), np.float32)], 1)
    out = np.zeros((2, n + pad), np.float32)
    nb = N_FFT // 2 + 1
    for i in range(0, n + pad, gen):
        w = mp[:, i:i + chunk]
        specs = [stft(w[c]) for c in range(2)]
        x = np.stack([specs[0].real, specs[0].imag, specs[1].real, specs[1].imag])[:, :DIM_F][None].astype(np.float32)
        y = sess.run(None, {'input': x})[0][0]
        for c in range(2):
            S = np.zeros((nb, DIM_T), np.complex128)
            S[:DIM_F] = y[2 * c] + 1j * y[2 * c + 1]
            out[c, i:i + gen] = istft(S, chunk)[trim:trim + gen]
    return out[:, :n] * COMP


def main():
    src, model, od = sys.argv[1:4]
    os.makedirs(od, exist_ok=True)
    mix = load(src)
    voc = separate(mix, model)
    save(os.path.join(od, 'stimme.wav'), voc)
    save(os.path.join(od, 'musik.wav'), mix - voc)
    print('fertig', od)


if __name__ == '__main__':
    main()
