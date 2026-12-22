"""Ton für das Stray-Kids-Porträt-Edit nach der Vorlage 424409e9 (8 S/W-Porträts, tiefe Männerstimme
sagt bei jedem Bild den Namen, darunter dieselbe Musik).

1. Musik der Vorlage bis 29,7 s (TikTok-Jingle danach fällt weg).
2. Alte Stimme raus: jede Sprechstelle wird durch dieselbe Musik einen Takt später ersetzt
   (Takt = 4 Schläge à 0,489 s = 1,956 s, gemessen; die Vorlage ist in Zwei-Takt-Abschnitten gebaut).
3. Neue Stimme: Piper-TTS (LibriTTS-Modell, Sprecher mit von Natur aus tiefer Stimme wie die Vorlage,
   aus 904 Sprechern nach Grundton und Klangfarbe gewählt; nur Gewichte, CC BY-NC-SA; `f0` setzt den Grundton
   bei Bedarf mit WORLD um), Klangfarbe per EQ an die Vorlagenstimme angeglichen, etwas Raumhall,
   Lautstärke je Stelle wie die alte Stimme, Start genau an der alten Sprechstelle.

python3 audio.py VORLAGE.mp4 OUT.wav --voice en-us-libritts-high.onnx"""
import argparse
import json
import os
import subprocess
import wave

import numpy as np
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
BAR = 4 * 0.489
END = 29.70


def load(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 's16le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, 2).astype(np.float32) / 32768


def save(path, x):
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def replace_voice(x, segs):
    """Sprechstellen durch die Musik einen Takt später (bzw. früher) ersetzen, weich überblendet"""
    y = x.copy()
    xf = int(0.05 * SR)
    for s in segs:
        a, b, d = s['a'] - 0.06, s['b'] + 0.22, s.get('shift', 1) * BAR
        i0, i1, j0 = int(a * SR), int(b * SR), int((a + d) * SR)
        src = x[j0:j0 + (i1 - i0)]
        w = np.ones(i1 - i0, np.float32)
        r = np.sin(np.linspace(0, np.pi / 2, xf)) ** 2
        w[:xf], w[-xf:] = r, r[::-1]
        y[i0:i1] = x[i0:i1] * (1 - w[:, None]) + src * w[:, None]
    return y


def tts(voice, text, length_scale, speaker=None):
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    import io
    v = tts.cache.get(voice) or PiperVoice.load(voice)
    tts.cache[voice] = v
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        v.synthesize_wav(text, wf, syn_config=SynthesisConfig(speaker_id=speaker, length_scale=length_scale,
                                                              noise_scale=0.45, noise_w_scale=0.5))
    buf.seek(0)
    with wave.open(buf) as w:
        sr = w.getframerate()
        y = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    import librosa
    return librosa.resample(y, orig_sr=sr, target_sr=SR)


tts.cache = {}


def deepen(y, f0_target, formant=0.93):
    """Grundton auf f0_target (Median) setzen, Formanten leicht tiefer (größere, ruhigere Stimme)"""
    import pyworld as pw
    f0, t = pw.harvest(y, SR, f0_floor=60, f0_ceil=400, frame_period=5.0)
    sp = pw.cheaptrick(y, f0, t, SR)
    ap = pw.d4c(y, f0, t, SR)
    med = np.median(f0[f0 > 0])
    f0n = np.where(f0 > 0, f0 * (f0_target / med), 0)
    # Melodie etwas flacher (ruhiger Sprecher)
    v = f0n > 0
    f0n[v] = f0_target * (f0n[v] / f0_target) ** 0.8
    n = sp.shape[1]
    src = np.clip(np.arange(n) / formant, 0, n - 1)        # Hüllkurve gestaucht = Formanten tiefer
    sp2 = np.array([np.interp(src, np.arange(n), row) for row in sp])
    return pw.synthesize(f0n, sp2, ap, SR, frame_period=5.0), med


def band_pow(y, lo=300, hi=4000):
    """mittlere Leistung im Sprachband (Musik-Bässe zählen nicht mit)"""
    p = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return p[(f >= lo) & (f <= hi)].sum() / len(y) ** 2 * 2


def ltas(y, n=8192):
    y = np.pad(y, (0, max(0, n + 1 - len(y))))
    hop = n // 8
    fr = [np.abs(np.fft.rfft(y[i:i + n] * np.hanning(n))) ** 2 for i in range(0, len(y) - n, hop)]
    return np.mean(fr, 0) if fr else np.zeros(n // 2 + 1)


def smooth_oct(p, frac=3):
    f = np.fft.rfftfreq(2 * (len(p) - 1), 1 / SR)
    out = np.empty_like(p)
    for i, fc in enumerate(f):
        lo, hi = fc * 2 ** (-0.5 / frac), fc * 2 ** (0.5 / frac)
        m = (f >= lo) & (f <= hi)
        out[i] = p[m].mean() if m.any() else p[i]
    return out


def eq_match(y, target_p, ref_p):
    """Klangfarbe von y an target angleichen (Verhältnis der geglätteten Spektren, ±12 dB)"""
    g = np.sqrt(smooth_oct(target_p) / (smooth_oct(ref_p) + 1e-12))
    f = np.fft.rfftfreq(2 * (len(g) - 1), 1 / SR)
    g[(f < 70) | (f > 12000)] = g[(f >= 70) & (f <= 12000)].min()
    g = np.clip(g / np.median(g[(f > 200) & (f < 4000)]), 10 ** (-12 / 20), 10 ** (12 / 20))
    n = 2 * (len(g) - 1)
    ir = np.fft.irfft(g)
    ir = np.roll(ir, n // 2) * np.hanning(n)
    return fftconvolve(y, ir, 'same')


def compress(y, thr_db=-18, ratio=3.0, att=0.005, rel=0.08):
    """Sprecher-Kompressor (glättet Spitzen wie bei Erzählerstimmen)"""
    env = np.zeros_like(y)
    a_at, a_re = np.exp(-1 / (att * SR)), np.exp(-1 / (rel * SR))
    e = 0.0
    for i, v in enumerate(np.abs(y)):
        c = a_at if v > e else a_re
        e = c * e + (1 - c) * v
        env[i] = e
    db = 20 * np.log10(env + 1e-9)
    gr = np.minimum(0, (thr_db - db) * (1 - 1 / ratio))
    return y * 10 ** (gr / 20)


def limit(x, ceil=0.95, rel=0.05):
    """Spitzenbegrenzer mit Vorausschau: nur kurze Spitzen werden leiser, nicht das ganze Stück"""
    pk = np.abs(x).max(1) if x.ndim == 2 else np.abs(x)
    g = np.minimum(1.0, ceil / (pk + 1e-9))
    la = int(0.003 * SR)
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(g, 2 * la + 1)
    a = np.exp(-1 / (rel * SR))
    out = g.copy()
    for i in range(1, len(g)):
        out[i] = min(g[i], a * out[i - 1] + (1 - a) * g[i])
    return x * (out[:, None] if x.ndim == 2 else out)


def room(y, rt60=0.45, wet=0.16, seed=3):
    rng = np.random.default_rng(seed)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * t / rt60)
    ir[:int(0.012 * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum())
    return y + wet * fftconvolve(y, ir)[:len(y)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref')
    ap.add_argument('out')
    ap.add_argument('--voice', required=True)
    ap.add_argument('--conf', default=os.path.join(HERE, 'timeline.json'))
    ap.add_argument('--stems', default=None, help='Ordner für Zwischenstände (Musik ohne Stimme, Stimme allein)')
    a = ap.parse_args()
    conf = json.load(open(a.conf))
    x = load(a.ref)[:int(END * SR)]
    segs = conf['voice']
    bed = replace_voice(x, segs)
    mono = x.mean(1).astype(np.float64)
    bmono = bed.mean(1).astype(np.float64)
    # Vorlagenstimme: Spektrum und Pegel (Leistung Original minus Musik an derselben Stelle)
    tp = np.zeros(4097)  # 8192er FFT
    lev = []
    for s in segs:
        i0, i1 = int(s['a'] * SR), int(s['b'] * SR)
        po, pb = ltas(mono[i0:i1]), ltas(bmono[i0:i1])
        tp += np.maximum(po - pb, 0)
        lev.append(np.sqrt(max(band_pow(mono[i0:i1]) - band_pow(bmono[i0:i1]), 1e-10)))
    voice = np.zeros(len(x))
    raw_all = []
    for s, name in zip(segs, conf['names']):
        y = tts(a.voice, name['say'], name.get('length', 1.3), conf.get('speaker'))
        if conf.get('f0'):                       # nur nötig, wenn der Sprecher nicht von sich aus tief genug ist
            y, med = deepen(y, conf['f0'], conf.get('formant', 0.93))
        else:
            import pyworld as pw
            f0, _ = pw.dio(y, SR, f0_floor=60, f0_ceil=400)
            med = float(np.median(f0[f0 > 0]))
        nz = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]
        y = y[max(0, nz[0] - int(0.01 * SR)):nz[-1] + int(0.05 * SR)]
        raw_all.append(y)
        s['_y'] = y
        print('%-16s %.2f s (Vorlage %.2f s), Grundton vorher %.0f Hz' % (name['say'], len(y) / SR, s['b'] - s['a'], med))
    rp = sum(ltas(y) for y in raw_all)
    for s, l in zip(segs, lev):
        y = eq_match(s['_y'], tp, rp)
        y = compress(y / (np.abs(y).max() + 1e-9))
        y = room(y, conf.get('rt60', 0.45), conf.get('wet', 0.16))
        nz = np.where(np.abs(y) > 0.05 * np.abs(y).max())[0]
        y *= l / (np.sqrt(band_pow(y[nz[0]:nz[-1]])) + 1e-9) * conf.get('gain', 1.0)
        i0 = int((s['a'] + s.get('offset', 0.0)) * SR)
        n = min(len(y), len(voice) - i0)
        voice[i0:i0 + n] += y[:n]
    mix = bed + voice[:, None].astype(np.float32)
    fo = int(0.1 * SR)
    mix[-fo:] *= np.linspace(1, 0, fo)[:, None]
    mix = limit(mix, 0.95)
    save(a.out, mix)
    if a.stems:
        os.makedirs(a.stems, exist_ok=True)
        save(os.path.join(a.stems, 'musik_ohne_stimme.wav'), bed)
        save(os.path.join(a.stems, 'stimme.wav'), np.repeat(voice[:, None], 2, 1))
    print('fertig', a.out, '%.2f s' % (len(mix) / SR))


if __name__ == '__main__':
    main()
