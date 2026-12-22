"""Ton für das Stray-Kids-Porträt-Edit nach der Vorlage 424409e9 (8 S/W-Porträts, tiefe Männerstimme mit Hall sagt
bei jedem Bild den vollen Namen, darunter Musik).

1. KI-Trennung der Vorlage in Stimme und Musik (separate.py, MDX-Net). Die Musik-Spur bleibt unverändert
   (auch das Abducken der Musik unter der Stimme), die alte Stimme fällt ganz weg. TikTok-Jingle ab 29,7 s fällt weg.
2. Neue Stimme: Kokoro-TTS (ONNX), Mischung der Sprecher „onyx“ und „michael“ = tief wie die Vorlage (Grundton
   Vorlage 80–97 Hz) und gut verständlich (mit Spracherkennung geprüft), Aussprache als Lautschrift in timeline.json.
3. Je Name an die alte Stimme angepasst: Einsatz (gemessen), Länge (Tempo), Klangfarbe (EQ auf das Spektrum der
   getrennten Vorlagenstimme), Hall (Mono, wie die Hüllkurve der Vorlage: ca. 0,45 s fast gleich laut, dann steiler
   Abfall; Anteil so, dass die Hallenergie nach dem Wort wie in der Vorlage ist, Median −19 dB), Lautstärke (Sprachband-Pegel wie die alte Stimme im selben Fenster).

python3 audio.py VORLAGE.mp4 OUT.wav --sep SEP_DIR --kokoro DIR_MIT_kokoro-v1.0.onnx [--stems DIR]"""
import argparse
import json
import os
import subprocess
import wave

import numpy as np
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
END = 29.70


def load(path):
    if path.endswith('.wav'):
        with wave.open(path) as w:
            assert w.getframerate() == SR
            return np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).astype(np.float32) / 32768
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 's16le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, 2).astype(np.float32) / 32768


def save(path, x):
    if x.ndim == 1:
        x = np.repeat(x[:, None], 2, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def env_db(y, hop=441, n=1024):
    y = np.pad(y, (0, n))
    e = np.array([np.sqrt(np.mean(y[i:i + n] ** 2)) for i in range(0, len(y) - n, hop)])
    return 20 * np.log10(e + 1e-9)


def onset(y, t0, t1):
    """Einsatz der Stimme: erstes 10-ms-Fenster über Spitze − 20 dB"""
    e = env_db(y[int(t0 * SR):int(t1 * SR)])
    return t0 + np.argmax(e > e.max() - 20) / 100


def band_pow(y, lo=200, hi=5000):
    p = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return p[(f >= lo) & (f <= hi)].sum() / len(y) ** 2 * 2


def ltas(y, n=8192):
    y = np.pad(y, (0, max(0, n + 1 - len(y))))
    return np.mean([np.abs(np.fft.rfft(y[i:i + n] * np.hanning(n))) ** 2 for i in range(0, len(y) - n, n // 8)], 0)


def smooth_oct(p, frac=3):
    f = np.fft.rfftfreq(2 * (len(p) - 1), 1 / SR)
    c = np.concatenate([[0], np.cumsum(p)])
    lo = np.searchsorted(f, f * 2 ** (-0.5 / frac))
    hi = np.searchsorted(f, f * 2 ** (0.5 / frac), side='right')
    hi = np.maximum(hi, lo + 1)
    return (c[hi] - c[lo]) / (hi - lo)


def eq_filter(target_p, ref_p, lo=60, hi=14000, lim=5, frac=1):
    """sanfte Angleichung (1 Oktave geglättet, ±5 dB): stärkere EQs nahmen den Namen die Verständlichkeit"""
    g = np.sqrt(smooth_oct(target_p, frac) / (smooth_oct(ref_p, frac) + 1e-14))
    f = np.fft.rfftfreq(2 * (len(g) - 1), 1 / SR)
    band = (f >= lo) & (f <= hi)
    g[f < lo] = g[band][0]
    g[f > hi] = g[band][-1]
    g = np.clip(g / np.median(g[(f > 200) & (f < 4000)]), 10 ** (-lim / 20), 10 ** (lim / 20))
    n = 2 * (len(g) - 1)
    ir = np.roll(np.fft.irfft(g), n // 2) * np.hanning(n)
    # minimalphasig: ein linearphasiges Filter klingt vor jedem Einsatz vor (wie ein leises „a“ vor dem Namen)
    from scipy.signal import minimum_phase
    return minimum_phase(ir, method='homomorphic')


def reverb_ir(rt60, seed=5, predelay=0.018, gate=None, fall=0.25):
    """Mono-Hall. Mit gate: Nachhall bleibt bis gate s fast gleich laut (Abfall nach rt60) und fällt dann in
    fall s steil ab – so sieht die Hüllkurve der Vorlagenstimme aus (Plateau ca. 0,45 s, dann −35 dB in 0,25 s)."""
    rng = np.random.default_rng(seed)
    n = int((gate + 2 * fall if gate else rt60 * 1.3) * SR)
    t = np.arange(n) / SR
    envl = np.exp(-6.91 * t / rt60)
    if gate:
        envl *= np.exp(-6.91 * np.maximum(t - gate, 0) / fall)
    ir = rng.normal(0, 1, n) * envl
    # dunkler werdender Nachhall (hohe Frequenzen klingen schneller ab)
    from scipy.signal import butter, sosfilt
    lp = sosfilt(butter(2, 3500, 'low', fs=SR, output='sos'), ir)
    w = np.clip(t / (gate + fall if gate else rt60), 0, 1)
    ir = ir * (1 - w) + lp * w
    ir = np.concatenate([np.zeros(int(predelay * SR)), ir])
    return ir / np.sqrt((ir ** 2).sum())


def compress(y, thr_db=-24, ratio=3.5, att=0.003, rel=0.08):
    a_at, a_re = np.exp(-1 / (att * SR)), np.exp(-1 / (rel * SR))
    env = np.empty_like(y)
    e = 0.0
    for i, v in enumerate(np.abs(y)):
        c = a_at if v > e else a_re
        e = c * e + (1 - c) * v
        env[i] = e
    gr = np.minimum(0, (thr_db - 20 * np.log10(env + 1e-9)) * (1 - 1 / ratio))
    return y * 10 ** (gr / 20)


def limit(x, ceil=0.95, rel=0.05):
    from scipy.ndimage import minimum_filter1d
    pk = np.abs(x).max(1)
    g = minimum_filter1d(np.minimum(1.0, ceil / (pk + 1e-9)), 2 * int(0.003 * SR) + 1)
    a = np.exp(-1 / (rel * SR))
    out = g.copy()
    for i in range(1, len(g)):
        out[i] = min(g[i], a * out[i - 1] + (1 - a) * g[i])
    return x * out[:, None]


def tts(kdir, phon, speed, blend):
    import librosa
    from kokoro_onnx import Kokoro
    if 'k' not in tts.__dict__:
        tts.k = Kokoro(os.path.join(kdir, 'kokoro-v1.0.onnx'), os.path.join(kdir, 'voices-v1.0.bin'))
    k = tts.k
    style = sum(w * k.get_voice_style(v) for v, w in blend.items())
    s, sr = k.create(phon, voice=style, speed=speed, is_phonemes=True)
    return librosa.resample(s.astype(np.float64), orig_sr=sr, target_sr=SR)


def trim(y, thr=0.01):
    nz = np.where(np.abs(y) > thr * np.abs(y).max())[0]
    return y[max(0, nz[0] - int(0.005 * SR)):nz[-1] + int(0.03 * SR)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref')
    ap.add_argument('out')
    ap.add_argument('--sep', required=True, help='Ordner von separate.py (stimme.wav, musik.wav)')
    ap.add_argument('--kokoro', required=True)
    ap.add_argument('--conf', default=os.path.join(HERE, 'timeline.json'))
    ap.add_argument('--stems', default=None)
    a = ap.parse_args()
    conf = json.load(open(a.conf))
    vc = conf['voice_tts']
    n = int(END * SR)
    music = load(os.path.join(a.sep, 'musik.wav'))[:n]
    old = load(os.path.join(a.sep, 'stimme.wav'))[:n].mean(1).astype(np.float64)
    segs = conf['voice']
    # 1) neue Namen erzeugen, Länge ungefähr wie die alte Stimme (Tempo begrenzt)
    raws = []
    for s, name in zip(segs, conf['names']):
        t_on = onset(old, s['a'] - 0.3, s['b'])
        dur_old = s['b'] - t_on
        y = trim(tts(a.kokoro, name['phon'], vc['speed'], vc['blend']))
        sp = float(np.clip(vc['speed'] * (len(y) / SR) / dur_old, vc['speed'] * 0.94, vc['speed'] * 1.08))
        y = trim(tts(a.kokoro, name['phon'], sp, vc['blend']))
        s['_on'], s['_y'], s['_sp'] = t_on, y, sp
        raws.append(y)
    # 2) Klangfarbe: Spektrum der alten Stimme (nur Sprechfenster) gegen das der neuen
    tp = sum(ltas(old[int(s['_on'] * SR):int(s['b'] * SR)]) for s in segs)
    rp = sum(ltas(y) for y in raws)
    eq = eq_filter(tp, rp, lim=vc.get('eq_lim', 5))
    ir = reverb_ir(vc['rt60'], gate=vc.get('gate'), fall=vc.get('fall', 0.25))
    voice = np.zeros(n)
    for s, name in zip(segs, conf['names']):
        y = fftconvolve(s['_y'], eq)[:len(s['_y']) + int(0.02 * SR)]
        y = compress(y / (np.abs(y).max() + 1e-9))
        wet = fftconvolve(y, ir)[:len(y) + len(ir)]
        dry = np.pad(y, (0, len(wet) - len(y)))
        y = dry + vc['wet'] * wet
        i0 = int((s['_on'] + s.get('offset', 0.0)) * SR)
        # Pegel: Effektivwert im Sprechfenster wie die alte Stimme (getrennte Spur)
        L = int((s['b'] - s['_on']) * SR)
        lo = np.mean(old[int(s['_on'] * SR):int(s['_on'] * SR) + L] ** 2)
        y *= np.sqrt(lo / (np.mean(y[:L] ** 2) + 1e-14)) * vc.get('gain', 1.0)
        m = min(len(y), n - i0)
        voice[i0:i0 + m] += y[:m]
        # Abfall nach dem Wort (Kontrolle gegen die Vorlage)
        eo, en = env_db(old[i0:i0 + int(2.2 * SR)]), env_db(voice[i0:i0 + int(2.2 * SR)])
        def after(e):
            last = np.where(e > e.max() - 12)[0][-1]
            return e[min(last + 20, len(e) - 1)] - e.max()
        print('%-16s Einsatz %.2f s, Tempo %.2f, Länge %.2f s (alt %.2f s), Abfall +0,2 s: neu %.0f dB / alt %.0f dB'
              % (name['id'], s['_on'], s['_sp'], len(s['_y']) / SR, s['b'] - s['_on'], after(en), after(eo)))
    mix = music + voice[:, None].astype(np.float32)
    fo = int(0.1 * SR)
    mix[-fo:] *= np.linspace(1, 0, fo)[:, None]
    mix = limit(mix, 0.95)
    save(a.out, mix)
    if a.stems:
        os.makedirs(a.stems, exist_ok=True)
        save(os.path.join(a.stems, 'stimme_neu.wav'), voice)
        save(os.path.join(a.stems, 'musik.wav'), music)
    print('fertig', a.out, '%.2f s' % (len(mix) / SR))


if __name__ == '__main__':
    main()
