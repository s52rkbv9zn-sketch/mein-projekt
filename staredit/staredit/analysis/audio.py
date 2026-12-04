"""Musik-Analyse: Onsets, Tempo (BPM), Schläge (dynamische Programmierung), Takt-Anfänge, Kick/Snare/Hi-Hat,
Lautstärkeverlauf, Abschnitte, Drops, Stille und eine grobe Gesangs-Schätzung.

Alle Zeiten in Sekunden ab Dateianfang. Messwerte gelten als „gemessen“; Abschnitts-Namen und Gesang als „geschätzt“."""
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import find_peaks

from ..media import load_audio

SR = 22050
N_FFT = 1024
HOP = 256
LATENCY = 0.25 * N_FFT / 22050.0          # Einsatz wird im Fenster etwas zu früh gemessen
FR = SR / HOP                                   # Analysebilder pro Sekunde (~86)


def _stft(x):
    pad = np.concatenate([np.zeros(N_FFT // 2, np.float32), x, np.zeros(N_FFT // 2, np.float32)])
    n = 1 + (len(pad) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = pad[idx] * np.hanning(N_FFT).astype(np.float32)
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)


def _band(mag, lo, hi):
    f = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    sel = (f >= lo) & (f < hi)
    return mag[:, sel]


def _flux(m):
    lm = np.log1p(100.0 * m)
    d = np.diff(lm, axis=0, prepend=lm[:1])
    return np.maximum(d, 0).mean(axis=1)


def _norm_env(e, win=0.5):
    e = e - uniform_filter1d(e, max(3, int(win * FR)))
    e = np.maximum(e, 0)
    s = e.std() + 1e-9
    return e / s


def estimate_tempo(onset, lo_bpm=60, hi_bpm=200, prior_bpm=120.0):
    o = onset - onset.mean()
    n = len(o)
    ac = np.correlate(o, o, mode='full')[n - 1:]
    ac /= ac[0] + 1e-9
    lags = np.arange(len(ac))
    lo_lag, hi_lag = int(FR * 60 / hi_bpm), int(FR * 60 / lo_bpm)
    cand = lags[lo_lag:hi_lag + 1]
    bpms = 60.0 * FR / np.maximum(cand, 1)
    prior = np.exp(-0.5 * (np.log2(bpms / prior_bpm) / 0.9) ** 2)
    score = ac[lo_lag:hi_lag + 1] * prior
    # Unterstützung durch das Doppelte der Periode (stabilere Wahl)
    dbl = np.array([ac[min(2 * l, len(ac) - 1)] for l in cand])
    score = score + 0.5 * dbl * prior
    i = int(np.argmax(score))
    lag = float(cand[i])
    if 0 < i < len(score) - 1:                                       # parabolische Verfeinerung
        a, b, c = score[i - 1], score[i], score[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            lag += 0.5 * (a - c) / den
    conf = float(score[i] / (np.mean(score) + 1e-9))
    return 60.0 * FR / lag, conf


def track_beats(onset, bpm, tightness=100.0):
    period = 60.0 / bpm * FR
    n = len(onset)
    score = onset.astype(np.float64).copy()
    back = -np.ones(n, np.int64)
    lo_off, hi_off = int(round(2 * period)), max(1, int(round(period / 2)))
    for t in range(n):
        lo, hi = t - lo_off, t - hi_off
        if hi < 0:
            continue
        w = np.arange(max(lo, 0), hi + 1)
        pen = -tightness * np.log((t - w) / period) ** 2
        cand = score[w] + pen
        j = int(np.argmax(cand))
        score[t] = onset[t] + cand[j]
        back[t] = w[j]
    tail = max(1, int(period))
    end = n - tail + int(np.argmax(score[n - tail:]))
    beats = [end]
    while back[beats[-1]] >= 0:
        beats.append(back[beats[-1]])
    beats = np.array(beats[::-1])
    # auf den lokalen Einsatz verfeinern (±40 ms)
    r = int(0.04 * FR)
    out = []
    for b in beats:
        a, c = max(0, b - r), min(n, b + r + 1)
        out.append(a + int(np.argmax(onset[a:c])) if onset[a:c].max() > 0.5 else b)
    return np.array(out)


def _kick_phase(beats, bpm, kick, onset, n):
    """Liegen die Kicks deutlich eher zwischen den gefundenen Schlägen, um eine halbe Periode verschieben"""
    half = 0.5 * 60.0 / bpm * FR
    r = max(1, int(0.03 * FR))

    def energy(pos):
        return sum(kick[max(0, int(p) - r):min(n, int(p) + r + 1)].max(initial=0.0) for p in pos if 0 <= p < n)
    alt = beats + half
    if energy(alt) > 1.3 * energy(beats) + 1e-6:
        out = []
        for p in alt:
            p = int(round(p))
            if p >= n:
                continue
            a, c = max(0, p - r), min(n, p + r + 1)
            out.append(a + int(np.argmax(onset[a:c] + kick[a:c])))
        return np.array(out)
    return beats


def analyze_music(path, start=None, dur=None):
    x = load_audio(path, sr=SR, channels=1, start=start, dur=dur)[:, 0]
    duration = len(x) / SR
    if duration < 1.0:
        raise ValueError('Ton zu kurz für eine Analyse (%.2f s)' % duration)
    mag = _stft(x)
    n = mag.shape[0]
    times = np.arange(n) / FR + LATENCY
    onset = _norm_env(_flux(mag))
    kick = _norm_env(_flux(_band(mag, 30, 150)))
    snare = _norm_env(_flux(_band(mag, 180, 2500)))
    hat = _norm_env(_flux(_band(mag, 5000, 11000)))
    bpm, conf = estimate_tempo(onset)                              # Tempo aus dem Gesamtklang (robust gegen Basslinien)
    beats = track_beats(onset, bpm)
    beats = _kick_phase(beats, bpm, kick, onset, n)                # Schlag auf den Kick legen, nicht auf die Hi-Hat dazwischen
    bt = beats / FR + LATENCY
    # Takt-Anfänge: Phase mit den stärksten Kicks
    best, phase = -1.0, 0
    for ph in range(4):
        sel = beats[ph::4]
        sc = (kick[sel].sum() + 0.5 * onset[sel].sum()) / max(len(sel), 1)
        if sc > best:
            best, phase = sc, ph
    downbeats = bt[phase::4]
    # Lautstärke und Bänder (geglättet, 0..1)
    rms = np.sqrt(uniform_filter1d((x ** 2).astype(np.float64), HOP)[::HOP][:n] + 1e-12)
    if len(rms) < n:
        rms = np.concatenate([rms, np.full(n - len(rms), rms[-1] if len(rms) else 0)])
    sm = max(3, int(0.4 * FR))
    energy = uniform_filter1d(rms, sm)
    ref = np.percentile(energy, 95) + 1e-9
    energy_n = np.clip(energy / ref, 0, 1.5)
    low = uniform_filter1d(_band(mag, 30, 150).mean(axis=1), sm)
    mid = uniform_filter1d(_band(mag, 150, 4000).mean(axis=1), sm)
    high = uniform_filter1d(_band(mag, 4000, 11000).mean(axis=1), sm)
    low_n, mid_n, high_n = [b / (np.percentile(b, 95) + 1e-9) for b in (low, mid, high)]
    # Einsätze
    pk, props = find_peaks(onset, height=1.5, distance=int(0.08 * FR))
    onsets = [{'t': round(float(times[i]), 3), 's': round(float(onset[i]), 2)} for i in pk]
    def events(env, thr):
        p, _ = find_peaks(env, height=thr, distance=int(0.1 * FR))
        return [round(float(times[i]), 3) for i in p]
    kicks, snares, hats = events(kick, 2.0), events(snare, 2.0), events(hat, 2.0)
    # Abschnitte über eine Neuheitskurve auf Taktschlägen
    sections = _sections(mag, beats, downbeats, energy_n, duration)
    drops = _drops(downbeats, times, energy_n, low_n, duration)
    for s in sections:
        s['drop'] = any(s['start'] - 0.3 <= d['t'] <= s['start'] + 0.6 for d in drops)
    _label_sections(sections)
    # Stille
    db = 20 * np.log10(rms / (np.abs(x).max() + 1e-9) + 1e-9)
    quiet = db < -40
    silences = []
    i = 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) / FR >= 0.3:
                silences.append([round(float(times[i]), 3), round(float(times[min(j, n - 1)]), 3)])
            i = j
        else:
            i += 1
    # Gesang (geschätzt): viel Energie und wenig Rauschanteil im Stimmbereich
    voc = _band(mag, 300, 3400)
    flat = np.exp(np.log(voc + 1e-9).mean(axis=1)) / (voc.mean(axis=1) + 1e-9)
    vocal = uniform_filter1d((1 - flat) * (mid_n / (mid_n + low_n + high_n + 1e-9)), sm)
    step = max(1, int(FR / 10))
    return {
        'path': path, 'duration': round(duration, 3), 'bpm': round(float(bpm), 2), 'tempo_confidence': round(conf, 2),
        'beats': [round(float(t), 3) for t in bt], 'downbeats': [round(float(t), 3) for t in downbeats],
        'beat_strength': [round(float(onset[b]), 2) for b in beats],
        'onsets': onsets, 'kicks': kicks, 'snares': snares, 'hats': hats,
        'curve': {'t': [round(float(t), 2) for t in times[::step]], 'energy': [round(float(v), 3) for v in energy_n[::step]],
                  'low': [round(float(v), 3) for v in low_n[::step]], 'mid': [round(float(v), 3) for v in mid_n[::step]],
                  'high': [round(float(v), 3) for v in high_n[::step]], 'vocal_est': [round(float(v), 3) for v in vocal[::step]]},
        'sections': sections, 'drops': drops, 'silences': silences,
        'measured': ['bpm', 'beats', 'downbeats', 'onsets', 'kicks', 'snares', 'hats', 'curve.energy', 'drops', 'silences'],
        'estimated': ['sections.label', 'curve.vocal_est'],
    }


def _sections(mag, beats, downbeats, energy_n, duration):
    nb = len(beats)
    if nb < 16:
        return [{'start': 0.0, 'end': round(duration, 3), 'energy': round(float(energy_n.mean()), 3)}]
    f = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    edges = np.geomspace(40, 10000, 17)
    bands = np.stack([mag[:, (f >= a) & (f < b)].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
    feat = np.log1p(bands * 50)
    segs = np.split(feat, beats[1:])
    B = np.stack([s.mean(axis=0) if len(s) else feat[0] for s in segs])
    B = (B - B.mean(axis=0)) / (B.std(axis=0) + 1e-6)
    B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-9
    S = B @ B.T
    L = 8
    k = np.ones((2 * L, 2 * L))
    k[:L, L:] = -1
    k[L:, :L] = -1
    g = np.exp(-0.5 * (np.linspace(-2, 2, 2 * L) ** 2))
    k *= np.outer(g, g)
    nov = np.zeros(nb)
    for i in range(L, nb - L):
        nov[i] = (S[i - L:i + L, i - L:i + L] * k).sum()
    nov = np.maximum(nov, 0)
    peaks, _ = find_peaks(nov, distance=8, height=np.percentile(nov, 70) if nov.any() else 0)
    bt = beats / FR
    bounds = [0.0]
    for p in peaks:
        t = bt[p]
        if len(downbeats):
            d = min(downbeats, key=lambda x: abs(x - t))
            if abs(d - t) < 60.0 / max(1, 1) * 0.6:
                t = d
        if t - bounds[-1] >= 4.0 and duration - t >= 4.0:
            bounds.append(float(t))
    bounds.append(duration)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        i0, i1 = int(a * FR), max(int(a * FR) + 1, int(b * FR))
        out.append({'start': round(a, 3), 'end': round(b, 3), 'energy': round(float(energy_n[i0:i1].mean()), 3)})
    return out


def _drops(downbeats, times, energy_n, low_n, duration):
    cands = []
    for t in downbeats:
        if t < 2.0 or t > duration - 1.0:
            continue
        i = int(t * FR)
        w = int(2.0 * FR)
        before = 0.6 * energy_n[max(0, i - w):i].mean() + 0.4 * low_n[max(0, i - w):i].mean()
        after = 0.6 * energy_n[i:i + w].mean() + 0.4 * low_n[i:i + w].mean()
        ratio = after / (before + 1e-3)
        if ratio > 1.35 and energy_n[i:i + w].mean() > 0.55:
            cands.append({'t': round(float(t), 3), 'strength': round(float(ratio), 2)})
    cands.sort(key=lambda d: -d['strength'])
    out = []
    for c in cands:
        if all(abs(c['t'] - o['t']) > 8.0 for o in out):
            out.append(c)
    return sorted(out[:4], key=lambda d: d['t'])


def _label_sections(sections):
    if not sections:
        return
    es = np.array([s['energy'] for s in sections])
    med = float(np.median(es))
    mx = float(es.max())
    for i, s in enumerate(sections):
        e = s['energy']
        s['level'] = 'high' if e >= 0.8 * mx else 'low' if e < 0.65 * med else 'mid'
        if s.get('drop'):
            s['label'] = 'drop'
        elif i == 0 and e < 0.8 * med:
            s['label'] = 'intro'
        elif i == len(sections) - 1 and i > 0 and e < sections[i - 1]['energy'] * 0.85:
            s['label'] = 'outro'
        elif i + 1 < len(sections) and sections[i + 1].get('drop'):
            s['label'] = 'build'
        elif s['level'] == 'high':
            s['label'] = 'chorus'
        elif s['level'] == 'low' and 0 < i < len(sections) - 1:
            s['label'] = 'break'
        else:
            s['label'] = 'verse'


def beat_grid(music, t0, t1):
    """Schläge im Bereich mit Gewicht: Takt-Anfang 1.0, Drop 1.5, sonst 0.5 + Stärke"""
    downs = set(round(d, 3) for d in music['downbeats'])
    drops = [d['t'] for d in music['drops']]
    out = []
    for t, s in zip(music['beats'], music.get('beat_strength', [1.0] * len(music['beats']))):
        if t0 - 1e-6 <= t < t1:
            w = 1.0 if round(t, 3) in downs else 0.5
            w += min(0.5, s / 10.0)
            if any(abs(t - d) < 0.05 for d in drops):
                w += 1.0
            out.append((t, w))
    return out
