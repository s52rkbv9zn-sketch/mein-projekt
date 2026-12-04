"""Vorlagen-Analyse: Wie ist ein Referenz-Edit gemacht? Schnitte, Szenenlängen, Übergangsarten, Kamerabewegung (Zoom,
Schwenk, Drehung, Wackeln), Tempo-Wechsel, Standbilder, Blitze, Schwarzbilder, Schwarz-Weiß, Farbe, Unschärfe,
Schnitt-auf-Takt. Jede Angabe trägt „gemessen“ oder „geschätzt“. Daraus ein Stil-Profil für den Regisseur.
Es werden nur Techniken gemessen; Bilder, Logos oder Ton der Vorlage werden nicht übernommen."""
import math

import numpy as np
import cv2

from ..media import probe
from .video import frame_stats, camera_motion, face_detector


def _m(v, how='gemessen', **extra):
    d = {'value': v, 'how': how}
    d.update(extra)
    return d


def analyze_reference(path, fps=30, max_side=256, with_music=True, progress=None):
    """Vorlage vermessen. Ein Durchlauf, Bild für Bild gelesen: auch mehrminütige Videos brauchen wenig Speicher
    (je Bild werden nur Kennzahlen behalten)."""
    from .video import iter_frames
    info = probe(path)
    st, hd, fd, cam, fh, a_s, b_s, corner_s, center_s, times = [], [0.0], [0.0], [(0.0, 0.0, 1.0, 0.0, 0.0)], [], [], [], [], [], []
    det = face_detector()
    prev, prev_hist, prev_g = None, None, None
    H = W = None
    for i, t, f in iter_frames(path, fps, max_side):
        if H is None:
            H, W = f.shape[:2]
        times.append(t)
        st.append(frame_stats(f))
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        hst = cv2.normalize(cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]), None).flatten()
        g = f.mean(axis=2)
        if prev is not None:
            hd.append(1 - cv2.compareHist(prev_hist, hst, cv2.HISTCMP_CORREL))
            fd.append(float(np.abs(g - prev_g).mean()))
            cam.append(camera_motion(prev, f))
        if i % max(1, fps // 3) == 0:                               # Gesichter (Bildaufbau) bei 3 Bildern/s
            fc = [z for z in det.detect(f, max_side) if z[3] > 0.04 * H]
            if fc:
                z = max(fc, key=lambda q: q[3] * q[4])
                fh.append((z[3] / H, z[0] / W, z[1] / H))
        if i % 10 == 0:                                            # Farbe, Vignette: jedes 10. Bild
            lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
            a_s.append(lab[..., 1].mean() - 128)
            b_s.append(lab[..., 2].mean() - 128)
            corner_s.append(np.concatenate([g[:H // 6, :W // 6].ravel(), g[-H // 6:, -W // 6:].ravel()]).mean())
            center_s.append(g[H // 3:2 * H // 3, W // 3:2 * W // 3].mean())
        prev, prev_hist, prev_g = f.copy(), hst, g
        if progress and i % 150 == 0:
            progress(i)
    n = len(st)
    if n < 10:
        raise ValueError('Vorlage zu kurz')
    times = np.array(times)
    L = np.array([s['L'] for s in st])
    sharp = np.array([s['sharp'] for s in st])
    color = np.array([s['color'] for s in st])
    hd, fd, cam = np.array(hd), np.array(fd), np.array(cam)
    # Schnitte: deutlicher Histogramm-Sprung oder sehr große Bildänderung, die nicht durch Kamerabewegung erklärt ist
    med_hd = float(np.median(hd[1:]))
    dark = L < 4

    def local_peak(i):
        lo, hi = max(1, i - 3), min(n, i + 4)
        ring = np.concatenate([hd[max(1, i - 6):i], hd[i + 1:min(n, i + 7)]])
        return hd[i] >= hd[lo:hi].max() - 1e-9 and hd[i] > 2.5 * (np.median(ring) if len(ring) else 0.0)
    cand = [i for i in range(1, n) if (hd[i] > max(0.35, 5 * med_hd) or fd[i] > 45) and fd[i] > 8 and local_peak(i)]
    # Schwarzbilder: Ein- und Austritt sind EIN Übergang (Abblende), gezählt beim Wiedereintritt des Bildes
    merged = []
    for i in cand:
        if dark[i] and not dark[i - 1]:
            continue                                            # Eintritt ins Schwarz
        if dark[i - 1] and not dark[i]:
            j = i - 1
            while j > 0 and dark[j - 1]:
                j -= 1
            merged.append(i)
            continue
        merged.append(i)
    cuts = []
    for i in merged:
        if cuts and i - cuts[-1] < 4:
            if hd[i] > hd[cuts[-1]]:
                cuts[-1] = i
            continue
        cuts.append(i)
    # Blitze, Schwarzbilder, Standbilder, Schwarz-Weiß
    Lm = np.convolve(np.pad(L, 3, mode='edge'), np.ones(7) / 7, mode='valid')
    flashes = [i for i in range(1, n - 1) if L[i] - max(L[i - 1], L[i + 1]) > 8 and L[i] - Lm[i] > 10]
    blacks = [i for i in range(n) if L[i] < 4]
    freezes = [i for i in range(1, n) if fd[i] < 0.25 and L[i] > 4]
    bw = [i for i in range(n) if color[i] < 4 and L[i] > 4]

    def trans_kind(c):
        a, b = max(0, c - 4), min(n, c + 4)
        if any(i in blacks for i in range(a, b)):
            return 'dip'
        if any(i in flashes for i in range(a, b)):
            return 'flash'
        win = slice(a, b)
        sp = np.hypot(cam[win, 0], cam[win, 1])
        zm = np.abs(np.log(np.maximum(cam[win, 2], 1e-3)))
        rot = np.abs(cam[win, 3])
        shp = sharp[win] / (np.median(sharp) + 1e-6)
        if rot.max() > 4:
            return 'spin'
        if sp.max() > 0.06 and shp.min() < 0.6:
            return 'whip'
        if zm.max() > 0.05:
            return 'zoom'
        if shp.min() < 0.45:
            return 'blur'
        if hd[c] < 0.5 and (hd[max(0, c - 2):c + 3] > 0.15).sum() >= 3:
            return 'dissolve'
        return 'cut'

    transitions = [{'frame': int(c), 't': round(float(times[c]), 3), 'type': trans_kind(c)} for c in cuts]
    bounds = [0] + cuts + [n]
    shots = [{'start': round(float(times[a]), 3), 'end': round(float(times[b - 1] + 1.0 / fps), 3), 'dur': round((b - a) / fps, 3)}
             for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    # Kamera je Szene: Zoomtempo, Schwenk, Wackeln (hochfrequenter Anteil)
    zoom_rates, pans, shakes, rots, speed_var = [], [], [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 4:
            continue
        seg = cam[a + 1:b]
        zr = np.log(np.maximum(seg[:, 2], 1e-3))
        zoom_rates.append(float(np.median(zr)))
        pans.append(float(np.median(np.abs(seg[:, 0]))))
        dx = seg[:, 0]
        sm = np.convolve(np.pad(dx, 2, mode='edge'), np.ones(5) / 5, mode='valid')
        shakes.append(float(np.std(dx - sm)))
        rots.append(float(np.median(np.abs(seg[:, 3]))))
        mot = seg[:, 4]
        mm = np.convolve(np.pad(mot, 3, mode='edge'), np.ones(7) / 7, mode='valid')
        speed_var.append(float((mm.max() + 1e-4) / (np.percentile(mm, 20) + 1e-4)))
    # Bewegungsunschärfe: fällt die Schärfe bei schneller Kamerabewegung?
    sp_all = np.hypot(cam[:, 0], cam[:, 1]) + np.abs(np.log(np.maximum(cam[:, 2], 1e-3)))
    rel_sharp = sharp / (np.median(sharp) + 1e-6)
    fast = sp_all > np.percentile(sp_all, 85)
    mb = float(max(0.0, 1 - rel_sharp[fast].mean())) if fast.any() else 0.0
    fh = np.array(fh) if fh else np.zeros((0, 3))
    a_mean, b_mean = float(np.mean(a_s)), float(np.mean(b_s))
    corner, center = float(np.mean(corner_s)), float(np.mean(center_s))
    dur = n / fps
    prof = {
        'path': path, 'duration': round(dur, 3), 'frames': n, 'size': [info['width'], info['height']],
        'cuts': _m([t['t'] for t in transitions]), 'shots': _m(shots),
        'cut_rate': _m(round(len(cuts) / dur, 3), unit='Schnitte/s'),
        'shot_median': _m(round(float(np.median([s['dur'] for s in shots])), 3) if shots else dur, unit='s'),
        'transitions': _m(transitions, 'geschätzt'),
        'transition_mix': _m({k: sum(1 for t in transitions if t['type'] == k) for k in sorted({t['type'] for t in transitions})}, 'geschätzt'),
        'zoom_rate': _m(round(float(np.median(np.abs(zoom_rates))) if zoom_rates else 0.0, 4), unit='log/Bild'),
        'zoom_in_share': _m(round(float(np.mean(np.array(zoom_rates) > 0.002)) if zoom_rates else 0.0, 2)),
        'pan': _m(round(float(np.median(pans)) if pans else 0.0, 4), unit='Bildbreiten/Bild'),
        'shake': _m(round(float(np.median(shakes)) if shakes else 0.0, 4), unit='Bildbreiten'),
        'rotation': _m(round(float(np.median(rots)) if rots else 0.0, 3), unit='Grad/Bild'),
        'speed_variation': _m(round(float(np.median(speed_var)) if speed_var else 1.0, 2), 'geschätzt',
                              note='Verhältnis schnellste/langsame Bewegung je Szene; hoch = Velocity-Rampen'),
        'freeze_frames': _m(len(freezes)), 'flashes': _m([round(float(times[i]), 3) for i in flashes]),
        'black_frames': _m([round(float(times[i]), 3) for i in blacks]), 'bw_share': _m(round(len(bw) / n, 3)),
        'brightness': _m(round(float(np.median(L)), 1)), 'contrast': _m(round(float(np.median([s['contrast'] for s in st])), 1)),
        'colorfulness': _m(round(float(np.median(color)), 1)), 'warmth': _m(round(b_mean, 2)), 'tint': _m(round(a_mean, 2)),
        'vignette': _m(round(1 - corner / (center + 1e-6), 3), 'geschätzt'),
        'motion_blur': _m(round(mb, 3), 'geschätzt', note='Schärfeverlust bei schneller Bewegung (0 = keiner)'),
        'face_size': _m(round(float(np.median(fh[:, 0])), 3) if len(fh) else None),
        'face_position': _m([round(float(np.median(fh[:, 1])), 3), round(float(np.median(fh[:, 2])), 3)] if len(fh) else None),
        'per_frame': {'L': [round(float(v), 1) for v in L], 'sharp': [round(float(v), 3) for v in rel_sharp],
                      'zoom': [round(float(v), 4) for v in cam[:, 2]], 'dx': [round(float(v), 4) for v in cam[:, 0]]},
    }
    if with_music and info.get('has_audio'):
        try:
            from .audio import analyze_music
            mus = analyze_music(path)
            beats = np.array(mus['beats'])
            downs = np.array(mus['downbeats'])
            ct = np.array([t['t'] for t in transitions])
            on_beat = float(np.mean([np.min(np.abs(beats - c)) <= 1.5 / fps for c in ct])) if len(ct) and len(beats) else 0.0
            on_down = float(np.mean([np.min(np.abs(downs - c)) <= 1.5 / fps for c in ct])) if len(ct) and len(downs) else 0.0
            beats_per_cut = (len([b for b in beats if b < dur]) / max(len(ct), 1)) if len(ct) else None
            prof['music'] = {'bpm': mus['bpm'], 'drops': mus['drops']}
            prof['cuts_on_beat'] = _m(round(on_beat, 2))
            prof['cuts_on_downbeat'] = _m(round(on_down, 2))
            prof['beats_per_cut'] = _m(round(beats_per_cut, 2) if beats_per_cut else None)
        except Exception as e:                                     # Ton nicht auswertbar: ehrlich vermerken
            prof['music'] = {'error': str(e)}
    prof['style'] = style_from_reference(prof)
    return prof


def style_from_reference(prof):
    """Stil-Werte (siehe ai/styles.py) aus den Messwerten der Vorlage"""
    v = lambda k, d=0.0: (prof.get(k) or {}).get('value', d) if isinstance(prof.get(k), dict) else d
    mix = v('transition_mix', {}) or {}
    total = max(1, sum(mix.values()))
    bpc = v('beats_per_cut', None)
    s = {
        'shot_beats': float(np.clip(bpc if bpc else v('shot_median', 1.5) * 2.0, 0.5, 16)),
        'zoom': float(np.clip(v('zoom_rate', 0.004) / 0.004 * 0.5, 0.0, 1.0)),
        'shake': float(np.clip(v('shake', 0.0) / 0.01, 0.0, 1.0)),
        'velocity': float(np.clip((v('speed_variation', 1.0) - 1.5) / 4.0, 0.0, 1.0)),
        'motion_blur': float(np.clip(v('motion_blur', 0.0) * 1.5, 0.0, 1.0)),
        'flash': float(np.clip(len(v('flashes', []) or []) / max(1, len(v('cuts', []) or [1])), 0.0, 1.0)),
        'bw': float(v('bw_share', 0.0)),
        'darkness': float(np.clip((55 - v('brightness', 50)) / 35.0, 0.0, 1.0)),
        'saturation': float(np.clip(v('colorfulness', 20) / 40.0, 0.0, 1.5)),
        'warmth': float(np.clip(v('warmth', 0.0) / 10.0, -1.0, 1.0)),
        'vignette': float(np.clip(v('vignette', 0.0) * 2.0, 0.0, 1.0)),
        'transition_weights': {k: round(c / total, 3) for k, c in mix.items()},
    }
    return s
