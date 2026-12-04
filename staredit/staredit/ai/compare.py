"""Vorlage und fertiges Edit mit denselben Messungen vergleichen (Qualitätskontrolle beim Nachbau):
Bewegung an jedem Schnitt, Flackern, Wackler, Unschärfe an Schnitten, Helligkeit je Szene, Schnitt-Timing,
Ton-Synchronität. Beide Videos werden gleichzeitig Bild für Bild gelesen (wenig Speicher, auch für lange Videos)."""
import subprocess

import numpy as np
import cv2

from ..analysis.video import iter_frames, camera_motion
from ..analysis.transfer import sharp_xy


def _audio_env(path, sr=8000, hop=80):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'], capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if len(x) < hop * 10:
        return None
    n = len(x) // hop
    e = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-9)
    on = np.maximum(np.diff(np.log(e)), 0)                     # Einsätze (Schläge)
    return on - on.mean()


def audio_lag(ref, edit, max_ms=500):
    """Versatz des Tons im Edit gegenüber der Vorlage in ms (+ = Edit später); None ohne Ton"""
    a, b = _audio_env(ref), _audio_env(edit)
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = max_ms // 10
    best, lag = -1e9, 0
    for k in range(-m, m + 1):
        v = float(np.dot(a[max(0, -k):n - max(0, k)], b[max(0, k):n - max(0, -k)]))
        if v > best:
            best, lag = v, k
    return lag * 10


def _thumb(f):
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def compare(ref, edit, bounds=None, fps=30, duration=None, image=None, side=256):
    """bounds: Schnittbilder der Vorlage (z. B. aus dem Übertragungsprofil). image: Pfad für ein Vergleichsbild
    (je Schnitt Bilder c-3..c+4, Vorlage oben, Edit unten)."""
    cutset = set(bounds or [])
    keep = {i for c in cutset for i in range(c - 3, c + 5)} if image else set()
    rows = {'r': [], 'e': []}
    thumbs = {'r': {}, 'e': {}}
    prev = {'r': None, 'e': None}
    th_e = []
    for (i, t, fr), (_, _, fe) in zip(iter_frames(ref, fps, side), iter_frames(edit, fps, side)):
        if duration and t >= duration - 1e-6:
            break
        for key, f in (('r', fr), ('e', fe)):
            if f.shape != (side, side, 3) and f.shape[:2] != fr.shape[:2]:
                f = cv2.resize(f, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
            L50 = float(np.median(lab[..., 0])) * 100 / 255
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
            sx, sy = sharp_xy(g)
            mv = (0.0, 0.0, 0.0)
            if prev[key] is not None and i not in cutset and f.mean() >= 8 and prev[key].mean() >= 8:
                dx, dy, z, rot, _ = camera_motion(prev[key], f)
                mv = (dx, dy, float(np.log(max(z, 1e-3))) + rot / 50.0)
            rows[key].append((L50, (sx + sy) / 2, mv[0], mv[1], mv[2]))
            prev[key] = f.copy()
            if i in keep:
                thumbs[key][i] = cv2.resize(f, (96, int(96 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
        th_e.append(_thumb(fe))
    R, E = np.array(rows['r']), np.array(rows['e'])
    n = min(len(R), len(E))
    R, E = R[:n], E[:n]
    b = sorted(c for c in cutset if 0 < c < n)
    rep = {'frames': n}
    # Bewegung an Schnitten
    per_cut = []
    for c in b:
        w = slice(max(1, c - 3), min(n, c + 4))
        mr, me = np.abs(R[w, 2:5]).sum(), np.abs(E[w, 2:5]).sum()
        sr = R[max(0, c - 8):c + 8, 1]
        se = E[max(0, c - 8):c + 8, 1]
        dr = 1 - R[w, 1].min() / max(np.median(sr), 1e-4)
        de = 1 - E[w, 1].min() / max(np.median(se), 1e-4)
        per_cut.append({'frame': c, 't': round(c / float(fps), 2), 'motion_ratio': round(float(me / max(mr, 1e-3)), 2),
                        'blur_ref': round(float(dr), 2), 'blur_edit': round(float(de), 2)})
    rep['cuts'] = per_cut
    if per_cut:
        mrs = np.array([p['motion_ratio'] for p in per_cut])
        rep['motion_ratio_median'] = round(float(np.median(mrs)), 2)
        rep['weak_cuts'] = [p['t'] for p in per_cut if p['motion_ratio'] < 0.5]
        rep['strong_cuts'] = [p['t'] for p in per_cut if p['motion_ratio'] > 2.0]
        rep['blur_mismatch'] = [p['t'] for p in per_cut if abs(p['blur_ref'] - p['blur_edit']) > 0.35]
    # Flackern in ruhigen Bildern (wo die Vorlage selbst keinen Helligkeitssprung hat)
    dLr, dLe = np.abs(np.diff(R[:, 0])), np.abs(np.diff(E[:, 0]))
    calm = [i for i in range(len(dLr)) if dLr[i] < 6 and (i + 1) not in cutset]
    rep['flicker_ref'] = round(float(dLr[calm].mean()), 2) if calm else None
    rep['flicker_edit'] = round(float(dLe[calm].mean()), 2) if calm else None
    # Wackler: Richtungswechsel der Bewegung innerhalb von Szenen

    def flips(M):
        k = 0
        for i in range(2, len(M)):
            if i in cutset or i - 1 in cutset:
                continue
            for j in (2, 3):
                if M[i - 1, j] * M[i, j] < 0 and min(abs(M[i - 1, j]), abs(M[i, j])) > 0.004:
                    k += 1
        return k
    rep['wobble_ref'], rep['wobble_edit'] = flips(R), flips(E)
    # Helligkeit je Szene
    bb = [0] + b + [n]
    dif = [abs(float(np.median(E[a0:a1, 0])) - float(np.median(R[a0:a1, 0]))) for a0, a1 in zip(bb[:-1], bb[1:]) if a1 > a0]
    rep['brightness_diff_median'] = round(float(np.median(dif)), 1) if dif else None
    # Schnitt-Timing: harte Bildwechsel im Edit gegen die Schnitte der Vorlage
    ec = [i for i in range(1, len(th_e)) if float((th_e[i - 1] * th_e[i]).sum()) < 0.5]
    off = [min((abs(c - x) for x in ec), default=99) for c in b]
    rep['cut_timing_frames'] = {'exact': int(sum(1 for o in off if o == 0)), 'within_1': int(sum(1 for o in off if o <= 1)),
                                'missing': int(sum(1 for o in off if o > 3)), 'total': len(b)}
    rep['audio_lag_ms'] = audio_lag(ref, edit)
    if image and b:
        strips = []
        for c in b:
            rr = [thumbs['r'].get(i) for i in range(c - 3, c + 5)]
            ee = [thumbs['e'].get(i) for i in range(c - 3, c + 5)]
            if any(x is None for x in rr + ee):
                continue
            strips += [np.hstack(rr), np.hstack(ee), np.full((4, sum(x.shape[1] for x in rr), 3), 255, np.uint8)]
        if strips:
            cv2.imwrite(image, cv2.cvtColor(np.vstack(strips), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            rep['image'] = image
    return rep


def summary_de(rep):
    """kurze Zusammenfassung auf Deutsch"""
    t = rep.get('cut_timing_frames') or {}
    parts = ['Schnitte genau getroffen: %d von %d' % (t.get('within_1', 0), t.get('total', 0))]
    if rep.get('motion_ratio_median') is not None:
        parts.append('Bewegung an Schnitten %.0f %% der Vorlage (zu schwach bei %d Schnitten)' % (
            100 * rep['motion_ratio_median'], len(rep.get('weak_cuts') or [])))
    if rep.get('flicker_edit') is not None:
        parts.append('Flackern %.1f (Vorlage %.1f)' % (rep['flicker_edit'], rep['flicker_ref']))
    parts.append('Wackler %d (Vorlage %d)' % (rep['wobble_edit'], rep['wobble_ref']))
    if rep.get('brightness_diff_median') is not None:
        parts.append('Helligkeit je Szene ±%.0f' % rep['brightness_diff_median'])
    if rep.get('audio_lag_ms') is not None:
        parts.append('Ton-Versatz %d ms' % rep['audio_lag_ms'])
    return '; '.join(parts)
