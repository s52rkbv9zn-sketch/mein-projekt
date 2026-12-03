"""Effektbibliothek aus Vorlagen: jeder Übergang einer analysierten Vorlage wird als eigenes Preset gespeichert
(Kamerabewegung, Unschärfe je Richtung, Blitz/Schwarzbild, geteiltes Bild, RGB-Glitch – Bild für Bild um den Schnitt)
und kann danach an jedem beliebigen Schnitt eines Projekts angewendet werden. Die Bibliothek wächst mit jeder Vorlage."""
import json
import os
import re

import numpy as np
import cv2

from .reftransfer import RefTransfer

DIR = os.path.join('presets', 'transitions')


def _active(prof, i, base_q50):
    cam = prof['cam'][i]
    move = abs(cam[0]) + abs(cam[1]) + abs(np.log(max(cam[2], 1e-3))) + abs(cam[3]) / 50.0
    rel = min(prof['rel'][i])
    dl = abs(prof['tone'][i][2] - base_q50)
    rgb = abs(prof['rgb'][i][0]) + abs(prof['rgb'][i][1]) if prof.get('rgb') else 0.0
    return (move > 0.006 or rel < 0.85 or prof['dark'][i] or dl > 15 or str(i) in (prof.get('bars') or {}) or rgb > 0
            or str(i) in (prof.get('glitch') or {}) or str(i) in (prof.get('strips') or {}) or str(i) in (prof.get('echo') or {}))


KIND_LABELS = {'spin': 'Wirbel', 'zoom': 'Zoom-Unschärfe', 'spiral': 'Spirale', 'linear': 'Wisch'}


def extra_labels(frames):
    """Bezeichnungen für Unschärfe-Art, 3D-Streifen und Echo"""
    lab = []
    for kind, label in KIND_LABELS.items():
        if any((f.get('kind') or [None])[0] == kind and min(f['rel']) < 0.75 for f in frames):
            lab.append(label)
    if any(f.get('strips') for f in frames):
        lab.append('3D-Streifen')
    if any(f.get('echo') for f in frames):
        lab.append('Echo')
    return lab


def extract(prof, prefix, max_side=8):
    """Übergänge einer Vorlage (Übertragungsprofil) als Presets: je Schnitt das Fenster der aktiven Bilder davor und
    danach (höchstens max_side Bilder je Seite)."""
    b = prof['bounds']
    out = []
    for k, c in enumerate(b[1:-1]):
        a_scene, z_scene = b[k], b[k + 2]
        base_a = float(np.median([prof['tone'][i][2] for i in range(a_scene, c)] or [50]))
        base_b = float(np.median([prof['tone'][i][2] for i in range(c, z_scene)] or [50]))
        lo = c
        while lo - 1 >= max(a_scene, c - max_side) and (_active(prof, lo - 1, base_a) or (lo - 2 >= a_scene and _active(prof, lo - 2, base_a))):
            lo -= 1
        hi = c
        while hi < min(z_scene, c + max_side) and (_active(prof, hi, base_b) or (hi + 1 < z_scene and _active(prof, hi + 1, base_b))):
            hi += 1
        lo, hi = min(lo, c - 2), max(hi, c + 2)
        lo, hi = max(lo, a_scene), min(hi, z_scene)
        frames = []
        for i in range(lo, hi):
            base = base_a if i < c else base_b
            frames.append({'d': i - c, 'cam': [round(float(v), 5) for v in prof['cam'][i][:4]] if i != c else [0.0, 0.0, 1.0, 0.0],
                           'rel': [round(float(v), 3) for v in prof['rel'][i]], 'dark': bool(prof['dark'][i]),
                           'dL': round(float(prof['tone'][i][2] - base), 2) if prof['fx'][i] >= 0.5 else 0.0,
                           'bars': (prof.get('bars') or {}).get(str(i)), 'rgb': (prof.get('rgb') or [[0, 0]] * prof['n'])[i],
                           'glitch': (prof.get('glitch') or {}).get(str(i)), 'kind': (prof.get('blur_kind') or {}).get(str(i)),
                           'strips': (prof.get('strips') or {}).get(str(i)), 'echo': (prof.get('echo') or {}).get(str(i))})
        labels = []
        mv = max(abs(f['cam'][0]) + abs(f['cam'][1]) for f in frames)
        zm = max(abs(np.log(max(f['cam'][2], 1e-3))) for f in frames)
        if mv > 0.04:
            labels.append('Wischer')
        if zm > 0.025:
            labels.append('Zoom-Stoß')
        if max(abs(f['cam'][3]) for f in frames) > 2:
            labels.append('Drehung')
        if any(f['dL'] > 15 for f in frames):
            labels.append('Blitz')
        if any(f['dark'] for f in frames):
            labels.append('Schwarzbild')
        if any(f['bars'] for f in frames):
            labels.append('geteilt')
        if min(min(f['rel']) for f in frames) < 0.6:
            labels.append('Unschärfe')
        if any(abs(f['rgb'][0]) + abs(f['rgb'][1]) > 0 for f in frames):
            labels.append('Glitch')
        for kind, label in (('streifen', 'Streifen'), ('welle', 'Welle'), ('teilung', 'Teilung')):
            if any((f.get('glitch') or {}).get('kind') == kind for f in frames):
                labels.append(label)
        labels += extra_labels(frames)
        if not labels:
            continue                                               # harter Schnitt ohne Effekt: kein eigenes Preset
        out.append({'name': '%s #%02d (%s)' % (prefix, k + 1, ', '.join(labels)), 'labels': labels, 'fps': prof['fps'],
                    'size': prof.get('size') or [256, 256], 'frames': frames, 'source_cut': c})
    return out


def _slug(name):
    return re.sub(r'[^\w\-]+', '_', name).strip('_')[:80]


def save(lib_root, presets):
    d = os.path.join(lib_root, DIR)
    os.makedirs(d, exist_ok=True)
    for p in presets:
        with open(os.path.join(d, _slug(p['name']) + '.json'), 'w', encoding='utf-8') as f:
            json.dump(p, f)
    return [p['name'] for p in presets]


def list_presets(lib_root):
    d = os.path.join(lib_root, DIR)
    if not os.path.isdir(d):
        return []
    out = []
    for fn in sorted(os.listdir(d)):
        if fn.endswith('.json'):
            with open(os.path.join(d, fn), encoding='utf-8') as f:
                p = json.load(f)
            out.append({'name': p['name'], 'labels': p.get('labels', []), 'frames': len(p['frames'])})
    return out


def load(lib_root, name):
    path = os.path.join(lib_root, DIR, _slug(name) + '.json')
    if not os.path.exists(path):
        raise KeyError('Übergangs-Preset %r nicht gefunden' % name)
    with open(path, encoding='utf-8') as f:
        return json.load(f)


class PresetTransfer(RefTransfer):
    """wendet ein Übergangs-Preset um einen Schnitt an: Bild d (relativ zum Schnitt) -> Bewegung, Unschärfe, Licht"""

    def __init__(self, preset, W, H):
        fr = preset['frames']
        n = len(fr)
        cut = next((j for j, f in enumerate(fr) if f['d'] == 0), n)
        bounds = [0] + ([cut] if 0 < cut < n else []) + [n]
        prof = {'fps': preset.get('fps', 30), 'n': n, 'size': preset.get('size') or [256, 256], 'bounds': bounds,
                'cam': [f['cam'] for f in fr], 'rel': [f['rel'] for f in fr], 'dark': [f['dark'] for f in fr],
                'bars': {str(j): f['bars'] for j, f in enumerate(fr) if f.get('bars')}, 'rgb': [f['rgb'] for f in fr],
                'glitch': {str(j): f['glitch'] for j, f in enumerate(fr) if f.get('glitch')},
                'blur_kind': {str(j): f['kind'] for j, f in enumerate(fr) if f.get('kind')},
                'strips': {str(j): f['strips'] for j, f in enumerate(fr) if f.get('strips')},
                'echo': {str(j): f['echo'] for j, f in enumerate(fr) if f.get('echo')},
                'tone': [[0, 25, 50, 75, 100, 0, 1, 0, 1]] * n, 'fx': [1.0 if (f['dark'] or abs(f['dL']) > 0) else 0.0 for f in fr]}
        super().__init__(prof, W, H)
        self.dL = [f['dL'] for f in fr]
        self.d0 = fr[0]['d']

    def window(self):
        """Zeitfenster relativ zum Schnitt in Sekunden"""
        return self.d0 / float(self.p['fps']), (self.d0 + self.p['n']) / float(self.p['fps'])

    def apply_at(self, img, dt):
        """dt: Zeit relativ zum Schnitt"""
        return self.apply(img, dt - self.d0 / float(self.p['fps']))

    def _color(self, img, ref, fx, dark, own=None):
        i = self._cur
        if dark:
            return img * 0.03
        dl = self.dL[i]
        if abs(dl) < 1:
            return img
        lab = cv2.cvtColor(np.ascontiguousarray(img.astype(np.float32)), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        if dl > 0:                                                  # Blitz: aufhellen, Zeichnung bleibt sichtbar
            k = min(1.0, dl / 60.0)
            lab[..., 0] = np.clip(L + (100 - L) * k * 0.85, 0, 100)
        else:
            lab[..., 0] = np.clip(L * max(0.1, 1 + dl / 60.0), 0, 100)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def apply(self, img, T):
        self._cur = self.index(T)
        return super().apply(img, T)
