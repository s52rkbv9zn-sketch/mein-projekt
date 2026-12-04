"""Bauplan: Übergänge mit allen Bestandteilen, Effekte in Szenen, Kamera-Keyframes mit Kurven, Taktlage."""
import numpy as np

from staredit import blueprint as bpm


def _prof():
    n, fps = 60, 30.0
    cam = [[0.0, 0.0, 1.0, 0.0, 0.0]] + [[0.002, 0.0, 1.004, 0.0, 0.002]] * 29 + [[0.0, 0.0, 1.0, 0.0, 0.0]] * 30
    tone = [[5, 30, 50, 70, 95, 0, 6, 0, 6]] * n
    tone[29] = [80, 90, 95, 98, 100, 0, 3, 0, 3]                   # Weißblitz direkt vor dem Schnitt
    rel = [[1.0, 1.0]] * n
    for i in (28, 29, 30):
        rel[i] = [0.3, 0.9]                                       # waagerechte Wisch-Unschärfe
    fx = [0.0] * n
    fx[29] = 1.0
    rgb = [[0.0, 0.0]] * n
    rgb[45] = [4.0, 0.0]                                          # RGB-Split mitten in Szene 2 (kein Schnitt)
    return {'fps': fps, 'n': n, 'size': [256, 256], 'bounds': [0, 30, 60], 'cam': cam, 'tone': tone, 'rel': rel, 'fx': fx,
            'dark': [False] * n, 'flat': [False] * n, 'rgb': rgb, 'blur_kind': {'29': ['linear', 0.0, 0.5, 0.5, 0.2, 0.01]},
            'dissolves': {}, 'speed': [1.0, 1.0]}


def test_blueprint_transition_parts_effects_and_rhythm():
    beats = [i * 0.5 for i in range(6)]
    bp = bpm.blueprint(_prof(), beats=beats)
    assert len(bp['szenen']) == 2 and len(bp['übergänge']) == 1
    tr = bp['übergänge'][0]
    arts = [p['art'] for p in tr['bestandteile']]
    assert 'flash' in arts and 'blur:linear' in arts
    assert tr['takt'] == 'auf dem Schlag'                          # Schnitt bei 1,0 s, Schläge alle 0,5 s
    assert [e['art'] for e in bp['effekte']] == ['rgb'] and abs(bp['effekte'][0]['von'] - 1.5) < 1e-6
    cam = bp['szenen'][0]['kamera']
    assert cam['bewegt'] and len(cam['keyframes']) >= 2
    txt = bpm.text(bp)
    assert 'Weißblitz' in txt and 'Wisch-Unschärfe' in txt and 'RGB-Split' in txt and '◆' in txt
