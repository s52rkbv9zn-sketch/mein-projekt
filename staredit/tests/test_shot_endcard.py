"""Gleiche Aufnahme hinter einem Zoom-/Dreh-Übergang erkennen (Merkmalsvergleich, feste Einblendungen zählen nicht)
und Endkarten (Logo auf Schwarz) am Schluss einer Vorlage finden."""
import subprocess

import cv2
import numpy as np

from staredit.analysis.transfer import OverlayMask, feature_match, drop_effect_cuts
from staredit.media import end_card


def _scene(seed, n=256):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((n, n)) * 255).astype(np.uint8), (0, 0), 2.0)
    for _ in range(40):
        x, y, r = rng.integers(10, n - 10, 3)
        cv2.circle(img, (int(x), int(y)), int(r % 20 + 3), int(rng.integers(0, 255)), -1)
    return img


def _zoom_rot(img, s, a):
    n = img.shape[0]
    M = cv2.getRotationMatrix2D((n / 2, n / 2), a, s)
    return cv2.warpAffine(img, M, (n, n), borderMode=cv2.BORDER_REFLECT)


def test_feature_match_same_shot_after_zoom_and_rotation():
    a = _scene(1)
    same = feature_match(a, _zoom_rot(a, 1.2, 7))
    other = feature_match(a, _zoom_rot(_scene(2), 1.2, 7))
    assert same >= 20 and other < 10


def test_overlay_is_ignored():
    logo = np.zeros((256, 256), np.uint8)
    cv2.putText(logo, 'LOGO', (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 3)
    ov = OverlayMask()
    for k in range(20):                                          # bewegter Inhalt, festes Zeichen
        f = _zoom_rot(_scene(10 + k), 1.0, k)
        f[logo > 0] = 255
        ov.add(f)
    m = ov.mask()
    assert m is not None and (m[logo > 0] == 0).mean() > 0.9 and (m == 255).mean() > 0.8
    a, b = _scene(3), _scene(4)
    a[logo > 0] = 255
    b[logo > 0] = 255
    assert feature_match(a, b, m) < 10                           # nur das Zeichen gleich -> keine gleiche Aufnahme


def test_drop_effect_cuts_uses_feature_check():
    eqs = [np.zeros((40, 40), np.float32) for _ in range(30)]
    rng = np.random.default_rng(0)
    base = rng.random((40, 40)).astype(np.float32)
    for i in range(30):
        eqs[i] = base + 0.9 * rng.random((40, 40)).astype(np.float32)   # ähnlich, aber unter der festen Grenze
    flags = [False] * 30
    keep, dropped = drop_effect_cuts([15], eqs, flags, flags, low=-1.0, verify=lambda b, a: 50)
    assert dropped == [15] and keep == []
    keep, dropped = drop_effect_cuts([15], eqs, flags, flags, low=-1.0, verify=lambda b, a: 3)
    assert keep == [15]


def test_end_card(tmp_path):
    v = tmp_path / 'v.mp4'
    # 3 s helles Testbild, dann 1 s fast schwarz mit kleinem Logo
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=320x320:rate=30:duration=3', '-f', 'lavfi', '-i',
                    'color=c=black:size=320x320:rate=30:duration=1', '-filter_complex',
                    '[1]drawbox=x=140:y=140:w=40:h=40:color=purple:t=fill[e];[0][e]concat=n=2:v=1[o]', '-map', '[o]',
                    '-pix_fmt', 'yuv420p', str(v)], check=True)
    assert abs(end_card(str(v)) - 3.0) < 0.04
    w = tmp_path / 'w.mp4'                                       # langsames Ausblenden: keine Endkarte
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=320x320:rate=30:duration=4', '-vf',
                    'fade=t=out:st=2:d=1.5', '-pix_fmt', 'yuv420p', str(w)], check=True)
    assert end_card(str(w)) is None
