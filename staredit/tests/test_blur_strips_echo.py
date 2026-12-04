"""Übergänge aus Vorlagen erkennen: Art der Verwischung (Wisch, Zoom, Wirbel), 3D-Streifen, Zoom-Echo – jeweils
künstlich erzeugt und wiedererkannt (Erzeugen und Erkennen müssen zueinander passen)."""
import numpy as np
import cv2

from staredit.effects.smear import smear
from staredit.effects.reference import render_strips, echo_layer, kind_blur_to
from staredit.analysis.blurkind import blur_kind
from staredit.analysis.strips import strip_info, find_strips
from staredit.analysis.echo import fit_echo, small_gray


def _texture(seed=0, side=256):
    """Zeichnung in alle Richtungen (wie Haare, Kleidung, Hintergrund)"""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((side, side)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5) * 0.6 + cv2.GaussianBlur(g, (0, 0), 4.0) * 1.5
    g = (g - g.min()) / (g.max() - g.min())
    return np.repeat(g[..., None], 3, axis=2).astype(np.float32)


def _energy(img, sl):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float((gx[sl] ** 2).mean()), float((gy[sl] ** 2).mean())


def _ratios(img, ref, sl):
    (ex, ey), (ax, ay) = _energy(img, sl), _energy(ref, sl)
    return ex / ax, ey / ay


def test_smear_kernels_follow_their_direction():
    A = _texture()
    whole = np.s_[16:-16, 16:-16]
    rx, ry = _ratios(smear(A, 'linear', 16, angle=0.0), A, whole)
    assert rx < 0.5 * ry                                   # waagerechter Wisch: senkrechte Kanten verschwinden
    right, top = np.s_[100:156, 196:246], np.s_[10:60, 100:156]
    sp = smear(A, 'spin', 24)                              # Wirbel: rechts senkrecht verwischt, oben waagerecht
    rx, ry = _ratios(sp, A, right)
    assert ry < 0.6 * rx
    rx, ry = _ratios(sp, A, top)
    assert rx < 0.6 * ry
    zm = smear(A, 'zoom', 24)                              # Zoom: strahlenförmig (rechts waagerecht verwischt)
    rx, ry = _ratios(zm, A, right)
    assert rx < 0.6 * ry
    for out in (sp, zm, smear(A, 'spiral', 24, angle=45.0)):
        assert out.shape == A.shape and np.isfinite(out).all()
        assert abs(float(out.mean()) - float(A.mean())) < 0.02      # keine dunklen Ränder


def test_blur_kind_recognises_the_kind():
    A = _texture(1)
    for kind, kw, L in (('linear', {'angle': 30.0}, 14.0), ('spin', {}, 16.0), ('zoom', {}, 16.0)):
        F = smear(A, kind, L, **kw)
        r = blur_kind(F, A)
        assert r['kind'] == kind, (kind, r)
        if kind == 'linear':
            assert abs((r['angle'] - 30.0 + 90.0) % 180.0 - 90.0) < 15.0, r
        else:
            assert abs(r['cx'] - 0.5) <= 0.1 and abs(r['cy'] - 0.5) <= 0.1, r
        assert 0.4 < r['length'] * 256 / L < 2.5, r                # Stärke wie erzeugt
    r = blur_kind(cv2.GaussianBlur(A, (0, 0), 3.0), A)
    assert r['kind'] == 'gauss', r


def test_kind_blur_reaches_relative_sharpness():
    """Wiedergabe: gemessene Länge + Sicherheitsnetz auf die relative Schärfe der Vorlage (nie schärfer machen)"""
    from staredit.effects.reference import _sharp
    A = _texture(4)
    rgba = np.concatenate([A, np.ones(A.shape[:2] + (1,), np.float32)], axis=2)
    s0 = _sharp(rgba)
    for kind in ('spin', 'zoom', 'linear'):
        out = kind_blur_to(A, 0.4, 0.4, s0, kind, 0.0)              # ohne Messung: Länge automatisch
        s = _sharp(np.concatenate([out, rgba[..., 3:]], axis=2))
        assert min(s[0] / s0[0], s[1] / s0[1]) < 0.6, (kind, s, s0)
        assert np.isfinite(out).all()


def _strip_quads(i):
    """Streifen kippen nacheinander: schmaler, ferne Seite kürzer, nahe Seite über den Bildrand"""
    q = []
    for k in range(3):
        c = (k + 0.5) / 3
        w = (1.0 / 3) * (0.9 - 0.1 * i - 0.04 * k)
        t = 0.03 + 0.02 * i + 0.01 * k
        q.append([round(c - w / 2, 4), round(t, 4), round(c + w / 2, 4), round(-t, 4)])
    return q


def test_strips_render_and_detect():
    A = _texture(2) * 0.8 + 0.2
    infos, truth = [], []
    for i in range(6):
        out, mask = render_strips(A, 3, _strip_quads(i))
        assert mask.max() > 0.99 and mask.min() < 0.01
        L = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0]
        infos.append(strip_info(L))
        truth.append(_strip_quads(i))
    infos = [None, None] + infos + [None, None]                     # davor und danach volles Bild
    found = find_strips(infos, A.shape[1])
    assert sorted(found) == list(range(2, 8))
    for i in range(6):
        st = found[i + 2]
        assert st['n'] == 3
        for q, t in zip(st['q'], truth[i]):
            assert q is not None
            assert abs(q[0] - t[0]) < 0.015 and abs(q[2] - t[2]) < 0.015, (i, q, t)
            assert abs(q[1] - t[1]) < 0.02 and abs(q[3] - t[3]) < 0.02, (i, q, t)


def test_dark_content_is_not_strips():
    """dunkle Bühne mit hellen Lichtkegeln an wechselnden Stellen: kein Streifen-Übergang"""
    rng = np.random.default_rng(5)
    infos = []
    for i in range(8):
        L = np.zeros((128, 128), np.float32)
        for _ in range(2):
            x = int(rng.integers(5, 110))
            L[:, x:x + int(rng.integers(6, 30))] = 50.0
        infos.append(strip_info(L))
    assert find_strips(infos, 128) == {}


def test_echo_fit_finds_the_copy():
    A = _texture(3)
    F = echo_layer(A, 1.5, 0.03, -0.02, 0.6)
    gain, base, prm = fit_echo(small_gray(F), small_gray(A))
    assert gain > 0.05, (gain, prm)
    z, dx, dy, a = prm
    assert abs(z - 1.5) < 0.08 and abs(dx - 0.03) < 0.02 and abs(dy + 0.02) < 0.02 and abs(a - 0.6) < 0.15, prm
    gain0, _, _ = fit_echo(small_gray(A), small_gray(A))             # ohne Echo: nichts zu gewinnen
    assert gain0 < 0.02
