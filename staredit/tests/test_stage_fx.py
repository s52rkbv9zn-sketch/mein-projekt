"""Bühnenlicht (stage_light) und Pixel-Schmieren (pixel_smear)."""
import numpy as np

from staredit.effects import base


def _run(name, img, **kw):
    e = base.get(name)
    p = {q.name: q.default for q in e.params}
    p.update(kw)
    if e.kind == 'spatial':
        rgba = np.dstack([img, np.ones(img.shape[:2], np.float32)])
        return e.fn(rgba, p, {'t': 0.0, 'px': 1.0})[..., :3]
    return e.fn(img, p, {'t': 0.0, 'px': 1.0})


def test_buehnenlicht_kern_und_strahlen():
    img = np.full((120, 200, 3), 0.05, np.float32)
    assert np.allclose(_run('stage_light', img, intensity=0.0), img)
    o = _run('stage_light', img, position=[0.5, 0.2], size=0.05, core=0.8, intensity=1.0)
    L = o.mean(axis=2)
    y, x = np.unravel_index(int(np.argmax(L)), L.shape)
    assert abs(x - 100) <= 3 and abs(y - 24) <= 3
    r = _run('stage_light', img, position=[0.5, 0.05], size=0.03, core=0.0, rays=1.5, ray_count=5, ray_dir=90,
             ray_spread=0.3, ray_length=1.0, intensity=1.0).mean(axis=2)
    assert r[90, 95:105].mean() > r[5, 5:15].mean() + 0.05            # Strahlen nach unten, nicht seitlich oben


def test_pixel_schmieren_richtung():
    img = np.zeros((60, 80, 3), np.float32)
    img[30, 20] = 1.0
    assert np.allclose(_run('pixel_smear', img, amount=0.0), img)
    o = _run('pixel_smear', img, amount=1.0, length=30.0, angle=0.0, band=4.0, variation=0.0).mean(axis=2)
    assert o[30, 35] > 0.3 and o[30, 10] < 0.01                         # Spur nach rechts
    o = _run('pixel_smear', img, amount=1.0, length=20.0, angle=90.0, band=4.0, variation=0.0).mean(axis=2)
    assert o[42, 20] > 0.3 and o[20, 20] < 0.01                         # Spur nach unten


def test_pixel_schmieren_startlinie():
    img = np.zeros((60, 80, 3), np.float32)
    img[10, 20] = 1.0                                                   # oben: vor der Startlinie
    img[40, 20] = 1.0                                                   # unten: dahinter
    o = _run('pixel_smear', img, amount=1.0, length=20.0, angle=90.0, band=4.0, variation=0.0, start=0.5).mean(axis=2)
    assert o[14, 20] < 0.01 and o[10, 20] > 0.9                         # oben sauber
    assert o[48, 20] > 0.3                                              # unten gestreckt
