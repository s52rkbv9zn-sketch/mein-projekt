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


def test_buehnenlicht_rauch_und_funkelstern():
    img = np.full((120, 200, 3), 0.03, np.float32)
    base = _run('stage_light', img, position=[0.5, 0.5], size=0.08, core=0.6, rays=1.0, ray_count=5, ray_dir=90.0)
    rauch = _run('stage_light', img, position=[0.5, 0.5], size=0.08, core=0.6, rays=1.0, ray_count=5, ray_dir=90.0, smoke=0.8)
    assert abs(float(rauch[60, 100].mean()) - float(base[60, 100].mean())) < 0.05      # Kern bleibt
    assert float(np.abs(rauch - base).mean()) > 0.005                                    # Schwaden im Schein
    kreuz = _run('stage_light', img, position=[0.5, 0.5], size=0.05, star=1.0, star_points=4)
    funkel = _run('stage_light', img, position=[0.5, 0.5], size=0.05, star=1.0, star_points=14, star_random=0.8)
    assert float(np.abs(funkel - kreuz).mean()) > 0.002


def test_rauch_vom_licht_angestrahlt():
    img = np.zeros((120, 200, 3), np.float32)
    img[50:70, 140:160] = 1.0                                           # helles Licht rechts
    assert np.allclose(_run('smoke', img, amount=0.0), img)
    o = _run('smoke', img, amount=1.5, density=0.6, scale=60.0, ambient=0.0, lit=3.0, light_radius=30.0, detail=0.0)
    near, far = o[30:90, 110:190].mean(), o[30:90, 5:60].mean()
    assert near > far + 0.03 and far < 0.02                             # Schwaden nur, wo Licht hinkommt
    o2 = _run('smoke', img, amount=1.5, density=0.6, scale=60.0, ambient=0.0, lit=3.0, light_radius=30.0, detail=0.0)
    assert np.allclose(o, o2)                                           # gleiche Zeit = gleiches Bild
    tex = o[20:100, 100:200].mean(axis=2)
    assert tex.std() > 0.02                                             # Struktur, keine glatte Fläche
    dim = np.full((120, 200, 3), 0.3, np.float32)                       # Schwelle: graue Flächen strahlen nicht
    assert _run('smoke', dim, amount=1.5, ambient=0.0, lit=3.0, threshold=0.5).mean() < 0.31


def test_ueberblenden_ineinander():
    from staredit import transitions
    A = np.zeros((40, 60, 4), np.float32)
    A[:, :30, :3] = 0.9
    A[..., 3] = 1
    B = np.zeros((40, 60, 4), np.float32)
    B[:, 30:, :3] = 0.9
    B[..., 3] = 1
    mid = transitions.apply({'type': 'dissolve', 'curve': 'linear', 'params': {'mode': 'screen'}}, A, B, 0.5, {})
    assert mid[:, :30, 0].mean() > 0.7 and mid[:, 30:, 0].mean() > 0.7  # beide Bilder in der Mitte voll sichtbar
    plain = transitions.apply({'type': 'dissolve', 'curve': 'linear'}, A, B, 0.5, {})
    assert abs(plain[:, :30, 0].mean() - 0.45) < 0.02
    end = transitions.apply({'type': 'dissolve', 'params': {'mode': 'screen'}}, A, B, 1.0, {})
    assert np.allclose(end, B)
