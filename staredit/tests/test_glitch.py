import numpy as np
import cv2

from staredit.analysis import glitch as G


def _texture(seed=0, h=256, w=256):
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.uniform(0, 255, (24, 24, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(base + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)


def test_streifen_und_teilung_werden_gemessen_und_uebertragen():
    src = _texture(1)
    f = src.copy()
    f[60:100] = np.roll(src[60:100], 40, axis=1)          # Streifen nach rechts
    f[140:170] = np.roll(src[140:170], -30, axis=1)       # Streifen nach links
    f[200:] = 0                                           # untere Teilung schwarz
    r, _, _ = G.measure(f, src)
    assert r is not None and r['kind'] == 'streifen'
    rows = np.array(r['rows']) * 256
    assert abs(np.median(rows[65:95]) - 40) <= 3 and abs(np.median(rows[145:165]) + 30) <= 3
    assert abs(np.median(rows[10:50])) < 1
    assert r['black'] and abs(r['black'][0][0] - 200 / 256) < 0.02
    # Übertragen auf ein anderes Bild: gleiche Zeilen verschoben/schwarz
    own = _texture(7, 512, 512).astype(np.float32) / 255
    out = G.apply(own, r)
    assert out[450:].max() == 0.0
    assert np.abs(out[140:180, 100:] - own[140:180, 20:432]).mean() < 0.02     # Streifen um 80 px (bei 512) versetzt


def test_welle_und_keine_falschen_treffer():
    src = _texture(2)
    y = np.arange(256)
    sh = (6 * np.sin(2 * np.pi * y / 10.0)).astype(int)
    f = np.stack([np.roll(src[k], sh[k], axis=0) for k in y])
    r, _, _ = G.measure(f, src)
    assert r is not None and r['kind'] == 'welle'
    # normales Bild mit leichter Bewegung: kein Effekt
    moved = np.roll(src, 3, axis=1)
    assert G.measure(moved, src)[0] is None


def test_scan_findet_effektbilder_in_einer_folge():
    frames = [np.roll(_texture(3), 2 * i, axis=1) for i in range(12)]
    gl = frames[6].copy()
    gl[80:130] = np.roll(gl[80:130], 60, axis=1)
    gl[170:200] = np.roll(gl[170:200], -50, axis=1)
    frames[6] = gl
    res = G.scan(enumerate(frames), [0, 12], 12)
    assert list(res) == [6] and res[6]['kind'] == 'streifen'
