"""Kreisblende und Schwarz-Weiß-Verlauf aus Vorlagen (Vermessung und Übertragung)."""
import numpy as np
import cv2

from staredit.analysis.transfer import find_circle, keep_circle_runs, color_ramp, BW_SPREAD
from staredit.effects.reference import map_tone, circle_alpha, bw_amount, ref_bars


def _scene(W=256, H=256, seed=0):
    """bunter Bildinhalt (L etwa 30-80), kein reines Schwarz"""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.uniform(80, 220, (8, 8, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(base, 60, 235).astype(np.uint8)


def _L(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0]


def test_find_circle_disc_and_window():
    img = _scene()
    disc = img.copy()
    cv2.circle(disc, (128, 128), 50, (0, 0, 0), -1)
    c = find_circle(_L(disc))
    assert c is not None and c[3] == 1 and abs(c[2] - 50 / 256) < 0.02 and abs(c[0] - 0.5) < 0.02
    win = np.zeros_like(img)
    m = np.zeros((256, 256), np.uint8)
    cv2.circle(m, (128, 128), 90, 1, -1)
    win[m > 0] = img[m > 0]
    c = find_circle(_L(win))
    assert c is not None and c[3] == 0 and abs(c[2] - 90 / 256) < 0.02
    assert find_circle(_L(img)) is None                       # ohne Schwarz kein Kreis


def test_circle_runs_need_growth_and_size():
    grow = [[0.5, 0.5, r, 1] for r in (0.05, 0.12, 0.22, 0.31)]
    assert all(c is not None for c in keep_circle_runs([None] + grow + [None])[1:5])
    static = [[0.3, 0.8, 0.05, 1]] * 6                       # stehende kleine runde Fläche (z. B. Kleidung)
    assert all(c is None for c in keep_circle_runs(static))
    pulse = [[0.5, 0.5, r, 0] for r in (0.15, 0.25, 0.32, 0.2, 0.03, 0.2)]   # pulsierendes Logo auf Schwarz
    assert all(c is None for c in keep_circle_runs(pulse))


def test_bw_reference_desaturates_fully():
    rgb = _scene().astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    own_chroma = float(np.hypot(lab[..., 1], lab[..., 2]).mean())
    ref_bw = [2.0, 20.0, 45.0, 65.0, 78.0, -0.5, 1.8, -0.2, 0.9]       # S/W-Bild (Rest = Kompressionsrauschen)
    assert bw_amount(ref_bw) == 1.0
    out = map_tone(rgb, ref_bw, 0.0, False, None)
    lab2 = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2LAB)
    assert float(np.hypot(lab2[..., 1] - (-0.5), lab2[..., 2] - (-0.2)).mean()) < 0.05 * own_chroma + 0.6
    ref_col = [2.0, 20.0, 45.0, 65.0, 78.0, 1.0, 9.0, 0.0, 4.0]
    assert bw_amount(ref_col) == 0.0
    out = map_tone(rgb, ref_col, 0.0, False, None)
    lab3 = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2LAB)
    assert float(np.hypot(lab3[..., 1], lab3[..., 2]).mean()) > 0.3 * own_chroma


def test_color_ramp_keeps_fade():
    rows = []
    for k in range(12):                                         # 4 Bilder S/W, dann Übergang in Farbe
        s = 1.4 if k < 4 else min(6.0, 1.4 + (k - 3) * 1.2)
        rows.append([2, 20, 40 + k, 60, 80, 0.5, s, 0.0, s / 2])
    tone = np.array(rows, np.float64)
    r = color_ramp(tone, list(range(12)))
    assert r is not None
    assert r[1][6] + r[1][8] < BW_SPREAD and r[11][6] + r[11][8] > 7
    flat = np.array([[2, 20, 50, 60, 80, 0.5, 8.0, 0.0, 4.0]] * 12, np.float64)
    assert color_ramp(flat, list(range(12))) is None


def test_ref_bars_circle_mask_and_shared_state():
    W = H = 128
    rgba = np.ones((H, W, 4), np.float32)
    fs = {}
    out = ref_bars(rgba, {'grid': None, 'circle': [0.5, 0.5, 0.25, 0], 'soft': 1.0}, {'frame_shared': fs})
    assert out[0, 0, :3].max() < 0.05 and out[64, 64, :3].min() > 0.95   # außen schwarz, innen Bild
    assert fs['ref_mask'].shape == (H, W) and fs['ref_grid'] is not None
    a = circle_alpha([0.5, 0.5, 0.25, 1], W, H)
    assert a[64, 64] > 0.95 and a[0, 0] < 0.05


def test_map_tone_lift_spread_hellt_dunkle_clips_auf():
    """lift/spread: dunkler Clip, viel hellere Vorlage -> deutlich heller als mit den Standardwerten, Weiß gedeckelt"""
    import numpy as np
    from staredit.effects.reference import map_tone, tone_of
    rng = np.random.RandomState(0)
    img = np.clip(rng.gamma(2.0, 0.08, (64, 64, 3)), 0, 1).astype(np.float32)
    own = tone_of(img)
    ref = [5.0, 35.0, 60.0, 80.0, 95.0, 0.0, 6.0, 0.0, 6.0]
    std = map_tone(img, ref, 0.0, False, own)
    up = map_tone(img, ref, 0.0, False, own, darken=-2.0, lift=25.0, spread=1.6)
    assert up.mean() > std.mean() + 0.03
    assert tone_of(up)[4] <= 93.0
