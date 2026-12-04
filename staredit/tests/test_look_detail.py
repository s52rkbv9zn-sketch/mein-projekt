"""Farb-Look der Vorlage mit Hautschutz (ref_tone follow) und Klarheit wie die Vorlage (ref_detail, Abgleich)"""
import numpy as np
import cv2

from staredit.effects.reference import map_tone, tone_of, look_chroma, skin_weight, detail_bands
from staredit.effects import base as fxb


def _lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.float32)), cv2.COLOR_RGB2LAB)


def _stage(W=128, H=128):
    """lila Bühnenlicht als Hintergrund, Hautfläche in der Mitte, dunkle Haare oben"""
    img = np.zeros((H, W, 3), np.float32)
    img[...] = (0.55, 0.35, 0.85)                       # lila
    img[40:100, 40:90] = (0.85, 0.65, 0.55)             # Haut
    img[20:40, 40:90] = (0.08, 0.07, 0.08)              # Haare
    rng = np.random.RandomState(1)
    return np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1).astype(np.float32)


def test_follow_nimmt_farbstich_der_vorlage_haut_bleibt():
    img = _stage()
    own = tone_of(img)
    ref = [3.0, 25.0, 55.0, 75.0, 92.0, 3.0, 8.0, 0.0, 6.0]     # kühl-neutrale Vorlage
    half = _lab(map_tone(img, ref, 0.0, False, own, follow=0.5))
    full = _lab(map_tone(img, ref, 0.0, False, own, follow=1.0))
    src = _lab(img)
    bg = (slice(100, 128), slice(0, 30))
    skin = (slice(55, 85), slice(50, 80))
    hair = (slice(24, 36), slice(50, 80))
    c = lambda lab, r: float(np.hypot(lab[r][..., 1].mean(), lab[r][..., 2].mean()))
    assert c(full, bg) < 0.6 * c(src, bg)                       # Lila deutlich weniger
    assert c(full, bg) < c(half, bg)
    h_src = np.degrees(np.arctan2(src[skin][..., 2].mean(), src[skin][..., 1].mean()))
    h_full = np.degrees(np.arctan2(full[skin][..., 2].mean(), full[skin][..., 1].mean()))
    assert abs(h_full - h_src) < 8.0                             # Hautton bleibt
    assert c(full, hair) < 6.0                                   # Haare werden nicht bunt


def test_skin_weight_haut_hoch_lila_niedrig():
    lab = _lab(_stage())
    w = skin_weight(lab[..., 1], lab[..., 2])
    assert w[60:80, 55:75].mean() > 0.6
    assert w[105:125, 5:25].mean() < 0.1


def test_ref_detail_schaerft_nur_helligkeit_und_ist_neutral_bei_1():
    rng = np.random.RandomState(0)
    img = 0.3 + 0.4 * cv2.GaussianBlur(rng.rand(540, 540, 3).astype(np.float32), (0, 0), 3.0) * 4.0
    fx = fxb.REGISTRY['ref_detail']
    same = fx.fn(img, {'fine': 1.0, 'mid': 1.0, 'limit': 10.0}, {})
    assert np.abs(same - img).max() < 1e-6
    out = fx.fn(img, {'fine': 1.8, 'mid': 1.6, 'limit': 10.0}, {})
    L0, L1 = _lab(img)[..., 0], _lab(np.clip(out, 0, 1))[..., 0]
    f0, m0, _ = detail_bands(L0, 540)
    f1, m1, _ = detail_bands(L1, 540)
    assert np.abs(m1).mean() > 1.2 * np.abs(m0).mean()
    assert np.abs(L1 - L0).max() <= 10.5                          # Säume begrenzt
    assert abs(float(L1.mean()) - float(L0.mean())) < 0.5
