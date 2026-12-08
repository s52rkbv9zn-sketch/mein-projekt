"""Lichtquellen und Glitzer einer Vorlage messen (staredit.analysis.lights)."""
import cv2
import numpy as np

from staredit.analysis import lights


def _frame():
    g = np.full((200, 320), 0.03, np.float32)
    cv2.circle(g, (230, 70), 10, 1.0, -1)                       # Scheinwerfer: weißer Kern ...
    glow = np.zeros_like(g)
    cv2.circle(glow, (230, 70), 45, 1.0, -1)
    g = np.maximum(g, cv2.GaussianBlur(glow, (0, 0), 14))  # ... mit großem Schein
    return g


def test_lichtquelle_lage_und_staerke():
    x, y, st, r = lights.light_of(_frame())
    assert abs(x - 230 / 320) < 0.03 and abs(y - 70 / 200) < 0.05
    assert st > 0.5 and r > 0.03
    skin = np.full((200, 320), 0.03, np.float32)
    cv2.rectangle(skin, (100, 60), (130, 140), 0.75, -1)          # helle Haut ohne grellen Kern: schwach
    assert lights.light_of(skin)[2] < 0.25


def test_glitzer_zaehlt_kleine_punkte():
    g = np.full((200, 320), 0.05, np.float32)
    rng = np.random.default_rng(1)
    for x, y in rng.integers(20, 180, (120, 2)):
        g[y, x + 60] = 1.0
    n = lights.glitter_of(g)[0]
    assert 90 <= n <= 125
    assert lights.glitter_of(_frame())[0] < 5                     # Scheinwerfer ist kein Glitzer
