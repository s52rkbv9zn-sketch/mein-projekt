"""3D-Objekte wie Video Star (Würfel, Platte, Kugel, Röhre) und der Würfel-Übergang: richtige Flächen und Ausrichtung,
Perspektive, glatte Kanten, Bewegungsunschärfe ohne Doppelbilder, Bedienung über die Werkzeug-API."""
import math

import numpy as np
import pytest

from staredit import anim, model, obj3d
from staredit.compositor import Renderer
from staredit.tools import ToolError

W, H = 240, 320


def _tex(color, marker=None, w=W, h=H):
    t = np.zeros((h, w, 4), np.float32)
    t[..., :3] = color
    t[..., 3] = 1.0
    if marker == 'left':                                # Markierung in der linken Hälfte (Spiegelung erkennbar)
        t[:, : w // 4, :3] = (1.0, 1.0, 0.0)
    elif marker == 'top':
        t[: h // 4, :, :3] = (1.0, 1.0, 0.0)
    return t


def _render(spec, textures, M2=None, **kw):
    return obj3d.render(obj3d.params(spec, 0.0), textures, np.eye(3) if M2 is None else M2, W, H, **kw)


def test_wuerfel_flaechen_ausrichtung_und_perspektive():
    red, green, blue = _tex((1, 0, 0), 'left'), _tex((0, 1, 0), 'left'), _tex((0, 0, 1), 'top')
    texs = {'main': red, 'right': green, 'bottom': blue}
    img = _render({'shape': 'cube', 'size': 0.5}, texs)
    ys, xs = np.nonzero(img[..., 3] > 0.5)
    g = obj3d.geometry(obj3d.params({'shape': 'cube', 'size': 0.5}, 0), H)
    half = g['f'] * g['ext'][0] / (g['D'] - g['ext'][2])          # Vorderseite liegt näher -> größer als 0.5 * H
    assert (xs.max() - xs.min() + 1) / 2 == pytest.approx(half, abs=1.5)
    assert img[H // 2, W // 2, 0] > 0.8 and img[H // 2, W // 2 - int(half * 0.8), 1] > 0.8    # Markierung links (nicht gespiegelt)
    # 90° um y: die rechte Seite ist vorne, ihre linke Hälfte (Markierung) erscheint links
    img = _render({'shape': 'cube', 'size': 0.5, 'rot_y': 90}, texs)
    assert img[H // 2, W // 2, 1] > 0.8 and img[H // 2, W // 2, 0] < 0.2
    assert img[H // 2, W // 2 - int(half * 0.8), 0] > 0.8
    # -90° um x: die Unterseite kommt nach vorne, ihr oberer Rand (Markierung) oben
    img = _render({'shape': 'cube', 'size': 0.5, 'rot_x': -90}, texs)
    assert img[H // 2, W // 2, 2] > 0.8
    assert img[H // 2 - int(half * 0.8), W // 2, 0] > 0.8 and img[H // 2 - int(half * 0.8), W // 2, 1] > 0.8
    # 45°: zwei Flächen sichtbar, schräge Fläche dunkler (Licht), Kanten geglättet (Zwischenwerte im Alpha)
    img = _render({'shape': 'cube', 'size': 0.5, 'rot_y': 45, 'light': 0.6}, texs)
    a = img[..., 3]
    assert ((a > 0.05) & (a < 0.95)).sum() > 20
    assert (img[..., 0] > 0.3).sum() > 500 and (img[..., 1] > 0.3).sum() > 500


def test_kugel_roehre_platte():
    tex = _tex((0.2, 0.2, 0.2))
    tex[H // 2 - 20:H // 2 + 20, W // 2 - 20:W // 2 + 20, :3] = (1, 0, 1)    # Bildmitte
    img = _render({'shape': 'sphere', 'size': 0.6}, {'main': tex})
    assert img[H // 2, W // 2, 0] > 0.7 and img[H // 2, W // 2, 1] < 0.2        # vorne = Mitte der Textur
    ys, xs = np.nonzero(img[..., 3] > 0.5)
    assert abs((xs.max() + xs.min()) / 2 - W / 2) < 2 and abs((ys.max() + ys.min()) / 2 - H / 2) < 2
    img = _render({'shape': 'tube', 'size': 0.5, 'rot_x': -50, 'inside': 0.3}, {'main': _tex((1, 1, 1))})
    lum = img[..., 0][img[..., 3] > 0.99]
    assert lum.min() < 0.4 and lum.max() > 0.7                                   # Innenseite (dunkel) sichtbar
    img = _render({'shape': 'plate', 'size': 0.5, 'rot_y': 80, 'depth': 0.1}, {'main': _tex((1, 0, 0))})
    edge = (img[..., 1] > 0.5) & (img[..., 3] > 0.99)                            # helle Kante der Platte
    assert edge.sum() > 30
    img = _render({'shape': 'plate', 'size': 0.5, 'rot_y': 180}, {'main': _tex((1, 0, 0), 'left')})
    ys, xs = np.nonzero(img[..., 3] > 0.5)
    left = img[H // 2, xs.min() + 3]
    assert left[1] > 0.8                                                          # Rückseite nicht spiegelverkehrt


def test_bewegungsunschaerfe_ohne_doppelbilder():
    tex = _tex((0.1, 0.1, 0.1))
    for x in range(0, W, 24):
        tex[:, x:x + 6, :3] = 1.0
    specs = [{'shape': 'cube', 'size': 0.6, 'rot_y': a} for a in np.linspace(10, 30, 41)]
    truth = np.mean([_render(s, {'main': tex}) for s in specs], axis=0)          # echte Zeitmittelung
    mid = {'shape': 'cube', 'size': 0.6, 'rot_y': 20}
    motion = [(obj3d.params(specs[0], 0), np.eye(3), None), (obj3d.params(specs[-1], 0), np.eye(3), None)]
    blur = _render(mid, {'main': tex}, motion=motion)
    sharp = _render(mid, {'main': tex})
    err_b = np.abs(blur - truth).mean()
    err_s = np.abs(sharp - truth).mean()
    assert err_b < 0.35 * err_s and err_b < 0.03
    few = np.mean([_render(s, {'main': tex}) for s in specs[::10]], axis=0)        # 5 Proben = Doppelbilder
    row = lambda im: im[H // 2, :, 0]
    rough = lambda r: np.abs(np.diff(r, 2)).mean()
    assert rough(row(blur)) < 0.6 * rough(row(few))


def test_wuerfel_uebergang_anfang_ende_und_unschaerfe():
    A, B = _tex((1, 0, 0), 'left'), _tex((0, 0, 1), 'left')
    for d in ('left', 'right', 'up', 'down'):
        a0 = obj3d.cube_transition(A, B, 0.0, d)
        b1 = obj3d.cube_transition(A, B, 1.0, d)
        assert np.abs(a0 - A).mean() < 0.01 and np.abs(b1 - B).mean() < 0.01, d
        m = obj3d.cube_transition(A, B, 0.5, d)
        assert (m[..., 0] > 0.5).sum() > 2000 and (m[..., 2] > 0.5).sum() > 2000, d
        assert m[..., 3].mean() < 0.97                                            # Würfel weicht zurück, Ecken frei
    # left: B kommt von rechts
    m = obj3d.cube_transition(A, B, 0.3, 'left')
    cols_b = np.nonzero((m[..., 2] > 0.5).any(axis=0))[0]
    assert cols_b.mean() > W / 2
    bl = obj3d.cube_transition(A, B, 0.5, 'up', p_a=0.45, p_b=0.55)
    assert np.abs(bl - m).mean() > 0 and np.isfinite(bl).all()


def test_werkzeug_keyframes_render_und_uebergang(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0)['clip']
    s.call('object3d', clip=c, shape='cube', size=0.5, face='right', face_media=ids['b'], face_src_in=0.5)
    s.call('set_keyframe', clip=c, path='object3d.rot_y', t=0.0, value=0.0, curve='easeInOut')
    s.call('set_keyframe', clip=c, path='object3d.rot_y', t=2.0, value=90.0)
    cl = model.find_clip(s.p, c)[1]
    assert anim.value(cl['object3d']['rot_y'], 1.0) == pytest.approx(45.0)
    with pytest.raises(ToolError):
        s.call('object3d', clip=c, shape='pyramide')
    with pytest.raises(ToolError):
        s.call('object3d', clip=c, face='innen', face_media=ids['b'])
    with pytest.raises(ToolError):
        s.call('object3d', clip=c, face='left', face_media=ids['song'])
    with pytest.raises(ToolError):
        s.call('set_keyframe', clip=c, path='object3d.farbe', t=0.0, value=1.0)
    assert model.validate(s.p, strict=True) == []
    s.call('set_motion_blur', clip=c, on=True, shutter=270)
    R = Renderer(s.p, scale=1.0, preview=False)
    try:
        f0, f1 = R.frame_u8(0.0), R.frame_u8(1.0)
        assert (f0.max(axis=2) < 6).mean() > 0.2                                # Objekt kleiner als das Bild
        assert np.abs(f0.astype(int) - f1.astype(int)).mean() > 3                # dreht sich
    finally:
        R.close()
    s.call('keyframes_op', clip=c, op='reverse', prefix='object3d')
    assert anim.value(model.find_clip(s.p, c)[1]['object3d']['rot_y'], 0.0) == pytest.approx(90.0)
    s.call('split_clip', clip=c, at=1.0)
    s.call('undo')
    s.call('object3d', clip=c, off=True)
    assert 'object3d' not in model.find_clip(s.p, c)[1]
    # Würfel-Übergang über die normale Übergangs-API
    c2 = s.call('add_clip', track=ids['video'], media=ids['b'], start=2.0, dur=1.0)['clip']
    s.call('set_transition', clip=c2, type='cube', dur=0.4, params={'direction': 'up'})
    R = Renderer(s.p, scale=1.0, preview=False)
    try:
        mid = R.frame_u8(2.0)
        assert (mid.max(axis=2) < 6).mean() > 0.02                              # Würfel mitten in der Drehung
        assert (R.frame_u8(1.75).max(axis=2) < 6).mean() < 0.01                 # vor dem Übergang: volles Bild
    finally:
        R.close()


def test_ki_versteht_wuerfel_wunsch():
    from staredit.ai import language, styles
    r = language.parse_prompt('Mach ein dynamisches Edit mit 3D Würfel Übergängen', [])
    st = styles.blend_styles(r['styles'], r['overrides'])
    assert st['transitions'].get('cube', 0) > 0.15 and st['trans_density'] >= 0.5
    assert 'cube' not in styles.blend_styles(*(lambda q: (q['styles'], q['overrides']))(language.parse_prompt('Edit ohne Würfel', [])))['transitions']
    assert language.parse_change('mehr Würfel-Übergänge')['changes'][0] == {'aspect': 'cube_transitions', 'delta': 0.5, 'mode': 'scale', 'value': None}
    assert language.parse_change('keine Würfel mehr')['changes'][0]['delta'] < 0
