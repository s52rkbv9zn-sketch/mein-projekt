"""Keyframe-Engine wie Video Star: Auto-Kurven, Pfad (Bewegungsbahn), Keyframe-Werkzeuge, Nullebene (Eltern-Ebene)."""
import math

import numpy as np
import pytest

from staredit import anim, model
from staredit.compositor import Renderer
from staredit.tools import ToolError


def _num_d(spec, t, h=1e-4):
    return (anim.value(spec, t + h) - anim.value(spec, t - h)) / (2 * h)


def test_auto_kurve_stetige_geschwindigkeit_ohne_ueberschwingen():
    spec = {'keys': [{'t': 0.0, 'v': 1.0, 'i': 'auto'}, {'t': 0.4, 'v': 1.15, 'i': 'auto'},
                     {'t': 1.0, 'v': 1.4, 'i': 'auto'}, {'t': 1.3, 'v': 1.2, 'i': 'auto'}, {'t': 2.0, 'v': 1.0}]}
    # Geschwindigkeit links und rechts eines Zwischen-Keys gleich (kein Ruck), mit linear deutlich verschieden
    for tk in (0.4, 1.0, 1.3):
        l, r = _num_d(spec, tk - 2e-3), _num_d(spec, tk + 2e-3)
        assert abs(l - r) < 0.05 * max(1.0, abs(l), abs(r))
    lin = {'keys': [dict(k, i='linear') for k in spec['keys']]}
    assert abs(_num_d(lin, 1.0 - 2e-3) - _num_d(lin, 1.0 + 2e-3)) > 0.5
    # Umkehrpunkt (1.0) und Enden: Geschwindigkeit 0, kein Überschwingen über die Key-Werte
    assert abs(_num_d(spec, 1.0)) < 1e-2 and abs(_num_d(spec, 1e-3)) < 0.05
    vals = [anim.value(spec, t) for t in np.linspace(0, 2, 401)]
    assert max(vals) <= 1.4 + 1e-9 and min(vals) >= 1.0 - 1e-9
    # Listen (z. B. Farben) werden je Bestandteil weich interpoliert
    col = {'keys': [{'t': 0, 'v': [0, 0, 0], 'i': 'auto'}, {'t': 1, 'v': [0.5, 1, 0], 'i': 'auto'}, {'t': 2, 'v': [1, 1, 1]}]}
    assert anim.value(col, 1.0) == pytest.approx([0.5, 1, 0])
    assert 0 < anim.value(col, 0.5)[0] < 0.5


def _path_specs(curve='linear'):
    xs = {'keys': [{'t': 0.0, 'v': -0.3, 'i': curve}, {'t': 1.0, 'v': 0.0, 'i': curve}, {'t': 2.0, 'v': 0.3, 'i': curve}]}
    ys = {'keys': [{'t': 0.0, 'v': 0.2, 'i': curve}, {'t': 1.0, 'v': -0.2, 'i': curve}, {'t': 2.0, 'v': 0.2, 'i': curve}]}
    return xs, ys


def test_pfad_weicher_bogen_durch_alle_keys_gleichmaessiges_tempo():
    xs, ys = _path_specs()
    for t, x, y in ((0.0, -0.3, 0.2), (1.0, 0.0, -0.2), (2.0, 0.3, 0.2)):
        assert anim.path_position(xs, ys, t) == pytest.approx((x, y), abs=1e-6)
    ts = np.linspace(0.0, 2.0, 201)
    P = np.array([anim.path_position(xs, ys, t) for t in ts])
    v = np.diff(P, axis=0)
    ang = np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))))
    assert ang.max() < 6.0                                     # kein Knick am mittleren Key (ohne Pfad: ~106°)
    sp = np.hypot(*v.T)
    assert sp.std() / sp.mean() < 0.12                         # linear = gleiches Tempo entlang der Bahn
    xe, ye = _path_specs('easeInOut')                          # Ease: bremst auf der Bahn am Key
    Pe = np.array([anim.path_position(xe, ye, t) for t in ts])
    se = np.hypot(*np.diff(Pe, axis=0).T)
    assert se[95:105].mean() < 0.3 * se[45:55].mean()


def test_pfad_im_bild_mit_nullebene_und_bewegungsunschaerfe():
    p = model.new_project(width=320, height=240, fps=30, duration=2.0)
    t1, t2 = model.new_track('video', 'N'), model.new_track('video', 'V')
    p['tracks'] += [t1, t2]
    nul = model.new_clip(None, 0.0, 2.0, kind='null')
    xs, ys = _path_specs('auto')
    nul['transform'] = {'x': xs, 'y': ys}
    nul['motion_path'] = {'on': True}
    t1['clips'].append(nul)
    sol = model.new_clip(None, 0.0, 2.0, kind='solid')
    sol['color'] = [1, 0, 0]
    sol['transform'] = {'scale': 0.2}
    sol['parent'] = nul['id']
    t2['clips'].append(sol)
    assert model.validate(p, strict=True) == []
    r = Renderer(p, scale=1.0, preview=True)
    for T in (0.0, 0.5, 1.0, 1.5):
        f = r.frame_u8(T)
        ys_, xs_ = np.nonzero(f[..., 0] > 128)
        ex, ey = anim.path_position(xs, ys, T, aspect=320 / 240)
        assert xs_.mean() / 320 - 0.5 == pytest.approx(ex, abs=0.01)
        assert ys_.mean() / 240 - 0.5 == pytest.approx(ey, abs=0.01)
        assert f[..., 2].max() < 10                            # die Nullebene selbst ist unsichtbar
    sharp = r.frame_u8(0.5)[..., 0].astype(float)
    sol['motion_blur'] = {'on': True, 'shutter': 360, 'samples': 16}
    r2 = Renderer(p, scale=1.0, preview=False)
    blur = r2.frame_u8(0.5)[..., 0].astype(float)
    # Bewegung kommt nur von der Nullebene -> trotzdem echte Bewegungsunschärfe am Kind
    assert ((blur > 20) & (blur < 235)).sum() > 3 * ((sharp > 20) & (sharp < 235)).sum()
    # Drehung der Nullebene dreht das Kind um den Anker der Nullebene (Bildmitte)
    nul['transform'] = {'rotation': 90.0}
    sol['transform'] = {'scale': 0.2, 'x': 0.25}
    sol.pop('motion_blur')
    f = Renderer(p, scale=1.0, preview=True).frame_u8(0.0)
    ys_, xs_ = np.nonzero(f[..., 0] > 128)
    assert xs_.mean() == pytest.approx(160, abs=3) and ys_.mean() > 120 + 60   # x 0.25*320 = 80 px -> unterhalb


def test_keyframe_werkzeuge_umkehren_strecken_schleife():
    spec = {'keys': [{'t': 0.0, 'v': 0.0, 'i': 'easeIn'}, {'t': 0.5, 'v': 1.0, 'i': [0.2, 0.9, 0.3, 1.0]},
                     {'t': 1.2, 'v': 0.3, 'i': 'elastic'}, {'t': 2.0, 'v': 0.8}]}
    rev = anim.reverse_keys(spec)
    for t in np.linspace(0, 2, 41):
        assert anim.value(rev, t) == pytest.approx(anim.value(spec, 2.0 - t), abs=2e-3)
    st = anim.stretch_keys(spec, 0.5, pivot=0.0)
    for t in np.linspace(0, 2, 21):
        assert anim.value(st, t * 0.5) == pytest.approx(anim.value(spec, t), abs=1e-9)
    zoom = {'keys': [{'t': 0.0, 'v': 1.0, 'i': 'easeOut'}, {'t': 0.3, 'v': 1.2, 'i': 'easeIn'}, {'t': 0.6, 'v': 1.0}]}
    lp = anim.loop_keys(zoom, count=3)
    assert len(lp['keys']) == 9 and lp['keys'][-1]['t'] == pytest.approx(2.4)
    for t in np.linspace(0, 0.6, 13):
        assert anim.value(lp, t + 1.2) == pytest.approx(anim.value(zoom, t), abs=1e-9)
    pp = anim.loop_keys(spec, count=1, pingpong=True)
    for t in np.linspace(0, 2, 21):
        assert anim.value(pp, 2.0 + t) == pytest.approx(anim.value(spec, 2.0 - t), abs=2e-3)
    dup = anim.duplicate_keys(zoom, 0.0, 0.6, 1.0)
    assert anim.value(dup, 1.3) == pytest.approx(1.2)


def test_werkzeuge_pfad_eltern_keyframes(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=3.0)['clip']
    for t, x in ((0.0, -0.1), (1.0, 0.1), (2.0, -0.1)):
        s.call('set_keyframe', clip=c, path='transform.x', t=t, value=x, curve='auto')
        s.call('set_keyframe', clip=c, path='transform.scale', t=t, value=1.0 + t / 10, curve='easeOut')
    s.call('motion_path', clip=c, on=True)
    assert model.find_clip(s.p, c)[1]['motion_path']['on']
    nt = s.call('add_track', kind='video')['track']
    n = s.call('add_clip', track=nt, kind='null', start=0.0, dur=3.0)['clip']
    s.call('set_parent', clip=c, parent=n)
    with pytest.raises(ToolError):
        s.call('set_parent', clip=n, parent=c)                  # Kreis
    with pytest.raises(ToolError):
        s.call('set_parent', clip=c, parent=c)
    s.call('keyframes_op', clip=c, op='reverse')
    sc = model.find_clip(s.p, c)[1]['transform']['scale']
    assert anim.value(sc, 0.0) == pytest.approx(1.2) and sc['keys'][0]['i'] == 'easeIn'
    r = s.call('keyframes_op', clip=c, op='loop', count=1, pingpong=True)
    assert r['changed'] == 2
    s.call('keyframes_op', clip=c, op='stretch', factor=0.5, pivot=0.0)
    assert model.find_clip(s.p, c)[1]['transform']['x']['keys'][-1]['t'] == pytest.approx(2.0)
    s.call('keyframes_op', clip=c, op='offset', path='transform.x', dv=0.05)
    with pytest.raises(ToolError):
        s.call('keyframes_op', clip=c, op='stretch')            # Faktor fehlt
    s.call('delete_clip', clip=n)
    assert 'parent' not in model.find_clip(s.p, c)[1]
    s.call('undo')
    assert model.find_clip(s.p, c)[1]['parent'] == n
    assert model.validate(s.p, strict=True) == []
