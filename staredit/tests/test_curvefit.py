"""Keyframe-Erkennung: aus gemessenen Bewegungen wenige Keyframes mit den richtigen Kurven zurückgewinnen."""
import numpy as np

from staredit import anim, curvefit as cf

ZOOM = {'keys': [{'t': 0, 'v': 1.0, 'i': 'easeOut'}, {'t': 0.5, 'v': 1.3, 'i': 'expoIn'},
                 {'t': 0.8, 'v': 1.05, 'i': [0.1, 0.7, 0.3, 1.0]}, {'t': 1.4, 'v': 1.2, 'i': 'linear'}]}
X = {'keys': [{'t': 0, 'v': 0.0, 'i': 'easeInOut'}, {'t': 0.5, 'v': 0.08, 'i': 'back'}, {'t': 0.8, 'v': -0.05, 'i': 'linear'},
              {'t': 1.4, 'v': -0.05, 'i': 'linear'}]}


def test_recovers_keyframes_and_curves():
    for fps in (30, 60):
        ts = np.arange(0, 1.4 + 1e-9, 1 / fps)
        rng = np.random.default_rng(fps)
        z = np.array([anim.value(ZOOM, t) for t in ts]) + rng.normal(0, 5e-5, len(ts))
        x = np.array([anim.value(X, t) for t in ts]) + rng.normal(0, 5e-5, len(ts))
        idx, cur = cf.fit_keys(ts, [x, z], [4e-4, 4e-4])
        assert [round(ts[i], 3) for i in idx] == [0.0, 0.5, 0.8, 1.4]
        assert cur[0][:2] == ['easeInOut', 'back'] and cur[1][:2] == ['easeOut', 'expoIn']
        assert isinstance(cur[1][2], list) and abs(cur[1][2][1] - 0.7) < 0.05
        for v, c in ((x, cur[0]), (z, cur[1])):
            assert cf.max_error(ts, v, cf.to_keys(ts, v, idx, c)) <= 4e-4


def test_constant_and_short():
    ts = np.arange(10) / 30
    idx, cur = cf.fit_keys(ts, [np.ones(10)], [1e-3])
    assert [ts[i] for i in idx] == [ts[0], ts[-1]] and cur == [['linear']]
    assert cf.fit_keys(ts[:2], [np.zeros(2)], [1e-3])[0] == [0, 1]
    assert 'Abbremsen' in cf.curve_name('expoOut') and 'eigene Kurve' in cf.curve_name([0.1, 0.7, 0.3, 1.0])
