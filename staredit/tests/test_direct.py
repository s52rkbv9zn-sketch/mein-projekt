"""Direktes Bearbeiten in der Vorschau (ziehen/zoomen/drehen als ein Schritt) und Keyframe-Leiste wie in Video Star."""
import pytest

from staredit import anim
from staredit.tools import ToolError


def test_set_transform_value_then_keyframe(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=1.0, dur=2.0)['clip']
    n0 = len(s.hist.undo_stack)
    r = s.call('set_transform', clip=c, values={'x': 0.1, 'y': -0.05, 'scale': 1.3, 'rotation': 12})
    assert set(r.values()) == {'wert'} and len(s.hist.undo_stack) == n0 + 1
    # Keyframe-Modus: zwei Schnappschüsse, dazwischen gezogen
    s.call('keyframe_all', clip=c, T=1.0)
    s.call('set_transform', clip=c, values={'x': -0.2, 'scale': 1.6}, T=2.5)
    _, cl = __import__('staredit.model', fromlist=['x']).find_clip(s.p, c)
    x, sc = cl['transform']['x'], cl['transform']['scale']
    assert anim.is_animated(x) and anim.is_animated(sc)
    assert abs(anim.value(x, 0.0) - 0.1) < 1e-6 and abs(anim.value(x, 1.5) + 0.2) < 1e-6
    assert abs(anim.value(sc, 1.5) - 1.6) < 1e-6 and 1.3 < anim.value(sc, 0.75) < 1.6
    # Keyframes an einer Stelle gemeinsam löschen
    assert s.call('delete_keyframes_at', clip=c, t=1.5, prefix='transform.')['removed'] == 2
    with pytest.raises(ToolError):
        s.call('delete_keyframes_at', clip=c, t=1.5)
    with pytest.raises(ToolError):
        s.call('set_transform', clip=c, values={'wackel': 1})
    s.call('undo')
    _, cl = __import__('staredit.model', fromlist=['x']).find_clip(s.p, c)
    assert abs(anim.value(cl['transform']['x'], 1.5) + 0.2) < 1e-6


def test_delete_keyframes_at_includes_effects(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0)['clip']
    e = s.call('add_effect', target=c, type='gaussian_blur')['effect']
    s.call('set_keyframe', clip=c, path='effects.%s.mix' % e, t=0.5, value=0.2)
    s.call('set_keyframe', clip=c, path='effects.%s.mix' % e, t=1.0, value=1.0)
    s.call('keyframe_all', clip=c, t=0.5)
    assert s.call('delete_keyframes_at', clip=c, t=0.5)['removed'] == 5
    assert s.call('delete_keyframes_at', clip=c, t=1.0, prefix='effects.' + e)['removed'] == 1
