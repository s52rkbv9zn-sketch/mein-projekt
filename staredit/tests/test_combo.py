"""Kombi-Übergänge: mehrere Bewegungen zugleich als Keyframe-Effekte auf beiden Clips (bearbeitbar), ohne leere Ränder."""
import numpy as np
import pytest

from staredit import anim, combo, model
from staredit.compositor import Renderer
from staredit.tools import ToolError


def _pair(s, ids, media_b='b'):
    vt = ids['video']
    a = s.call('add_clip', track=vt, media=ids['b'], start=0.0, dur=1.2, src_in=0.2)['clip']
    b = s.call('add_clip', track=vt, media=ids[media_b], start=1.2, dur=1.2, src_in=0.3)['clip']
    return a, b


@pytest.mark.parametrize('recipe', sorted(combo.RECIPES))
def test_rezept_schreibt_keyframes_auf_beide_clips_ohne_raender(session, recipe):
    s, ids = session, session.ids
    a, b = _pair(s, ids)
    r = s.call('combo_transition', clip=b, recipe=recipe, strength=1.2)
    assert r['clip_before'] == a
    ca, cb = model.find_clip(s.p, a)[1], model.find_clip(s.p, b)[1]
    fps = 30.0
    na, nb = r['frames']
    ea = [e for e in ca['effects'] if (e.get('combo') or {}).get('side') == 'out']
    eb = [e for e in cb['effects'] if (e.get('combo') or {}).get('side') == 'in']
    assert eb and (ea or recipe == 'blur_to_sharp' or (ca.get('time') or {}).get('combo_speed'))
    for e in ea:                                    # A: Keys nur im Ausklang vor dem Schnitt
        for v in e['params'].values():
            if anim.is_animated(v):
                assert min(k['t'] for k in v['keys']) >= ca['dur'] - (na + 2) / fps - 1e-6
    for e in eb:                                    # B: Keys nur im Einstieg nach dem Schnitt
        for v in e['params'].values():
            if anim.is_animated(v):
                assert max(k['t'] for k in v['keys']) <= (max(nb, 6) + 1) / fps + 1e-6
    assert model.validate(s.p, strict=True) == []
    assert cb.get('transition_in') is None
    R = Renderer(s.p, scale=1.0, preview=False)
    try:
        for f in range(36 - na - 1, 36 + nb + 1):    # Schnitt bei Bild 36: kein Bild mit leeren (schwarzen) Rändern
            img = R.frame_u8(f / fps)
            edge = np.concatenate([img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3), img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)])
            assert (edge.max(axis=1) < 6).mean() < 0.02, (recipe, f)
    finally:
        R.close()
    # erneut anwenden ersetzt (keine doppelten Effekte); entfernen stellt den alten Zustand her
    s.call('combo_transition', clip=b, recipe=recipe, strength=0.6)
    ca, cb = model.find_clip(s.p, a)[1], model.find_clip(s.p, b)[1]
    assert len([e for e in cb['effects'] if e.get('combo')]) == len(eb) or recipe in ('whip_blur', 'zoom_blur_spin', 'spin_flash')
    s.call('remove_combo', clip=b)
    ca, cb = model.find_clip(s.p, a)[1], model.find_clip(s.p, b)[1]
    assert not any(e.get('combo') for e in ca['effects'] + cb['effects'])
    assert not (ca.get('motion_blur') or {}).get('on') and not (cb.get('motion_blur') or {}).get('on')
    assert not anim.is_animated((ca.get('time') or {}).get('speed'))


def test_bewegung_ist_fluessig_und_wird_zum_schnitt_schneller(session):
    s, ids = session, session.ids
    a, b = _pair(s, ids, 'a')
    r = s.call('combo_transition', clip=b, recipe='zoom_through')
    ca = model.find_clip(s.p, a)[1]
    z = next(e for e in ca['effects'] if e['type'] == 'zoom' and e['combo']['part'] == 'zoom')['params']['scale']
    vals = [anim.value(z, ca['dur'] - k / 30.0) for k in range(8, -1, -1)]
    steps = np.diff(vals)
    assert (steps >= -1e-9).all() and steps[-1] > steps[0] * 3           # Zoom rein, zum Schnitt schneller (expoIn)
    cb = model.find_clip(s.p, b)[1]
    assert cb['motion_blur']['on'] and cb['motion_blur']['shutter'] >= 300


def test_kombi_addiert_sich_zu_eigenen_keyframes_und_velocity_prueft_quelle(session):
    s, ids = session, session.ids
    vt = ids['video']
    a = s.call('add_clip', track=vt, media=ids['a'], start=0.0, dur=3.6, src_in=0.3)['clip']     # Quelle 4 s: kaum Reserve
    b = s.call('add_clip', track=vt, media=ids['a'], start=3.6, dur=0.4, src_in=0.0)['clip']
    s.call('set_keyframe', clip=a, path='transform.scale', t=0.0, value=1.0)
    s.call('set_keyframe', clip=a, path='transform.scale', t=3.6, value=1.2)
    r = s.call('combo_transition', clip=b, recipe='velocity_punch')
    ca = model.find_clip(s.p, a)[1]
    assert anim.value(ca['transform']['scale'], 3.6) == pytest.approx(1.2)                     # eigene Keys unverändert
    from staredit import timemap
    if anim.is_animated(ca['time'].get('speed')):
        assert timemap.src_time(ca, ca['dur'], 4.0) <= 4.0
    else:
        assert any('Velocity' in n for n in r['notes'])
    with pytest.raises(ToolError):
        s.call('combo_transition', clip=b, recipe='gibtsnicht')
    with pytest.raises(ToolError):
        s.call('combo_transition', clip=b, recipe='whip_blur', strength=9)
