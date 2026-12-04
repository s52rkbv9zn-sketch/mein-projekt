"""Vorlagen-Nachbau als bearbeitbare Ebenen: Spuren aus einem Profil, gleiches Bild wie der frühere feste Filter,
Übergänge ansehen/speichern/einsetzen, Clip tauschen, Vergleichsbild, Abgleich-Schleife (Lernen), gelernte Übergänge."""
import copy
import json
import os

import numpy as np
import pytest

from staredit import calibrate as cal
from staredit import model, reconstruct
from staredit.compositor import Renderer

N = 60
FPS = 30.0


def _profile():
    """künstliche Vorlage: 3 Szenen (Schnitte bei Bild 20 und 40), Schwenk + Zoom, Unschärfe vor dem Schnitt,
    Schwarzbild am Schnitt, Streifen-Glitch, Teilung, RGB-Versatz, Balken, Blitz"""
    cam, rel = [], []
    for i in range(N):
        if i < 20:
            cam.append([0.002, 0.0, 1.004, 0.05, 0.0])
        elif i < 40:
            cam.append([0.0, 0.001, 1.03 if i in (20, 21) else 1.003, 0.0, 0.0])
        else:
            cam.append([-0.0015, 0.0, 1.002, -0.03, 0.0])
        rel.append([1.0, 1.0])
    for i, v in ((16, 0.6), (17, 0.35), (18, 0.25), (19, 0.3), (21, 0.5)):
        rel[i] = [v, min(1.0, v * 1.6)]
    dark = [False] * N
    dark[20] = True
    fx = [1.0 if d else 0.0 for d in dark]
    fx[30] = 1.0
    tone = [[6, 24, 46, 70, 90, 3, 7, -4, 8] for _ in range(N)]
    tone[30] = [40, 70, 85, 92, 98, 0, 3, 0, 3]                       # heller Blitz
    tone[20] = [0, 0, 1, 1, 2, 0, 0, 0, 0]
    grid = np.zeros((16, 16), int)
    grid[:2] = 1
    grid[-2:] = 1
    rgb = [[0.0, 0.0] for _ in range(N)]
    rgb[22] = [3.0, 0.0]
    return {'fps': FPS, 'n': N, 'size': [256, 256], 'bounds': [0, 20, 40, N], 'cam': cam, 'rel': rel, 'dark': dark, 'fx': fx,
            'tone': tone, 'bars': {str(i): grid.tolist() for i in range(24, 28)},
            'glitch': {'18': {'kind': 'streifen', 'rows': [0.0, 0.03, -0.02, 0.0, 0.04, 0.0, -0.03, 0.0], 'black': []},
                       '19': {'kind': 'teilung', 'rows': [], 'black': [[0.55, 1.0]]}},
            'rgb': rgb, 'flat': [False] * N,
            # Art der Verwischung (Wisch mit Länge, Wirbel automatisch, Zoom mit Länge + weich), 3D-Streifen, Zoom-Echo
            'blur_kind': {'16': ['linear', 20.0, 0.5, 0.5, 0.05, 0.0], '17': ['spin', 90.0, 0.5, 0.5, -1.0, 0.0],
                          '18': ['zoom', 0.0, 0.55, 0.45, 0.03, 0.004], '21': ['spiral', 40.0, 0.5, 0.5]},
            # 3D-Streifen über den Schnitt bei 40 hinweg, danach Zoom-Echo, das sich auf das Bild zusammenzieht
            'strips': {str(i): {'n': 3, 'q': [[k / 3 + 0.01 * abs(i - 40), 0.06 - 0.02 * abs(i - 40) * (k == 1),
                                               (k + 1) / 3 - 0.01 * abs(i - 40), -0.04 + 0.01 * k] if (i, k) != (41, 2) else None
                                              for k in range(3)]} for i in range(37, 43)},
            'echo': {str(i): [round(1.7 - 0.13 * (i - 43), 3), round(0.01 * (i - 45), 3), 0.0, round(0.75 - 0.08 * (i - 43), 3)]
                     for i in range(43, 48)}}


@pytest.fixture
def rebuilt(session):
    """Projekt mit drei Szenen aus den Testclips und dem Nachbau als Ebenen (Vorlage = clip_a)"""
    s = session
    for k, (m, a) in enumerate(((s.ids['a'], 0.0), (s.ids['b'], 0.0), (s.ids['a'], 1.5))):
        s.call('add_clip', track=s.ids['video'], media=m, start=round(k * 20 / FPS, 6), dur=round(20 / FPS, 6), src_in=a)
    prof = _profile()
    with open(os.path.join(s.dir, 'transfer.json'), 'w', encoding='utf-8') as fh:
        json.dump(prof, fh)
    s.bulk('Nachbau', lambda p: reconstruct.build_tracks(p, prof, reference=s.ids['a']))
    s.prof = prof
    return s


def _psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-12 else 10 * np.log10(1.0 / mse)


def test_build_tracks_structure_and_values(rebuilt):
    p, prof = rebuilt.p, rebuilt.prof
    tr = reconstruct.ref_tracks(p)
    assert set(tr) >= {'camera', 'bars', 'blur', 'glitch', 'tone', 'source'}
    assert len(tr['camera']['clips']) == 3 and len(tr['tone']['clips']) == 3
    assert not tr['source'].get('visible', True) and tr['source'].get('locked')      # Vorlage: versteckt, gesperrt
    assert p['reference']['cuts'] == pytest.approx([20 / FPS, 40 / FPS], abs=1e-4)
    assert p['transfer']['mode'] == 'tracks'
    assert model.validate(p) == []
    # Werte je Bild kommen bildgenau zurück (Halte-Keys)
    for i in range(N):
        st = reconstruct.frame_state(p, i / FPS)
        assert st['dark'] == prof['dark'][i], i
        if not prof['dark'][i]:
            assert st['rel'] == pytest.approx(prof['rel'][i], abs=0.006), i
        assert (st['glitch'] is not None) == (str(i) in prof['glitch']), i
        assert (st['bars'] is not None) == (str(i) in prof['bars']), i
        assert (st['strips'] is not None) == (str(i) in prof['strips']), i
        assert (st['echo'] is not None) == (str(i) in prof['echo']), i
        if str(i) in prof['blur_kind']:
            assert st['kind'] and st['kind'][0] == prof['blur_kind'][str(i)][0], i
    assert reconstruct.frame_state(p, 45 / FPS)['echo'][0] == pytest.approx(prof['echo']['45'][0], abs=1e-3)
    assert reconstruct.frame_state(p, 41 / FPS)['strips'] == prof['strips']['41']
    # Zoom wächst in Szene 1 gleichmäßig (Kamera-Keys linear, ausgedünnt)
    z = [reconstruct.frame_state(p, i / FPS)['cam'][2] for i in range(0, 20)]
    assert all(b > a for a, b in zip(z, z[1:]))
    assert reconstruct.count_keys(tr['camera']['clips'][0]) < 4 * 20


def test_tracks_render_like_the_fixed_filter(rebuilt):
    """dieselben Bilder wie der frühere feste Vorlagen-Filter (RefTransfer), nur jetzt änderbar"""
    q = rebuilt.p
    old = copy.deepcopy(q)
    reconstruct.remove_tracks(old)
    old['tracks'] = [t for t in old['tracks'] if t.get('ref_part') != 'source']
    old['transfer'] = {'file': 'transfer.json', 'strength': 1.0}
    old.pop('reference', None)
    ra = Renderer(old, scale=0.5, project_dir=rebuilt.dir)
    rb = Renderer(q, scale=0.5, project_dir=rebuilt.dir)
    ps = [_psnr(ra.frame(i / FPS), rb.frame(i / FPS)) for i in range(N)]
    ra.close()
    rb.close()
    assert min(ps) > 38, [(i, round(v, 1)) for i, v in enumerate(ps) if v <= 38]
    assert float(np.median(ps)) > 50


def test_compare_view_and_base_render(rebuilt):
    p = rebuilt.p
    src = reconstruct.ref_tracks(p)['source']['id']
    r = Renderer(p, scale=0.5, project_dir=rebuilt.dir)
    T = 25 / FPS
    ref = r.frame(T, only=src)                        # Vorlage allein (versteckte Spur)
    edit = r.frame(T)
    base = r.render_base(T)                           # ohne Vorlage-Ebenen (Messbild der Clip-Farbe)
    plain = Renderer(dict(copy.deepcopy(p), tracks=[t for t in p['tracks'] if not t.get('ref_part')]), scale=0.5,
                     project_dir=rebuilt.dir).frame(T, transfer=False)
    r.close()
    assert ref.mean() > 0.05 and np.abs(ref - edit).mean() > 0.02
    assert _psnr(base, plain) > 60
    assert edit[:8].mean() < 0.02                     # Balken der Vorlage oben


def test_server_compare_frame(rebuilt):
    from staredit.server import App
    rebuilt.save()
    app = App(rebuilt.lib)
    jpg = app.preview_frame(rebuilt.p['id'], 0.5, 180, ref=True)
    assert jpg[:2] == b'\xff\xd8' and len(jpg) > 500


def test_transition_info_save_and_apply(rebuilt):
    s = rebuilt
    info = s.call('transition_info', t=0.66)
    assert abs(info['cut'] - 20 / FPS) < 1e-6
    assert any(f['dark'] for f in info['frames'] if f['d'] == 0)
    assert 'Schwarzbild' in info['labels'] and 'Unschärfe' in info['labels']
    res = s.call('save_transition', t=0.66, name='Test Schwarz')
    assert res['name'] == 'Test Schwarz'
    assert any(x['name'] == 'Test Schwarz' for x in s.call('list_transition_presets'))
    # am zweiten Schnitt einsetzen: Schwarzbild, Unschärfe, Glitch landen als Keyframes/Blöcke in den Ebenen
    c2 = 40 / FPS
    before = json.dumps(s.p, sort_keys=True)
    s.call('apply_transition', t=c2, preset='Test Schwarz')
    assert reconstruct.frame_state(s.p, c2)['dark']
    assert min(reconstruct.frame_state(s.p, c2 - 2 / FPS)['rel']) < 0.5
    assert reconstruct.frame_state(s.p, c2 - 2 / FPS)['glitch'] is not None
    assert not reconstruct.frame_state(s.p, c2 + 8 / FPS)['dark']                  # nach dem Fenster wie vorher
    assert model.validate(s.p) == []
    s.call('undo')
    assert json.dumps(s.p, sort_keys=True) == before


def test_replace_media_keeps_edit(rebuilt):
    s = rebuilt
    vt = next(t for t in s.p['tracks'] if t['id'] == s.ids['video'])
    c = vt['clips'][1]
    s.call('add_effect', target=c['id'], type='glow')
    s.call('set_value', clip=c['id'], path='transform.scale', value={'keys': [{'t': 0.0, 'v': 1.0}, {'t': 0.5, 'v': 1.2}]})
    effects, tf = copy.deepcopy(c['effects']), copy.deepcopy(c['transform'])
    s.call('replace_media', clip=c['id'], media=s.ids['a'])
    c = next(x for x in vt['clips'] if x['id'] == c['id'])
    assert c['media'] == s.ids['a'] and c['effects'] == effects and c['transform'] == tf
    with pytest.raises(Exception):
        s.call('replace_media', clip=c['id'], media=s.ids['song'])                  # Ton statt Bild: abgelehnt


def test_calibration_units_and_learning(rebuilt, tmp_path):
    p = rebuilt.p
    st = cal._states(p, FPS, N)
    meas = {}
    for i in range(N):
        e_L = 40.0
        r_L = 45.0 if i < 20 else 38.0 if i < 40 else 40.5                        # Edit zu dunkel / zu hell / passt
        e_s = 10.0 * (min(st[i]['rel']) ** 0.5 if min(st[i]['rel']) < 0.95 else 1.0)
        r_s = 10.0 * (min(st[i]['rel']) if min(st[i]['rel']) < 0.95 else 1.0)    # Vorlage verwischt stärker
        meas[i] = ((e_L, e_s), (r_L, r_s))
    rep = cal.analyse(p, meas, st)
    dl = {s_['start']: s_['dL'] for s_ in rep['scenes']}
    assert dl[0] == pytest.approx(5.0) and dl[20] == pytest.approx(-2.0) and dl[40] == pytest.approx(0.5)
    assert rep['blur'] and rep['blur'][0]['gain'] < 0.85
    tone = reconstruct.ref_tracks(p)['tone']['clips']
    d0 = [e for e in tone[0]['effects'] if e['type'] == 'ref_tone'][0]['params'].get('darken', 2.0)
    est = cal.estimate(p, rep)                       # Gesamtwerte (vor der Korrektur, bezogen auf den gemessenen Stand)
    lo, hi = cal.DARKEN_RANGE
    want = np.mean([np.clip(d0 - dl[0], lo, hi), np.clip(d0 - dl[20], lo, hi), np.clip(d0 - dl[40], lo, hi)]) - 2.0
    assert est['darken_offset'] == pytest.approx(want, abs=1e-3) and est['scenes'] == 3
    assert est['blur_gain'] < 0.85 and est['blocks'] == len(rep['blur'])
    done = cal.correct(p, rep)
    get = lambda c: [e for e in c['effects'] if e['type'] == 'ref_tone'][0]['params']['darken']
    assert get(tone[0]) == pytest.approx(d0 - 4.0) and get(tone[1]) == pytest.approx(d0 + 1.6)
    assert 'darken' not in [e for e in tone[2]['effects'] if e['type'] == 'ref_tone'][0]['params'] or \
        get(tone[2]) == pytest.approx(d0)                                           # kleine Abweichung bleibt
    assert len(done['darken']) == 2 and len(done['blur']) == 2                  # Szene 1 und 2 haben Unschärfe
    st2 = reconstruct.frame_state(p, 18 / FPS)
    assert min(st2['rel']) < 0.25                                                   # Unschärfe verstärkt
    assert model.validate(p) == []
    # nach der Korrektur kennt das Projekt den Gesamtfaktor der Unschärfe je Block (fürs nächste Lernen)
    assert set(p['reference']['calib_blur']) == {b['clip'] for b in rep['blur'] if abs(np.log(b['gain'])) >= 0.12}
    # Lernen: Mittel über Projekte, je Projekt nur die neueste Schätzung, vorsichtig übernommen
    root = str(tmp_path / 'lib')
    d = cal.learn(root, 'p1', est, rep)
    assert d['n'] == 1 and os.path.exists(os.path.join(root, cal.LEARN_FILE))
    assert d['darken_offset'] == pytest.approx(est['darken_offset'], abs=1e-3)
    d = cal.learn(root, 'p1', dict(est, darken_offset=0.0), rep)                 # dasselbe Projekt: ersetzt, nicht doppelt
    assert d['n'] == 1 and d['darken_offset'] == 0.0
    d = cal.learn(root, 'p2', dict(est, darken_offset=-2.0), rep)
    assert d['n'] == 2 and d['darken_offset'] == pytest.approx(-1.0)
    ld = cal.learned_defaults(root)
    assert ld['n'] == 2 and ld['darken_offset'] == pytest.approx(2 / 3.0 * -1.0, abs=1e-3)
    q = copy.deepcopy(p)
    reconstruct.build_tracks(q, rebuilt.prof, learned={'darken_offset': -1.0, 'blur_gain': 0.8})
    t0 = reconstruct.ref_tracks(q)['tone']['clips'][0]
    assert [e for e in t0['effects'] if e['type'] == 'ref_tone'][0]['params']['darken'] == pytest.approx(1.0)
    assert min(reconstruct.frame_state(q, 18 / FPS)['rel']) == pytest.approx(0.2, abs=0.01)


def test_learning_is_unbiased(rebuilt, tmp_path):
    """Startet ein Nachbau schon mit Gelerntem, muss die Schätzung trotzdem den wahren Gesamtwert liefern
    (früher wurde nur die Nachbesserung gelernt: die Bibliothek blieb dauerhaft zu schwach)"""
    p = copy.deepcopy(rebuilt.p)
    tone = reconstruct.ref_tracks(p)['tone']['clips']
    true_off = -1.0
    for start_off in (0.0, 1.0, -0.5):
        for c in tone:
            e = [e for e in c['effects'] if e['type'] == 'ref_tone'][0]
            e['params']['darken'] = 2.0 + start_off
        rep = {'scenes': [{'clip': c['id'], 'dL': (2.0 + start_off) - (2.0 + true_off)} for c in tone], 'blur': []}
        assert cal.estimate(p, rep)['darken_offset'] == pytest.approx(true_off)
    # Unschärfe: Startwert des Nachbaus × bisherige Korrektur × gemessene Abweichung
    p['reference']['learned'] = {'darken_offset': 0.0, 'blur_gain': 0.8}
    blk = reconstruct.ref_tracks(p)['blur']['clips'][0]['id']
    p['reference']['calib_blur'] = {blk: 0.9}
    est = cal.estimate(p, {'scenes': [], 'blur': [{'clip': blk, 'gain': 1.25}]})
    assert est['blur_gain'] == pytest.approx(0.8 * 0.9 * 1.25, abs=1e-3) and est['darken_offset'] is None
    # altes Format der Lerndatei wird als ein Eintrag übernommen
    root = str(tmp_path / 'lib')
    os.makedirs(os.path.join(root, 'learn'))
    with open(os.path.join(root, cal.LEARN_FILE), 'w') as fh:
        json.dump({'n': 3, 'darken_offset': 0.6, 'blur_gain': 0.9}, fh)
    d = cal.learn(root, 'p9', {'darken_offset': -0.2, 'blur_gain': None})
    assert d['n'] == 2 and d['darken_offset'] == pytest.approx(0.2) and d['blur_gain'] == pytest.approx(0.9)


def test_calibrate_end_to_end(rebuilt):
    res = rebuilt.call('calibrate', rounds=2, scale=0.25)
    assert res['before']['brightness_err'] is not None
    assert res['estimate']['scenes'] >= 1 and res.get('learned', {}).get('n') == 1     # lernt auch ohne Korrektur
    if res['changes']['darken']:
        assert res['after']['brightness_err'] <= res['before']['brightness_err'] + 0.5
        assert rebuilt.hist.labels()['undo'][-1].startswith('Abgleich mit der Vorlage')
        rebuilt.call('undo')                                                       # Abgleich ist rückgängig machbar
        assert rebuilt.hist.labels()['redo'][-1].startswith('Abgleich mit der Vorlage')
    assert model.validate(rebuilt.p) == []


def test_library_transitions_in_auto_edit(session):
    """gespeicherte Übergänge aus früheren Vorlagen in ein Edit ohne Vorlage einsetzen"""
    from staredit import transfer_presets as tp
    from staredit.ai.language import parse_prompt
    s = session
    pres = tp.extract(_profile(), 'Lernvorlage')
    tp.save(s.lib.root, pres)
    for k in range(4):
        s.call('add_clip', track=s.ids['video'], media=s.ids['a' if k % 2 == 0 else 'b'], start=k * 0.5, dur=0.5)
    vt = next(t for t in s.p['tracks'] if t['id'] == s.ids['video'])
    s.call('set_transition', clip=vt['clips'][1]['id'], type='zoom_in', dur=0.3)
    used = []
    s.bulk('Bibliothek', lambda p: used.extend(reconstruct.apply_library(p, s.lib.root, every=1)))
    assert len(used) == 3 and all(u['preset'] for u in used)
    assert vt['clips'][1].get('transition_in') is None or s.p['tracks'][0]['clips'][1].get('transition_in') is None
    assert model.validate(s.p) == []
    r = Renderer(s.p, scale=0.25, project_dir=s.dir)
    img = r.frame(0.5)
    r.close()
    assert np.isfinite(img).all()
    assert parse_prompt('Smoothes Edit mit meinen gelernten Übergängen').get('library_transitions')
    assert not parse_prompt('Smoothes Edit').get('library_transitions')


def test_new_effects_as_transition_preset(rebuilt):
    """Wirbel/Zoom-Unschärfe, 3D-Streifen und Echo werden erkannt, als Preset gespeichert und an anderer Stelle eingesetzt"""
    s = rebuilt
    info = s.call('transition_info', t=0.66)
    assert {'Wisch', 'Wirbel', 'Zoom-Unschärfe', 'Spirale'} <= set(info['labels'])
    info2 = s.call('transition_info', t=40 / FPS)
    assert {'3D-Streifen', 'Echo'} <= set(info2['labels'])
    s.call('save_transition', t=40 / FPS, name='Streifen Echo')
    s.call('save_transition', t=0.66, name='Wirbel')
    c1 = 20 / FPS
    s.call('apply_transition', t=c1, preset='Streifen Echo')
    sts = [reconstruct.frame_state(s.p, (20 + d) / FPS) for d in range(-8, 16)]
    assert any(st['strips'] for st in sts) and any(st['echo'] for st in sts)
    assert model.validate(s.p) == []
    s.call('apply_transition', t=40 / FPS, preset='Wirbel')
    kinds = [(reconstruct.frame_state(s.p, (40 + d) / FPS)['kind'] or [None])[0] for d in range(-6, 4)]
    assert 'spin' in kinds and 'linear' in kinds
    r = Renderer(s.p, scale=0.5, project_dir=s.dir)
    for d in (-4, -3, 2, 3):
        assert np.isfinite(r.frame((40 + d) / FPS)).all()
    r.close()
