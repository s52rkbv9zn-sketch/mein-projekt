"""Render-Prüfung: Bestandteile im fertigen Video an der richtigen Stelle (fehlt, zu früh/spät, zu schwach, Clipwechsel
statt Übergang im Clip), Korrektur der Vorlage-Ebenen und Prüfschleife mit echtem Render."""
import copy

from staredit import anim, verify as vf
from staredit.reconstruct import ref_tracks
from test_blueprint import _prof
from test_reconstruct import rebuilt, _profile  # noqa: F401  (Fixture)


def _errs(rep, was):
    return [e for f in rep['befunde'] if f['was'] == was for e in f['fehler']]


def test_identical_render_is_ok():
    rep = vf.compare(_prof(), _prof())
    assert rep['fehler'] == 0 and rep['score'] == 100.0


def test_shifted_missing_weak_and_extra():
    ref = _prof()
    ed = copy.deepcopy(ref)
    ed['tone'][29], ed['tone'][31] = ed['tone'][0], ref['tone'][29]          # Blitz 2 Bilder zu spät
    ed['fx'][29], ed['fx'][31] = 0.0, 1.0
    for i in (28, 29, 30):
        ed['rel'][i] = [0.8, 0.95]                                            # Unschärfe viel zu schwach
    ed['rgb'][45] = [0.0, 0.0]                                                # RGB-Split fehlt
    ed['rgb'][10] = [5.0, 0.0]                                                # zusätzlicher RGB-Split
    rep = vf.compare(ref, ed)
    assert any('zu spät' in e for e in _errs(rep, 'Weißblitz'))
    assert any('zu schwach' in e for e in _errs(rep, 'Unschärfe'))
    rgb = [f for f in rep['befunde'] if f['was'] == 'RGB-Split']
    assert any('fehlt' in f['fehler'] for f in rgb) and any(f.get('extra') for f in rgb)
    assert rep['score'] < 100 and 'zu spät' in vf.text(rep)


def test_cut_vs_transition_inside_clip():
    ref = _prof()
    ed = copy.deepcopy(ref)
    ed['bounds'], ed['effect_cuts'] = [0, 60], [30]                           # Edit bleibt im selben Clip
    rep = vf.compare(ref, ed)
    assert any('Clipwechsel fehlt' in e for e in _errs(rep, 'Schnitt'))
    ref2 = copy.deepcopy(ref)
    ref2['bounds'], ref2['effect_cuts'] = [0, 60], [30]                       # Vorlage: Übergang im selben Clip
    rep = vf.compare(ref2, ref)                                               # Edit wechselt dort den Clip (Regel 19)
    assert any('wechselt den Clip' in e for e in _errs(rep, 'Übergang im Clip'))


def _blur_keys(p):
    out = []
    for c in ref_tracks(p)['blur']['clips']:
        for e in c['effects']:
            if e['type'] == 'ref_blur' and anim.is_animated(e['params']['rel_x']):
                out += [(c['start'] + k['t'], k['v']) for k in e['params']['rel_x']['keys']]
    return out


def test_fix_shifts_keys_and_scales_strength(rebuilt):  # noqa: F811
    p = copy.deepcopy(rebuilt.p)
    before = _blur_keys(p)
    f = {'was': 'Unschärfe', 'art': 'blur:linear', 'von_bild': 16, 'bis_bild': 19, 'zeit': 16 / 30.0, 'fehler': ['x'], 'ok': False,
         'versatz': 2, 'stärke': 0.5}
    ch = vf.fix(p, {'fps': 30.0, 'befunde': [f]})
    assert any('Keyframes' in c['änderung'] for c in ch) and any('Stärke' in c['änderung'] for c in ch)
    after = _blur_keys(p)
    mn_b = min(v for t, v in before if 0.4 < t < 0.7)
    mn_a = min(v for t, v in after if 0.4 < t < 0.7)
    assert mn_a < mn_b                                                         # stärker verwischt
    t_b = min((v, t) for t, v in before if 0.4 < t < 0.7)[1]
    t_a = min((v, t) for t, v in after if 0.4 < t < 0.7)[1]
    assert t_a < t_b                                                           # früher (2 Bilder)


def test_verify_end_to_end(rebuilt):  # noqa: F811
    res = rebuilt.call('verify_edit', fix=True, rounds=1)
    assert 0 <= res['score'] <= 100 and res['text'].startswith('Prüfung gegen die Vorlage')
    assert res['history'] and res['history'][0]['score'] == res['history'][0]['score']


def test_shift_keeps_all_keys():
    c = {'dur': 2.0, 'effects': [{'type': 'ref_blur', 'params': {'rel_x': {'keys': [
        {'t': 0.5, 'v': 1.0}, {'t': 0.6, 'v': 0.3}, {'t': 0.7, 'v': 1.0}, {'t': 1.5, 'v': 1.0}]}}}]}
    n = vf._shift_keys(c, 0.55, 0.65, 0.5)                    # weit nach hinten: darf den Nachbarn nicht überholen
    keys = c['effects'][0]['params']['rel_x']['keys']
    assert n == 1 and len(keys) == 4 and keys[1]['t'] < keys[2]['t']
    assert vf._shift_keys(c, 0.45, 0.75, 2.0) == 3 and len(keys) == 4 and keys[2]['t'] < 1.5


def test_damage_detects_long_blur():
    ref = _prof()
    bad = copy.deepcopy(ref)
    for i in range(30, 60):
        bad['rel'][i] = [0.3, 0.5]                               # ganze zweite Szene verwischt
    assert vf.damage(ref, ref, bad) and not vf.damage(ref, ref, ref)
