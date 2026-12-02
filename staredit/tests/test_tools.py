"""Werkzeug-API: Timeline-Bearbeitung, Keyframes, Effekte, Masken, Presets, Kopieren/Einfügen, Undo/Redo, Versionen, Bibliothek."""
import os

import pytest

from staredit import model, anim, timemap
from staredit.tools import Session, ToolError, tools_catalog
from staredit.library import Library


def test_timeline_edit_split_trim_move_duplicate_delete(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=3.0, src_in=0.5)['clip']
    s.call('set_keyframe', clip=c, path='transform.scale', t=0.0, value=1.0)
    s.call('set_keyframe', clip=c, path='transform.scale', t=3.0, value=1.3)
    r = s.call('split_clip', clip=c, at=1.0)
    _, left = model.find_clip(s.p, r['left'])
    _, right = model.find_clip(s.p, r['right'])
    assert left['dur'] == pytest.approx(1.0) and right['start'] == pytest.approx(1.0)
    assert right['src_in'] == pytest.approx(1.5)
    assert anim.value(right['transform']['scale'], 0.0) == pytest.approx(1.1, abs=1e-3)     # Keyframes nahtlos fortgesetzt
    s.call('trim_clip', clip=r['right'], edge='start', amount=0.5)
    _, right = model.find_clip(s.p, r['right'])
    assert right['start'] == pytest.approx(1.5) and right['src_in'] == pytest.approx(2.0)
    s.call('trim_clip', clip=r['right'], edge='end', amount=0.5)
    assert model.find_clip(s.p, r['right'])[1]['dur'] == pytest.approx(1.0)
    s.call('move_clip', clip=r['right'], start=1.03, snap=True)
    assert model.find_clip(s.p, r['right'])[1]['start'] == pytest.approx(1.0)                 # rastet an der Clipkante ein
    d = s.call('duplicate_clip', clip=r['left'])['clip']
    assert model.find_clip(s.p, d)[1]['start'] == pytest.approx(1.0)
    s.call('delete_clip', clip=d)
    with pytest.raises(ToolError):
        s.call('split_clip', clip=r['left'], at=5.0)


def test_split_preserves_velocity_mapping(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0, src_in=0.2)['clip']
    s.call('set_speed', clip=c, keys=[[0, 2.0], [1.0, 0.5], [2.0, 1.0]])
    before = [timemap.src_time(model.find_clip(s.p, c)[1], t) for t in (0.3, 1.2, 1.8)]
    r = s.call('split_clip', clip=c, at=1.0)
    _, L = model.find_clip(s.p, r['left'])
    _, R = model.find_clip(s.p, r['right'])
    after = [timemap.src_time(L, 0.3), timemap.src_time(R, 0.2), timemap.src_time(R, 0.8)]
    for x, y in zip(before, after):
        assert x == pytest.approx(y, abs=0.02)


def test_locking_visibility_groups_tracks(session):
    s, ids = session, session.ids
    a = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=1.0)['clip']
    t2 = s.call('add_track', kind='video', name='Overlay')['track']
    b = s.call('add_clip', track=t2, media=ids['sticker'], start=0.5, dur=1.0)['clip']
    g = s.call('group_clips', clips=[a, b])['group']
    s.call('move_clip', clip=a, start=1.0)
    assert model.find_clip(s.p, b)[1]['start'] == pytest.approx(1.5)
    s.call('ungroup', group=g)
    s.call('set_track', track=t2, locked=True)
    with pytest.raises(ToolError):
        s.call('move_clip', clip=b, start=0.0)
    s.call('set_track', track=t2, locked=False, visible=False)
    s.call('move_track', track=t2, index=0)
    assert s.p['tracks'][0]['id'] == t2
    s.call('set_clip', clip=b, blend='screen')
    with pytest.raises(ToolError):
        s.call('set_clip', clip=b, blend='quatsch')


def test_effects_masks_transitions_text(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0)['clip']
    e1 = s.call('add_effect', target=c, type='glow', params={'radius': 20.0})['effect']
    e2 = s.call('add_effect', target=c, type='vignette')['effect']
    s.call('move_effect', target=c, effect=e2, index=0)
    assert [e['id'] for e in model.find_clip(s.p, c)[1]['effects']] == [e2, e1]
    s.call('set_effect', target=c, effect=e1, params={'intensity': 1.2}, mix=0.7)
    s.call('set_keyframe', clip=c, path='effects.%s.params.intensity' % e1, t=1.0, value=0.0, curve='expoOut')
    s.call('duplicate_effect', target=c, effect=e1)
    s.call('remove_effect', target=c, effect=e2)
    with pytest.raises(ToolError):
        s.call('add_effect', target=c, type='gibtsnicht')
    with pytest.raises(ToolError):
        s.call('add_effect', target=c, type='glow', params={'radius': 9999.0})
    m = s.call('add_mask', clip=c, type='shape', props={'shape': 'heart', 'feather': 0.02})['mask']
    s.call('set_keyframe', clip=c, path='masks.%s.w' % m, t=0, value=0.2)
    s.call('set_keyframe', clip=c, path='masks.%s.w' % m, t=1, value=0.9)
    s.call('add_mask', clip=c, type='freehand', props={'absolute': True, 'points': [[0.1, 0.1], [0.9, 0.2], [0.5, 0.9]]})
    c2 = s.call('add_clip', track=ids['video'], media=ids['b'], start=2.0, dur=1.0)['clip']
    s.call('set_transition', clip=c2, type='whip', dur=0.3, params={'direction': 'right'})
    with pytest.raises(ToolError):
        s.call('set_transition', clip=c2, type='quatsch')
    tt = s.call('add_track', kind='text')['track']
    tc = s.call('add_clip', track=tt, kind='text', text='Hallo', start=0.0, dur=2.0)['clip']
    s.call('set_text', clip=tc, props={'size': 80, 'anim_in': {'type': 'bounce'}, 'glow': {'on': True}})
    assert model.find_clip(s.p, tc)[1]['text']['anim_in']['type'] == 'bounce'
    s.call('add_effect', target='grade', type='contrast', params={'amount': 0.2})
    assert s.p['grade'][0]['type'] == 'contrast'


def test_undo_redo_and_autosave_recovery(session, lib):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0)['clip']
    s.call('move_clip', clip=c, start=1.0)
    s.call('undo')
    assert model.find_clip(s.p, c)[1]['start'] == 0.0
    s.call('redo')
    assert model.find_clip(s.p, c)[1]['start'] == 1.0
    s.call('undo')
    s.call('undo')
    with pytest.raises(KeyError):
        model.find_clip(s.p, c)
    s.call('redo')
    # Absturz simulieren: autosave ist neuer als project.json
    s2 = Session.open(lib, s.p['id'], recover=True)
    assert s2.recovered and any(cc['id'] == c for _, cc in model.all_clips(s2.p))
    s2.save()
    assert not os.path.exists(os.path.join(lib.path(s.p['id']), 'autosave.json'))


def test_versions_and_diff(session):
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0)['clip']
    v1 = s.call('save_version', note='erste Fassung')['v']
    s.call('add_effect', target=c, type='glow')
    v2 = s.call('save_version', note='mit Glow', author='ki')['v']
    d = s.call('diff_versions', a=v1, b=v2)
    assert any('Effekte' in line for line in d)
    s.call('restore_version', v=v1)
    assert model.find_clip(s.p, c)[1]['effects'] == []
    assert [v['note'] for v in s.call('list_versions')] == ['erste Fassung', 'mit Glow']


def test_presets_and_clipboard(session):
    s, ids = session, session.ids
    a = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=2.0)['clip']
    b = s.call('add_clip', track=ids['video'], media=ids['b'], start=2.0, dur=1.0)['clip']
    s.call('apply_preset', kind='grade', name='Dunkel & scharf')
    assert len(s.p['grade']) >= 5
    s.call('apply_preset', kind='shake', name='Mittel', target=a)
    s.call('apply_preset', kind='anim', name='Zoom-Punch', target=a)
    assert anim.is_animated(model.find_clip(s.p, a)[1]['transform']['scale'])
    s.call('apply_preset', kind='transition', name='Whip links', target=b)
    s.call('apply_preset', kind='curve', name='Velocity S-Kurve', target=a, path='transform.scale')
    s.call('apply_preset', kind='layout', name='Raster 2x2 Pop', target=b)
    s.call('apply_preset', kind='mask', name='Herz', target=b)
    s.call('save_preset', kind='stack', name='Mein Stapel', clip=a)
    assert any(p['name'] == 'Mein Stapel' for p in s.call('list_presets', kind='stack'))
    s.call('duplicate_preset', kind='stack', name='Mein Stapel', new_name='Mein Stapel 2')
    s.call('delete_preset', kind='stack', name='Mein Stapel 2')
    with pytest.raises(ToolError):
        s.call('delete_preset', kind='grade', name='Vintage')
    s.call('copy', what='effects', clip=a)
    s.call('paste', what='effects', target=b)
    assert any(e['type'] == 'shake' for e in model.find_clip(s.p, b)[1]['effects'])
    s.call('copy', what='animation', clip=a)
    s.call('paste', what='animation', target=b)
    assert anim.is_animated(model.find_clip(s.p, b)[1]['transform']['scale'])
    s.call('copy', what='graph', clip=a, path='transform.scale', t=0.0)
    s.call('paste', what='graph', target=b, path='transform.scale')


def test_library_create_rename_duplicate_delete_restore(lib):
    s = Session.new(lib, 'Alpha', 1080, 1920, 30)
    s.save()
    pid = s.p['id']
    lib.rename(pid, 'Beta')
    assert any(p['name'] == 'Beta' for p in lib.list_projects())
    q = lib.duplicate(pid)
    assert len(lib.list_projects()) == 2
    entry = os.path.basename(lib.delete(q))
    assert len(lib.list_projects()) == 1
    lib.restore(entry)
    assert len(lib.list_projects()) == 2


def test_tool_catalog_and_validation(session):
    names = {t['name'] for t in tools_catalog()}
    for n in ('add_clip', 'split_clip', 'trim_clip', 'set_keyframe', 'add_effect', 'add_mask', 'set_transition', 'set_speed',
              'undo', 'redo', 'save_version', 'apply_preset', 'copy', 'paste', 'snap_to_beats'):
        assert n in names
    with pytest.raises(ToolError):
        session.call('add_clip', track=session.ids['video'], media='gibtsnicht')
    with pytest.raises(ToolError):
        session.call('set_settings', width=1081)           # ungerade Breite wird abgelehnt (und zurückgenommen)
    assert session.p['settings']['width'] == 360
