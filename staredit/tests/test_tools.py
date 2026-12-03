"""Werkzeug-API: Timeline-Bearbeitung, Keyframes, Effekte, Masken, Presets, Kopieren/Einfügen, Undo/Redo, Versionen, Bibliothek."""
import os

import numpy as np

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


def test_chunked_upload_resume_and_join(tmp_path, media_dir):
    """großer Upload in Stücken: Abbruch, falscher Versatz, Fortsetzen, Abschluss; HTTP-Weg wie in der Oberfläche;
    Teile eines Videos verbinden"""
    import io
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from staredit import uploads
    from staredit.library import Library
    from staredit.media import join_videos, probe
    from staredit.server import App, make_handler
    from staredit.tools import Session
    data = os.urandom(3 * 1024 * 1024 + 12345)
    d = str(tmp_path / 'proj')
    st = uploads.start(d, 'gross.mp4', len(data))
    uid = st['upload']
    st = uploads.write_chunk(d, uid, 0, io.BytesIO(data[:1000000]), 1000000)
    assert st['received'] == 1000000
    st = uploads.write_chunk(d, uid, 5, io.BytesIO(b'x' * 10), 10)            # falscher Versatz: nichts geschrieben
    assert st.get('conflict') and st['received'] == 1000000
    st = uploads.write_chunk(d, uid, 1000000, io.BytesIO(data[1000000:1500000]), 2000000)   # Verbindung reißt ab
    assert st['received'] == 1500000
    st = uploads.write_chunk(d, uid, st['received'], io.BytesIO(data[1500000:]), len(data) - 1500000)
    assert st['done']
    dst, info = uploads.finish(d, uid)
    assert open(dst, 'rb').read() == data
    # über HTTP (wie die Web-Oberfläche): Start, Stücke per PUT, Stand abfragen, Abschluss mit Import
    lib = Library(str(tmp_path / 'lib'))
    s = Session.new(lib, 'Upload', 540, 960, 30)
    s.save()
    srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(App(lib)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:%d/api/p/%s' % (srv.server_address[1], s.p['id'])
    clip = open(media_dir / 'clip_a.mp4', 'rb').read()

    def call(url, method='GET', body=None, ctype=None):
        req = urllib.request.Request(url, data=body, method=method, headers={'Content-Type': ctype} if ctype else {})
        try:
            return json.loads(urllib.request.urlopen(req).read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read())
    st = call(base + '/upload/start', 'POST', json.dumps({'name': 'clip.mp4', 'size': len(clip), 'person': 'Hyunjin'}).encode(), 'application/json')
    step = 40000
    while st['received'] < st['size']:
        o = st['received']
        st = call('%s/upload/%s?offset=%d' % (base, st['upload'], o), 'PUT', clip[o:o + step])
    assert call('%s/upload/%s' % (base, st['upload']))['done']
    r = call('%s/upload/%s/finish' % (base, st['upload']), 'POST', b'')
    srv.shutdown()
    assert r['imported'][0]['kind'] == 'video'
    m = r['project']['media'][r['imported'][0]['media']]
    assert m['tags']['person'] == ['Hyunjin']
    # Teile verbinden: gleiche Art verlustfrei, verschiedene Größen neu kodiert
    out = join_videos([str(media_dir / 'clip_a.mp4'), str(media_dir / 'clip_a.mp4')], str(tmp_path / 'zwei.mp4'))
    assert abs(probe(out)['duration'] - 8.0) < 0.2
    out2 = join_videos([str(media_dir / 'clip_a.mp4'), str(media_dir / 'clip_b_60fps.mp4')], str(tmp_path / 'gemischt.mp4'))
    i2 = probe(out2)
    assert (i2['width'], i2['height']) == (640, 360) and abs(i2['duration'] - 7.0) < 0.3 and i2['has_audio']


def test_transition_presets_from_reference_library(session):
    """Übergang aus einer Vorlage als Preset speichern und an einem beliebigen Schnitt anwenden (Schwarzbild + Zoom-Stoß)"""
    from staredit import transfer_presets as tp
    n = 20
    cam = [[0.0, 0.0, 1.0, 0.0, 0.0]] * n
    for i in (7, 8, 9):
        cam[i] = [0.0, 0.0, 1.08, 0.0, 0.001]                              # Zoom-Stoß vor dem Schnitt
    dark = [False] * n
    dark[10] = True                                                         # Schwarzbild am Schnitt
    prof = {'fps': 30, 'n': n, 'size': [256, 256], 'bounds': [0, 10, n], 'cam': cam, 'rel': [[1.0, 1.0]] * n, 'dark': dark,
            'bars': {}, 'rgb': [[0.0, 0.0]] * n, 'fx': [1.0 if d else 0.0 for d in dark],
            'tone': [[5, 25, 50, 75, 95, 0, 5, 0, 5]] * n}
    pres = tp.extract(prof, 'Testvorlage')
    assert len(pres) == 1 and 'Zoom-Stoß' in pres[0]['labels'] and 'Schwarzbild' in pres[0]['labels']
    tp.save(session.lib.root, pres)
    assert any(p['name'] == pres[0]['name'] for p in session.call('list_transition_presets'))
    a = session.call('add_clip', track=session.ids['video'], media=session.ids['a'], start=0.0, dur=2.0)['clip']
    b = session.call('add_clip', track=session.ids['video'], media=session.ids['b'], start=2.0, dur=2.0)['clip']
    r = session.call('set_transition', clip=b, type='vorlage', params={'preset': pres[0]['name']})
    assert r['transition']['type'] == 'vorlage'
    from staredit.compositor import Renderer
    rr = Renderer(session.p, scale=0.5, project_dir=session.dir)
    at_cut = rr.frame(2.0)
    before = rr.frame(2.0 - 1 / 30.0)                                      # letztes Bild vor dem Schnitt: Zoom aufgebaut
    plain = rr.frame(2.0 - 1 / 30.0, skip_ref=True)                      # ohne die Ebenen des Übergangs
    rr.close()
    assert at_cut.mean() < 0.06                                             # Schwarzbild der Vorlage am Schnitt
    assert np.abs(before - plain).mean() > 0.01                             # Zoom-Stoß vor dem Schnitt verändert das Bild


def test_bad_inputs_give_clear_errors_and_keep_project_valid(session):
    """Zufallstest-Funde: kaputte Eingaben -> verständliche Meldung (ToolError), Projekt bleibt gültig und renderbar"""
    from staredit.compositor import Renderer
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=1.0)['clip']
    adj = s.call('add_track', kind='adjust')['track']
    bad = [
        ('set_value', dict(clip=c, path='transform.x', value=None)),             # früher: Absturz beim Rendern
        ('set_value', dict(clip=c, path='transform.scale', value='groß')),
        ('set_value', dict(clip=c, path='effects', value=1)),
        ('set_keyframe', dict(clip=c, path='transform.scale', value=1.2)),       # ohne Zeit
        ('set_keyframe', dict(clip=c, path='transform.scale', value=[1, 2], t=0.5)),
        ('set_speed', dict(clip=c, keys=[[0, 'schnell']])),
        ('set_time_map', dict(clip=c, keys='abc')),
        ('add_clip', dict(track=ids['video'], kind='adjust', dur=1.0)),          # Einstellungsebene auf Bildspur
        ('add_clip', dict(track=adj, media=ids['a'], dur=1.0)),                  # Video auf Einstellungsspur
        ('add_clip', dict(track=ids['video'], kind='bogus')),
        ('add_clip', dict(track=ids['video'], media=ids['a'], props={'kind': 'adjust'})),
        ('duplicate_clip', dict(clip=c, track=adj)),
        ('save_preset', dict(kind='text', name='x', clip=c)),                   # kein Textclip
        ('save_preset', dict(kind='curve', name='x', clip=c, path='transform.x')),
        ('set_settings', dict(background='rot')),
        ('set_clip', dict(clip='cBOGUS', name='x')),
        ('set_keyframe', dict(clip=c, path='transform.scale')),                 # Pflichtwert fehlt
        ('delete_keyframe', dict(clip=c, path='transform.x', t=0.0)),            # früher: Wert wurde None
        ('set_motion_blur', dict(clip=c, samples=0)),                           # früher: NaN im Bild
        ('set_motion_blur', dict(clip=c, shutter=-10)),
        ('set_transition', dict(clip=c, type='whip', curve='bogus')),           # früher: Absturz beim Rendern
        ('set_transition', dict(clip=c, type='whip', dur=0)),
        ('tag_media', dict(media=ids['a'], crop=[0, 0, 1, 1])),                  # früher: Division durch 0
        ('tag_media', dict(media=ids['song'], crop=[0, 0, 100, 100])),
        ('add_effect', dict(target=c, type='brightness', params={'amount': 'viel'})),
        ('add_effect', dict(target=c, type='brightness', mix='x')),
        ('save_preset', dict(kind='effect', name='kaputt', data=[1, 2])),
        ('save_preset', dict(kind='transition', name='kaputt', data={'type': 'gibtsnicht'})),
    ]
    for name, args in bad:
        before = s.snapshot_json()
        with pytest.raises(ToolError):
            s.call(name, **args)
        assert s.snapshot_json() == before, name
    # Ton auf eine Bildspur kopieren: abgelehnt
    sc = s.call('add_clip', track=ids['music'], media=ids['song'], start=0.0, dur=1.0)['clip']
    with pytest.raises(ToolError):
        s.call('duplicate_clip', clip=sc, track=ids['video'])
    # kaputtes Preset (von Hand in die Bibliothek gelegt): Anwenden gibt Meldung, Projekt bleibt
    s.presets.save('effect', 'handgemacht', {'type': 'gibtsnicht', 'params': {}})
    before = s.snapshot_json()
    with pytest.raises(ToolError):
        s.call('apply_preset', kind='effect', name='handgemacht', target=c)
    assert s.snapshot_json() == before
    # Keyframes als Objekte {t, v} gehen jetzt auch
    s.call('set_speed', clip=c, keys=[{'t': 0, 'v': 1.0}, {'t': 1.0, 'v': 0.5, 'i': 'easeOut'}])
    assert anim.is_animated(model.find_clip(s.p, c)[1]['time']['speed'])
    assert model.validate(s.p) == []
    r = Renderer(s.p, scale=0.2, preview=True, project_dir=s.dir)
    assert np.isfinite(r.frame(0.5)).all()
    r.close()


def test_old_broken_project_stays_editable_and_renders(session):
    """Projekt mit altem Fehler (Einstellungsebene auf Bildspur, kaputter Wert): weiter bearbeitbar, rendert"""
    from staredit.compositor import Renderer
    from staredit.effects import base as fxb
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=1.0)['clip']
    vt = next(t for t in s.p['tracks'] if t['id'] == ids['video'])
    bad = model.new_clip(None, 0.0, 1.0, kind='adjust')
    bad['effects'] = [fxb.new_effect('brightness')]
    vt['clips'].append(bad)
    model.find_clip(s.p, c)[1]['transform']['x'] = None
    assert model.validate(s.p)                                                  # alter Fehler wird erkannt …
    s.call('set_clip', clip=c, name='geht noch')                                # … blockiert aber keine Änderung
    with pytest.raises(ToolError):
        s.call('set_value', clip=c, path='transform.y', value=None)             # neue Fehler weiter abgelehnt
    r = Renderer(s.p, scale=0.2, preview=True, project_dir=s.dir)
    assert np.isfinite(r.frame(0.5)).all()
    r.close()


def test_session_lock_parallel_jobs(session):
    """KI-Job ändert das Projekt, gleichzeitig liest die Oberfläche: nie halb geänderte Stände"""
    import json
    import threading
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0.0, dur=1.0)['clip']
    errs = []

    def writer():
        try:
            for k in range(150):
                s.bulk('Job %d' % k, lambda p, k=k: p['media'].update({'tmp%d' % (k % 7): {'kind': 'image', 'path': '-', 'duration': 1.0}})
                       or p['media'].pop('tmp%d' % ((k + 3) % 7), None))
                s.call('set_value', clip=c, path='transform.x', value=(k % 10) / 100.0)
        except Exception as e:                       # pragma: no cover
            errs.append(e)

    def reader():
        try:
            for _ in range(300):
                json.loads(s.snapshot_json())
        except Exception as e:                       # pragma: no cover
            errs.append(e)
    th = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errs


def test_server_rejects_bad_requests_cleanly(tmp_path):
    """kaputte Anfragen an den Server: verständliche 400-Meldung statt Absturz (500) oder riesiger Vorschau"""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from staredit.server import App, make_handler
    lib = Library(str(tmp_path / 'lib'))
    s = Session.new(lib, 'Server', 360, 640, 30)
    s.save()
    srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(App(lib)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:%d/api/p/%s' % (srv.server_address[1], s.p['id'])

    def call(url, method='GET', body=None):
        req = urllib.request.Request(url, data=body, method=method)
        try:
            r = urllib.request.urlopen(req)
            return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    try:
        for url, method, body in [
                (base + '/frame?t=abc', 'GET', None),
                (base + '/version', 'GET', None),
                (base + '/tool', 'POST', b'kaputt'),
                (base + '/tool', 'POST', b'[1, 2]'),
                (base + '/tool', 'POST', json.dumps({'name': 'add_clip', 'args': [1]}).encode()),
                (base + '/calibrate', 'POST', json.dumps({'rounds': 'x'}).encode()),
                (base + '/export', 'POST', json.dumps({'fps': 'abc'}).encode()),
                (base + '/export', 'POST', json.dumps({'codec': 'xyz'}).encode()),
                (base + '/upload/0123456789abcdef?offset=x', 'PUT', b'abc')]:
            code, data = call(url, method, body)
            assert code == 400, (url, code, data[:200])
            assert 'error' in json.loads(data)
        code, data = call(base + '/frame?t=0&w=99999')                       # Vorschau wird begrenzt, kein Speicherfehler
        assert code == 200 and data[:2] == b'\xff\xd8'
    finally:
        srv.shutdown()
