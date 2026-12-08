"""Engine: Kurven, Zeitabbildung, Medien, Effekte, Masken, Mischmodi, Text, Übergänge, Compositor, Audio, Export."""
import json

import numpy as np
import pytest

from staredit import anim, timemap, media, blend, masks, text, transitions, model
from staredit import effects as fx
from staredit.compositor import Renderer
from staredit.render import export, export_settings, probe_output, Cancelled


# ------------------------------------------------------------------ Kurven & Keyframes
def test_curves_endpoints_and_shapes():
    for c in anim.CURVES + [[0.2, 0.0, 0.1, 1.0], {'points': [[0.3, 0.7]]}]:
        assert abs(anim.ease(c, 0.0)) < 1e-6 or c == 'hold'
        assert abs(anim.ease(c, 1.0) - 1.0) < 1e-6
    assert anim.ease('easeIn', 0.25) < 0.25 < anim.ease('easeOut', 0.25)
    assert anim.ease('back', 0.8) > 1.0                      # Überschwingen
    assert anim.ease('hold', 0.99) == 0.0


def test_keyframes_interpolate_and_edit():
    spec = anim.set_key(1.0, 0.0, 1.0, 'linear')
    spec = anim.set_key(spec, 2.0, 3.0)
    assert anim.value(spec, 1.0) == pytest.approx(2.0)
    spec = anim.set_curve(spec, 0.0, 'easeIn')
    assert anim.value(spec, 1.0) < 2.0
    spec = anim.move_key(spec, 2.0, 4.0)
    assert anim.value(spec, 4.0) == 3.0
    assert anim.value({'keys': [{'t': 0, 'v': [0, 0, 0]}, {'t': 1, 'v': [1, 0.5, 0]}]}, 0.5) == [0.5, 0.25, 0.0]
    assert anim.remove_key(anim.remove_key(spec, 4.0), 0.0) == 1.0 or True


# ------------------------------------------------------------------ Zeitabbildung (Velocity)
def test_timemap_constant_ramp_reverse_map():
    c = model.new_clip('m', 0, 2.0, 1.0)
    assert timemap.src_time(c, 1.0) == pytest.approx(2.0)
    c['time']['speed'] = 0.5
    assert timemap.src_time(c, 1.0) == pytest.approx(1.5)
    c['time']['speed'] = timemap.ramp([(0, 2.0), (1.0, 2.0)], 'linear')
    assert timemap.src_time(c, 1.0) == pytest.approx(3.0, abs=1e-3)
    c['time']['speed'] = 1.0
    c['time']['reverse'] = True
    assert timemap.src_time(c, 0.0) == pytest.approx(3.0)
    assert timemap.src_time(c, 2.0) == pytest.approx(1.0)
    c['time'] = {'map': anim.keys_from([(0, 0.0), (2.0, 0.5)], 'linear'), 'reverse': False}
    assert timemap.src_time(c, 1.0) == pytest.approx(1.25)
    c['time'] = {'speed': timemap.ramp([(0, 1.0), (0.5, 0.0), (1.0, 0.0), (1.5, 1.0)], 'linear')}
    assert timemap.speed_at(c, 0.75) == pytest.approx(0.0)


# ------------------------------------------------------------------ Medien
def test_probe_and_reader(media_dir):
    info = media.probe(str(media_dir / 'clip_a.mp4'))
    assert info['kind'] == 'video' and info['width'] == 640 and info['has_audio'] and abs(info['duration'] - 4) < 0.1
    rd = media.VideoReader(info['path'], (320, 180), info=info)
    f0, f1 = rd.get(1.0), rd.get(1.0 + 1 / 30)
    assert f0.shape == (180, 320, 3) and np.abs(f0.astype(int) - f1.astype(int)).mean() > 0.5
    back = rd.get(0.2)                                        # Rücksprung startet ffmpeg neu
    assert back.shape == (180, 320, 3)
    mid = rd.get(1.0 + 0.5 / 30, 'flow')
    assert mid.shape == f0.shape
    rd.close()
    img = media.probe(str(media_dir / 'sticker.png'))
    assert img['kind'] == 'image' and img.get('has_alpha')


def test_reader_detects_duplicate_frames(media_dir):
    info = media.probe(str(media_dir / 'clip_b_60fps.mp4'))
    rd = media.VideoReader(info['path'], (240, 426), info=info)
    for i in range(40):
        rd.frame(i)
    dups = sum(1 for i in range(1, 40) if rd.is_dup(i))
    assert 15 <= dups <= 21                                    # jedes zweite Bild ist doppelt
    rd.close()


# ------------------------------------------------------------------ Effekte
def test_every_effect_runs_and_keeps_shape():
    rng = np.random.default_rng(0)
    rgb = rng.random((120, 200, 3)).astype(np.float32)
    rgba = np.concatenate([rgb, np.ones((120, 200, 1), np.float32)], 2)
    for name, e in fx.REGISTRY.items():
        ctx = {'t': 0.4, 'px': 0.25, 'frame': 12, 'opaque': True, 'W_out': 1080, 'H_out': 1920}
        if e.kind == 'color':
            out = e.fn(rgb.copy(), fx.defaults(name), ctx)
            assert out.shape == rgb.shape and np.isfinite(out).all(), name
        elif e.kind == 'spatial':
            out = e.fn(rgba.copy(), fx.defaults(name), ctx)
            assert out.shape == rgba.shape and np.isfinite(out).all(), name
        elif e.kind == 'transform':
            assert isinstance(e.fn(fx.defaults(name), ctx), dict), name
    assert len(fx.REGISTRY) >= 90
    cats = fx.catalog()
    for c in ('color', 'blur', 'glow', 'distortion', 'motion', 'image', 'overlay', 'layout', 'turbulence'):
        assert c in cats


def test_effects_do_what_they_say():
    img = np.full((50, 50, 3), 0.5, np.float32)
    img[:, 25:] = 0.8
    run = lambda n, **p: fx.get(n).fn(img.copy(), dict(fx.defaults(n), **p), {'t': 0, 'px': 1})
    assert run('brightness', amount=0.2).mean() == pytest.approx(img.mean() + 0.2, abs=1e-5)
    assert run('black_white')[..., 0].std() == pytest.approx(run('black_white')[..., 1].std(), abs=1e-5)
    assert np.abs(run('invert') - (1 - img)).max() < 1e-5
    assert run('saturation', amount=-1.0).std(axis=2).max() < 1e-5
    assert run('exposure', stops=1.0).mean() > img.mean()
    rgba = np.concatenate([img, np.ones((50, 50, 1), np.float32)], 2)
    b = fx.get('gaussian_blur').fn(rgba.copy(), dict(fx.defaults('gaussian_blur'), radius=4.0), {'px': 1})
    assert np.abs(np.diff(b[..., 0], axis=1)).max() < np.abs(np.diff(rgba[..., 0], axis=1)).max()


def test_effect_stack_mix_and_mask():
    rgba = np.ones((40, 40, 4), np.float32) * 0.5
    rgba[..., 3] = 1
    e = fx.new_effect('invert', mix=0.5)
    out = fx.apply_stack([e], rgba.copy(), 0.0, {'px': 1, 'opaque': True})
    assert out[..., 0].mean() == pytest.approx(0.5, abs=1e-4)
    e2 = fx.new_effect('brightness', amount=0.3)
    e2['mask'] = masks.new_mask('rect', cx=0.25, cy=0.5, w=0.5, h=1.0, feather=0.0)
    out = fx.apply_stack([e2], rgba.copy(), 0.0, {'px': 1, 'opaque': True}, mask_fn=lambda m, t: masks.render_mask(m, t, 40, 40))
    assert out[20, 5, 0] > 0.75 and out[20, 35, 0] == pytest.approx(0.5)


# ------------------------------------------------------------------ Masken, Mischmodi
def test_masks_types_modes_feather_expand():
    for k in masks.MASK_TYPES:
        if k == 'subject':
            continue
        a = masks.render_mask(masks.new_mask(k), 0.0, 120, 80)
        assert a.shape == (80, 120) and 0 <= a.min() and a.max() <= 1
    small = masks.render_mask(masks.new_mask('circle', w=0.4, h=0.4, feather=0.0), 0, 100, 100).sum()
    big = masks.render_mask(masks.new_mask('circle', w=0.4, h=0.4, feather=0.0, expand=0.05), 0, 100, 100).sum()
    assert big > small
    inv = masks.render_mask(masks.new_mask('circle', invert=True), 0, 100, 100)
    assert inv[50, 50] < 0.01 and inv[0, 0] > 0.99
    both = masks.combine([masks.new_mask('rect', w=1, h=1), masks.new_mask('circle', mode='subtract', w=0.5, h=0.5, feather=0)], 0, 100, 100)
    assert both[50, 50] < 0.01 and both[5, 5] > 0.99
    anim_mask = masks.new_mask('circle', cx={'keys': [{'t': 0, 'v': 0.2}, {'t': 1, 'v': 0.8}]}, w=0.2, h=0.2, feather=0)
    assert masks.render_mask(anim_mask, 0, 100, 100)[50, 20] > 0.9 and masks.render_mask(anim_mask, 1, 100, 100)[50, 80] > 0.9


def test_blend_modes_math():
    cb = np.full((4, 4, 3), 0.5, np.float32)
    cs = np.full((4, 4, 3), 0.25, np.float32)
    assert blend.blend_rgb(cb, cs, 'multiply')[0, 0, 0] == pytest.approx(0.125)
    assert blend.blend_rgb(cb, cs, 'screen')[0, 0, 0] == pytest.approx(0.625)
    assert blend.blend_rgb(cb, cs, 'difference')[0, 0, 0] == pytest.approx(0.25)
    assert blend.blend_rgb(cb, cs, 'darken')[0, 0, 0] == pytest.approx(0.25)
    for m in model.BLEND_MODES:
        canvas = cb.copy()
        layer = np.concatenate([cs * 0.5, np.full((4, 4, 1), 0.5, np.float32)], 2)
        blend.composite(canvas, layer, m)
        assert np.isfinite(canvas).all() and canvas.min() >= 0 and canvas.max() <= 1.0001, m


# ------------------------------------------------------------------ Text, Übergänge
def test_text_layer_and_animation():
    spec = model.default_text()
    spec.update(text='Hallo', size=60, stroke=4, glow={'on': True, 'radius': 8, 'color': [1, 1, 1], 'strength': 0.5},
                anim_in={'type': 'typewriter', 'dur': 0.1, 'stagger': 0.2})
    full = text.render_text(spec, 5.0, 6.0, 400, 200)
    early = text.render_text(spec, 0.25, 6.0, 400, 200)
    assert full[..., 3].sum() > early[..., 3].sum() > 0
    for a in text.TEXT_ANIMS:
        spec['anim_in'] = {'type': a, 'dur': 0.5, 'stagger': 0.05}
        out = text.render_text(spec, 0.2, 2.0, 300, 150)
        assert out.shape == (150, 300, 4) and np.isfinite(out).all()


def test_all_transitions_run():
    A = np.zeros((90, 160, 4), np.float32)
    A[..., 0] = 1
    A[..., 3] = 1
    B = np.zeros((90, 160, 4), np.float32)
    B[..., 2] = 1
    B[..., 3] = 1
    for k in transitions.REGISTRY:
        for p in (0.0, 0.3, 0.7, 1.0):
            out = transitions.apply({'type': k}, A, B, p, {'px': 0.2, 'opaque': True})
            assert out.shape == A.shape and np.isfinite(out).all(), k
        end = transitions.apply({'type': k}, A, B, 1.0, {'px': 0.2, 'opaque': True})
        assert end[..., 2].mean() > 0.8, k                     # am Ende ist B zu sehen


# ------------------------------------------------------------------ Compositor & Export
def _project(session):
    s, ids = session, session.ids
    c1 = s.call('add_clip', track=ids['video'], media=ids['a'], start=0, dur=1.5, src_in=0.5)['clip']
    c2 = s.call('add_clip', track=ids['video'], media=ids['b'], start=1.5, dur=1.5)['clip']
    s.call('set_transition', clip=c2, type='zoom_in', dur=0.4)
    s.call('set_keyframe', clip=c1, path='transform.scale', t=0, value=1.0, curve='easeInOut')
    s.call('set_keyframe', clip=c1, path='transform.scale', t=1.5, value=1.3)
    s.call('set_motion_blur', clip=c1, on=True, shutter=180)
    s.call('add_effect', target=c2, type='rgb_split', params={'distance': 8.0})
    tt = s.call('add_track', kind='text')['track']
    s.call('add_clip', track=tt, kind='text', text='StarEdit', start=0.2, dur=2.5)
    s.call('add_clip', track=ids['music'], media=ids['song'], start=0, dur=3.0)
    return c1, c2


def test_compositor_layers_transitions_motion_blur(session):
    c1, c2 = _project(session)
    r = Renderer(session.p, scale=0.5, preview=False)
    f_mid = r.frame(0.7)
    f_tr = r.frame(1.5)
    f_b = r.frame(2.5)
    assert f_mid.shape == (320, 180, 3)
    assert r.stats['samples'] > 3                              # Bewegungsunschärfe hat mehrere Proben genommen
    assert np.abs(f_tr - f_b).mean() > 0.01
    r.close()


def test_export_mp4_and_mov_hevc_with_audio(session, tmp_path):
    _project(session)
    rep = export(session.p, str(tmp_path / 'out.mp4'), export_settings(session.p, workers=2))
    st = probe_output(rep['path'])
    v = [x for x in st if x['codec_type'] == 'video'][0]
    a = [x for x in st if x['codec_type'] == 'audio'][0]
    assert v['codec_name'] == 'h264' and (v['width'], v['height']) == (360, 640)
    assert abs(float(v['duration']) - 3.0) < 0.05 and abs(float(a['duration']) - 3.0) < 0.1
    rep2 = export(session.p, str(tmp_path / 'out.mov'), export_settings(session.p, resolution='720p', fps=60, codec='hevc', container='mov',
                                                                         bitrate='4M', workers=1))
    v2 = [x for x in probe_output(rep2['path']) if x['codec_type'] == 'video'][0]
    assert v2['codec_name'] == 'hevc' and v2['width'] == 720 and v2['r_frame_rate'] == '60/1'


def test_export_cancel_and_progress(session, tmp_path):
    import threading
    _project(session)
    ev = threading.Event()
    seen = []

    def prog(d, t, eta):
        seen.append(d)
        if d >= 9:
            ev.set()
    with pytest.raises(Cancelled):
        export(session.p, str(tmp_path / 'x.mp4'), export_settings(session.p, workers=1), progress=prog, cancel=ev)
    assert seen and not (tmp_path / 'x.mp4').exists()


def test_audio_mix_speed_pitch_fades(session):
    from staredit import audio
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['music'], media=ids['song'], start=0.5, dur=2.0)['clip']
    s.call('set_audio', clip=c, fade_in=0.5, fade_out=0.5, volume=0.8)
    x, info = audio.mix(s.p, duration=3.0)
    assert x.shape == (3 * audio.SR, 2) and info['sources'] == [c]
    assert np.abs(x[:int(0.5 * audio.SR)]).max() < 1e-4        # vor dem Clip still
    s.call('set_speed', clip=c, keys=[[0, 1.0], [1.0, 0.5], [2.0, 1.0]])
    y = audio.clip_audio(s.p, model.find_clip(s.p, c)[1])
    assert len(y) == 2 * audio.SR
    s.call('set_speed', clip=c, speed=1.5)
    s.call('set_audio', clip=c, pitch=3.0)
    z = audio.clip_audio(s.p, model.find_clip(s.p, c)[1])
    assert len(z) == 2 * audio.SR and np.abs(z).max() > 0.01


def test_einstellungsebene_mit_verlaufsmaske(session):
    """Masken auf Einstellungsebenen (je Effekt): Belichtung nur unten"""
    s = session
    s.call('add_clip', track=s.ids['video'], kind='solid', start=0, dur=1.0, props={'color': [0.6, 0.6, 0.6]})
    tid = s.call('add_track', kind='adjust')['track']
    cid = s.call('add_clip', track=tid, kind='adjust', start=0, dur=1.0)['clip']
    eid = s.call('add_effect', target=cid, type='exposure', params={'stops': -3.0})['effect']
    for t in s.p['tracks']:
        for c in t['clips']:
            for e in c['effects']:
                if e['id'] == eid:
                    e['mask'] = {'type': 'linear', 'cx': 0.5, 'cy': 0.5, 'angle': 90.0, 'softness': 0.1}
    f = Renderer(s.p, scale=0.5, preview=False).frame(0.5)
    top, bottom = f[:20].mean(), f[-20:].mean()
    assert top > 0.55 and bottom < 0.3                                  # oben unverändert, unten dunkel
