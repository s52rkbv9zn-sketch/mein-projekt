"""Zufallstest der Werkzeug-API (Fuzzing): viele Aufrufe mit plausiblen und kaputten Eingaben, dazwischen Rendern.
Sammelt Abstürze (alles außer ToolError und deutschen Fehlermeldungen), Änderungen, die die Prüfung ablehnen musste,
und Renderfehler. Aufruf:  cd staredit && python3 tests/fuzz_tools.py [SEED] [AUFRUFE]
Kaputte Projekte zum Nachstellen landen als render_fail_<seed>_<schritt>.json im Ausgabeordner (FUZZ_OUT, sonst Temp)."""
import json
import os
import random
import subprocess
import sys
import tempfile
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from staredit import model  # noqa: E402
from staredit.effects import base as fxb  # noqa: E402
from staredit import transitions as tr_mod  # noqa: E402
from staredit.library import Library  # noqa: E402
from staredit.tools import Session, ToolError, TOOLS  # noqa: E402
from staredit.compositor import Renderer  # noqa: E402
from staredit.presets import KINDS  # noqa: E402


def make_media(d):
    """kleine künstliche Testmedien (wie in conftest.py)"""
    def ff(*a):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *a], check=True)
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, 'song.wav')):
        ff('-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=30:duration=4', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=4',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', os.path.join(d, 'clip_a.mp4'))
        ff('-f', 'lavfi', '-i', 'testsrc2=size=480x854:rate=30:duration=3', '-vf', 'fps=60', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
           os.path.join(d, 'clip_b_60fps.mp4'))
        from PIL import Image, ImageDraw
        im = Image.new('RGBA', (300, 300), (0, 0, 0, 0))
        ImageDraw.Draw(im).ellipse((20, 20, 280, 280), fill=(255, 80, 160, 255))
        im.save(os.path.join(d, 'sticker.png'))
        ff('-f', 'lavfi', '-i', 'sine=frequency=220:duration=8', '-c:a', 'pcm_s16le', os.path.join(d, 'song.wav'))
    return d


OUT = os.environ.get('FUZZ_OUT') or tempfile.mkdtemp(prefix='fuzz_out')
MEDIA = make_media(os.environ.get('FUZZ_MEDIA') or os.path.join(tempfile.gettempdir(), 'staredit_fuzz_media'))
SKIP = {'import_media', 'calibrate', 'reference_to_tracks', 'effect_catalog', 'transition_catalog', 'list_media', 'refresh_media'}
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
rng = random.Random(seed)
lib = Library(tempfile.mkdtemp(prefix='fz'))
s = Session.new(lib, 'Fuzz', rng.choice([360, 540, 1080]), rng.choice([640, 960, 1080]), rng.choice([24, 30, 60]))
ids = {}
for f, person in (('clip_a.mp4', 'A'), ('clip_b_60fps.mp4', 'B'), ('sticker.png', None), ('song.wav', None)):
    ids[f] = s.call('import_media', path=os.path.join(MEDIA, f), person=person)['media']

EFFECTS = list(fxb.REGISTRY)
TRANS = list(tr_mod.REGISTRY) + ['none', 'vorlage', 'bogus']
CURVES = ['linear', 'easeIn', 'easeOut', 'easeInOut', 'hold', 'bounce', 'elastic', 'bogus']
MASKS = ['circle', 'rect', 'polygon', 'freehand', 'shape', 'linear', 'radial', 'subject', 'bogus']


def clips():
    return [c for t in s.p['tracks'] for c in t['clips']]


def rclip():
    cs = clips()
    if not cs or rng.random() < 0.04:
        return 'cBOGUS'
    return rng.choice(cs)['id']


def rtrack():
    if rng.random() < 0.04:
        return 'tBOGUS'
    return rng.choice(s.p['tracks'])['id'] if s.p['tracks'] else 'tBOGUS'


def rfloat(lo=-1.0, hi=8.0):
    r = rng.random()
    if r < 0.05:
        return rng.choice([0.0, -0.5, 1e-4, 1000.0, float('nan')]) if rng.random() < 0.3 else 0.0
    return round(rng.uniform(lo, hi), 3)


def eff_of(cid):
    if cid == 'grade':
        lst = s.p.get('grade') or []
    else:
        c = next((c for c in clips() if c['id'] == cid), None)
        lst = (c or {}).get('effects', [])
    return lst


def rpath(cid):
    c = next((c for c in clips() if c['id'] == cid), None)
    opts = ['transform.x', 'transform.y', 'transform.scale', 'transform.rotation', 'transform.opacity', 'transform.anchor_x',
            'transform.crop_l', 'transform.skew_x', 'time.speed', 'audio.volume', 'bogus.path']
    if c:
        for e in c.get('effects', []):
            ps = list(fxb.defaults(e['type']))
            if ps:
                opts.append('effects.%s.params.%s' % (e['id'], rng.choice(ps)))
            opts.append('effects.%s.mix' % e['id'])
        for m in c.get('masks', []):
            opts.append('masks.%s.%s' % (m['id'], rng.choice(['cx', 'cy', 'w', 'h', 'feather', 'rotation'])))
        if c.get('object3d') or rng.random() < 0.2:
            opts.append('object3d.' + rng.choice(['rot_x', 'rot_y', 'rot_z', 'size', 'fov', 'light', 'depth', 'repeat', 'bogus']))
    return rng.choice(opts)


def rvalue():
    r = rng.random()
    if r < 0.6:
        return rfloat(-2, 3)
    if r < 0.8:
        return {'keys': [{'t': 0.0, 'v': rfloat(0, 2)}, {'t': rfloat(0.1, 2), 'v': rfloat(0, 2)}]}
    return rng.choice(['text', None, [1, 2], True])


def args_for(name, params):
    a = {}
    for p in params:
        n = p['name']
        if not p['required'] and rng.random() < 0.45:
            continue
        if n == 'clip':
            v = rclip()
        elif n == 'clips':
            v = [rclip() for _ in range(rng.randint(1, 3))]
        elif n == 'track':
            v = rtrack()
        elif n == 'media':
            v = rng.choice(list(ids.values()) + ['mBOGUS'])
        elif n == 'target':
            v = rng.choice([rclip(), 'grade'])
        elif n == 'effect':
            tgt = a.get('target') or rclip()
            lst = eff_of(tgt)
            v = rng.choice(lst)['id'] if lst and rng.random() < 0.9 else 'eBOGUS'
        elif n == 'type':
            v = rng.choice(EFFECTS) if name == 'add_effect' else rng.choice(TRANS) if name == 'set_transition' else \
                rng.choice(MASKS) if name == 'add_mask' else rng.choice(['x'])
        elif n == 'kind':
            v = rng.choice(['video', 'audio', 'text', 'adjust', 'media', 'image', 'null', 'bogus']) if name in ('add_track', 'add_clip') else \
                rng.choice(list(KINDS) + ['bogus']) if 'preset' in name else rng.choice(['user', 'beat', 'drop'])
        elif n in ('t', 'T', 'at', 'start', 'new_t'):
            v = rfloat(-0.5, 8)
        elif n in ('dur', 'length', 'amount', 'duration'):
            v = rfloat(-0.5, 4)
        elif n == 'path':
            v = rpath(a.get('clip') or rclip())
        elif n == 'value':
            v = rvalue()
        elif n == 'curve':
            v = rng.choice(CURVES)
        elif n == 'edge':
            v = rng.choice(['start', 'end', 'mid'])
        elif n == 'index':
            v = rng.randint(-2, 6)
        elif n in ('params', 'props'):
            if name in ('add_effect', 'set_effect'):
                et = rng.choice(EFFECTS)
                dd = fxb.defaults(et)
                v = {k: (rfloat(-1, 2) if isinstance(x, (int, float)) and not isinstance(x, bool) else x) for k, x in list(dd.items())[:2]}
            elif name in ('add_mask', 'set_mask'):
                v = {k: rfloat(-0.5, 1.5) for k in rng.sample(['cx', 'cy', 'w', 'h', 'feather', 'rotation'], 2)}
                if rng.random() < 0.3:
                    v['mode'] = rng.choice(['add', 'subtract', 'intersect', 'bogus'])
            elif name == 'set_text':
                v = rng.choice([{'text': 'Hallo'}, {'size': rfloat(-10, 200)}, {'color': [1, 0, 0]}, {'bogus': 1},
                                {'anim_in': {'type': 'pop', 'dur': 0.3}}])
            elif name == 'set_transition':
                v = rng.choice([{}, {'preset': 'gibtsnicht'}, {'dir': 'left'}, {'direction': rng.choice(['up', 'down', 'x', 3])},
                                {'zoom_out': rfloat(-1, 3), 'blur': rfloat(-1, 2)}, {'light': 'x'}])
            else:
                v = {}
        elif n == 'recipe':
            from staredit import combo
            v = rng.choice(list(combo.RECIPES) + ['bogus'])
        elif n == 'op':
            v = rng.choice(['reverse', 'stretch', 'duplicate', 'loop', 'shift', 'offset', 'bogus'])
        elif n == 'parent':
            v = rng.choice([rclip(), None, 'cBOGUS'])
        elif n in ('alpha', 'factor', 'pivot', 't0', 't1', 'dt', 'dv'):
            v = rng.choice([rfloat(-1, 3), None, 'x'])
        elif n in ('count', 'before', 'after'):
            v = rng.choice([0, 1, 3, 12, 99, -2])
        elif n == 'direction':
            v = rng.choice([1, -1, 'left', 0])
        elif n == 'shape' and name == 'object3d':
            v = rng.choice(['cube', 'plate', 'sphere', 'tube', 'bogus', None])
        elif n in ('rot_x', 'rot_y', 'rot_z', 'size', 'depth', 'height', 'fov', 'light', 'inside', 'repeat', 'aspect'):
            v = rng.choice([None, rfloat(-400, 400), rfloat(0, 2), 'x'])
        elif n == 'face':
            v = rng.choice(['front', 'right', 'top', 'bogus', None])
        elif n == 'face_media':
            v = rng.choice([None, rng.choice(list(s.p['media']) or ['m']), 'mBOGUS'])
        elif n in ('face_src_in',):
            v = rng.choice([0, rfloat(-1, 20), 'x'])
        elif n == 'off':
            v = rng.random() < 0.15
        elif n == 'pingpong':
            v = rng.random() < 0.5
        elif n == 'prefix':
            v = rng.choice(['transform', '', 'effects', 'bogus', 'transform.x'])
        elif n == 'keys':
            v = [{'t': 0.0, 'v': rfloat(0.2, 3)}, {'t': rfloat(0.1, 2), 'v': rfloat(0.2, 3)}]
            if rng.random() < 0.2:
                v = []
        elif n in ('speed',):
            v = rfloat(-1, 5)
        elif n in ('reverse', 'mute', 'on', 'visible', 'locked', 'muted', 'snap', 'ripple', 'force', 'all', 'fit_source', 'keep_pitch'):
            v = rng.random() < 0.5
        elif n == 'interp':
            v = rng.choice(['nearest', 'blend', 'flow', 'ai', 'bogus'])
        elif n in ('name', 'note', 'label', 'new_name', 'person'):
            v = rng.choice(['A', 'Test', '', 'Ü ß 名前'])
        elif n == 'what':
            v = rng.choice(['effects', 'settings', 'animation', 'graph', 'grade', 'clip', 'bogus'])
        elif n == 'v':
            v = rng.randint(-1, 4)
        elif n in ('a', 'b'):
            v = rng.choice([1, 2, 'aktuell', 99])
        elif n in ('width', 'height'):
            v = rng.choice([0, 2, 361, 720, 1080, 4000, -5])
        elif n == 'fps':
            v = rng.choice([24, 30, 60, 0, -1, 23.976])
        elif n in ('volume', 'pitch', 'fade_in', 'fade_out', 'shutter', 'mix', 'strength', 'tolerance', 'mix'):
            v = rfloat(-1, 3)
        elif n == 'samples':
            v = rng.choice([1, 4, 0, -2, 64])
        elif n == 'mask':
            c = next((c for c in clips() if c.get('masks')), None)
            v = rng.choice(c['masks'])['id'] if c and name != 'set_effect_mask' else (rng.choice([None, {'type': 'circle'}]))
        elif n == 'group':
            v = rng.choice([c.get('group') for c in clips() if c.get('group')] or ['gBOGUS'])
        elif n == 'background':
            v = rng.choice([[0, 0, 0], [1, 1, 1], 'red'])
        elif n == 'color':
            v = rng.choice([[1, 0, 0], '#ff0000', None])
        elif n in ('fit',):
            v = rng.choice(['cover', 'contain', 'stretch', 'none', 'bogus'])
        elif n == 'blend':
            v = rng.choice(['normal', 'screen', 'multiply', 'bogus'])
        elif n == 'text':
            v = rng.choice(['Hallo', None, {'text': 'x'}])
        elif n == 'kinds':
            v = ['beat']
        elif n == 'preset':
            v = rng.choice(['gibtsnicht'])
        elif n == 'crop':
            v = rng.choice([[0, 0, 1, 1], None, [0.1, 0.1, 0.8, 0.8]])
        elif n == 'dedupe':
            v = rng.random() < 0.5
        elif n == 'content':
            v = rng.choice(['all', 'person', 'bogus'])
        elif n == 'align':
            v = rfloat(-0.5, 1.5)
        elif n == 'src_in':
            v = rfloat(-1, 5)
        elif n == 'data':
            v = rng.choice([None, {}, [1, 2]])
        elif n == 'author':
            v = rng.choice(['nutzer', 'ki'])
        elif n == 'rounds':
            v = 1
        else:
            v = p['default']
        a[n] = v
    return a


errors = {}
invalid = {}
benign = set()
GERMAN = ('nicht', 'ungültig', 'unbekannt', 'fehlt', 'kein', 'Preset', 'Version', 'Spurart')
render_err = {}
names = [n for n in TOOLS if n not in SKIP]
# erst etwas Material in die Timeline
vt = s.p['tracks'][0]['id']
for k in range(4):
    s.call('add_clip', track=vt, media=ids['clip_a.mp4' if k % 2 == 0 else 'clip_b_60fps.mp4'], start=k * 1.0, dur=1.0)
s.call('add_clip', track=s.p['tracks'][1]['id'], media=ids['song.wav'], start=0.0, dur=4.0)
ok_calls = 0
for step in range(N):
    name = rng.choice(names)
    a = args_for(name, TOOLS[name]['params'])
    before = json.dumps(s.p, sort_keys=True)
    try:
        s.call(name, **a)
        ok_calls += 1
    except ToolError as e:
        if 'Änderung abgelehnt' in str(e):
            key = (name, str(e)[:90])
            invalid.setdefault(key, (a, str(e)))
        if json.dumps(s.p, sort_keys=True) != before:
            key = (name, 'state changed on ToolError')
            invalid.setdefault(key, (a, 'Projekt nach Fehler verändert'))
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        loc = next((f for f in reversed(tb) if '/staredit/staredit/' in f.filename), tb[-1])
        key = (name, type(e).__name__, os.path.basename(loc.filename), loc.lineno)
        msg = str(e)
        if isinstance(e, (KeyError, ValueError)) and ' ' in msg and any(w in msg for w in GERMAN):
            benign.add('%s: %s' % (name, msg[:100]))
            if json.dumps(s.p, sort_keys=True) != before:
                invalid.setdefault((name, 'state changed on error'), (a, msg))
            continue
        if key not in errors:
            errors[key] = (a, '%s: %s' % (type(e).__name__, str(e)[:200]), ''.join(traceback.format_exception(e))[-1500:])
    prob = model.validate(s.p)
    if prob:
        invalid.setdefault((name, 'invalid-after'), (a, prob[:3]))
    if step % 25 == 0 and clips():
        T = rng.uniform(0, max(0.1, model.project_duration(s.p)))
        try:
            r = Renderer(json.loads(json.dumps(s.p)), scale=0.15, preview=True, project_dir=s.dir)
            img = r.frame(T)
            r.close()
            if not np.isfinite(img).all():
                render_err.setdefault(('nan', name), T)
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            loc = next((f for f in reversed(tb) if '/staredit/staredit/' in f.filename), tb[-1])
            key = (type(e).__name__, os.path.basename(loc.filename), loc.lineno)
            if key not in render_err:
                render_err[key] = (T, '%s: %s' % (type(e).__name__, str(e)[:200]), ''.join(traceback.format_exception(e))[-1500:],
                                   json.dumps(s.p)[:0])
                with open(os.path.join(OUT, 'render_fail_%d_%d.json' % (seed, step)), 'w') as fh:
                    json.dump({'T': T, 'p': s.p}, fh)
print('seed %d: %d calls ok, %d Abstürze, %d ungültige Zustände, %d Renderfehler, %d harmlose Meldungen' % (seed, ok_calls, len(errors), len(invalid), len(render_err), len(benign)))
for k, v in errors.items():
    print('\n### ABSTURZ', k, '\nargs:', json.dumps(v[0], ensure_ascii=False, default=str)[:300], '\n', v[1], '\n', v[2][-700:])
for k, v in invalid.items():
    print('\n### UNGÜLTIG', k, json.dumps(v[0], ensure_ascii=False, default=str)[:300], v[1])
for k, v in render_err.items():
    print('\n### RENDER', k, v[1] if isinstance(v, tuple) else v, '\n', v[2][-900:] if isinstance(v, tuple) else '')
