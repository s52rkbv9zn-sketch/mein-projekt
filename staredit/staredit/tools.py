"""Werkzeug-API: die einzige Stelle, an der das Projekt verändert wird. Benutzt von Web-Oberfläche, CLI und KI-Agent.

    s = Session.open(library, project_id)       # oder Session.new(library, 'Name', 1080, 1920, 30)
    s.call('add_clip', track='t...', media='m...', start=0, dur=2)
    s.call('undo')

Jedes Werkzeug prüft seine Eingaben, legt vor der Änderung einen Undo-Schritt an und speichert automatisch
(autosave.json). tools_catalog() liefert Name, Beschreibung und Parameter aller Werkzeuge (auch für das Sprachmodell).
"""
import copy
import inspect
import json
import math
import os
import threading

from . import anim, model, timemap, masks as masks_mod, presets as presets_mod, transitions as tr_mod, obj3d
from .effects import base as fxb
from .library import Library, History, diff as project_diff
from .media import probe, MediaError

TOOLS = {}


class ToolError(Exception):
    pass


def tool(desc, mutates=True):
    def deco(fn):
        sig = inspect.signature(fn)
        params = [p for p in sig.parameters.values() if p.name != 'self']
        TOOLS[fn.__name__] = {'fn': fn, 'desc': desc, 'mutates': mutates,
                              'params': [{'name': p.name, 'required': p.default is inspect.Parameter.empty,
                                          'default': None if p.default is inspect.Parameter.empty else p.default} for p in params]}
        return fn
    return deco


def tools_catalog():
    return [{'name': k, 'desc': v['desc'], 'params': v['params'], 'mutates': v['mutates']} for k, v in TOOLS.items()]


OBJ3D_KEYS = ('rot_x', 'rot_y', 'rot_z', 'size', 'depth', 'height', 'fov', 'light', 'inside', 'edge_color', 'repeat')


def _resolve(clip, path):
    """Pfad wie 'transform.scale', 'time.speed', 'effects.<id>.params.radius', 'effects.<id>.mix', 'masks.<id>.cx'
    -> (Behälter-dict, Schlüssel)"""
    if not isinstance(path, str) or not path:
        raise ToolError('Pfad fehlt (z. B. transform.scale)')
    parts = path.split('.')
    try:
        return _resolve_parts(clip, path, parts)
    except IndexError:
        raise ToolError('Pfad %r unvollständig' % path)


def _resolve_parts(clip, path, parts):
    if parts[0] == 'effects':
        eff = next((e for e in clip['effects'] if e['id'] == parts[1]), None)
        if eff is None:
            raise ToolError('Effekt %s nicht im Clip' % parts[1])
        if parts[2] == 'params':
            if parts[3] not in fxb.defaults(eff['type']):
                raise ToolError('Effekt %s hat keinen Parameter %s' % (eff['type'], parts[3]))
            return eff['params'], parts[3]
        if parts[2] not in ('mix', 'on') or len(parts) != 3:
            raise ToolError('Pfad %r: bei Effekten nur params.<name>, mix oder on' % path)
        return eff, parts[2]
    if parts[0] == 'masks':
        mk = next((m for m in clip['masks'] if m['id'] == parts[1]), None)
        if mk is None:
            raise ToolError('Maske %s nicht im Clip' % parts[1])
        if parts[2] in ('id', 'type') or len(parts) != 3:
            raise ToolError('Pfad %r: Maskenart und Kennung sind fest' % path)
        return mk, parts[2]
    if parts[0] == 'transform':
        if parts[1] not in model.TRANSFORM_DEFAULTS:
            raise ToolError('Transformation %s unbekannt (%s)' % (parts[1], ', '.join(model.TRANSFORM_DEFAULTS)))
        return clip.setdefault('transform', {}), parts[1]
    if parts[0] == 'object3d' and len(parts) == 2:
        if not isinstance(clip.get('object3d'), dict):
            raise ToolError('Clip ist kein 3D-Objekt (zuerst object3d anwenden)')
        if parts[1] not in OBJ3D_KEYS:
            raise ToolError('3D-Wert %s unbekannt (%s)' % (parts[1], ', '.join(OBJ3D_KEYS)))
        return clip['object3d'], parts[1]
    if parts[0] in ('time', 'audio', 'motion_blur', 'text', 'shape') and len(parts) == 2:
        if parts[0] not in clip:
            raise ToolError('Clip hat keinen Bereich %s' % parts[0])
        return clip[parts[0]], parts[1]
    if parts[0] == 'text' and len(parts) == 3:
        return clip['text'].setdefault(parts[1], {}), parts[2]
    raise ToolError('Pfad %r unbekannt' % path)


def _num(v, what):
    """Zahl (auch als Text '1.5'); sonst ToolError"""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ToolError('%s: %r ist keine Zahl' % (what, v))
    try:
        x = float(v)
    except ValueError:
        raise ToolError('%s: %r ist keine Zahl' % (what, v))
    if not math.isfinite(x):
        raise ToolError('%s: %r ungültig' % (what, v))
    return v if isinstance(v, (int, float)) else x


def _coerce(default, value, what):
    """Wert (fest oder Keyframes) an die Art des Standardwerts anpassen: Zahl bleibt Zahl, Farbe bleibt Liste gleicher
    Länge, Text bleibt Text. Kaputte Werte -> ToolError (statt späterem Absturz beim Rendern)."""
    if anim.is_animated(value):
        try:
            spec = anim.keys_from(value['keys'], 'linear')
        except ValueError as e:
            raise ToolError('%s: %s' % (what, e))
        for k in spec['keys']:
            k['v'] = _coerce(default, k['v'], what)
        return spec
    if default is None or isinstance(default, dict):
        return value
    if isinstance(default, bool):
        if isinstance(value, (bool, int, float)):
            return bool(value)
        raise ToolError('%s: %r ist kein Ja/Nein-Wert' % (what, value))
    if isinstance(default, (int, float)):
        return _num(value, what)
    if isinstance(default, (list, tuple)):
        if not isinstance(value, (list, tuple)) or (default and len(value) != len(default)):
            raise ToolError('%s: erwartet Liste mit %d Werten' % (what, len(default)))
        if default and all(isinstance(d, (int, float)) and not isinstance(d, bool) for d in default):
            return [_num(v, what) for v in value]
        return list(value)
    if isinstance(default, str) and not isinstance(value, str):
        raise ToolError('%s: %r ist kein Text' % (what, value))
    return value


def _check_crop(m, crop):
    """Bildbereich [x, y, Breite, Höhe] eines Mediums: in der Quelle, gerade Maße (ffmpeg, YUV 4:2:0), mind. 16×16"""
    if m.get('kind') not in ('video', 'image'):
        raise ToolError('nur Bilder und Videos haben einen Bildbereich')
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        raise ToolError('crop = [x, y, Breite, Höhe] in Pixeln der Quelle')
    x, y, w, h = [int(round(float(_num(v, 'crop')))) for v in crop]
    W, H = int(m.get('width') or 0), int(m.get('height') or 0)
    x, y = max(0, min(x, W)) // 2 * 2, max(0, min(y, H)) // 2 * 2
    w, h = min(w, W - x) // 2 * 2, min(h, H - y) // 2 * 2
    if w < 16 or h < 16:
        raise ToolError('Bildbereich zu klein oder außerhalb der Quelle (%dx%d, mindestens 16x16)' % (max(w, 0), max(h, 0)))
    return [x, y, w, h]


def _check_effects(effs):
    """Effekte aus Presets/Kopien: bekannte Art, bekannte Parameter in ihren Bereichen"""
    if not isinstance(effs, list):
        raise ToolError('Effektliste erwartet')
    for e in effs:
        if not isinstance(e, dict) or e.get('type') not in fxb.REGISTRY:
            raise ToolError('unbekannter Effekt: %r' % ((e or {}).get('type') if isinstance(e, dict) else e,))
        if not isinstance(e.get('params', {}), dict):
            raise ToolError('Effekt %s: params muss ein Objekt sein' % e['type'])
        prob = fxb.check_params(e)
        if prob:
            raise ToolError('; '.join(prob))


def _check_transition(t):
    """Übergang (aus set_transition, Preset oder Kopie): bekannte Art, Dauer > 0, gültige Kurve"""
    if not isinstance(t, dict) or t.get('type') not in tr_mod.REGISTRY:
        raise ToolError('Übergang %r unbekannt' % (t.get('type') if isinstance(t, dict) else t,))
    if float(_num(t.get('dur', 0.4), 'dur')) <= 0:
        raise ToolError('Übergangsdauer muss größer als 0 sein')
    _num(t.get('align', 0.5), 'align')
    if not isinstance(t.get('params', {}), dict):
        raise ToolError('params muss ein Objekt sein')
    if t.get('curve') is not None:
        try:
            anim.curve_fn(t['curve'])
        except ValueError as e:
            raise ToolError(str(e))


def _check_preset(kind, data):
    """Inhalt eines Presets vor dem Speichern prüfen (kaputte Presets würden später beim Anwenden scheitern)"""
    if kind in ('effect', 'layout'):
        _check_effects([data])
    elif kind in ('stack', 'grade'):
        _check_effects(data)
    elif kind == 'transition':
        _check_transition(data)
    elif kind == 'curve':
        try:
            anim.curve_fn(data)
        except ValueError as e:
            raise ToolError(str(e))
    elif kind == 'anim':
        if not isinstance(data, dict) or not isinstance(data.get('tracks'), dict):
            raise ToolError('Animations-Preset braucht {"tracks": {pfad: [[t, wert, kurve], ...]}}')
    elif kind in ('shake', 'text', 'mask') and not isinstance(data, dict):
        raise ToolError('Preset-Inhalt muss ein Objekt sein')


def _type_ref(clip, cont, key, path):
    """Bezugswert für die Typprüfung: vorhandener Wert (bei Keyframes der erste), sonst Standardwert"""
    if key in cont:
        cur = cont[key]
        if anim.is_animated(cur):
            return cur['keys'][0]['v'] if cur.get('keys') else _default_for(clip, path)
        return cur
    return _default_for(clip, path)


def _check_effect(clip, path):
    """nach Änderung eines Effekt-Parameters: Bereiche/Auswahl prüfen"""
    if path.startswith('effects.'):
        eff = next((e for e in clip['effects'] if e['id'] == path.split('.')[1]), None)
        prob = fxb.check_params(eff) if eff else []
        if prob:
            raise ToolError('; '.join(prob))


def _default_for(clip, path):
    parts = path.split('.')
    if parts[0] == 'transform':
        return model.TRANSFORM_DEFAULTS[parts[1]]
    if parts[0] == 'effects' and parts[2] == 'params':
        eff = next(e for e in clip['effects'] if e['id'] == parts[1])
        return fxb.defaults(eff['type'])[parts[3]]
    if parts[0] == 'masks':
        return masks_mod.DEFAULTS.get(parts[2], 0.0)
    if parts[0] == 'object3d':
        return obj3d.DEFAULTS[parts[1]]
    return {'speed': 1.0, 'volume': 1.0, 'shutter': 180.0, 'mix': 1.0}.get(parts[-1], 0.0)


def _shift_clip_keys(c, dt):
    """alle Keyframes des Clips um dt verschieben (nach Teilen/Trimmen)"""
    def walk(o):
        if isinstance(o, dict):
            if anim.is_animated(o):
                for k in o['keys']:
                    k['t'] += dt
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for k in ('transform', 'effects', 'masks', 'audio', 'text', 'shape', 'motion_blur', 'object3d'):
        if k in c:
            walk(c[k])


def _bake_time(c, t0, t1, media_dur, rate=30.0):
    """Zeitabbildung des Abschnitts t0..t1 als Keyframes (für Teile von Clips mit Tempo-Kurve oder rückwärts)"""
    n = max(2, int(round((t1 - t0) * rate)) + 1)
    ts = [t0 + (t1 - t0) * i / (n - 1) for i in range(n)]
    ss = [timemap.src_time(c, t, media_dur) for t in ts]
    base = min(ss)
    keys = [{'t': t - t0, 'v': s - base, 'i': 'linear'} for t, s in zip(ts, ss)]
    return base, {'keys': keys}


# Werkzeuge, die lange laufen und ihre Änderungen selbst (über bulk) unter der Sperre machen
UNLOCKED_TOOLS = {'calibrate', 'verify_edit'}


class Session:
    def __init__(self, library, project, recovered=False):
        self.lib = library
        self.p = project
        self.hist = History()
        self.clipboard = {}
        self.recovered = recovered
        self.presets = presets_mod.Presets(library.root)
        self.dirty = False
        # eine Sperre je Projekt: Oberfläche, KI-Jobs (eigene Threads) und Vorschau ändern/lesen nie gleichzeitig
        self.lock = threading.RLock()

    def snapshot_json(self):
        """aktueller Stand als JSON-Text (unter der Sperre, also nie halb geändert)"""
        with self.lock:
            return json.dumps(self.p, ensure_ascii=False)

    def _guarded(self, label, fn):
        """Änderung als ein Undo-Schritt: bei Fehler oder neuem ungültigem Zustand alles zurück. Probleme, die das
        Projekt schon vorher hatte (z. B. aus älteren Versionen), blockieren keine weiteren Änderungen."""
        with self.lock:
            before = json.dumps(self.p, ensure_ascii=False)
            old = set(model.validate(self.p))
            self.hist.push(self.p, label)
            try:
                res = fn()
            except Exception:
                self.p = json.loads(before)
                self.hist.undo_stack.pop()
                raise
            prob = [x for x in model.validate(self.p) if x not in old]
            if prob:
                self.p = json.loads(before)
                self.hist.undo_stack.pop()
                raise ToolError('Änderung abgelehnt: ' + '; '.join(prob[:3]))
            self.dirty = True
            self.lib.autosave(self.p)
            return res

    @classmethod
    def new(cls, library, name='Neues Projekt', width=1080, height=1920, fps=30):
        pid = library.create(name, width, height, fps)
        return cls.open(library, pid)

    @classmethod
    def open(cls, library, pid, recover=True):
        p, rec = library.load(pid, recover=recover)
        return cls(library, p, rec)

    @property
    def dir(self):
        return self.lib.path(self.p['id'])

    def bulk(self, label, fn):
        """mehrere Änderungen (z. B. vom KI-Regisseur) als EIN Undo-Schritt, mit Prüfung und Autosave"""
        return self._guarded(label, lambda: fn(self.p))

    def call(self, name, /, **args):
        if name not in TOOLS:
            raise ToolError('Werkzeug %r unbekannt' % name)
        t = TOOLS[name]
        known = {p['name'] for p in t['params']}
        extra = set(args) - known
        if extra and not any(p['name'] == 'props' for p in t['params']):
            raise ToolError('%s: unbekannte Parameter %s' % (name, ', '.join(sorted(extra))))
        missing = [p['name'] for p in t['params'] if p['required'] and p['name'] not in args]
        if missing:
            raise ToolError('%s: es fehlt %s' % (name, ', '.join(missing)))
        if t['mutates'] and name not in ('undo', 'redo'):
            return self._guarded(name, lambda: t['fn'](self, **args))
        if name in UNLOCKED_TOOLS:
            return t['fn'](self, **args)
        with self.lock:
            return t['fn'](self, **args)

    # ------------------------------------------------------------------ Hilfen
    def _clip(self, cid, write=True):
        try:
            tr, c = model.find_clip(self.p, cid)
        except KeyError as e:
            raise ToolError(str(e).strip("'"))
        if write and (tr.get('locked') or c.get('locked')):
            raise ToolError('Clip %s oder seine Spur ist gesperrt' % cid)
        return tr, c

    def _track(self, tid, write=True):
        if isinstance(tid, int):
            if not 0 <= tid < len(self.p['tracks']):
                raise ToolError('Spur-Nummer %d gibt es nicht' % tid)
            tr = self.p['tracks'][tid]
        else:
            try:
                tr = model.find_track(self.p, tid)
            except KeyError as e:
                raise ToolError(str(e))
        if write and tr.get('locked'):
            raise ToolError('Spur %s ist gesperrt' % tr['name'])
        return tr

    def _snap(self, t, exclude=(), tol=None):
        tol = tol if tol is not None else 3.0 / self.p['settings']['fps']
        cands = [0.0] + [m['t'] for m in self.p.get('markers', [])]
        for _, c in model.all_clips(self.p):
            if c['id'] in exclude:
                continue
            cands += [c['start'], model.clip_end(c)]
        best = min(cands, key=lambda x: abs(x - t)) if cands else t
        return best if abs(best - t) <= tol else t

    def _frame(self, t):
        fps = self.p['settings']['fps']
        return round(t * fps) / fps

    def save(self):
        with self.lock:
            self.lib.save(self.p)
            self.dirty = False

    # ------------------------------------------------------------------ Projekt & Medien
    @tool('Projekteinstellungen ändern (Breite, Höhe, Bildrate, feste Dauer, Hintergrundfarbe)')
    def set_settings(self, width=None, height=None, fps=None, duration=None, background=None, name=None):
        s = self.p['settings']
        for k, v in (('width', width), ('height', height), ('fps', fps), ('duration', duration), ('background', background)):
            if v is not None:
                if k == 'background':
                    s[k] = _coerce([0.0, 0.0, 0.0], v, 'background')
                else:
                    x = float(_num(v, k))
                    s[k] = int(round(x)) if k in ('width', 'height') else x
        if name:
            self.p['name'] = name
        return s

    @tool('Medium (Video, Bild, Audio) in das Projekt aufnehmen; person = wer darauf zu sehen ist (vom Nutzer benannt)')
    def import_media(self, path, person=None, name=None, role=None, fp=None):
        from .uploads import content_id
        if role not in (None, 'reference', 'clip', 'song'):
            raise ToolError('role: reference, clip oder song')
        try:
            fp = fp or content_id(path)
        except OSError as e:
            raise ToolError('Datei nicht lesbar: %s' % e)
        same = next((k for k, m in self.p['media'].items() if m.get('fp') == fp), None)
        if same:                                        # gleicher Inhalt schon im Projekt: nichts doppelt aufnehmen
            m = self.p['media'][same]
            if person and person not in m.setdefault('tags', {}).setdefault('person', []):
                m['tags']['person'].append(person)
            if role and not m.get('role'):
                m['role'] = role
            return {'media': same, 'kind': m['kind'], 'duration': m['duration'], 'width': m.get('width'), 'height': m.get('height'),
                    'fps': m.get('fps'), 'has_audio': m.get('has_audio'), 'duplicate': True, 'path': m['path']}
        try:
            info = probe(path)
        except MediaError as e:
            raise ToolError(str(e))
        mid = model.new_id('m')
        info['name'] = name or info['name']
        info['tags'] = {'person': [person] if isinstance(person, str) else (person or [])}
        info['imported'] = model.now()
        info['fp'] = fp
        if role:
            info['role'] = role
        self.p['media'][mid] = info
        return {'media': mid, 'kind': info['kind'], 'duration': info['duration'], 'width': info.get('width'), 'height': info.get('height'),
                'fps': info.get('fps'), 'has_audio': info.get('has_audio'), 'size_bytes': info.get('size_bytes')}

    @tool('Medium neu einlesen (Datei wurde ersetzt, z. B. Ton der Vorlage neu herausgezogen): Länge usw. aktualisieren')
    def refresh_media(self, media):
        m = self.p['media'].get(media)
        if m is None:
            raise ToolError('Medium %s nicht gefunden' % media)
        try:
            info = probe(m['path'])
        except MediaError as e:
            raise ToolError(str(e))
        for k in ('name', 'tags', 'imported', 'role'):
            if k in m:
                info[k] = m[k]
        self.p['media'][media] = info
        return {'media': media, 'duration': info['duration']}

    @tool('Medium aus dem Projekt entfernen (nur wenn kein Clip es benutzt, außer force)')
    def remove_media(self, media, force=False):
        used = [c['id'] for _, c in model.all_clips(self.p) if c.get('media') == media]
        if used and not force:
            raise ToolError('Medium wird von %d Clips benutzt' % len(used))
        for tr in self.p['tracks']:
            tr['clips'] = [c for c in tr['clips'] if c.get('media') != media]
        self.p['media'].pop(media, None)
        return {'removed_clips': used}

    @tool('Medium beschriften: Person(en), Name, Bildbereich (crop = [x, y, w, h])')
    def tag_media(self, media, person=None, name=None, crop=None, dedupe=None):
        m = self.p['media'].get(media)
        if m is None:
            raise ToolError('Medium %s nicht gefunden' % media)
        if person is not None:
            m.setdefault('tags', {})['person'] = [person] if isinstance(person, str) else list(person)
        if name:
            m['name'] = name
        if crop is not None:
            m['crop'] = _check_crop(m, crop) if crop else None
            m['crop_user'] = bool(crop)                                # selbst gesetzt: die KI überschreibt ihn nicht
        if dedupe is not None:
            m['dedupe'] = bool(dedupe)
        return {k: m.get(k) for k in ('name', 'tags', 'crop')}

    @tool('Medien und ihre Eigenschaften auflisten', mutates=False)
    def list_media(self):
        return [{'media': k, 'name': v['name'], 'kind': v['kind'], 'duration': round(v['duration'], 3), 'size': [v.get('width'), v.get('height')],
                 'fps': v.get('fps'), 'person': v.get('tags', {}).get('person', []), 'has_audio': v.get('has_audio')}
                for k, v in self.p['media'].items()]

    # ------------------------------------------------------------------ Spuren
    @tool('Spur hinzufügen (kind: video, audio, text, adjust); index = Lage (0 = unten)')
    def add_track(self, kind='video', name=None, index=None):
        tr = model.new_track(kind, name)
        if index is None:
            self.p['tracks'].append(tr)
        else:
            self.p['tracks'].insert(int(index), tr)
        return {'track': tr['id']}

    @tool('Spur löschen')
    def remove_track(self, track):
        tr = self._track(track)
        self.p['tracks'].remove(tr)
        return {'removed': tr['id']}

    @tool('Spur in der Ebenen-Reihenfolge verschieben (0 = unten)')
    def move_track(self, track, index):
        tr = self._track(track, write=False)
        self.p['tracks'].remove(tr)
        self.p['tracks'].insert(max(0, min(int(index), len(self.p['tracks']))), tr)
        return {'order': [t['id'] for t in self.p['tracks']]}

    @tool('Spur einstellen: sichtbar, gesperrt, stumm, Name')
    def set_track(self, track, visible=None, locked=None, muted=None, name=None):
        tr = self._track(track, write=False)
        for k, v in (('visible', visible), ('locked', locked), ('muted', muted), ('name', name)):
            if v is not None:
                tr[k] = v
        return {k: tr[k] for k in ('id', 'name', 'visible', 'locked', 'muted')}

    # ------------------------------------------------------------------ Clips
    @tool('Clip auf eine Spur legen. kind: media (mit media), text (mit text), shape, solid, adjust, null (Nullebene). dur ohne Angabe: Medienlänge bzw. 3 s')
    def add_clip(self, track, start=0.0, dur=None, media=None, src_in=0.0, kind='media', text=None, snap=False, props=None):
        tr = self._track(track)
        if kind not in model.CLIP_KINDS:
            raise ToolError('Clip-Art %r unbekannt (%s)' % (kind, ', '.join(model.CLIP_KINDS)))
        if not model.clip_fits(tr['kind'], kind):
            raise ToolError('Ein %s-Clip passt nicht auf eine %s-Spur' % (kind, tr['kind']))
        start, src_in = float(_num(start, 'start')), float(_num(src_in, 'src_in'))
        if dur is not None and float(_num(dur, 'dur')) <= 0:
            raise ToolError('dur muss größer als 0 sein')
        if kind == 'media':
            m = self.p['media'].get(media)
            if m is None:
                raise ToolError('Medium %s nicht gefunden' % media)
            if tr['kind'] == 'audio' and m['kind'] != 'audio' and not m.get('has_audio'):
                raise ToolError('Medium hat keinen Ton')
            if tr['kind'] in ('video', 'text') and m['kind'] == 'audio':
                raise ToolError('Audio gehört auf eine Audiospur')
            avail = (m['duration'] - src_in) if m['kind'] != 'image' else 3.0
            dur = float(dur) if dur is not None else max(avail, 0.1)
        else:
            dur = float(dur) if dur is not None else 3.0
        start = self._snap(float(start)) if snap else float(start)
        c = model.new_clip(media, max(0.0, start), dur, float(src_in), kind=kind)
        if kind == 'text' and text is not None:
            if isinstance(text, str):
                c['text']['text'] = text
            else:
                c['text'].update(text)
        if props:
            if not isinstance(props, dict):
                raise ToolError('props muss ein Objekt sein')
            bad = set(props) & {'id', 'kind', 'start', 'dur', 'media', 'src_in'}
            if bad:
                raise ToolError('props darf %s nicht setzen' % ', '.join(sorted(bad)))
            for k, v in props.items():
                c[k] = v
        tr['clips'].append(c)
        model.sort_track(tr)
        return {'clip': c['id'], 'start': c['start'], 'dur': c['dur']}

    @tool('Clip verschieben (neue Startzeit, optional andere Spur gleicher Art); Gruppen bewegen sich mit')
    def move_clip(self, clip, start=None, track=None, snap=False):
        tr, c = self._clip(clip)
        if start is not None:
            new = self._snap(float(start), exclude={clip}) if snap else float(start)
            d = new - c['start']
            members = [x for _, x in model.all_clips(self.p) if c.get('group') and x.get('group') == c['group']] or [c]
            if min(x['start'] for x in members) + d < -1e-9:
                raise ToolError('Clip würde vor 0 s beginnen')
            for x in members:
                x['start'] = round(x['start'] + d, 6)
        if track is not None:
            dst = self._track(track)
            if (dst['kind'] != tr['kind'] and not (dst['kind'] in ('video', 'text') and tr['kind'] in ('video', 'text'))) \
                    or not model.clip_fits(dst['kind'], c['kind'], self.p['media'].get(c.get('media'))):
                raise ToolError('Spurart passt nicht (%s -> %s)' % (tr['kind'], dst['kind']))
            tr['clips'].remove(c)
            dst['clips'].append(c)
            model.sort_track(dst)
        model.sort_track(tr)
        return {'clip': c['id'], 'start': c['start']}

    def _split_parts(self, c, t_rel):
        """(linker Teil, rechter Teil) eines Clips bei Clip-Zeit t_rel"""
        media = self.p['media'].get(c.get('media')) or {}
        mdur = media.get('duration') or None
        left, right = copy.deepcopy(c), copy.deepcopy(c)
        right['id'] = model.new_id('c')
        left['dur'], right['dur'] = t_rel, c['dur'] - t_rel
        right['start'] = c['start'] + t_rel
        right['transition_in'] = None
        tm = c.get('time', {})
        simple = not anim.is_animated(tm.get('speed', 1.0)) and tm.get('map') is None
        if c['kind'] == 'media':
            if simple and not tm.get('reverse'):
                right['src_in'] = c['src_in'] + float(tm.get('speed', 1.0)) * t_rel
            elif simple:
                sp = float(tm.get('speed', 1.0))
                left['src_in'] = c['src_in'] + sp * (c['dur'] - t_rel)
            else:
                for part, a, b in ((left, 0.0, t_rel), (right, t_rel, c['dur'])):
                    base, mp = _bake_time(c, a, b, mdur)
                    part['src_in'] = base
                    part['time'] = dict(part['time'], map=mp, reverse=False, speed=1.0)
        _shift_clip_keys(right, -t_rel)
        if right.get('kind') == 'text':
            right['text']['anim_in'] = {'type': 'none'}
            left['text']['anim_out'] = {'type': 'none'}
        return left, right

    @tool('Clip an einer Timeline-Zeit teilen; gibt beide Clip-IDs zurück')
    def split_clip(self, clip, at):
        tr, c = self._clip(clip)
        t_rel = self._frame(float(at)) - c['start']
        if not 0 < t_rel < c['dur'] - 1e-6:
            raise ToolError('Teilungspunkt liegt nicht im Clip (%.3f-%.3f s)' % (c['start'], model.clip_end(c)))
        left, right = self._split_parts(c, t_rel)
        i = tr['clips'].index(c)
        tr['clips'][i:i + 1] = [left, right]
        return {'left': left['id'], 'right': right['id']}

    @tool('Clip trimmen: edge start|end, amount in Sekunden (positiv = kürzer, negativ = länger)')
    def trim_clip(self, clip, edge, amount):
        tr, c = self._clip(clip)
        a = float(amount)
        if a >= c['dur'] - 1e-3:
            raise ToolError('Clip würde zu kurz')
        media = self.p['media'].get(c.get('media')) or {}
        tm = c.get('time', {})
        simple = not anim.is_animated(tm.get('speed', 1.0)) and tm.get('map') is None and not tm.get('reverse')
        if edge == 'start':
            if a > 0:
                _, right = self._split_parts(c, a)
                right['id'], right['transition_in'] = c['id'], c.get('transition_in')
                c.clear()
                c.update(right)
            else:
                if not simple:
                    raise ToolError('Verlängern am Anfang nur bei konstantem Tempo')
                e = -a
                sp = float(tm.get('speed', 1.0))
                if c['kind'] == 'media' and c['src_in'] - sp * e < -1e-6:
                    raise ToolError('Quelle hat davor nur %.2f s' % (c['src_in'] / max(sp, 1e-6)))
                c['start'] -= e
                c['dur'] += e
                if c['kind'] == 'media':
                    c['src_in'] = max(0.0, c['src_in'] - sp * e)
                _shift_clip_keys(c, e)
        elif edge == 'end':
            if a > 0:
                left, _ = self._split_parts(c, c['dur'] - a)
                left['id'] = c['id']
                c.clear()
                c.update(left)
            else:
                c['dur'] += -a
                if c['kind'] == 'media' and media.get('kind') == 'video':
                    lo, hi = timemap.needed_source(c)
                    if hi > media['duration'] + 0.05:
                        raise ToolError('Quelle reicht nur bis %.2f s' % media['duration'])
        else:
            raise ToolError("edge muss 'start' oder 'end' sein")
        model.sort_track(tr)
        return {'clip': c['id'], 'start': c['start'], 'dur': c['dur'], 'src_in': c.get('src_in')}

    @tool('Clip duplizieren (Kopie direkt dahinter oder an start)')
    def duplicate_clip(self, clip, start=None, track=None):
        tr, c = self._clip(clip, write=False)
        d = copy.deepcopy(c)
        d['id'] = model.new_id('c')
        for e in d['effects']:
            e['id'] = model.new_id('e')
        for m in d['masks']:
            m['id'] = model.new_id('m')
        d['start'] = max(0.0, float(_num(start, 'start'))) if start is not None else model.clip_end(c)
        d['group'] = None
        dst = self._track(track) if track is not None else tr
        if not model.clip_fits(dst['kind'], d['kind'], self.p['media'].get(d.get('media'))):
            raise ToolError('Ein %s-Clip passt nicht auf eine %s-Spur' % (d['kind'], dst['kind']))
        dst['clips'].append(d)
        model.sort_track(dst)
        return {'clip': d['id'], 'start': d['start']}

    @tool('Clip löschen (ripple: nachfolgende Clips der Spur rücken auf)')
    def delete_clip(self, clip, ripple=False):
        tr, c = self._clip(clip)
        tr['clips'].remove(c)
        if ripple:                                   # Zeitbereich des Clips entfernen; überlappende rücken an seinen Anfang
            for x in tr['clips']:
                if x['start'] >= c['start']:
                    x['start'] = round(max(c['start'], x['start'] - c['dur']), 6)
        for _, x in model.all_clips(self.p):            # Kinder einer gelöschten Nullebene werden gelöst
            if x.get('parent') == clip:
                x.pop('parent', None)
        return {'deleted': clip}

    @tool('Clip-Eigenschaften setzen: name, fit (cover/contain/stretch/none), blend, locked, visible, color')
    def set_clip(self, clip, name=None, fit=None, blend=None, locked=None, visible=None, color=None):
        tr, c = self._clip(clip, write=False)
        if color is not None:
            color = _coerce([0.0, 0.0, 0.0], color, 'color')
        if tr.get('locked'):
            raise ToolError('Spur ist gesperrt')
        if c.get('locked') and locked is None:
            raise ToolError('Clip ist gesperrt')
        if blend is not None and blend not in model.BLEND_MODES:
            raise ToolError('Mischmodus %r unbekannt (%s)' % (blend, ', '.join(model.BLEND_MODES)))
        if fit is not None and fit not in model.FIT_MODES:
            raise ToolError('Einpassung %r unbekannt' % fit)
        for k, v in (('name', name), ('fit', fit), ('blend', blend), ('locked', locked), ('visible', visible), ('color', color)):
            if v is not None:
                c[k] = v
        return {k: c.get(k) for k in ('id', 'name', 'fit', 'blend', 'locked', 'visible')}

    @tool('Clips gruppieren (bewegen sich gemeinsam)')
    def group_clips(self, clips):
        gid = model.new_id('g')
        for cid in clips:
            self._clip(cid)[1]['group'] = gid
        return {'group': gid}

    @tool('Gruppe auflösen')
    def ungroup(self, group):
        n = 0
        for _, c in model.all_clips(self.p):
            if c.get('group') == group:
                c['group'] = None
                n += 1
        return {'ungrouped': n}

    # ------------------------------------------------------------------ Werte & Keyframes
    @tool('festen Wert setzen (entfernt Keyframes). path z. B. transform.scale, transform.x, time.speed, audio.volume, '
          'effects.<id>.params.<name>, effects.<id>.mix, masks.<id>.feather, text.size, motion_blur.shutter')
    def set_value(self, clip, path, value):
        _, c = self._clip(clip)
        cont, key = _resolve(c, path)
        value = _coerce(_type_ref(c, cont, key, path), value, path)
        cont[key] = value
        _check_effect(c, path)
        return {'path': path, 'value': value}

    @tool('Keyframe setzen: t in Sekunden ab Clip-Anfang (oder T = Timeline-Zeit), value, curve (linear, easeIn, easeOut, '
          'easeInOut, expoIn, expoOut, back, elastic, bounce, hold, [x1,y1,x2,y2] oder {"points": [[x,y],...]})')
    def set_keyframe(self, clip, path, value, t=None, T=None, curve=None):
        _, c = self._clip(clip)
        if t is None and T is None:
            raise ToolError('Zeit fehlt: t (ab Clip-Anfang) oder T (Timeline-Zeit) angeben')
        tt = float(_num(t, 't')) if t is not None else float(_num(T, 'T')) - c['start']
        cont, key = _resolve(c, path)
        value = _coerce(_type_ref(c, cont, key, path), value, path)
        if anim.is_animated(value):
            raise ToolError('%s: value ist ein einzelner Wert, keine Keyframe-Liste' % path)
        if curve is not None:
            try:
                anim.curve_fn(curve)
            except ValueError as e:
                raise ToolError(str(e))
        cur = cont.get(key, _default_for(c, path))
        cont[key] = anim.set_key(cur, round(tt, 6), value, curve)
        _check_effect(c, path)
        return {'path': path, 'keys': len(cont[key]['keys']) if anim.is_animated(cont[key]) else 0}

    @tool('Keyframe löschen')
    def delete_keyframe(self, clip, path, t):
        _, c = self._clip(clip)
        cont, key = _resolve(c, path)
        if not anim.is_animated(cont.get(key)):
            raise ToolError('%s hat keine Keyframes' % path)
        try:
            cont[key] = anim.remove_key(cont.get(key), float(_num(t, 't')))
        except KeyError as e:
            raise ToolError(str(e))
        return {'path': path, 'animated': anim.is_animated(cont[key])}

    @tool('Keyframe zeitlich verschieben')
    def move_keyframe(self, clip, path, t, new_t):
        _, c = self._clip(clip)
        cont, key = _resolve(c, path)
        try:
            cont[key] = anim.move_key(cont.get(key), float(_num(t, 't')), float(_num(new_t, 'new_t')))
        except KeyError as e:
            raise ToolError(str(e).strip("'"))
        return {'path': path}

    @tool('Bild direkt bewegen (Vorschau ziehen/zoomen/drehen) als EIN Schritt: values = {x, y, scale, rotation, opacity, '
          '...}; animierte Werte (oder key=true) bekommen einen Keyframe bei t/T, sonst fester Wert')
    def set_transform(self, clip, values, t=None, T=None, key=False, curve=None):
        _, c = self._clip(clip)
        if not isinstance(values, dict) or not values:
            raise ToolError('values: Objekt wie {"x": 0.1, "scale": 1.2} angeben')
        bad = [k for k in values if k not in model.TRANSFORM_DEFAULTS]
        if bad:
            raise ToolError('values: unbekannt %s (erlaubt: %s)' % (', '.join(map(str, bad)), ', '.join(model.TRANSFORM_DEFAULTS)))
        out = {}
        for k, v in values.items():
            path = 'transform.' + k
            if key or anim.is_animated(c.get('transform', {}).get(k)):
                if t is None and T is None:
                    raise ToolError('Zeit fehlt: t (ab Clip-Anfang) oder T (Timeline-Zeit) angeben')
                self.set_keyframe(clip, path, v, t=t, T=T, curve=curve)
                out[k] = 'keyframe'
            else:
                self.set_value(clip, path, v)
                out[k] = 'wert'
        return out

    @tool('Keyframe-Leiste (wie Video Star): Keyframe für alle Bewegungswerte (x, y, scale, rotation; mit '
          'all=true alle Transform-Werte) mit dem aktuellen Wert an t/T setzen')
    def keyframe_all(self, clip, t=None, T=None, curve='easeInOut', all=False):
        _, c = self._clip(clip)
        if t is None and T is None:
            raise ToolError('Zeit fehlt: t (ab Clip-Anfang) oder T (Timeline-Zeit) angeben')
        tt = float(_num(t, 't')) if t is not None else float(_num(T, 'T')) - c['start']
        keys = list(model.TRANSFORM_DEFAULTS) if all else ['x', 'y', 'scale', 'rotation']
        tf = c.setdefault('transform', {})
        for k in keys:
            cur = tf.get(k, model.TRANSFORM_DEFAULTS[k])
            if isinstance(cur, bool):
                continue
            v = float(anim.value(cur, tt))
            self.set_keyframe(clip, 'transform.' + k, v, t=tt, curve=curve)
        return {'t': round(tt, 6), 'paths': len(keys)}

    @tool('alle Keyframes eines Clips an einer Zeit löschen (t ab Clip-Anfang oder T); prefix z. B. "transform." '
          'nur Bewegung')
    def delete_keyframes_at(self, clip, t=None, T=None, prefix=''):
        _, c = self._clip(clip)
        if t is None and T is None:
            raise ToolError('Zeit fehlt: t (ab Clip-Anfang) oder T (Timeline-Zeit) angeben')
        tt = float(_num(t, 't')) if t is not None else float(_num(T, 'T')) - c['start']
        n = 0

        def walk(o, path):
            nonlocal n
            if isinstance(o, dict):
                for k in list(o):
                    v, here = o[k], path + [k]
                    if anim.is_animated(v):
                        if '.'.join(here).startswith(prefix):
                            try:
                                o[k] = anim.remove_key(v, tt, tol=0.02)
                                n += 1
                            except KeyError:
                                pass
                    else:
                        walk(v, here)
            elif isinstance(o, list):
                for x in o:
                    walk(x, path + [x['id']] if isinstance(x, dict) and isinstance(x.get('id'), str) else path)
        for k in ('transform', 'effects', 'masks', 'audio', 'text', 'motion_blur', 'object3d'):
            if k in c:
                walk(c[k], [k])
        if not n:
            raise ToolError('kein Keyframe bei %.3f s' % tt)
        return {'removed': n}

    @tool('Kurve (Graph) eines Keyframes ändern; t = Keyframe-Zeit, all = alle Keyframes des Werts')
    def set_curve(self, clip, path, curve, t=None, all=False):
        _, c = self._clip(clip)
        cont, key = _resolve(c, path)
        spec = cont.get(key)
        if not anim.is_animated(spec):
            raise ToolError('%s hat keine Keyframes' % path)
        try:
            anim.curve_fn(curve)
        except ValueError as e:
            raise ToolError(str(e))
        for k in spec['keys']:
            if all or (t is not None and abs(k['t'] - float(t)) < 1e-3):
                k['i'] = curve
        return {'path': path}

    @tool('Pfad (wie Video Star): Position folgt einer weichen Bahn durch alle Positions-Keyframes statt geraden Linien; '
          'on, alpha (0 = gleichmäßig, 0.5 = zentripetal/Standard, 1 = straff)')
    def motion_path(self, clip, on=True, alpha=0.5):
        _, c = self._clip(clip)
        a = float(_num(alpha, 'alpha'))
        if not 0.0 <= a <= 1.0:
            raise ToolError('alpha 0..1')
        if on:
            c['motion_path'] = {'on': True, 'alpha': a}
        else:
            c.pop('motion_path', None)
        return {'clip': clip, 'path': bool(on)}

    @tool('3D-Objekt (wie Video Star „3D-Objekt“): der Clip-Inhalt liegt auf einem Würfel, einer Platte, Kugel oder Röhre; '
          'shape = cube | plate | sphere | tube, rot_x/rot_y/rot_z (Grad), size (Höhe, Anteil des Bildes), depth (Platte), '
          'height (Röhre), fov (Perspektive), light (Schattierung), repeat (Kugel/Röhre); face + face_media (+ face_src_in) '
          'legt ein anderes Video/Bild auf eine Würfelseite (front/back/right/left/top/bottom, face_media leer = wieder der Clip); '
          'off = wieder flach. Drehen mit Keyframes: set_keyframe path=object3d.rot_y')
    def object3d(self, clip, shape=None, rot_x=None, rot_y=None, rot_z=None, size=None, depth=None, height=None, fov=None,
                 light=None, inside=None, repeat=None, aspect=None, face=None, face_media=None, face_src_in=0.0, off=False):
        _, c = self._clip(clip)
        if off:
            c.pop('object3d', None)
            return {'clip': clip, 'object3d': None}
        if c['kind'] not in ('media', 'solid', 'shape', 'text'):
            raise ToolError('3D-Objekt geht für Video/Bild, Farbe, Form und Text (nicht für %s)' % c['kind'])
        spec = c.get('object3d') if isinstance(c.get('object3d'), dict) else {'shape': 'cube'}
        if shape is not None:
            if shape not in obj3d.SHAPES:
                raise ToolError('Form %r unbekannt (%s)' % (shape, ', '.join(obj3d.SHAPES)))
            spec['shape'] = shape
        for k, val in (('rot_x', rot_x), ('rot_y', rot_y), ('rot_z', rot_z), ('size', size), ('depth', depth),
                       ('height', height), ('fov', fov), ('light', light), ('inside', inside), ('repeat', repeat),
                       ('aspect', aspect)):
            if val is None:
                continue
            x = float(_num(val, k))
            lo, hi = obj3d.RANGES[k]
            if not lo <= x <= hi:
                raise ToolError('%s: %g..%g' % (k, lo, hi))
            spec[k] = int(round(x)) if k == 'repeat' else x
        if face is not None:
            if face not in obj3d.FACES:
                raise ToolError('Fläche %r unbekannt (%s)' % (face, ', '.join(obj3d.FACES)))
            faces = spec.setdefault('faces', {})
            if face_media:
                m = self.p['media'].get(face_media)
                if not m or m.get('kind') not in ('video', 'image'):
                    raise ToolError('Medium %s ist kein Video/Bild' % face_media)
                si = float(_num(face_src_in, 'face_src_in'))
                if si < 0:
                    raise ToolError('face_src_in >= 0')
                faces[face] = {'media': face_media, 'src_in': si}
            else:
                faces.pop(face, None)
        c['object3d'] = spec
        return {'clip': clip, 'object3d': obj3d.describe(spec)}

    @tool('Eltern-Ebene setzen (Video Star „Nullebene“): parent = Clip-ID (meist ein Clip der Art null), dessen Bewegung '
          'zusätzlich auf diesen Clip wirkt; parent leer = lösen')
    def set_parent(self, clip, parent=None):
        _, c = self._clip(clip)
        if not parent:
            c.pop('parent', None)
            return {'clip': clip, 'parent': None}
        if parent == clip:
            raise ToolError('Ein Clip kann nicht sein eigenes Elternteil sein')
        _, par = self._clip(parent, write=False)
        seen, cur = {clip}, par
        while cur is not None and cur.get('parent'):           # keine Kreise (A -> B -> A)
            if cur['parent'] in seen or len(seen) > 16:
                raise ToolError('Eltern-Kette wäre ein Kreis')
            seen.add(cur['id'])
            try:
                cur = model.find_clip(self.p, cur['parent'])[1]
            except KeyError:
                cur = None
        c['parent'] = parent
        return {'clip': clip, 'parent': parent}

    @tool('Keyframes bearbeiten (alle animierten Werte mit dem Pfad-Anfang prefix, z. B. "transform", '
          '"effects.<id>", leer = alles): op reverse (rückwärts), stretch (Abstände mal factor um pivot), duplicate '
          '(Bereich t0..t1 nach at kopieren), loop (Bereich count-mal anhängen, pingpong = hin und her), shift (um dt '
          'verschieben), offset (Werte um dv verschieben, nur ein Wert: path)')
    def keyframes_op(self, clip, op, prefix='transform', t0=None, t1=None, factor=None, pivot=None, at=None, count=1,
                     pingpong=False, dt=None, dv=None, path=None):
        _, c = self._clip(clip)
        ops = ('reverse', 'stretch', 'duplicate', 'loop', 'shift', 'offset')
        if op not in ops:
            raise ToolError('op: %s' % ', '.join(ops))
        t0 = None if t0 is None else float(_num(t0, 't0'))
        t1 = None if t1 is None else float(_num(t1, 't1'))
        if t0 is not None and t1 is not None and t1 <= t0:
            raise ToolError('t1 muss nach t0 liegen')
        if op == 'offset':
            if not path or dv is None:
                raise ToolError('offset braucht path und dv')
            cont, key = _resolve(c, path)
            if not anim.is_animated(cont.get(key)):
                raise ToolError('%s hat keine Keyframes' % path)
            cont[key] = anim.offset_values(cont[key], float(_num(dv, 'dv')), t0, t1)
            return {'changed': 1}
        if op == 'duplicate' and (at is None or t0 is None or t1 is None):
            raise ToolError('duplicate braucht t0, t1 und at')
        if op == 'stretch' and factor is None:
            raise ToolError('stretch braucht factor')
        if op == 'shift' and dt is None:
            raise ToolError('shift braucht dt')

        def fn(spec):
            if op == 'reverse':
                return anim.reverse_keys(spec, t0, t1)
            if op == 'stretch':
                return anim.stretch_keys(spec, float(_num(factor, 'factor')), None if pivot is None else float(_num(pivot, 'pivot')), t0, t1)
            if op == 'duplicate':
                return anim.duplicate_keys(spec, t0, t1, float(_num(at, 'at')))
            if op == 'loop':
                return anim.loop_keys(spec, t0, t1, int(_num(count, 'count')), bool(pingpong))
            sel = anim.keys_between(spec, -1e9 if t0 is None else t0, 1e9 if t1 is None else t1)
            spec = copy.deepcopy(spec)
            ids = {(k['t'], repr(k['v'])) for k in sel}
            for k in spec['keys']:
                if (k['t'], repr(k['v'])) in ids:
                    k['t'] = round(k['t'] + float(_num(dt, 'dt')), 6)
            spec['keys'].sort(key=lambda k: k['t'])
            return spec

        n = 0
        pre = (prefix or '').rstrip('.')

        def walk(o, here):
            nonlocal n
            if isinstance(o, dict):
                for k in list(o):
                    v, p2 = o[k], here + [k]
                    if anim.is_animated(v):
                        name = '.'.join(p2)
                        if not pre or name == pre or name.startswith(pre + '.'):
                            try:
                                o[k] = fn(v)
                            except ValueError as e:
                                raise ToolError(str(e))
                            n += 1
                    else:
                        walk(v, p2)
            elif isinstance(o, list):
                for x in o:
                    walk(x, here + [x['id']] if isinstance(x, dict) and isinstance(x.get('id'), str) else here)
        for k in ('transform', 'effects', 'masks', 'audio', 'text', 'motion_blur', 'time', 'object3d'):
            if k in c:
                walk(c[k], [k])
        if not n:
            raise ToolError('keine Keyframes unter %r' % (prefix or 'Clip'))
        return {'changed': n}

    @tool('Wert/Keyframes eines Clips lesen (für Graph-Editor): Werte über die Zeit', mutates=False)
    def get_value(self, clip, path, samples=60):
        _, c = self._clip(clip, write=False)
        cont, key = _resolve(c, path)
        spec = cont.get(key, _default_for(c, path))
        samples = max(2, min(2000, int(_num(samples, 'samples'))))
        ts = [c['dur'] * i / (samples - 1) for i in range(samples)]
        return {'path': path, 'spec': spec, 'samples': [[t, anim.value(spec, t)] for t in ts]}

    # ------------------------------------------------------------------ Tempo, Bewegungsunschärfe, Audio
    @tool('Tempo setzen: speed (Zahl) oder keys [[t, speed, kurve], ...] (Velocity), reverse, interp (nearest, blend, flow, ai), '
          'keep_duration = Cliplänge an den Quellbereich anpassen')
    def set_speed(self, clip, speed=None, keys=None, reverse=None, interp=None, fit_source=True):
        _, c = self._clip(clip)
        tm = c.setdefault('time', {})
        if keys is not None:
            try:
                spec = anim.keys_from(keys, 'easeInOut')
            except ValueError as e:
                raise ToolError(str(e))
            for k in spec['keys']:
                k['v'] = float(_num(k['v'], 'Tempo'))
            tm['speed'] = spec
            tm.pop('map', None)
        elif speed is not None:
            tm['speed'] = float(_num(speed, 'Tempo'))
            tm.pop('map', None)
        if reverse is not None:
            tm['reverse'] = bool(reverse)
        if interp is not None:
            if interp not in model.INTERP_MODES:
                raise ToolError('interp muss %s sein' % ', '.join(model.INTERP_MODES))
            tm['interp'] = interp
        media = self.p['media'].get(c.get('media')) or {}
        warn = None
        if c['kind'] == 'media' and media.get('kind') == 'video':
            lo, hi = timemap.needed_source(c)
            if c['src_in'] + max(abs(lo), abs(hi)) > media['duration'] + 0.05:
                warn = 'Quelle reicht nicht für das Tempo: am Ende steht das letzte Bild'
        return {'time': tm, 'warning': warn}

    @tool('Zeitabbildung direkt setzen: keys [[t, quellzeit_ab_src_in, kurve], ...] (Time Mapper)')
    def set_time_map(self, clip, keys):
        _, c = self._clip(clip)
        try:
            spec = anim.keys_from(keys, 'easeInOut')
        except ValueError as e:
            raise ToolError(str(e))
        for k in spec['keys']:
            k['v'] = float(_num(k['v'], 'Quellzeit'))
        c['time']['map'] = spec
        return {'time': c['time']}

    @tool('Standbild einfügen: ab Clip-Sekunde at für length Sekunden')
    def freeze_frame(self, clip, at, length=0.5):
        _, c = self._clip(clip)
        e = fxb.new_effect('freeze', at=float(at), length=float(length))
        c['effects'].insert(0, e)
        return {'effect': e['id']}

    @tool('Bewegungsunschärfe: on, shutter (Verschlusswinkel 0-720°), samples (max. Proben), content (auch Bewegung im Bild)')
    def set_motion_blur(self, clip, on=True, shutter=None, samples=None, content=None):
        _, c = self._clip(clip)
        mb = c.setdefault('motion_blur', {})
        mb['on'] = bool(on)
        if shutter is not None:
            sh = float(_num(shutter, 'shutter'))
            if not 0.0 <= sh <= 720.0:
                raise ToolError('Verschlusswinkel muss zwischen 0 und 720° liegen')
            mb['shutter'] = sh
        if samples is not None:
            n = int(round(float(_num(samples, 'samples'))))
            if not 1 <= n <= 64:
                raise ToolError('Proben müssen zwischen 1 und 64 liegen')
            mb['samples'] = n
        if content is not None:
            mb['content'] = bool(content)
        return mb

    @tool('Ton eines Clips: volume (Zahl oder Keyframes über set_keyframe audio.volume), fade_in, fade_out, pitch (Halbtöne), mute, keep_pitch')
    def set_audio(self, clip, volume=None, fade_in=None, fade_out=None, pitch=None, mute=None, keep_pitch=None):
        _, c = self._clip(clip)
        au = c.setdefault('audio', {})
        for k, v in (('volume', volume), ('fade_in', fade_in), ('fade_out', fade_out), ('pitch', pitch), ('mute', mute), ('keep_pitch', keep_pitch)):
            if v is not None:
                au[k] = v
        return au

    # ------------------------------------------------------------------ Effekte
    def _effects(self, target):
        if target in ('grade', 'project'):
            return self.p.setdefault('grade', [])
        return self._clip(target)[1]['effects']

    @tool('Effekt hinzufügen: target = Clip-ID oder "grade" (ganzes Video); type aus der Effekt-Bibliothek; params; index (Reihenfolge)')
    def add_effect(self, target, type, params=None, index=None, mix=1.0):
        effs = self._effects(target)
        try:
            e = fxb.new_effect(type, mix=mix, **(params or {}))
        except KeyError as ex:
            raise ToolError(str(ex).strip('"'))
        prob = fxb.check_params(e)
        if prob:
            raise ToolError('; '.join(prob))
        if index is None:
            effs.append(e)
        else:
            effs.insert(int(index), e)
        return {'effect': e['id'], 'type': type}

    @tool('Effekt ändern: params (Teilmenge), on (an/aus), mix (Stärke 0-1)')
    def set_effect(self, target, effect, params=None, on=None, mix=None):
        effs = self._effects(target)
        e = next((x for x in effs if x['id'] == effect), None)
        if e is None:
            raise ToolError('Effekt %s nicht gefunden' % effect)
        if params:
            known = fxb.defaults(e['type'])
            for k, v in params.items():
                if k not in known:
                    raise ToolError('Effekt %s hat keinen Parameter %s' % (e['type'], k))
                e['params'][k] = v
        if on is not None:
            e['on'] = bool(on)
        if mix is not None:
            e['mix'] = mix
        prob = fxb.check_params(e)
        if prob:
            raise ToolError('; '.join(prob))
        return e

    @tool('Effekt entfernen')
    def remove_effect(self, target, effect):
        effs = self._effects(target)
        n = len(effs)
        effs[:] = [x for x in effs if x['id'] != effect]
        if len(effs) == n:
            raise ToolError('Effekt %s nicht gefunden' % effect)
        return {'removed': effect}

    @tool('Effekt in der Reihenfolge verschieben')
    def move_effect(self, target, effect, index):
        effs = self._effects(target)
        e = next((x for x in effs if x['id'] == effect), None)
        if e is None:
            raise ToolError('Effekt %s nicht gefunden' % effect)
        effs.remove(e)
        effs.insert(max(0, min(int(index), len(effs))), e)
        return {'order': [x['id'] for x in effs]}

    @tool('Effekt duplizieren (direkt dahinter)')
    def duplicate_effect(self, target, effect):
        effs = self._effects(target)
        e = next((x for x in effs if x['id'] == effect), None)
        if e is None:
            raise ToolError('Effekt %s nicht gefunden' % effect)
        d = copy.deepcopy(e)
        d['id'] = model.new_id('e')
        effs.insert(effs.index(e) + 1, d)
        return {'effect': d['id']}

    @tool('Effekt-Maske setzen (Effekt wirkt nur innerhalb); mask = Maskenangaben wie bei add_mask oder null')
    def set_effect_mask(self, target, effect, mask=None):
        effs = self._effects(target)
        e = next((x for x in effs if x['id'] == effect), None)
        if e is None:
            raise ToolError('Effekt %s nicht gefunden' % effect)
        if mask is not None and not isinstance(mask, dict):
            raise ToolError('mask muss ein Objekt sein')
        mask = dict(mask or {})
        if mask.get('type') == 'subject' and not masks_mod.subject_available():
            raise ToolError('Personen-Maske braucht das Freistell-Modell (RobustVideoMatting, Pfad über STAREDIT_RVM)')
        try:
            e['mask'] = masks_mod.new_mask(mask.pop('type', 'circle'), **mask) if mask else None
        except (ValueError, TypeError) as ex:
            raise ToolError(str(ex))
        return {'effect': effect, 'mask': bool(e['mask'])}

    # ------------------------------------------------------------------ Masken, Übergänge, Text
    @tool('Maske hinzufügen: type circle|rect|polygon|freehand|shape|linear|radial|subject und Werte (cx, cy, w, h, rotation, feather, '
          'expand, invert, mode add|subtract|intersect|difference, points, shape, radius)')
    def add_mask(self, clip, type='circle', props=None):
        _, c = self._clip(clip)
        if type == 'subject' and not masks_mod.subject_available():
            raise ToolError('Personen-Maske braucht das Freistell-Modell (RobustVideoMatting, Pfad über STAREDIT_RVM)')
        if props is not None and not isinstance(props, dict):
            raise ToolError('props muss ein Objekt sein')
        try:
            if type in ('polygon', 'freehand') and props and props.get('absolute'):
                pr = dict(props)
                pts = pr.pop('points')
                pr.pop('absolute')
                m = masks_mod.from_absolute_points(pts, type, **pr)
            else:
                m = masks_mod.new_mask(type, **(props or {}))
        except (ValueError, TypeError) as e:
            raise ToolError(str(e))
        c['masks'].append(m)
        return {'mask': m['id']}

    @tool('Maske ändern (Werte als props)')
    def set_mask(self, clip, mask, props):
        _, c = self._clip(clip)
        m = next((x for x in c['masks'] if x['id'] == mask), None)
        if m is None:
            raise ToolError('Maske %s nicht gefunden' % mask)
        for k, v in props.items():
            if k not in masks_mod.DEFAULTS and k not in ('type',):
                raise ToolError('Masken-Wert %s unbekannt' % k)
            m[k] = v
        return m

    @tool('Maske entfernen')
    def remove_mask(self, clip, mask):
        _, c = self._clip(clip)
        n = len(c['masks'])
        c['masks'] = [x for x in c['masks'] if x['id'] != mask]
        if len(c['masks']) == n:
            raise ToolError('Maske %s nicht gefunden' % mask)
        return {'removed': mask}

    @tool('Übergang zum Clip setzen (vom vorherigen Clip der Spur): type, dur (s), params, curve, align (0.5 = mittig am Schnitt); type none entfernt')
    def set_transition(self, clip, type, dur=0.4, params=None, curve=None, align=0.5):
        _, c = self._clip(clip)
        if type in ('none', None):
            c['transition_in'] = None
            return {'transition': None}
        if type == 'vorlage':                                          # Übergang aus der Effektbibliothek (aus Vorlagen)
            from .transfer_presets import load
            from . import reconstruct
            pre = load(self.lib.root, (params or {}).get('preset', ''))
            res = reconstruct.apply_transition(self.p, c['start'], pre, float((params or {}).get('strength', 1.0)))
            c['transition_in'] = None                                  # steht jetzt als Keyframes in den Vorlagen-Ebenen
            return {'transition': {'type': 'vorlage', 'preset': pre['name'], 'labels': res.get('labels', [])}}
        if type not in tr_mod.REGISTRY:
            raise ToolError('Übergang %r unbekannt (%s)' % (type, ', '.join(tr_mod.REGISTRY)))
        t = {'type': type, 'dur': float(_num(dur, 'dur')), 'align': min(1.0, max(0.0, float(_num(align, 'align')))),
             'params': params or {}}
        if curve is not None:
            t['curve'] = curve
        _check_transition(t)
        c['transition_in'] = t
        return {'transition': t}

    @tool('Kombi-Übergang am Schnitt vor clip (Clip danach) als Keyframes auf beiden Clips: recipe (zoom_blur_spin, '
          'flash_zoom_shake, whip_blur, velocity_punch, blur_to_sharp, spin_flash, rgb_punch, zoom_through), strength '
          '(0.2-3), before/after = Bilder vor/nach dem Schnitt, direction 1/-1; ersetzt den Übergang an diesem Schnitt')
    def combo_transition(self, clip, recipe, strength=1.0, before=None, after=None, direction=1):
        from . import combo
        self._clip(clip)
        tr, a, b = combo.at_cut(self.p, clip)
        if a is not None and (tr.get('locked') or a.get('locked')):
            raise ToolError('Clip davor ist gesperrt')
        fr = None
        if before is not None or after is not None:
            d = combo.RECIPES.get(recipe, {}).get('frames', (5, 6))
            fr = (int(_num(before, 'before')) if before is not None else d[0], int(_num(after, 'after')) if after is not None else d[1])
        try:
            r = combo.apply(self.p, a, b, recipe, float(_num(strength, 'strength')), fr, direction)
        except ValueError as e:
            raise ToolError(str(e))
        b['transition_in'] = None
        r['clip_before'] = a['id'] if a is not None else None
        return r

    @tool('Kombi-Übergang am Schnitt vor clip entfernen (nur seine Effekte, Tempo und Bewegungsunschärfe)')
    def remove_combo(self, clip):
        from . import combo
        self._clip(clip)
        _, a, b = combo.at_cut(self.p, clip)
        combo.remove(a, b)
        return {'clip': clip}

    @tool('Kombi-Übergänge auflisten (Rezepte mit Bausteinen)', mutates=False)
    def list_combos(self):
        from . import combo
        return {'combos': combo.recipes()}

    @tool('Übergänge aus der Effektbibliothek auflisten (aus Vorlagen gelernt: Wischer, Zoom-Stoß, Blitz, Schwarzbild, geteilt, Unschärfe, Glitch)', mutates=False)
    def list_transition_presets(self, label=None):
        from .transfer_presets import list_presets
        out = list_presets(self.lib.root)
        return [p for p in out if not label or label in p['labels']]

    # ------------------------------------------------------------------ Vorlagen-Nachbau & Übergänge als Objekte
    @tool('Überblick über den Vorlagen-Nachbau: Ebenen, Szenen, Schnitte und die Übergänge an jedem Schnitt (mit Art)', mutates=False)
    def reference_overview(self):
        from . import reconstruct
        tr = reconstruct.ref_tracks(self.p)
        out = {'layers': {k: {'track': t['id'], 'name': t['name'], 'blocks': len(t['clips']), 'visible': t.get('visible', True),
                              'keyframes': sum(reconstruct.count_keys(c) for c in t['clips'])} for k, t in tr.items()},
               'reference': self.p.get('reference'), 'cuts': []}
        for c in reconstruct.cut_list(self.p):
            tr_ = reconstruct.transition_at(self.p, c)
            out['cuts'].append({'t': round(c, 4), 'labels': tr_['labels'], 'frames': [tr_['frames'][0]['d'], tr_['frames'][-1]['d']]
                                if tr_['frames'] else []})
        return out

    @tool('Übergang an einem Schnitt ansehen (Zeit in s, nächster Schnitt): Bilder davor/danach mit Kamera, Unschärfe, Glitch, Blitz', mutates=False)
    def transition_info(self, t):
        from . import reconstruct
        try:
            cut = reconstruct.nearest_cut(self.p, float(t))
        except ValueError as e:
            raise ToolError(str(e))
        return reconstruct.transition_at(self.p, cut)

    @tool('Übergang an einem Schnitt als Preset in die Effektbibliothek speichern (danach an jedem Schnitt einsetzbar)', mutates=False)
    def save_transition(self, t, name):
        from . import reconstruct
        try:
            cut = reconstruct.nearest_cut(self.p, float(t))
        except ValueError as e:
            raise ToolError(str(e))
        if not str(name).strip():
            raise ToolError('Name fehlt')
        return reconstruct.save_transition(self.lib.root, self.p, cut, str(name).strip())

    @tool('Übergangs-Preset aus der Effektbibliothek an einem Schnitt einsetzen (schreibt Keyframes und Blöcke in die Vorlagen-Ebenen); strength 0..2')
    def apply_transition(self, t, preset, strength=1.0):
        from . import reconstruct
        from .transfer_presets import load
        try:
            cut = reconstruct.nearest_cut(self.p, float(t))
            pre = load(self.lib.root, preset)
        except (ValueError, KeyError) as e:
            raise ToolError(str(e))
        res = reconstruct.apply_transition(self.p, cut, pre, float(strength))
        res['cut'] = cut
        return res

    @tool('Medium eines Clips austauschen; Länge, Keyframes, Effekte, Masken, Tempo und Übergänge bleiben (src_in: Startstelle im neuen Medium)')
    def replace_media(self, clip, media, src_in=None):
        tr, c = self._clip(clip)
        if c['kind'] != 'media':
            raise ToolError('nur Medien-Clips lassen sich austauschen')
        m = self.p['media'].get(media)
        if m is None:
            raise ToolError('Medium %s nicht gefunden' % media)
        if not model.clip_fits(tr['kind'], 'media', m):
            raise ToolError('%s passt nicht auf diese Spur (%s)' % (m.get('name', media), tr['kind']))
        old = self.p['media'].get(c['media']) or {}
        if (m['kind'] == 'audio') != (old.get('kind') == 'audio'):
            raise ToolError('Bild/Video und Ton lassen sich nicht gegeneinander tauschen')
        s0 = float(src_in) if src_in is not None else float(c.get('src_in', 0.0))
        if m['kind'] == 'video':
            lo, hi = timemap.source_span(c)
            need = hi - lo
            dur_m = float(m.get('duration') or 0.0)
            if s0 + hi > dur_m:
                s0 = max(0.0, dur_m - hi - 0.02)
            s0 = min(max(0.0, s0), max(0.0, dur_m - 0.05))
        else:
            s0 = 0.0
        c['media'] = media
        c['src_in'] = round(s0, 4)
        c.pop('ai_shot_media', None)
        return {'clip': c['id'], 'media': media, 'src_in': c['src_in']}

    @tool('Bauplan der Vorlage: Szenen mit Kamera-Keyframes (Kurven), jeder Übergang mit allen Bestandteilen in Reihenfolge, '
          'Effekte in Szenen, Schnitte gegen die Schläge. Schreibt bauplan.json und bauplan.txt ins Projekt', mutates=False)
    def blueprint(self, beats=True):
        from . import blueprint as bpm
        tf = os.path.join(self.dir, 'transfer.json')
        if not os.path.exists(tf):
            raise ToolError('Kein Vorlagen-Nachbau in diesem Projekt (erst make/Nachbau ausführen)')
        with open(tf, encoding='utf-8') as fh:
            prof = json.load(fh)
        bt = None
        if beats:
            ref = (self.p.get('ai') or {}).get('reference') or next((k for k, v in self.p['media'].items() if v.get('role') == 'reference'), None)
            m = self.p['media'].get(ref) if ref else None
            if m and m.get('has_audio'):
                try:
                    from .analysis import cached
                    from .analysis.audio import analyze_music
                    bt = cached('music', m['path'], analyze_music, os.path.join(self.lib.root, '.analysis')).get('beats')
                except Exception:
                    bt = None
        W, H = self.p['settings']['width'], self.p['settings']['height']
        bp = bpm.blueprint(prof, beats=bt, w_over_h=W / float(H))
        txt = bpm.text(bp)
        with open(os.path.join(self.dir, 'bauplan.json'), 'w', encoding='utf-8') as fh:
            json.dump(bp, fh, ensure_ascii=False, indent=1)
        with open(os.path.join(self.dir, 'bauplan.txt'), 'w', encoding='utf-8') as fh:
            fh.write(txt + '\n')
        return {'text': txt, 'files': ['bauplan.json', 'bauplan.txt'], 'scenes': len(bp['szenen']), 'transitions': len(bp['übergänge'])}

    @tool('Render-Prüfung gegen die Vorlage: fertiges Video mit derselben Analyse messen und je Übergang/Bestandteil melden, '
          'ob er fehlt, zu früh/spät, zu kurz/lang, zu schwach/stark, falsche Art/Richtung ist oder der Clip falsch wechselt; '
          'fix=true korrigiert die Vorlage-Ebenen und behält das nur, wenn das neue Render besser passt (rounds 1..3); '
          'path = schon gerendertes Video (sonst wird klein gerendert)', mutates=False)
    def verify_edit(self, fix=False, rounds=1, path=None):
        from . import verify as vf
        try:
            rep = vf.verify_and_fix(self, rounds=max(1, min(3, int(rounds))), fix_errors=bool(fix), edit_path=path)
        except ValueError as e:
            raise ToolError(str(e))
        txt = vf.text(rep)
        with open(os.path.join(self.dir, 'pruefung.json'), 'w', encoding='utf-8') as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=1)
        with open(os.path.join(self.dir, 'pruefung.txt'), 'w', encoding='utf-8') as fh:
            fh.write(txt + '\n')
        return {'text': txt, 'score': rep['score'], 'errors': rep['fehler'], 'fixes': rep['korrekturen'], 'history': rep['verlauf']}

    @tool('Abgleich mit der Vorlage: Edit und Vorlage je Szene messen, Helligkeit und Unschärfe der Vorlage-Ebenen '
          'nachstellen (ein Undo-Schritt je Runde) und daraus für den nächsten Nachbau lernen; rounds 1..3', mutates=False)
    def calibrate(self, rounds=1, scale=0.25):
        from . import calibrate as cal
        try:
            return cal.calibrate(self, rounds=max(1, min(3, int(rounds))), scale=float(scale))
        except ValueError as e:
            raise ToolError(str(e))

    @tool('Älteres Projekt mit verstecktem Vorlagen-Filter in bearbeitbare Vorlagen-Ebenen umwandeln')
    def reference_to_tracks(self):
        from . import reconstruct
        cfg = self.p.get('transfer') or {}
        if not cfg.get('file'):
            raise ToolError('Projekt hat keinen Vorlagen-Nachbau')
        path = cfg['file'] if os.path.isabs(cfg['file']) else os.path.join(self.dir, cfg['file'])
        with open(path, encoding='utf-8') as fh:
            prof = json.load(fh)
        ref = (self.p.get('ai') or {}).get('reference') or next((k for k, v in self.p['media'].items() if v.get('role') == 'reference'), None)
        from .calibrate import learned_defaults
        return reconstruct.build_tracks(self.p, prof, reference=ref, learned=learned_defaults(self.lib.root))

    @tool('Text ändern (text, font, size, bold, italic, tracking, line_spacing, align, color, gradient, stroke, stroke_color, shadow, glow, anim_in, anim_out)')
    def set_text(self, clip, props):
        _, c = self._clip(clip)
        if c['kind'] != 'text':
            raise ToolError('kein Text-Clip')
        for k, v in props.items():
            if k not in model.default_text() and k != 'gradient':
                raise ToolError('Text-Eigenschaft %s unbekannt' % k)
            if k in ('anim_in', 'anim_out') and isinstance(v, dict):
                c['text'].setdefault(k, {}).update(v)
            elif k in ('shadow', 'glow') and isinstance(v, dict):
                c['text'].setdefault(k, {}).update(v)
            else:
                c['text'][k] = v
        return c['text']

    # ------------------------------------------------------------------ Marken & Takt
    @tool('Marke setzen (kind beat|downbeat|drop|user)')
    def add_marker(self, t, kind='user', label='', strength=1.0):
        self.p['markers'].append({'t': float(t), 'kind': kind, 'label': label, 'strength': float(strength)})
        self.p['markers'].sort(key=lambda m: m['t'])
        return {'markers': len(self.p['markers'])}

    @tool('Schnittkanten der Clips einer Spur auf die nächsten Schlag-Marken ziehen (tolerance in s)')
    def snap_to_beats(self, track, tolerance=0.12, kinds=('beat', 'downbeat', 'drop')):
        tr = self._track(track)
        beats = sorted(m['t'] for m in self.p['markers'] if m['kind'] in kinds)
        if not beats:
            raise ToolError('keine Schlag-Marken (erst Musik analysieren)')
        moved = 0
        fps = self.p['settings']['fps']
        clips = sorted(tr['clips'], key=lambda c: c['start'])
        for i, c in enumerate(clips[1:], 1):
            b = min(beats, key=lambda x: abs(x - c['start']))
            if 1e-6 < abs(b - c['start']) <= tolerance:
                b = int(b * fps) / fps                                 # Schnittbild = floor(t * fps)
                prev = clips[i - 1]
                d = b - c['start']
                if model.clip_end(prev) == c['start'] or abs(model.clip_end(prev) - c['start']) < 1e-6:
                    prev['dur'] += d
                c['start'] = b
                c['dur'] -= d
                moved += 1
        return {'moved': moved}

    # ------------------------------------------------------------------ Kopieren & Einfügen, Presets
    @tool('Kopieren: what = effects | settings | animation | graph | grade; clip, optional path/t', mutates=False)
    def copy(self, what, clip=None, path=None, t=None, effects=None):
        if what == 'grade':
            self.clipboard['grade'] = copy.deepcopy(self.p.get('grade', []))
        else:
            _, c = self._clip(clip, write=False)
            if what == 'effects':
                self.clipboard['effects'] = [copy.deepcopy(e) for e in c['effects'] if effects is None or e['id'] in effects]
            elif what == 'settings':
                self.clipboard['settings'] = {k: copy.deepcopy(c[k]) for k in ('transform', 'effects', 'masks', 'blend', 'motion_blur', 'time', 'fit', 'object3d') if k in c}
            elif what == 'animation':
                if path:
                    cont, key = _resolve(c, path)
                    if cont.get(key) is None:
                        raise ToolError('%s hat keinen Wert zum Kopieren' % path)
                    self.clipboard['animation'] = {path: copy.deepcopy(cont.get(key))}
                else:
                    self.clipboard['animation'] = {'transform.' + k: copy.deepcopy(v) for k, v in c.get('transform', {}).items() if anim.is_animated(v)}
            elif what == 'graph':
                cont, key = _resolve(c, path)
                spec = cont.get(key)
                if not anim.is_animated(spec):
                    raise ToolError('%s hat keine Keyframes' % path)
                k = min(spec['keys'], key=lambda kk: abs(kk['t'] - float(t or 0)))
                self.clipboard['graph'] = k.get('i', 'linear')
            else:
                raise ToolError('kann %r nicht kopieren' % what)
        return {'copied': what}

    @tool('Einfügen (was zuletzt kopiert wurde): what wie bei copy; target Clip oder grade')
    def paste(self, what, target=None, path=None, t=None):
        if what not in self.clipboard:
            raise ToolError('nichts kopiert (%s)' % what)
        data = copy.deepcopy(self.clipboard[what])
        if what == 'grade' or (what == 'effects' and target in ('grade', 'project')):
            dst = self.p.setdefault('grade', [])
            for e in (data if isinstance(data, list) else []):
                e['id'] = model.new_id('e')
                dst.append(e)
            return {'pasted': len(data)}
        _, c = self._clip(target)
        if what == 'effects':
            for e in data:
                e['id'] = model.new_id('e')
                c['effects'].append(e)
        elif what == 'settings':
            for k, v in data.items():
                c[k] = v
            for e in c['effects']:
                e['id'] = model.new_id('e')
            for m in c['masks']:
                m['id'] = model.new_id('m')
        elif what == 'animation':
            for pth, spec in data.items():
                pth = pth if not path else path
                cont, key = _resolve(c, pth)
                cont[key] = _coerce(_type_ref(c, cont, key, pth), spec, pth)
        elif what == 'graph':
            cont, key = _resolve(c, path)
            spec = cont.get(key)
            if not anim.is_animated(spec):
                raise ToolError('%s hat keine Keyframes' % path)
            for k in spec['keys']:
                if t is None or abs(k['t'] - float(t)) < 1e-3:
                    k['i'] = data
        return {'pasted': what}

    @tool('Preset speichern: kind (effect, stack, grade, curve, anim, transition, shake, text, layout, mask), name, aus clip/effect/path', mutates=False)
    def save_preset(self, kind, name, clip=None, effect=None, path=None, t=None, data=None):
        if data is None:
            if kind == 'grade' and clip is None:
                data = copy.deepcopy(self.p.get('grade', []))
            else:
                _, c = self._clip(clip, write=False)
                if kind in ('effect', 'layout', 'shake'):
                    e = next((x for x in c['effects'] if x['id'] == effect), None)
                    if e is None:
                        raise ToolError('Effekt %s nicht gefunden' % effect)
                    data = copy.deepcopy(e['params'] if kind == 'shake' else {k: e[k] for k in ('type', 'on', 'mix', 'params')})
                elif kind in ('stack', 'grade'):
                    data = [{k: e[k] for k in ('type', 'on', 'mix', 'params')} for e in c['effects']]
                elif kind == 'transition':
                    data = copy.deepcopy(c.get('transition_in'))
                    if not data:
                        raise ToolError('Clip hat keinen Übergang')
                elif kind == 'text':
                    if 'text' not in c:
                        raise ToolError('Clip %s ist kein Textclip' % c['id'])
                    data = {k: v for k, v in c['text'].items() if k != 'text'}
                elif kind == 'mask':
                    m = c['masks'][-1] if c['masks'] else None
                    if m is None:
                        raise ToolError('Clip hat keine Maske')
                    data = {k: v for k, v in m.items() if k != 'id'}
                elif kind == 'curve':
                    cont, key = _resolve(c, path)
                    spec = cont.get(key)
                    if not anim.is_animated(spec) or not spec['keys']:
                        raise ToolError('%s hat keine Keyframes' % path)
                    k = min(spec['keys'], key=lambda kk: abs(kk['t'] - float(_num(t or 0, 't'))))
                    data = k.get('i', 'linear')
                elif kind == 'anim':
                    tracks = {}
                    for k, v in c.get('transform', {}).items():
                        if anim.is_animated(v):
                            tracks['transform.' + k] = [[kk['t'] / c['dur'], kk['v'], kk.get('i', 'linear')] for kk in v['keys']]
                    if anim.is_animated(c['time'].get('speed')):
                        tracks['time.speed'] = [[kk['t'] / c['dur'], kk['v'], kk.get('i', 'linear')] for kk in c['time']['speed']['keys']]
                    data = {'relative': True, 'tracks': tracks}
        _check_preset(kind, data)
        try:
            self.presets.save(kind, name, data)
        except (ValueError, PermissionError) as e:
            raise ToolError(str(e))
        return {'saved': '%s/%s' % (kind, name)}

    @tool('Presets einer Art auflisten', mutates=False)
    def list_presets(self, kind):
        try:
            return self.presets.list(kind)
        except ValueError as e:
            raise ToolError(str(e))

    @tool('Preset löschen (nur eigene)', mutates=False)
    def delete_preset(self, kind, name):
        try:
            self.presets.delete(kind, name)
        except (KeyError, ValueError, PermissionError) as e:
            raise ToolError(str(e).strip("'"))
        return {'deleted': name}

    @tool('Preset duplizieren', mutates=False)
    def duplicate_preset(self, kind, name, new_name):
        try:
            return {'saved': self.presets.duplicate(kind, name, new_name)}
        except FileExistsError:
            raise ToolError('Preset %s/%s gibt es schon' % (kind, new_name))
        except (KeyError, ValueError) as e:
            raise ToolError(str(e).strip("'"))

    @tool('Preset als QR-Code teilen: kind, name -> PNG-Bild(er) im Projektordner (qr/); große Presets auf mehrere '
          'nummerierte Codes verteilt', mutates=False)
    def share_qr(self, kind, name):
        from . import qr
        try:
            data = self.presets.get(kind, name)
        except (KeyError, ValueError) as e:
            raise ToolError(str(e).strip("'"))
        paths = qr.write_codes(kind, name, data, os.path.join(self.dir, 'qr'))
        return {'files': [os.path.relpath(p, self.dir) for p in paths], 'codes': len(paths)}

    @tool('QR-Code(s) einlesen (Foto oder Screenshot, auch mehrere Bilder für mehrteilige Codes): Preset wird in der '
          'Bibliothek gespeichert; target: gleich anwenden', mutates=False)
    def import_qr(self, images, name=None, target=None):
        from . import qr
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, (list, tuple)) or not images or not all(isinstance(x, str) for x in images):
            raise ToolError('images: Bilddatei oder Liste von Bilddateien angeben')
        texts = []
        for im in images:
            path = im if os.path.isabs(im) else os.path.join(self.dir, im)
            try:
                texts += [t for t in qr.read_codes(path) if t not in texts]
            except ValueError as e:
                raise ToolError('%s: %s' % (im, e))
        kind = qr.classify(texts)
        if kind == 'videostar':
            raise ToolError('Video-Star-Code (%s): darin steht nur eine Nummer, der Effekt selbst liegt auf dem Server '
                            'von Video Star. Zum Nachbauen: Effekt in Video Star auf einen Testclip legen, als Bildschirm'
                            'aufnahme schicken – daraus wird ein Übergangs-Preset.' % ', '.join(texts))
        if kind != 'staredit':
            raise ToolError('kein StarEdit-Code erkannt' + (' (gelesen: %s)' % ', '.join(t[:30] for t in texts) if texts else
                                                           ' – Code ganz und scharf aufnehmen'))
        try:
            pk, pname, data = qr.unpack(texts)
        except (ValueError, KeyError) as e:
            raise ToolError(str(e))
        _check_preset(pk, data)
        pname = name or pname
        self.presets.save(pk, pname, data)
        out = {'saved': '%s/%s' % (pk, pname), 'kind': pk, 'name': pname}
        if target:
            out['applied'] = self.call('apply_preset', kind=pk, name=pname, target=target)
        return out

    @tool('Preset anwenden: kind, name, target (Clip-ID oder grade), bei curve: path und optional t')
    def apply_preset(self, kind, name, target=None, path=None, t=None):
        try:
            data = self.presets.get(kind, name)
        except (KeyError, ValueError) as e:
            raise ToolError(str(e).strip("'"))
        try:
            return self._apply_preset(kind, name, data, target, path, t)
        except (TypeError, ValueError, KeyError, AttributeError, IndexError) as e:
            raise ToolError('Preset %s/%s passt nicht: %s' % (kind, name, str(e).strip("'")))

    def _apply_preset(self, kind, name, data, target, path, t):
        if kind in ('effect', 'layout'):
            _check_effects([data])
        elif kind in ('stack', 'grade'):
            _check_effects(data)
        elif kind == 'transition':
            _check_transition(data)
        if kind == 'grade' and target in (None, 'grade', 'project'):
            self.p['grade'] = [dict(e, id=model.new_id('e')) for e in data]
            return {'grade': [e['type'] for e in self.p['grade']]}
        _, c = self._clip(target)
        if kind in ('effect', 'layout'):
            c['effects'].append(dict(copy.deepcopy(data), id=model.new_id('e')))
        elif kind in ('stack', 'grade'):
            c['effects'].extend(dict(copy.deepcopy(e), id=model.new_id('e')) for e in data)
        elif kind == 'shake':
            old = next((e for e in c['effects'] if e['type'] == 'shake'), None)
            if old:
                old['params'].update(data)
            else:
                c['effects'].append(fxb.new_effect('shake', **data))
        elif kind == 'transition':
            c['transition_in'] = copy.deepcopy(data)
        elif kind == 'text':
            if c['kind'] != 'text':
                raise ToolError('kein Text-Clip')
            c['text'].update(copy.deepcopy(data))
        elif kind == 'mask':
            d = dict(data)
            c['masks'].append(masks_mod.new_mask(d.pop('type', 'circle'), **d))
        elif kind == 'curve':
            cont, key = _resolve(c, path)
            spec = cont.get(key)
            if not anim.is_animated(spec):
                raise ToolError('%s hat keine Keyframes' % path)
            anim.curve_fn(data)
            for k in spec['keys']:
                if t is None or abs(k['t'] - float(t)) < 1e-3:
                    k['i'] = copy.deepcopy(data)
        elif kind == 'anim':
            for pth, keys in data['tracks'].items():
                cont, key = _resolve(c, pth)
                scale = c['dur'] if data.get('relative', True) else 1.0
                spec = anim.keys_from([[k[0] * scale] + list(k[1:]) for k in keys])
                cont[key] = _coerce(_type_ref(c, cont, key, pth), spec, pth)
        return {'applied': '%s/%s' % (kind, name)}

    # ------------------------------------------------------------------ Verlauf, Versionen
    @tool('Rückgängig')
    def undo(self):
        try:
            self.p, label = self.hist.undo(self.p)
        except IndexError as e:
            raise ToolError(str(e))
        self.lib.autosave(self.p)
        return {'undone': label}

    @tool('Wiederholen')
    def redo(self):
        try:
            self.p, label = self.hist.redo(self.p)
        except IndexError as e:
            raise ToolError(str(e))
        self.lib.autosave(self.p)
        return {'redone': label}

    @tool('Version speichern (mit Notiz)', mutates=False)
    def save_version(self, note='', author='nutzer'):
        self.save()
        return self.lib.save_version(self.p, note, author)

    @tool('Versionen auflisten', mutates=False)
    def list_versions(self):
        return self.lib.versions(self.p['id'])

    @tool('Version wiederherstellen (der aktuelle Stand bleibt per Undo erreichbar)')
    def restore_version(self, v):
        try:
            self.p = self.lib.load_version(self.p['id'], v)
        except KeyError as e:
            raise ToolError(str(e))
        return {'restored': v}

    @tool('zwei Versionen vergleichen (a, b = Versionsnummern oder "aktuell")', mutates=False)
    def diff_versions(self, a, b='aktuell'):
        pa = self.p if a == 'aktuell' else self.lib.load_version(self.p['id'], a)
        pb = self.p if b == 'aktuell' else self.lib.load_version(self.p['id'], b)
        return project_diff(pa, pb)

    @tool('Übersicht über das Projekt (Spuren, Clips, Effekte, Übergänge)', mutates=False)
    def summary(self):
        return model.summary(self.p)

    @tool('Effekt-Bibliothek (alle Effekte mit Parametern)', mutates=False)
    def effect_catalog(self):
        return fxb.catalog()

    @tool('Liste der Übergänge', mutates=False)
    def transition_catalog(self):
        return tr_mod.catalog()
