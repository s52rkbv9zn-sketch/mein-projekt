"""Projektbibliothek: Projekte anlegen, öffnen, speichern, umbenennen, duplizieren, löschen (Papierkorb),
wiederherstellen; automatisches Speichern; Undo/Redo-Verlauf; Versionen mit Notiz und Vergleich."""
import copy
import json
import os
import shutil
import time

from . import model

DEFAULT_ROOT = os.environ.get('STAREDIT_HOME', os.path.join(os.path.expanduser('~'), 'StarEdit'))


def write_json(path, data):
    """atomar schreiben (erst temporäre Datei, dann umbenennen) – kein halbes Projekt nach einem Absturz"""
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _link_or_copy(src, dst):
    """feste Verknüpfung statt Kopie (kein doppelter Speicher); nur Dateien, die sich nie ändern (Medien)"""
    if os.sep + 'media' + os.sep in src:
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


class History:
    """Undo/Redo über Momentaufnahmen des Projekts (JSON-Text, klein und zuverlässig)"""

    def __init__(self, limit=200):
        self.undo_stack, self.redo_stack = [], []
        self.limit = limit

    def push(self, project, label):
        self.undo_stack.append((label, json.dumps(project, ensure_ascii=False)))
        if len(self.undo_stack) > self.limit:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self, project):
        if not self.undo_stack:
            raise IndexError('nichts zum Rückgängigmachen')
        label, snap = self.undo_stack.pop()
        self.redo_stack.append((label, json.dumps(project, ensure_ascii=False)))
        return json.loads(snap), label

    def redo(self, project):
        if not self.redo_stack:
            raise IndexError('nichts zum Wiederholen')
        label, snap = self.redo_stack.pop()
        self.undo_stack.append((label, json.dumps(project, ensure_ascii=False)))
        return json.loads(snap), label

    def labels(self):
        return {'undo': [l for l, _ in self.undo_stack[-20:]], 'redo': [l for l, _ in self.redo_stack[-20:]]}


class Library:
    def __init__(self, root=None):
        self.root = os.path.abspath(root or DEFAULT_ROOT)
        os.makedirs(os.path.join(self.root, 'projects'), exist_ok=True)
        os.makedirs(os.path.join(self.root, '.trash'), exist_ok=True)
        os.makedirs(os.path.join(self.root, '.analysis'), exist_ok=True)

    def path(self, pid):
        return os.path.join(self.root, 'projects', pid)

    def list_projects(self):
        out = []
        base = os.path.join(self.root, 'projects')
        for pid in sorted(os.listdir(base)):
            f = os.path.join(base, pid, 'project.json')
            if not os.path.exists(f):
                continue
            try:
                p = read_json(f)
            except Exception as e:
                out.append({'id': pid, 'name': '(beschädigt: %s)' % e, 'modified': '', 'damaged': True})
                continue
            auto = os.path.join(base, pid, 'autosave.json')
            out.append({'id': pid, 'name': p.get('name', pid), 'modified': p.get('modified', ''),
                        'size': '%dx%d' % (p['settings']['width'], p['settings']['height']), 'fps': p['settings']['fps'],
                        'duration': round(model.project_duration(p), 2), 'versions': len(self.versions(pid)),
                        'recoverable': os.path.exists(auto) and os.path.getmtime(auto) > os.path.getmtime(f) + 1})
        out.sort(key=lambda d: d.get('modified', ''), reverse=True)
        return out

    def create(self, name='Neues Projekt', width=1080, height=1920, fps=30, duration=0.0):
        p = model.new_project(name, width, height, fps, duration)
        d = self.path(p['id'])
        os.makedirs(os.path.join(d, 'versions'), exist_ok=True)
        os.makedirs(os.path.join(d, 'renders'), exist_ok=True)
        os.makedirs(os.path.join(d, 'cache'), exist_ok=True)
        write_json(os.path.join(d, 'project.json'), p)
        return p['id']

    def load(self, pid, recover=False):
        d = self.path(pid)
        f, auto = os.path.join(d, 'project.json'), os.path.join(d, 'autosave.json')
        if not os.path.exists(f):
            raise KeyError('Projekt %s nicht gefunden' % pid)
        if recover and os.path.exists(auto) and os.path.getmtime(auto) >= os.path.getmtime(f):
            return model.migrate(read_json(auto)), True
        return model.migrate(read_json(f)), False

    def save(self, project):
        project['modified'] = model.now()
        d = self.path(project['id'])
        os.makedirs(d, exist_ok=True)
        write_json(os.path.join(d, 'project.json'), project)
        auto = os.path.join(d, 'autosave.json')
        if os.path.exists(auto):
            os.remove(auto)

    def autosave(self, project):
        write_json(os.path.join(self.path(project['id']), 'autosave.json'), project)

    def rename(self, pid, name):
        p, _ = self.load(pid)
        p['name'] = name
        self.save(p)

    def duplicate(self, pid, name=None):
        p, _ = self.load(pid, recover=True)
        q = copy.deepcopy(p)
        q['id'] = model.new_id('p')
        q['name'] = name or (p['name'] + ' (Kopie)')
        q['created'] = model.now()
        shutil.copytree(self.path(pid), self.path(q['id']), ignore=shutil.ignore_patterns('renders', 'cache', 'autosave.json', 'uploads'),
                        copy_function=_link_or_copy)          # große Medien nicht kopieren, sondern verlinken
        os.makedirs(os.path.join(self.path(q['id']), 'renders'), exist_ok=True)
        os.makedirs(os.path.join(self.path(q['id']), 'cache'), exist_ok=True)
        self.save(q)
        return q['id']

    def find_media(self, fp):
        """Datei mit diesem Inhalts-Fingerabdruck in irgendeinem Projekt der Bibliothek (Pfad) oder None"""
        if not fp:
            return None
        for e in self.list_projects():
            try:
                p = read_json(os.path.join(self.path(e['id']), 'project.json'))
            except Exception:
                continue
            for m in (p.get('media') or {}).values():
                if m.get('fp') == fp and os.path.exists(m.get('path', '')):
                    return m['path']
        return None

    def delete(self, pid):
        """in den Papierkorb (wiederherstellbar)"""
        src = self.path(pid)
        if not os.path.exists(src):
            raise KeyError('Projekt %s nicht gefunden' % pid)
        dst = os.path.join(self.root, '.trash', '%s_%d' % (pid, int(time.time())))
        shutil.move(src, dst)
        return dst

    def trash(self):
        base = os.path.join(self.root, '.trash')
        out = []
        for e in sorted(os.listdir(base)):
            f = os.path.join(base, e, 'project.json')
            if os.path.exists(f):
                out.append({'entry': e, 'id': e.rsplit('_', 1)[0], 'name': read_json(f).get('name', '')})
        return out

    def restore(self, entry):
        src = os.path.join(self.root, '.trash', entry)
        pid = entry.rsplit('_', 1)[0]
        if os.path.exists(self.path(pid)):
            raise FileExistsError('Projekt %s gibt es schon' % pid)
        shutil.move(src, self.path(pid))
        return pid

    # ------------------------------------------------------------------ Versionen
    def _vdir(self, pid):
        d = os.path.join(self.path(pid), 'versions')
        os.makedirs(d, exist_ok=True)
        return d

    def versions(self, pid):
        idx = os.path.join(self._vdir(pid), 'index.json')
        return read_json(idx) if os.path.exists(idx) else []

    def save_version(self, project, note, author='nutzer', render=None, qa=None):
        pid = project['id']
        vs = self.versions(pid)
        n = (vs[-1]['v'] + 1) if vs else 1
        write_json(os.path.join(self._vdir(pid), 'v%03d.json' % n), project)
        meta = {'v': n, 'note': note, 'author': author, 'created': model.now(), 'duration': round(model.project_duration(project), 2),
                'clips': sum(len(t['clips']) for t in project['tracks']), 'render': render, 'qa': qa}
        vs.append(meta)
        write_json(os.path.join(self._vdir(pid), 'index.json'), vs)
        return meta

    def update_version(self, pid, v, **fields):
        vs = self.versions(pid)
        for m in vs:
            if m['v'] == v:
                m.update(fields)
        write_json(os.path.join(self._vdir(pid), 'index.json'), vs)

    def load_version(self, pid, v):
        f = os.path.join(self._vdir(pid), 'v%03d.json' % int(v))
        if not os.path.exists(f):
            raise KeyError('Version %s nicht gefunden' % v)
        return model.migrate(read_json(f))


def diff(a, b):
    """verständlicher Vergleich zweier Projektstände (Liste von Sätzen)"""
    out = []
    sa, sb = a['settings'], b['settings']
    for k in ('width', 'height', 'fps', 'duration'):
        if sa.get(k) != sb.get(k):
            out.append('Einstellung %s: %s -> %s' % (k, sa.get(k), sb.get(k)))
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != 'id'}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    ca = {c['id']: (t, c) for t in a['tracks'] for c in t['clips']}
    cb = {c['id']: (t, c) for t in b['tracks'] for c in t['clips']}
    for cid in ca.keys() - cb.keys():
        out.append('Clip entfernt: %s (%s, %.2f s)' % (cid, ca[cid][1].get('media') or ca[cid][1]['kind'], ca[cid][1]['start']))
    for cid in cb.keys() - ca.keys():
        out.append('Clip neu: %s (%s, %.2f s)' % (cid, cb[cid][1].get('media') or cb[cid][1]['kind'], cb[cid][1]['start']))
    for cid in ca.keys() & cb.keys():
        x, y = ca[cid][1], cb[cid][1]
        ch = []
        for k in ('start', 'dur', 'src_in', 'media', 'blend', 'fit'):
            if x.get(k) != y.get(k):
                ch.append('%s %s -> %s' % (k, round(x[k], 3) if isinstance(x.get(k), float) else x.get(k),
                                           round(y[k], 3) if isinstance(y.get(k), float) else y.get(k)))
        for k in ('transform', 'time', 'motion_blur', 'audio', 'text', 'transition_in', 'masks'):
            if json.dumps(x.get(k), sort_keys=True) != json.dumps(y.get(k), sort_keys=True):
                ch.append(k + ' geändert')
        ea = [e['type'] for e in x.get('effects', [])]
        eb = [e['type'] for e in y.get('effects', [])]
        if ea != eb:
            ch.append('Effekte %s -> %s' % (','.join(ea) or '-', ','.join(eb) or '-'))
        elif json.dumps(strip(x.get('effects')), sort_keys=True) != json.dumps(strip(y.get('effects')), sort_keys=True):
            ch.append('Effekt-Werte geändert')
        if ch:
            out.append('Clip %s: %s' % (cid, '; '.join(ch)))
    if json.dumps(strip(a.get('grade')), sort_keys=True) != json.dumps(strip(b.get('grade')), sort_keys=True):
        out.append('Farblook (Grade) geändert: %s -> %s' % (','.join(e['type'] for e in a.get('grade', [])) or '-',
                                                            ','.join(e['type'] for e in b.get('grade', [])) or '-'))
    return out or ['keine Unterschiede']
