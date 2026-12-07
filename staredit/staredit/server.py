"""Web-Oberfläche: kleiner HTTP-Server (nur Python-Standardbibliothek) mit JSON-API für Projekte, Werkzeuge, Vorschau,
KI-Agent, Export und Dateien. Start:  python -m staredit serve  ->  http://127.0.0.1:8765"""
import io
import json
import glob
import hashlib
import mimetypes
import queue
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np
import cv2

from . import media as media_mod, transitions as tr_mod, uploads
from .effects import catalog as fx_catalog
from .library import Library
from .presets import KINDS as PRESET_KINDS
from .tools import Session, ToolError, tools_catalog

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')


class App:
    def __init__(self, lib):
        self.lib = lib
        self.sessions = {}
        self.jobs = {}
        self.lock = threading.RLock()
        self.renderers = {}
        self.prep_q = queue.Queue()                     # Verarbeitung nach dem Import: nacheinander, nie alles auf einmal
        self.prep_jobs = {}                             # (pid, mid) -> Job-ID
        for _ in range(2):
            threading.Thread(target=self._prep_worker, daemon=True).start()

    # ------------------------------------------------------------ Verarbeitung nach dem Import
    def prepare(self, pid, mid):
        """Vorschau-Kopie (große Videos) und Vorlagen-Analyse (Vorlagen) im Hintergrund; gibt Job-ID oder None"""
        s = self.session(pid)
        m = s.p['media'].get(mid) or {}
        from .media import needs_proxy
        todo = []
        if needs_proxy(m) and not (m.get('proxy') and os.path.exists(m['proxy'].get('path', ''))):
            todo.append('proxy')
        if m.get('role') == 'reference' and m.get('kind') == 'video':
            todo.append('reference')
        if not todo:
            return None
        key = (pid, mid)
        old = self.jobs.get(self.prep_jobs.get(key) or '')
        if old and old['status'] in ('wartet', 'läuft'):
            return old['id']
        jid = uuid.uuid4().hex[:10]
        job = {'id': jid, 'kind': 'prepare', 'status': 'wartet', 'log': [], 'progress': 0.0, 'result': None, 'error': None,
               'cancel': threading.Event(), 'started': time.time(), 'media': mid, 'name': m.get('name'), 'steps': todo, 'pid': pid}
        self.jobs[jid] = job
        self.prep_jobs[key] = jid
        self.prep_q.put(job)
        return jid

    def _prep_worker(self):
        while True:
            job = self.prep_q.get()
            try:
                self._prepare_run(job)
                job['status'] = 'fertig'
            except Exception as e:
                job['status'] = 'abgebrochen' if job['cancel'].is_set() else 'fehler'
                job['error'] = '%s: %s' % (type(e).__name__, e)
                job['log'].append(traceback.format_exc()[-800:])
            finally:
                job['progress'] = 1.0 if job['status'] == 'fertig' else job['progress']

    def _prepare_run(self, job):
        if job['cancel'].is_set():
            raise RuntimeError('abgebrochen')
        job['status'] = 'läuft'
        s = self.session(job['pid'])
        m = dict(s.p['media'].get(job['media']) or {})
        if not m:
            raise KeyError('Medium entfernt')
        steps, res = job['steps'], {}
        for i, st in enumerate(steps):
            def prog(f, i=i):
                job['progress'] = (i + max(0.0, min(1.0, f))) / len(steps)
            if st == 'proxy':
                job['log'].append('Vorschau-Kopie (720p) wird erstellt')
                from .media import make_proxy
                os.makedirs(os.path.join(s.dir, 'cache'), exist_ok=True)
                px = make_proxy(m, os.path.join(s.dir, 'cache', 'proxy_%s.mp4' % job['media']), progress=prog, cancel=job['cancel'])
                with s.lock:
                    if job['media'] in s.p['media']:
                        s.p['media'][job['media']]['proxy'] = px
                        s.dirty = True
                        s.lib.autosave(s.p)
                res['proxy'] = True
            elif st == 'reference':
                job['log'].append('Vorlage wird analysiert (Schnitte, Bewegung, Effekte)')
                from .analysis import cached
                from .analysis.reference import analyze_reference
                prof = cached('reference', m['path'], analyze_reference, os.path.join(s.lib.root, '.analysis'),
                              progress=lambda d, t=None: prog(d if t is None else d / max(t, 1)))
                res['reference'] = {'cuts': len(prof.get('cuts') or []), 'duration': prof.get('duration')}
        job['result'] = res

    def session(self, pid):
        with self.lock:
            s = self.sessions.get(pid)
            if s is None:
                s = Session.open(self.lib, pid)
                self.sessions[pid] = s
            return s

    def job(self, kind, fn):
        jid = uuid.uuid4().hex[:10]
        job = {'id': jid, 'kind': kind, 'status': 'läuft', 'log': [], 'progress': 0.0, 'result': None, 'error': None,
               'cancel': threading.Event(), 'started': time.time()}
        self.jobs[jid] = job

        def run():
            try:
                job['result'] = fn(job)
                job['status'] = 'fertig'
            except Exception as e:                                   # Fehler sichtbar machen statt verschlucken
                job['status'] = 'abgebrochen' if job['cancel'].is_set() else 'fehler'
                job['error'] = '%s: %s' % (type(e).__name__, e)
                job['log'].append(traceback.format_exc()[-800:])
        threading.Thread(target=run, daemon=True).start()
        return jid

    def preview_frame(self, pid, t, width, ref=False):
        """Vorschaubild; ref=True: dasselbe Bild der Vorlage (versteckte Spur „Vorlage (Original)“) zum Vergleichen"""
        from .compositor import Renderer
        s = self.session(pid)
        key = (pid, width)
        rev = s.snapshot_json()                         # Stand unter der Sperre (KI-Jobs ändern parallel)
        pj = json.loads(rev)
        with self.lock:
            ent = self.renderers.get(key)
            if ent is None or ent[0] != rev:
                if ent:
                    ent[1].close()
                scale = width / float(pj['settings']['width'])
                ent = (rev, Renderer(pj, scale=scale, preview=True, project_dir=s.dir))
                self.renderers[key] = ent
            only = None
            if ref:
                only = next((tr['id'] for tr in pj['tracks'] if tr.get('ref_part') == 'source'), None)
                if only is None:
                    raise ValueError('Dieses Projekt hat keine Vorlage zum Vergleichen')
            img = ent[1].frame_u8(float(t), only=only)
        ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        server_version = 'StarEdit/0.1'

        def log_message(self, fmt, *args):
            pass

        # ------------------------------------------------------------ Antworten
        def send_json(self, obj, code=200, lock=None):
            if lock is not None:                    # Projekt nicht halb geändert ausliefern (KI-Jobs laufen parallel)
                with lock:
                    data = json.dumps(obj, ensure_ascii=False, default=str).encode('utf-8')
            else:
                data = json.dumps(obj, ensure_ascii=False, default=str).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def send_bytes(self, data, ctype, code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def send_file(self, path):
            if not os.path.isfile(path):
                return self.send_json({'error': 'Datei fehlt'}, 404)
            size = os.path.getsize(path)
            ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
            rng = self.headers.get('Range')
            start, end = 0, size - 1
            if rng:
                m = re.match(r'bytes=(\d*)-(\d*)', rng)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                self.send_response(206)
                self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
            else:
                self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            self.end_headers()
            with open(path, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def body(self):
            n = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(n) if n else b''
            try:
                b = json.loads(raw.decode('utf-8')) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError('Anfrage ist kein gültiges JSON')
            if not isinstance(b, dict):
                raise ValueError('Anfrage muss ein JSON-Objekt sein')
            return b

        def fail(self, e, code=400):
            self.send_json({'error': str(e)}, code)

        # ------------------------------------------------------------ GET
        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            path = u.path
            try:
                m = re.match(r'^/api/p/(\w+)/upload/([0-9a-f]{16})$', path)
                if m:
                    return self.send_json(uploads.status(app.lib.path(m.group(1)), m.group(2)))
                if path in ('/', '/index.html'):
                    return self.send_file(os.path.join(WEB, 'index.html'))
                if path.startswith('/static/'):
                    f = os.path.normpath(os.path.join(WEB, path[len('/static/'):]))
                    if not f.startswith(WEB):
                        return self.fail('verboten', 403)
                    return self.send_file(f)
                if path == '/api/projects':
                    return self.send_json({'projects': app.lib.list_projects(), 'trash': app.lib.trash()})
                if path == '/api/catalog':
                    from .transfer_presets import list_presets
                    from .combo import recipes as combo_recipes
                    return self.send_json({'effects': fx_catalog(), 'transitions': tr_mod.catalog(), 'tools': tools_catalog(),
                                           'transition_presets': list_presets(app.lib.root),
                                           'combos': combo_recipes(),
                                           'preset_kinds': list(PRESET_KINDS)})
                m = re.match(r'^/api/p/(\w+)(/.*)?$', path)
                if m:
                    pid, rest = m.group(1), m.group(2) or ''
                    s = app.session(pid)
                    if rest == '':
                        return self.send_json({'project': s.p, 'versions': app.lib.versions(pid), 'history': s.hist.labels(),
                                               'recovered': s.recovered}, lock=s.lock)
                    if rest == '/frame':
                        try:
                            t, w = float(q.get('t', 0)), int(float(q.get('w', 360)))
                        except ValueError:
                            raise ValueError('t (Sekunden) und w (Breite) müssen Zahlen sein')
                        if not np.isfinite(t):
                            raise ValueError('t ungültig')
                        w = max(32, min(w, 2160))                 # Vorschau: nie riesig (Speicher)
                        return self.send_bytes(app.preview_frame(pid, max(0.0, t), w, ref=q.get('ref') == '1'), 'image/jpeg')
                    mm = re.match(r'^/thumb/(\w+)$', rest)
                    if mm:
                        med = s.p['media'][mm.group(1)]
                        return self.send_bytes(media_mod.thumbnail(med['path'], float(q.get('t', 0.5)), int(q.get('s', 200)), med), 'image/jpeg')
                    mm = re.match(r'^/waveform/(\w+)$', rest)
                    if mm:
                        med = s.p['media'][mm.group(1)]
                        return self.send_json(media_mod.waveform(med['path'], int(q.get('n', 400))))
                    if rest == '/file':
                        f = os.path.normpath(os.path.join(s.dir, q.get('path', '')))
                        if not f.startswith(s.dir):
                            return self.fail('verboten', 403)
                        return self.send_file(f)
                    if rest == '/presets':
                        return self.send_json({k: s.presets.list(k) for k in PRESET_KINDS})
                    if rest == '/version':
                        if not str(q.get('v', '')).isdigit():
                            raise ValueError('Versionsnummer fehlt (?v=1)')
                        return self.send_json({'project': app.lib.load_version(pid, int(q['v']))})
                m = re.match(r'^/api/p/(\w+)/prepare$', path)          # laufende Verarbeitung nach dem Import
                if m:
                    return self.send_json({'jobs': [{k: v for k, v in j.items() if k != 'cancel'} for j in list(app.jobs.values())
                                                     if j.get('kind') == 'prepare' and j.get('pid') == m.group(1)]})
                m = re.match(r'^/api/jobs/(\w+)$', path)
                if m:
                    j = app.jobs.get(m.group(1))
                    if not j:
                        return self.fail('Auftrag unbekannt', 404)
                    return self.send_json({k: v for k, v in j.items() if k != 'cancel'})
                return self.fail('nicht gefunden', 404)
            except (ToolError, KeyError, ValueError) as e:
                return self.fail(e)
            except Exception as e:
                return self.fail('%s: %s' % (type(e).__name__, e), 500)

        # ------------------------------------------------------------ POST
        def do_POST(self):
            u = urlparse(self.path)
            path = u.path
            try:
                if path == '/api/projects':
                    b = self.body()
                    s = Session.new(app.lib, b.get('name') or 'Neues Projekt', int(b.get('width', 1080)), int(b.get('height', 1920)),
                                    float(b.get('fps', 30)))
                    s.save()
                    app.sessions[s.p['id']] = s
                    return self.send_json({'project': s.p['id']})
                m = re.match(r'^/api/projects/(\w+)/(rename|duplicate|delete)$', path)
                if m:
                    pid, act = m.groups()
                    b = self.body()
                    if act == 'rename':
                        app.lib.rename(pid, b['name'])
                        app.sessions.pop(pid, None)
                    elif act == 'duplicate':
                        return self.send_json({'project': app.lib.duplicate(pid, b.get('name'))})
                    else:
                        app.sessions.pop(pid, None)
                        app.lib.delete(pid)
                    return self.send_json({'ok': True})
                if path == '/api/trash/restore':
                    return self.send_json({'project': app.lib.restore(self.body()['entry'])})
                m = re.match(r'^/api/jobs/(\w+)/cancel$', path)
                if m:
                    j = app.jobs.get(m.group(1))
                    if j:
                        j['cancel'].set()
                    return self.send_json({'ok': bool(j)})
                m = re.match(r'^/api/p/(\w+)/(.+)$', path)
                if not m:
                    return self.fail('nicht gefunden', 404)
                pid, act = m.groups()
                s = app.session(pid)
                if act == 'tool':
                    b = self.body()
                    args = b.get('args') or {}
                    if not isinstance(b.get('name'), str) or not isinstance(args, dict):
                        raise ValueError('erwartet {"name": Werkzeug, "args": {...}}')
                    with app.lock:
                        res = s.call(b['name'], **args)
                    return self.send_json({'result': res, 'project': s.p, 'history': s.hist.labels()}, lock=s.lock)
                if act == 'save':
                    s.save()
                    return self.send_json({'ok': True})
                if act == 'qr':                                  # QR-Bilder (data:-URLs) einlesen -> Preset
                    import base64 as b64mod
                    import uuid as uuidmod
                    b = self.body()
                    imgs = b.get('images') or []
                    if not isinstance(imgs, list) or not imgs or len(imgs) > 20:
                        raise ValueError('images: 1-20 Bilder als data:-URL')
                    qdir = os.path.join(s.dir, 'qr')
                    os.makedirs(qdir, exist_ok=True)
                    names = []
                    for im in imgs:
                        raw = b64mod.b64decode(str(im).split(',', 1)[-1], validate=False)
                        if len(raw) > 15 * 1024 * 1024:
                            raise ValueError('Bild zu groß')
                        fn = os.path.join('qr', 'in_%s.img' % uuidmod.uuid4().hex[:10])
                        with open(os.path.join(s.dir, fn), 'wb') as f:
                            f.write(raw)
                        names.append(fn)
                    with app.lock:
                        res = s.call('import_qr', images=names, target=b.get('target') or None)
                    return self.send_json({'result': res, 'project': s.p}, lock=s.lock)
                if act == 'import':
                    return self.upload(s)
                if act == 'upload/start':
                    b = self.body()
                    fp, role, person = b.get('fp') or None, b.get('role') or None, b.get('person') or None
                    if fp:                                   # schon vorhanden? dann gar nicht hochladen
                        known = next((k for k, v in s.p['media'].items() if v.get('fp') == fp), None)
                        path = s.p['media'][known]['path'] if known else app.lib.find_media(fp)
                        if path:
                            res = s.call('import_media', path=path, person=person, name=b.get('name'), role=role, fp=fp)
                            res['skipped_upload'] = True
                            res['prepare'] = app.prepare(s.p['id'], res['media'])
                            return self.send_json({'exists': True, 'imported': [res], 'project': s.p}, lock=s.lock)
                    return self.send_json(uploads.start(s.dir, b.get('name'), b.get('size'), fp=fp, person=person, role=role))
                if act == 'uploads':                         # unfertige Uploads (zum Fortsetzen)
                    return self.send_json({'pending': uploads.pending(s.dir)})
                m2 = re.match(r'^upload/([0-9a-f]{16})/finish$', act)
                if m2:
                    dst, info = uploads.finish(s.dir, m2.group(1))
                    res = self._import_file(s, dst, info)
                    return self.send_json({'imported': [res], 'project': s.p}, lock=s.lock)
                if act == 'import_url':                      # Link (Dropbox, Google Drive, OneDrive, direkte Datei)
                    b = self.body()
                    urls = b.get('urls') or ([b['url']] if b.get('url') else [])
                    if not urls or not all(isinstance(x, str) for x in urls):
                        raise ValueError('url fehlt')
                    for x in urls:
                        uploads.direct_url(x)                # gesperrte/ungültige Links sofort melden
                    meta = {'person': b.get('person') or None, 'role': b.get('role') or None}

                    def run(job):
                        out = []
                        for i, x in enumerate(urls):
                            job['log'].append('Lade %d/%d' % (i + 1, len(urls)))

                            def prog(got, total, i=i):
                                job['progress'] = (i + (got / total if total else 0)) / len(urls)
                                job['bytes'] = got
                            dst, info = uploads.download(s.dir, x, progress=prog, cancel=job['cancel'], **meta)
                            out.append(self._import_file(s, dst, info))
                        return {'imported': out}
                    return self.send_json({'job': app.job('import_url', run)})
                if act == 'import_dir':                      # Ordner/Datei auf dem Rechner, auf dem StarEdit läuft: ohne Kopie
                    b = self.body()
                    files = []
                    for x in (b.get('paths') or [b.get('path')]):
                        files += uploads.scan_dir(x or '', recursive=b.get('recursive', True))
                    if not files:
                        raise ValueError('keine Mediendateien gefunden')

                    def run(job):
                        out, errs = [], []
                        for i, f in enumerate(files):
                            job['progress'] = i / len(files)
                            try:
                                out.append(self._import_file(s, f, {'name': os.path.basename(f), 'person': b.get('person') or None,
                                                                    'role': b.get('role') or None}, own=False))
                            except ToolError as e:
                                errs.append('%s: %s' % (os.path.basename(f), e))
                        return {'imported': out, 'errors': errs}
                    return self.send_json({'job': app.job('import_dir', run)})
                if act == 'prepare':                         # Verarbeitung (neu) anstoßen
                    b = self.body()
                    return self.send_json({'jobs': {mid: app.prepare(s.p['id'], mid) for mid in (b.get('media') or list(s.p['media']))}})
                if act in ('ai/create', 'ai/instruct'):
                    b = self.body()
                    from .ai.agent import EditAgent

                    def run(job):
                        ag = EditAgent(s, log=lambda msg: job['log'].append(msg))
                        if act == 'ai/create':
                            ref, song = b.get('reference') or None, b.get('song') or None
                            dur = float(b['duration']) if b.get('duration') else None
                            kw = {}
                            if ref and b.get('rebuild'):                   # Vorlage 1:1 nachbauen (wie „make“ im Terminal)
                                from .media import ref_size, ref_fps, extract_audio
                                info = s.p['media'][ref]
                                kw = dict(transfer=True, size=ref_size(info), fps=ref_fps(info), ref_cuts=not song)
                                if not song:                               # Tonspur der Vorlage als Song: Schnitte passen genau
                                    if not info.get('has_audio'):
                                        raise ValueError('Die Vorlage hat keinen Ton: bitte einen Song wählen')
                                    job['log'].append('Ton der Vorlage wird als Song genommen')
                                    wav = extract_audio(info['path'], os.path.join(s.dir, 'vorlage_ton_%s.wav' % ref), dur)
                                    with app.lock:
                                        song = next((k for k, m in s.p['media'].items() if m.get('path') == wav), None)
                                        if song:                           # neu herausgezogen (evtl. andere Länge)
                                            s.call('refresh_media', media=song)
                                        else:
                                            song = s.call('import_media', path=wav, name='Ton der Vorlage')['media']
                                    dur = dur or info.get('duration')
                            r = ag.create(b.get('prompt', ''), song=song, reference=ref, duration=dur, check=b.get('check', True), **kw)
                        else:
                            r = ag.instruct(b.get('text', ''), check=b.get('check', True))
                        s.save()
                        return r
                    return self.send_json({'job': app.job(act, run)})
                if act == 'calibrate':                                # Abgleich mit der Vorlage (läuft im Hintergrund)
                    b = self.body()
                    try:
                        rounds = max(1, min(3, int(b.get('rounds', 1))))
                    except (TypeError, ValueError):
                        raise ValueError('rounds muss 1, 2 oder 3 sein')

                    def run(job):
                        r = s.call('calibrate', rounds=rounds)
                        s.save()
                        return r
                    return self.send_json({'job': app.job('calibrate', run)})
                if act == 'preview':                                  # schnelles kleines Vorschau-Video zum flüssigen Abspielen
                    from .render import export, export_settings
                    pj = json.loads(s.snapshot_json())
                    short = min(pj['settings']['width'], pj['settings']['height'])
                    es = export_settings(pj, resolution=min(1.0, 360.0 / short), preset='veryfast', crf=27, workers=4, preview=True,
                                         audio_bitrate='128k')
                    rev = hashlib.md5(s.snapshot_json().encode()).hexdigest()[:10]

                    def run(job):
                        out = os.path.join(s.dir, 'renders', '_vorschau_%s.mp4' % rev)
                        if not os.path.exists(out):
                            for f in glob.glob(os.path.join(s.dir, 'renders', '_vorschau_*.mp4')):
                                os.remove(f)

                            def prog(d, t, eta):
                                job['progress'] = d / max(t, 1)
                                job['eta'] = eta
                            export(pj, out, es, progress=prog, cancel=job['cancel'], project_dir=s.dir)
                        return {'file': 'renders/' + os.path.basename(out), 'rev': rev}
                    return self.send_json({'job': app.job('preview', run)})
                if act == 'export':
                    b = self.body()
                    from .render import export, export_settings
                    if b.get('fps'):
                        try:
                            b['fps'] = float(b['fps'])
                        except (TypeError, ValueError):
                            raise ValueError('Bildrate muss eine Zahl sein')
                        if not 1 <= b['fps'] <= 240:
                            raise ValueError('Bildrate muss zwischen 1 und 240 liegen')

                    pj = json.loads(s.snapshot_json())            # Stand beim Klick: Weiterarbeiten ändert den Export nicht
                    es = export_settings(pj, resolution=b.get('resolution') or None, fps=b.get('fps') or None,
                                         codec=b.get('codec', 'h264'), container=b.get('container', 'mp4'), bitrate=b.get('bitrate') or None,
                                         workers=4)                     # falsche Einstellungen: sofort Meldung statt Auftragsfehler

                    def run(job):
                        name = '%s_%s.%s' % (re.sub(r'\W+', '_', pj['name'])[:40], time.strftime('%H%M%S'), es['container'])
                        out = os.path.join(s.dir, 'renders', name)

                        def prog(d, t, eta):
                            job['progress'] = d / max(t, 1)
                            job['eta'] = eta
                        rep = export(pj, out, es, progress=prog, cancel=job['cancel'], project_dir=s.dir)
                        rep['file'] = 'renders/' + name
                        return rep
                    return self.send_json({'job': app.job('export', run)})
                return self.fail('nicht gefunden', 404)
            except (ToolError, KeyError, ValueError, FileExistsError, PermissionError, uploads.UploadError) as e:
                return self.fail(e)
            except Exception as e:
                return self.fail('%s: %s' % (type(e).__name__, e), 500)

        def do_PUT(self):
            """ein Stück eines großen Uploads (Rohdaten, ?offset=N), direkt auf die Platte"""
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            m = re.match(r'^/api/p/(\w+)/upload/([0-9a-f]{16})$', u.path)
            try:
                if not m:
                    return self.fail('nicht gefunden', 404)
                n = int(self.headers.get('Content-Length') or 0)
                off = str(q.get('offset', 0))
                if not off.isdigit():
                    return self.fail('offset muss eine Zahl sein')
                st = uploads.write_chunk(app.lib.path(m.group(1)), m.group(2), int(off), self.rfile, n)
                if st.get('conflict'):
                    left = n                                        # Rest des Körpers verwerfen, damit die Verbindung sauber bleibt
                    while left > 0:
                        buf = self.rfile.read(min(1 << 20, left))
                        if not buf:
                            break
                        left -= len(buf)
                    return self.send_json(st, 409)
                return self.send_json(st)
            except uploads.UploadError as e:
                return self.fail(e)
            except Exception as e:
                return self.fail('%s: %s' % (type(e).__name__, e), 500)

        def _import_file(self, s, path, info, own=True):
            """Datei ins Projekt aufnehmen; gleicher Inhalt schon da: neue Datei wieder löschen (own=True). Danach
            Vorschau-Kopie/Vorlagen-Analyse im Hintergrund."""
            with app.lock:
                res = s.call('import_media', path=path, person=info.get('person'), name=info.get('name'), role=info.get('role'),
                             fp=info.get('fp'))
            if res.get('duplicate') and own and os.path.abspath(res['path']) != os.path.abspath(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            res['prepare'] = app.prepare(s.p['id'], res['media'])
            return res

        def upload(self, s):
            """klassischer Formular-Upload (multipart), gestreamt: Dateien gehen in 1-MB-Portionen direkt auf die Platte"""
            ctype = self.headers.get('Content-Type', '')
            m = re.search(r'boundary="?([^";]+)"?', ctype)
            if not ctype.startswith('multipart/form-data') or not m:
                return self.fail('Upload erwartet multipart/form-data')
            n = int(self.headers.get('Content-Length') or 0)
            free = shutil.disk_usage(s.dir).free
            if n > free - (256 << 20):
                return self.fail('Zu wenig Speicherplatz: %.0f MB frei' % (free / 1e6))
            fields, files = {}, []
            for name, filename, dst, value in _multipart_stream(self.rfile, n, m.group(1).encode('latin-1'),
                                                                lambda fn: uploads.media_name(s.dir, fn)):
                if filename:
                    files.append((filename, dst))
                else:
                    fields[name] = value
            res = []
            for filename, dst in files:
                res.append(self._import_file(s, dst, {'name': os.path.basename(filename), 'person': fields.get('person') or None,
                                                       'role': fields.get('role') or None}))
            return self.send_json({'imported': res, 'project': s.p}, lock=s.lock)
    return H


def _multipart_stream(rfile, length, boundary, dest_for):
    """multipart/form-data lesen, ohne den Körper im Speicher zu halten. Liefert (feld, dateiname, pfad, wert):
    Dateien werden nach dest_for(dateiname) geschrieben, Textfelder (max. 64 KB) als wert zurückgegeben."""
    delim = b'\r\n--' + boundary
    buf, left = b'\r\n', length
    BLK = 1 << 20

    def fill():
        nonlocal buf, left
        if left <= 0:
            return False
        data = rfile.read(min(BLK, left))
        if not data:
            left = 0
            return False
        left -= len(data)
        buf += data
        return True
    while delim not in buf and fill():                       # Anfang
        pass
    i = buf.find(delim)
    if i < 0:
        raise ValueError('Formular-Upload unvollständig')
    buf = buf[i + len(delim):]
    while True:
        while len(buf) < 2 and fill():
            pass
        if buf.startswith(b'--'):
            return
        while b'\r\n\r\n' not in buf:
            if not fill():
                raise ValueError('Formular-Upload unvollständig')
            if len(buf) > 65536:
                raise ValueError('Formular-Kopf zu groß')
        head, buf = buf.split(b'\r\n\r\n', 1)
        hd = head.decode('utf-8', 'replace')
        name = (re.search(r'name="([^"]*)"', hd) or [None, ''])[1]
        fm = re.search(r'filename="([^"]*)"', hd)
        filename = fm.group(1) if fm else None
        out = open(dest_for(filename), 'wb') if filename else None
        val = bytearray()
        try:
            while True:
                j = buf.find(delim)
                if j >= 0:
                    part, buf = buf[:j], buf[j + len(delim):]
                else:
                    keep = len(delim) + 2
                    part, buf = buf[:-keep] if len(buf) > keep else b'', buf[-keep:] if len(buf) > keep else buf
                if out:
                    out.write(part)
                elif len(val) < 65536:
                    val += part
                if j >= 0:
                    break
                if not fill():
                    raise ValueError('Formular-Upload unvollständig')
        except Exception:
            if out:
                out.close()
                os.remove(out.name)
            raise
        if out:
            out.close()
            yield name, filename, out.name, None
        else:
            yield name, None, None, bytes(val).decode('utf-8', 'replace')
        if buf.startswith(b'\r\n'):
            buf = buf[2:]


def serve(lib=None, host='127.0.0.1', port=8765):
    app = App(lib or Library())
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    print('StarEdit läuft: http://%s:%d  (Bibliothek: %s)' % (host, port, app.lib.root))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
