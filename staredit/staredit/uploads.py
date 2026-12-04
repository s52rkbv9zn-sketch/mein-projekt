"""Große Dateien hochladen: in Stücken, fortsetzbar, direkt auf die Platte (wenig Speicher, keine feste Größengrenze
außer dem freien Speicherplatz). Ablauf: start -> write_chunk (beliebig oft, auch nach Abbruch weiter) -> finish.

Doppelte Dateien: content_id() ist ein schneller Inhalts-Fingerabdruck (Größe + je 1 MB von Anfang, Mitte und Ende),
den auch der Browser vor dem Hochladen berechnet. Ist die Datei schon da, wird gar nicht erst hochgeladen.
Außerdem: Import über einen Link (Streaming, fortsetzbar) und aus einem Ordner (ohne Kopie)."""
import hashlib
import json
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import uuid

CHUNK = 8 << 20                     # empfohlene Stückgröße (8 MB)
READ = 1 << 20                      # vom Netz in 1-MB-Portionen auf die Platte


class UploadError(Exception):
    pass


def _dir(project_dir):
    d = os.path.join(project_dir, 'uploads')
    os.makedirs(d, exist_ok=True)
    return d


def _meta_path(project_dir, uid):
    if not re.fullmatch(r'[0-9a-f]{16}', uid or ''):
        raise UploadError('Upload-Kennung ungültig')
    return os.path.join(_dir(project_dir), uid + '.json')


def _load(project_dir, uid):
    p = _meta_path(project_dir, uid)
    if not os.path.exists(p):
        raise UploadError('Upload %s unbekannt' % uid)
    with open(p, encoding='utf-8') as f:
        return json.load(f)


SLICE = 1 << 20
MEDIA_EXT = {'.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi', '.mts', '.m2ts', '.ts', '.3gp', '.mpg', '.mpeg', '.wmv', '.flv',
             '.gif', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.heic', '.heif',
             '.mp3', '.m4a', '.aac', '.wav', '.flac', '.ogg', '.opus', '.aif', '.aiff', '.caf'}


def slices(size):
    """Bereiche (Anfang, Ende) für content_id; gleich im Browser (app.js: contentId)"""
    if size <= 3 * SLICE:
        return [(0, size)]
    mid = size // 2 - SLICE // 2
    return [(0, SLICE), (mid, mid + SLICE), (size - SLICE, size)]


def content_id(path):
    size = os.path.getsize(path)
    h = hashlib.sha256(('%d:' % size).encode())
    with open(path, 'rb') as f:
        for a, b in slices(size):
            f.seek(a)
            h.update(f.read(b - a))
    return h.hexdigest()[:32]


def _valid_fp(fp):
    return isinstance(fp, str) and re.fullmatch(r'[0-9a-f]{32}', fp) is not None


def pending(project_dir):
    """alle unfertigen Uploads (zum Fortsetzen, auch von einem anderen Gerät)"""
    out = []
    for f in sorted(os.listdir(_dir(project_dir))):
        if f.endswith('.json'):
            try:
                out.append(status(project_dir, f[:-5]))
            except (UploadError, ValueError, OSError):
                pass
    return out


def cleanup(project_dir, max_age_days=7):
    """liegengebliebene Teil-Uploads löschen (älter als max_age_days)"""
    d, n = _dir(project_dir), 0
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if time.time() - os.path.getmtime(p) > max_age_days * 86400:
            os.remove(p)
            n += 1
    return n


def start(project_dir, name, size, fp=None, **meta):
    size = int(size)
    if size <= 0:
        raise UploadError('Dateigröße fehlt')
    if fp is not None and not _valid_fp(fp):
        fp = None
    if fp:                                          # gleicher Inhalt wird schon hochgeladen: dort weitermachen
        for st in pending(project_dir):
            info = _load(project_dir, st['upload'])
            if info.get('fp') == fp and info['size'] == size:
                return st
    free = shutil.disk_usage(_dir(project_dir)).free
    if size > free - (256 << 20):
        raise UploadError('Zu wenig Speicherplatz: %.0f MB frei, Datei %.0f MB' % (free / 1e6, size / 1e6))
    uid = uuid.uuid4().hex[:16]
    info = dict(meta, id=uid, name=os.path.basename(name or 'upload'), size=size, fp=fp, started=time.time())
    with open(_meta_path(project_dir, uid), 'w', encoding='utf-8') as f:
        json.dump(info, f)
    open(os.path.join(_dir(project_dir), uid + '.part'), 'wb').close()
    return status(project_dir, uid)


def status(project_dir, uid):
    info = _load(project_dir, uid)
    part = os.path.join(_dir(project_dir), uid + '.part')
    got = os.path.getsize(part) if os.path.exists(part) else 0
    return {'upload': uid, 'name': info['name'], 'size': info['size'], 'received': got, 'chunk': CHUNK, 'done': got >= info['size'],
            'role': info.get('role'), 'person': info.get('person')}


def write_chunk(project_dir, uid, offset, stream, length):
    """Stück an Position offset schreiben. Passt offset nicht zum bisher Empfangenen, wird nichts geschrieben und der
    aktuelle Stand zurückgegeben (der Client macht dort weiter)."""
    st = status(project_dir, uid)
    offset, length = int(offset), int(length)
    if offset != st['received']:
        st['conflict'] = True
        return st
    if offset + length > st['size']:
        raise UploadError('Stück geht über das Dateiende hinaus')
    part = os.path.join(_dir(project_dir), uid + '.part')
    left = length
    with open(part, 'r+b') as f:
        f.seek(offset)
        while left > 0:
            buf = stream.read(min(READ, left))
            if not buf:
                break                                   # Verbindung abgerissen: Teil bleibt, Client setzt fort
            f.write(buf)
            left -= len(buf)
        f.truncate(offset + (length - left))
    return status(project_dir, uid)


def finish(project_dir, uid):
    """fertige Datei nach media/ verschieben; gibt (Pfad, Metadaten) zurück"""
    st = status(project_dir, uid)
    if st['received'] != st['size']:
        raise UploadError('Upload unvollständig: %d von %d Bytes' % (st['received'], st['size']))
    info = _load(project_dir, uid)
    os.makedirs(os.path.join(project_dir, 'media'), exist_ok=True)
    dst = media_name(project_dir, info['name'], uid)
    os.replace(os.path.join(_dir(project_dir), uid + '.part'), dst)
    os.remove(_meta_path(project_dir, uid))
    fp = content_id(dst)
    if info.get('fp') and info['fp'] != fp:          # Browser-Fingerabdruck passt nicht: Datei beschädigt angekommen
        os.remove(dst)
        raise UploadError('Datei kam beschädigt an (Prüfsumme falsch) – bitte noch einmal hochladen')
    info['fp'] = fp
    return dst, info


def media_name(project_dir, name, uid=None):
    os.makedirs(os.path.join(project_dir, 'media'), exist_ok=True)
    base = re.sub(r'[^\w.\-]+', '_', os.path.basename(name or 'datei'))[-120:] or 'datei'
    return os.path.join(project_dir, 'media', '%s_%s' % ((uid or uuid.uuid4().hex)[:6], base))


# ---------------------------------------------------------------------------------------------- Import über Link
BLOCKED_HOSTS = ('youtube.com', 'youtu.be', 'youtube-nocookie.com', 'googlevideo.com', 'tiktok.com', 'tiktokcdn.com',
                 'tiktokv.com', 'musical.ly')


def direct_url(url):
    """Teilen-Links von Cloud-Speichern in direkte Download-Links umwandeln. YouTube/TikTok werden abgelehnt
    (Regel des Nutzers: Clips von dort nicht selbst laden)."""
    u = urllib.parse.urlparse((url or '').strip())
    if u.scheme not in ('http', 'https') or not u.netloc:
        raise UploadError('Link muss mit http:// oder https:// beginnen')
    host = u.hostname or ''
    if any(host == b or host.endswith('.' + b) for b in BLOCKED_HOSTS):
        raise UploadError('Von YouTube/TikTok wird nichts geladen. Bitte die Datei selbst speichern und hochladen.')
    if host.endswith('dropbox.com'):
        q = dict(urllib.parse.parse_qsl(u.query))
        q.pop('dl', None)
        q['dl'] = '1'
        return urllib.parse.urlunparse(u._replace(query=urllib.parse.urlencode(q)))
    if host == 'drive.google.com':
        m = re.search(r'/file/d/([\w-]+)', u.path)
        fid = m.group(1) if m else dict(urllib.parse.parse_qsl(u.query)).get('id')
        if fid:
            return 'https://drive.usercontent.google.com/download?id=%s&export=download&confirm=t' % fid
    if host.endswith('1drv.ms') or host.endswith('onedrive.live.com'):
        if 'download=1' not in u.query:
            return url + ('&' if u.query else '?') + 'download=1'
    if host in ('www.icloud.com', 'icloud.com'):
        raise UploadError('iCloud-Links lassen sich nicht direkt laden. Bitte in der Dateien-App „Kopie senden“ oder '
                          'Google Drive/Dropbox nehmen.')
    return url


def _filename(resp, url):
    cd = resp.headers.get('Content-Disposition') or ''
    m = re.search(r"filename\*=UTF-8''([^;]+)", cd) or re.search(r'filename="?([^";]+)"?', cd)
    if m:
        return urllib.parse.unquote(m.group(1)).strip()
    return os.path.basename(urllib.parse.urlparse(url).path) or 'download'


def download(project_dir, url, progress=None, cancel=None, retries=6, **meta):
    """Datei von einem Link direkt auf die Platte laden (1-MB-Portionen, bei Abbruch mit Range weiter).
    Gibt (Pfad, info) wie finish() zurück."""
    src = direct_url(url)
    uid = hashlib.sha256(src.encode()).hexdigest()[:16]     # gleicher Link = gleicher Teil-Upload: fortsetzbar
    part = os.path.join(_dir(project_dir), uid + '.part')
    info = {'id': uid, 'name': 'download', 'size': 0, 'url': src, **meta}
    if os.path.exists(_meta_path(project_dir, uid)):
        info.update({k: v for k, v in _load(project_dir, uid).items() if k in ('name', 'size')})
    tries = 0
    while True:
        got = os.path.getsize(part) if os.path.exists(part) else 0
        if info['size'] and got >= info['size']:
            break
        req = urllib.request.Request(src, headers={'User-Agent': 'StarEdit/1.0', **({'Range': 'bytes=%d-' % got} if got else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                ctype = r.headers.get('Content-Type', '')
                if ctype.startswith('text/html'):
                    raise UploadError('Der Link zeigt auf eine Webseite, nicht auf eine Datei (Freigabe „jeder mit dem Link“ '
                                      'und direkten Download-Link nehmen)')
                if got and r.status != 206:                  # Server kann nicht fortsetzen: von vorn
                    got = 0
                total = r.headers.get('Content-Range', '').rpartition('/')[2]
                info['size'] = int(total) if total.isdigit() else got + int(r.headers.get('Content-Length') or 0)
                if info['name'] == 'download':
                    info['name'] = _filename(r, src)
                free = shutil.disk_usage(_dir(project_dir)).free
                if info['size'] and info['size'] - got > free - (256 << 20):
                    raise UploadError('Zu wenig Speicherplatz für %.0f MB' % (info['size'] / 1e6))
                with open(_meta_path(project_dir, uid), 'w', encoding='utf-8') as f:
                    json.dump(info, f)
                with open(part, 'r+b' if got else 'wb') as f:
                    f.seek(got)
                    f.truncate()
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise UploadError('abgebrochen (Teil bleibt, gleicher Link setzt fort)')
                        buf = r.read(READ)
                        if not buf:
                            break
                        f.write(buf)
                        got += len(buf)
                        if progress:
                            progress(got, info['size'])
            if not info['size']:
                info['size'] = got
                with open(_meta_path(project_dir, uid), 'w', encoding='utf-8') as f:
                    json.dump(info, f)
            if got >= info['size']:
                break
            raise OSError('Verbindung vorzeitig beendet')
        except UploadError:
            raise
        except urllib.error.HTTPError as e:
            if e.code == 416 and got:                      # schon alles da
                info['size'] = got
                break
            raise UploadError('Link nicht ladbar: HTTP %d %s' % (e.code, e.reason))
        except (OSError, ValueError) as e:
            tries += 1
            if tries > retries:
                raise UploadError('Download abgebrochen (%s). Gleicher Link setzt an dieser Stelle fort.' % e)
            time.sleep(min(20, 0.5 * 2 ** tries))
    with open(_meta_path(project_dir, uid), 'w', encoding='utf-8') as f:
        json.dump(info, f)
    return finish(project_dir, uid)


def scan_dir(path, recursive=True):
    """Mediendateien in einem Ordner (sortiert, versteckte Dateien ausgelassen)"""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise UploadError('Ordner %s nicht gefunden' % path)
    out = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.')) if recursive else []
        out += [os.path.join(root, f) for f in sorted(files) if not f.startswith('.') and os.path.splitext(f)[1].lower() in MEDIA_EXT]
    return out
