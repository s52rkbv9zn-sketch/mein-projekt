"""Große Dateien hochladen: in Stücken, fortsetzbar, direkt auf die Platte (wenig Speicher, keine feste Größengrenze
außer dem freien Speicherplatz). Ablauf: start -> write_chunk (beliebig oft, auch nach Abbruch weiter) -> finish."""
import json
import os
import re
import shutil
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


def start(project_dir, name, size, **meta):
    size = int(size)
    if size <= 0:
        raise UploadError('Dateigröße fehlt')
    free = shutil.disk_usage(_dir(project_dir)).free
    if size > free - (256 << 20):
        raise UploadError('Zu wenig Speicherplatz: %.0f MB frei, Datei %.0f MB' % (free / 1e6, size / 1e6))
    uid = uuid.uuid4().hex[:16]
    info = dict(meta, id=uid, name=os.path.basename(name or 'upload'), size=size)
    with open(_meta_path(project_dir, uid), 'w', encoding='utf-8') as f:
        json.dump(info, f)
    open(os.path.join(_dir(project_dir), uid + '.part'), 'wb').close()
    return status(project_dir, uid)


def status(project_dir, uid):
    info = _load(project_dir, uid)
    part = os.path.join(_dir(project_dir), uid + '.part')
    got = os.path.getsize(part) if os.path.exists(part) else 0
    return {'upload': uid, 'name': info['name'], 'size': info['size'], 'received': got, 'chunk': CHUNK, 'done': got >= info['size']}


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
    dst = os.path.join(project_dir, 'media', '%s_%s' % (uid[:6], re.sub(r'[^\w.\-]+', '_', info['name'])))
    os.replace(os.path.join(_dir(project_dir), uid + '.part'), dst)
    os.remove(_meta_path(project_dir, uid))
    return dst, info
