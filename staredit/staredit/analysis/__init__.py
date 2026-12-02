"""Analyse von Musik, Clips und Vorlagen. Ergebnisse werden als JSON zwischengespeichert (je Datei-Fingerabdruck)."""
import json
import os

from ..media import fingerprint

CACHE_VERSION = 12


def cached(kind, path, fn, cache_dir=None, **kw):
    """Analyse mit Cache: kind = music | clip | reference"""
    if not cache_dir:
        return fn(path, **kw)
    os.makedirs(cache_dir, exist_ok=True)
    key = '%s_%s_v%d_%s.json' % (kind, fingerprint(path), CACHE_VERSION,
                                 '_'.join('%s%s' % (k, v) for k, v in sorted(kw.items()) if v is not None)[:60])
    f = os.path.join(cache_dir, key.replace('/', '_'))
    if os.path.exists(f):
        with open(f, encoding='utf-8') as fh:
            return json.load(fh)
    res = fn(path, **kw)
    tmp = f + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(res, fh)
    os.replace(tmp, f)
    return res
