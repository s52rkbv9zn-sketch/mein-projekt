#!/usr/bin/env python3
"""Helligkeit Bild für Bild an die Vorlage angleichen (Ebene „Vorlage · Helligkeit“ ganz oben, Effekt Helligkeitskurve).

Je Messbild (Standard 15 je Sekunde) wird das Edit OHNE diese Ebene gerendert und seine Helligkeitsverteilung auf die
der Vorlage gelegt: die Kurve bringt die Helligkeit, unter der 50/75/90/97 % der Bildpunkte liegen, auf den Wert der
Vorlage (schwarzer Hintergrund, helle Lichter). Steilheit begrenzt (kein Ausfransen), Werte über die Zeit leicht
geglättet; Farbe bleibt (Kurve wirkt nur auf die Helligkeit).

    STAREDIT_HOME=… STAREDIT_RVM=… python3 tone_v3.py PROJEKT-ID VORLAGE.mp4 [--fps 15] [--scale 0.25]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'staredit'))
from staredit.library import Library            # noqa: E402
from staredit.tools import Session               # noqa: E402
from staredit.compositor import Renderer         # noqa: E402

NAME = 'Vorlage · Helligkeit'
QS = (50, 75, 90, 97)
MAX_SLOPE = 3.5           # Kurve höchstens so steil (sonst Stufen)
MIN_GAP = 0.012
TOP = 0.93                # Lichter der Vorlage höchstens bis hier


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def ref_frames(path, fps, w, h):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=%g:start_time=0,scale=%d:%d' % (fps, w, h),
                          '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
    p.wait()


def curve(e, r):
    """Punkte [[0,0], (e_q, r_q)…, [1,1]] – x streng steigend, y steigend, Steilheit begrenzt"""
    pts = [[0.0, 0.0]]
    for x, y in zip(e, r):
        x = max(x, pts[-1][0] + MIN_GAP)
        y = min(max(y, pts[-1][1]), TOP, pts[-1][1] + MAX_SLOPE * (x - pts[-1][0]))
        if x > 1.0 - MIN_GAP:
            break
        pts.append([x, y])
    while len(pts) < len(QS) + 1:                              # feste Punktzahl (Keyframes werden Punkt für Punkt gemischt)
        x = pts[-1][0] + (1.0 - pts[-1][0]) / 2
        pts.append([x, pts[-1][1] + (1.0 - pts[-1][1]) / 2])
    pts.append([1.0, 1.0])
    return [[round(a, 4), round(b, 4)] for a, b in pts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pid')
    ap.add_argument('ref')
    ap.add_argument('--fps', type=float, default=15.0)
    ap.add_argument('--scale', type=float, default=0.25)
    a = ap.parse_args()
    s = Session.open(Library(os.environ['STAREDIT_HOME']), a.pid)
    p = s.p
    while any(t.get('name') == NAME for t in p['tracks']):
        s.call('remove_track', track=next(t for t in p['tracks'] if t.get('name') == NAME)['id'])
    dur = float(p['settings'].get('duration') or 0) or max(c['start'] + c['dur'] for t in p['tracks'] for c in t['clips'])
    R = Renderer(p, scale=a.scale, preview=False, project_dir=s.dir)
    first = R.frame_u8(0.0)
    h, w = first.shape[:2]
    E, Rq, ts = [], [], []
    for i, ref in enumerate(ref_frames(a.ref, a.fps, w, h)):
        t = i / a.fps
        if t > dur - 1e-3:
            break
        ed = R.frame_u8(t).astype(np.float32) / 255.0
        E.append(np.percentile(luma(ed), QS))
        Rq.append(np.percentile(luma(ref), QS))
        ts.append(t)
        if i % 15 == 0:
            print('%.1f s' % t, flush=True)
    E, Rq = np.array(E), np.array(Rq)
    # leicht glätten (1-2-1), damit die Kurve nicht pumpt
    k = np.array([1, 2, 1]) / 4.0
    sm = lambda X: np.stack([np.convolve(np.pad(X[:, j], 1, mode='edge'), k, mode='valid') for j in range(X.shape[1])], 1)
    E, Rq = sm(E), sm(Rq)
    keys = [{'t': round(t, 4), 'v': curve(e, r), 'i': 'linear'} for t, e, r in zip(ts, E, Rq)]
    tid = s.call('add_track', kind='adjust', name=NAME)['track']
    cid = s.call('add_clip', track=tid, kind='adjust', start=0.0, dur=dur)['clip']
    eid = s.call('add_effect', target=cid, type='luma_curve', params={})['effect']
    for tr in s.p['tracks']:
        for c in tr['clips']:
            for e in c['effects']:
                if e['id'] == eid:
                    e['params']['points'] = {'keys': keys}
    s.call('save_version', note='Helligkeit Bild für Bild wie die Vorlage', author='ki')
    s.save()
    print(json.dumps({'bilder': len(keys), 'edit_p50': round(float(np.median(E[:, 0])), 3),
                      'vorlage_p50': round(float(np.median(Rq[:, 0])), 3)}))


if __name__ == '__main__':
    main()
