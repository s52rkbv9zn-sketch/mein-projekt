"""Hyunjin Flughafen v4: aus dem StarEdit-Projekt von v3c ein neues Projekt bauen und rendern.
- Ton der Vorlage ganz (12,28 s), letzter Clip läuft weiter, am Ende 0,3 s Abblende (keine Endkarte)
- Beat-Zoom-Stöße (Ease-out) + leichter Shake, Randschutz-Zoom nur dort, wo die Kamera ihn braucht
- dunkle Szenen 1,6 s und 8,0 s gegen helle Stellen getauscht, Licht der Vorlage auch nach oben übernommen
- Ausschnitt je Clip: Gesicht mittig, Kopf mit Luft nach oben
Aufruf: STAREDIT_HOME=... python3 build_v4.py OUT.mp4 [--pulse 0.07] [--lift 12]"""
import argparse, copy, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'staredit'))
sys.path.insert(0, os.path.join(ROOT, 'edit-toolkit'))
from staredit.library import Library                      # noqa: E402
from staredit import anim, timemap, media as smedia         # noqa: E402
from staredit.effects import base as fxb                    # noqa: E402
from staredit.reftransfer import _cover, _sim               # noqa: E402
from staredit.analysis import cached                        # noqa: E402
from staredit.analysis.video import analyze_clip            # noqa: E402
from staredit.ai.coloring import shot_stats                 # noqa: E402
from face_track import FaceTracker                          # noqa: E402

SRC_PID = 'p99a8776d'
REF = '/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/2c6f6e7e-v24044gl0000daeqce7og65mogs358lg.mov'
FPS = 30
N = 368                                     # 12,267 s Bild, Ton 12,282 s
DUR = N / FPS
BEAT0, BEAT = 0.267, 0.6417
BEATS = [BEAT0 + k * BEAT for k in range(25) if BEAT0 + k * BEAT < DUR]
WEAK = [(1.55, 2.05), (2.85, 3.2), (4.15, 4.5), (6.15, 6.55), (7.6, 8.5)]   # zu ruhig in v3c
H01, H03, H04, H05, H06 = 'meea9add6', 'md6325674', 'm46739b99', 'm16a06403', 'm08376479'
# Szenen neu belegt: nur Stellen, an denen der Kopf ganz in der Quelle ist (Clip 2 = Nahaufnahme mit
# angeschnittenem Kopf, fällt weg), helle Stellen für 1,6 s und 8,0 s, weite Bühne für 3,5–4,8 s;
# nie zweimal derselbe Clip hintereinander, keine Quell-Schnitte und Einblendungen im Fenster
SWAP = {0: (H03, 0.30), 1: (H04, 8.90), 3: (H03, 4.70), 4: (H06, 0.30), 5: (H04, 9.35), 6: (H01, 1.50),
        7: (H03, 2.50), 9: (H03, 9.30), 10: (H04, 10.45), 11: (H01, 3.60), 12: (H06, 10.75)}
HAIR = 0.45                                 # Haare über der Gesichtsbox (Anteil der Boxhöhe)
END_REF = 11.167                            # ab hier zeigt die Vorlage die TikTok-Endkarte (nicht übernehmen)
FADE = 0.3
GAIN = None


def track(p, name):
    return next(t for t in p['tracks'] if t['name'] == name)


def keys_of(c, eff_type):
    return next(e for e in c['effects'] if e['type'] == eff_type)


def val(spec, t):
    return float(anim.value(spec, t))


def lin_keys(ts, vs, nd=5):
    return {'keys': [{'t': round(float(t), 6), 'v': round(float(v), nd), 'i': 'linear'} for t, v in zip(ts, vs)]}


# ------------------------------------------------------------------ Kamera: Puls, Shake (Bahn je Bild, Zeit = Timeline)
def camera(p, args):
    """Kamerabahn der Vorlage je Bild plus Beat-Zoom-Stöße und Shake. Die Bahn wird später in die Clip-Transformation
    eingerechnet: Die Quelle ist breiter als das Bild, Wischer brauchen dann keinen Randschutz-Zoom (v3c: fest 1,4)."""
    tr = track(p, 'Vorlage · Kamera')
    tr['clips'] = [c for c in tr['clips'] if c['start'] < END_REF - 1e-3]
    rng = np.random.RandomState(7)
    T, X, Y, Z, R = [], [], [], [], []
    for c in tr['clips']:
        if c is tr['clips'][-1]:
            c['dur'] = round(DUR - c['start'], 6)
        e = keys_of(c, 'ref_camera')
        pr = e['params']
        nf = int(round(c['dur'] * FPS))
        ts = np.arange(nf) / FPS
        x = np.array([val(pr['x'], t) for t in ts])
        y = np.array([val(pr['y'], t) for t in ts])
        z = np.array([val(pr['zoom'], t) for t in ts])
        r = np.array([val(pr['rotation'], t) for t in ts])
        ta = c['start'] + ts
        if c is tr['clips'][-1]:                       # nach dem Ende der Vorlage: Bild ruhig halten, leicht heranzoomen
            k = np.clip((ta - END_REF) / (DUR - END_REF), 0, 1)
            j0 = int(np.argmin(np.abs(ta - END_REF)))
            for A in (x, y, r):
                A[j0:] = A[j0]
            z[j0:] = z[j0] * (1 + 0.05 * (1 - (1 - k[j0:]) ** 2))
        def gain_at(t):
            if t >= END_REF:
                return 0.5                             # Ausklang: ruhig
            if GAIN is None:
                return 1.0
            i = min(int(t * 3), len(GAIN) - 1)
            return float(np.clip(np.mean(GAIN[i:i + 2]), 0.4, 3.0))
        # leichte Handkamera (durchgehend, weich), stärker wo die Vorlage mehr Bewegung hat
        g = np.array([gain_at(t) for t in ta])
        if len(g) > 3:
            kg = np.exp(-0.5 * (np.arange(-9, 10) / 4.0) ** 2)
            g = np.convolve(np.pad(g, 9, mode='edge'), kg / kg.sum(), mode='valid')
        ph = rng.uniform(0, 2 * np.pi, 3)
        x += args.drift * g * (np.sin(2 * np.pi * 1.7 * ta + ph[0]) + 0.5 * np.sin(2 * np.pi * 3.1 * ta + ph[1]))
        y += args.drift * g * (np.cos(2 * np.pi * 1.3 * ta + ph[1]) + 0.5 * np.sin(2 * np.pi * 2.6 * ta + ph[2]))
        r += 40 * args.drift * g * np.sin(2 * np.pi * 0.9 * ta + ph[2])
        for b0 in BEATS:
            b = round(b0 * FPS) / FPS                  # Schnitte liegen auf floor(t*30): Schlag aufs Bildraster
            if c['start'] - 2.5 / FPS <= b < c['start']:
                b = c['start']                         # Schlag am Schnitt gehört zur neuen Szene
            if not (c['start'] - 1e-6 <= b < c['start'] + c['dur'] - 2.0 / FPS) or b > END_REF:
                continue
            if GAIN is not None:                       # aus der letzten Messung: Bewegung je 0,33 s Vorlage / Edit
                gb = gain_at(b)
                A, a_sh = float(np.clip(args.pulse * gb, 0.05, 0.10)), args.shake * gb   # Zoom-Stoß 105–110 %
            else:
                weak = any(a0 <= b + 0.2 and b - 0.2 <= a1 for a0, a1 in WEAK)
                A = args.pulse * (1.35 if weak else 1.0)
                a_sh = args.shake * (1.6 if weak else 1.0)
            u = ta - b
            m = (u >= -1e-6) & (u < 0.55)
            env = np.where(m, (1 - np.clip(u, 0, 0.55) / 0.55) ** 3, 0.0)        # Ease-out zurück
            z *= 1 + A * env
            ph = rng.uniform(0, 2 * np.pi)
            sh = np.where(m, np.exp(-np.clip(u, 0, None) / 0.12), 0.0)
            x += a_sh * sh * np.sin(2 * np.pi * 9 * u + ph)
            y += a_sh * sh * np.cos(2 * np.pi * 7 * u + ph)
            r += 0.5 * (a_sh / 0.006) * sh * np.sin(2 * np.pi * 6 * u + ph)
        T += list(ta); X += list(x); Y += list(y); Z += list(z); R += list(r)
        e['on'] = False                                # jetzt in der Clip-Transformation (Daten bleiben zum Nachsehen)
    return np.array(T), np.array(X), np.array(Y), np.array(Z), np.array(R)


# ------------------------------------------------------------------ Ausschnitt: Gesicht mittig, Kopf frei
FT = FaceTracker(score=0.5)


def grab(path, crop, T, hgt=540):
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    w = int(round(hgt * cw / ch / 2)) * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.3f' % T, '-i', path, '-frames:v', '1', '-vf',
                          'crop=%d:%d:%d:%d,scale=%d:%d' % (cw, ch, x0, y0, w, hgt), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True).stdout
    if len(raw) < w * hgt * 3:
        return None
    return np.frombuffer(raw[:w * hgt * 3], np.uint8).reshape(hgt, w, 3)


def face_path(path, crop, c, n):
    ts = np.linspace(0, c['dur'], n)
    rows = []
    for t in ts:
        img = grab(path, crop, timemap.src_time(c, float(t)))
        d = FT.detect(img) if img is not None else []
        if d:
            cx, cy, w, hh, sc = max(d, key=lambda z: z[2] * z[3])
            rows.append((t, cx / img.shape[1], cy / img.shape[0], hh / img.shape[0]))
    return np.array(rows)


def safe_rows(an, s0, s1, x0, x1):
    bands = [b for b in an.get('captions') or [] if b[2] <= s1 + 0.2 and b[3] >= s0 - 0.2 and b[4] < x1 and b[5] > x0]
    top = max([b[1] for b in bands if b[1] <= 0.35] + [0.0])
    bot = min([b[0] for b in bands if b[0] >= 0.65] + [1.0])
    return top, bot


def comp_matrix(W, sw, sh, s, rot, ax, ay, x, y):
    """wie Compositor.matrix (fit cover, quadratisches Bild): Quellpixel -> Bildpixel"""
    s0 = max(W / sw, W / sh) * s
    a = np.radians(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s0
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2] = np.array([W / 2 + x * W, W / 2 + y * W]) - R @ np.array([ax * sw, ay * sh])
    return M


def covers(M, W, sw, sh):
    Mi = np.linalg.inv(M)
    q = Mi @ np.array([[0, W, 0, W], [0, 0, W, W], [1, 1, 1, 1]], np.float64)
    return q[0].min() >= -0.5 and q[0].max() <= sw + 0.5 and q[1].min() >= -0.5 and q[1].max() <= sh + 0.5


def need_k(W, sw, sh, s, rot, ax, ay, x, y):
    if covers(comp_matrix(W, sw, sh, s, rot, ax, ay, x, y), W, sw, sh):
        return 1.0
    lo, hi = 1.0, 2.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if covers(comp_matrix(W, sw, sh, s * mid, rot, ax, ay, x, y), W, sw, sh) else (mid, hi)
    return hi


def frame_clips(p, lib, cam):
    """Ausschnitt je Clip (Gesicht mittig, Kopf frei, Einblendungen draußen) und die Kamerabahn der Vorlage in die
    Clip-Transformation eingerechnet; Randschutz-Zoom je Bild nur so viel wie nötig, weich; echte Bewegungsunschärfe"""
    CT, CX, CY, CZ, CR = cam
    W = p['settings']['width']
    tr = track(p, 'KI-Video')
    report = []
    for c in tr['clips']:
        m = p['media'][c['media']]
        an = cached('clip', m['path'], analyze_clip, os.path.join(lib.root, '.analysis'))
        crop = an['crop']
        sw, sh = crop[2] - crop[0], crop[3] - crop[1]
        lo, hi = timemap.source_span(c)
        s0, s1 = c['src_in'] + lo, c['src_in'] + hi
        fp = face_path(m['path'], crop, c, max(4, int(c['dur'] * 5) + 1))
        if len(fp) >= 2:
            deg = 1 if len(fp) >= 3 else 0
            pcx = np.polyfit(fp[:, 0], fp[:, 1], deg)
            pcy = np.polyfit(fp[:, 0], fp[:, 2], deg)
            fh = float(np.median(fp[:, 3]))
        else:
            pcx, pcy, fh = np.array([0.5]), np.array([0.45]), 0.35
        nf = int(round(c['dur'] * FPS))
        ts = np.arange(nf + 1) / FPS
        ta = c['start'] + ts
        cz = np.interp(ta, CT, CZ)
        Zc = float(np.percentile(cz[:-1], 85))
        cxm = float(np.polyval(pcx, c['dur'] / 2))
        vw0 = 0.5 * (sh / sw)
        top, bot = safe_rows(an, s0, s1, cxm - vw0, cxm + vw0)
        s_base = max(1.0, 1.01 / max(bot - top, 1e-3))
        rot0 = c['transform'].get('rotation', 0.0)
        S, RO, AX, AY, XX, YY, tops = [], [], [], [], [], [], []
        for t, t_abs in zip(ts, ta):
            s = s_base * (1 + 0.03 * t / max(c['dur'], 1e-3))       # langsames Heranfahren
            hh, hw = 0.5 / s, 0.5 * (sh / sw) / s
            cx, cy = float(np.polyval(pcx, t)), float(np.polyval(pcy, t))
            ty = min(0.62, max(0.42, 0.5 - 0.44 / Zc + (0.5 + HAIR) * fh * s))   # Kopf (Box + Haare) bleibt im Bild
            ay = float(np.clip(cy - (ty - 0.5) / s, max(hh, top + hh), min(1 - hh, bot - hh)))
            ax = float(np.clip(cx, hw, 1 - hw))
            X, Y, Z, Rr = (float(np.interp(t_abs, CT, A)) for A in (CX, CY, CZ, CR))
            a = np.radians(Rr)
            # Kamera (Ähnlichkeit um die Bildmitte) nach der Clip-Transformation (Versatz 0): zusammenfassen
            xs, ys, ss, rs = X, Y, s * Z, val(rot0, t) + Rr
            k = need_k(W, sw, sh, ss, rs, ax, ay, xs, ys)
            S.append(ss), RO.append(rs), AX.append(ax), AY.append(ay), XX.append(xs), YY.append(ys)
            tops.append(k)
        K = np.array(tops)
        mx = np.array([K[max(0, i - 4): i + 5].max() for i in range(len(K))])
        ker = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
        ker /= ker.sum()
        K = np.maximum(np.convolve(np.pad(mx, 6, mode='edge'), ker, mode='valid'), K)
        S = np.array(S) * K
        tf = c['transform']
        tf['scale'] = lin_keys(ts, S, 5)
        tf['rotation'] = lin_keys(ts, RO, 4)
        tf['anchor_x'] = lin_keys(ts, AX, 5)
        tf['anchor_y'] = lin_keys(ts, AY, 5)
        tf['x'] = lin_keys(ts, XX, 6)
        tf['y'] = lin_keys(ts, YY, 6)
        c['motion_blur'] = {'on': True, 'shutter': 270.0, 'samples': 8, 'content': False}
        # Kopf-Oberkante im fertigen Bild je Bild prüfen
        heads = []
        for j, t in enumerate(ts[:-1]):
            M = comp_matrix(W, sw, sh, S[j], RO[j], AX[j], AY[j], XX[j], YY[j])
            cx, cy = float(np.polyval(pcx, t)), float(np.polyval(pcy, t))
            q = M @ np.array([cx * sw, (cy - (0.5 + HAIR) * fh) * sh, 1.0])
            heads.append(q[1] / W)
        heads = np.array(heads)
        fpct = 100 * fh * float(np.median(S)) * (sh / sh)
        report.append((c['start'], os.path.basename(m['path']), fpct, float(np.percentile(heads, 10))))
        print('Clip %.2f %s: Gesicht %.0f%% der Höhe, Kopf oben (10%%) %.2f, Zoom Ø %.2f (Randschutz Ø %.3f)'
              % (c['start'], os.path.basename(m['path']), fpct, np.percentile(heads, 10), np.median(S), K.mean()))
    return report


# ------------------------------------------------------------------ Aufbau
def build(args):
    lib = Library(os.environ['STAREDIT_HOME'])
    import shutil
    for q in lib.list_projects():                       # alte Läufe ersetzen
        if q.get('name') == 'Hyunjin_Flughafen_v4':
            shutil.rmtree(lib.path(q['id']), ignore_errors=True)
    pid = lib.duplicate(SRC_PID, 'Hyunjin_Flughafen_v4')
    p, _ = lib.load(pid)
    pdir = lib.path(pid)
    p['settings']['duration'] = round(DUR, 6)

    # Ton: ganze Spur der Vorlage, unverändert
    wav = smedia.extract_audio(REF, os.path.join(pdir, 'vorlage_ton_voll.wav'))
    mu = p['media']['m5ba9e54e']
    mu.update(path=wav, name='vorlage_ton_voll.wav', size_bytes=os.path.getsize(wav), duration=12.282)
    mu.pop('fp', None)
    track(p, 'Musik')['clips'][0]['dur'] = round(DUR, 6)

    # Clips: dunkle Szenen tauschen, letzter Clip läuft weiter
    vt = track(p, 'KI-Video')['clips']
    others = [c for i, c in enumerate(vt) if i not in SWAP]
    tL = float(np.median([keys_of(c, 'color_match')['params']['l_mean'] + keys_of(c, 'color_match')['params']['l_off'] / 0.85
                          for c in others]))
    for i, (mid, s0) in SWAP.items():
        c = vt[i]
        c['media'], c['src_in'] = mid, s0
        c.pop('ai_shot_media', None)
        an = cached('clip', p['media'][mid]['path'], analyze_clip, os.path.join(lib.root, '.analysis'))
        lo, hi = timemap.source_span(c)
        st = shot_stats(an, s0 + lo, s0 + hi)
        cm = keys_of(c, 'color_match')['params']
        bad = [x for x in an['cuts'] if s0 + lo - 0.05 < x < s0 + hi + 0.05]
        print('Szene %d: %s %.2f–%.2f s%s' % (i + 1, os.path.basename(p['media'][mid]['path']), s0 + lo, s0 + hi,
                                             '  SCHNITT IM FENSTER %s' % bad if bad else ''))
        cm.update(l_mean=st['L'], l_off=float(np.clip((tL - st['L']) * 0.85, -14, 14)), a_off=0.0, b_off=0.0, l_gain=1.0)
    last = vt[-1]
    old = last['dur']
    last['dur'] = round(DUR - last['start'], 6)
    sp = last['time']['speed']
    if anim.is_animated(sp):
        sp['keys'].append({'t': round(old + 0.2, 4), 'v': 0.85, 'i': 'easeInOut'})
    lo, hi = timemap.source_span(last)
    print('letzter Clip: Quelle %.2f–%.2f s (Schnitt im Clip bei 10,08 s)' % (last['src_in'] + lo, last['src_in'] + hi))
    assert last['src_in'] + hi < 10.05

    # Vorlagen-Ebenen bis zum Ende verlängern (Endkarte nicht übernehmen)
    for name in ('Vorlage · Unschärfe', 'Vorlage · Licht & Farbe', 'Vorlage · Balken'):
        t = track(p, name)
        t['clips'] = [c for c in t['clips'] if c['start'] < END_REF - 1e-3]
    for name in ('Vorlage · Unschärfe', 'Vorlage · Licht & Farbe'):
        c = track(p, name)['clips'][-1]
        c['dur'] = round(DUR - c['start'], 6)
    for c in track(p, 'Vorlage · Licht & Farbe')['clips']:
        e = keys_of(c, 'ref_tone')['params']
        e.update(darken=args.darken, spot=False, lift=args.lift, spread=args.spread)
        if c is track(p, 'Vorlage · Licht & Farbe')['clips'][-1]:
            # Szene läuft über das Ende der Vorlage hinaus: Licht der letzten Vorlagenbilder vor der Endkarte halten
            for k, v in list(e.items()):
                if anim.is_animated(v):
                    e[k] = {'keys': [kk for kk in v['keys'] if kk['t'] <= END_REF - c['start'] - 2.0 / FPS + 1e-6]}

    # Wisch bei 8,0 s: weniger Unschärfe (Umriss erkennbar), nicht abdunkeln
    for c in track(p, 'Vorlage · Unschärfe')['clips']:
        e = keys_of(c, 'ref_blur')['params']
        for k in ('rel_x', 'rel_y'):
            v = e.get(k)
            if anim.is_animated(v):
                for kk in v['keys']:
                    ta = c['start'] + kk['t']
                    if 7.9 <= ta <= 8.1:
                        kk['v'] = round(float(kk['v']) ** args.whoosh, 4)

    cam = camera(p, args)
    frame_clips(p, lib, cam)

    # sanfte S-Kurve (nur Helligkeit, Sättigung bleibt), Lichter nicht ausbrennen
    p['grade'] = [fxb.new_effect('luma_curve', points=[[0, 0], [0.22, 0.2], [0.5, 0.52], [0.78, 0.82], [1, 0.97]])]

    # Abblende auf Schwarz (letzte 0,3 s)
    fade = copy.deepcopy(track(p, 'Vorlage · Glitch'))
    fade.update(id='tfade0001', name='Abblende', ref_part=None, ai_role=None)
    fc = copy.deepcopy(fade['clips'][0])
    fc.update(id='cfade0001', name='Abblende', start=round(DUR - FADE, 6), dur=round(FADE, 6))
    fc['effects'] = [fxb.new_effect('exposure', stops={'keys': [{'t': 0.0, 'v': 0.0, 'i': 'easeIn'},
                                                                 {'t': round(FADE, 4), 'v': -4.0, 'i': 'linear'}]},
                                    offset={'keys': [{'t': 0.0, 'v': 0.0, 'i': 'easeIn'},
                                                     {'t': round(FADE, 4), 'v': -0.5, 'i': 'linear'}]})]
    fade['clips'] = [fc]
    ti = next(i for i, t in enumerate(p['tracks']) if t['name'] == 'Vorlage · Licht & Farbe')
    p['tracks'].insert(ti + 1, fade)
    lib.save(p)
    return lib, pid, p


def render(lib, pid, p, out):
    from staredit.render import export, export_settings
    raw = out[:-4] + '_roh.mp4'
    es = export_settings(p, codec='h264', crf=14, preset='slow', workers=4)
    export(p, raw, es, project_dir=lib.path(pid))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', raw, '-i', REF, '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy',
                    '-af', 'afade=t=out:st=%.3f:d=0.02' % (12.282 - 0.02), '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', out], check=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--pulse', type=float, default=0.07)
    ap.add_argument('--shake', type=float, default=0.006)
    ap.add_argument('--lift', type=float, default=12.0)
    ap.add_argument('--darken', type=float, default=0.0)
    ap.add_argument('--spread', type=float, default=1.6)
    ap.add_argument('--drift', type=float, default=0.003)
    ap.add_argument('--whoosh', type=float, default=0.55)
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--gain', help='bloecke.json einer Messung: Stöße je Stelle nachregeln')
    a = ap.parse_args()
    if a.gain:
        bl = json.load(open(a.gain))
        gu = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'gain_used.json')
        old = json.load(open(gu)) if os.path.exists(gu) else None
        r = (np.array(bl['ydif_ref']) / np.maximum(np.array(bl['ydif_edit']), 1e-3)) ** 1.5
        GAIN = np.clip(r * (np.array(old) if old else 1.0), 0.4, 3.0)
        json.dump(GAIN.tolist(), open(gu, 'w'))
    lib, pid, p = build(a)
    print('Projekt', pid)
    if not a.no_render:
        print(render(lib, pid, p, a.out))
