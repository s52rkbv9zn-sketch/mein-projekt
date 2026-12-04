"""Hyunjin Flughafen v5: dieselbe Grundstruktur wie die Vorlage – ein Loop.
Intro 0–0,9 s + Abschnitt L (0,9–6,033 s = 154 Bilder = 8 Schläge, 8 Slots) und L noch einmal unverändert (6,033–11,167 s),
danach läuft der letzte Clip bis 12,27 s weiter (keine Endkarte). Runde 1 wird gebaut (Kamera der Vorlage in der
Clip-Transformation, Beat-Stöße, Ausschnitt mit Kopf im Bild), dann werden ALLE Spuren im Fenster 0,9–6,033 s
Bild für Bild genau um 154 Bilder versetzt kopiert (gleiche Clips, gleicher Zuschnitt, gleiche Effekte).
Aufruf: STAREDIT_HOME=... python3 build_v5.py OUT.mp4 [--gain abnahme/bloecke.json]"""
import argparse, copy, json, os, shutil, subprocess, sys
import numpy as np

import build_v4 as B
from build_v4 import track, keys_of, val, lin_keys, FPS, DUR, END_REF, FADE, REF
from staredit.library import Library
from staredit import anim, timemap, model, media as smedia
from staredit.effects import base as fxb
from staredit.analysis import cached
from staredit.analysis.video import analyze_clip
from staredit.ai.coloring import shot_stats

NAME = 'Hyunjin_Flughafen_v5'
LOOP = 154                                   # Bilder je Runde (8 Schläge)
F_IN, F_OUT = 27, 181                        # Runde 1: Bild 27 (0,9 s) bis 181 (6,033 s)
T_IN, T_OUT, T_LOOP = F_IN / FPS, F_OUT / FPS, LOOP / FPS
H01, H03, H04, H05, H06 = B.H01, B.H03, B.H04, B.H05, B.H06
# Slots von Runde 1 (Schnittbilder wie in der Vorlage gemessen): Clip, Quellstart
# S1 0–1,567 (Intro + S1, ein Clip)  S2 1,567  S3 2,233  S4 2,867  S5 3,467  S6 4,167  S7 4,767  S8 5,4
CUTS = [0, 47, 67, 86, 104, 125, 143, 162, 181]
SLOTS = [(H03, 0.30, 'mittelnah, Bühne'),
         (H04, 8.90, 'Halbtotale, Hand am Kinn'),
         (H05, 5.41, 'Seitenprofil (S/W-Geist)'),
         (H03, 4.70, 'Blick nach unten'),
         (H06, 11.15, 'Totale, Person klein'),
         (H05, 4.55, 'Nah, Geste (winkt)'),
         (H03, 2.40, 'Bewegung auf der Bühne'),
         (H05, 7.30, 'Herz-Geste')]
# zu ruhig in v4 (Runde 1) – dort stärkere Stöße
WEAK = [(1.55, 2.05), (2.85, 3.2), (4.15, 4.5), (4.9, 5.3), (5.55, 5.9)]
GAIN = None
BRIGHT = None
SPEED = [1.0] * 8   # Tempo-Faktor je Slot (--speed)
VEL = None          # zusätzlicher Vorwärts-Zoom je Bild (Runde 1, Bild 0–180), aus der Bewegungs-Messung nachgeregelt


def ft(f):
    return round(f / FPS, 6)


# ------------------------------------------------------------------ Schneiden und Kopieren mit Keyframes
def cut_spec(spec, a, b):
    """animierten Wert auf das Clip-Stück a..b (Clip-Zeit) zuschneiden, Zeit ab a"""
    if not anim.is_animated(spec):
        return copy.deepcopy(spec)
    keys = spec['keys']
    prev = [k for k in keys if k['t'] <= a + 1e-6]
    first = dict(prev[-1]) if prev else dict(keys[0])
    first.update(t=0.0, v=anim.value(spec, a))
    inner = [dict(k, t=round(k['t'] - a, 6)) for k in keys if a + 1e-6 < k['t'] < b - 1e-6]
    last = {'t': round(b - a, 6), 'v': anim.value(spec, b), 'i': 'linear'}
    out = dict(spec)
    out['keys'] = [first] + inner + [last]
    return out


def cut_clip(c, a, b):
    """Stück a..b (Clip-Zeit) eines Clips als neuer Clip: Quellzeit, Tempo, Transformation, Effekte mitgeschnitten"""
    n = copy.deepcopy(c)
    n['id'] = model.new_id('c')
    n['start'] = round(c['start'] + a, 6)
    n['dur'] = round(b - a, 6)
    if c.get('kind') == 'media':
        n['src_in'] = round(timemap.src_time(c, a), 6)
        sp = c.get('time', {}).get('speed')
        if anim.is_animated(sp):
            n['time']['speed'] = cut_spec(sp, a, b)
    for k, v in (c.get('transform') or {}).items():
        n['transform'][k] = cut_spec(v, a, b)
    for e_new, e_old in zip(n.get('effects', []), c.get('effects', [])):
        for k, v in e_old['params'].items():
            e_new['params'][k] = cut_spec(v, a, b)
        if e_new['type'] == 'ref_tone':
            mt = float(e_old['params'].get('measure_t', -1))
            if mt >= 0:                                  # Messbild der Clip-Farbe bleibt dasselbe Quellbild
                e_new['params']['measure_t'] = round(mt - a, 6) if mt - a >= 0 else -1.0
    if a > 1e-6:
        n['transition_in'] = None
    return n


def split_at(tr, t):
    """alle Clips der Spur, die über t laufen, bei t teilen"""
    out = []
    for c in tr['clips']:
        if c['start'] + 1e-4 < t < model.clip_end(c) - 1e-4:
            a = t - c['start']
            out += [cut_clip(c, 0.0, a), cut_clip(c, a, c['dur'])]
        else:
            out.append(c)
    tr['clips'] = out


def fix_measure(tr):
    """Messzeit der Clip-Farbe muss im Clip liegen (sonst misst ein Stück die Farbe des anderen Clips)"""
    for c in tr['clips']:
        for e in c['effects']:
            if e['type'] == 'ref_tone':
                mt = float(e['params'].get('measure_t', -1))
                if mt < 0 or mt > c['dur'] - 1.0 / FPS:
                    e['params']['measure_t'] = round(min(c['dur'] / 2, 0.3), 6)


# ------------------------------------------------------------------ Kamera (nur Runde 1)
def camera_r1(p, args):
    """wie build_v4.camera, aber nur für Runde 1 (0–6,033 s); Runde 2 wird kopiert"""
    tr = track(p, 'Vorlage · Kamera')
    rng = np.random.RandomState(7)
    T, X, Y, Z, R, PZ = [], [], [], [], [], []

    def gain_at(t):
        if GAIN is None:
            return 1.35 if any(a0 <= t <= a1 for a0, a1 in WEAK) else 1.0
        i = min(int(t * 3), len(GAIN) - 1)
        return float(np.clip(np.mean(GAIN[i:i + 2]), 0.4, 3.0))
    for c in tr['clips']:
        if c['start'] >= T_OUT - 1e-4:
            continue
        e = keys_of(c, 'ref_camera')
        pr = e['params']
        nf = int(round(c['dur'] * FPS))
        ts = np.arange(nf) / FPS
        x = np.array([val(pr['x'], t) for t in ts])
        y = np.array([val(pr['y'], t) for t in ts])
        z = np.array([val(pr['zoom'], t) for t in ts])
        r = np.array([val(pr['rotation'], t) for t in ts])
        ta = c['start'] + ts
        pz = np.ones(len(ts))
        g = np.array([gain_at(t) for t in ta])
        if len(g) > 3:
            kg = np.exp(-0.5 * (np.arange(-9, 10) / 4.0) ** 2)
            g = np.convolve(np.pad(g, 9, mode='edge'), kg / kg.sum(), mode='valid')
        ph = rng.uniform(0, 2 * np.pi, 3)
        # leichte Handkamera, Periode passt in eine Runde (sonst Sprung an der Loop-Naht)
        w1, w2 = 9 / T_LOOP, 16 / T_LOOP
        x += args.drift * g * (np.sin(2 * np.pi * w1 * ta + ph[0]) + 0.5 * np.sin(2 * np.pi * w2 * ta + ph[1]))
        y += args.drift * g * (np.cos(2 * np.pi * 7 / T_LOOP * ta + ph[1]) + 0.5 * np.sin(2 * np.pi * 13 / T_LOOP * ta + ph[2]))
        r += 40 * args.drift * g * np.sin(2 * np.pi * 5 / T_LOOP * ta + ph[2])
        for b0 in B.BEATS:
            b = round(b0 * FPS) / FPS
            if c['start'] - 2.5 / FPS <= b < c['start']:
                b = c['start']
            if not (c['start'] - 1e-6 <= b < c['start'] + c['dur'] - 2.0 / FPS) or b >= T_OUT - 1e-6:
                continue
            gb = gain_at(b)
            A, a_sh = float(np.clip(args.pulse * gb, 0.05, 0.10)), args.shake * gb       # Zoom-Stoß 105–110 %
            u = ta - b
            m = (u >= -1e-6) & (u < 0.55)
            env = np.where(m, (1 - np.clip(u, 0, 0.55) / 0.55) ** 3, 0.0)
            pz *= 1 + A * env
            ph1 = rng.uniform(0, 2 * np.pi)
            tau = 0.12 * (float(np.clip(gb, 1.0, 2.5)) if args.push_after else 1.0)                                     # ruhige Stellen: Shake klingt langsamer ab
            sh = np.where(m, np.exp(-np.clip(u, 0, None) / tau), 0.0)
            x += a_sh * sh * np.sin(2 * np.pi * 9 * u + ph1)
            y += a_sh * sh * np.cos(2 * np.pi * 7 * u + ph1)
            r += 0.5 * (a_sh / 0.006) * sh * np.sin(2 * np.pi * 6 * u + ph1)
        # zu ruhige Bilder: Zoom nach vorn, der zum Schnitt hin schneller wird (Geschwindigkeit je Bild aus --vel)
        if VEL is not None:
            fi = np.clip(np.round(ta * FPS).astype(int), 0, len(VEL) - 1)
            cp = np.cumprod(1.0 + VEL[fi])
            pz *= 1.0 + 0.25 * np.tanh((cp - 1.0) / 0.25)         # weich begrenzt, kein Hängenbleiben
        T += list(ta); X += list(x); Y += list(y); Z += list(z); R += list(r); PZ += list(pz)
        e['on'] = False
    return (np.array(T), np.array(X), np.array(Y), np.array(Z), np.array(R)), np.array(PZ)


def apply_push(p, T, PZ):
    """Stöße und Vorwärts-Zoom NACH dem Randschutz auf die Clip-Skalierung (sonst schluckt der Randschutz sie:
    mehr Zoom → weniger nötiger Randschutz). Heranzoomen um einen Punkt im Bild deckt immer ab."""
    for c in track(p, 'KI-Video')['clips']:
        if c['start'] >= T_OUT - 1e-4:
            continue
        sc = c['transform']['scale']
        for k in sc['keys']:
            k['v'] = round(k['v'] * float(np.interp(c['start'] + k['t'], T, PZ)), 5)


def vel_update(edit, used, ref_stats=None, k=0.0012):
    """Fehlbetrag der Bildänderung je Bild (Vorlage − Edit, beide Runden gemittelt) → Zoom-Geschwindigkeit, aufsummiert
    über die Läufe (I-Regler). Schnittbilder zählen nicht (Inhaltssprung)."""
    from messen import stats
    rd = np.load(ref_stats)[1] if ref_stats else stats(REF)[1]
    ed = stats(edit)[1]
    n = F_OUT
    def both(v):
        o = v[:n].astype(float).copy()
        o[F_IN:n] = 0.5 * (v[F_IN:n] + v[F_IN + LOOP:n + LOOP])
        return o
    dfc = both(rd) - both(ed)
    for c in CUTS:
        dfc[max(0, c - 1):c + 2] = 0.0
    kg = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    dfc = np.convolve(np.pad(dfc, 4, mode='edge'), kg / kg.sum(), mode='valid')
    old = np.array(json.load(open(used))) if os.path.exists(used) else np.zeros(n)
    v = np.clip(old + k * dfc, 0.0, 0.012)
    json.dump(v.tolist(), open(used, 'w'))
    return v


# ------------------------------------------------------------------ Aufbau
def build(args):
    lib = Library(os.environ['STAREDIT_HOME'])
    for q in lib.list_projects():
        if q.get('name') == NAME:
            shutil.rmtree(lib.path(q['id']), ignore_errors=True)
    pid = lib.duplicate(B.SRC_PID, NAME)
    p, _ = lib.load(pid)
    pdir = lib.path(pid)
    p['settings']['duration'] = round(DUR, 6)
    wav = smedia.extract_audio(REF, os.path.join(pdir, 'vorlage_ton_voll.wav'))
    mu = p['media']['m5ba9e54e']
    mu.update(path=wav, name='vorlage_ton_voll.wav', size_bytes=os.path.getsize(wav), duration=12.282)
    mu.pop('fp', None)
    track(p, 'Musik')['clips'][0]['dur'] = round(DUR, 6)

    # ---- Runde 1: 8 Slots (Slot 1 schließt das Intro ein), Schnitte aufs Bildraster
    vt = track(p, 'KI-Video')
    tL = float(np.median([keys_of(c, 'color_match')['params']['l_mean'] + keys_of(c, 'color_match')['params']['l_off'] / 0.85
                          for c in vt['clips']]))
    old = [c for c in vt['clips'] if c['start'] < T_OUT - 1e-3]          # v3c: 7 Clips bis 6,033 (S7+S8 noch einer)
    r1 = []
    for c in old:
        c = copy.deepcopy(c)
        k0 = int(round(c['start'] * FPS))
        k1 = min(CUTS, key=lambda k: abs(k - (c['start'] + c['dur']) * FPS)) if c is not old[-1] else F_OUT
        c['start'], c['dur'] = ft(k0), round(ft(k1) - ft(k0), 6)
        r1.append(c)
    s7 = r1[-1]
    a = ft(162) - s7['start']
    r1 = r1[:-1] + [cut_clip(s7, 0.0, a), cut_clip(s7, a, s7['dur'])]
    r1[-1]['start'] = ft(162)
    assert [int(round(c['start'] * FPS)) for c in r1] == CUTS[:-1], [c['start'] for c in r1]
    for i, (c, (mid, s0, what)) in enumerate(zip(r1, SLOTS)):
        c['media'], c['src_in'] = mid, s0
        f = SPEED[i]                     # Tempo je Slot: Bildinhalt bewegt sich so viel wie in der Vorlage
        sp = c.setdefault('time', {}).get('speed', 1.0)
        if anim.is_animated(sp):
            for k in sp['keys']:
                k['v'] = round(k['v'] * f, 4)
        else:
            c['time']['speed'] = round(float(sp) * f, 4)
        c.pop('ai_shot_media', None)
        c['name'] = 'S%d %s' % (i + 1, what)
        an = cached('clip', p['media'][mid]['path'], analyze_clip, os.path.join(lib.root, '.analysis'))
        lo, hi = timemap.source_span(c)
        bad = [x for x in an['cuts'] if s0 + lo - 0.05 < x < s0 + hi + 0.05]
        print('S%d %s %.2f–%.2f s  %s%s' % (i + 1, os.path.basename(p['media'][mid]['path']), s0 + lo, s0 + hi, what,
                                            '  SCHNITT IM FENSTER %s' % bad if bad else ''))
        st = shot_stats(an, s0 + lo, s0 + hi)
        keys_of(c, 'color_match')['params'].update(l_mean=st['L'], l_off=float(np.clip((tL - st['L']) * 0.85, -14, 14)),
                                                   a_off=0.0, b_off=0.0, l_gain=1.0)
    vt['clips'] = r1

    # ---- Vorlagen-Ebenen: nur Runde 1 behalten (Runde 2 = Kopie), an den Slot-Grenzen teilen
    ref_tracks = ['Vorlage · Kamera', 'Vorlage · Balken', 'Vorlage · Unschärfe', 'Vorlage · Glitch', 'Vorlage · Licht & Farbe']
    for name in ref_tracks:
        t = track(p, name)
        t['clips'] = [c for c in t['clips'] if c['start'] < T_OUT - 1e-3]
        split_at(t, ft(162))
    for c in track(p, 'Vorlage · Licht & Farbe')['clips']:
        keys_of(c, 'ref_tone')['params'].update(darken=args.darken, spot=False, lift=args.lift, spread=args.spread,
                                                follow=args.follow)
    fix_measure(track(p, 'Vorlage · Licht & Farbe'))

    # ---- Helligkeit je Fenster an die Vorlage (nur Luma-Gamma: Schwarz/Weiß und Sättigung bleiben), Runde 1, wird mitkopiert
    if BRIGHT is not None:
        bt = copy.deepcopy(track(p, 'Vorlage · Glitch'))
        bt.update(id='tbright01', name='Helligkeit-Abgleich', ref_part=None, ai_role=None)
        bc = copy.deepcopy(bt['clips'][0])
        tc = np.arange(len(BRIGHT)) / 3.0 + 1 / 6.0
        bc.update(id='cbright01', name='Helligkeit-Abgleich', start=0.0, dur=round(T_OUT, 6))
        bc['effects'] = [fxb.new_effect('luma_gamma', gamma={'keys': [{'t': round(float(t), 4), 'v': round(float(g), 4), 'i': 'linear'}
                                                                     for t, g in zip(tc, BRIGHT) if t < T_OUT]})]
        bt['clips'] = [bc]
        ti = next(i for i, t in enumerate(p['tracks']) if t['name'] == 'Vorlage · Licht & Farbe')
        p['tracks'].insert(ti + 1, bt)
        ref_tracks.append('Helligkeit-Abgleich')

    # ---- Kamera der Vorlage + Stöße in die Clips, Ausschnitt mit Kopf im Bild (Slot 1 ungeteilt: kein Sprung bei 0,9 s)
    cam, pz = camera_r1(p, args)
    if not args.push_after:                       # wie Lauf 2 (v5): Stöße vor dem Randschutz
        cam = cam[:3] + (cam[3] * pz,) + cam[4:]
    B.frame_clips(p, lib, cam)
    if args.push_after:
        apply_push(p, cam[0], pz)

    # ---- an der Loop-Naht 0,9 s teilen und das Fenster 0,9–6,033 s um 154 Bilder versetzt kopieren
    for t in [vt] + [track(p, n) for n in ref_tracks]:
        split_at(t, T_IN)
        if t['name'] == 'Vorlage · Licht & Farbe':
            fix_measure(t)
            # Intro und Slot 1 sind ein Clip: Farbe am selben Quellbild messen (kein Sprung bei 0,9 s)
            intro = next(c for c in t['clips'] if c['start'] < 1e-4)
            s1 = next(c for c in t['clips'] if abs(c['start'] - T_IN) < 1e-4)
            keys_of(intro, 'ref_tone')['params']['measure_t'] = round(T_IN + keys_of(s1, 'ref_tone')['params']['measure_t'], 6)
        cp = []
        for c in t['clips']:
            if c['start'] >= T_IN - 1e-4 and model.clip_end(c) <= T_OUT + 1e-4:
                d = copy.deepcopy(c)
                d['id'] = model.new_id('c')
                d['start'] = round(c['start'] + T_LOOP, 6)
                if 'ref_scene' in d:
                    d['ref_scene'] = None
                cp.append(d)
        t['clips'] = t['clips'] + cp

    # ---- Ende (11,167–12,267 s): letzter Clip (Herz-Geste) läuft weiter, ruhig, leicht heranzoomen
    last = vt['clips'][-1]
    t_end0 = last['dur'] - 6.0 / FPS            # Stand vor dem Zoom-Übergang in die nächste Runde
    tail = DUR - model.clip_end(last)
    sp = last['time']['speed']
    if anim.is_animated(sp):
        sp['keys'].append({'t': round(last['dur'] + 0.2, 4), 'v': 0.85, 'i': 'easeInOut'})
    tf = last['transform']
    hold = {k: anim.value(v, t_end0) for k, v in tf.items() if anim.is_animated(v)}
    n_old = last['dur']
    last['dur'] = round(DUR - last['start'], 6)
    for k, v0 in hold.items():
        ks = tf[k]['keys']
        tf[k]['keys'] = [kk for kk in ks if kk['t'] <= n_old - 1.0 / FPS + 1e-6]
        steps = np.linspace(0, 1, 12)
        for u in steps:
            t = n_old + u * tail
            v = v0 * (1 + 0.05 * (1 - (1 - u) ** 2)) if k == 'scale' else v0
            tf[k]['keys'].append({'t': round(t, 6), 'v': round(float(v), 6), 'i': 'linear'})
    lo, hi = timemap.source_span(last)
    print('Ende: Quelle %.2f–%.2f s' % (last['src_in'] + lo, last['src_in'] + hi))
    for name in ('Vorlage · Unschärfe', 'Vorlage · Licht & Farbe'):
        c = track(p, name)['clips'][-1]
        n_old = c['dur']
        c['dur'] = round(DUR - c['start'], 6)
        for e in c['effects']:
            for k, v in list(e['params'].items()):
                if anim.is_animated(v):
                    keep = [kk for kk in v['keys'] if kk['t'] <= n_old - 3.0 / FPS + 1e-6] or v['keys'][:1]
                    vv = 1.0 if k in ('rel_x', 'rel_y') else keep[-1]['v']        # nach der Runde: scharf
                    keep.append({'t': round(n_old, 6), 'v': vv, 'i': 'linear'})
                    e['params'][k] = {'keys': keep}

    p['grade'] = [fxb.new_effect('luma_curve', points=[[0, 0], [0.22, 0.2], [0.5, 0.52], [0.78, 0.82], [1, 0.97]])]
    fade = copy.deepcopy(track(p, 'Vorlage · Glitch'))
    fade.update(id='tfade0001', name='Abblende', ref_part=None, ai_role=None)
    fc = copy.deepcopy(fade['clips'][0])
    fc.update(id='cfade0001', name='Abblende', start=round(DUR - FADE, 6), dur=round(FADE, 6))
    fc['effects'] = [fxb.new_effect('exposure', stops={'keys': [{'t': 0.0, 'v': 0.0, 'i': 'easeIn'}, {'t': round(FADE, 4), 'v': -4.0, 'i': 'linear'}]},
                                    offset={'keys': [{'t': 0.0, 'v': 0.0, 'i': 'easeIn'}, {'t': round(FADE, 4), 'v': -0.5, 'i': 'linear'}]})]
    fade['clips'] = [fc]
    ti = next(i for i, t in enumerate(p['tracks']) if t['name'] == 'Vorlage · Licht & Farbe')
    p['tracks'].insert(ti + 1, fade)
    for t in p['tracks']:
        t['clips'].sort(key=lambda c: c['start'])
    print('Video:', ' '.join('%d:%s' % (round(c['start'] * FPS), c['name'].split()[0]) for c in vt['clips']))
    if args.detail:
        # Schärfe/Klarheit je Szene gegen die Vorlage messen (StarEdit-Abgleich), Runde 2 = Kopie von Runde 1
        from staredit.calibrate import calibrate_detail
        g = calibrate_detail(p, pdir, vt, log=print)
        r1 = {round(c['start'] * FPS): c for c in vt['clips'] if c['start'] < T_OUT - 1e-4}
        for c in vt['clips']:
            f = round(c['start'] * FPS)
            if f >= F_OUT and (f - LOOP) in r1:
                tw = next((x for x in r1[f - LOOP].get('effects', []) if x['type'] == 'ref_detail'), None)
                c['effects'] = [x for x in c.get('effects', []) if x['type'] != 'ref_detail'] + ([copy.deepcopy(tw)] if tw else [])
        print('Klarheit je Clip (fein, mittel):', {k: v for k, v in g.items()})
    lib.save(p)
    return lib, pid, p


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--pulse', type=float, default=0.07)
    ap.add_argument('--shake', type=float, default=0.006)
    ap.add_argument('--lift', type=float, default=25.0)
    ap.add_argument('--darken', type=float, default=-2.0)
    ap.add_argument('--spread', type=float, default=1.6)
    ap.add_argument('--follow', type=float, default=0.5, help='Farb-Look der Vorlage übernehmen (0,5 = v5, 1 = einheitlich)')
    ap.add_argument('--bright-exp', type=float, default=1.0)
    ap.add_argument('--push-after', action='store_true', help='Stöße/Zoom nach dem Randschutz (stärker)')
    ap.add_argument('--detail', action='store_true', help='Schärfe/Klarheit je Szene an die Vorlage angleichen')
    ap.add_argument('--drift', type=float, default=0.003)
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--gain-fix', action='store_true', help='Stoß-Gewinn aus gain_used_v5.json unverändert übernehmen')
    ap.add_argument('--vel', help='letzter Edit (mp4): Vorwärts-Zoom je Bild aus dem Bewegungs-Fehlbetrag nachregeln')
    ap.add_argument('--speed', help='Tempo-Faktoren der 8 Slots, z. B. 1.3,1,0.85,1.15,1.4,0.75,0.9,0.9')
    ap.add_argument('--vel-fix', action='store_true', help='Vorwärts-Zoom aus vel_used_v5.json unverändert übernehmen')
    ap.add_argument('--ref-stats', help='npy mit YAVG/YDIF der Vorlage je Bild (sonst neu gemessen)')
    ap.add_argument('--bright', help='bloecke.json einer Messung: Helligkeit je Fenster nachregeln')
    ap.add_argument('--gain', help='bloecke.json einer Messung: Stöße je Stelle nachregeln (beide Runden gemittelt)')
    a = ap.parse_args()
    if a.gain:
        bl = json.load(open(a.gain))
        r = np.array(bl['ydif_ref']) / np.maximum(np.array(bl['ydif_edit']), 1e-3)
        t = np.array(bl['t']) + 1 / 6.0
        tt = np.arange(0, T_OUT, 1 / 3.0) + 1 / 6.0
        r2 = np.interp(tt + T_LOOP, t, r)                 # dieselbe Stelle in Runde 2
        rr = np.where(tt >= T_IN, 0.5 * (np.interp(tt, t, r) + r2), np.interp(tt, t, r)) ** 1.5
        gu = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'gain_used_v5.json')
        old = np.array(json.load(open(gu))) if os.path.exists(gu) else np.array([1.35 if any(a0 <= x <= a1 for a0, a1 in WEAK) else 1.0 for x in tt - 1 / 6.0])
        GAIN = np.clip(rr * old[:len(rr)], 0.4, 3.0)
        json.dump(GAIN.tolist(), open(gu, 'w'))
    if a.gain_fix:
        GAIN = np.array(json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'gain_used_v5.json'))))
    if a.speed:
        SPEED = [float(x) for x in a.speed.split(',')]
        assert len(SPEED) == 8
    if a.vel_fix:
        VEL = np.array(json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'vel_used_v5.json'))))
    if a.vel:
        VEL = vel_update(a.vel, os.path.join(os.path.dirname(os.path.abspath(a.out)), 'vel_used_v5.json'), a.ref_stats)
    if a.bright:
        bl = json.load(open(a.bright))
        t = np.array(bl['t']) + 1 / 6.0
        tt = np.arange(0, T_OUT, 1 / 3.0) + 1 / 6.0

        def both(v):
            v = np.array(v)
            return np.where(tt >= T_IN, 0.5 * (np.interp(tt, t, v) + np.interp(tt + T_LOOP, t, v)), np.interp(tt, t, v))
        m = np.clip(both(bl['yavg_edit']) / 255.0, 0.03, 0.97)
        r = both(bl['yavg_ref']) / np.maximum(both(bl['yavg_edit']), 1.0)
        ex = a.bright_exp                         # 1 = wie Lauf 2 (v5); > 1: stärker (Gamma wirkt schwächer als im Mittelwert-Modell)
        g = np.clip((np.log(m) / np.log(np.clip(r * m, 0.02, 0.98))) ** ex, 0.75 if ex == 1 else 0.7, 1.4 if ex == 1 else 1.6)
        bu = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'bright_used_v5.json')
        old = np.array(json.load(open(bu))) if os.path.exists(bu) else np.ones(len(g))
        BRIGHT = np.clip(g * old[:len(g)], 0.5, 2.2)
        json.dump(BRIGHT.tolist(), open(bu, 'w'))
    lib, pid, p = build(a)
    print('Projekt', pid)
    if not a.no_render:
        print(B.render(lib, pid, p, a.out))
