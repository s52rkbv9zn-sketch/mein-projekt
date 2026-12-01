#!/usr/bin/env python3
"""Auswahl der Ausschnitte: alle Fenster der Hyunjin-Bibliothek je Szene der Vorlage 14 bewerten (siehe docs/effekte-katalog.md).

Jede Szene der Vorlage bekommt Kandidaten (Eintrag der Bibliothek, Startzeit) mit Güte q aus: Gesichtsgröße gegen die Vorlage, Vergrößerung
(niedrig aufgelöste TikTok-Clips werden bestraft), Ruhe des Gesichts, Bewegung, Schärfe, nötige Aufhellung. Die endgültige Auswahl
(plan.json) wurde mit diesen Werten und den Vorschaubildern von Hand getroffen: jede der 10 Quellen (h01-h06, B, C, D, M) mindestens
einmal, nie dieselbe Datei in zwei aufeinanderfolgenden Szenen (auch nicht S7->A1 und A9->A1 der Schleife).

    python3 auswahl.py           ->  je Szene die besten Fenster je Eintrag (Zeit, q, Gesichtsgröße, nötige Aufhellung)

Voraussetzungen: lib_measure.npz (measure_lib.py) und ../hyunjin-videostar/srcparams.npz (Gesicht, Schärfe, Helligkeit von B, C, D, M).
"""
import json, os, sys, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
SP_PATH = HERE + '../hyunjin-videostar/srcparams.npz'
# Szenen der Vorlage: Name, erstes Bild, Ende (ausschließlich), Gesichtshöhe (Anteil), Gesichtslage y (Anteil), Helligkeit L
SCENES = [
    ('S1', 0, 22, .297, .24, 59), ('S2', 22, 43, .344, .36, 53), ('S3', 43, 64, .351, .31, 35),
    ('S4a', 64, 85, .168, .32, 19), ('S4b', 85, 105, .09, .22, 33), ('S5', 105, 125, .351, .28, 146),
    ('S6', 125, 146, .420, .38, 72), ('S7', 146, 167, .22, .45, 107),
    ('A1', 167, 185, .234, .19, 16), ('A2', 185, 205, .152, .23, 117), ('A3', 205, 224, .312, .32, 63),
    ('A4', 224, 246, .303, .40, 44), ('A5', 246, 265, .416, .27, 83), ('A6', 265, 284, .549, .41, 131),
    ('A7', 284, 304, .381, .34, 18), ('A8', 304, 318, .381, .35, 110), ('A9', 318, 323, .361, .37, 120),
]
FILES = {'stage_look': 'h03', 'stage_calm': 'h03', 'vlog': 'h02', 'heart': 'h05', 'concert_mic': 'h06', 'crest': 'h05',
         'glasses': 'h05', 'mirror': 'h01', 'kiss': 'h04', 'concert': 'h06', 'hood': 'h04', 'green_pose': 'h04',
         'hood_cap': 'h04', 'green_cam': 'h04', 'grey_hood': 'h04'}
OUT = 1080.0
# Geschmacks-Gewichte (nach Ansicht der Vorschaubilder): Spiegel-Handy verdeckt das Gesicht, Kapuze zu nah, Vlog zu dunkel
PRIOR = {'mirror': .75, 'vlog': .8, 'hood_cap': .5, 'grey_hood': .9, 'green_pose': .95, 'kiss': .9, 'C': .9, 'green_cam': .9, 'hood': .95}
FAMILY = {'kiss': 'gruen', 'green_pose': 'gruen', 'green_cam': 'gruen', 'stage_look': 'buehne', 'stage_calm': 'buehne'}


def load_entries():
    Z = np.load(HERE + 'lib_measure.npz')
    names = sorted({k.split('__')[0] for k in Z.files})
    ent = {}
    for n in names:
        ent[n] = dict(clip=FILES[n], kind='screen', t=Z[n + '__t'], fx=Z[n + '__fx'], fy=Z[n + '__fy'], fh=Z[n + '__fh'],
                      L=Z[n + '__L'], G=Z[n + '__G'], D=Z[n + '__D'], safe=tuple(Z[n + '__safe']), tmin=float(Z[n + '__t'][0]),
                      tmax=float(Z[n + '__t'][-1]) + 1 / 6.0)
    SP = np.load(SP_PATH)
    for k in 'BCDM':
        d = SP[k]
        idx = np.arange(0, len(d), 5)
        ok = d[idx, 3] >= 0.7
        fx = np.where(ok, d[idx, 0], np.nan)
        side = 1024 if k != 'M' else 576
        ent[k] = dict(clip=k, kind='vid', t=idx / 30.0, fx=fx, fy=np.where(ok, d[idx, 1], np.nan), fh=np.where(ok, d[idx, 2], np.nan),
                      L=d[idx, 5], G=d[idx, 4], D=d[idx, 6] * 5, safe=(0, 0, 576, side), tmin=0.0, tmax=len(d) / 30.0)
    for e in ent.values():
        g = e['G'][np.isfinite(e['G'])]
        e['G75'] = float(np.percentile(g, 75)) if len(g) else 1.0
    return ent


def candidates(ent, scene, min_gap=0.0):
    name, a, b, f_t, yf, Lt = scene
    n = b - a
    len_s = n / 30.0
    res = []
    for en, e in ent.items():
        t = e['t']
        x0, y0, x1, y1 = e['safe']
        smax = min(x1 - x0, y1 - y0)
        for i in range(len(t)):
            t0 = t[i]
            if t0 + len_s > e['tmax'] + 1e-6:
                break
            sel = (t >= t0 - 1e-6) & (t <= t0 + len_s + 1e-6)
            if sel.sum() < 1:
                continue
            fx, fy, fh = e['fx'][sel], e['fy'][sel], e['fh'][sel]
            if not np.isfinite(fx).all():
                continue
            fh_m = float(np.median(fh))
            need = fh_m / f_t
            lim = min(np.percentile(2 * np.minimum(fx - x0, x1 - fx), 5), np.percentile((fy - y0) / yf, 5),
                      np.percentile((y1 - fy) / (1 - yf), 5))
            side = float(min(need, smax, lim))
            if side < 0.35 * smax:
                continue
            f_a = fh_m / side
            size_f = float(np.exp(-1.2 * abs(np.log(f_a / f_t))))
            up = OUT / side * (1.0 if e['kind'] == 'screen' else 1.0)
            up_f = 1.0 if up <= 1.6 else max(0.45, 1.6 / up)
            if e['kind'] == 'vid':
                up_f = max(0.45, 1.6 / up)                 # TikTok-Clips sind niedrig aufgelöst
            stab = float(np.exp(-(np.std(fx) + np.std(fy)) / (0.15 * side)))
            mot = 1.0 if en == 'M' else float(np.exp(-max(0.0, float(np.mean(e['D'][sel])) - 14.0) / 16.0))
            sharp_f = float(min(1.3, np.mean(e['G'][sel]) / e['G75']))
            lr = Lt / max(float(np.mean(e['L'][sel])), 1.0)
            light_f = 1.0 if lr <= 1.6 else (1.6 / lr) ** 1.5
            if lr < 0.45:
                light_f *= 0.85
            q = size_f * up_f * stab * mot * sharp_f * light_f * PRIOR.get(en, 1.0)
            if np.isfinite(q) and q > 0:
                res.append(dict(entry=en, clip=e['clip'], t0=float(t0), q=float(q), side=side, fa=f_a, fh=fh_m, up=up,
                                lr=lr, cx=float(np.mean(fx)), cy=float(np.mean(fy))))
    res.sort(key=lambda r: -r['q'])
    return res


if __name__ == '__main__':
    ent = load_entries()
    for sc in SCENES:
        cl = candidates(ent, sc)
        best = {}
        for c in cl:
            best.setdefault(c['entry'], c)
        print('%s (Ziel Gesicht %.2f, y %.2f, L %d, %d Bilder)' % (sc[0], sc[3], sc[4], sc[5], sc[2] - sc[1]))
        for en, c in sorted(best.items(), key=lambda kv: -kv[1]['q'])[:8]:
            print('    %-12s ab %5.2f s  q %.2f  Gesicht %.2f  Aufhellung %.2f  Skalierung %.2f' % (en, c['t0'], c['q'], c['fa'], c['lr'], c['up']))
