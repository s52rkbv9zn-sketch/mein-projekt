"""Selbstkontrolle des fertigen Edits.

    python3 check.py EDIT.mp4 OUT_ORDNER

Prueft: Format (1080x1920, 60 fps, Bitrate, AAC), Quellen-Vielfalt, Schnitte im Video gegen die Schlaege,
Schnittdichte und Weiss-Blitze je Abschnitt, Schwarz/Weiss-Werte (signalstats), Gesicht gross und im
sicheren Bereich (nicht rechte 15 %, nicht untere 20 %). Schreibt kontakt.jpg und pruefung.json.
"""
import json, os, re, subprocess, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit'))
from shots import shots, BEATS, FPS
from sources import SOURCES

W, H = 1080, 1920


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,codec_name,width,height,r_frame_rate,bit_rate,sample_rate:format=duration,bit_rate',
                        '-of', 'json', path], capture_output=True, text=True)
    return json.loads(r.stdout)


def frames_gray(path, size=(180, 320)):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'scale={size[0]}:{size[1]}:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, size[1], size[0]).astype(np.float32)


def signalstats(path):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'signalstats,metadata=print:file=-', '-f', 'null', '-'], capture_output=True, text=True)
    vals = {'YMIN': [], 'YMAX': [], 'YAVG': [], 'YLOW': [], 'YHIGH': []}
    for line in r.stdout.splitlines():
        m = re.search(r'lavfi\.signalstats\.(YMIN|YMAX|YAVG|YLOW|YHIGH)=([\d.]+)', line)
        if m:
            vals[m.group(1)].append(float(m.group(2)))
    return {k: np.array(v) for k, v in vals.items()}


def detect_cuts(g, shots_):
    """Bildwechsel finden: Restfehler nach Bewegungsausgleich (optischer Fluss) zwischen Bild k-1 und k.
    Bewegung im Shot (Tanz, Zoom) wird ausgeglichen, ein neuer Shot nicht (gemessen: Schnitte >= 56, Bewegung <= 32).
    Spruenge in den ersten 6 Bildern nach einem Schnitt mit Blitz/Glitch sind das Ende des Effekts, kein Schnitt."""
    sm = np.stack([cv2.resize(f, (90, 160), interpolation=cv2.INTER_AREA) for f in g])
    gy, gx = np.mgrid[0:160, 0:90].astype(np.float32)
    d = np.zeros(len(sm) - 1, np.float32)
    for k in range(1, len(sm)):
        a, b = sm[k - 1], sm[k]
        fl = cv2.calcOpticalFlowFarneback(b.astype(np.uint8), a.astype(np.uint8), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        w = cv2.remap(a, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d[k - 1] = np.abs(w - b).mean()
    cand = [k for k in range(1, len(sm)) if d[k - 1] >= 45 and d[k - 1] >= d[max(0, k - 3):k + 2].max()]
    fx_win = {}
    for s in shots_:
        if s['idx'] and ({'flash', 'glitch'} & set(s['fx'])):
            for k in range(s['f0'] + 1, s['f0'] + 7):
                fx_win[k] = s['idx'] + 1
    cuts = [k for k in cand if k not in fx_win]
    effekt = [k for k in cand if k in fx_win]
    return cuts, effekt, d


def main():
    path, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rep = {}
    SH = shots()
    # 1) Format
    p = probe(path)
    v = [s for s in p['streams'] if s['codec_type'] == 'video'][0]
    a = [s for s in p['streams'] if s['codec_type'] == 'audio']
    rep['format'] = dict(groesse=f"{v['width']}x{v['height']}", fps=v['r_frame_rate'], codec=v['codec_name'],
                         video_mbit=round(int(v.get('bit_rate', p['format']['bit_rate'])) / 1e6, 1),
                         audio=a[0]['codec_name'] if a else None, dauer=round(float(p['format']['duration']), 2))
    # 2) Quellen
    srcs = [s['src'] for s in SH]
    rep['quellen'] = dict(einstellungen=len(set(srcs)), dateien=len({SOURCES[s][0] for s in srcs}),
                          nie_doppelt_hintereinander=all(x != y for x, y in zip(srcs[:-1], srcs[1:])))
    # 3) Schnitte gegen Schlaege
    g = frames_gray(path)
    cuts, effekt, d = detect_cuts(g, SH)
    grid = sorted(set(BEATS['beats'] + BEATS['halfbeats'] + BEATS['kicks']))
    planned = [s['f0'] for s in SH[1:]]
    res = []
    for k in cuts:
        t = k / FPS
        tb = min(grid, key=lambda x: abs(x - t))
        off = k - int(tb * FPS)                                  # Schnittbild = floor(t * 60)
        res.append(dict(bild=k, zeit=round(t, 3), schlag=tb, versatz_bilder=off))
    rep['schnitte'] = dict(erkannt=len(cuts), geplant=len(planned), effekt_enden=len(effekt),
                           auf_schlag=sum(1 for r in res if abs(r['versatz_bilder']) <= 1),
                           daneben=[r for r in res if abs(r['versatz_bilder']) > 1],
                           geplant_nicht_erkannt=[f for f in planned if not any(abs(f - k) <= 1 for k in cuts)])
    # 4) Helligkeit
    st = signalstats(path)
    flash = np.where(st['YAVG'] > 200)[0]
    to_rgb = lambda y: max(0.0, (y - 16) * 255 / 219)
    rep['helligkeit'] = dict(YMIN_min=float(st['YMIN'].min()), YMAX_max=float(st['YMAX'].max()), YAVG_max=float(st['YAVG'].max()),
                             YAVG_mittel=round(float(st['YAVG'].mean()), 1),
                             YLOW_median=float(np.median(st['YLOW'])), YHIGH_median=float(np.median(st['YHIGH'])),
                             schwarz_rgb=round(to_rgb(float(np.median(st['YLOW']))), 1), weiss_rgb=round(min(255, to_rgb(float(np.median(st['YMAX'])))), 1),
                             bilder_mit_echtem_schwarz=f"{int((st['YMIN'] <= 17).sum())}/{len(st['YMIN'])}",
                             bilder_mit_vollem_weiss=f"{int((st['YMAX'] >= 234).sum())}/{len(st['YMAX'])}",
                             blitzbilder=len(flash))
    # 5) Abschnitte: Schnittdichte und Blitze
    secs = [('Intro', 0, SH[1]['cut']), ('1. Haelfte', 0, 5.103), ('2. Haelfte', 5.103, 10.217), ('Drop', BEATS['beats'][12], 10.217)]
    fl_starts = [int(k) for k in flash if k == 0 or (k - 1) not in set(flash)]
    rep['abschnitte'] = {}
    for name, t0, t1 in secs:
        a0, a1 = int(t0 * FPS), int(t1 * FPS)
        nc = sum(1 for k in cuts if a0 <= k < a1)
        nf = sum(1 for k in fl_starts if a0 <= k < a1)
        dy = st['YAVG'][int(t0 * FPS):int(t1 * FPS)]
        rep['abschnitte'][name] = dict(schnitte=nc, schnitte_je_s=round(nc / (t1 - t0), 2), blitze=nf,
                                       bildaenderung=round(float(d[int(t0 * FPS):int(t1 * FPS) - 1].mean()), 1),
                                       helligkeit_max=round(float(dy.max()), 1))
    # 6) Gesicht im fertigen Bild (Mitte jedes Shots)
    from face_track import FaceTracker
    ft = FaceTracker(0.5)
    cap = cv2.VideoCapture(path)
    faces = []
    for s in SH:
        k = (s['f0'] + s['f1']) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = cap.read()
        if not ok:
            continue
        fs = ft.detect(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if fs:
            cx, cy, fw, fh, sc = max(fs, key=lambda z: z[3])
            faces.append(dict(shot=s['idx'] + 1, x=round(cx / W, 2), y=round(cy / H, 2), hoehe=round(fh / H, 2),
                              im_sicheren_bereich=bool(cx + fw / 2 < 0.85 * W and cy + fh / 2 < 0.8 * H)))
        else:
            faces.append(dict(shot=s['idx'] + 1, x=None))
    found = [f for f in faces if f['x'] is not None]
    rep['motiv'] = dict(gesicht_gefunden=f'{len(found)}/{len(SH)}', gesichtshoehe_median=float(np.median([f['hoehe'] for f in found])) if found else None,
                        gesichtshoehe_min=min(f['hoehe'] for f in found) if found else None,
                        ausserhalb_sicher=[f['shot'] for f in found if not f['im_sicheren_bereich']], je_shot=faces)
    # Kontaktbogen: erstes, mittleres Bild jedes Shots
    tiles = []
    for s in SH:
        for k in (s['f0'] + (3 if 'flash' in s['fx'] else 0), (s['f0'] + s['f1']) // 2):
            k = min(k, s['f1'] - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, im = cap.read()
            im = cv2.resize(im, (180, 320), interpolation=cv2.INTER_AREA)
            cv2.line(im, (153, 0), (153, 320), (0, 200, 255), 1)
            cv2.line(im, (0, 256), (180, 256), (0, 200, 255), 1)
            cv2.putText(im, f"{k / FPS:.2f}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            tiles.append(im)
    while len(tiles) % 11:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 11], 1) for i in range(0, len(tiles), 11)], 0)
    cv2.imwrite(os.path.join(out, 'kontakt.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(rep, open(os.path.join(out, 'pruefung.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != 'motiv'}, indent=1, default=float))
    print('motiv', {k: v for k, v in rep['motiv'].items() if k != 'je_shot'})


if __name__ == '__main__':
    main()
