"""Abnahme v4: Länge, Ton (Korrelation, Knack am Ende), YAVG/YDIF je 0,33 s gegen die Vorlage, Kontaktbogen 6 fps,
Kopf-Check. Aufruf: python3 pruefe_v4.py VORLAGE EDIT AUSGABEORDNER"""
import json, os, subprocess, sys
import numpy as np
from messen import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit'))
END_REF = 11.167                 # danach zeigt die Vorlage ihre Endkarte (nicht übernommen)


def duration(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type,duration,sample_rate,pix_fmt,width,height,r_frame_rate,codec_name',
                        '-of', 'json', p], capture_output=True, text=True)
    return json.loads(r.stdout)


def pcm(p, sr=48000):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def audio_check(ref, edit, sr=48000):
    a, b = pcm(ref, sr), pcm(edit, sr)
    # AAC-Vorlauf: Versatz bis ±50 ms suchen
    best = (-2, 0)
    n = min(len(a), len(b)) - 4800
    for lag in range(-2400, 2401, 4):
        x = a[max(0, lag): max(0, lag) + n - 2400]
        y = b[max(0, -lag): max(0, -lag) + n - 2400]
        c = float(np.corrcoef(x, y)[0, 1])
        if c > best[0]:
            best = (c, lag)
    lag = best[1]
    x = a[max(0, lag):]
    y = b[max(0, -lag):]
    m = min(len(x), len(y))
    per_s = [float(np.corrcoef(x[i:i + sr], y[i:i + sr])[0, 1]) for i in range(0, m - sr // 2, sr)
             if np.std(x[i:i + sr]) > 1e-4]
    tail = b[-int(0.02 * sr):]
    return {'korrelation': best[0], 'versatz_ms': 1000.0 * lag / sr, 'min_je_sekunde': min(per_s),
            'laenge_vorlage_s': len(a) / sr, 'laenge_edit_s': len(b) / sr,
            'ende_pegel': float(np.abs(tail).max()), 'ende_sprung': float(np.abs(np.diff(b[-int(0.05 * sr):])).max())}


def table(ref, edit):
    ya, da = stats(ref)
    yb, db = stats(edit)
    n = int(round(END_REF * 30))
    rows = []
    for i in range(0, n, 10):
        j = min(n, i + 10)
        rows.append((i / 30.0, ya[i:j].mean(), yb[i:j].mean(), da[max(1, i):j].mean(), db[max(1, i):j].mean()))
    R = np.array(rows)
    dev_y = np.abs(R[:, 2] - R[:, 1]) / R[:, 1]
    dev_d = np.abs(R[:, 4] - R[:, 3]) / np.maximum(R[:, 3], 1e-6)
    return R, {'YAVG_vorlage': float(ya[:n].mean()), 'YAVG_edit': float(yb[:n].mean()),
               'YDIF_vorlage': float(da[1:n].mean()), 'YDIF_edit': float(db[1:n].mean()),
               'mittl_abw_YAVG_bloecke': float(dev_y.mean()), 'mittl_abw_YDIF_bloecke': float(dev_d.mean()),
               'YAVG_edit_ende': float(yb[n:].mean()) if len(yb) > n else None}


def sheet(ref, edit, out, fps=6, w=150):
    vf = 'fps=%d,scale=%d:%d,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text=%%{pts}:fontcolor=yellow:fontsize=14:x=3:y=3' % (fps, w, w)
    tmp = []
    for k, p in enumerate((ref, edit)):
        d = out + '_%d' % k
        os.makedirs(d, exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', p, '-vf', vf, os.path.join(d, 'f_%03d.png')], check=True)
        tmp.append(sorted(os.listdir(d)))
    n = max(len(t) for t in tmp)
    import cv2
    rows = []
    per = 12
    for r0 in range(0, n, per):
        for k in range(2):
            row = []
            for i in range(r0, r0 + per):
                f = os.path.join(out + '_%d' % k, tmp[k][i]) if i < len(tmp[k]) else None
                img = cv2.imread(f) if f else np.zeros((w, w, 3), np.uint8)
                row.append(img)
            rows.append(np.hstack(row))
        rows.append(np.full((6, per * w, 3), 255, np.uint8))
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def heads(edit, S=540):
    from face_track import FaceTracker
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', edit, '-vf', 'fps=30,scale=%d:%d' % (S, S), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
    ft = FaceTracker(score=0.6)
    res = []
    for i in range(0, len(fr), 3):
        d = ft.detect(fr[i])
        if d:
            cx, cy, w, h, sc = max(d, key=lambda z: z[2] * z[3])
            res.append((i / 30.0, h / S, (cy - h / 2) / S))
    return np.array(res)


if __name__ == '__main__':
    ref, edit, od = sys.argv[1:4]
    os.makedirs(od, exist_ok=True)
    info = duration(edit)
    au = audio_check(ref, edit)
    R, summ = table(ref, edit)
    hd = heads(edit)
    lines = ['Länge: %.3f s' % float(info['format']['duration'])]
    for st in info['streams']:
        lines.append('  %s %s %s %s %s %s' % (st.get('codec_type'), st.get('codec_name'), st.get('width', ''), st.get('height', ''),
                                              st.get('r_frame_rate', ''), st.get('pix_fmt', st.get('sample_rate', ''))))
    lines.append('Ton: Korrelation %.4f (Versatz %.1f ms), schlechteste Sekunde %.4f, Länge %.3f/%.3f s, Ende Pegel %.4f, größter Sprung %.4f'
                 % (au['korrelation'], au['versatz_ms'], au['min_je_sekunde'], au['laenge_vorlage_s'], au['laenge_edit_s'],
                    au['ende_pegel'], au['ende_sprung']))
    lines.append('0–11,17 s: YAVG %.1f (Vorlage %.1f), YDIF %.2f (Vorlage %.2f); mittlere Abweichung je Block: YAVG %.0f %%, YDIF %.0f %%'
                 % (summ['YAVG_edit'], summ['YAVG_vorlage'], summ['YDIF_edit'], summ['YDIF_vorlage'],
                    100 * summ['mittl_abw_YAVG_bloecke'], 100 * summ['mittl_abw_YDIF_bloecke']))
    lines.append('   t   YAVG V/E     YDIF V/E')
    for t, a, b, c, d in R:
        lines.append('%5.2f  %5.0f %5.0f   %5.1f %5.1f' % (t, a, b, c, d))
    if len(hd):
        lines.append('Gesicht: Höhe %d–%d %% (Median %d %%), Box-Oberkante min %.2f, Bilder mit Box-Oberkante < 0,03: %d von %d'
                     % (100 * hd[:, 1].min(), 100 * hd[:, 1].max(), 100 * np.median(hd[:, 1]), hd[:, 2].min(),
                        int((hd[:, 2] < 0.03).sum()), len(hd)))
        low = hd[hd[:, 2] < 0.03]
        if len(low):
            lines.append('  knapp: ' + ' '.join('%.1f' % t for t in low[:, 0]))
    json.dump({'t': R[:, 0].tolist(), 'yavg_ref': R[:, 1].tolist(), 'yavg_edit': R[:, 2].tolist(), 'ydif_ref': R[:, 3].tolist(),
               'ydif_edit': R[:, 4].tolist()}, open(os.path.join(od, 'bloecke.json'), 'w'))
    sheet(ref, edit, os.path.join(od, 'kontakt_6fps.jpg'))
    txt = '\n'.join(lines)
    open(os.path.join(od, 'abnahme.txt'), 'w').write(txt + '\n')
    print(txt)
