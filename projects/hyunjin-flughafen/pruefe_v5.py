"""Abnahme v5: wie pruefe_v4 plus Loop-Test (Bild t gegen t+154, 32x32 Graustufen) und Fenster-Check ≤ 15 %.
Aufruf: python3 pruefe_v5.py VORLAGE EDIT ORDNER"""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pruefe_v4 as P4


def gray32(p):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-vf', 'fps=30,scale=32:32', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 1024).astype(float)


def loop_test(p, f0=27, f1=181, off=154):
    f = gray32(p)
    c = np.array([np.corrcoef(f[t], f[t + off])[0, 1] for t in range(f0, f1) if t + off < len(f)])
    return c


if __name__ == '__main__':
    ref, edit, od = sys.argv[1:4]
    os.makedirs(od, exist_ok=True)
    cr, ce = loop_test(ref), loop_test(edit)
    info = P4.duration(edit)
    au = P4.audio_check(ref, edit)
    R, summ = P4.table(ref, edit)
    dy = np.abs(R[:, 2] - R[:, 1]) / R[:, 1]
    dd = np.abs(R[:, 4] - R[:, 3]) / np.maximum(R[:, 3], 1e-6)
    L = ['Länge: %.3f s' % float(info['format']['duration'])]
    for st in info['streams']:
        L.append('  %s %s %s %s %s %s' % (st.get('codec_type'), st.get('codec_name'), st.get('width', ''), st.get('height', ''),
                                          st.get('r_frame_rate', ''), st.get('pix_fmt', st.get('sample_rate', ''))))
    L.append('Loop-Test (Bild t zu t+154, 0,9–6,0 s): Vorlage Ø %.3f (min %.2f), v5 Ø %.3f (min %.2f), v5-Bilder unter 0,95: %d von %d'
             % (cr.mean(), cr.min(), ce.mean(), ce.min(), int((ce < 0.95).sum()), len(ce)))
    L.append('Ton: Korrelation %.4f, schlechteste Sekunde %.4f, Länge %.3f s' % (au['korrelation'], au['min_je_sekunde'], au['laenge_edit_s']))
    L.append('0–11,17 s: YAVG %.1f (Vorlage %.1f), YDIF %.2f (Vorlage %.2f)' % (summ['YAVG_edit'], summ['YAVG_vorlage'],
                                                                                 summ['YDIF_edit'], summ['YDIF_vorlage']))
    L.append('Fenster ≤ 15 %%: Helligkeit %d/%d, Bewegung %d/%d; mittlere Abweichung Helligkeit %.0f %%, Bewegung %.0f %%'
             % ((dy <= 0.15).sum(), len(dy), (dd <= 0.15).sum(), len(dd), 100 * dy.mean(), 100 * dd.mean()))
    L.append('   t   YAVG V/E  Abw    YDIF V/E  Abw')
    for (t, a, b, c, d), e1, e2 in zip(R, dy, dd):
        L.append('%5.2f  %4.0f %4.0f %4.0f%%%s  %5.1f %5.1f %4.0f%%%s' % (t, a, b, 100 * e1, '*' if e1 > 0.15 else ' ', c, d, 100 * e2,
                                                                          '*' if e2 > 0.15 else ''))
    hd = P4.heads(edit)
    if len(hd):
        L.append('Gesicht: Höhe Median %d %%, Box-Oberkante < 0,03 in %d von %d Prüfbildern %s'
                 % (100 * np.median(hd[:, 1]), int((hd[:, 2] < 0.03).sum()), len(hd),
                    ' '.join('%.1f' % t for t in hd[hd[:, 2] < 0.03][:, 0])))
    json.dump({'t': R[:, 0].tolist(), 'yavg_ref': R[:, 1].tolist(), 'yavg_edit': R[:, 2].tolist(), 'ydif_ref': R[:, 3].tolist(),
               'ydif_edit': R[:, 4].tolist(), 'loop_edit': ce.tolist()}, open(os.path.join(od, 'bloecke.json'), 'w'))
    P4.sheet(ref, edit, os.path.join(od, 'kontakt_6fps.jpg'))
    txt = '\n'.join(L)
    open(os.path.join(od, 'abnahme.txt'), 'w').write(txt + '\n')
    print(txt)
