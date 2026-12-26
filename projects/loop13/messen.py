"""python3 messen.py VORLAGE.mp4 [ref_look.json] – misst je Bild Helligkeit und Farbstärke, je Slot Tonwerte und Teiltonung,
dazu den Verlauf am Ende (486–521)."""
import json, subprocess, sys
import cv2
import numpy as np
from look import lab, quant

N = 524


def bilder(pfad, n=N, groesse=None, start=0):
    vf = 'fps=30:start_time=0' + (f',scale={groesse}:{groesse}:flags=area' if groesse else '')
    g = groesse or 576
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', pfad, '-vf', vf, '-frames:v', str(start + n), '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'],
                       stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, g, g, 3)[start:]


def maske(n):
    """1 = zählt; Zeichen der Vorlage (TikTok oben links / unten rechts, Name Mitte rechts) ausgenommen"""
    m = np.ones((n, n), np.float32)
    s = n / 576
    for x0, y0, x1, y1 in ((0, 0, 140, 102), (440, 470, 576, 576), (384, 408, 460, 430)):
        m[int(y0 * s):int(np.ceil(y1 * s)), int(x0 * s):int(np.ceil(x1 * s))] = 0
    return m


RUHIG = {'S1': (38, 56), 'S2': (65, 73), 'S3': (79, 102), 'S4': (107, 118), 'S5': (122, 131), 'S6': (135, 146), 'S7': (149, 157), 'S8': (167, 173),
         'S9': (179, 200), 'S10': (205, 216), 'S11': (219, 230), 'S12': (234, 243), 'S13': (248, 257)}
LB = [0, 5, 10, 16, 24, 34, 46, 60, 76, 90, 100]


def main():
    F = bilder(sys.argv[1])
    m = maske(576) > 0
    grau = np.array([float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[m].mean()) for f in F])
    chroma = []
    for f in F:
        l = lab(f.astype(np.float32) / 255)[m]
        h = l[:, 0] > 12
        chroma.append(float(np.hypot(l[h, 1], l[h, 2]).mean()) if h.sum() > 800 else -1.0)
    slots, alle = {}, []
    for k, (a, b) in RUHIG.items():
        X = np.concatenate([lab(F[i].astype(np.float32) / 255)[m] for i in range(a, b, 2)])
        slots[k] = {'q': quant(X[:, 0]).round(2).tolist(), 'X': X[::7]}
        alle.append(X[::7])
    alle = np.concatenate(alle)

    def ton(X, basis=None):
        A, B = [], []
        for i, c in enumerate(LB):
            lo = (LB[i - 1] + c) / 2 if i else -1
            hi = (LB[i + 1] + c) / 2 if i + 1 < len(LB) else 101
            s = (X[:, 0] >= lo) & (X[:, 0] < hi)
            n = int(s.sum())
            a, b = (float(X[s, 1].mean()), float(X[s, 2].mean())) if n else (0., 0.)
            if basis:
                w = n / (n + 1500)
                a, b = w * a + (1 - w) * basis['a'][i], w * b + (1 - w) * basis['b'][i]
            A.append(round(a, 2)); B.append(round(b, 2))
        return {'L': LB, 'a': A, 'b': B}
    ges = ton(alle)
    for k in slots:
        slots[k]['ton'] = ton(slots[k].pop('X'), ges)
    # Farbstärke je Bild relativ zum Slot (0 = grau: Intro, Ausläufer vor manchen Schnitten, erste Hälfte S10)
    tl = json.load(open('timeline.json'))
    grenzen = sorted([(s[r], s['id']) for s in tl['slots'] for r in ('runde1', 'runde2')]) + [(tl['ende'], None)]
    sat = np.ones(N)
    for (a, k), (b, _) in zip(grenzen, grenzen[1:]):
        c = np.array(chroma[a:b])
        x0, x1 = RUHIG[k]
        r = np.array(chroma[x0:x1])
        soll = np.percentile(r[r >= 0], 75)
        for i in range(a, b):
            if chroma[i] >= 0:
                sat[i] = np.clip(chroma[i] / soll, 0, 1.15)
            elif i > a:
                sat[i] = sat[i - 1]
    sat[:35] = 0
    end = []
    for i in range(486, 522):
        p = np.median(F[i][:, 150:400].astype(np.float32), 1)
        p = cv2.GaussianBlur(p[:, None], (1, 31), 0)[:, 0]
        end.append(p[np.linspace(0, 575, 13).astype(int)].round(1).tolist())
    json.dump({'grau': grau.round(2).tolist(), 'sat': sat.round(3).tolist(), 'ton_gesamt': ges, 'slots': slots, 'ende': end},
              open(sys.argv[2] if len(sys.argv) > 2 else 'ref_look.json', 'w'))
    print('Farbstärke R1', ' '.join(f'{v:.1f}' for v in sat[36:261:6]))
    print('Teiltonung', ges)


if __name__ == '__main__':
    main()
