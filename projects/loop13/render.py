"""python3 render.py VORLAGE OUT.mp4 [--timeline timeline.json] [--size 1080] [--von A --bis B] [--selbsttest] [--stumm]

Baut den Edit: je Slot ein eigener Ausschnitt (timeline.json: quelle/start/crop), Look und Helligkeit je Bild aus ref_look.json,
Übergänge aus timeline.json → fx (Funktionen in effekte.py). Ton = Vorlage 0–17,40 s, Ausblende ab 16,20 s.
--selbsttest: setzt statt eigener Clips die ruhigen Bilder der Vorlage selbst ein (nur zum Prüfen der Effekte, 576 px)."""
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import effekte as E
import look as LK
from messen import RUHIG, bilder, maske

HIER = os.path.dirname(os.path.abspath(__file__))
VOR, NACH = 6, 10                                   # Bilder Vorlauf/Nachlauf je Slot (Überblendungen)
cv2.setNumThreads(1)


class Clip:
    """Bilder eines Moments, quadratisch in Ausgabegröße; Index k = Bild seit Slot-Beginn"""
    def __init__(self, quelle, start, crop, n, size, fps=30):
        vor = min(VOR, int(start * fps + 1e-6))
        x, y, a = [int(v) // 2 * 2 for v in crop]
        vf = f'fps={fps}:start_time=0,crop={a}:{a}:{x}:{y},scale={size}:{size}:flags=lanczos+accurate_rnd,format=bgr24'
        r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{start - vor / fps:.4f}', '-i', quelle, '-vf', vf, '-frames:v', str(n + vor + NACH),
                            '-f', 'rawvideo', '-'], stdout=subprocess.PIPE, check=True).stdout
        self.f = np.frombuffer(r, np.uint8).reshape(-1, size, size, 3)
        self.vor = vor
        if len(self.f) < n + vor:
            raise SystemExit(f'{quelle} ab {start}s zu kurz: {len(self.f) - vor} von {n} Bildern')

    def __call__(self, k):
        return self.f[int(np.clip(k + self.vor, 0, len(self.f) - 1))].astype(np.float32) / 255


class Fest:
    """Selbsttest: Bilder der Vorlage, auf die ruhigen Bilder des Slots begrenzt"""
    def __init__(self, F, a, b, k0):
        self.F, self.a, self.b, self.k0 = F, a, b, k0

    def __call__(self, k):
        return self.F[int(np.clip(k + self.k0, self.a, self.b - 1))].astype(np.float32) / 255


class Edit:
    def __init__(self, a):
        self.tl = json.load(open(a.timeline))
        self.ref = json.load(open(os.path.join(HIER, 'ref_look.json')))
        self.size, self.test = a.size, a.selbsttest
        self.S = {s['id']: s for s in self.tl['slots']}
        self.R1 = {k: s['runde1'] for k, s in self.S.items()}
        g = [(s['runde1'], k, 1) for k, s in self.S.items()] + [(s['runde2'], k, 2) for k, s in self.S.items()]
        self.grenzen = sorted(g)
        self.vig = LK.vignette(self.size)
        self.m = cv2.resize(maske(576), (180, 180), interpolation=cv2.INTER_AREA)
        self.clips, self.look = {}, {}
        ids = list(self.S)
        if a.selbsttest:
            F = bilder(a.vorlage, groesse=self.size)
            for k in ids:
                x0, x1 = RUHIG[k]
                if k == 'S1':
                    x0 = 23
                self.clips[k] = (Fest(F, x0, x1, self.R1[k]), None)
            self.clips['S1'] = (Fest(F, 36, 61, 0), Fest(F, 12, 22, 0))
            self.clips['S3'] = (Fest(F, 78, 88, 77), Fest(F, 95, 103, 77))
            self.clips['S9'] = (Fest(F, 178, 186, 176), Fest(F, 199, 202, 176))
            return
        folge = [self.R1[k] for k in ids] + [261]
        for i, k in enumerate(ids):
            s = self.S[k]
            n = folge[i + 1] - folge[i] + 2
            q = s['quelle'] if os.path.isabs(s['quelle']) else os.path.join(os.environ.get('CLIPS', '.'), s['quelle'])
            z = s.get('zweite_stelle') or {}
            c1 = Clip(q, s['start'], s['crop'], n, self.size)
            c2 = None
            if z.get('start') is not None:
                q2 = z.get('quelle') or q
                q2 = q2 if os.path.isabs(q2) else os.path.join(os.environ.get('CLIPS', '.'), q2)
                c2 = Clip(q2, z['start'], z.get('crop') or s['crop'], n, self.size)
            self.clips[k] = (c1, c2)
            self.look[k] = [self._look(c, k, n, s.get('tonwert', .85)) if c else None for c in (c1, c2)]

    def _look(self, c, k, n, stark):
        r = self.ref['slots'][k]
        X = np.concatenate([LK.lab(cv2.resize(c(i), (200, 200), interpolation=cv2.INTER_AREA)).reshape(-1, 3) for i in range(1, n - 1, 3)])
        kurve = LK.tonkurve(LK.quant(X[:, 0]), np.array(r['q']), stark)
        h = X[:, 0] > 10
        return kurve, r['ton'], X[h, 1:].mean(0) if h.any() else np.zeros(2)

    def slotbild(self, k, runde, f):
        """Bild des Slots k zum Zeitpunkt f mit Look; zweite Stelle (S1 Schnitt, S3/S9 Überblendung) eingerechnet"""
        kk = f - (self.tl['versatz_runde2'] if runde == 2 else 0) - self.R1[k]
        c1, c2 = self.clips[k]
        z = self.S[k].get('zweite_stelle')

        def bild(i, kb):
            c = (c1, c2)[i]
            im = c(kb)
            return im if self.test else LK.anwenden(im, *self.look[k][i][:2], mittel=self.look[k][i][2])
        if c2 is None or not z:
            return bild(0, kk)
        if z['art'] == 'schnitt':
            return bild(1 if runde == 1 and f < z['runde1'][0] else 0, kk)
        t0, w = z[f'runde{runde}']
        if f < t0:
            return bild(0, kk)
        if f >= t0 + len(w):
            return bild(1, kk)
        return E.echo_ghost(bild(0, kk), bild(1, kk), w[f - t0])

    def slot_bei(self, f):
        i = max(j for j, g in enumerate(self.grenzen) if g[0] <= f)
        return i

    def bild(self, f):
        n = self.size
        if f >= self.tl['ende']:
            p = np.array(self.ref['ende'][f - self.tl['ende']], np.float32) / 255
            y = np.linspace(0, 12, n)
            v = np.stack([np.interp(y, np.arange(13), p[:, c]) for c in range(3)], 1).astype(np.float32)
            return self._fertig(np.repeat(v[:, None], n, 1), f)
        i = self.slot_bei(f)
        _, k, runde = self.grenzen[i]
        alt = lambda: self.slotbild(self.grenzen[i - 1][1], self.grenzen[i - 1][2], f)
        im = None
        for ziel, b in self.tl['blenden'].items():
            t0, w = b[f'runde{runde}']
            if t0 <= f < t0 + len(w):
                vk = f"S{int(ziel[1:]) - 1}"
                im = E.echo_ghost(self.slotbild(vk, runde, f), self.slotbild(ziel, runde, f), w[f - t0])
        if im is None:
            im = self.slotbild(k, runde, f)
        nach_alt = False
        for name, p in self.tl['fx'].get(str(f), []):
            p = dict(p)
            if name == 'alt':
                im, nach_alt = alt(), True
            elif name == 'motion_blur_v_im':
                h = int(p['y0'] * n)
                im[h:] = E.motion_blur_v(im, p['laenge'])[h:] if p['laenge'] < 60 else cv2.copyMakeBorder(
                    E.motion_blur_v(cv2.copyMakeBorder(im[h:], 0, h, 0, 0, cv2.BORDER_REPLICATE), p['laenge'])[:n - h], 0, 0, 0, 0, cv2.BORDER_REPLICATE)
            elif name == 'slice_mix':
                a = E.motion_blur_h(alt(), p['wisch'])
                h = int(p['wisch_bis'] * n)
                im[:h] = E.motion_blur_h(im, p['wisch'])[:h]
                im = E.slice_glitch(im, p['streifen'], a)
            elif name == 'einlauf_oben':
                nx = self.grenzen[i + 1]
                b = E.motion_blur_v(E.versetzt(self.slotbild(nx[1], nx[2], nx[0] + 1), dy=p['dy'], rand='kante'), p['laenge'])
                y = np.linspace(0, 1, n, dtype=np.float32)[:, None, None]
                w = np.clip((p['y'] + .06 - y) / .12, 0, 1) * p['deck']
                im = im * (1 - w) + b * .62 * w
            elif name == 'mit_altem':
                im = im * p['w'] + E.motion_blur_v(alt(), p['laenge']) * (1 - p['w'])
            elif name == 'unten_dunkel':
                y = np.linspace(0, 1, n, dtype=np.float32)[:, None, None]
                w = np.clip((y - p['y'] + .04) / .08, 0, 1)
                im = im * (1 - w) + E.motion_blur_v(alt(), 200) * .8 * w
            elif name == 'gauss':
                im = cv2.GaussianBlur(im, (0, 0), p['sigma'] * n / 1080)
            elif name in ('wave_glitch', 'block_tear'):
                if p.pop('vorher', None):
                    p['vorher'] = alt()
                im = getattr(E, name)(im, seed=f, **p)
            else:
                im = getattr(E, name)(im, **p)
        return self._fertig(im, f)

    def _fertig(self, im, f):
        if f < self.tl['ende']:
            if not self.test:
                im = im * self.vig
            im = LK.saettigung(im, self.ref['sat'][f]) if not self.test or f < 35 else im
            im = LK.helligkeit(np.clip(im, 0, 1), self.ref['grau'][f], maske=self.m)
            fx = [x[0] for x in self.tl['fx'].get(str(f), [])]
            if fx and 'toenung' not in fx and self.ref['sat'][f] > .3:           # Vorlage färbt nach den Effekten: verwischte Lichter werden mauve, nicht oliv
                im = LK.nachton(im, self.ref['slots'][self.grenzen[self.slot_bei(f)][1]]['ton'], min(1., self.ref['sat'][f]))
        im = E.korn(E.staub(np.clip(im, 0, 1), f), f)
        return (np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vorlage'); ap.add_argument('out')
    ap.add_argument('--timeline', default=os.path.join(HIER, 'timeline.json'))
    ap.add_argument('--size', type=int, default=1080)
    ap.add_argument('--von', type=int, default=0); ap.add_argument('--bis', type=int)
    ap.add_argument('--selbsttest', action='store_true'); ap.add_argument('--stumm', action='store_true')
    a = ap.parse_args()
    ed = Edit(a)
    bis = a.bis or ed.tl['bilder']
    ton = [] if a.stumm else ['-ss', f'{a.von / 30:.4f}', '-i', a.vorlage, '-map', '0:v', '-map', '1:a', '-af',
                              f'atrim=0:{(bis - a.von) / 30:.4f},afade=t=out:st={16.2 - a.von / 30:.4f}:d=1.2', '-c:a', 'aac', '-b:a', '256k', '-ar', '44100']
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{a.size}x{a.size}', '-r', '30', '-i', '-', *ton,
                          '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                          '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        for im in ex.map(ed.bild, range(a.von, bis)):
            p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit('ffmpeg-Fehler')


if __name__ == '__main__':
    main()
