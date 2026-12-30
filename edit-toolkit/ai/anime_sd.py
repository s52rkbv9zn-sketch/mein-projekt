"""Foto → echtes Anime-Bild: Bild-zu-Bild mit dem Anime-Malmodell Anything V3 (Stable Diffusion 1.5, ONNX) plus
ControlNet (Kanten), ohne PyTorch. Kanten des Fotos halten Pose, Kleidung und Aufbau fest, das Modell malt neu.

    from anime_sd import Anime
    a = Anime(); out = a.male(img_bgr, 'prompt', staerke=.6, control=.8, seed=1)
Modelle in $SD_ANIME (fetch_models.sh anime). Rechenzeit je Schritt ca. 15 s bei 512×768 (4 Kerne).
"""
import gzip, os, re, time
import cv2
import numpy as np
import onnx
from onnx import helper as H, TensorProto as T
import onnxruntime as ort

NEG = ('nsfw, nude, shirtless, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, '
       'worst quality, low quality, jpeg artifacts, signature, watermark, username, blurry, photo, realistic, 3d, child')


class Tok:
    """CLIP-Zerlegung in Wortstücke (Regeln wie openai/CLIP)"""

    def __init__(self, pfad):
        z = gzip.open(pfad).read().decode('utf-8').split('\n')[1:49152 - 256 - 2 + 1]
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        self.b = dict(zip(bs, map(chr, cs)))
        merges = [tuple(m.split()) for m in z]
        v = list(self.b.values())
        v = v + [x + '</w>' for x in v] + [''.join(m) for m in merges] + ['<|startoftext|>', '<|endoftext|>']
        self.enc = {x: i for i, x in enumerate(v)}
        self.rang = {m: i for i, m in enumerate(merges)}

    def wort(self, w):
        w = list(w[:-1]) + [w[-1] + '</w>']
        while len(w) > 1:
            i = min(range(len(w) - 1), key=lambda i: self.rang.get((w[i], w[i + 1]), 1e9))
            if (w[i], w[i + 1]) not in self.rang:
                break
            w[i:i + 2] = [w[i] + w[i + 1]]
        return [self.enc[x] for x in w]

    def __call__(self, text):
        """Text → 77 Kennzahlen und Gewichte; Betonung mit (wort:1.3)"""
        ids, gew = [], []
        for teil in re.findall(r'\([^()]*:[0-9.]+\)|[^()]+', text.lower()):
            g = 1.
            if teil[0] == '(':
                teil, g = teil[1:-1].rsplit(':', 1)
            for w in re.findall(r"[a-z]+|[0-9]|[^\sa-z0-9]+", teil):
                n = self.wort(''.join(self.b[b] for b in w.encode()))
                ids += n
                gew += [float(g)] * len(n)
        if len(ids) > 75:
            print('Prompt zu lang, gekürzt um', len(ids) - 75, flush=True)
        ids, gew = [49406] + ids[:75] + [49407], [1.] + gew[:75] + [1.]
        f = 77 - len(ids)
        return np.int32([ids + [49407] * f]), np.float32(gew + [1.] * f)


def unet_mit_control(d):
    """hängt 13 Eingänge c0…c12 (ControlNet) an die Sprungverbindungen des UNet"""
    ziel = os.path.join(d, 'unet_control.onnx')
    if os.path.exists(ziel):
        return ziel
    m = onnx.load(os.path.join(d, 'unet.onnx'), load_external_data=False)
    g = m.graph
    mach = {o: n for n in g.node for o in n.output}
    fest = {i.name for i in g.initializer}

    def rang4(n):                                                       # Sprung-Verkettung: axis=1, 2 Eingänge, beide aus Bild-Zweigen
        ax = [a.i for a in n.attribute if a.name == 'axis']
        return n.op_type == 'Concat' and len(n.input) == 2 and ax and ax[0] == 1 and all(
            i in mach and i not in fest and mach[i].op_type in ('Conv', 'Add', 'Resize', 'Div', 'Concat', 'Mul') for i in n.input)
    cc = [n for n in g.node if rang4(n)]
    assert len(cc) == 12, [n.name for n in cc]
    neu = []

    def dazu(vor, eing, k):
        aus = f'{vor}__c{k}'
        neu.append((vor, H.make_node('Add', [vor, f'c{k}'], [aus], name=f'control_{k}')))
        g.input.append(H.make_tensor_value_info(f'c{k}', T.FLOAT, [None, None, None, None]))
        return aus
    cc[0].input[0] = dazu(cc[0].input[0], 0, 12)
    for j, n in enumerate(cc):
        n.input[1] = dazu(n.input[1], 1, 11 - j)
    alle = list(g.node)
    pos = {o: i for i, n in enumerate(alle) for o in n.output}
    for vor, nd in sorted(neu, key=lambda t: -pos[t[0]]):
        alle.insert(pos[vor] + 1, nd)
    del g.node[:]
    g.node.extend(alle)
    onnx.save(m, ziel)
    return ziel


class Anime:
    def __init__(self, d=None, threads=None):
        d = d or os.environ['SD_ANIME']
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads or os.cpu_count()
        o.log_severity_level = 3
        o.enable_cpu_mem_arena = False                                  # sonst wächst der Speicher über 15 GB
        o.enable_mem_pattern = False
        self.d, self.o = d, o
        self.tok = Tok(os.path.join(d, 'bpe.txt.gz'))
        self._unet = self._cn = None
        self._text = {}
        b = np.linspace(.00085 ** .5, .012 ** .5, 1000) ** 2
        ac = np.cumprod(1 - b)
        self.sig = np.sqrt((1 - ac) / ac)

    def S(self, f):
        return ort.InferenceSession(os.path.join(self.d, f), self.o, providers=['CPUExecutionProvider'])

    @property
    def unet(self):
        if self._unet is None:
            unet_mit_control(self.d)
            self._unet = self.S('unet_control.onnx')
        return self._unet

    @property
    def cn(self):
        if self._cn is None:
            self._cn = self.S('control_net_canny.onnx')
        return self._cn

    def text(self, t):
        if t not in self._text:
            ids, g = self.tok(t)
            e = self.S('text_encoder.onnx').run(['last_hidden_state'], {'input_ids': ids})[0]
            z = e * g[None, :, None]
            self._text[t] = (z * (e.mean() / z.mean())).astype(np.float32)
        return self._text[t]

    def encode(self, img):
        x = (img[..., ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        z = self.S('vae_encoder.onnx').run(None, {'sample': np.ascontiguousarray(x)})[0]
        return z * .18215

    def decode(self, z):
        y = self.S('vae_decoder.onnx').run(None, {'latent_sample': (z / .18215).astype(np.float32)})[0][0]
        return np.clip((y.transpose(1, 2, 0)[..., ::-1] + 1) * 127.5 + .5, 0, 255).astype(np.uint8)

    def eps(self, x, t, c, u, hint, cs, cfg):
        out = []
        r = self.cn.run(None, {'x': x, 'hint': hint, 'timesteps': np.int64([round(t)]), 'context': c}) if cs > 0 else None
        for ctx in (c, u):
            f = {'sample': x, 'timestep': np.float32([t]), 'encoder_hidden_states': ctx}
            h, w = x.shape[2:]
            for k in range(13):
                f[f'c{k}'] = r[k] * np.float32(cs) if r else np.zeros((1, 1, 1, 1), np.float32)
            out.append(self.unet.run(None, f)[0])
            if cfg == 1:
                return out[0]
        return out[1] + cfg * (out[0] - out[1])

    def eps_kacheln(self, x, t, c, u, hint, cs, cfg, k):
        """große Bilder: Vorhersage je Kachel (k = Seiten in Latentpunkten), weich überlappt gemittelt (MultiDiffusion)"""
        h, w = x.shape[2:]
        kh, kw = min(k[0], h), min(k[1], w)
        if (kh, kw) == (h, w):
            return self.eps(x, t, c, u, hint, cs, cfg)
        lage = lambda n, m: [0] if n == m else [int(round(v / 8)) * 8 for v in np.linspace(0, n - m, int(np.ceil((n - m) / (m - 16))) + 1)]
        fen = lambda m: np.minimum(np.arange(m) + 1, np.arange(m)[::-1] + 1).clip(1, 12).astype(np.float32)
        W = np.outer(fen(kh), fen(kw))
        s, g = np.zeros_like(x), np.zeros((h, w), np.float32)
        for y in lage(h, kh):
            for xx in lage(w, kw):
                e = self.eps(x[:, :, y:y + kh, xx:xx + kw], t, c, u, hint[:, :, y * 8:(y + kh) * 8, xx * 8:(xx + kw) * 8], cs, cfg)
                s[:, :, y:y + kh, xx:xx + kw] += e * W
                g[y:y + kh, xx:xx + kw] += W
        return s / g

    def male(self, img, prompt, neg=NEG, staerke=.6, control=.8, seed=1, schritte=20, cfg=7., canny=(80, 180), ctrl_bis=1., kanten=None, log=True, kachel=(80, 64)):
        """img: BGR, Seiten Vielfache von 64. DPM++ 2M mit Karras-Abständen."""
        h, w = img.shape[:2]
        assert h % 64 == 0 and w % 64 == 0
        c, u = self.text(prompt), self.text(neg)
        k = kanten if kanten is not None else cv2.Canny(cv2.bilateralFilter(img, 7, 40, 5), *canny)
        hint = np.repeat((k.astype(np.float32) / 255)[None, None], 3, 1)
        s0, s1 = self.sig[0], self.sig[-1]
        r = np.linspace(0, 1, schritte)
        S = np.append((s1 ** (1 / 7) + r * (s0 ** (1 / 7) - s1 ** (1 / 7))) ** 7, 0)
        ab = min(int(schritte * (1 - staerke) + .5), schritte - 1)
        # Karras: Einstieg über den Zeitschritt statt über die Schrittzahl
        ts = lambda s: float(np.interp(np.log(s), np.log(self.sig), np.arange(1000)))
        ab = next(i for i in range(schritte) if ts(S[i]) <= staerke * 999 + 1e-6)
        rng = np.random.default_rng(seed)
        x = self.encode(img) + rng.standard_normal((1, 4, h // 8, w // 8)).astype(np.float32) * S[ab]
        alt = None
        t0 = time.time()
        for i in range(ab, schritte):
            s, sn = S[i], S[i + 1]
            e = self.eps_kacheln((x / np.sqrt(s * s + 1)).astype(np.float32), ts(s), c, u, hint, control if i < ab + ctrl_bis * (schritte - ab) else 0, cfg, kachel)
            d = x - s * e
            if sn == 0:
                x = d
            else:
                l, ln = -np.log(s), -np.log(sn)
                hh = ln - l
                dd = d if alt is None else (1 + 1 / (2 * (l - alt[1]) / hh)) * d - 1 / (2 * (l - alt[1]) / hh) * alt[0]
                x = sn / s * x - np.expm1(-hh) * dd
                alt = (d, l)
            if log:
                print(f'Schritt {i - ab + 1}/{schritte - ab}  {time.time() - t0:.0f} s', flush=True)
        return self.decode(x)
