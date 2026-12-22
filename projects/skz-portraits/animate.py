"""Bewegung der Porträts wie in der Vorlage: Die Vorlage zeigt KI-belebte Porträts (Kopf dreht/neigt sich leicht,
Mimik ändert sich, ca. 1 px je Bild). Hier wird genau diese Bewegung je Platz übertragen:

1. Kopfbewegung und Mimik der Frau auf Platz i Bild für Bild messen (LivePortrait-Bewegungsnetz, ONNX).
2. Das Foto des Mitglieds damit neu stellen (LivePortrait-Generator, relativ zum ersten Bild, mit Stitching).
3. Nur die Bewegung nehmen: optischer Fluss vom neu gestellten Bild zur Rekonstruktion des Fotos, damit wird das
   hochaufgelöste Original-Foto verbogen (Gesicht bleibt das echte Foto, keine KI-Haut, keine 512-px-Unschärfe).

AI-Modelle: live_portrait_{feature_extractor,motion_extractor,generator,stitcher}.onnx (FaceFusion-Assets, GitHub).
python3 animate.py CACHE VORLAGE.mp4 LP_DIR [--only id,…]  → CACHE/<id>_flow.npy (Bilder × 512 × 512 × 2, float16)
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
YUNET = os.path.join(ROOT, 'edit-toolkit', 'models', 'face_detection_yunet_2023mar.onnx')
FPS = 30
RW, RH = 1024, 576
CROP_SCALE = 2.3        # wie LivePortrait: Kopf mit Haaren und Hals im Ausschnitt
CROP_UP = 0.06          # Ausschnitt etwas nach oben (Haare)


class LP:
    def __init__(self, d):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        mk = lambda n: ort.InferenceSession(os.path.join(d, 'live_portrait_%s.onnx' % n), so, providers=['CPUExecutionProvider'])
        self.fe, self.me, self.gen, self.st = mk('feature_extractor'), mk('motion_extractor'), mk('generator'), mk('stitcher')

    @staticmethod
    def blob(rgb256):
        return rgb256.transpose(2, 0, 1)[None].astype(np.float32)

    def motion(self, rgb256):
        p, y, r, s, t, e, mp = self.me.run(None, {'input': self.blob(rgb256)})
        return dict(pitch=float(np.ravel(p)[0]), yaw=float(np.ravel(y)[0]), roll=float(np.ravel(r)[0]),
                    scale=float(np.ravel(s)[0]), t=np.ravel(t).astype(np.float64), exp=e[0].astype(np.float64),
                    mp=mp[0].astype(np.float64))

    def features(self, rgb256):
        return self.fe.run(None, {'input': self.blob(rgb256)})[0]

    def generate(self, feat, src, dst):
        o = self.gen.run(None, {'feature_volume': feat, 'source': src[None].astype(np.float32),
                                'target': dst[None].astype(np.float32)})[0][0]
        return np.clip(o.transpose(1, 2, 0), 0, 1)

    def stitch(self, src, dst):
        return self.st.run(None, {'source': src[None].astype(np.float32), 'target': dst[None].astype(np.float32)})[0][0].astype(np.float64)


def rot(pitch, yaw, roll):
    """Zeilen-Konvention wie LivePortrait: x @ rot"""
    return Rotation.from_euler('xyz', [pitch, yaw, roll], degrees=True).as_matrix().T


def kp(mp, R, exp, scale, t):
    x = scale * (mp @ R + exp)
    x[:, :2] += t[:2]
    return x


def crop_affine(cx, cy, side, out):
    s = out / side
    return np.array([[s, 0, out / 2 - cx * s], [0, s, out / 2 - cy * s]], np.float32)


def face_box(img_bgr):
    h, w = img_bgr.shape[:2]
    det = cv2.FaceDetectorYN.create(YUNET, '', (w, h), 0.5)
    _, f = det.detect(img_bgr)
    return None if f is None else max(f, key=lambda r: r[2] * r[3])[:4]


def crop_from_box(box):
    x, y, w, h = box
    side = CROP_SCALE * max(w, h)
    return x + w / 2, y + h / 2 - CROP_UP * side, side


def read_ref(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=%d:start_time=0' % FPS, '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8)
    return a[:len(a) // (RW * RH) * (RW * RH)].reshape(-1, RH, RW)


def driving(lp, frames, fade, smooth=1.5):
    """Bewegung der Vorlage auf einem Platz: fester Ausschnitt (Kamera steht), Helligkeit je Bild normiert"""
    t0, t1, t2, t3 = fade
    k0, k3 = int(t0 * FPS), int(np.ceil(t3 * FPS))
    km = int((t1 + t2) / 2 * FPS)
    box = face_box(cv2.cvtColor(frames[km], cv2.COLOR_GRAY2BGR))
    cx, cy, side = crop_from_box(box)
    A = crop_affine(cx, cy, side, 256)
    ms = []
    for k in range(k0, k3 + 1):
        g = cv2.warpAffine(frames[k], A, (256, 256), flags=cv2.INTER_AREA, borderValue=0).astype(np.float32)
        g = np.clip((g - 16) / max(np.percentile(g, 99.5) - 16, 8), 0, 1)       # Einblenden ausgleichen
        ms.append(lp.motion(np.repeat(g[..., None], 3, 2)))
    # erstes verlässliches Bild = Deckkraft ≥ 40 %: davor dieselbe Stellung (unsichtbar)
    kd = int((t0 + 0.4 * (t1 - t0)) * FPS) - k0
    for k in range(kd):
        ms[k] = ms[kd]
    ke = int((t2 + 0.6 * (t3 - t2)) * FPS) - k0
    for k in range(ke + 1, len(ms)):
        ms[k] = ms[ke]
    keys = ['pitch', 'yaw', 'roll', 'scale']
    arr = {key: gaussian_filter1d(np.array([m[key] for m in ms]), smooth) for key in keys}
    arr['t'] = gaussian_filter1d(np.array([m['t'] for m in ms]), smooth, axis=0)
    arr['exp'] = gaussian_filter1d(np.array([m['exp'] for m in ms]), smooth, axis=0)
    return k0, arr, (cx, cy, side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache')
    ap.add_argument('ref')
    ap.add_argument('lp')
    ap.add_argument('--only', default=None)
    ap.add_argument('--exp', type=float, default=1.0, help='Anteil der Mimik-Übertragung')
    ap.add_argument('--step', type=int, default=2, help='nur jedes n-te Bild erzeugen, dazwischen Fluss linear')
    a = ap.parse_args()
    conf = json.load(open(os.path.join(HERE, 'members.json')))
    tl = json.load(open(os.path.join(HERE, 'timeline.json')))
    faces = json.load(open(os.path.join(a.cache, 'faces.json')))
    lp = LP(a.lp)
    frames = read_ref(a.ref)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST + 2)
    info = {}
    pinfo = os.path.join(a.cache, 'anim.json')
    if os.path.exists(pinfo):
        info = json.load(open(pinfo))
    for i, m in enumerate(conf['members']):
        mid = m['id']
        if a.only and mid not in a.only.split(','):
            continue
        k0, drv, rc = driving(lp, frames, tl['fade'][i])
        img = cv2.imread(os.path.join(a.cache, mid + '.png'))
        from render import member_alpha
        al = member_alpha(a.cache, m)
        comp = (img.astype(np.float32) / 255 * al[..., None])[..., ::-1]           # RGB auf Schwarz wie die Vorlage
        cx, cy, side = crop_from_box(faces[mid]['box'])
        s256 = cv2.warpAffine(comp, crop_affine(cx, cy, side, 256), (256, 256), flags=cv2.INTER_AREA)
        feat = lp.features(s256)
        ms = lp.motion(s256)
        Rs = rot(ms['pitch'], ms['yaw'], ms['roll'])
        xs = kp(ms['mp'], Rs, ms['exp'], ms['scale'], ms['t'])
        R0 = rot(drv['pitch'][0], drv['yaw'][0], drv['roll'][0])
        n = len(drv['pitch'])
        g0 = lp.generate(feat, xs, lp.stitch(xs, xs))
        G0 = (cv2.cvtColor(g0, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
        flows = np.zeros((n, 512, 512, 2), np.float16)
        mags = []
        ks = list(range(0, n, a.step))
        if ks[-1] != n - 1:
            ks.append(n - 1)
        for k in ks:
            Rd = rot(drv['pitch'][k], drv['yaw'][k], drv['roll'][k])
            Rn = Rd @ R0.T @ Rs
            en = ms['exp'] + a.exp * (drv['exp'][k] - drv['exp'][0])
            sn = ms['scale'] * drv['scale'][k] / drv['scale'][0]
            tn = ms['t'] + (drv['t'][k] - drv['t'][0])
            xd = lp.stitch(xs, kp(ms['mp'], Rn, en, sn, tn))
            gk = lp.generate(feat, xs, xd)
            Gk = (cv2.cvtColor(gk, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
            fl = dis.calc(Gk, G0, None)                 # Gk(p) ≈ G0(p + fl(p))
            fl = cv2.GaussianBlur(fl, (0, 0), 2.0)
            flows[k] = fl
            if k % 20 < a.step:
                cv2.imwrite(os.path.join(a.cache, '%s_lp_%03d.jpg' % (mid, k)), (np.hstack([g0, gk])[..., ::-1] * 255).astype(np.uint8))
        for j0, j1 in zip(ks[:-1], ks[1:]):
            for k in range(j0 + 1, j1):
                w = (k - j0) / (j1 - j0)
                flows[k] = ((1 - w) * flows[j0].astype(np.float32) + w * flows[j1].astype(np.float32)).astype(np.float16)
        mags = [float(np.percentile(np.linalg.norm(flows[k].astype(np.float32), axis=2)[G0 > 20], 95)) for k in range(n)]
        np.save(os.path.join(a.cache, mid + '_flow.npy'), flows)
        info[mid] = {'k0': k0, 'crop': [float(cx), float(cy), float(side)], 'ref_crop': [float(v) for v in rc], 'n': n,
                     'yaw': [float(v) for v in drv['yaw'] - drv['yaw'][0]], 'pitch': [float(v) for v in drv['pitch'] - drv['pitch'][0]],
                     'roll': [float(v) for v in drv['roll'] - drv['roll'][0]], 'flow_p95': mags}
        json.dump(info, open(pinfo, 'w'))
        print('%s: %d Bilder ab %.2f s, Kopf Gieren %.1f…%.1f°, Nicken %.1f…%.1f°, Fluss p95 max %.1f px (512er)'
              % (mid, n, k0 / FPS, min(info[mid]['yaw']), max(info[mid]['yaw']), min(info[mid]['pitch']), max(info[mid]['pitch']), max(mags)), flush=True)


if __name__ == '__main__':
    main()
