"""Fotos vorbereiten: KI-Hochrechnen (Real-ESRGAN), Gesicht messen (YuNet, nur für Lage/Größe/Neigung),
auf einheitliche Gesichtsgröße bringen, KI-Freistellung (RVM).
AI_MODELS=… RVM_MODEL=… python3 prep.py SRC_DIR CACHE   (SRC_DIR enthält bangchan.jpg, leeknow.jpg, …)"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'edit-toolkit', 'ai'))
sys.path.insert(0, os.path.join(ROOT, 'projects', 'pfp-banner'))
FACE_H = 700            # YuNet-Gesichtshöhe nach dem Vorbereiten (Ausgabe braucht ca. 560–620 px)
YUNET = os.path.join(ROOT, 'edit-toolkit', 'models', 'face_detection_yunet_2023mar.onnx')


def face(img):
    h, w = img.shape[:2]
    s = 1024 / max(h, w)
    sm = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    det = cv2.FaceDetectorYN.create(YUNET, '', (sm.shape[1], sm.shape[0]), 0.6)
    _, f = det.detect(sm)
    if f is None:
        return None
    f = max(f, key=lambda r: r[2] * r[3]) / s
    le, re = f[4:6], f[6:8]
    return {'box': [float(v) for v in f[:4]], 'eyes': [float((le[0] + re[0]) / 2), float((le[1] + re[1]) / 2)],
            'roll': float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))), 'score': float(f[14] * s / s)}


def main():
    src, cache = sys.argv[1], sys.argv[2]
    os.makedirs(cache, exist_ok=True)
    conf = json.load(open(os.path.join(HERE, 'members.json')))
    info = {}
    pinfo = os.path.join(cache, 'faces.json')
    if os.path.exists(pinfo):
        info = json.load(open(pinfo))
    from cutout import get_matte
    for m in conf['members']:
        mid = m['id']
        out = os.path.join(cache, mid + '.png')
        if not os.path.exists(out):
            img = cv2.imread(os.path.join(src, mid + '.jpg'))
            f0 = face(img)
            if f0 is None:
                raise SystemExit('kein Gesicht gefunden: ' + mid)
            need = FACE_H / f0['box'][3]
            if need > 1.2:                       # zu klein: per KI hochrechnen (4×), dann auf Zielgröße
                import realesrgan as R
                up = R.upscale(img[..., ::-1].copy(), denoise=0.5)[..., ::-1]
                img = cv2.resize(up, None, fx=need / 4, fy=need / 4, interpolation=cv2.INTER_AREA)
            else:
                img = cv2.resize(img, None, fx=need, fy=need, interpolation=cv2.INTER_AREA)
            cv2.imwrite(out, img)
            info[mid] = face(img)
            info[mid]['size'] = [img.shape[1], img.shape[0]]
            info[mid]['upscaled'] = bool(need > 1.2)
            json.dump(info, open(pinfo, 'w'), indent=1)
            print(mid, 'Faktor %.2f' % need, img.shape[1::-1], 'Neigung %.1f°' % info[mid]['roll'], flush=True)
        get_matte(out, cache, internal=1024)
    print('fertig')


if __name__ == '__main__':
    main()
