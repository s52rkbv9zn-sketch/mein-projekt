#!/usr/bin/env python3
"""Kamerabewegung im Edit gegen die Vorlage: je Bildpaar Zoom und Verschiebung (gleiches Messverfahren: Bewegungsfeld + Vorlagenvergleich).
    python3 verify_motion.py EDIT.mp4
"""
import json, os, subprocess, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
EDIT = sys.argv[1]
REFM = {int(k): v for k, v in json.load(open(HERE + 'ref_motion.json')).items()}
r = subprocess.run(['ffmpeg', '-v', 'error', '-i', EDIT, '-vf', 'fps=30:start_time=0,scale=576:576:flags=area,format=gray', '-fps_mode', 'passthrough', '-f', 'rawvideo',
                    '-pix_fmt', 'gray', '-'], capture_output=True).stdout
E = np.frombuffer(r, np.uint8).reshape(-1, 576, 576)
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
YY, XX = np.mgrid[24:552:12, 24:552:12]
P = np.stack([XX.ravel(), YY.ravel()], 1).astype(np.float32)
keep = ~((P[:, 0] < 240) & (P[:, 1] > 420))                 # GTA-Zeichen steht still
P = P[keep]
N = 192
SC = np.exp(np.linspace(np.log(0.84), np.log(1.2), 72))


def tpl(a0, b0):
    a = cv2.GaussianBlur(cv2.resize(a0.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    bb = cv2.resize(b0.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
    best = None
    for s in SC:
        M = np.array([[s, 0, N / 2 * (1 - s)], [0, s, N / 2 * (1 - s)]], np.float32)
        b = cv2.GaussianBlur(cv2.warpAffine(bb, M, (N, N), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), (0, 0), 2.0)
        res = cv2.matchTemplate(a, b[44:148, 44:148], cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if best is None or mx > best[0]:
            best = (mx, s, (loc[0] - 44) * 576 / N, (loc[1] - 44) * 576 / N)
    return best


rows = []
for t, (s_r, dx_r, dy_r, src) in sorted(REFM.items()):
    big = abs(dx_r) >= 8 or abs(dy_r) >= 8 or abs(np.log(s_r)) >= 0.03
    if not big:
        continue
    a, b = E[t], E[t + 1]
    flow = DIS.calc(b, a, None)
    dst = P + flow[P[:, 1].astype(int), P[:, 0].astype(int)]
    M, inl = cv2.estimateAffinePartial2D(P, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is not None and inl.mean() >= 0.35:
        s = float(np.hypot(M[0, 0], M[1, 0]))
        d = M[:, :2] @ np.array([288.0, 288.0]) + M[:, 2] - 288.0
    else:
        q, s, dx, dy = tpl(a, b)
        s, d = float(np.exp(0.5 * np.log(s))), (dx, dy)
    rows.append((t, s_r, dx_r, dy_r, s, d[0], d[1]))
    print('%3d  Vorlage: Zoom %.3f dx %+6.1f dy %+6.1f | Edit: Zoom %.3f dx %+6.1f dy %+6.1f' % (t, s_r, dx_r, dy_r, s, d[0], d[1]))
R = np.array(rows)
if len(R):
    cx = np.corrcoef(R[:, 2], R[:, 5])[0, 1]
    cz = np.corrcoef(np.log(R[:, 1]), np.log(R[:, 4]))[0, 1]
    print('\nStarke Kamerabewegungen der Vorlage: %d Bildpaare. Korrelation Edit/Vorlage: waagerecht %.2f, Zoom %.2f' % (len(R), cx, cz))
    print('Mittlere Abweichung waagerecht %.1f px, senkrecht %.1f px' % (np.abs(R[:, 2] - R[:, 5]).mean(), np.abs(R[:, 3] - R[:, 6]).mean()))
