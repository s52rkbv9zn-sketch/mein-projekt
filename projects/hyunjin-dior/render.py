#!/usr/bin/env python3
"""Hyunjin-Edit nach der Vorlage (TikTok-Bildschirmaufnahme, 8,5 s, 60 fps).

Aus der Vorlage Bild für Bild gemessen und auf die eigenen Clips übertragen:
  * Farbe:    Farbverschiebung je Bild gegen die Grundfarbe (gelber Blitz ~5,0 s, dunkler Einbruch ~5,9 s,
              oranger Blitz mit Weiß ~7,8-8,1 s)
  * Schärfe:  mittlere Kantenstärke gegen die Grundschärfe, im selben Messmaßstab wie die Vorlage;
              je Bild wird die Unschärfe bzw. Schärfe so eingestellt, dass das Verhältnis passt.
  * Ton:      Tonspur der Vorlage unverändert
  * Schnitt:  auf den Schlag bei 8,22 s (Vorlage), danach Clip B
Wasserzeichen (TikTok-Logo, @-Namen, MTV-Logo) werden an festen Stellen entfernt (aus der Vorlage gemessen).

    python3 render.py OUT.mp4
"""
import subprocess, sys
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

UP = '/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/'
REF = UP + 'f491f470-ScreenRecording_11-30-2026_22-29-39_1.mov'
CLIP_MAIN = UP + '2285a50f-v24044gl0000datv6fvog65s86s5d8d0.mp4'   # D: Hyunjin im Mantel
CLIP_CUT = UP + '34fcde22-v26044gc0000dau2al7og65ub5o20cj0.mp4'    # B: Nahaufnahme
OUT_W, OUT_H, FPS = 1080, 1920, 30
CUT_S = 8.22                 # Schnitt auf den Schlag (Vorlage)
CUT_START_IN_B = 6.0         # Clip B ab dieser Sekunde
MEAS_W, MEAS_H = 270, 480    # Messmaßstab wie bei der Vorlage (1/4 der Bildgröße)
ACH = []                     # (Ziel, erreicht) je Bild, zur Kontrolle

# Wasserzeichen in Clip-Koordinaten (576 x 1024), an festen Stellen gemessen (x0, y0, x1, y1)
MAIN_TIKTOK_LEFT = (0, 452, 106, 576)      # links unten, bis etwa Bild 150
MAIN_TIKTOK_RIGHT = (480, 752, 582, 884)   # rechts unten, ab etwa Bild 144
MAIN_MTV_TOP = (384, 50, 456, 108)         # MTV-Logo oben rechts, ganzer Clip
CUT_TIKTOK_RIGHT = (392, 752, 578, 890)    # TikTok-Logo + @-Name rechts unten, ganzer Clip B
CUT_NAME_MID = (200, 812, 376, 866)        # Schrift in der Bildmitte, ganzer Clip B


def boxes_main(k):
    b = [MAIN_MTV_TOP]
    if k <= 150:
        b.append(MAIN_TIKTOK_LEFT)
    if k >= 144:
        b.append(MAIN_TIKTOK_RIGHT)
    return b


def boxes_cut(k):
    return [CUT_TIKTOK_RIGHT, CUT_NAME_MID]


def frames(path, start, count, w=576, h=1024):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-i', path, '-vf', f'fps={FPS}:start_time=0',
           '-frames:v', str(count), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw, np.uint8)[:n * w * h * 3].reshape(n, h, w, 3)


def grad_mean(gray):
    """Mittlere Kantenstärke in der Bildmitte (ohne Kopfzeile, Bedienleisten und rechte Symbole)"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    h, w = gray.shape
    return float(mag[int(h * 0.18):int(h * 0.70), :int(w * 0.80)].mean())


def ref_curves():
    """Vorlage bei 60 fps: mittlere Farbe (B,G,R) und Kantenstärke je Bild"""
    cmd = ['ffmpeg', '-v', 'error', '-i', REF, '-vf', 'fps=60:start_time=0,scale=295:639',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, 639, 295, 3)
    mean, gm = [], []
    for f in F:
        mean.append(f[int(639 * 0.15):int(639 * 0.80)].reshape(-1, 3).mean(0))
        gray = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gm.append(grad_mean(gray))
    return np.array(mean, np.float32), np.array(gm, np.float32)


def blur_full(img, sig):
    """Gauß-Unschärfe in Ausgabe-Pixeln; große Radien über den kleinen Maßstab (schnell, gleiches Ergebnis)"""
    if sig <= 6:
        return cv2.GaussianBlur(img, (0, 0), sig)
    small = cv2.resize(img, (MEAS_W, MEAS_H), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(small, (0, 0), sig / 4.0)
    return cv2.resize(b, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)


def match_sharp(img, target):
    """Schärfe so verändern, dass das Verhältnis zur Grundschärfe dem Vorbild entspricht (Suche je Bild)"""
    if 0.999 <= target <= 1.01:
        ACH.append((target, 1.0))
        return img
    g0 = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    sm0 = cv2.resize(g0, (MEAS_W, MEAS_H), interpolation=cv2.INTER_AREA)
    m0 = grad_mean(sm0)
    if target < 1:
        smb_max = cv2.GaussianBlur(sm0, (0, 0), 15.0)
        if target >= grad_mean(smb_max) / m0:
            lo, hi = 0.0, 15.0
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                r = grad_mean(cv2.GaussianBlur(sm0, (0, 0), mid)) / m0 if mid > 0.01 else 1.0
                lo, hi = (mid, hi) if r > target else (lo, mid)
            sig_full = 4.0 * 0.5 * (lo + hi)
            out = blur_full(img, sig_full) if sig_full > 0.2 else img
        else:
            # Blitz: starke Unschärfe reicht nicht, zusätzlich den Kontrast absenken (Bild wird ausgeblichen)
            mu = float(sm0.mean())
            lo, hi = 0.0, 1.0
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                r = grad_mean(mu + mid * (smb_max - mu)) / m0
                lo, hi = (mid, hi) if r < target else (lo, mid)
            c = 0.5 * (lo + hi)
            blur_img = blur_full(img, 60.0)
            mu_c = img.reshape(-1, 3).mean(0)
            out = mu_c[None, None, :] + c * (blur_img - mu_c[None, None, :])
    else:
        smb = cv2.GaussianBlur(sm0, (0, 0), 0.3)
        lo, hi = 0.0, 3.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            r = grad_mean(sm0 + mid * (sm0 - smb)) / m0
            lo, hi = (mid, hi) if r < target else (lo, mid)
        a = 0.5 * (lo + hi)
        out = img + a * (img - cv2.GaussianBlur(img, (0, 0), 1.2))
    g1 = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ACH.append((target, grad_mean(cv2.resize(g1, (MEAS_W, MEAS_H), interpolation=cv2.INTER_AREA)) / m0))
    return out


def fill(src, m):
    """Wasserzeichen-Flächen mit den umliegenden Farben füllen: im kleinen Maßstab gemittelt,
    je Stelle mit passender Glättung (außen klein, innen größer), dann weich ins Bild eingeblendet."""
    hole = m.astype(bool)
    if not hole.any():
        return src
    H, W = hole.shape
    s = 8
    lw, lh = W // s, H // s
    small = cv2.resize(src, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32)
    hs = cv2.resize(hole.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA) > 0.2
    keep = (~hs).astype(np.float32)
    est_s = small.copy()
    done = np.zeros((lh, lw), bool)
    for sig in (0.5, 1.2, 2.5, 5.0, 10.0):
        num = cv2.GaussianBlur(small * keep[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(keep, (0, 0), sig)
        take = hs & ~done & (den > 0.05)
        est_s[take] = num[take] / den[take][:, None]
        done |= take
    est = cv2.resize(est_s, (W, H), interpolation=cv2.INTER_CUBIC)
    soft = np.clip(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5) * 1.6, 0, 1)[..., None]
    sf = src.astype(np.float32)
    out = sf * (1 - soft) + est * soft
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def clean(src, boxes):
    m = np.zeros(src.shape[:2], np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 1
    return fill(src, m)


def main():
    out = sys.argv[1]
    mean, gm = ref_curves()
    base_bgr = np.median(mean, axis=0)
    base_gm = float(np.median(gm))
    gm_s = gaussian_filter1d(gm, 1.0)
    n_out = int(round(len(mean) / 2))              # 60 -> 30 fps, 254 Bilder
    cut_k = int(round(CUT_S * FPS))                # 247
    D = frames(CLIP_MAIN, 0, cut_k)
    B = frames(CLIP_CUT, CUT_START_IN_B, n_out - cut_k)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{OUT_W}x{OUT_H}',
           '-r', str(FPS), '-i', '-', '-i', REF, '-map', '0:v', '-map', '1:a', '-t', f'{n_out / FPS:.4f}',
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(n_out):
        i = min(len(mean) - 1, 2 * k)              # Vorlagenbild zu dieser Zeit (60 fps)
        if k < cut_k:
            src = clean(D[k], boxes_main(k))
        else:
            src = clean(B[k - cut_k], boxes_cut(k))
        img = cv2.resize(src, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        img += (mean[i] - base_bgr)[None, None, :]                  # Farbe und Helligkeit des Blitzes
        img = match_sharp(img, float(gm_s[i] / base_gm))           # Schärfe gegen die Grundschärfe
        p.stdin.write(np.clip(img + 0.5, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    np.save(out.replace('.mp4', '_ach.npy'), np.array(ACH))
    print('fertig:', out, 'Bilder', n_out, 'Schnitt bei Bild', cut_k)


if __name__ == '__main__':
    main()
