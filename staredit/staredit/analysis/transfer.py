"""Effekte einer Vorlage Bild für Bild messen, um sie auf ein neues Edit zu übertragen:
Tonkurve (Helligkeit in 5 Stufen) und Farbe (Lab), Schärfe je Richtung relativ zur Szene, Kamerabewegung je Bild.
So entstehen Filter, Schwarzbilder, Blitze, Schwarz-Weiß-Momente, Unschärfe-Übergänge, Zoom-Stöße, Shakes und Drehungen
der Vorlage im neuen Edit – ohne den Inhalt der Vorlage (Personen, Schrift, Logos) zu übernehmen."""
import numpy as np
import cv2

from .video import decode_samples, camera_motion

QUANT = (2, 25, 50, 75, 98)


def sharp_xy(g):
    """Kantenstärke waagerecht/senkrecht (unabhängig vom Kontrast)"""
    s = float(g.std()) + 8.0
    return (float(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)).mean()) / s,
            float(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)).mean()) / s)


def frame_tone(rgb_u8_or_f):
    """Tonkurve und Farbe eines Bildes (Mitte ohne 5 % Rand: dort sitzen Logos): L-Quantile, a/b Mittel und Streuung"""
    f = rgb_u8_or_f
    H, W = f.shape[:2]
    c = f[int(0.05 * H):H - int(0.05 * H), int(0.05 * W):W - int(0.05 * W)]
    c = c.astype(np.float32) / 255.0 if c.dtype == np.uint8 else c.astype(np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2LAB)
    q = np.percentile(lab[..., 0], QUANT)
    a, b = lab[..., 1], lab[..., 2]
    return [float(v) for v in q] + [float(a.mean()), float(a.std()), float(b.mean()), float(b.std())]


def transfer_profile(path, cuts=None, duration=None, fps=30, max_side=256):
    frames, times, info = decode_samples(path, fps, max_side)
    if duration:
        keep = times < duration - 1e-6
        frames, times = frames[keep], times[keep]
    n = len(frames)
    if n < 2:
        raise ValueError('Vorlage zu kurz')
    tone, sxy, dark = [], [], []
    for f in frames:
        tone.append(frame_tone(f))
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sxy.append(sharp_xy(g))
        dark.append(float(np.percentile(g, 98)) < 25 or float(g.std()) < 3)  # schwarz oder flach (Blitz)
    tone, sxy = np.array(tone), np.array(sxy)
    cam = np.zeros((n, 4))
    cam[:, 2] = 1.0
    cut_idx = sorted({int(round(c * fps)) for c in (cuts or []) if 0 < round(c * fps) < n})
    for i in range(1, n):
        if i in cut_idx or dark[i] or dark[i - 1]:
            continue                                        # am Schnitt / in Schwarzbildern keine Kamerabewegung
        dx, dy, z, rot, _ = camera_motion(frames[i - 1], frames[i])
        cam[i] = [float(np.clip(dx, -0.12, 0.12)), float(np.clip(dy, -0.12, 0.12)), float(np.clip(z, 0.8, 1.25)), float(np.clip(rot, -10, 10))]
    bounds = [0] + cut_idx + [n]
    rel = np.ones((n, 2))
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        ok = [i for i in range(a0, a1) if not dark[i]]
        if not ok:
            continue
        ref = np.percentile(sxy[ok], 75, axis=0)                # scharfe Bilder der Szene als Maßstab
        for i in ok:
            rel[i] = np.clip(sxy[i] / np.maximum(ref, 1e-4), 0.0, 1.0)
    return {'fps': fps, 'n': n, 'size': [int(frames.shape[2]), int(frames.shape[1])], 'bounds': bounds,
            'tone': np.round(tone, 3).tolist(), 'rel': np.round(rel, 3).tolist(), 'cam': np.round(cam, 5).tolist(),
            'dark': [bool(d) for d in dark], 'measured': ['tone', 'rel', 'cam', 'dark']}
