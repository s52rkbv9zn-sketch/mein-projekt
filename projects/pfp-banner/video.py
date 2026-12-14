"""Alle Folien (01_intro … 10_outro) als Video, wie eine TikTok-Fotoshow: jedes Bild steht,
dann wischt das nächste von rechts herein (weich beschleunigt und abgebremst).

    python3 video.py FOLIEN_ORDNER OUT.mp4 [--hold 2.5] [--swipe 0.35] [--audio SONG]

Ohne --audio bekommt das Video eine stille Tonspur (Song kann in TikTok ausgewählt werden)."""
import argparse
import glob
import os
import subprocess

import numpy as np
from PIL import Image

W, H, FPS = 1080, 1920, 30


def ease(t):
    return t * t * t * (t * (6 * t - 15) + 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('slides')
    ap.add_argument('out')
    ap.add_argument('--hold', type=float, default=2.5)
    ap.add_argument('--swipe', type=float, default=0.35)
    ap.add_argument('--audio', default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.slides, '[0-9][0-9]_*.png')))
    if not files:
        raise SystemExit('keine Folien in %s' % a.slides)
    imgs = [np.asarray(Image.open(f).convert('RGB').resize((W, H), Image.LANCZOS)) for f in files]
    nh, ns = int(round(a.hold * FPS)), int(round(a.swipe * FPS))
    total = len(imgs) * nh + (len(imgs) - 1) * ns
    dur = total / FPS
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
           '-r', str(FPS), '-i', '-']
    if a.audio:
        cmd += ['-i', a.audio]
    else:
        cmd += ['-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100']
    cmd += ['-map', '0:v', '-map', '1:a', '-t', '%.3f' % dur, '-c:v', 'libx264', '-preset', 'slow', '-crf', '14',
            '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-c:a', 'aac', '-b:a', '192k',
            '-af', 'afade=t=out:st=%.3f:d=0.6' % max(0, dur - 0.6), '-movflags', '+faststart', a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k, im in enumerate(imgs):
        for _ in range(nh):
            p.stdin.write(im.tobytes())
        if k + 1 < len(imgs):
            nxt = imgs[k + 1]
            for i in range(1, ns + 1):
                off = int(round(ease(i / (ns + 1)) * W))
                fr = np.empty_like(im)
                fr[:, :W - off] = im[:, off:]
                fr[:, W - off:] = nxt[:, :off]
                p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit('ffmpeg-Fehler')
    print('fertig', a.out, '%.1f s, %d Bilder' % (dur, len(imgs)))


if __name__ == '__main__':
    main()
