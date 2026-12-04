"""Helligkeit (YAVG) und Bildbewegung (YDIF) je Bild mit ffmpeg signalstats, beide Videos auf 576x576 (gleiches Maß).
Aufruf: python3 messen.py VIDEO [VIDEO2 ...] -> Tabelle je 0,33 s und Mittelwerte."""
import subprocess, sys, re
import numpy as np


def stats(path, size=576, fps=30):
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=%d,scale=%d:%d,signalstats,metadata=print:file=-' % (fps, size, size),
                          '-f', 'null', '-'], capture_output=True, text=True).stdout
    yavg = [float(x) for x in re.findall(r'lavfi\.signalstats\.YAVG=([\d.]+)', out)]
    ydif = [float(x) for x in re.findall(r'lavfi\.signalstats\.YDIF=([\d.]+)', out)]
    return np.array(yavg), np.array(ydif)


def blocks(v, n=10):
    return [float(np.mean(v[i:i + n])) for i in range(0, len(v), n)]


if __name__ == '__main__':
    for p in sys.argv[1:]:
        y, d = stats(p)
        print(p.split('/')[-1], 'Bilder', len(y), 'Ø YAVG %.1f  Ø YDIF %.2f' % (y.mean(), d[1:].mean()))
