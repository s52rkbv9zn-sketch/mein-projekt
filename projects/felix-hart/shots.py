"""Shotlist: jeder Schnitt auf einem Schlag (B), Halbschlag (H) oder Kick (K) aus beats.json.

    python3 shots.py          -> Shotlist ausgeben

Felder: src = Quelle (sources.py), t = Startzeit in der Quelle, speed = Tempo (0,5 = Zeitlupe),
frac = gewuenschte Gesichtshoehe als Anteil der Bildhoehe, fy = Gesicht senkrecht (Anteil),
fx = Effekte (hoechstens 2 je Schnitt): flash, punch, rot (Punch mit Drehung), glitch, flare, sparkle.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 60
BEATS = json.load(open(os.path.join(HERE, 'beats.json')))
B, Hb = BEATS['beats'], BEATS['halfbeats']
DUR = BEATS['duration']


def K(t):
    """Kick-Zeit aus der Analyse (naechster Kick)"""
    return min(BEATS['kicks'], key=lambda k: abs(k - t))


# (Schnittzeit, Art, Abschnitt, Shot)
PLAN = [
    (0.0,      '-', 'Intro',   dict(src='blau', t=0.30, speed=0.5, frac=0.27, fy=0.36, fx=['sparkle'], push=0.08, spark_at=B[1])),
    (B[2],     'B', 'Aufbau',  dict(src='handschuh', t=0.90, speed=1.0, frac=0.30, fy=0.36, fx=['punch'])),
    (B[3],     'B', 'Aufbau',  dict(src='show', t=1.69, speed=0.93, frac=0.26, fy=0.34, fx=['punch'])),
    (B[4],     'B', 'Aufbau',  dict(src='silber', t=0.72, speed=1.0, frac=0.30, fy=0.36, fx=['glitch'])),
    (B[5],     'B', 'Aufbau',  dict(src='show', t=0.10, speed=1.0, frac=0.26, fy=0.34, fx=['rot', 'flare'])),
    (B[6],     'B', 'Welle 1', dict(src='handschuh', t=3.70, speed=1.0, frac=0.26, fy=0.34, fx=['flash'])),
    (Hb[6],    'H', 'Welle 1', dict(src='mikro', t=1.00, speed=1.0, frac=0.27, fy=0.36, fx=['glitch'])),
    (B[7],     'B', 'Welle 1', dict(src='konzert2', t=10.00, speed=1.0, frac=0.28, fy=0.36, fx=['flash', 'punch'])),
    (Hb[7],    'H', 'Welle 1', dict(src='show', t=1.10, speed=1.0, frac=0.24, fy=0.34, fx=['punch'])),
    (B[8],     'B', 'Ruhe',    dict(src='rot', t=4.25, speed=0.6, frac=0.27, fy=0.36, fx=['sparkle'], push=0.05, spark_at=B[9])),
    (B[10],    'B', 'Aufbau 2', dict(src='boden', t=10.10, speed=1.0, frac=0.19, fy=0.30, fx=['flash', 'flare'])),
    (B[11],    'B', 'Aufbau 2', dict(src='show', t=3.30, speed=1.0, frac=0.18, fy=0.30, fx=['rot'])),
    (Hb[11],   'H', 'Aufbau 2', dict(src='handschuh', t=2.00, speed=1.0, frac=0.20, fy=0.30, fx=['glitch'])),
    (B[12],    'B', 'Drop',    dict(src='blau', t=2.00, speed=1.0, frac=0.27, fy=0.36, fx=['flash', 'punch'])),
    (Hb[12],   'H', 'Drop',    dict(src='show', t=4.60, speed=1.0, frac=0.25, fy=0.34, fx=['glitch'])),
    (B[13],    'B', 'Drop',    dict(src='handschuh', t=5.30, speed=1.0, frac=0.27, fy=0.34, fx=['flash', 'punch'])),
    (Hb[13],   'H', 'Drop',    dict(src='mikro', t=2.60, speed=1.0, frac=0.27, fy=0.36, fx=['rot'])),
    (B[14],    'B', 'Drop',    dict(src='boden', t=11.40, speed=1.0, frac=0.20, fy=0.30, fx=['flash', 'flare'])),
    (K(9.30),  'K', 'Drop',    dict(src='show', t=5.50, speed=1.0, frac=0.24, fy=0.34, fx=['glitch'])),
    (K(9.44),  'K', 'Drop',    dict(src='konzert2', t=10.60, speed=1.0, frac=0.28, fy=0.36, fx=['punch'])),
    (B[15],    'B', 'Drop',    dict(src='silber', t=3.00, speed=1.0, frac=0.30, fy=0.36, fx=['flash'])),
    (K(9.81),  'K', 'Ende',    dict(src='handschuh', t=0.25, speed=1.0, frac=0.30, fy=0.36, fx=['rot'])),
]


def shots():
    """Liste mit Start-/Endbild je Shot (60 fps, Schnittbild = floor(t * 60))"""
    n_total = int(round(DUR * FPS))
    out = []
    for i, (t, kind, part, s) in enumerate(PLAN):
        f0 = int(t * FPS) if i else 0
        f1 = int(PLAN[i + 1][0] * FPS) if i + 1 < len(PLAN) else n_total
        out.append(dict(s, idx=i, cut=t, kind=kind, part=part, f0=f0, f1=f1))
    return out


if __name__ == '__main__':
    from sources import SOURCES
    for s in shots():
        d = (s['f1'] - s['f0']) / FPS
        print(f"S{s['idx'] + 1:<2} {s['cut']:6.3f}s {s['kind']}  {s['part']:<9} {d:4.2f}s  {s['src']:<10} {SOURCES[s['src']][3]:<42} "
              f"{'Zeitlupe ' + str(s['speed']) + 'x' if s['speed'] < 0.9 else '':<14} {' + '.join(s['fx'])}")
