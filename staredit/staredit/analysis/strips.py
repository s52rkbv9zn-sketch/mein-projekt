"""3D-Streifen-Übergang (Jalousie / Würfel-Kippen): das Bild ist in N senkrechte Streifen geteilt, jeder dreht sich
um seine eigene senkrechte Achse (meist versetzt nacheinander); dazwischen und darüber ist es schwarz.

Messung je Bild: Spalten, die über fast die ganze Höhe schwarz sind, trennen die Streifen; je Streifen wird das
sichtbare Viereck bestimmt (linke/rechte Kante, Oberkante links/rechts; die Unterkante liegt spiegelbildlich).
Wiedergabe: effects/reference.py ref_strips (jeder Streifen der eigenen Bilder perspektivisch auf sein Viereck)."""
import numpy as np

BLACK_L = 7.0


def strip_info(L, thr=BLACK_L):
    """Inhalts-Bereiche zwischen ganz schwarzen Spalten. Gibt None (ganzes Bild Inhalt) oder ein dict mit
    'runs' [[x0, x1], ...] (Anteile der Breite) und 'top' (Oberkante je Spalte, Anteil der Höhe) zurück."""
    H, W = L.shape
    nb = L >= thr
    band = nb[int(0.03 * H):max(int(0.03 * H) + 1, int(0.97 * H))]
    black = 1.0 - band.mean(0)
    gap = black > 0.9
    if not gap.any():
        return None
    runs, x = [], 0
    while x < W:
        if gap[x]:
            x += 1
            continue
        y = x
        while y < W and not gap[y]:
            y += 1
        if y - x >= 0.03 * W:
            runs.append([x / float(W), y / float(W)])
        x = y
    if len(runs) == 1 and runs[0][0] <= 0.004 and runs[0][1] >= 0.996:
        return None
    any_nb = nb.any(0)
    top = np.where(any_nb, np.argmax(nb, 0), H).astype(np.float32) / H
    return {'runs': runs, 'top': top}


def _top_line(top, x0, x1):
    """Oberkante als Gerade über [x0, x1) (Spalten-Indizes), Werte an den beiden Rändern (Anteil der Höhe, negativ =
    über den Bildrand hinaus). Untere Hüllgerade: dunkler Bildinhalt verschiebt die Kante scheinbar nach unten, diese
    Spalten fallen heraus; oben abgeschnittene Spalten (Kante über dem Bild) zählen nicht. Gibt (tl, tr, sicher) zurück."""
    n = x1 - x0
    if n < 4:
        v = float(np.min(top[x0:x1])) if n > 0 else 0.0
        return v, v, False
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = top[x0:x1].astype(np.float64)
    ok = ys > 0.004
    if ok.sum() < max(4, n // 4):
        return 0.0, 0.0, ok.sum() == 0                                  # (fast) ganz bis an den Bildrand
    xs, ys = xs[ok], ys[ok]
    keep = np.ones(len(xs), bool)
    k, c = 0.0, float(np.median(ys))
    for _ in range(6):
        k, c = np.polyfit(xs[keep], ys[keep], 1)
        res = ys - (k * xs + c)
        thr = max(0.003, float(np.percentile(np.abs(res[keep]), 60)))
        new = res < thr
        if new.sum() < max(3, len(xs) // 3) or (new == keep).all():
            break
        keep = new
    tl, tr = float(k * x0 + c), float(k * x1 + c)
    return float(np.clip(tl, -0.5, 0.5)), float(np.clip(tr, -0.5, 0.5)), (xs[-1] - xs[0]) >= 0.4 * n


def _quad(top, W, a, b):
    x0, x1 = int(round(a * W)), int(round(b * W))
    tl, tr, sure = _top_line(top, x0, max(x0 + 1, x1))
    if not sure:
        # nur ein kleiner Teil der Kante sichtbar: die nahe Seite des gekippten Streifens liegt spiegelbildlich zur fernen
        if tl < 0.004 and tr > 0.008:
            tl = -tr
        elif tr < 0.004 and tl > 0.008:
            tr = -tl
    return [round(a, 4), round(tl, 4), round(b, 4), round(tr, 4)]


def _assign(runs, N, top, W):
    q = [None] * N
    cen = [(k + 0.5) / N for k in range(N)]
    loose = []
    for a, b in runs:
        inside = [k for k in range(N) if a <= cen[k] <= b]
        if not inside:
            loose.append((a, b))
            continue
        if len(inside) == 1:
            q[inside[0]] = _quad(top, W, a, b)
            continue
        cuts = [a] + [(k + 1) / float(N) for k in inside[:-1]] + [b]   # Streifen berühren sich: an der Teilung trennen
        for k, (u, v) in zip(inside, zip(cuts[:-1], cuts[1:])):
            q[k] = _quad(top, W, u, v)
    for a, b in loose:                                                    # schmaler Rest (fast hochkant): nächster Streifen
        k = int(np.argmin([abs((a + b) / 2 - c) for c in cen]))
        if q[k] is None:
            q[k] = _quad(top, W, a, b)
    return q


def _regular(infos, N, W):
    """Streifen liegen an ihren festen Plätzen (Mitte nahe (k + 0.5) / N, nicht breiter als ein Streifen) –
    unterscheidet den Übergang von dunklen Bildinhalten (z. B. Bühne mit Lichtkegeln an wechselnden Stellen)"""
    good = 0
    tot = 0
    for inf in infos:
        if inf is None:
            continue
        tot += 1
        ok = True
        for k, q in enumerate(_assign(inf['runs'], N, inf['top'], W)):
            if q is None:
                continue
            c, w = (q[0] + q[2]) / 2.0, q[2] - q[0]
            # jeder Streifen kippt um seine eigene Achse: die Mitte bleibt (fast) an ihrem Platz
            if abs(c - (k + 0.5) / N) > 0.15 / N or w > 1.1 / N:
                ok = False
        good += ok
    return tot > 0 and good >= 0.7 * tot


def find_strips(infos, W, min_len=3):
    """infos: strip_info je Bild (oder None). Gibt {Bild: {'n': N, 'q': [[x0, top0, x1, top1] oder None] * N}} für
    echte Streifen-Übergänge (mehrere Bilder, bewegte Kanten) zurück."""
    n = len(infos)
    multi = [inf is not None and len(inf['runs']) >= 2 for inf in infos]
    out = {}
    i = 0
    while i < n:
        if not multi[i]:
            i += 1
            continue
        j = i
        while j < n and (multi[j] or (j + 1 < n and multi[j + 1] and infos[j] is not None)):
            j += 1
        if j - i >= min_len:
            counts = [len(infos[k]['runs']) for k in range(i, j) if infos[k] is not None]
            N = max(c for c in set(counts) if counts.count(c) >= 2) if any(counts.count(c) >= 2 for c in set(counts)) else 0
            edges = []
            for k in range(i + 1, j):
                if infos[k] is not None and infos[k - 1] is not None:
                    e0 = sorted(x for r in infos[k - 1]['runs'] for x in r)
                    e1 = sorted(x for r in infos[k]['runs'] for x in r)
                    if len(e0) == len(e1):
                        edges.append(float(np.mean(np.abs(np.array(e0) - np.array(e1)))))
                    else:
                        edges.append(0.05)
            moving = bool(edges) and float(np.mean(edges)) > 0.008
            if 2 <= N <= 8 and moving and _regular(infos[i:j], N, W):
                a, b = i, j
                # Anfang/Ende: Streifen kippen erst leicht (noch keine ganz schwarze Fuge, aber Rand schon schwarz)
                while a - 1 >= 0 and i - (a - 1) <= 4 and infos[a - 1] is not None:
                    a -= 1
                while b < n and b - j < 4 and infos[b] is not None:
                    b += 1
                for k in range(a, b):
                    inf = infos[k]
                    if inf is None:
                        continue
                    out[k] = {'n': N, 'q': _assign(inf['runs'], N, inf['top'], W)}
        i = max(j, i + 1)
    return out
