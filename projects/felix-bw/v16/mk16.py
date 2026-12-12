"""render_v15.py -> render_v16.py (Ersetzungen mit Prüfung, jede genau einmal)"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    if n != cnt:
        raise SystemExit('Muster %d-mal statt %d: %r' % (n, cnt, old[:90]))
    s = s.replace(old, new)


# ---------------------------------------------------------------- Kopf
rep('"""Felix-S/W v15 = v14', '''"""Felix-S/W v16 = v15 (Pulli, Gesicht, Ton, Schnittfolge) mit diesen Änderungen (render_v15.py bleibt):

* Anfang (0–0,6 s) und Wiederholung (5,18–5,78 s): echtes, bewegtes Felix-Material statt Bühne/Silhouette/Funken,
  dunkel und ruhig, Zoom 1,00 -> 1,04 exponentiell, nur weicher Lichtschimmer.
* Lebendigere Quellstellen und Tempo 0,6–0,7 statt 0,5 in den ruhigen Szenen (SRC16, 120-fps-Fenster clips120_v16).
* Kamera-Impulse am Schlag: plötzlicher Start, klingen in ~22 Bildern exponentiell aus (Zoom-Schub + Versatz),
  keine Drehung, kein Rauschen; Lichtstrahlen schwenken langsam.
* Helligkeit je Bild wie die Vorlage (Rohbild-Index, rechte 20 % weg, 160x100): in den 15 Übergangsfenstern und im
  Anfang voll, sonst Zug zur geglätteten Vorlage (FOLLOW_PULL). Abdunkeln = Multiplizieren, Aufhellen = weicher Bloom.
* Übergänge nur noch mit Bewegungsunschärfe, Aufheller, Abblenden und weichen hellen Streifen (keine Platten,
  keine Doppelbelichtung, kein Durchscheinen).

Felix-S/W v15 = v14''')

# ---------------------------------------------------------------- Schalter
rep("INTRO = os.environ.get('INTRO14') is None                       # Anfang als Weitwinkel-Bühne",
    "INTRO = os.environ.get('INTRO15') is not None                   # v16: Bühne aus (echtes Material am Anfang)")
rep("POST_CL = os.environ.get('POST_CL')",
    "FOLLOW = os.environ.get('FOLLOW', '1') != '0'                   # v16: Helligkeits-Folger\n"
    "FOLLOW_PULL = float(os.environ.get('FOLLOW_PULL', 0.35))         # außerhalb der Fenster: Anteil zur geglätteten Vorlage\n"
    "FOLLOW_REF = os.environ.get('FOLLOW_REF')                         # Vorlage je Rohbild (npz mit m), siehe v16/curves.py\n"
    "IMP_Z = float(os.environ.get('IMP_Z', 0.030))                    # v16: Zoom-Schub je Schlag\n"
    "IMP_XY = float(os.environ.get('IMP_XY', 46.0))                   # v16: Versatz je Schlag (Ausgabepixel)\n"
    "IMP_TAU = float(os.environ.get('IMP_TAU', 7.0)) / 60             # v16: Zeitkonstante (nach ~22 Bildern ausgeklungen)\n"
    "RAY_SWAY = float(os.environ.get('RAY_SWAY', 0.11))               # v16: Strahlen schwenken (rad)\n"
    "INTRO16_Z = float(os.environ.get('INTRO16_Z', 1.04))             # v16: Zoom des Anfangs 1,00 -> 1,04\n"
    "POST_CL = os.environ.get('POST_CL')")

# ---------------------------------------------------------------- Quellstellen
rep('''def load_shots(proj_dir, faces_path):
    p = json.load(open(os.path.join(proj_dir, 'project.json')))
    faces = json.load(open(faces_path))
    tr = [t for t in p['tracks'] if t.get('name') == 'Person vorn'][0]
    clips = sorted(tr['clips'], key=lambda c: c['start'])
    return [Shot(i, c, p['media'][c['media']], faces) for i, c in enumerate(clips)]''',
'''# v16: lebendigere Quellstellen (Runde, Slot) -> (Clip, Start in der Quelle s, Tempo); 120-fps-Fenster in clips120_v16
SRC16 = {(0, 'A'): ('felix_a', 1.40, 0.70), (0, 'B'): ('felix_b', 5.62, 0.60), (0, 'C'): ('felix_a', 5.40, 0.60),
         (0, 'G'): ('felix_c3', 0.15, 0.70), (1, 'A'): ('felix_c1', 1.20, 0.70), (1, 'B'): ('felix_b', 1.30, 0.70),
         (1, 'C'): ('felix_a', 4.85, 0.60), (1, 'D'): ('felix_c1', 0.55, 0.60)}
SRC16_DIR = os.environ.get('SRC16_DIR')


def load_shots(proj_dir, faces_path):
    import copy
    p = json.load(open(os.path.join(proj_dir, 'project.json')))
    faces = json.load(open(faces_path))
    tr = [t for t in p['tracks'] if t.get('name') == 'Person vorn'][0]
    clips = sorted(tr['clips'], key=lambda c: c['start'])
    out = []
    for i, c in enumerate(clips):
        m = p['media'][c['media']]
        key = (i // 8, SLOTS[i % 8])
        if SRC16_DIR and key in SRC16 and os.environ.get('SRC16', '1') != '0':
            clip, sin, spd = SRC16[key]
            c = copy.deepcopy(c)
            c['src_in'], c['time']['speed'] = sin, spd
            path = os.path.join(SRC16_DIR, clip + '.mp4')
            pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=nb_frames,width,height',
                                 '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().split(',')
            m = dict(m, path=path, fps=120.0, width=int(pr[0]), height=int(pr[1]), nb_frames=int(pr[2]))
        out.append(Shot(i, c, m, faces))
    return out''')
rep('''        base = os.path.basename(self.path).replace('_120', '').split('.')[0]
        self.key = base
        self.face = faces[base]''',
'''        base = os.path.basename(self.path).replace('_120', '').split('.')[0]
        self.key = base + ('_v16' if 'clips120_v16' in self.path else '')   # v16: eigener Cache für neue Fenster
        self.face = faces[base]''')

# ---------------------------------------------------------------- Kamera: Anfang + Schlag-Impulse
rep('''        if shot.slot == 'A':                                      # v15: Weitwinkel-Bühne, nur langsamer Push-in 1,00 -> 1,03
            return [INTRO_Z * (1.0 + 0.03 * uu), 0.0, 0.0, 0.0, 1.0, W / 2, H / 2]''',
'''        if shot.slot == 'A' and INTRO:                            # v15: Weitwinkel-Bühne, nur langsamer Push-in 1,00 -> 1,03
            return [INTRO_Z * (1.0 + 0.03 * uu), 0.0, 0.0, 0.0, 1.0, W / 2, H / 2]
        if shot.slot == 'A':                                      # v16: ruhig, nur Zoom 1,00 -> 1,04 exponentiell (gleichmäßig wirkend)
            ua = min(max((t - shot.start) / 0.53, 0.0), 1.2)
            return [1.13 * INTRO16_Z ** ua, 0.0, 0.0, 0.0, 1.0, W / 2, H / 2]''')
rep('''        for j, b in enumerate(BEATS):                             # Impuls am Schlag (kritisch gedämpft, ohne Nachschwingen)
            k = kick(t - b, KICK15_TAU)
            if k > 0:
                hb = 0.15 + 0.85 * hh_gain(b + 0.15)
                ph = 2.399 * j
                z += KICK15_Z * k * hb
                dx += KICK15_XY * 16 * k * hb * math.cos(ph)
                dy += KICK15_XY * 11 * k * hb * math.sin(ph)
        return [z, 0.0, dx, dy, 1.0, W / 2, H / 2]                # Drehung 0''',
'''        iz, ix, iy = impulses(t, shot)                            # v16: Schub am Schlag, exponentiell ausklingend
        z, dx, dy = z * (1 + iz), dx + ix, dy + iy
        return [z, 0.0, dx, dy, 1.0, W / 2, H / 2]                # Drehung 0''')
rep('''def camera(t, shot):
    """Grund-Kamera''',
'''IMP_SLOT = dict(A=0.0, B=1.3, C=1.3, D=1.0, E=0.5, F=0.6, F2=1.0, G=1.5)          # Runde 1
IMP_SLOT2 = dict(A=0.0, B=1.5, C=1.5, D=1.3, E=0.5, F=0.5, F2=0.8, G=0.9)         # Runde 2


def impulses(t, shot):
    """v16: Kamera-Impuls an jedem Schlag im Shot: Geschwindigkeit springt am Schlag an und klingt exponentiell aus
    (tau IMP_TAU, nach ~22 Bildern unter 5 %). Zoom schiebt je Schlag weiter hinein (im Shot), Versatz wechselt die
    Richtung (goldener Winkel), dadurch kein Wegdriften. Nicht in den ersten 3 Bildern eines Shots (Übergang)."""
    k = (IMP_SLOT2 if shot.round else IMP_SLOT).get(shot.slot, 0.0)
    if k <= 0:
        return 0.0, 0.0, 0.0
    iz = ix = iy = 0.0
    sgn = 1.0
    for j, b in enumerate(BEATS):
        if b < shot.start + 3.0 / FPS or b > shot.start + shot.dur + 0.5 / FPS:
            continue
        d = t - b
        if d <= 0:
            continue
        e = 1 - math.exp(-d / IMP_TAU)
        ph = 2.399 * j
        iz += IMP_Z * k * e
        ix += sgn * IMP_XY * k * e * math.cos(ph)
        iy += sgn * 0.6 * IMP_XY * k * e * math.sin(ph)
        sgn = -sgn
    return iz, ix, iy


def camera(t, shot):
    """Grund-Kamera''')

# ---------------------------------------------------------------- Strahlen schwenken
rep('''        a = ang[k] + 0.04 * math.sin(t * 1.7 + ph[k])''',
    '''        a = ang[k] + RAY_SWAY * math.sin(t * 1.7 + ph[k]) + 0.5 * RAY_SWAY * math.sin(t * 0.9 + 2 * ph[k])   # v16: Strahlen schwenken''')
# Anfang: weicher Schimmer statt Strahlen-Fächer (ruhig, dunkel)
rep('''    if s == 'A':
        back += 0.40 * rays((HW * 0.5, -HH * 0.05), 90, 70, 6, HH * 0.7, t, seed) * (0.25 + 0.75 * sm)
        back += 0.30 * blob((fx, fy + fh * 1.5), fh * 2.6) * (0.4 + 0.6 * sm)
        rim_dir, rim = (0.0, -1.0), 0.8''',
'''    if s == 'A':                                                   # v16: weicher Lichtschimmer hinter Felix, wandert langsam
        P = (fx + fh * (0.9 * math.sin(0.9 * t + 0.5)), fy - fh * 0.6 + fh * 0.4 * math.cos(0.7 * t))
        back += 0.45 * blob(P, fh * 3.2, 1.6) * (0.4 + 0.6 * sm)
        back += 0.22 * rays((fx + fh * 1.2, -HH * 0.05), 100, 50, 4, HH * 0.75, t, seed) * (0.3 + 0.7 * sm)
        back += 0.12 * blob((fx, fy + fh * 2.5), fh * 4.5, 1.2) * (0.5 + 0.5 * sm)
        rim_dir, rim, rpos = (0.3, -1.0), 0.9, P''')

# ---------------------------------------------------------------- Übergangsoptik
rep('''    if shot.slot == 'A' and not INTRO:
        f['ghost'] = 0.85''', '''    if shot.slot == 'A' and not INTRO and os.environ.get('GHOST16'):
        f['ghost'] = 0.85''')
rep('''    if shot.slot == 'C':
        f['dexp'] = 0.60 * env(tl, 1.14, 1.167, 1.20, 1.31)''',
    '''    if shot.slot == 'C' and os.environ.get('DEXP16'):         # v16: keine Doppelbelichtung
        f['dexp'] = 0.60 * env(tl, 1.14, 1.167, 1.20, 1.31)''')
rep('''    if shot.slot == 'F2':
        f['dexp'] = 0.45 * env(tl, 3.915, 3.933, 3.94, 3.965)''',
    '''    if shot.slot == 'F2' and os.environ.get('DEXP16'):
        f['dexp'] = 0.45 * env(tl, 3.915, 3.933, 3.94, 3.965)''')
rep('''    dict(cut=2.5333, pre=0.12, zp=0.26, sp=24, dp=0.00, z0=1.45, s0=30, dur=0.16, dx0=0.07, xin=0.65),''',
    '''    dict(cut=2.5333, pre=0.12, zp=0.26, sp=24, dp=0.00, z0=1.45, s0=30, dur=0.16, dx0=0.07, xin=0.0),   # v16: kein Durchscheinen''')
# Streifen: keine Platten, nur hell (max), weiche Enden
rep('''                plate = rng.random() < 0.12 and cs[y0 // q, x0 // q] > 0.45''',
    '''                plate = False                                      # v16: keine Platten (Mosaik)''')
rep('''                mode = 'max' if rng.random() < 0.5 else 'copy\'''', '''                mode = 'max'                                       # v16: nur aufhellen (keine Treppen)''')
rep('''        keep = []
        for b in self.items[-25:]:''', '''        keep = []
        base = out.copy()
        for b in self.items[-25:]:''')
rep('''            b['life'] -= 1
            if b['life'] > 0:
                keep.append(b)
        self.items = keep
        return out''', '''            b['life'] -= 1
            if b['life'] > 0:
                keep.append(b)
        self.items = keep
        return base + cv2.GaussianBlur(out - base, (0, 0), sigmaX=6.0, sigmaY=0.9)   # v16: weiche Enden, keine Stufen''')

# ---------------------------------------------------------------- Bloom 3,87 s: Wolke läuft in F2 weiter (statt hartem Schnitt ins Dunkel)
rep('''    if not r2:
        f['bloom'] = 0.32 * env(tl, 3.78, 3.91, 3.935, 3.975)
        f['bloom_r'] = 0.22 + 0.30 * env(tl, 3.78, 3.91, 3.935, 3.975)''',
'''    if not r2:                                                # v16: Bloom blüht über den Schnitt und klingt in ~20 Bildern ab
        f['bloom'] = 0.32 * env(tl, 3.78, 3.91, 3.935, 3.975) if not BLOOM16 else 0.40 * env(tl, 3.78, 3.91, 3.95, 4.24)
        f['bloom_r'] = 0.22 + 0.30 * (env(tl, 3.78, 3.91, 3.935, 3.975) if not BLOOM16 else env(tl, 3.78, 3.91, 3.97, 4.24))''')
rep('''FLASH_OK = [(8.85, 9.25), (9.90, 10.30)]''', '''BLOOM16 = os.environ.get('BLOOM16', '1') != '0'
FLASH_OK = [(8.85, 9.25), (9.90, 10.30)]''')

# ---------------------------------------------------------------- Bildstabilisierung nur in unveränderten Shots
rep('''        if _PCL is not None and n < len(_PCL) and np.abs(_PCL[n] - np.eye(3)).max() > 1e-7:
            Wp = (np.linalg.inv(_SM_CL) @ _PCL[n] @ _SM_CL)[:2]       # Messraster -> Ausgabepixel''',
'''        if _PCL is not None and n < len(_PCL) and np.abs(_PCL[n] - np.eye(3)).max() > 1e-7:
            Dn = _PCL[n] if PCL_W is None else pcl_blend(_PCL[n], PCL_W[n])   # v16: neue Inhalte -> nur Randzoom
            Wp = (np.linalg.inv(_SM_CL) @ Dn @ _SM_CL)[:2]           # Messraster -> Ausgabepixel''')
rep('''        out = out + self.grain_r.normal(0, GRAIN, (H, W)).astype(np.float32) * (0.6 + 0.4 * np.clip(out, 0, 1)) * (1 - hm) * (1 - pmb)   # feines Korn, nicht im Kopf/Pulli
        self.pmb = pmb''',
'''        out = out + self.grain_r.normal(0, GRAIN, (H, W)).astype(np.float32) * (0.6 + 0.4 * np.clip(out, 0, 1)) * (1 - hm) * (1 - pmb)   # feines Korn, nicht im Kopf/Pulli
        self.pmb = pmb
        if FOLLOW and self.ftgt is not None and n < len(self.ftgt):  # v16: Helligkeit je Bild wie die Vorlage
            out = follow_apply(out, float(self.ftgt[n]), bool(self.fwin[n]), hm, pmb, self.fdbg, n)''')

# Renderer-Init: Ziele
rep('''        self.curve = None
        self.qref = None
        self.qprev = None''', '''        self.curve = None
        self.qref = None
        self.qprev = None
        self.ftgt = self.fwin = None
        self.fdbg = os.environ.get('FOLLOW_DEBUG')
        if FOLLOW and FOLLOW_REF:
            self.ftgt, self.fwin = follow_targets(np.load(FOLLOW_REF)['m'], int(round(DUR * FPS)))''')

# Hilfsfunktionen vor class Renderer
rep('''class Renderer:''', '''# ------------------------------------------------------------------------------------------------ v16: Helligkeits-Folger
FWINS = [0.53, 0.66, 1.20, 2.42, 3.01, 3.87, 4.33, 5.16, 5.71, 6.38, 7.60, 8.19, 8.92, 9.51, 9.91]
FINTRO = [(0, 32), (311, 343)]                                     # Anfang und Wiederholung: Verlauf der Vorlage


def follow_targets(ref, N, pre=3, post=22, taper=5):
    """Ziel je Bild (0..255 wie die Messung) und ob es ein Übergangsbild ist. Fenster = ab int(t*60) 20 Bilder
    (+3 davor, +3 danach), dort und im Anfang die Vorlage selbst; sonst Mittel + FOLLOW_PULL * (geglättete Vorlage - Mittel)
    (wird im Bild als Gewicht umgesetzt). Weiche Ränder über `taper` Bilder."""
    ref = np.asarray(ref, np.float32)
    if len(ref) < N:
        ref = np.concatenate([ref, np.full(N - len(ref), ref[-1], np.float32)])
    ref = ref[:N]
    rs = gaussian_filter1d(ref, 4.0, mode='nearest')
    full = np.zeros(N, bool)
    for t in FWINS:
        n0 = int(t * FPS)
        full[max(0, n0 - pre):min(N, n0 + post + 1)] = True
    for a, b in FINTRO:
        full[a:min(N, b)] = True
    idx = np.where(full)[0]
    w = np.zeros(N, np.float32)
    for i in range(N):
        w[i] = 1.0 if full[i] else max(0.0, 1 - np.min(np.abs(idx - i)) / (taper + 1.0))
    tgt = w * ref + (1 - w) * rs
    # außerhalb der zwei Blitze nie über 69,5 (kein dritter Blitz)
    for i in range(N):
        if not any(a - 3 <= i <= b + 14 for a, b in FLASH_PH):
            tgt[i] = min(tgt[i], 69.5)
    return tgt.astype(np.float32), w


def lum160(out):
    """mittlere Helligkeit wie die Messung: Luma von tint(out), 160x100 Fläche, 0..255"""
    y = np.clip(cv2.resize(out, (160, 100), interpolation=cv2.INTER_AREA), 0, 1)
    return float((y - 0.0295 * y * (1 - y)).mean() * 255)


def _bloom_base(out):
    sm = cv2.resize(np.clip(out, 0, 1), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b = 0.65 * cv2.GaussianBlur(sm, (0, 0), 14) + 0.35 * cv2.GaussianBlur(sm, (0, 0), 45)
    b = b / max(float(b.max()), 1e-3)
    g = 0.25 + 0.75 * b ** 0.8                                      # Licht blüht, dunkle Stellen bekommen leichten Schleier
    return cv2.resize(g.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def follow_apply(out, tgt, inwin, hm, pmb, dbg=None, n=0):
    """Mittel auf das Ziel bringen. Abdunkeln: Multiplizieren (im Übergang alles, sonst Kopf/Pulli nur schwach).
    Aufhellen: weicher Bloom (Screen mit großem Weichzeichner), Kopf und Pulli halb geschützt."""
    m0 = lum160(out)
    goal = tgt if inwin else m0 + FOLLOW_PULL * (tgt - m0)
    if abs(goal - m0) < 0.15:
        return out
    if goal < m0:
        wm = np.ones_like(out) if inwin else np.clip(1 - 0.8 * np.maximum(hm, pmb), 0, 1)
        res = out
        for _ in range(4):                                         # linear in k, wegen Clipping 2-3 Schritte
            m1 = lum160(res)
            if abs(m1 - goal) < 0.1:
                break
            mw = lum160(res * wm) if not inwin else m1
            k = 1 - (m1 - goal) / max(mw, 1e-3)
            k = float(np.clip(k, 0.0, 1.0))
            res = res * (1 - (1 - k) * wm)
        out = res
    else:
        g = _bloom_base(out) * (1 - 0.5 * np.clip(np.maximum(hm, pmb), 0, 1))
        o1 = np.clip(out, 0, 1)
        f = lambda a: o1 + (1 - o1) * a * g
        if lum160(f(1.0)) < goal:                                  # Bloom reicht nicht: zusätzlich Gamma
            base = f(1.0)
            lo, hi = 0.25, 1.0
            for _ in range(14):
                gm = 0.5 * (lo + hi)
                if lum160(np.power(base, gm)) < goal:
                    hi = gm
                else:
                    lo = gm
            out = np.power(base, hi)
        else:
            lo, hi = 0.0, 1.0
            for _ in range(14):
                a = 0.5 * (lo + hi)
                if lum160(f(a)) < goal:
                    lo = a
                else:
                    hi = a
            out = f(hi)
    if dbg:
        print('FOLLOW %d tgt %.1f goal %.1f m0 %.1f m1 %.1f win %d' % (n, tgt, goal, m0, lum160(out), int(inwin)), file=sys.stderr)
    return out


PCL_W = None


def pcl_blend(D, w):
    """v16: Stabilisierung von v15 nur, wo der Inhalt gleich blieb (w=1); sonst nur der Randzoom 1,02"""
    Z = np.array([[1.02, 0, 128 * (1 - 1.02)], [0, 1.02, 80 * (1 - 1.02)], [0, 0, 1]])
    return w * D + (1 - w) * Z


class Renderer:''')

# PCL_W in main setzen (nach load_shots)
rep('''    shots = load_shots(a.project, a.faces)''', '''    shots = load_shots(a.project, a.faces)
    global PCL_W
    if _PCL is not None:                                           # v16: neue Quellstellen -> Stabilisierung aus (weich 6 Bilder)
        N = len(_PCL)
        wv = np.ones(N, np.float32)
        for s_ in shots:
            if 'clips120_v16' in s_.path:
                wv[max(0, int(s_.start * FPS)):min(N, int((s_.start + s_.dur) * FPS) + 1)] = 0.0
        wv = np.clip(gaussian_filter1d(wv, 2.5, mode='nearest'), 0, 1)
        wv[wv > 0.995] = 1.0
        PCL_W = wv''')

open(dst, 'w').write(s)
print('ok', dst)
