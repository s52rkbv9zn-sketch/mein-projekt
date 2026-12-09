"""Schübe in dunklen/verwischten Bildern messen, Kamera mit Randumbruch und Spalten-Nachzug, Überblenden nach Helligkeit."""
import subprocess as sp

import numpy as np

from staredit.effects import base


def _arms(h, w, off):
    """dunkles Bild, oben ein helles V (Arme im Gegenlicht), um off Pixel nach unten verschoben"""
    img = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    y0 = 18 + off - np.abs(xx - w / 2.0) * 0.35
    img[(yy > y0 - 22) & (yy < y0) & (np.abs(xx - w / 2.0) > 12)] = 220.0
    img[(yy > off - 30 + 4) & (yy < off - 30 + 14) & (np.abs(xx - w / 2.0) < 10)] = 180.0      # Kopf darüber
    return img


def test_phasenkorrelation_im_dunklen_bild():
    from staredit.analysis.video import phase_motion
    a, b = _arms(160, 256, 30), _arms(160, 256, 42)
    dx, dy, r = phase_motion(a, b)
    assert abs(dy * 256 - 12) < 1.0 and abs(dx * 256) < 1.0 and r > 0.2


def _streaky(img, seed):
    """senkrechte Pixel-Streifen wie im Schub der Vorlage: Spaltenbänder hängen unterschiedlich nach"""
    rng = np.random.default_rng(seed)
    out = img.copy()
    x = 0
    while x < img.shape[1]:
        bw = int(rng.integers(3, 10))
        lag = int(rng.integers(0, 8))
        if lag:
            col = img[:, x:x + bw]
            st = np.max([np.roll(col, -k, axis=0) for k in range(lag + 1)], axis=0)
            out[:, x:x + bw] = st
        x += bw
    return out


def test_vorlage_schub_durch_dunkle_streifenbilder(tmp_path):
    """Bild fällt nach einem Schnitt von oben herein (abbremsend) und ist dabei fast schwarz mit Pixel-Streifen:
    die Kamera der Vorlage muss den Schub trotzdem messen (vorher: Stillstand)."""
    from staredit.analysis.transfer import transfer_profile
    H, W = 160, 256
    rng = np.random.default_rng(1)
    tex = (rng.random((H, W)) * 255).astype(np.float32)
    import cv2
    tex = cv2.GaussianBlur(tex, (0, 0), 3)
    frames = []
    for i in range(10):                                         # Szene A: helles Muster, ruhig
        frames.append(np.clip(tex * 1.2 - 40, 0, 255))
    steps = [16, 10, 7, 5, 4, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
    off = 4                                                     # Arme schon im ersten Bild oben angeschnitten
    for k, s in enumerate(steps):
        f = _arms(H, W, off)
        frames.append(_streaky(f, k) if k < 4 else f)
        off += s
    path = str(tmp_path / 'schub.mp4')
    p = sp.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', '30',
                  '-i', '-', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', path], stdin=sp.PIPE)
    p.stdin.write(np.stack([np.repeat(np.clip(f, 0, 255).astype(np.uint8)[..., None], 3, 2) for f in frames]).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    prof = transfer_profile(path, cuts=[10 / 30.0], glitch_scan=True)
    assert prof['bounds'][1] == 10
    dy = [c[1] * W for c in prof['cam'][11:18]]                 # cam[i]: Bewegung von Bild i-1 nach i
    want = steps[0:7]
    assert sum(dy) > 0.75 * sum(want), (dy, want)
    assert dy[0] > dy[3] > 0                                    # bremst ab


def _cam(img, ctx_prev=None, **kw):
    e = base.get('ref_camera')
    p = {q.name: q.default for q in e.params}
    p.update(kw)
    rgba = np.dstack([img, np.ones(img.shape[:2], np.float32)])
    ctx = {'t': 0.5, 'px': 1.0, 'fps': 30}
    if ctx_prev is not None:
        q = dict(p)
        q.update(ctx_prev)
        ctx['params_at'] = lambda t: q
    return e.fn(rgba, p, ctx)[..., :3]


def test_kamera_randumbruch():
    img = np.zeros((100, 200, 3), np.float32)
    img[5:20, 60:140] = 0.9                                     # helles Band oben
    out = _cam(img, y=0.4, wrap=1, shutter=0.0)                 # 80 px nach unten
    assert out[85:100, 60:140].mean() > 0.6
    nowrap = _cam(img, y=0.45, shutter=0.0)                     # 90 px: oben füllt der Rand, kein Band
    assert nowrap[0:4, 60:140].mean() < 0.1
    wr = _cam(img, y=0.45, wrap=1, shutter=0.0)                 # mit Umbruch: Band kommt oben wieder herein
    assert wr[0:10, 60:140].mean() > 0.3


def test_kamera_spalten_nachzug_nur_an_hellen_stellen():
    img = np.zeros((120, 200, 3), np.float32)
    img[40:55, 40:160] = 0.95                                   # heller Arm
    plain = _cam(img, ctx_prev={'y': 0.0}, y=0.06, shutter=0.0)
    drag = _cam(img, ctx_prev={'y': 0.0}, y=0.06, shutter=0.0, drag=1.0, drag_frames=3.0, drag_band=40.0)
    bright_plain = (plain[..., 0] > 0.5).sum()
    bright_drag = (drag[..., 0] > 0.5).sum()
    assert bright_drag > 1.3 * bright_plain                     # helle Treppen-Streifen
    assert drag[:, :30].max() < 0.05 and drag[:, 170:].max() < 0.05   # Dunkles bleibt dunkel
    cols = (drag[..., 0] > 0.5).sum(0)[45:155]
    assert cols.std() > 1.0                                     # Spalten unterschiedlich lang (Treppen)
    still = _cam(img, ctx_prev={'y': 0.06}, y=0.06, shutter=0.0, drag=1.0)
    assert np.allclose(still, plain, atol=1e-5)                 # ohne Bewegung kein Nachzug


def test_ueberblenden_nach_helligkeit():
    from staredit import transitions
    A = np.zeros((60, 90, 4), np.float32)
    A[..., :3] = 0.08
    A[:, :40, :3] = 0.9                                         # helle Person links
    A[..., 3] = 1
    B = np.zeros((60, 90, 4), np.float32)
    B[..., :3] = 0.04
    B[20:40, 60:80, :3] = 0.95                                  # Lichtfleck rechts
    B[..., 3] = 1
    tr = {'type': 'dissolve', 'curve': 'linear', 'params': {'mode': 'luma'}}
    early = transitions.apply(tr, A, B, 0.3, {})
    assert early[25:35, 64:76, 0].mean() > 0.4                  # Licht des neuen Bildes kommt zuerst
    assert early[5:15, 50:58, 0].mean() < 0.1                   # Dunkles bleibt dunkel
    assert early[:, :30, 0].mean() > 0.6                        # Helles des alten Bildes bleibt noch
    late = transitions.apply(tr, A, B, 0.8, {})
    assert late[:, :30, 0].mean() < early[:, :30, 0].mean()
    end = transitions.apply(tr, A, B, 1.0, {})
    assert np.allclose(end[..., :3], B[..., :3], atol=0.02)


def test_kantenlicht_nur_auf_der_lichtseite():
    e = base.get('rim_light')
    p = {q.name: q.default for q in e.params}
    p.update(source=[0.5, 0.0], intensity=1.0, width=20.0, spread=0.0, texture=0.0)
    H, W = 120, 200
    a = np.zeros((H, W), np.float32)
    a[30:110, 60:140] = 1.0                                     # Person (Rechteck), Licht von oben
    rgba = np.dstack([np.full((H, W, 3), 0.05, np.float32) * a[..., None], a])
    out = e.fn(rgba, p, {'t': 0.0, 'px': 1.0})
    top = out[31:36, 80:120, 0].mean()
    bottom = out[104:109, 80:120, 0].mean()
    assert top > 0.3 and bottom < 0.08                          # Lichtseite hell, Gegenseite nicht
    assert out[60:80, 90:110, 0].max() < 0.08                   # Mitte bleibt dunkel (kein Umriss-Strich innen)
    assert np.all(out[..., 0][a == 0] == 0)                     # außerhalb der Person nichts


def test_kamera_randumbruch_mit_randschutz():
    """Umbruch im sichtbaren Bild, auch bei Randschutz-Zoom: das Band kommt unten wieder herein"""
    img = np.zeros((100, 200, 3), np.float32)
    img[30:45, 60:140] = 0.9
    out = _cam(img, y=-0.25, wrap=1, shutter=0.0, cover=1.4)     # 50 px nach oben
    assert out[:, 60:140].max() > 0.6
    rows = np.where(out[:, 100, 0] > 0.5)[0]
    assert rows.max() > 80                                      # unten wieder herein


def test_kamera_randumbruch_nur_helle_stellen():
    img = np.full((100, 200, 3), 0.25, np.float32)              # grauer Dunst
    img[5:20, 60:140] = 0.95                                    # helles Band oben
    out = _cam(img, y=-0.15, wrap=1, wrap_key=1.0, shutter=0.0)  # 30 px nach oben: oberes Drittel kommt unten herein
    assert out[77:88, 60:140].mean() > 0.6                      # helles Band unten wieder da (Zeilen 75–90)
    assert abs(out[72:100, 0:40].mean() - 0.25) < 0.03          # Dunst im Umbruch = normales Bild: keine harte Kante
    assert abs(out[30:60, 0:40].mean() - 0.25) < 0.02           # Rest unverändert


def test_kamera_nachzug_im_ersten_bild_des_clips():
    """Erstes Bild eines Clips (kein voriges Bild): Nachzug aus der Bewegung zum nächsten Bild"""
    e = base.get('ref_camera')
    img = np.zeros((120, 200, 3), np.float32)
    img[40:55, 40:160] = 0.95
    p = {q.name: q.default for q in e.params}
    p.update(y=0.06, shutter=0.0, drag=1.0, drag_frames=3.0, drag_band=40.0)
    nxt = dict(p, y=0.0)
    rgba = np.dstack([img, np.ones(img.shape[:2], np.float32)])
    ctx = {'t': 0.0, 'px': 1.0, 'fps': 30, 'params_at': lambda t: nxt if t > 1e-6 else p}
    first = e.fn(rgba, p, ctx)[..., :3]
    plain = _cam(img, y=0.06, shutter=0.0)
    assert (first[..., 0] > 0.5).sum() > 1.3 * (plain[..., 0] > 0.5).sum()


def test_kamera_randumbruch_weich_ausblenden():
    img = np.full((100, 200, 3), 0.2, np.float32)
    img[5:20, 60:140] = 0.95
    full = _cam(img, y=-0.15, wrap=1, wrap_key=1.0, shutter=0.0)
    half = _cam(img, y=-0.15, wrap=1, wrap_key=1.0, wrap_mix=0.5, shutter=0.0)
    off = _cam(img, y=-0.15, wrap=1, wrap_key=1.0, wrap_mix=0.0, shutter=0.0)
    plain = _cam(img, y=-0.15, shutter=0.0)
    assert np.allclose(off, plain, atol=1e-4)                   # Umbruch ganz aus = normales Bild
    b = (slice(77, 88), slice(60, 140))
    assert off[b].mean() < half[b].mean() < full[b].mean()


def test_buehnenlicht_weich():
    """Weichheit: Strahlen breiter und verlaufend (kleinere Helligkeitssprünge quer zum Strahl), Licht bleibt da"""
    e = base.get('stage_light')
    img = np.zeros((200, 300, 3), np.float32)
    p = {q.name: q.default for q in e.params}
    p.update(position=[0.5, 0.2], intensity=1.0, size=0.05, rays=1.4, ray_count=7, ray_spread=0.6, ray_length=1.0,
             ray_dir=90.0, star=0.6, star_points=4)
    hard = e.fn(img, dict(p, softness=0.0), {'t': 0.0})[..., 1]
    soft = e.fn(img, dict(p, softness=1.0), {'t': 0.0})[..., 1]
    row_h, row_s = hard[150], soft[150]                        # quer durch die Strahlen unterhalb der Lampe
    assert np.abs(np.diff(row_s)).max() < 0.6 * np.abs(np.diff(row_h)).max()
    assert soft.mean() > 0.4 * hard.mean()
