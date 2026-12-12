#!/usr/bin/env python3
"""Felix-S/W v17 = v16 (Timing, Schnitte, Helligkeitskurve, Bewegung, Pulli, Ton) mit drei Änderungen (render_v16.py bleibt):

* Kein Aufkleber-Umriss: Maske um EDGE_R px verkleinert und mit EDGE_SIG px Gauß weich (matte17), der Saum bekommt den Ton
  aus dem Körperinneren (keine Mischpixel der Quelle), kein Kantenlicht, kein dunkles Randband, kein Nachschärfen der Kante.
* Lichtkugeln (Kreis, Ring, waagerechte Linie, Linsen-Geister) ersetzt durch weiches, unregelmäßiges Leuchten (glow17,
  großer Gauß-Bloom, Screen) am Bildrand oder hinter Felix; Strahlen dezenter (RAYS17).
* Gesicht weniger glatt: Aufheller-Schleier im Kopf fast aus (FACE_PROT17), zeitlicher Filter schwächer (TEMP_W 0,25).

Felix-S/W v16 = v15 (Pulli, Gesicht, Ton, Schnittfolge) mit diesen Änderungen (render_v15.py bleibt):

* Anfang (0–0,6 s) und Wiederholung (5,18–5,78 s): echtes, bewegtes Felix-Material statt Bühne/Silhouette/Funken,
  dunkel und ruhig, Zoom 1,00 -> 1,04 exponentiell, nur weicher Lichtschimmer.
* Lebendigere Quellstellen und echtes Tempo 1,0 statt Zeitlupe 0,5 in den ruhigen Szenen (SRC16, 120-fps-Fenster clips120_v16).
* Kamera-Impulse am Schlag: plötzlicher Start, klingen in ~22 Bildern exponentiell aus (Zoom-Schub + Versatz),
  keine Drehung, kein Rauschen; Lichtstrahlen schwenken langsam.
* Helligkeit je Bild wie die Vorlage (Rohbild-Index, rechte 20 % weg, 160x100): in den 15 Übergangsfenstern und im
  Anfang voll, sonst Zug zur geglätteten Vorlage (FOLLOW_PULL). Abdunkeln = Multiplizieren, Aufhellen = weicher Bloom.
* Übergänge nur noch mit Bewegungsunschärfe, Aufheller, Abblenden und weichen hellen Streifen (keine Platten,
  keine Doppelbelichtung, kein Durchscheinen).

Felix-S/W v15 = v14 (Gesicht, Schnittfolge, Übergangs-Timing, Ton, Look) mit fünf Änderungen (render_v14.py bleibt):

* Pulli: Quellbild außerhalb des Kopfs vor jeder Tonkurve entrauscht/entblockt (Non-Local-Means). Pulli-Maske
  (Freistellung, dunkler Stoff, ohne Kopf/Haut): tiefschwarz und glatt (Grundton <= ~55), nur dünne Glanzkanten an
  Falten (Hochpass der entrauschten Quelle), weicher Licht-Verlauf (Gauß) statt Lack-Flecken; vom Tonwert-Abgleich,
  Nachschärfen, Korn und Überbelichten der Übergänge ausgenommen. 7,15–7,5 s: Gauß-Licht wandert weich über den Pulli.
* Glitch: statt grauer Treppen-Blöcke dünne helle scharfe Streifen aus dem echten Bild (2–14 px hoch, 80–600 px
  breit, 20–150 px seitlich versetzt, dazu wenige Platten 20–40 px an hellen Gliedmaßen), 5–25 je Bild, nur am Körper.
* Glitzer: erst dünner flackernder Strom in der Körpermitte, dann nur an der Kontur entlang (keine Füllung).
* Anfang (0–0,6 s, Wiederholung 5,18–5,78 s): dunkle Weitwinkel-Bühne, hohe weiche Lichtsäule, Felix klein als
  Silhouette darin, 4 Funken-Cluster am Rand, Push-in 1,00 -> 1,03. Übergang 0,53 s bleibt.
* Kamera nur aus Drift + exponentiell ausklingenden Stößen (kein Rauschen, Drehung 0). Felix' Körperbahn aus der
  Quelle geglättet (STAB_*), Blitze +2 Bilder (8,97 / 10,02 s), Licht-Kerne heller (Anteil > 240 ~2 %).

Felix-S/W v14 = v13 (Kamera, Effekte, Timing, Ton) mit natürlichem Gesicht wie v11 (render_v13.py bleibt unverändert).

* Ein Resampling: Felix kommt je Bewegungs-Unterbild mit EINER Affin-Transformation (Quelle -> Szene -> Kamera
  zusammengefasst, Lanczos) direkt aus dem Originalbild ins Ausgabebild; die CubicPath-Korrektur steckt in derselben
  Abbildung (cv2.remap). Licht/Hintergrund/Glitzer sind gerechnete Ebenen und laufen wie bisher mit der Kamera.
* Kopfmaske (Gesicht + Haare + Hals, Gesichtsspur ∩ Freistellung): darin kein CLAHE, keine Hand-/Hautzeichnung,
  kein Szenen-Schärfen, keine Haut-Kurve von v12 (Gesicht wie v11), kein Korn, keine Datamosh-Blöcke/Risse,
  am Ende ein schwacher Unsharp (0,35, sigma 0,8; Profil-Shot C 0,15). Schärfe-Ziel (Vorlage) nur außerhalb des Kopfs.
* Zeitlicher Filter im Kopf: Mittel aus Quellbild und bewegungskompensiertem Vorbild (DIS-Fluss, Fehler-gewichtet).
* Kamera-Drehung nur noch in den Übergängen (sonst 0), Schärfen und Korn einmal am Ende.
    STAREDIT_RVM=… python3 render_v14.py PROJEKT_DIR FACES.json OUT.mp4 --cache DIR --ref-curve VORLAGE_CLEAN.mp4
        --ref-orig VORLAGE.mov --audio V9.mp4         Prüfung: v14/facecrops.py, v13/motion.py, v13/rep13.py

Felix-S/W v13 = v12 mit neuer Bewegungsschicht (render_v12.py bleibt unverändert). Look, Effekte, Timing, Ton gleich.

* Kamera ohne Zittern: Handkamera aus tiefpassgefiltertem Rauschen (Korrelation ~15 Bilder), Kreisen nach den Drops
  ersetzt durch glattes Gleiten (Smootherstep), Schlag-Impulse als kritisch gedämpfte Feder (tau 9 Bilder: Start am
  Schlag, gleitet ohne Nachschwingen aus), Übergangs-Zoom/-Versatz des neuen Shots gleitet exponentiell aus (24 Bilder).
* Bewegungsunschärfe in jedem Bild: Verschluss 288° (Übergänge 180° wie v12), Unterbild alle ~2 px Weg;
  das Schärfe-Ziel hängt vom Bildtempo ab (ECC wie die Prüfung), Bewegungsunschärfe wird nicht mehr weggeschärft.
* Quelle: Bahn durch die echten 30-fps-Bilder als Kurve statt Knick alle 4 Bilder (smoothsrc.CubicPath, SMOOTH_SRC).
    STAREDIT_RVM=… python3 render_v13.py PROJEKT_DIR FACES.json OUT.mp4 --cache DIR --ref-curve VORLAGE_CLEAN.mp4
        --ref-orig VORLAGE.mov --audio V9.mp4         Messung: v13/motion.py, v13/rep13.py, v13/mplot.py

Felix-S/W v10: v9 (Material, Ton, Schnittfolge, Look) mit neuen Übergängen nach der Hyunjin-Vorlage (TikTok 4494a0b0).

Neu gegenüber v9 (render_v9.py bleibt unverändert):
* Übergänge wie die Vorlage: der neue Shot kommt stark vergrößert und waagerecht verwischt herein (helle Körperteile
  groß verschmiert) und wird über 8–19 Bilder scharf (Zoom mit leichtem Überschwingen, Unschärfe nimmt ab);
  Datamosh-Blöcke und Scanline-Risse liegen mitten im Übergang. Kein Rauschen, kein harter Sprung auf ein scharfes
  Bild. Drops (3,0 s / 8,2 s) je 19 Bilder, vorher zoomt der alte Shot verwischt ins Dunkel.
* Keine Weißblitze mehr: bei 3,9 s / 8,9 s wächst ein Bloom von der Lichtquelle über Felix, der Schnitt liegt darin,
  danach schrumpft er. Helligkeit je Bild an die Vorlage angeglichen (Gamma außerhalb des Gesichts, höchstens ~92/255).
* Dauernde Handkamera (Drift, Wackeln, leichte Drehung) mit Bewegungsunschärfe in jedem Shot.
* Glitzer entsteht über ~8 Bilder an der ganzen Körperkontur, breitet sich mit der Bewegung aus und füllt den Körper.
* Kantenlicht nur von der Lichtquelle (heller Umriss aus der Quelle wird entfernt), Schwarz tiefer.

    STAREDIT_RVM=… python3 render_v10.py PROJEKT_DIR FACES.json OUT.mp4 --cache DIR --ref-curve VORLAGE.mp4 [--audio V9.mp4]
    … --t0 2.9 --t1 3.4   (Teststück)    … --stills 3.1,4.5 --ref VORLAGE.mp4   (Einzelbilder neben der Vorlage)
"""
import argparse
import json
import math
import os
import hashlib
import subprocess
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

W, H = 1672, 1080
FPS = 60
SS = 1.25                                    # Szene größer rechnen; die Kamera verkleinert danach (bleibt scharf)
WS, HS = int(round(W * SS / 2)) * 2, int(round(H * SS / 2)) * 2
LOOP = 311 / 60.0
SHUTTER = float(os.environ.get('SHUTTER_V13', 0.8))
SMOOTH_SRC = float(os.environ.get('SMOOTH_SRC', 1.0))
SHUTTER_TR = float(os.environ.get('SHUTTER_TR', 0.5))
HEAD_SHARP = float(os.environ.get('HEAD_SHARP', 0.45))        # v14: Kopf: ein schwacher Unsharp am Ende (Radius <= 1 px)
HEAD_SHARP_SLOT = dict(C=0.25)                                 # Profil-Shot (weiche Quelle): lieber weicher
HEAD_SIG = float(os.environ.get('HEAD_SIG', 1.0))
TEMP_W = float(os.environ.get('TEMP_W', 0.25))                 # v14: zeitlicher Filter im Kopf (Anteil Vorbild; v17: 0,25 statt 0,5)
ROT_TR_ONLY = os.environ.get('ROT_ALL') is None                # v14: Kamera-Drehung nur in Übergängen (mit ROT_TR=1)
ROT_OFF = os.environ.get('ROT_TR') is None and os.environ.get('ROT_ALL') is None   # v14 Standard: keine Kamera-Drehung
CLAHE_SCENE = os.environ.get('CLAHE_SCREEN') is None            # v14: CLAHE-Kacheln an der Szene statt am Bildraster
ROT_RAMP = float(os.environ.get('ROT_RAMP', 0.15))             # v14: Ein-/Ausblenden der Drehung am Übergang (s)
# ---- v15
CAM15 = os.environ.get('CAM14') is None                         # Kamera nur aus Drift + Impulsen (CAM14=1: Kamera wie v14)
KICK15_TAU = float(os.environ.get('KICK15_TAU', 12.0)) / 60     # Schlag-Impuls: Zeitkonstante (Bilder)
KICK15_Z = float(os.environ.get('KICK15_Z', 0.030))             # Zoom-Stoß je Schlag
KICK15_XY = float(os.environ.get('KICK15_XY', 0.7))             # Schub je Schlag (Anteil von v14)
INTRO = os.environ.get('INTRO15') is not None                   # v16: Bühne aus (echtes Material am Anfang)
INTRO_Z = 1.0                                                   # Grundzoom der Bühne (Szene füllt das Bild)
INTRO_SCALE = float(os.environ.get('INTRO_SCALE', 0.30))        # Felix in der Bühne: Anteil der normalen Größe
INTRO_X, INTRO_Y = 0.45, 0.40                                   # Gesicht in der Bühne (Anteil Bildbreite/-höhe)
DENOISE = float(os.environ.get('DENOISE', 7.0))                 # Non-Local-Means-Stärke für Kleidung/Hintergrund (0 = aus)
PULLI = os.environ.get('PULLI14') is None                       # Pulli tiefschwarz + Glanzkanten
STRIPS15 = os.environ.get('BLOCKS14') is None                   # Glitch als helle Streifen statt grauer Blöcke
GLIT15 = os.environ.get('GLIT14') is None                       # Glitzer nur Strom + Kontur
FLASH_SHIFT = int(os.environ.get('FLASH_SHIFT', 2))             # Blitze so viele Bilder später
HOT240 = float(os.environ.get('HOT240', 1.0))                   # Licht-Kerne heller (0 = aus)
HOT_LO, HOT_HI = float(os.environ.get('HOT_LO', 0.36)), float(os.environ.get('HOT_HI', 0.68))
INTRO_SIL, INTRO_SIL_F = 0.22, 0.30                              # Silhouette: Helligkeit Körper / Gesicht
RAISE_CAP0, RAISE_CAP1 = float(os.environ.get('RAISE_CAP0', 0.05)), float(os.environ.get('RAISE_CAP1', 0.9))
MIDC_C, MIDC_A = float(os.environ.get('MIDC_C', 0.25)), float(os.environ.get('MIDC_A', 0.42))
BR_T = float(os.environ.get('BR_T', 1.07))                        # v15: Mittel etwas unter der Vorlage (Pulli dunkel -> Rest würde sonst grau)
INTRO_MEAN = float(os.environ.get('INTRO_MEAN', 42.5)) / 255      # mittlere Helligkeit der Bühne (Nutzer: ~44)
PULLI_LIGHT = float(os.environ.get('PULLI_LIGHT', 0.30))       # 7,15–7,5 s: Licht auf dem Pulli (weich)
PB_LO, PB_HI = 0.06, 0.20
SK_LO, SK_HI = 0.44, 0.58                                         # Haut in der Quelle (Hände/Arme > 0,5, Pulli < 0,3)
GL_LO, GL_HI, GL_AMP = float(os.environ.get('GL_LO', 0.07)), float(os.environ.get('GL_HI', 0.17)), float(os.environ.get('GL_AMP', 0.65))
PULLI_LO, PULLI_HI = float(os.environ.get('PULLI_LO', 0.30)), float(os.environ.get('PULLI_HI', 0.42))
STAB = float(os.environ.get('STAB', 1.0))                       # Glättung von Felix' Körperbahn (0 = aus)
STAB_SIG = float(os.environ.get('STAB_SIG', 2.5))               # Gauß-Breite der Bahn-Glättung (Bilder)
STAB_TONE = int(os.environ.get('STAB_TONE', 1))                  # Bahn auf dem Ton des fertigen Bilds messen
STAB_LIN = float(os.environ.get('STAB_LIN', 0.06))              # höchstens 6 % Verzerrung
STAB_PX = float(os.environ.get('STAB_PX', 15.0))                # höchstens 15 Messpixel Schub
CL_FILE = os.environ.get('CL_FILE')                              # r2: Bahn-Korrektur aus der Messung des fertigen Videos (v15/clbuild.py)
_CL = np.load(CL_FILE)['D'] if CL_FILE else None                 # je Bild 3x3 im Messraster (256x160, linke 80 %)
_SM_CL = np.diag([256.0 / (int(W * 0.8) // 2 * 2), 160.0 / H, 1.0])
FOLLOW = os.environ.get('FOLLOW', '1') != '0'                   # v16: Helligkeits-Folger
FOLLOW_PULL = float(os.environ.get('FOLLOW_PULL', 0.35))         # außerhalb der Fenster: Anteil zur geglätteten Vorlage
FOLLOW_REF = os.environ.get('FOLLOW_REF')                         # Vorlage je Rohbild (npz mit m), siehe v16/curves.py
IMP_Z = float(os.environ.get('IMP_Z', 0.030))                    # v16: Zoom-Schub je Schlag
IMP_XY = float(os.environ.get('IMP_XY', 46.0))                   # v16: Versatz je Schlag (Ausgabepixel)
IMP_TAU = float(os.environ.get('IMP_TAU', 7.0)) / 60             # v16: Zeitkonstante (nach ~22 Bildern ausgeklungen)
RAY_SWAY = float(os.environ.get('RAY_SWAY', 0.11))               # v16: Strahlen schwenken (rad)
RAY_M = {(0, 'B'): 1.3, (0, 'C'): 1.6, (0, 'D'): 1.6, (0, 'E'): 1.6, (0, 'F'): 1.3, (0, 'G'): 1.6,
         (1, 'C'): 1.6, (1, 'D'): 1.5, (1, 'E'): 1.4, (1, 'F'): 1.2, (1, 'G'): 1.6}       # je Szene: Ausschlag und Tempo des Schwenks
_RAY_M = [1.0]
INTRO16_Z = float(os.environ.get('INTRO16_Z', 1.04))             # v16: Zoom des Anfangs 1,00 -> 1,04
# ---- v17
EDGE_R = float(os.environ.get('EDGE_R', 3.0))                    # Maske um so viele Ausgabepixel verkleinern
EDGE_SIG = float(os.environ.get('EDGE_SIG', 4.0))                # weiche Kante (Gauß, Ausgabepixel)
RIM17 = float(os.environ.get('RIM17', 0.0))                      # Kantenlicht (v16: 1)
EB17 = float(os.environ.get('EB17', 0.0))                        # dunkles Randband in felix_tone (v16: 1)
RAYS17 = float(os.environ.get('RAYS17', 0.55))                    # Lichtstrahlen dezenter
HZ17 = (18.0, 32.0)                                                # Strahlen unter 18° zur Waagerechten aus, ab 32° voll
GLOW17 = float(os.environ.get('GLOW17', 1.0))                    # weiches Leuchten statt Lichtkugeln (0 = Kugeln wie v16)
FACE_PROT17 = float(os.environ.get('FACE_PROT17', 0.92))         # Aufheller nicht über das Gesicht (v16: 0,5)
HALO17 = float(os.environ.get('HALO17', 12.0))                   # heller Saum der Quelle um Hände/Arme (Ärmel-Schimmer) weg: Reichweite px
EDGE_RC = float(os.environ.get('EDGE_RC', 1.0))                  # Kante nach allen Tonstufen neu mischen (Innen-/Außenton nach weicher Maske)
FACE_DET17 = float(os.environ.get('FACE_DET17', 1.0))            # Gesicht: von der Lichter-Kurve weggedrückte Zeichnung zurück (kein Schärfen)
CLOSE17 = float(os.environ.get('CLOSE17', 6.0))                  # kleine Löcher/Einbuchtungen der Maske schließen (px), bevor sie verkleinert wird
HOT_REF = os.environ.get('HOT_REF')                               # v17: Anteil > 240 je Bild wie v16 (Messung v13/stats.py, Spalte 6)
RAYDIM17 = float(os.environ.get('RAYDIM17', 0.45))                # Strahlen nach dem Tonwert-Abgleich dezenter (der Rang-Abgleich hebt sie sonst wieder auf Weiß)
PMB17 = float(os.environ.get('PMB17', 1.0))                      # Pulli-Schutzmaske = weiche Mischmaske (sonst Linie an der Kante)
PULLI17 = os.environ.get('PULLI16') is None                       # Pulli: Lücken weich füllen, kein Glanz am Rand
POST_CL = os.environ.get('POST_CL')                              # v15: Bildstabilisierung (wie Warp-Stabilizer) aus der Messung des fertigen Videos
_PCL = np.load(POST_CL)['D'] if POST_CL else None                # (v15/clbuild.py): Ganzbild-Warp je Bild gegen das Rest-Wackeln von Felix' Tanz
# v13: Schärfe-Ziel nach Bildtempo (px je Bild bei 320 px Breite, gemessen wie die Prüfung: ECC affin 256x160).
# Ruhige Bilder schärfer, 1,5-4 px weicher (Bewegungsunschärfe wird nicht mehr weggeschärft) -> Vorlage: 58/60/30 %
SPD_V = [0.0, 1.1, 1.9, 3.6, 4.6, 99.0]
SPD_G = [float(x) for x in os.environ.get('SPD_G', '1.25,1.25,0.85,0.85,1.0,1.0').split(',')]


def speed_gain(v):
    return float(np.interp(v, SPD_V, SPD_G))


_ECC_CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)


def frame_speed(prev_small, cur_small):
    """Bildtempo wie die Prüfung: ECC affin (256x160), Länge der Verschiebung, umgerechnet auf 320 px"""
    M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(prev_small, cur_small, M, cv2.MOTION_AFFINE, _ECC_CRIT, None, 5)
    except cv2.error:
        return None
    return float(np.hypot(M[0, 2], M[1, 2])) * 1.25


def small_gray(img):
    return cv2.resize((np.clip(img, 0, 1) * 255).astype(np.float32), (256, 160), interpolation=cv2.INTER_AREA)
DUR = 613 / 60.0
BEAT0, BEAT = 0.615, 0.638                   # gemessen aus dem Ton (94 BPM)
SLOTS = ['A', 'B', 'C', 'D', 'E', 'F', 'F2', 'G']

FACE_H = dict(A=0.17, B=0.22, C=0.21, D=0.25, E=0.21, F=0.23, F2=0.25, G=0.25)    # Gesichtshöhe / Bildhöhe
FACE_Y = dict(A=0.36, B=0.40, C=0.30, D=0.34, E=0.30, F=0.30, F2=0.33, G=0.32)
FACE_X = dict(A=0.50, B=0.50, C=0.46, D=0.50, E=0.47, F=0.50, F2=0.52, G=0.53)
MAG_MAX = 1.75                               # höchstens so stark vergrößern (Ausgabepixel je Quellpixel)
PAD_T = 0.30                                 # Quellbilder vor/nach jeder Szene (Übergänge)

LOOK = dict(black=0.02, white=0.95, gamma=0.85, clahe=0.55, hi_boost=0.10, sharp=1.25, sharp_face=0.5, rim=0.95)

rng_global = np.random.default_rng(7)


# ------------------------------------------------------------------------------------------------ Hilfen
def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def env(t, t0, t1, t2, t3):
    """0 vor t0, steigt bis t1 auf 1, hält bis t2, fällt bis t3 auf 0"""
    if t < t0 or t >= t3:
        return 0.0
    if t < t1:
        return float(sstep(t0, t1, t))
    if t <= t2:
        return 1.0
    return float(1 - sstep(t2, t3, t))


def hit(t, t0, amp, tau=0.05):
    """harter Einsatz bei t0, danach abklingend (Blitz)"""
    d = t - t0
    if d < -0.5 / FPS or d > 8 * tau:
        return 0.0
    return amp * math.exp(-max(d, 0) / tau)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def beats():
    b = []
    t = BEAT0
    while t > BEAT:
        t -= BEAT
    while t < DUR + BEAT:
        b.append(t)
        t += BEAT
    return np.array(b)


BEATS = beats()
OFFBEATS = BEATS + BEAT / 2


# ------------------------------------------------------------------------------------------------ Szenen
class Shot:
    def __init__(self, i, clip, media, faces):
        self.i = i
        self.slot = SLOTS[i % 8]
        self.round = i // 8
        self.start = clip['start']
        self.dur = clip['dur']
        self.src_in = clip['src_in']
        self.speed = clip['time']['speed']
        self.path = media['path']
        self.fps = media['fps']
        self.nfr = media['nb_frames']
        self.sw, self.sh = media['width'], media['height']
        base = os.path.basename(self.path).replace('_120', '').split('.')[0]
        self.key = base + ('_v16' if 'clips120_v16' in self.path else '')   # v16: eigener Cache für neue Fenster
        self.face = faces[base]
        crop = self.face.get('crop') or [0, 0, self.sw, self.sh]
        self.crop = crop
        self.frames = None
        self.alpha = None
        self.f0 = None
        # Gesicht (Quellpixel) über die ganze Szene geglättet
        tt = np.array(self.face['t'])
        s0 = self.src_t(self.start - PAD_T)
        s1 = self.src_t(self.start + self.dur + PAD_T)
        ts = np.linspace(s0, s1, 40)
        cx = np.interp(ts, tt, self.face['cx']) * crop[2] + crop[0]
        cy = np.interp(ts, tt, self.face['cy']) * crop[3] + crop[1]
        fh = np.interp(ts, tt, self.face['h']) * crop[3]
        k = np.ones(9) / 9.0
        pad = lambda a: np.convolve(np.pad(a, 4, mode='edge'), k, mode='valid')
        self.ft, self.fx, self.fy = ts, pad(cx), pad(cy)
        sel = (ts >= self.src_t(self.start)) & (ts <= self.src_t(self.start + self.dur))
        self.fh = float(np.median(fh[sel])) if sel.any() else float(np.median(fh))
        self.mag = min(MAG_MAX, FACE_H[self.slot] * H / self.fh)

    def src_t(self, t):
        return self.src_in + (t - self.start) * self.speed

    def src_index(self, t):
        return int(np.clip(round(self.src_t(t) * self.fps), 0, self.nfr - 1))

    def face_src(self, t):
        s = self.src_t(t)
        return float(np.interp(s, self.ft, self.fx)), float(np.interp(s, self.ft, self.fy))

    def load(self, cache):
        if self.frames is not None:
            return
        a = self.src_index(self.start - PAD_T)
        b = self.src_index(self.start + self.dur + PAD_T)
        n = b - a + 1
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.5f' % (a / self.fps - 0.25 / self.fps), '-i', self.path,
                              '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                             capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, self.sh, self.sw)
        self.frames, self.f0 = fr, a
        cf = os.path.join(cache, 'alpha_%s_%d_%d.npz' % (self.key, a, a + len(fr) - 1))
        if os.path.exists(cf):
            self.alpha = np.load(cf)['a']
        else:
            self.alpha = rvm_sequence(fr)
            np.savez_compressed(cf, a=self.alpha)
        # Rand der gültigen Quelle weich ausblenden (keine harte Schnittkante am Körper)
        x0, y0, cw, ch = self.crop
        m = np.ones((self.sh, self.sw), np.float32)
        yy = np.arange(self.sh, dtype=np.float32)[:, None]
        xx = np.arange(self.sw, dtype=np.float32)[None, :]
        fade = 40.0
        m *= np.clip((yy - y0) / fade, 0, 1) * np.clip((y0 + ch - 1 - yy) / fade, 0, 1)
        m *= np.clip((xx - x0) / fade, 0, 1) * np.clip((x0 + cw - 1 - xx) / fade, 0, 1)
        self.valid = m

    def unload(self):
        self.frames = self.alpha = None
        self.stab = None
        self.cpath = None
        self._tc = {}
        self._asrc = {}

    def head_box(self, t):
        """Kopfbereich in Quellpixeln (Gesicht, Haare, Hals)"""
        fx, fy = self.face_src(t)
        fh = self.fh
        x0, x1 = int(max(0, fx - 1.35 * fh)), int(min(self.sw, fx + 1.35 * fh))
        y0, y1 = int(max(0, fy - 1.6 * fh)), int(min(self.sh, fy + 1.7 * fh))
        return x0, y0, x1, y1

    def temporal(self, k, t):
        """v14: Kopf zeitlich beruhigt: Quellbild k gemittelt mit dem bewegungskompensierten Bild k-1 (DIS-Fluss).
        Wo der Ausgleich nicht passt (Verdeckung, schnelle Hand), bleibt das Quellbild. Rückgabe float32 0..255."""
        tc = getattr(self, '_tc', None)
        if tc is None:
            tc = self._tc = {}
        if k in tc:
            return tc[k]
        cur = self.frames[k].astype(np.float32)
        if TEMP_W > 0 and k > 0:
            x0, y0, x1, y1 = self.head_box(t)
            if x1 - x0 > 32 and y1 - y0 > 32:
                c8 = np.ascontiguousarray(self.frames[k][y0:y1, x0:x1])
                p8 = np.ascontiguousarray(self.frames[k - 1][y0:y1, x0:x1])
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
                fl = dis.calc(c8, p8, None)                       # c(x) ~ p(x + fl)
                hh, ww = c8.shape
                gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
                pw = cv2.remap(p8.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LANCZOS4,
                               borderMode=cv2.BORDER_REPLICATE)
                cf = cur[y0:y1, x0:x1]
                err = cv2.GaussianBlur(np.abs(cf - pw), (0, 0), 2.0)
                w = TEMP_W * np.exp(-(err / 7.0) ** 2)
                fe = 0.18 * self.fh                               # Rand des Kastens weich
                wy = np.clip(np.minimum(np.arange(hh), hh - 1 - np.arange(hh)) / fe, 0, 1)
                wx = np.clip(np.minimum(np.arange(ww), ww - 1 - np.arange(ww)) / fe, 0, 1)
                w = w * (wy[:, None] * wx[None, :]).astype(np.float32)
                cur = cur.copy()
                cur[y0:y1, x0:x1] = cf + (pw - cf) * w
        if DENOISE > 0:                                           # v15: Kleidung/Hintergrund entrauschen + entblocken (vor jeder Kurve)
            cur = self.denoise(cur, k, t)
        if len(tc) > 6:
            tc.pop(next(iter(tc)))
        tc[k] = cur
        return cur

    def denoise(self, cur, k, t):
        """v15: Non-Local-Means auf dem Körper-Ausschnitt (Kompressionsblöcke, Strick-Rauschen), Kopf bleibt wie v14"""
        am = self.alpha[k] > 12
        ys, xs = np.nonzero(am[::8, ::8])
        if len(ys) < 10:
            return cur
        y0, y1 = max(0, ys.min() * 8 - 24), min(self.sh, ys.max() * 8 + 32)
        x0, x1 = max(0, xs.min() * 8 - 24), min(self.sw, xs.max() * 8 + 32)
        c8 = np.clip(cur[y0:y1, x0:x1] + 0.5, 0, 255).astype(np.uint8)
        dn = cv2.fastNlMeansDenoising(c8, None, DENOISE, 5, 15).astype(np.float32)
        fx, fy = self.face_src(t)
        hm = head_region((self.sh, self.sw), fx, fy, self.fh, q=8)[y0:y1, x0:x1]
        hm = np.clip(hm * 1.3, 0, 1)
        out = cur.copy()
        out[y0:y1, x0:x1] = dn + (cur[y0:y1, x0:x1] - dn) * hm
        return out

    def intro_fade(self, t):
        """v15: Anfang: Felix läuft unten weich in den Dunst aus (keine Schnittkante der Quelle mitten im Bild)"""
        fx, fy = self.face_src(t)
        y = np.arange(self.sh, dtype=np.float32)[:, None]
        e = min(fy + 5.2 * self.fh, self.crop[1] + self.crop[3] - 60)    # vor der unteren Kante der Quelle
        return (1 - sstep(e - 2.6 * self.fh, e, y)).astype(np.float32)

    def stab_table(self, cache):
        """v15: Körperbahn glätten. Je Ausgabebild die Bewegung von Felix gemessen wie die Prüfung (ECC affin auf
        256x160, nur Felix vor Schwarz, feste Kamera), Bahn je Shot mit Gauß (STAB_SIG Bilder) geglättet.
        Rückgabe {Bild n: 3x3 Korrektur in Szenenpixeln} (wird vor Quelle -> Szene gesetzt, kein zusätzliches Resampling)"""
        from scipy.ndimage import gaussian_filter1d
        n0 = int(math.floor((self.start - PAD_T) * FPS))
        n1 = int(math.ceil((self.start + self.dur + PAD_T) * FPS))
        tag = ('' if (STAB_LIN, STAB_PX) == (0.03, 5.0) else '_%.3f_%.1f' % (STAB_LIN, STAB_PX)) + ('_t' if STAB_TONE else '') + '_lf'
        if '_v16' in self.key:                                    # v16: neue Schnittpunkte -> eigener Cache je Quellstelle
            tag += '_s%.3f_%.2f' % (self.src_in, self.speed)
        cf = os.path.join(cache, 'stab15_%s_%d_%d_%d_%.2f_%d_%d%s.npz' % (self.key, self.i, n0, n1, STAB_SIG, int(INTRO), int(SMOOTH_SRC > 0), tag))
        if os.path.exists(cf):
            d = np.load(cf)
            self.stab_lf = {int(n): v for n, v in zip(d['n'], d['LF'])}
            return {int(n): C for n, C in zip(d['n'], d['C'])}
        cw = int(W * 0.8) // 2 * 2
        Sm = np.diag([256.0 / cw, 160.0 / H, 1.0])
        Cam = a3(cam_matrix(camera(self.start + 0.5 * self.dur, self)))
        K = Sm @ Cam
        q = 4
        Q = np.diag([float(q), float(q), 1.0])
        if SMOOTH_SRC > 0 and getattr(self, 'cpath', None) is None:
            from smoothsrc import CubicPath
            self.cpath = CubicPath(self.frames, self.alpha, self.f0, phase=0, gain=SMOOTH_SRC)
        imgs, fpos = [], []
        for n in range(n0, n1):
            t = n / FPS
            k = int(np.clip(self.src_index(t) - self.f0, 0, len(self.frames) - 1))
            al = self.alpha[k].astype(np.float32) / 255
            if INTRO and self.slot == 'A':
                al = al * self.intro_fade(t)
            fr_ = self.frames[k].astype(np.float32)
            if STAB_TONE:                                          # wie das fertige Bild: Pulli dunkel, Haut/Gesicht hell
                gn = fr_ / 255.0
                fr_ = (0.05 + sstep(PULLI_LO, PULLI_HI, gn) * gn) * 255.0
            x = cv2.resize(fr_ * al, (self.sw // q, self.sh // q), interpolation=cv2.INTER_AREA)
            corr = self.cpath.corr(k) if SMOOTH_SRC > 0 else None
            c4 = None if corr is None else cv2.resize(corr, (self.sw // q, self.sh // q), interpolation=cv2.INTER_AREA) / q
            M, tx_, ty_, _ = scene_M(self, t)
            fpos.append((tx_, ty_))
            imgs.append(warp_corr(x, (K @ a3(M) @ Q)[:2], c4, (256, 160)))
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        T = [np.eye(3)]
        for i in range(1, len(imgs)):
            A = np.eye(3)
            if imgs[i - 1].max() > 5 and imgs[i].max() > 5:
                Mx = np.eye(2, 3, dtype=np.float32)
                try:
                    cc, Mx = cv2.findTransformECC(imgs[i - 1], imgs[i], Mx, cv2.MOTION_AFFINE, crit, None, 5)
                    if cc > 0.5:
                        A = a3(Mx)
                except cv2.error:
                    pass
            T.append(A @ T[-1])                                   # Inhalt aus dem ersten Bild liegt jetzt bei T x
        T = np.array(T)
        c = np.array([128.0, 80.0, 1.0])
        p = np.array([(Ti @ c)[:2] for Ti in T])
        L = T[:, :2, :2].reshape(-1, 4)
        ps = gaussian_filter1d(p, STAB_SIG, axis=0, mode='nearest')
        Ls = gaussian_filter1d(L, STAB_SIG, axis=0, mode='nearest')
        Ki = np.linalg.inv(K)
        out_n, out_C = [], []
        for i, n in enumerate(range(n0, n1)):
            Cl = Ls[i].reshape(2, 2) @ np.linalg.inv(L[i].reshape(2, 2))
            Cl = np.eye(2) + np.clip(Cl - np.eye(2), -STAB_LIN, STAB_LIN)
            dp = ps[i] - p[i]
            nd = float(np.linalg.norm(dp))
            if nd > STAB_PX:
                dp = dp * STAB_PX / nd
            C = np.eye(3)
            C[:2, :2] = Cl
            C[:2, 2] = p[i] + dp - Cl @ p[i]
            C = np.eye(3) + STAB * (C - np.eye(3))
            out_n.append(n)
            out_C.append(Ki @ C @ K)                              # Messraster -> Szenenpixel
        # r2: Lichter hängen am Gesicht. Gesicht nach der Korrektur zeitlich glätten, sonst bekommen die Lichter das
        # Gegen-Zittern der Korrektur ab (Messung: Bild-zu-Bild-Zittern im fertigen Video, Felix allein ist ruhig)
        fp = np.array(fpos)
        fc = np.array([(Cs @ np.array([f_[0], f_[1], 1.0]))[:2] for Cs, f_ in zip(out_C, fp)])
        fcs = gaussian_filter1d(fc, 4.0, axis=0, mode='nearest')
        LF = (fcs - fp).astype(np.float32)
        np.savez(cf, n=np.array(out_n), C=np.array(out_C), LF=LF)
        self.stab_lf = dict(zip(out_n, LF))
        return dict(zip(out_n, out_C))

    def alpha_src(self, k):
        """Freistellung in Quellpixeln (wie v13: 5x5 erodiert, gültiger Bereich weich), float32 0..1"""
        ac = getattr(self, '_asrc', None)
        if ac is None:
            ac = self._asrc = {}
        if k not in ac:
            if len(ac) > 4:
                ac.pop(next(iter(ac)))
            ac[k] = cv2.erode(self.alpha[k], np.ones((5, 5), np.uint8)).astype(np.float32) / 255 * self.valid
        return ac[k]

    def get_src(self, t):
        """v14: Quellbild (Kopf zeitlich beruhigt), Alpha und CubicPath-Korrektur (oder None) – ohne Resampling"""
        k = int(np.clip(self.src_index(t) - self.f0, 0, len(self.frames) - 1))
        corr = None
        if SMOOTH_SRC > 0:
            if getattr(self, 'cpath', None) is None:
                from smoothsrc import CubicPath
                self.cpath = CubicPath(self.frames, self.alpha, self.f0, phase=0, gain=SMOOTH_SRC)
            corr = self.cpath.corr(k)
        return self.temporal(k, t), self.alpha_src(k), corr

    def get(self, t):
        k = int(np.clip(self.src_index(t) - self.f0, 0, len(self.frames) - 1))
        if SMOOTH_SRC > 0:                       # v13: Bewegung durch die echten Bilder als Kurve statt Knick alle 4 Bilder
            if getattr(self, 'cpath', None) is None:
                from smoothsrc import CubicPath
                self.cpath = CubicPath(self.frames, self.alpha, self.f0, phase=0, gain=SMOOTH_SRC)
            return self.cpath.get(k)
        return self.frames[k], self.alpha[k]


_RVM = None


def rvm_sequence(frames):
    """Alpha je Bild (uint8), RVM über die Bildfolge mit Gedächtnis (ruhiger als Einzelbilder)"""
    global _RVM
    if _RVM is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'staredit'))
        from staredit import masks
        _RVM = masks._rvm_session()
    out = np.zeros(frames.shape, np.uint8)
    rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    ratio = np.array([512.0 / max(frames.shape[1:])], np.float32)
    for i, g in enumerate(frames):
        src = np.repeat((g.astype(np.float32) / 255.0)[None, None], 3, axis=1)
        for _ in range(3 if i == 0 else 1):
            _, pha, *rec = _RVM.run(None, {'src': src, 'r1i': rec[0], 'r2i': rec[1], 'r3i': rec[2], 'r4i': rec[3],
                                           'downsample_ratio': ratio})
        out[i] = np.clip(pha[0, 0] * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


# v16: lebendigere Quellstellen (Runde, Slot) -> (Clip, Start in der Quelle s, Tempo); 120-fps-Fenster in clips120_v16
# Tempo nur 0,5 oder 1,0 (ganze Schritte im 120-fps-Fenster: gleichmäßige Bewegung, kein Ruckeln)
SRC16 = {(0, 'A'): ('felix_a', 1.40, 1.0), (0, 'B'): ('felix_b', 5.62, 0.5), (0, 'C'): ('felix_a', 4.75, 1.0),
         (0, 'G'): ('felix_c3', 0.15, 1.0), (1, 'A'): ('felix_c1', 1.20, 1.0), (1, 'B'): ('felix_b', 1.55, 1.0),
         (1, 'C'): ('felix_a', 5.40, 1.0), (1, 'D'): ('felix_c1', 0.55, 1.0)}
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
    return out


# ------------------------------------------------------------------------------------------------ Kamera
# Schwenk je Szene am Shot-Ende (Ausgabepixel); startet bei 0, wächst mit dem Zoom (Rand bleibt im Bild)
DRIFT = dict(A=(75, 90), B=(-110, 130), C=(130, 110), D=(-65, -30), E=(110, 130), F=(-95, 120), F2=(60, -35), G=(-120, -60))


def _smooth_noise(seed, sigma=15.0, n=None):
    """Tiefpass-Rauschen im 60er-Takt (Korrelationslänge ~sigma Bilder), je Spalte Mittel 0, Streuung 1"""
    from scipy.ndimage import gaussian_filter1d
    n = n or int(14 * FPS)
    x = np.random.default_rng(seed).standard_normal((n, 4))
    x = gaussian_filter1d(x, sigma, axis=0, mode='wrap')
    return ((x - x.mean(0)) / x.std(0)).astype(np.float64)


_HHN = None


def handheld(t, seed):
    """v13: Handkamera aus stark tiefpassgefiltertem Rauschen (kein Zittern je Bild). Ausgabepixel / Grad / Zoom"""
    global _HHN
    if _HHN is None:
        _HHN = _smooth_noise(seed, 15.0)
    x = (t + 1.0) * FPS
    i = int(np.clip(math.floor(x), 0, len(_HHN) - 2)); f = x - math.floor(x)
    v = _HHN[i] * (1 - f) + _HHN[i + 1] * f
    return 13.0 * v[0], 9.0 * v[1], 0.30 * v[2], 0.008 * v[3]


# v13: nach den Drops gleitet die Kamera glatt (statt zu kreisen): (Anfang = Shot-Beginn, Ende, Weg x, Weg y px, Zoom-Bogen).
# Weg läuft mit Smootherstep von -L/2 nach +L/2 und bleibt dann bis zum Schnitt stehen (kein Ruck, kleine Beschleunigung).
GLIDE = [(2.5330, 3.08, 210, 70, 0.07), (3.0670, 3.60, -200, 60, 0.0), (4.4000, 5.14, 230, -70, 0.06),
         (7.7163, 8.27, 90, 30, 0.04), (8.2503, 8.78, -120, 45, 0.0), (9.5833, 10.24, 190, 55, 0.10)]


def smootherstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


def glide(t, shot):
    dx = dy = dz = 0.0
    for t0, t1, lx, ly, zz in GLIDE:
        if abs(shot.start - t0) < 0.02:
            u = (t - t0) / (t1 - t0)
            e = smootherstep(u) - 0.5
            dx += lx * e
            dy += ly * e
            dz += zz * math.sin(math.pi * min(max(u, 0.0), 1.0))
    return dx, dy, dz


def hh_gain(t):
    """Handkamera-Stärke: wo die Vorlage ruhig ist, weniger Zusatz-Impulse"""
    g = 1.0
    for a, b in ((1.98, 2.45), (7.16, 7.63), (4.00, 4.32), (9.18, 9.50), (5.25, 5.90)):
        g *= 1 - 0.85 * float(env(t, a - 0.10, a + 0.10, b - 0.15, b + 0.05))   # weiche Rampen (sonst Ruck)
    return g


_HH_T = np.arange(-1.0, 12.0, 0.002)
_HH_TAU = None


def hh_time(t):
    """Handkamera-Zeit: läuft in ruhigen Fenstern langsamer (Geschwindigkeit sinkt, Lage springt nicht)"""
    global _HH_TAU
    if _HH_TAU is None:
        g = np.array([hh_gain(x) for x in _HH_T])
        _HH_TAU = np.cumsum(g) * 0.002 - 1.0
    return float(np.interp(t, _HH_T, _HH_TAU))


SETTLE = dict(D=(0.14, 0.05, 50), F=(0.30, 0.14, 200), F2=(0.14, 0.02, 12))   # Ausschwingen nach dem Schnitt: tau, Zoom, px
KICK_TAU = 9.0 / 60                                               # v13: Schlag-Impuls: Zeitkonstante ~9 Bilder


def kick(d, tau=KICK_TAU):
    """kritisch gedämpfte Feder nach einem Stoß: sofortiger Start, Gipfel nach tau, gleitet ohne Nachschwingen aus"""
    if d < 0 or d > 8 * tau:
        return 0.0
    x = d / tau
    return x * math.exp(1 - x)


def glide15(t, shot):
    """v15: Weg nach den Drops als exponentiell ausklingender Impuls (statt Smootherstep): Start am Schnitt,
    danach nur noch abnehmende Geschwindigkeit (kleine Beschleunigung in den ruhigen Bildern)"""
    dx = dy = dz = 0.0
    for t0, t1, lx, ly, zz in GLIDE:
        if abs(shot.start - t0) < 0.02:
            d = max(t - t0, 0.0)
            tau = (t1 - t0) / 3.0
            e = 1 - math.exp(-d / tau)
            dx += lx * (e - 0.5)
            dy += ly * (e - 0.5)
            dz += zz * math.exp(-d / (1.5 * tau)) * (1 - math.exp(-d / (0.4 * tau)))
    return dx, dy, dz


IMP_SLOT = dict(A=0.0, B=1.5, C=1.3, D=1.0, E=1.0, F=1.0, F2=1.0, G=1.5)          # Runde 1
IMP_SLOT2 = dict(A=0.0, B=1.5, C=1.5, D=2.0, E=1.5, F=0.8, F2=0.8, G=1.5)         # Runde 2
IMP_GAIN = float(os.environ.get('IMP_GAIN', 1.0))
IMP_XYM = {(0, 'G'): 3.0, (0, 'F'): 1.5, (1, 'G'): 2.0}                                                          # nur Versatz stärker (Zoom bleibt)


_IMP_T = sorted([(float(b), 1.0) for b in BEATS] + [(float(b), 0.6) for b in OFFBEATS])


def impulses(t, shot):
    """v16: Kamera-Impuls an jedem Schlag im Shot: Geschwindigkeit springt am Schlag an und klingt exponentiell aus
    (tau IMP_TAU, nach ~22 Bildern unter 5 %). Zoom schiebt je Schlag weiter hinein (im Shot), Versatz wechselt die
    Richtung (goldener Winkel), dadurch kein Wegdriften. Nicht in den ersten 3 Bildern eines Shots (Übergang)."""
    k = (IMP_SLOT2 if shot.round else IMP_SLOT).get(shot.slot, 0.0) * IMP_GAIN
    if k <= 0:
        return 0.0, 0.0, 0.0
    iz = ix = iy = 0.0
    sgn = 1.0
    kx = k * IMP_XYM.get((shot.round, shot.slot), 1.0)
    for j, (b, wb) in enumerate(_IMP_T):                          # Schläge (1,0) und Halbschläge (0,6)
        if b < shot.start + 3.0 / FPS or b > shot.start + shot.dur + 0.5 / FPS:
            continue
        d = t - b
        if d <= 0:
            continue
        e = 1 - math.exp(-d / IMP_TAU)
        ph = 2.399 * j
        iz += IMP_Z * k * wb * e
        ix += sgn * IMP_XY * kx * wb * e * math.cos(ph)
        iy += sgn * 0.6 * IMP_XY * kx * wb * e * math.sin(ph)
        sgn = -sgn
    return iz, ix, iy


def camera(t, shot):
    """Grund-Kamera: Zoom, Drehung (Grad), Verschiebung (Ausgabepixel). Übergangs-Zoom kommt in Renderer.frame dazu."""
    u = (t - shot.start) / max(shot.dur, 1e-3)
    uu = min(max(u, 0.0), 1.15)
    if CAM15:
        if shot.slot == 'A' and INTRO:                            # v15: Weitwinkel-Bühne, nur langsamer Push-in 1,00 -> 1,03
            return [INTRO_Z * (1.0 + 0.03 * uu), 0.0, 0.0, 0.0, 1.0, W / 2, H / 2]
        if shot.slot == 'A':                                      # v16: ruhig, nur Zoom 1,00 -> 1,04 exponentiell (gleichmäßig wirkend)
            ua = min(max((t - shot.start) / 0.53, 0.0), 1.2)
            return [1.13 * INTRO16_Z ** ua, 0.0, 0.0, 0.0, 1.0, W / 2, H / 2]
        z = 1.13 + 0.18 * uu ** 1.1                               # sehr langsame Drift: Zoom und Schwenk je Szene
        ex, ey = DRIFT[shot.slot]
        dx, dy = ex * uu ** 1.25, ey * uu ** 1.25
        sx, sy, sz = glide15(t, shot)
        dx, dy, z = dx + sx, dy + sy, z + sz
        tau, zs, xs = SETTLE.get(shot.slot, (0.28, 0.07, 55))      # Impuls am Schnitt, klingt exponentiell aus
        e = math.exp(-max(t - shot.start, 0.0) / tau)
        z += zs * e
        dx += (1 if shot.i % 2 else -1) * xs * e
        dy += (1 if shot.i % 3 else -1) * 18 * e
        iz, ix, iy = impulses(t, shot)                            # v16: Schub am Schlag, exponentiell ausklingend
        z, dx, dy = z * (1 + iz), dx + ix, dy + iy
        return [z, 0.0, dx, dy, 1.0, W / 2, H / 2]                # Drehung 0

    z = 1.13 + 0.18 * uu ** 1.1                                   # stetiges Heranfahren, zum Schnitt schneller
    rot = (1 if shot.i % 2 else -1) * (-0.5 + 1.0 * uu)
    ex, ey = DRIFT[shot.slot]                                     # Schwenk je Szene (Vorlage: 5–10 px je Bild)
    drift_x, drift_y = ex * uu ** 1.25, ey * uu ** 1.25
    hx, hy, hr, hz = handheld(hh_time(t), 7)                    # ruhige Fenster = langsamere Handkamera
    sx, sy, sz = glide(t, shot)
    dx = drift_x + hx + sx
    dy = drift_y + hy + sy
    z += sz
    tau, zs, xs = SETTLE.get(shot.slot, (0.28, 0.07, 55))           # nach dem Schnitt: Kamera schwingt aus (Vorlage)
    e = math.exp(-max(t - shot.start, 0.0) / tau)
    z += zs * e
    dx += (1 if shot.i % 2 else -1) * xs * e
    dy += (1 if shot.i % 3 else -1) * 18 * e
    rot += hr
    z += hz
    for j, b in enumerate(BEATS):                                 # v13: Stoß am Schlag, gleitet über ~25 Bilder aus
        d = t - b
        k = kick(d)
        if k > 0:
            hb = 0.15 + 0.85 * hh_gain(b + 0.15)
            ph = 2.399 * j                                        # Richtung je Schlag fest (goldener Winkel)
            z += 0.045 * k * hb
            dx += 16 * k * hb * math.cos(ph)
            dy += 11 * k * hb * math.sin(ph)
            rot += 0.35 * k * hb * (1 if j % 2 else -1)
    for b in OFFBEATS:
        k = kick(t - b)
        if k > 0:
            z += 0.018 * k
    if ROT_OFF:                                                   # v14: keine Kamera-Drehung (Vorlage ~0,07°); jede Ein-/Ausblende-Rampe
        rot = 0.0                                                 # erzeugt selbst Dreh-Beschleunigung
    elif ROT_TR_ONLY:                                             # (ROT_TR=1: Drehung nur in den Übergängen)
        rot *= tr_env(t)
    return [z, rot, dx, dy, 1.0, W / 2, H / 2]                    # + Übergangs-Zoom zx um Punkt (px, py)


def cam_matrix(c):
    z, rot, dx, dy, zx, px, py = c
    a = math.radians(rot)
    s = z / SS
    ca, sa = math.cos(a) * s, math.sin(a) * s
    # Szene -> Ausgabe: Szenenmitte auf Bildmitte
    M = np.array([[ca, -sa, 0.0], [sa, ca, 0.0]], np.float32)
    M[:, 2] = np.array([W / 2 + dx, H / 2 + dy]) - M[:, :2] @ np.array([WS / 2, HS / 2])
    if abs(zx - 1) > 1e-4:                                        # Übergangs-Zoom um einen hellen Körperpunkt
        M = zx * M
        M[:, 2] += np.array([px * (1 - zx), py * (1 - zx)], np.float32)
    return M


def apply_camera(scene, c_prev, c_now, extra=None, shutter=0.5):
    """Kamera mit Bewegungsunschärfe (Unterbilder zwischen vorigem und aktuellem Bild).
    v12: Verschluss `shutter` (0.5 = 180°; außerhalb der Übergänge 90°), alle Unterbilder mit Lanczos (schärfer)"""
    M1, M0 = cam_matrix(c_now), cam_matrix(c_prev)
    corners = np.array([[0, 0, 1], [WS, 0, 1], [0, HS, 1], [WS, HS, 1]], np.float32).T
    disp = np.abs(M1 @ corners - M0 @ corners).max()
    n = int(np.clip(math.ceil(disp * shutter / 2.0), 1, 12))      # v13: Unterbild alle ~2 px Weg
    if n == 1:
        return cv2.warpAffine(scene, M1, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    acc = np.zeros((H, W), np.float32)
    for k in range(n):
        f = 1 - shutter + shutter * k / (n - 1)                      # Verschluss: letzter Teil des Wegs
        c = [a + (b - a) * f for a, b in zip(c_prev, c_now)]
        acc += cv2.warpAffine(scene, cam_matrix(c), (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    return acc / n


# ------------------------------------------------------------------------------------------------ Hintergrund
HW, HH = WS // 2, HS // 2
_YY, _XX = np.mgrid[0:HH, 0:HW].astype(np.float32)


def make_smoke(seed, w, h):
    r = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for sig, amp in [(90, 1.0), (40, 0.6), (16, 0.35), (6, 0.15)]:
        n = r.standard_normal((h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), sig)
        acc += amp * n / (n.std() + 1e-6)
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    return np.clip((acc - 0.35) / 0.5, 0, 1) ** 1.4


SMOKE_A = make_smoke(11, HW * 2, HH * 2)
SMOKE_B = make_smoke(23, HW * 2, HH * 2)


def smoke_at(t, slot):
    ox = int((t * 38 + 200 * SLOTS.index(slot)) % HW)
    oy = int((t * 14 + 90 * SLOTS.index(slot)) % HH)
    a = SMOKE_A[oy:oy + HH, ox:ox + HW]
    ox2 = int((HW - t * 23 % HW) % HW)
    oy2 = int((t * 9) % HH)
    b = SMOKE_B[oy2:oy2 + HH, ox2:ox2 + HW]
    return 0.55 * a + 0.45 * b


def rays(P, phi, fan, n, reach, t, seed, width=(0.025, 0.075)):
    """harte Lichtstrahlen von P (Halbbild-Koordinaten) in Richtung phi (Grad), Fächer fan (Grad)"""
    r = np.random.default_rng(seed)
    th = np.arctan2(_YY - P[1], _XX - P[0])
    d = np.hypot(_XX - P[0], _YY - P[1])
    ang = math.radians(phi) + math.radians(fan) * (r.random(n) - 0.5)
    ph = r.random(n) * 6.28
    wid = r.uniform(width[0], width[1], n)
    amp = r.uniform(0.35, 1.0, n)
    f = np.zeros((HH, HW), np.float32)
    for k in range(n):
        m = _RAY_M[0]
        a = ang[k] + m * RAY_SWAY * math.sin(m * t * 1.7 + ph[k]) + 0.5 * m * RAY_SWAY * math.sin(m * t * 0.9 + 2 * ph[k])   # v16: Strahlen schwenken
        dth = np.abs((th - a + np.pi) % (2 * np.pi) - np.pi)
        w = wid[k] * (0.85 + 0.3 * math.sin(t * 3.1 + ph[k]))
        el = math.degrees(math.asin(min(1.0, abs(math.sin(a)))))   # v17: keine (fast) waagerechten Linien durchs Bild
        f += amp[k] * sstep(HZ17[0], HZ17[1], el) * (1 - sstep(w * 0.25, w, dth))
    fall = np.exp(-d / reach) * sstep(2, 30, d)
    r_ = np.clip(f, 0, 1.4) * fall * RAYS17
    _RAY_ACC[0] = r_ if _RAY_ACC[0] is None else np.maximum(_RAY_ACC[0], r_)   # v17: Form der Strahlen merken
    return r_


def glow17(P, r, a, t, seed, smb):
    """v17: weiches, unregelmäßiges Leuchten (Halbbild): großer Gauß-Bloom plus drei langsam wandernde Lappen,
    vom weichgezeichneten Dunst moduliert. Kein Kern-Kreis, kein Ring, keine Linie, keine Geister."""
    if a <= 1e-3:
        return 0.0
    rr = np.random.default_rng(seed)
    acc = np.exp(-((_XX - P[0]) ** 2 + (_YY - P[1]) ** 2) / (2 * r * r))
    for k in range(3):
        ang = rr.uniform(0, 2 * np.pi) + 0.6 * math.sin(1.2 * t + 1.7 * k)   # Lappen wandern langsam (lebendiges Licht)
        dd = r * rr.uniform(0.45, 0.85)
        cx, cy = P[0] + dd * math.cos(ang), P[1] + 0.75 * dd * math.sin(ang)
        s_ = r * rr.uniform(0.45, 0.75)
        acc = acc + rr.uniform(0.25, 0.5) * (1 + 0.25 * math.sin(1.9 * t + 2.3 * k)) * np.exp(-((_XX - cx) ** 2 + (_YY - cy) ** 2) / (2 * s_ * s_))
    return (a * acc * (0.7 + 0.6 * smb)).astype(np.float32)


_GLOW_ACC = [None]
_GLOW_F = [1.0]
_RAY_ACC = [None]


def glow_flash_fade(t):
    """v17: in den Blitz-Phasen kein Randleuchten (der Abgleich auf den Blitz der Vorlage machte sonst aus dem
    hellsten Gebiet, dem Leuchten, eine runde weiße Scheibe); weich aus 10 Bildern davor, 6 danach wieder da"""
    n = t * FPS
    f = 1.0
    for a, b in FLASH_PH:
        u = 1.0 if a <= n <= b else (smootherstep(float(np.clip((n - (a - 10)) / 10.0, 0, 1))) if n < a else
                                     1 - smootherstep(float(np.clip((n - b) / 6.0, 0, 1))))
        f = min(f, 1 - u)
    return f


def _gl(g):
    """v17: Leuchten merken (Maske: dort keine Licht-Kerne/Mittelgrau-Spreizung, sonst wird es wieder eine Scheibe)"""
    g = g * _GLOW_F[0]
    _GLOW_ACC[0] = (_GLOW_ACC[0] if _GLOW_ACC[0] is not None else 0.0) + g
    return g


def blob(P, r, p=2.0):
    d = np.hypot(_XX - P[0], _YY - P[1]) / max(r, 1e-3)
    return np.exp(-d ** p)


# ------------------------------------------------------------------------------------------------ v15: Bühne am Anfang
def stage_back(t):
    """dunkle Weitwinkel-Bühne (Halbbild): hohe weiche Lichtsäule in der Mitte, unten Dunst mit Lichtbögen"""
    X, Y = _XX, _YY
    sm = smoke_at(t, 'A')
    cx = INTRO_X * HW
    d = np.sqrt(((X - cx) / (0.070 * HW)) ** 2 + ((Y - 0.60 * HH) / (0.50 * HH)) ** 2)      # r2: Säule steigt von unten auf, oben dunkel
    col = 1.10 * np.exp(-d ** 2.4) + 0.12 * np.exp(-(d / 1.7) ** 2) + 0.05 * np.exp(-(d / 4.0) ** 2)   # kaum Grauschleier ringsum
    streak = cv2.GaussianBlur(sm, (0, 0), sigmaX=1.0, sigmaY=12.0)              # feine senkrechte Schlieren in der Säule
    col = col * (0.78 + 0.35 * streak)
    arches = np.zeros_like(X)
    for xa, amp, wa in ((0.15, 0.50, 0.060), (0.29, 0.70, 0.070), (0.47, 0.45, 0.060), (0.63, 0.65, 0.075), (0.78, 0.45, 0.060)):
        da = np.sqrt(((X - xa * HW) / (wa * HW)) ** 2 + ((Y - 0.98 * HH) / (0.32 * HH)) ** 2)
        arches += amp * np.exp(-da ** 3.0)
    haze = 0.025 * sstep(0.60, 1.0, Y / HH)
    return col + (0.6 * arches + haze) * (0.55 + 0.45 * sm)


_SPARK = None


def intro_sparks(t):
    """4 kleine Funken-Cluster am Rand (Szenenpixel WSxHS), funkeln langsam (kein Flackern von Bild zu Bild)"""
    global _SPARK
    if _SPARK is None:
        r = np.random.default_rng(41)
        pts = []
        for cx, cy, ang in ((0.13, 0.17, 0.6), (0.71, 0.15, -0.5), (0.09, 0.70, 1.1), (0.79, 0.80, -0.9)):
            n = 34
            u = r.normal(0, 1, n) * 0.030 * WS
            v = r.normal(0, 1, n) * 0.012 * WS
            ca, sa = math.cos(ang), math.sin(ang)
            xs = cx * WS + ca * u - sa * v
            ys = cy * HS + sa * u + ca * v
            pts.append(np.stack([xs, ys, r.uniform(0.35, 1.6, n), r.uniform(0, 6.28, n), r.uniform(0.6, 1.6, n)], 1))
        _SPARK = np.concatenate(pts)
    P = _SPARK
    b = P[:, 2] * (0.72 + 0.28 * np.sin(2 * math.pi * 0.9 * P[:, 4] * t + P[:, 3]))
    lay = np.zeros((HS, WS), np.float32)
    xi = np.clip(P[:, 0].astype(np.int32), 0, WS - 1)
    yi = np.clip(P[:, 1].astype(np.int32), 0, HS - 1)
    np.add.at(lay, (yi, xi), b.astype(np.float32))
    core = cv2.GaussianBlur(lay, (0, 0), 1.1) * 9.0                     # r2: Kerne heller
    glow = cv2.GaussianBlur(lay, (0, 0), 7.0) * 9.0 + cv2.GaussianBlur(lay, (0, 0), 24.0) * 6.0
    return np.clip(core, 0, 1.6) + glow


# ------------------------------------------------------------------------------------------------ Licht je Szene
def lights(shot, tl, t, face):
    """Licht der Szene: Strahlen/Dunst hinten, Orbs vorn, Richtung des Kantenlichts.
    face = (x, y, h) in Szenenpixeln. Rückgabe: back (Halbbild), orbs [(x, y, r_kern, stärke)], rim_dir (dx, dy), rim"""
    s = shot.slot
    _RAY_M[0] = RAY_M.get((shot.round, s), 1.0)
    _GLOW_ACC[0] = None
    _RAY_ACC[0] = None
    _GLOW_F[0] = glow_flash_fade(t)
    fx, fy, fh = face[0] / 2, face[1] / 2, face[2] / 2          # Halbbild
    sm = 0.72 + 0.28 * smoke_at(t, s)                            # v11: kein Wolkenmuster mehr, nur leichtes Leben
    back = np.zeros((HH, HW), np.float32)
    orbs, back_orbs = [], []
    rim_dir, rim = (0.0, -1.0), 1.0
    bsrc = rpos = front = None
    seed = 100 + shot.i
    smb = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 18) if GLOW17 > 0 else None   # v17: Dunst für das Leuchten
    if s == 'A' and INTRO:                                         # v15: Weitwinkel-Bühne mit Lichtsäule (Felix als Silhouette davor)
        back = stage_back(t)
        return back, orbs, back_orbs, (0.0, -1.0), 1.3, None, (INTRO_X * HW, 0.45 * HH), None
    if s == 'A':                                                   # v16: weicher Lichtschimmer hinter Felix, wandert langsam
        P = (fx + fh * (0.9 * math.sin(0.9 * t + 0.5)), fy - fh * 0.6 + fh * 0.4 * math.cos(0.7 * t))
        back += 0.45 * blob(P, fh * 3.2, 1.6) * (0.85 + 0.15 * sm)       # glatter Schimmer (kein Wolkenrand)
        back += 0.22 * rays((fx + fh * 1.2, -HH * 0.05), 100, 50, 4, HH * 0.75, t, seed) * (0.3 + 0.7 * sm)
        back += 0.12 * blob((fx, fy + fh * 2.5), fh * 4.5, 1.2) * (0.5 + 0.5 * sm)
        rim_dir, rim, rpos = (0.3, -1.0), 0.45, P
    elif s == 'B':
        P = (fx, fy - fh * 0.9)
        back += 1.15 * rays(P, -90, 200, 8, HH * 0.6, t, seed) * (0.3 + 0.7 * sm)
        back += 0.6 * blob(P, fh * 1.4) * (0.5 + 0.5 * sm)
        rim_dir, rim, rpos = (0.0, -1.0), 1.15, P
    elif s == 'C':
        grow = sstep(1.165, 1.24, tl) * (1 - 0.35 * sstep(1.3, 1.85, tl))
        ox, oy = fx + fh * 1.05, fy + fh * 1.55
        ox += fh * 0.45 * math.sin(2.4 * tl + 0.7 * shot.round)       # v16: Lichtkugel schwebt (Bewegung)
        oy += fh * 0.25 * math.sin(1.7 * tl + 1.0)
        if GLOW17 > 0:                                            # v17: Leuchten am rechten Bildrand (ragt hinaus), hinter Felix
            ox = HW * (0.92 + 0.015 * math.sin(1.3 * tl + 0.5 * shot.round))
            oy = oy - fh * 0.3
            back += _gl(GLOW17 * glow17((ox, oy), fh * 1.6, 0.42 * grow, t, seed + 11, smb))
        else:
            orbs.append((ox, oy, fh * 0.20, 1.25 * grow))
        back += 0.4 * grow * blob((ox, oy), fh * 1.4) * (0.25 + 0.75 * sm)
        back += 0.25 * rays((ox, oy), -150, 120, 6, HH * 0.5, t, seed) * grow * (0.25 + 0.75 * sm)
        rim_dir, rim, rpos = (1.0, -0.2), 1.0, (ox, oy)
    elif s == 'D':
        burst = env(tl, 2.30, 2.40, 2.45, 2.55)
        P = (fx - fh * 1.1, fy - fh * 0.6)
        back += (0.2 + 1.1 * burst) * rays(P, -110, 300, 10, HH * (0.45 + 0.3 * burst), t, seed) * (0.3 + 0.7 * sm)
        back += (0.15 + 0.5 * burst) * blob(P, fh * 1.4)
        if burst > 0 and GLOW17 > 0:                               # v17: weiches Leuchten statt Kugel
            back += _gl(GLOW17 * glow17(P, fh * 1.3, 0.45 * burst, t, seed + 13, smb))
        elif burst > 0:
            back_orbs.append((P[0], P[1], fh * 0.18, 1.1 * burst))
        rim_dir, rim, rpos = (-0.6, -0.8), 1.0, P
    elif s == 'E':
        P = (HW * 0.97, HH * 0.92)
        back += 0.9 * rays(P, -150, 60, 5, HH * 0.9, t, seed, (0.06, 0.13)) * (0.25 + 0.75 * sm)
        back += 0.55 * blob(P, HW * 0.14) * (0.3 + 0.7 * sm)
        rim_dir, rim, rpos = (1.0, 0.4), 1.1, P
    elif s == 'F':
        g = 0.55 * sstep(3.30, 3.48, tl) + 0.45 * sstep(3.48, 3.93, tl) ** 1.3
        if shot.round == 1:                                       # Runde 2: Blitz größer und früher (Vorlage; v15 +2 Bilder)
            tf = tl - FLASH_SHIFT / FPS
            g = 0.6 * sstep(3.28, 3.45, tf) + 0.4 * sstep(3.45, 3.90, tf) ** 1.1
        ox, oy = fx + fh * 0.15, fy + fh * 2.3
        if shot.round == 1:                                       # v12: Runde 2 (8,9 s): Lichtpunkt auf der Brust, Wolke wächst von dort
            ox, oy = fx + fh * 0.2, fy + fh * 0.8
        r = fh * (0.12 + 0.12 * g ** 1.5)                        # v12: kein runder Kreis – großes Leuchten = Lichtwolke
        if GLOW17 > 0:                                            # v17: nicht auf der Brust: Leuchten am rechten Rand, hinter Felix
            ox, oy = HW * (0.93 + 0.01 * math.sin(1.1 * tl)), fy + fh * (1.3 if shot.round == 0 else 0.7)
            back += _gl(GLOW17 * glow17((ox, oy), fh * (1.4 + 0.6 * g), 0.28 + 0.25 * g, t, seed + 17, smb))
        else:
            orbs.append((ox, oy, r, 0.6 + 0.4 * g, 1.0 - sstep(0.2, 0.6, g)))   # Ringe weg, sobald die Wolke wächst
        back += (0.25 + 0.05 * g) * blob((ox, oy), fh * (1.3 + 0.3 * g)) * (0.3 + 0.7 * sm)   # v12: keine Kuppel hinter Felix
        bsrc = (ox, oy)
        rim_dir, rim, rpos = (0.1, 1.0), 0.9, (ox, oy)
    elif s == 'F2':
        d = 1 - sstep(3.86, 3.95, tl)                             # v12: Blüte schrumpft im Übergang (danach ruhig wie Vorlage)
        P = (HW * 0.80, HH * 0.36)
        back += (0.35 + 0.9 * d) * blob(P, HW * (0.09 + 0.09 * d), 2.0) * (0.45 + 0.55 * sm)
        back += 0.35 * rays(P, 180, 90, 6, HH * 0.6, t, seed) * (0.3 + 0.7 * sm)
        if GLOW17 > 0:                                            # v17: weiches Leuchten statt Kugel mit Ring/Linie
            back += _gl(GLOW17 * glow17(P, fh * 1.3, 0.22 + 0.25 * d, t, seed + 19, smb))
        else:
            back_orbs.append((P[0], P[1], fh * 0.16, 0.5 + 0.6 * d))
        bsrc = P
        rim_dir, rim, rpos = (1.0, -0.3), 1.1, P
    elif s == 'G':
        P = (HW * 0.08, HH * 0.05)
        back += 0.38 * blob(P, HW * 0.15, 2.0) * (0.3 + 0.7 * sm)
        back += 1.00 * blob(P, HW * 0.035, 1.3) + 0.12 * blob(P, HW * 0.32, 1.1) * (0.5 + 0.5 * sm)   # r2: heller Kern, weicher Abfall (keine Scheibe)
        back += 0.10 * blob((fx + fh * 0.4, fy + fh * 2.2), fh * 4.0, 1.1) * (0.5 + 0.5 * sm)        # leichter Schein hinter Felix
        if shot.round == 0:                                       # v16: schwache Strahlen von oben links, schwenken langsam
            back += 0.30 * rays(P, 50, 60, 6, HH * 0.9, t, seed + 7) * (0.4 + 0.6 * sm)
        if shot.round == 1:                                       # Schluss: Strahlen-Ausbruch aus dem Körper
            burst = env(tl - FLASH_SHIFT / FPS, 4.70, 4.82, 4.90, 4.96)
            if burst > 0:
                Pb = (fx - fh * 1.0, fy + fh * 2.0)
                rb = rays(Pb, 120, 170, 11, HH * 0.9, t, seed + 3, (0.04, 0.11))
                back += 2.4 * burst * rb * (0.5 + 0.5 * sm)
                back += 0.6 * burst * blob(Pb, fh * 1.0)
                front = 1.2 * burst * rb
                bsrc = Pb
        shaft = env(tl, 5.05, 5.10, 5.17, 5.19)
        if shaft > 0:
            back += 1.3 * shaft * rays((HW * 0.95, -HH * 0.05), 150, 6, 2, HH * 1.6, t, seed + 7, (0.03, 0.05))
        rim_dir, rim, rpos = (-1.0, -0.4), 0.9, P
    return back, orbs, back_orbs, rim_dir, rim, bsrc, rpos, front


def orb_layer(orbs, rmax=1e9, core=True, rcore=1e9):
    """ausgebrannte Licht-Orbs (Kern weiß, harter Rand, großer Schein, kurzer Streifen) – keine Ringe.
    Rückgabe: Lichtschicht (Szenenpixel) zum Addieren"""
    if not orbs:
        return None
    glow = np.zeros((HH, HW), np.float32)
    for o_ in orbs:
        x, y, r, a = o_[:4]
        rg = o_[4] if len(o_) > 4 else 1.0                        # v12: Ringe/Geister (0 = nur weiches Leuchten)
        if a <= 0:
            continue
        r = r * 1.3                                               # v11: größer und heller
        a = a * 1.2
        d = np.hypot(_XX - x, _YY - y)
        rw = min(r * 3.5, rmax * 1.3)
        glow += a * (0.95 * np.exp(-(d / (r * 2.2)) ** 2) + 0.45 * np.exp(-(d / rw) ** 1.6))
        glow += rg * a * 0.16 * np.exp(-((d - r * 2.6) / (r * 0.16)) ** 2)     # Lens-Ring (dezent)
        dy = np.abs(_YY - y)
        glow += rg * a * 0.22 * np.exp(-(dy / max(1.5, r * 0.05)) ** 2) * np.exp(-np.abs(_XX - x) / (r * 7))
        cx, cy = HW * 0.5, HH * 0.5                               # Linsen-Geister auf der Linie durch die Bildmitte
        for kk, rr, aa in ((0.55, 0.45, 0.16), (1.35, 0.8, 0.10), (1.75, 0.35, 0.14)):
            gx, gy = x + (cx - x) * kk, y + (cy - y) * kk
            dg = np.hypot(_XX - gx, _YY - gy)
            glow += rg * a * aa * (np.exp(-(dg / (r * rr)) ** 4) + 0.8 * np.exp(-((dg - r * rr) / (r * 0.08)) ** 2))
    glow = 1.2 * (1 - np.exp(-glow / 1.2))
    lay = cv2.resize(glow, (WS, HS), interpolation=cv2.INTER_LINEAR)
    if not core:
        return lay
    core = np.zeros((HS, WS), np.float32)
    for o_ in orbs:
        x, y, r, a = o_[:4]
        if a <= 0.05 or (len(o_) > 4 and o_[4] < 0.5):          # v12: in der Lichtwolke kein harter Kern
            continue
        rc = min(r * 1.3, rcore * 1.3) * 0.9 * min(1.0, a)
        cv2.circle(core, (int(x * 2 * 16), int(y * 2 * 16)), int(rc * 16), 1.0, -1, cv2.LINE_AA, 4)
    core = cv2.GaussianBlur(core, (0, 0), 2.0)
    return lay + core * 1.5


# ------------------------------------------------------------------------------------------------ Felix
_CLAHE = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(10, 10))


def tone_lut():
    x = np.linspace(0, 1, 1024, dtype=np.float32)
    y = np.clip((x - LOOK['black']) / (LOOK['white'] - LOOK['black']), 0, 1.2)
    # S-Kurve: Schatten satt, Lichter hart
    s = np.where(y < 0.5, 0.5 * (2 * y) ** 1.35, 1 - 0.5 * np.clip(2 - 2 * y, 0, None) ** 1.25)
    return s.astype(np.float32)


LUT = tone_lut()


def flat_w(img, s=2.0, grow=7):
    """1 in Flächen (Haut-/Stoffzeichnung), 0 an harten Kanten (Hand vor Pulli, Hals am Kragen): kein heller Saum"""
    gb = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), s)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3) / 8
    w = 1 - sstep(0.012, 0.04, np.sqrt(gx * gx + gy * gy))
    return cv2.erode(w.astype(np.float32), np.ones((grow, grow), np.uint8))


def face_mask(shape, cx, cy, fh, scale=1.0):
    """weiche Gesichtsmaske (Ellipse), klein gerechnet und hochskaliert"""
    h, w = shape
    q = 8
    m = np.zeros((h // q + 1, w // q + 1), np.float32)
    ax, ay = fh * 0.62 * scale / q, fh * 0.80 * scale / q
    cv2.ellipse(m, (int(cx / q * 16), int((cy - fh * 0.05) / q * 16)), (max(1, int(ax * 16)), max(1, int(ay * 16))), 0, 0, 360,
                1.0, -1, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m, (0, 0), max(0.6, fh * 0.15 / q))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)[:h, :w]


def scene_frame(shot, t, ghost=0.0):
    """Szene (ohne Kamera) in Szenenpixeln WSxHS: Hintergrund, Felix, Lichter. Rückgabe: Bild, Alpha, Gesicht"""
    g8, a8 = shot.get(t)
    a8 = cv2.erode(a8, np.ones((5, 5), np.uint8))
    fxs, fys = shot.face_src(t)
    s = shot.mag * SS
    tx = FACE_X[shot.slot] * WS
    ty = FACE_Y[shot.slot] * HS
    M = np.array([[s, 0, tx - s * fxs], [0, s, ty - s * fys]], np.float32)
    g = cv2.warpAffine(g8, M, (WS, HS), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
    a = cv2.warpAffine(a8, M, (WS, HS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
    a *= cv2.warpAffine(shot.valid, M, (WS, HS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = np.clip((a - 0.12) / 0.8, 0, 1)
    fh = shot.fh * s
    fm = face_mask((HS, WS), tx, ty, fh)
    tl = t - shot.round * LOOP
    back, orbs, back_orbs, rim_dir, rim_k, bsrc, info_rp, front = lights(shot, tl, t, (tx, ty, fh))

    # --- Felix: Tonwerte, Pulli-Falten, Lichter, Schärfe, Kantenlicht
    y = np.clip((g - LOOK['black']) / (LOOK['white'] - LOOK['black']), 0, 1) ** LOOK['gamma']
    c = _CLAHE.apply((y * 255).astype(np.uint8)).astype(np.float32) / 255
    wd = 1 - sstep(0.22, 0.55, y)
    y = y + (c - y) * LOOK['clahe'] * wd * (1 - fm)
    y = LUT[np.clip((y * 1023 + 0.5).astype(np.int32), 0, 1023)]
    y = y + sstep(0.5, 0.85, y) * LOOK['hi_boost'] * (1 - fm)
    yr = np.where(y > 0.68, 0.68 + 0.26 * (1 - np.exp(-(y - 0.68) / 0.26)), y)   # v12: Haut rollt weich aus (keine weiße Fläche)
    y = y + (yr - y) * (1 - fm)                                   # Gesicht bleibt wie v11
    det = np.clip(g - cv2.GaussianBlur(g, (0, 0), 2.0), -0.035, 0.035)   # nur Feinzeichnung, Kanten begrenzt (kein heller Umriss)
    y = y + det * 2.6 * sstep(0.6, 0.9, y) * (1 - fm) * flat_w(g)   # Zeichnung in hellen Stellen (Hände), nicht an Kanten
    dmid = np.clip(cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 6.0), -0.07, 0.07)   # Finger-/Handform (Quelle hat sie, die Kurve drückt sie weg)
    dmid = np.minimum(dmid, 0) + 0.3 * np.maximum(dmid, 0)
    y = y + dmid * 1.8 * sstep(0.6, 0.85, y) * (1 - fm) * flat_w(g, grow=15)
    bl = cv2.GaussianBlur(y, (0, 0), 1.3)
    k3 = np.ones((3, 3), np.uint8)
    y = np.clip(y + (y - bl) * (LOOK['sharp'] * (1 - fm) + LOOK['sharp_face'] * fm),
                cv2.erode(y, k3) - 0.02, cv2.dilate(y, k3) + 0.02)   # v12: ohne hellen Saum (Hände vor dem Pulli)
    # heller Umriss aus der Quelle (Freistellung) weg: im Randstreifen auf das dunkle Minimum ziehen
    eb = np.clip((a - cv2.erode(a, np.ones((11, 11), np.uint8))) * 1.6, 0, 1) * (1 - fm)
    y = y * (1 - eb) + np.minimum(y, cv2.erode(y, np.ones((9, 9), np.uint8))) * eb
    # v12: Kantenlicht dünn, ungleichmäßig, mit Stofftextur, nur auf der Seite der Lichtquelle (kein glatter Schlauch)
    small = cv2.resize(a, (HW, HH), interpolation=cv2.INTER_AREA)
    wide = cv2.GaussianBlur(small, (0, 0), 7)
    band = np.clip((small - cv2.GaussianBlur(small, (0, 0), 3.0)) * 2.4, 0, 1)
    gx = cv2.Sobel(wide, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(wide, cv2.CV_32F, 0, 1, ksize=3)
    nn = np.sqrt(gx * gx + gy * gy) + 1e-4
    L = np.array(rim_dir, np.float32)
    L /= np.linalg.norm(L) + 1e-6
    dirk = np.clip((-gx * L[0] - gy * L[1]) / nn, 0, 1) ** 2.5
    rim = band * dirk
    if info_rp is not None:                                       # nur nahe der Lichtquelle (kein Umriss)
        dl = np.hypot(_XX - info_rp[0], _YY - info_rp[1])
        rim = rim * np.clip(1.3 * np.exp(-(dl / (0.75 * HW)) ** 1.5), 0, 1)
    gs = cv2.resize(g, (HW, HH), interpolation=cv2.INTER_AREA)
    tex = np.clip(0.55 + 6.0 * (gs - cv2.GaussianBlur(gs, (0, 0), 1.5)), 0, 1.3)          # Stofftextur der Quelle
    ox = int(t * 25 + 37 * shot.i) % (SMOKE_B.shape[1] - HW)
    rim = rim * tex * (0.25 + 0.95 * SMOKE_B[:HH, ox:ox + HW])                           # ungleichmäßig
    rim = cv2.resize(rim, (WS, HS), interpolation=cv2.INTER_LINEAR)
    y = y + rim * 0.85 * rim_k * (1 - 0.85 * fm)

    back = 1.1 * (1 - np.exp(-back / 1.1))
    bg = cv2.resize(back, (WS, HS), interpolation=cv2.INTER_LINEAR)
    if ghost > 0:                                            # Intro: riesiges helles Doppelbild hinter Felix
        Mg = M.copy()
        k = 1.9
        Mg[:, :2] *= k
        Mg[:, 2] = np.array([WS * 0.5, HS * 0.42]) - Mg[:, :2] @ np.array([fxs, fys + shot.fh * 1.6])
        gg = cv2.warpAffine(g8, Mg, (WS, HS), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        ga = cv2.warpAffine(a8, Mg, (WS, HS), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        rad = blob((HW * 0.5, HH * 0.45), HW * 0.42, 1.6)
        gimg = cv2.GaussianBlur(np.clip(gg * 2.0 + 0.2, 0, 1.2) * ga, (0, 0), 10) * cv2.resize(rad, (WS, HS)) * 1.0
        bg = 1 - (1 - bg) * (1 - ghost * gimg)
    bo = orb_layer(back_orbs, rmax=fh / 2 * 2.0, core=False)
    if bo is not None:
        bg = bg + bo
    img = bg * (1 - a) + np.clip(y, 0, 1.3) * a
    fo = orb_layer(orbs, rmax=fh / 2 * 1.6, rcore=fh / 2 * 0.13)
    if fo is not None:                                       # Orbs vorn, aber nie über dem Gesicht
        img = img + fo * (1 - 0.8 * face_mask((HS, WS), tx, ty, fh, 1.2) * a)
    img = img + 0.05 * cv2.resize(back, (WS, HS)) * a          # Dunst vor Felix (sehr schwach)
    if front is not None:                                    # Strahlen brechen durch den Körper (nicht übers Gesicht)
        img = img + cv2.resize(front, (WS, HS)) * a * (1 - face_mask((HS, WS), tx, ty, fh, 1.3))
    info = dict(bsrc=None if bsrc is None else (bsrc[0] * 2, bsrc[1] * 2), lightm=fo)
    return img, a, (tx, ty, fh), info


# ------------------------------------------------------------------------------------------------ v14: ein Resampling
_OY, _OX = np.mgrid[0:H, 0:W].astype(np.float32)


def a3(M):
    return np.vstack([np.asarray(M, np.float64), [0.0, 0.0, 1.0]])


def src_maps(M, corr):
    """Ausgabe -> Quelle für die Affin-Abbildung M (Quelle -> Ausgabe, 2x3) mit CubicPath-Korrektur (Quellpixel)"""
    Mi = cv2.invertAffineTransform(np.asarray(M, np.float64))
    sx = (Mi[0, 0] * _OX + Mi[0, 1] * _OY + Mi[0, 2]).astype(np.float32)
    sy = (Mi[1, 0] * _OX + Mi[1, 1] * _OY + Mi[1, 2]).astype(np.float32)
    if corr is None:
        return sx, sy
    cs = cv2.remap(corr, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return sx - cs[..., 0], sy - cs[..., 1]


def warp_corr(img, M, corr, size, interp=cv2.INTER_LINEAR):
    """v14: Quelle -> Zielgröße mit Affin-Abbildung M UND CubicPath-Korrektur in einem Schritt (wie felix_direct),
    damit Maske/Kantenlicht genau auf derselben glatten Bahn liegen wie Felix"""
    M = np.asarray(M, np.float64)
    if corr is None:
        return cv2.warpAffine(img, M.astype(np.float32), size, flags=interp, borderMode=cv2.BORDER_CONSTANT)
    w, h = size
    Mi = cv2.invertAffineTransform(M)
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    sx = (Mi[0, 0] * xs + Mi[0, 1] * ys + Mi[0, 2]).astype(np.float32)
    sy = (Mi[1, 0] * xs + Mi[1, 1] * ys + Mi[1, 2]).astype(np.float32)
    cs = cv2.remap(corr, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(img, sx - cs[..., 0], sy - cs[..., 1], interp, borderMode=cv2.BORDER_CONSTANT)


def felix_direct(frame, asrc, corr, mats):
    """v14: Felix aus dem Originalbild ins Ausgabebild, je Bewegungs-Unterbild EINE Abbildung (Lanczos).
    Rückgabe: Grauwert (Mittel der Unterbilder, 0..1) und Alpha (wie v13: (a-0.12)/0.8 je Unterbild)"""
    acc_g = np.zeros((H, W), np.float32)
    acc_a = np.zeros((H, W), np.float32)
    for M in mats:
        if corr is None:
            Mf = np.asarray(M, np.float32)
            g = cv2.warpAffine(frame, Mf, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
            a = cv2.warpAffine(asrc, Mf, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        else:
            mx, my = src_maps(M, corr)
            g = cv2.remap(frame, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
            a = cv2.remap(asrc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        acc_g += g
        acc_a += np.clip((a - 0.12) / 0.8, 0, 1)
    n = float(len(mats))
    return np.clip(acc_g / (255.0 * n), 0, 1), acc_a / n


def _ell(r):
    k = 2 * int(math.ceil(r)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def raydim17(out, ray_o, ac, hm):
    """v17: Strahlen nach allen Tonstufen dezenter: je Pixel Überschuss über die Umgebung ohne Strahlen (normierte
    Faltung) um RAYDIM17 verkleinern. Wo kein Strahl sichtbar ist, gibt es keinen Überschuss: nichts ändert sich."""
    q = 2
    rq = cv2.resize(ray_o, (W // q, H // q), interpolation=cv2.INTER_AREA)
    rm = sstep(0.04, 0.25, rq)
    oq = cv2.resize(out, (W // q, H // q), interpolation=cv2.INTER_AREA)
    wq = np.clip(1 - sstep(0.01, 0.08, cv2.GaussianBlur(rq, (0, 0), 1.0)), 0, 1)
    den = cv2.GaussianBlur(wq, (0, 0), 9)
    base = np.where(den > 0.02, cv2.GaussianBlur(oq * wq, (0, 0), 9) / np.maximum(den, 1e-3), oq)
    ex = np.maximum(oq - base, 0) * rm * (1 - cv2.resize(np.maximum(ac, hm), (W // q, H // q), interpolation=cv2.INTER_AREA))
    ex = cv2.GaussianBlur(ex, (0, 0), 0.8)
    return out - RAYDIM17 * cv2.resize(ex, (W, H), interpolation=cv2.INTER_LINEAR)


def hot_fill17(out, target, ac, hm, pmb, glow=None):
    """v17: Anteil heller Pixel (> 240) je Bild auf das Ziel (v16) bringen: hellste Stellen des Lichts außerhalb von Felix
    (weich gerechnetes Bild, also unregelmäßig wie das Leuchten selbst) weich nach Weiß ziehen. Nie Körper, Kopf, Pulli."""
    thr240 = 240.5 / 255
    q = 4
    oq = cv2.resize(np.clip(out, 0, 1.2), (W // q, H // q), interpolation=cv2.INTER_AREA)
    cur = float((oq > thr240).mean())
    body = cv2.resize(np.maximum(ac, np.maximum(hm, pmb)), (W // q, H // q), interpolation=cv2.INTER_AREA)
    body = cv2.GaussianBlur(cv2.dilate(body, _ell(4)), (0, 0), 2)
    if cur > target + 0.002:                                      # zu viel Weiß (Abgleich macht das Leuchten weiß): Lichter außerhalb von Felix weich unter 240
        lm = np.clip(1 - 1.5 * body, 0, 1)
        k = 0.86
        lo, hi = 0.0, 1.0                                         # Steigung über dem Knie
        for _ in range(10):
            sl = 0.5 * (lo + hi)
            o2 = oq - lm * np.maximum(oq - k, 0) * (1 - sl)
            if float((o2 > thr240).mean()) > target + 0.001:
                hi = sl
            else:
                lo = sl
        lmf = cv2.resize(lm.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        return out - lmf * np.maximum(out - k, 0) * (1 - lo)
    if target - cur < 0.0005:
        return out
    F = cv2.GaussianBlur(np.clip(oq, 0, 1), (0, 0), 4) * np.clip(1 - 1.5 * body, 0, 1)
    if glow is not None:                                          # nur im weichen Leuchten (keine Flecken auf Strahlen)
        gq = cv2.GaussianBlur(cv2.resize(glow, (W // q, H // q), interpolation=cv2.INTER_AREA), (0, 0), 3)
        F = F * sstep(0.02, 0.15, gq)
    if float(F.max()) < 0.35:
        return out
    lo, hi = 0.30, float(F.max())
    best = None
    for _ in range(12):
        thr = 0.5 * (lo + hi)
        p = sstep(thr, thr + 0.06, F)
        sh = float(((oq + (1.0 - oq) * p) > thr240).mean())
        if sh < target:
            hi = thr
        else:
            lo = thr
            best = thr
    thr = best if best is not None else lo
    p = cv2.resize(sstep(thr, thr + 0.06, F).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return out + (1.0 - np.minimum(out, 1.0)) * p


def recomp17(out, ac, w):
    """v17: im Saum der weichen Maske Bild = ac * Innenton + (1 - ac) * Außenton (je normierte Faltung von innen bzw.
    außen, zwei Reichweiten: der Saum ist mit der weichen Quell-Maske bis ~30 px breit). Was spätere Stufen nur an der
    Kante anrichten (Abgleich, Schärfen, Lichter), verschwindet so."""
    win = sstep(0.96, 0.995, ac)
    wout = 1 - sstep(0.005, 0.04, ac)

    def fill(m):
        d1 = cv2.GaussianBlur(m, (0, 0), 1.6 * EDGE_SIG)
        d2 = cv2.GaussianBlur(m, (0, 0), 4.5 * EDGE_SIG)
        f1 = cv2.GaussianBlur(out * m, (0, 0), 1.6 * EDGE_SIG) / np.maximum(d1, 1e-4)
        f2 = cv2.GaussianBlur(out * m, (0, 0), 4.5 * EDGE_SIG) / np.maximum(d2, 1e-4)
        w1 = sstep(0.01, 0.06, d1)
        return f1 * w1 + f2 * (1 - w1), d2

    fi, di = fill(win)
    fo, do = fill(wout)
    rc = ac * fi + (1 - ac) * fo
    band = np.clip(1 - win - wout, 0, 1) * sstep(0.004, 0.03, di) * sstep(0.004, 0.03, do)
    band = cv2.GaussianBlur(band, (0, 0), 1.0) * (w if np.isscalar(w) else w)
    return out + (rc - out) * band


def matte17(a, y):
    """v17: Freistellung ohne Aufkleber-Umriss. a: Alpha (0..1, Ausgabepixel), y: Tonwert von Felix.
    Maske um EDGE_R px verkleinert (Minimum-Filter, erhält Bewegungsunschärfe), dann Gauß EDGE_SIG px weich.
    Der Saum (Mischpixel der Quelle mit Bühne/Licht) bekommt den Ton aus dem Körperinneren (normierte Faltung),
    damit an der weichen Kante weder hell noch dunkel ein Rand entsteht.
    Rückgabe: Alpha zum Mischen, Felix-Ton, Kantenzone (1 = Kante: dort nicht nachschärfen)"""
    if CLOSE17 > 0:                                               # kleine Löcher (Haare/Ohr/Hals) schließen, sonst macht das Verkleinern Kerben
        a = np.minimum(cv2.erode(cv2.dilate(a, _ell(CLOSE17)), _ell(CLOSE17)), 1.0)
        a = np.maximum(a, 0)
    ae = cv2.erode(a, _ell(EDGE_R))
    ac = cv2.GaussianBlur(ae, (0, 0), EDGE_SIG)
    inner = (cv2.erode(a, _ell(EDGE_R + 2)) > 0.95).astype(np.float32)
    num = cv2.GaussianBlur(y * inner, (0, 0), 3.0)
    den = cv2.GaussianBlur(inner, (0, 0), 3.0)
    yext = np.where(den > 0.02, num / np.maximum(den, 1e-3), y)
    wi = cv2.GaussianBlur(inner, (0, 0), 1.0)
    y2 = y * wi + np.minimum(y, yext) * (1 - wi)                   # nur hellen Saum (weißes Studio) abdunkeln; Haarsträhnen bleiben
    core = sstep(0.9, 1.0, cv2.GaussianBlur(cv2.erode(a, _ell(EDGE_R + 2 * EDGE_SIG)), (0, 0), 2.0))
    outside = 1 - sstep(0.0, 0.05, cv2.GaussianBlur(cv2.dilate(a, _ell(EDGE_SIG)), (0, 0), 2.0))
    edge = np.clip(1 - core - outside, 0, 1)
    return ac.astype(np.float32), y2.astype(np.float32), edge.astype(np.float32)


def warp_layers(stack, cmats, interp):
    """gerechnete Ebenen (Szenenpixel, bis 4 Kanäle) mit der Kamera (Mittel der Unterbilder)"""
    acc = None
    for Mc in cmats:
        w = cv2.warpAffine(stack, np.asarray(Mc, np.float32), (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT)
        acc = w if acc is None else acc + w
    return acc / float(len(cmats))


def cam_subframes(c_prev, c_now, shutter):
    """Kamera-Unterbilder wie apply_camera (v13): Verschluss = letzter Teil des Wegs, Unterbild alle ~2 px"""
    M1, M0 = cam_matrix(c_now), cam_matrix(c_prev)
    corners = np.array([[0, 0, 1], [WS, 0, 1], [0, HS, 1], [WS, HS, 1]], np.float32).T
    disp = np.abs(M1 @ corners - M0 @ corners).max()
    n = int(np.clip(math.ceil(disp * shutter / 2.0), 1, 12))
    if n == 1:
        return [list(c_now)]
    return [[a + (b - a) * (1 - shutter + shutter * k / (n - 1)) for a, b in zip(c_prev, c_now)] for k in range(n)]


def head_region(shape, cx, cy, fh, q=4):
    """v14: Kopfbereich (Gesicht + Haare + Hals) als weiche Fläche, noch ohne Freistellung"""
    h, w = shape
    m = np.zeros((h // q + 1, w // q + 1), np.float32)
    for (x, y, ax, ay) in ((cx, cy - 0.28 * fh, 1.0 * fh, 1.15 * fh), (cx, cy + 0.78 * fh, 0.42 * fh, 0.40 * fh)):
        cv2.ellipse(m, (int(x / q * 16), int(y / q * 16)), (max(1, int(ax / q * 16)), max(1, int(ay / q * 16))), 0, 0, 360,
                    1.0, -1, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m, (0, 0), max(0.6, fh * 0.10 / q))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)[:h, :w]


_CLAHE_C = {}


def clahe_for(kz):
    """CLAHE mit derselben Kachelgröße wie v13 in Szenenpixeln (10x10 Kacheln auf WSxHS)"""
    key = (max(2, int(round(W / (WS / 10.0 * kz)))), max(2, int(round(H / (HS / 10.0 * kz)))))
    if key not in _CLAHE_C:
        _CLAHE_C[key] = cv2.createCLAHE(clipLimit=2.6, tileGridSize=key)
    return _CLAHE_C[key]


def clahe_scene(y, Mc, clip=2.6, nt=10):
    """v14: CLAHE wie v13 (10x10 Kacheln auf der SZENE, clipLimit 2,6), aber im Ausgabebild angewendet:
    Kacheln hängen an der Szene (wandern mit der Kamera, wachsen mit dem Zoom) statt fest am Bildraster.
    Sonst ändert sich der lokale Kontrast, wenn Felix über eine Kachelgrenze gleitet (Textur schwimmt) und
    springt, wenn die Kachelzahl mit dem Zoom umschlägt. y: 0..1 (HxW), Mc: Szene -> Ausgabe (2x3)."""
    Mi = cv2.invertAffineTransform(np.asarray(Mc, np.float64))
    sx = (Mi[0, 0] * _OX + Mi[0, 1] * _OY + Mi[0, 2]).astype(np.float32)
    sy = (Mi[1, 0] * _OX + Mi[1, 1] * _OY + Mi[1, 2]).astype(np.float32)
    tw, th = WS / nt, HS / nt
    y8 = np.clip(y * 255, 0, 255).astype(np.int32)             # wie v13: (y*255).astype(uint8)
    ti = np.clip(np.floor(sx / tw), 0, nt - 1).astype(np.int32)
    tj = np.clip(np.floor(sy / th), 0, nt - 1).astype(np.int32)
    hist = np.bincount(((tj * nt + ti) * 256 + y8).ravel(), minlength=nt * nt * 256).reshape(nt * nt, 256).astype(np.float64)
    cnt = hist.sum(1, keepdims=True)
    lim = np.maximum(1.0, clip * cnt / 256.0)
    exc = np.maximum(hist - lim, 0).sum(1, keepdims=True)
    hist = np.minimum(hist, lim) + exc / 256.0
    lut = np.where(cnt > 0, np.cumsum(hist, 1) * 255.0 / np.maximum(cnt, 1), np.arange(256)[None, :])
    lut = np.clip(lut, 0, 255).astype(np.float32).ravel()
    u = sx / tw - 0.5
    v = sy / th - 0.5
    i0 = np.floor(u)
    j0 = np.floor(v)
    fu = (u - i0).astype(np.float32)
    fv = (v - j0).astype(np.float32)
    i0 = i0.astype(np.int32)
    j0 = j0.astype(np.int32)
    i1 = np.clip(i0 + 1, 0, nt - 1)
    j1 = np.clip(j0 + 1, 0, nt - 1)
    i0 = np.clip(i0, 0, nt - 1)
    j0 = np.clip(j0, 0, nt - 1)
    L = lambda j, i: lut[(j * nt + i) * 256 + y8]
    c = (1 - fv) * ((1 - fu) * L(j0, i0) + fu * L(j0, i1)) + fv * ((1 - fu) * L(j1, i0) + fu * L(j1, i1))
    return c / 255.0


def odd(x):
    return max(3, int(round(x)) // 2 * 2 + 1)


def felix_tone(g, a, fm, hm, kz, Mc=None, kzk=None):
    """v14: Tonwerte und Zeichnung von Felix im Ausgabebild (Kernel = v13-Szenenpixel * kz).
    Kopf (hm): kein CLAHE, keine Zeichnung, kein Schärfen; Gesicht (fm) mit der Tonkurve von v11 (Rest wie v13)"""
    nh = 1 - hm
    nf = 1 - fm
    y = np.clip((g - LOOK['black']) / (LOOK['white'] - LOOK['black']), 0, 1) ** LOOK['gamma']
    if Mc is not None and CLAHE_SCENE:
        c = clahe_scene(y, Mc)                                    # Kacheln an der Szene (kein Schwimmen/Springen)
    else:
        c = clahe_for(kz).apply((y * 255).astype(np.uint8)).astype(np.float32) / 255
    wd = 1 - sstep(0.22, 0.55, y)
    y = y + (c - y) * LOOK['clahe'] * wd * nh
    kk = kz if kzk is None else kzk                               # ganzzahlige Kerne: je Shot fest (kein Umschlagen mit dem Zoom)
    y = LUT[np.clip((y * 1023 + 0.5).astype(np.int32), 0, 1023)]
    y = y + sstep(0.5, 0.85, y) * LOOK['hi_boost'] * nf
    yr = np.where(y > 0.68, 0.68 + 0.26 * (1 - np.exp(-(y - 0.68) / 0.26)), y)     # v12: Haut rollt aus (Körper)
    y11 = np.where(y > 0.80, 0.80 + 0.14 * (1 - np.exp(-(y - 0.80) / 0.14)), y)    # v11: Gesicht
    if FACE_DET17 > 0:                                            # v17: Hautzeichnung, die die Kurve oben zusammendrückt, aus dem Bild davor zurück
        sl = np.where(y > 0.80, np.exp(-np.clip(y - 0.80, 0, None) / 0.14), 1.0)  # Steigung der Gesichtskurve
        kf = kz if kzk is None else kzk
        dfc = np.clip(cv2.GaussianBlur(y, (0, 0), 0.8 * kf) - cv2.GaussianBlur(y, (0, 0), 3.0 * kf), -0.05, 0.05)
        y11 = y11 + FACE_DET17 * dfc * (1 - sl)                   # höchstens so viel Zeichnung wie ohne Kurve (nicht mehr)
    y = yr * nf + y11 * fm
    s2 = 2.0 * kz
    det = np.clip(g - cv2.GaussianBlur(g, (0, 0), s2), -0.035, 0.035)
    y = y + det * 2.6 * sstep(0.6, 0.9, y) * nh * flat_w(g, s2, odd(7 * kk))
    dmid = np.clip(cv2.GaussianBlur(g, (0, 0), 1.0 * kz) - cv2.GaussianBlur(g, (0, 0), 6.0 * kz), -0.07, 0.07)
    dmid = np.minimum(dmid, 0) + 0.3 * np.maximum(dmid, 0)
    y = y + dmid * 1.8 * sstep(0.6, 0.85, y) * nh * flat_w(g, s2, odd(15 * kk))
    if EB17 > 0:                                                  # v17: kein dunkles Randband (Aufkleber-Umriss)
        eb = EB17 * np.clip((a - cv2.erode(a, np.ones((odd(11 * kk),) * 2, np.uint8))) * 1.6, 0, 1) * (1 - fm)
        y = y * (1 - eb) + np.minimum(y, cv2.erode(y, np.ones((odd(9 * kk),) * 2, np.uint8))) * eb
    return y


def scene_M(shot, t):
    """Quelle -> Szene (Gesicht an seine Stelle) und Gesicht (Szenenpixel). v15: Anfang = Felix klein in der Lichtsäule"""
    fxs, fys = shot.face_src(t)
    s = shot.mag * SS
    tx = FACE_X[shot.slot] * WS
    ty = FACE_Y[shot.slot] * HS
    if INTRO and shot.slot == 'A':
        s *= INTRO_SCALE
        tx, ty = INTRO_X * WS, INTRO_Y * HS
    M = np.array([[s, 0, tx - s * fxs], [0, s, ty - s * fys]], np.float64)
    return M, tx, ty, s


def scene_parts(shot, t, ghost, frame, asrc, corr=None, C=None, lf=None):
    """v14: Szenen-Ebenen ohne Felix-Bild (Szenenpixel): Hintergrund, Lichtkugeln vorn, Dunst, Strahlen vorn,
    Kantenlicht; dazu Alpha (für Glitzer/Bewegung), Gesicht und die Abbildung Quelle -> Szene.
    v15: C = Glättung der Körperbahn (3x3, Szenenpixel), wird vor die Abbildung gesetzt"""
    fxs, fys = shot.face_src(t)
    M, tx, ty, s = scene_M(shot, t)
    txl, tyl = (tx + float(lf[0]), ty + float(lf[1])) if lf is not None else (None, None)   # r2: Lichter am geglätteten Gesicht
    if C is not None:
        M = (C @ a3(M))[:2]
        tx, ty = (C @ np.array([tx, ty, 1.0]))[:2]
    if txl is None:
        txl, tyl = tx, ty
    a = warp_corr(asrc, M, corr, (WS, HS))                   # v14: mit Bahn-Korrektur (sonst springt das Kantenlicht)
    a = np.clip((a - 0.12) / 0.8, 0, 1)
    fh = shot.fh * s
    fm = face_mask((HS, WS), tx, ty, fh)
    tl = t - shot.round * LOOP
    back, orbs, back_orbs, rim_dir, rim_k, bsrc, info_rp, front = lights(shot, tl, t, (txl, tyl, fh))
    # Kantenlicht wie v13 (Halbbild), Stofftextur direkt aus der Quelle
    small = cv2.resize(a, (HW, HH), interpolation=cv2.INTER_AREA)
    wide = cv2.GaussianBlur(small, (0, 0), 7)
    band = np.clip((small - cv2.GaussianBlur(small, (0, 0), 3.0)) * 2.4, 0, 1)
    gx = cv2.Sobel(wide, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(wide, cv2.CV_32F, 0, 1, ksize=3)
    nn = np.sqrt(gx * gx + gy * gy) + 1e-4
    L = np.array(rim_dir, np.float32)
    L /= np.linalg.norm(L) + 1e-6
    dirk = np.clip((-gx * L[0] - gy * L[1]) / nn, 0, 1) ** 2.5
    rim = band * dirk
    if info_rp is not None:
        dl = np.hypot(_XX - info_rp[0], _YY - info_rp[1])
        rim = rim * np.clip(1.3 * np.exp(-(dl / (0.75 * HW)) ** 1.5), 0, 1)
    Mh = (M * 0.5).astype(np.float32)
    gs = warp_corr(frame, Mh, corr, (HW, HH)) / 255.0
    tex = np.clip(0.55 + 6.0 * (gs - cv2.GaussianBlur(gs, (0, 0), 1.5)), 0, 1.3)
    ox = int(t * 25 + 37 * shot.i) % (SMOKE_B.shape[1] - HW)
    rim = rim * tex * (0.25 + 0.95 * SMOKE_B[:HH, ox:ox + HW])
    rim = cv2.resize(rim.astype(np.float32), (WS, HS), interpolation=cv2.INTER_LINEAR) * 0.85 * rim_k * (1 - 0.85 * fm)
    gw = None if _GLOW_ACC[0] is None else cv2.resize(np.clip(_GLOW_ACC[0] * 2.0, 0, 1).astype(np.float32), (WS, HS), interpolation=cv2.INTER_LINEAR)
    rw = None if _RAY_ACC[0] is None else cv2.resize(np.clip(_RAY_ACC[0] * (1.0 / max(RAYS17, 1e-3)), 0, 1).astype(np.float32), (WS, HS), interpolation=cv2.INTER_LINEAR)
    back = 1.1 * (1 - np.exp(-back / 1.1))
    bg = cv2.resize(back, (WS, HS), interpolation=cv2.INTER_LINEAR)
    if INTRO and shot.slot == 'A':
        bg = bg + intro_sparks(t)
    if ghost > 0:                                            # Intro: riesiges helles Doppelbild hinter Felix
        Mg = M.copy()
        k = 1.9
        Mg[:, :2] *= k
        Mg[:, 2] = np.array([WS * 0.5, HS * 0.42]) - Mg[:, :2] @ np.array([fxs, fys + shot.fh * 1.6])
        gg = cv2.warpAffine(frame, Mg.astype(np.float32), (WS, HS), flags=cv2.INTER_LINEAR) / 255.0
        ga = cv2.warpAffine(asrc, Mg.astype(np.float32), (WS, HS), flags=cv2.INTER_LINEAR)
        rad = blob((HW * 0.5, HH * 0.45), HW * 0.42, 1.6)
        gimg = cv2.GaussianBlur(np.clip(gg * 2.0 + 0.2, 0, 1.2) * ga, (0, 0), 10) * cv2.resize(rad, (WS, HS)) * 1.0
        bg = 1 - (1 - bg) * (1 - ghost * gimg)
    bo = orb_layer(back_orbs, rmax=fh / 2 * 2.0, core=False)
    if bo is not None:
        bg = bg + bo
    fo = orb_layer(orbs, rmax=fh / 2 * 1.6, rcore=fh / 2 * 0.13)
    dunst = 0.05 * cv2.resize(back, (WS, HS))
    fr = cv2.resize(front, (WS, HS)) if front is not None else None
    info = dict(bsrc=None if bsrc is None else (bsrc[0] * 2, bsrc[1] * 2), lightm=fo)
    return dict(bg=bg.astype(np.float32), fo=fo, dunst=dunst.astype(np.float32), front=fr, rim=rim, a=a, gw=gw, rw=rw,
                face=(tx, ty, fh), fm=fm, M=M, info=info)


# ------------------------------------------------------------------------------------------------ Glitzer
class Glitter:
    """Glitzer: entsteht über ~8 Bilder an der ganzen Körperkontur (build 0 -> 1), wächst nach innen und füllt den
    Körper (funkelnde Punkte, flüssig helle Stellen, Klumpen); Partikel spritzen mit der Körperbewegung nach außen"""

    def __init__(self, seed):
        self.r = np.random.default_rng(seed)
        n = 110000
        self.px = self.r.random(n).astype(np.float32)
        self.py = self.r.random(n).astype(np.float32)
        self.ph = self.r.random(n).astype(np.float32) * 6.28
        self.u = self.r.random(n).astype(np.float32)
        self.sz = self.r.choice([1, 1, 1, 2, 2, 3], n)
        self.parts = np.zeros((0, 6), np.float32)              # x, y, vx, vy, leben, hell
        self.last_lay = None
        self.lnoise = None

    def center_line(self, a4, face, t, p1, p2):
        """v12: dünne, flüssig helle Linie in der Körpermitte (wächst von unten nach oben), Viertel-Auflösung"""
        hq, wq = a4.shape
        rows = a4.sum(1)
        X = np.arange(wq, dtype=np.float32)
        valid = rows > 3
        if face is None or valid.sum() < 10:
            return np.zeros_like(a4)
        cx = (a4 * X[None]).sum(1) / (rows + 1e-3)
        yv = np.nonzero(valid)[0]
        cx = np.interp(np.arange(hq), yv, cx[yv]).astype(np.float32)
        cx = cv2.GaussianBlur(cx[:, None], (0, 0), 5)[:, 0]
        y0 = int((face[1] + 1.0 * face[2]) / 4)
        y1 = int(min(yv.max(), (face[1] + 2.7 * face[2]) / 4))
        if y1 - y0 < 8:
            return np.zeros_like(a4)
        top = y1 - p1 * (y1 - y0)
        Y = np.arange(hq, dtype=np.float32)[:, None]
        line = np.zeros_like(a4)
        for off, amp, ph in ((0.0, 1.0, 0.0),):                            # ein geschwungener Strang (kein paralleler Streifen)
            if off != 0 and p1 < 0.5:
                continue
            wig = wq * (0.016 * np.sin(Y * 0.075 + t * 2 + ph) + 0.008 * np.sin(Y * 0.19 - t * 3 + ph) + 0.004 * np.sin(Y * 0.6 + 3 * ph)) * (0.45 if GLIT15 else 1.0)
            wd = np.maximum(0.6, (0.0024 if GLIT15 else 0.0030) * wq * (1 + 0.6 * p2) * (0.55 + 0.9 * np.abs(np.sin(Y * 0.21 + 2 * ph + t * 1.3))))
            xc = cx[:, None] + off * wq + wig
            tp = top + (0.25 * (y1 - y0) if off != 0 else 0)
            line += amp * np.exp(-((X[None] - xc) / wd) ** 2) * sstep(tp - 2, tp + 4, Y) * (Y <= y1)
        return np.clip(line, 0, 1) * (a4 > 0.3) * sstep(y0, y0 + 8, Y)

    def draw(self, img, a, fm, k, t, build=1.0, side=(1.0, 0.0), vel=(0.0, 0.0), fly=0.0, face=None):
        if k <= 0.01:
            self.parts = self.parts[:0]
            return img
        h, w = a.shape
        q = 4
        a4 = cv2.resize(a, (w // q, h // q), interpolation=cv2.INTER_AREA)
        ins4 = cv2.distanceTransform((a4 > 0.5).astype(np.uint8), cv2.DIST_L2, 3) * q
        ins = cv2.resize(ins4, (w, h))
        inside = cv2.resize((a4 > 0.3).astype(np.float32), (w, h))
        bu0 = float(np.clip(build, 0, 1))
        p1 = float(np.clip(bu0 / 0.38, 0, 1))                   # v12: Phase 1 = Linie in der Körpermitte
        bu = float(np.clip((bu0 - 0.42) / 0.58, 0, 1))          # Phase 2 = breitet sich zur Kontur aus
        if GLIT15:                                              # v15: Strom länger, dann nur an der Kontur
            p1 = float(np.clip(bu0 / 0.45, 0, 1))
            bu = float(np.clip((bu0 - 0.50) / 0.50, 0, 1))
            return self.draw15(img, a, fm, k, t, a4, ins, inside, p1, bu, side, vel, fly, face)
        line = None
        if bu0 > 0 and bu < 1:
            line = cv2.resize(self.center_line(a4, face, t, p1, bu), (w, h), interpolation=cv2.INTER_LINEAR) * (1 - bu)
        depth = 5 + 0.15 * w * bu ** 1.2                        # erst dünn an der Kontur, dann tiefer in den Körper
        dens = np.exp(-(ins / depth) ** 1.6) * inside * (0.35 + 0.65 * sstep(0.0, 3 + 0.3 * depth, ins))   # Maximum etwas innen
        ox = int(t * 30) % (SMOKE_A.shape[1] - w // 2)
        patch = cv2.resize(SMOKE_A[:h // 2, ox:ox + w // 2], (w, h))
        dens = dens * np.clip((patch - 0.28 + 0.10 * bu) * 2.6, 0, 1.0)        # Ströme, dazwischen dunkel
        a8 = cv2.GaussianBlur(a4, (0, 0), 6)
        gx = cv2.resize(cv2.Sobel(a8, cv2.CV_32F, 1, 0, ksize=3), (w, h))
        gy = cv2.resize(cv2.Sobel(a8, cv2.CV_32F, 0, 1, ksize=3), (w, h))
        nn = np.sqrt(gx * gx + gy * gy) + 1e-4
        sidew = np.clip((-gx * side[0] - gy * side[1]) / nn, 0, 1)
        dens = np.clip(dens * (0.55 + 0.45 * sidew) * (1 - fm), 0, 1) * bu ** 0.7
        if line is not None:                                    # Punkte schwärmen um den Strang (Vorlage)
            band = np.clip(cv2.GaussianBlur(line, (0, 0), 20) * 4.0, 0, 1)
            dens = np.maximum(dens, np.maximum(line, band) * (1 - fm))
        X = (self.px * (w - 1)).astype(np.int32)
        Y = (self.py * (h - 1)).astype(np.int32)
        p = dens[Y, X]
        tw = 0.5 + 0.5 * np.sin(t * 14 + self.ph)
        on = self.u < p * k * 0.45
        lay = np.zeros((h, w), np.float32)
        bri = (0.5 + 0.8 * tw[on] ** 2) * 1.6
        for sz in (1, 2, 3):
            sel = self.sz[on] == sz
            if sel.any():
                tmp = np.zeros((h, w), np.float32)
                np.add.at(tmp, (Y[on][sel], X[on][sel]), bri[sel])
                if sz > 1:
                    tmp = cv2.dilate(tmp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz * 2 - 1, sz * 2 - 1)))
                lay += tmp
        lay = cv2.GaussianBlur(lay, (0, 0), 1.6) * 3.5                  # Punkte weich (nicht nadelscharf)
        # flüssig helle Stellen (dichter Glitzer verschmilzt)
        liq = sstep(0.22, 0.70, cv2.GaussianBlur(dens, (0, 0), 6)) * k * bu
        lay += liq * 1.0
        if line is not None:                                    # Linie: flüssig hell, schon vom ersten Bild an
            kl = max(k, 0.9)
            if self.lnoise is None or self.lnoise.shape != (h, w):
                rn = np.random.default_rng(7).standard_normal((h, w)).astype(np.float32)
                self.lnoise = cv2.GaussianBlur(rn, (0, 0), 1.4)
                self.lnoise /= self.lnoise.std() + 1e-6
            bead = np.clip((np.roll(self.lnoise, int(t * 240) % h, axis=0) + 0.25) * 0.85, 0, 1.6)   # Körnchen mit Lücken statt glatter Röhre
            lay += cv2.GaussianBlur(line, (0, 0), 1.0) * (0.70 + 0.30 * np.minimum(bead, 1.0)) * 1.1 * kl
            ys_, xs_ = np.nonzero(line[::2, ::2] > 0.3)                # Punkte-Schwarm um den Strang (Vorlage: viele kleine Funken, weit gestreut)
            if len(xs_):
                m = int(700 * kl * (1 - bu))
                j = self.r.integers(0, len(xs_), m)
                sp = 0.022 * w * (0.4 + 1.2 * self.r.random(m))
                py_ = np.clip((ys_[j] * 2 + self.r.normal(0, 1, m) * sp).astype(np.int32), 0, h - 1)
                px_ = np.clip((xs_[j] * 2 + self.r.normal(0, 1, m) * sp).astype(np.int32), 0, w - 1)
                keep = (fm[py_, px_] < 0.3) & (a[py_, px_] > 0.3)
                tmp = np.zeros((h, w), np.float32)
                np.add.at(tmp, (py_[keep], px_[keep]), (0.6 + 1.4 * self.r.random(int(keep.sum()))).astype(np.float32))
                tmp = np.maximum(tmp, cv2.dilate(tmp, np.ones((2, 2), np.uint8)) * 0.8)
                lay += cv2.GaussianBlur(tmp, (0, 0), 0.9) * 3.4
        # Klumpen
        ci = np.arange(0, len(X), 80)
        cp = dens[Y[ci], X[ci]]
        for qq, pv in zip(ci, cp):
            if pv > 0.3 and self.u[qq] < k * 0.85:
                rr = 2 + int(9 * self.u[(qq * 7) % len(self.u)])
                cv2.circle(lay, (int(X[qq]), int(Y[qq])), rr, float(0.8 + 0.5 * tw[qq]), -1, cv2.LINE_AA)
        # Partikel: an der Kontur geboren, fliegen mit der Körperbewegung und nach außen weg
        edge = (ins > 2) & (ins < 6 + 30 * bu) & (dens > 0.05)
        ys, xs = np.nonzero(edge)
        if len(xs):
            m = int((120 + 220 * bu) * k)
            j = self.r.integers(0, len(xs), m)
            ex, ey = xs[j], ys[j]
            nx, ny = -gx[ey, ex] / nn[ey, ex], -gy[ey, ex] / nn[ey, ex]
            sp = self.r.uniform(0.5, 4, m)
            vx = vel[0] * self.r.uniform(0.6, 1.4, m) + nx * sp + self.r.normal(0, 1.5, m)
            vy = vel[1] * self.r.uniform(0.6, 1.4, m) + ny * sp - self.r.uniform(0.5, 3, m) - fly * self.r.uniform(20, 45, m)
            new = np.stack([ex, ey, vx, vy, self.r.uniform(6, 22, m), self.r.uniform(0.7, 1.6, m)], 1).astype(np.float32)
            self.parts = np.concatenate([self.parts, new])
        P = self.parts
        if fly > 0:
            P[:, 3] -= fly * 4.0
        P[:, 0] += P[:, 2]
        P[:, 1] += P[:, 3]
        P[:, 2] *= 0.96
        P[:, 3] = P[:, 3] * 0.96 + 0.15
        P[:, 4] -= 1
        P = P[(P[:, 4] > 0) & (P[:, 0] >= 0) & (P[:, 0] < w - 1) & (P[:, 1] >= 0) & (P[:, 1] < h - 1)]
        self.parts = P
        pl = np.zeros((h, w), np.float32)
        np.add.at(pl, (P[:, 1].astype(int), P[:, 0].astype(int)), P[:, 5] * np.clip(P[:, 4] / 8, 0, 1))
        lay += cv2.GaussianBlur(pl, (0, 0), 1.0) * 3.0
        lay = lay * (1 - fm)
        glow = cv2.GaussianBlur(lay, (0, 0), 4) * 1.4 + cv2.GaussianBlur(lay, (0, 0), 16) * 1.2
        self.last_lay = lay + glow
        return img + lay + glow


    def draw15(self, img, a, fm, k, t, a4, ins, inside, p1, bu, side, vel, fly, face):
        """v15: dünner flackernder Strom in der Körpermitte, danach Funken nur an der Körperkontur (keine Füllung)"""
        h, w = a.shape
        flick = 0.62 + 0.38 * float(self.r.random())             # Strom flackert von Bild zu Bild
        line = None
        if bu < 1:
            line = cv2.resize(self.center_line(a4, face, t, p1, bu), (w, h), interpolation=cv2.INTER_LINEAR) * (1 - bu)
        band = np.exp(-((ins - 4.0) / (4.0 + 5.0 * bu)) ** 2) * inside            # schmales Band innen an der Kontur
        ox = int(t * 45) % (SMOKE_A.shape[1] - w // 2)                         # Ströme laufen an der Kontur entlang
        patch = cv2.resize(SMOKE_A[:h // 2, ox:ox + w // 2], (w, h))
        a8 = cv2.GaussianBlur(cv2.resize(a, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 6)
        gx = cv2.resize(cv2.Sobel(a8, cv2.CV_32F, 1, 0, ksize=3), (w, h))
        gy = cv2.resize(cv2.Sobel(a8, cv2.CV_32F, 0, 1, ksize=3), (w, h))
        nn = np.sqrt(gx * gx + gy * gy) + 1e-4
        sidew = np.clip((-gx * side[0] - gy * side[1]) / nn, 0, 1)
        dens = band * np.clip((patch - 0.30 + 0.10 * bu) * 3.0, 0, 1) * (0.55 + 0.45 * sidew) * (1 - fm) * bu ** 0.7
        if line is not None:
            dens = np.maximum(dens, line * (1 - fm))
        X = (self.px * (w - 1)).astype(np.int32)
        Y = (self.py * (h - 1)).astype(np.int32)
        p = dens[Y, X]
        tw = 0.5 + 0.5 * np.sin(t * 14 + self.ph)
        on = self.u < p * k * 0.40
        lay = np.zeros((h, w), np.float32)
        bri = (0.5 + 0.8 * tw[on] ** 2) * 1.6
        for sz in (1, 2):
            sel = np.minimum(self.sz[on], 2) == sz
            if sel.any():
                tmp = np.zeros((h, w), np.float32)
                np.add.at(tmp, (Y[on][sel], X[on][sel]), bri[sel])
                if sz > 1:
                    tmp = cv2.dilate(tmp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                lay += tmp
        lay = cv2.GaussianBlur(lay, (0, 0), 1.2) * 3.2
        if line is not None:                                    # Strom: dünn, hell, Körnchen mit Lücken, flackert
            kl = max(k, 0.9) * flick
            if self.lnoise is None or self.lnoise.shape != (h, w):
                rn = np.random.default_rng(7).standard_normal((h, w)).astype(np.float32)
                self.lnoise = cv2.GaussianBlur(rn, (0, 0), 1.4)
                self.lnoise /= self.lnoise.std() + 1e-6
            bead = np.clip((np.roll(self.lnoise, int(t * 240) % h, axis=0) - 0.35) * 1.3, 0, 1.6)   # r3: einzelne Körnchen, Lücken dazwischen
            lay += cv2.GaussianBlur(line, (0, 0), 0.8) * np.minimum(bead, 1.0) ** 1.5 * 1.6 * kl     # flackernder Strom aus Punkten (keine Linie)
            lay += cv2.GaussianBlur(line * np.minimum(bead, 1.0), (0, 0), 5.0) * 0.30 * kl          # schwacher Schein nur um die Körnchen
            ys_, xs_ = np.nonzero(line[::2, ::2] > 0.3)
            if len(xs_):
                m = int(950 * kl * (1 - bu))
                j = self.r.integers(0, len(xs_), m)
                sp = 0.013 * w * (0.4 + 1.2 * self.r.random(m))
                py_ = np.clip((ys_[j] * 2 + self.r.normal(0, 1, m) * sp).astype(np.int32), 0, h - 1)
                px_ = np.clip((xs_[j] * 2 + self.r.normal(0, 1, m) * sp).astype(np.int32), 0, w - 1)
                keep = (fm[py_, px_] < 0.3) & (a[py_, px_] > 0.3)
                tmp = np.zeros((h, w), np.float32)
                np.add.at(tmp, (py_[keep], px_[keep]), (0.6 + 1.4 * self.r.random(int(keep.sum()))).astype(np.float32))
                lay += cv2.GaussianBlur(tmp, (0, 0), 0.8) * 3.0
        edge = (ins > 1) & (ins < 9) & (dens > 0.05)            # Partikel lösen sich von der Kontur
        ys, xs = np.nonzero(edge)
        if len(xs):
            m = int((50 + 110 * bu) * k)
            j = self.r.integers(0, len(xs), m)
            ex, ey = xs[j], ys[j]
            nx, ny = -gx[ey, ex] / nn[ey, ex], -gy[ey, ex] / nn[ey, ex]
            sp = self.r.uniform(0.5, 3, m)
            vx = vel[0] * self.r.uniform(0.6, 1.4, m) + nx * sp + self.r.normal(0, 1.0, m)
            vy = vel[1] * self.r.uniform(0.6, 1.4, m) + ny * sp - self.r.uniform(0.5, 2.5, m) - fly * self.r.uniform(20, 45, m)
            new = np.stack([ex, ey, vx, vy, self.r.uniform(6, 18, m), self.r.uniform(0.7, 1.5, m)], 1).astype(np.float32)
            self.parts = np.concatenate([self.parts, new])
        P = self.parts
        if fly > 0:
            P[:, 3] -= fly * 4.0
        P[:, 0] += P[:, 2]
        P[:, 1] += P[:, 3]
        P[:, 2] *= 0.96
        P[:, 3] = P[:, 3] * 0.96 + 0.15
        P[:, 4] -= 1
        P = P[(P[:, 4] > 0) & (P[:, 0] >= 0) & (P[:, 0] < w - 1) & (P[:, 1] >= 0) & (P[:, 1] < h - 1)]
        self.parts = P
        pl = np.zeros((h, w), np.float32)
        np.add.at(pl, (P[:, 1].astype(int), P[:, 0].astype(int)), P[:, 5] * np.clip(P[:, 4] / 8, 0, 1))
        lay += cv2.GaussianBlur(pl, (0, 0), 0.9) * 2.6
        lay = lay * (1 - fm)
        glow = cv2.GaussianBlur(lay, (0, 0), 4) * 0.9 + cv2.GaussianBlur(lay, (0, 0), 16) * 0.5
        self.last_lay = lay + glow
        return img + lay + glow


# ------------------------------------------------------------------------------------------------ Glitch
def block_flow(prev, cur, bs):
    sp = cv2.resize(prev, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    sc = cv2.resize(cur, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    fl = cv2.calcOpticalFlowFarneback((np.clip(sp, 0, 1) * 255).astype(np.uint8), (np.clip(sc, 0, 1) * 255).astype(np.uint8),
                                      None, 0.5, 3, 15, 3, 5, 1.2, 0)
    nb = (W // bs, H // bs)
    fb = cv2.resize(fl, nb, interpolation=cv2.INTER_AREA) * 4
    return fb


def datamosh(mosh_prev, prev_clean, cur, m, fm, rng, bias=0.0, bs=32, body=None):
    """Datamosh: alte Bildpunkte werden mit den neuen Bewegungsvektoren blockweise weitergeschoben"""
    fb = block_flow(prev_clean, cur, bs)
    fb[..., 0] = fb[..., 0] * (1.2 + 1.4 * m) + bias * 40 * m
    fb[..., 1] = fb[..., 1] * (1.0 + 0.8 * m)
    nbx, nby = fb.shape[1], fb.shape[0]
    fx = cv2.resize(fb[..., 0], (nbx * bs, nby * bs), interpolation=cv2.INTER_NEAREST)
    fy = cv2.resize(fb[..., 1], (nbx * bs, nby * bs), interpolation=cv2.INTER_NEAREST)
    fx = cv2.copyMakeBorder(fx, 0, H - fx.shape[0], 0, W - fx.shape[1], cv2.BORDER_REPLICATE)
    fy = cv2.copyMakeBorder(fy, 0, H - fy.shape[0], 0, W - fy.shape[1], cv2.BORDER_REPLICATE)
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    moved = cv2.remap(mosh_prev, gx - fx, gy - fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sel = np.zeros((nby, nbx), np.float32)
    for j in range(nby):                                       # je Blockzeile ein Lauf über mehrere Blöcke
        if rng.random() < 0.25 + 0.5 * m:
            ln = int(rng.integers(2, 9))
            x0 = int(rng.integers(0, max(1, nbx - ln)))
            sel[j, x0:x0 + ln] = 1
    # Blöcke mit Bewegung bevorzugt verschmieren
    mag = np.hypot(fb[..., 0], fb[..., 1])
    sel *= (mag > 0.8 + 1.5 * (1 - m))
    lum = cv2.resize(cur, (nbx, nby), interpolation=cv2.INTER_AREA)
    lum_prev = cv2.resize(mosh_prev, (nbx, nby), interpolation=cv2.INTER_AREA)
    sel *= (np.maximum(lum, lum_prev) > 0.22)                  # nur helle Körperteile verschmieren (kein Rauschen)
    if body is not None:
        sel *= (cv2.resize(body, (nbx, nby), interpolation=cv2.INTER_AREA) > 0.3)
    selu = cv2.resize(sel, (nbx * bs, nby * bs), interpolation=cv2.INTER_NEAREST)
    selu = cv2.copyMakeBorder(selu, 0, H - selu.shape[0], 0, W - selu.shape[1], cv2.BORDER_REPLICATE)
    selu *= (1 - fm)
    out = cur * (1 - selu) + moved * selu
    return out


def smear_blocks(img, g, fm, rng):
    """verschmierte Blöcke: eine Spalte/Zeile über den ganzen Block gezogen"""
    n = int(2 + 7 * g)
    for _ in range(n):
        bw, bh = int(rng.integers(30, 220)), int(rng.integers(12, 90))
        x0, y0 = int(rng.integers(0, W - bw)), int(rng.integers(0, H - bh))
        if fm[y0:y0 + bh, x0:x0 + bw].max() > 0.2:
            continue
        blk = img[y0:y0 + bh, x0:x0 + bw]
        if rng.random() < 0.6:
            col = blk[:, int(rng.integers(0, bw)):][:, :1]
            img[y0:y0 + bh, x0:x0 + bw] = np.repeat(col, bw, axis=1)
        else:
            row = blk[int(rng.integers(0, bh)):][:1]
            img[y0:y0 + bh, x0:x0 + bw] = np.repeat(row, bh, axis=0)
    return img


def pixel_strips(img, g, fm, rng, region=None):
    """verschobene waagerechte Pixelstreifen (Gesicht geschützt)"""
    n = int(3 + 9 * g)
    src = img.copy()
    for _ in range(n):
        h = int(rng.integers(3, 46))
        if region is None:
            y0 = int(rng.integers(0, H - h))
        else:
            y0 = int(rng.integers(int(region[1] * H), max(int(region[1] * H) + 1, int(region[3] * H) - h)))
        dx = int(rng.normal(0, 40 + 140 * g))
        band = np.roll(src[y0:y0 + h], dx, axis=1)
        if rng.random() < 0.35:                         # gestreckter Streifen
            row = band[h // 2:h // 2 + 1]
            x0 = int(rng.integers(0, W // 2))
            x1 = int(min(W, x0 + rng.integers(W // 6, W)))
            band = band.copy()
            band[:, x0:x1] = np.repeat(row[:, x0:x1], h, axis=0)
        f = fm[y0:y0 + h]
        img[y0:y0 + h] = band * (1 - f) + img[y0:y0 + h] * f
    return img


def tears(img, g, fm, rng):
    """weiße Scanline-Risse"""
    n = int(1 + 3 * g)
    for _ in range(n):
        y = int(rng.integers(0, H - 3))
        th = int(rng.choice([1, 1, 2, 3]))
        x0 = int(rng.integers(0, W * 3 // 4))
        x1 = int(min(W, x0 + rng.integers(W // 8, W)))
        v = float(rng.uniform(0.75, 1.1))
        ramp = np.ones(x1 - x0, np.float32)
        e = min(40, (x1 - x0) // 3)
        if e > 1:
            ramp[:e] = np.linspace(0, 1, e)
            ramp[-e:] = np.linspace(1, 0, e)
        f = 1 - fm[y:y + th, x0:x1]
        img[y:y + th, x0:x1] = np.maximum(img[y:y + th, x0:x1], v * ramp[None] * f)
        # Zeilen darunter versetzt (Riss)
        h2 = int(rng.integers(2, 14))
        dx = int(rng.normal(0, 30))
        seg = img[y + th:y + th + h2]
        ff = fm[y + th:y + th + h2]
        img[y + th:y + th + h2] = np.roll(seg, dx, axis=1) * (1 - ff) + seg * ff
    return img


class BlockMosh:
    """Digitaler Datamosh wie die Vorlage (v11): eckige Blöcke (40–160 x 10–60 Vorlagen-px) entstehen am Körper,
    Körperteile 20–120 px in Bewegungsrichtung versetzt, treppenartig gestapelt; ein Teil als grauer Verlauf.
    Blöcke bleiben 2–5 Bilder stehen, während sich der Körper weiterbewegt. Kurze weiße Risse nur an hellen Stellen.
    Außerhalb der Übergänge: nichts."""
    K = W / 1180.0                                               # Vorlagen-Pixel -> Ausgabepixel

    def __init__(self):
        self.blocks = []

    def step(self, out, clean, body, fm, g, rng, dirx, region=None):
        if g < 0.03:
            self.blocks = []
            return out
        K, q = self.K, 4
        hs, ws = H // q, W // q
        bs = cv2.resize(body, (ws, hs), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(np.clip(clean, 0, 1), (ws, hs), interpolation=cv2.INTER_AREA)
        fs = cv2.resize(fm, (ws, hs), interpolation=cv2.INTER_AREA)
        edge = np.clip(bs - cv2.erode(bs, np.ones((9, 9), np.uint8)), 0, 1)
        wgt = (0.35 * bs + edge) * sstep(0.20, 0.60, cs) * (fs < 0.05)
        if region is not None:
            yy, xx = np.mgrid[0:hs, 0:ws]
            wgt = wgt * ((xx >= region[0] * ws) & (xx < region[2] * ws) & (yy >= region[1] * hs) & (yy < region[3] * hs))
        tot = float(wgt.sum())
        if tot > 1e-3:
            pr = (wgt / tot).ravel()
            for idx in rng.choice(pr.size, int(rng.poisson(0.6 + 3.2 * g)) + 1, p=pr):
                y0, x0 = divmod(int(idx), ws)
                x0, y0 = x0 * q, y0 * q
                d = dirx if dirx != 0 else (1 if rng.random() < 0.5 else -1)
                nst = int(rng.integers(1, 6))
                bw = int(rng.uniform(40, 160) * K)
                sh = d * rng.uniform(20, 120) * K * (0.5 + 0.5 * g)
                stp = d * rng.uniform(3, 22) * K
                kind = rng.choice(['copy', 'copy', 'copy', 'copy', 'grad', 'smear'])
                up = rng.random() < 0.5
                life = int(rng.integers(2, 6))
                y = y0
                for i in range(nst):
                    bh = int(rng.uniform(10, 60) * K)
                    x = int(x0 - bw / 2 + i * stp + sh)
                    yb = y - bh if up else y
                    y = yb if up else y + bh
                    if x < 0 or yb < 0 or x + bw > W or yb + bh > H:
                        continue
                    xs = int(np.clip(x - sh * (1 + 0.15 * i), 0, W - bw))
                    if fm[yb:yb + bh, xs:xs + bw].max() > 0.05 or fm[yb:yb + bh, x:x + bw].max() > 0.3:
                        continue                                  # v14: nie Kopf-Inhalt kopieren, nie über den Kopf legen
                    src = clean[yb:yb + bh, xs:xs + bw]
                    if kind == 'grad':                            # grauer Verlauf (Block ohne Zeichnung)
                        c0 = float(src[:, :4].mean())
                        c1 = float(src[:, -4:].mean())
                        r0, r1 = float(src[:3].mean()), float(src[-3:].mean())
                        gx = np.linspace(c0, c1, bw, dtype=np.float32)[None]
                        gy = np.linspace(r0 - 0.5 * (r0 + r1), r1 - 0.5 * (r0 + r1), bh, dtype=np.float32)[:, None]
                        patch = np.clip(gx + 0.6 * gy, 0, 1.2) * float(rng.uniform(0.85, 1.25))
                    elif kind == 'smear':                         # eine Spalte über den Block gezogen
                        col = src[:, int(rng.integers(0, bw)):][:, :1]
                        patch = np.repeat(col, bw, axis=1)
                    else:
                        patch = src.copy()
                    self.blocks.append(dict(x=x, y=yb, p=patch.astype(np.float32), life=life))
        keep = []
        for b in self.blocks:
            x, y = b['x'], b['y']
            bh, bw = b['p'].shape
            a = 1 - np.clip(fm[y:y + bh, x:x + bw] * 3, 0, 1)
            if b['life'] == 1:
                a = a * 0.6
            out[y:y + bh, x:x + bw] = b['p'] * a + out[y:y + bh, x:x + bw] * (1 - a)
            b['life'] -= 1
            if b['life'] > 0:
                keep.append(b)
        self.blocks = keep[-60:]
        # kurze weiße Risse an hellen Kanten
        hot = (edge > 0.2) * (cs > 0.6) * (fs < 0.05)
        ys, xs = np.nonzero(hot)
        if len(ys):
            for k in rng.choice(len(ys), min(len(ys), int(rng.poisson(1.0 + 4.0 * g))), replace=False):
                y, x = int(ys[k] * q), int(xs[k] * q)
                L = int(rng.uniform(20, 120) * K)
                th = int(rng.choice([1, 2, 2, 3]))
                d = dirx if dirx != 0 else 1
                x0, x1 = (x, min(W, x + L)) if d > 0 else (max(0, x - L), x)
                if x1 - x0 < 4 or y + th > H:
                    continue
                ramp = np.linspace(1.0, 0.25, x1 - x0, dtype=np.float32) if d > 0 else np.linspace(0.25, 1.0, x1 - x0, dtype=np.float32)
                v = float(rng.uniform(0.9, 1.15))
                ff = 1 - np.clip(fm[y:y + th, x0:x1] * 3, 0, 1)
                out[y:y + th, x0:x1] = np.maximum(out[y:y + th, x0:x1], v * ramp[None] * ff)
        return out


class StripMosh:
    """v15: Datamosh wie die Vorlage: dünne, helle, scharfe Streifen aus dem echten Bild (kein Grau, kein Mosaik,
    keine Treppen). Meist 2–14 px hoch (Vorlagen-px), 80–600 px breit, 20–150 px seitlich versetzt; wenige Platten
    20–40 px hoch an hellen Gliedmaßen. 5–25 je Bild, nur am Körper, Kopfzone frei. Streifen stehen 1–2 Bilder."""
    K = W / 1180.0

    def __init__(self):
        self.items = []

    def step(self, out, clean, body, hz, g, rng, dirx, region=None):
        if g < 0.03:
            self.items = []
            return out
        K, q = self.K, 4
        hs, ws = H // q, W // q
        bs = cv2.resize(body, (ws, hs), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(np.clip(clean, 0, 1), (ws, hs), interpolation=cv2.INTER_AREA)
        zs = cv2.resize(hz, (ws, hs), interpolation=cv2.INTER_AREA)
        wgt = sstep(0.4, 0.8, bs) * sstep(0.22, 0.60, cs) * (zs < 0.03)          # helle Körperteile, Gliedmaßen
        if region is not None:
            yy, xx = np.mgrid[0:hs, 0:ws]
            wgt = wgt * ((xx >= region[0] * ws) & (xx < region[2] * ws) & (yy >= region[1] * hs) & (yy < region[3] * hs))
        tot = float(wgt.sum())
        if tot > 1e-3:
            pr = (wgt / tot).ravel()
            nnew = int(np.clip(rng.poisson(5.0 + 14.0 * g), 3, 22))
            for idx in rng.choice(pr.size, nnew, p=pr):
                y0, x0 = divmod(int(idx), ws)
                y0, x0 = y0 * q + int(rng.integers(0, q)), x0 * q + int(rng.integers(0, q))
                d = dirx if (dirx != 0 and rng.random() < 0.75) else (1 if rng.random() < 0.5 else -1)
                plate = False                                      # v16: keine Platten (Mosaik)
                if plate:
                    bh = int(rng.uniform(20, 40) * K)
                    bw = int(rng.uniform(60, 220) * K)
                    sh = int(d * rng.uniform(20, 90) * K)
                    life = int(rng.integers(2, 4))
                else:
                    bh = int(np.clip(3 + rng.exponential(4.5), 2, 14) * K)
                    bw = int(80 * K * (600 / 80) ** (rng.random() ** 1.7))
                    sh = int(d * rng.uniform(20, 150) * K * (0.6 + 0.4 * g))
                    life = int(rng.integers(1, 3))
                bh = max(2, bh)
                xs = int(np.clip(x0 - bw // 2 + int(rng.integers(-bw // 4, bw // 4 + 1)), 0, W - bw))
                ys = int(np.clip(y0 - bh // 2, 0, H - bh))
                xd = int(np.clip(xs + sh, 0, W - bw))
                yd = ys + (int(rng.integers(-2, 3)) * bh if rng.random() < 0.2 else 0)
                yd = int(np.clip(yd, 0, H - bh))
                if hz[ys:ys + bh, xs:xs + bw].max() > 0.05 or hz[yd:yd + bh, xd:xd + bw].max() > 0.05:
                    continue                                       # nie Kopf-Inhalt kopieren, nie über den Kopf legen
                src = clean[ys:ys + bh, xs:xs + bw].astype(np.float32)
                if src.size == 0 or float(src.max()) < 0.25:
                    continue
                mode = 'max'                                       # v16: nur aufhellen (keine Treppen)
                self.items.append(dict(x=xd, y=yd, p=src * float(rng.uniform(1.0, 1.12)), life=life, mode=mode))
        keep = []
        base = out.copy()
        for b in self.items[-25:]:
            x, y = b['x'], b['y']
            ph, pw = b['p'].shape
            reg = out[y:y + ph, x:x + pw]
            fz = 1 - np.clip(hz[y:y + ph, x:x + pw] * 4, 0, 1)
            new = np.maximum(reg, b['p']) if b['mode'] == 'max' else b['p']
            out[y:y + ph, x:x + pw] = reg + (new - reg) * fz
            b['life'] -= 1
            if b['life'] > 0:
                keep.append(b)
        self.items = keep
        return base + cv2.GaussianBlur(out - base, (0, 0), sigmaX=6.0, sigmaY=0.9)   # v16: weiche Enden, keine Stufen


def hstretch(img, k, rng):
    """Drop: Bild waagerecht auseinanderziehen (Streifen unterschiedlich stark) + Wischunschärfe"""
    out = np.empty_like(img)
    y = 0
    while y < H:
        h = int(rng.integers(6, 48))
        f = 1 + (k - 1) * float(rng.uniform(0.4, 1.6))
        cx = W * float(rng.uniform(0.35, 0.65))
        M = np.array([[f, 0, cx - f * cx], [0, 1, 0]], np.float32)
        band = img[y:y + h]
        out[y:y + h] = cv2.warpAffine(band, M, (W, band.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y += h
    sig = 3 + 9 * (k - 1)
    return cv2.GaussianBlur(out, (0, 0), sigmaX=sig, sigmaY=0.6)


def vstrips(img, g, rng, src=None):
    """senkrechte Streifen: eine Zeile senkrecht durchgezogen (Übergang 0,6 s)"""
    src = img if src is None else src
    out = img.copy()
    x = 0
    while x < W:
        w = int(rng.integers(4, 30))
        if rng.random() < g:
            yy = int(rng.integers(0, H))
            y0 = int(rng.integers(0, H // 2))
            y1 = int(rng.integers(y0 + H // 6, H + 1))
            col = src[yy:yy + 1, x:x + w] * float(rng.uniform(0.7, 1.4))
            out[y0:y1, x:x + w] = np.repeat(col, y1 - y0, axis=0)
        x += w
    return out


def zoom_blur(img, s, center=None, n=9):
    if s <= 0.003:
        return img
    cx, cy = center if center else (W / 2, H / 2)
    acc = np.zeros_like(img)
    for k in range(n):
        z = 1 + s * k / (n - 1)
        M = np.array([[z, 0, cx - z * cx], [0, z, cy - z * cy]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n


def dir_blur(img, length, angle, n=11):
    if length < 1:
        return img
    a = math.radians(angle)
    acc = np.zeros_like(img)
    for k in range(n):
        d = length * (k / (n - 1) - 0.5)
        M = np.array([[1, 0, d * math.cos(a)], [0, 1, d * math.sin(a)]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n


# ------------------------------------------------------------------------------------------------ Ablauf je Bild
# Z-Übergänge (Zeit in der Runde): der neue Shot kommt um einen hellen Körperpunkt stark vergrößert und waagerecht
# verwischt herein und wird über `dur` scharf (Zoom mit leichtem Überschwingen). Vorher zoomt der alte Shot `pre`
# Sekunden lang hinein (zp), verwischt (sp) und wird dunkel (dp). xin = neuer Shot schon vorher doppelt belichtet.
ZTRANS = [
    dict(cut=1.1667, pre=0.05, zp=0.05, sp=6, dp=0.00, z0=1.22, s0=6, dur=0.30, dx0=0.03),           # v16: C gleitet aus (Bewegung wie Vorlage)
    dict(cut=1.9000, pre=0.06, zp=0.06, sp=8, dp=0.00, z0=1.12, s0=10, dur=0.13, dx0=-0.02),
    dict(cut=2.5333, pre=0.12, zp=0.26, sp=24, dp=0.00, z0=1.45, s0=30, dur=0.16, dx0=0.07, xin=0.0),   # v16: kein Durchscheinen
    dict(cut=3.0667, pre=0.10, zp=1.30, sp=70, dp=0.92, z0=2.60, s0=75, dur=0.22, dx0=0.10),            # Drop
    dict(cut=4.4000, pre=0.10, zp=0.12, sp=10, dp=0.20, z0=1.15, s0=10, dur=0.15, dx0=-0.03),       # Glitzer: Vorlage scharf
    dict(cut=5.1833, pre=0.10, zp=0.12, sp=22, dp=0.00, z0=1.25, s0=22, dur=0.16, dx0=0.03),
]


_TRENV = None


def tr_env(t):
    """v14: Gewicht der Kamera-Drehung: 0 außerhalb der Übergänge (Datamosh-Fenster TRW und Z-Schnitte), darin weich auf 1 (ROT_RAMP s)"""
    global _TRENV
    if _TRENV is None:
        iv = [(s0, s0 + L / FPS) for (s0, L, *_r) in TRW]
        for z in ZTRANS:
            for r in (0, 1):
                c = z['cut'] + r * LOOP
                iv.append((c - z['pre'], c + z['dur']))
        _TRENV = iv
    v = 0.0
    for a, b in _TRENV:                                          # Ein-/Ausblenden INNERHALB des Übergangs (Smootherstep):
        if a < t < b:                                            # außerhalb exakt 0, die ruhigen Bilder davor/danach bleiben ruckfrei
            r = min(ROT_RAMP, 0.5 * (b - a))
            v = max(v, smootherstep(min(t - a, b - t) / r))
    return v


GLIDE_TAU, GLIDE_D = 8.0, 24.0                                   # v13: Zeitkonstante / Länge (Bilder) des Ausgleitens nach dem Schlag


def glide_exp(d):
    """1 am Schnitt, fällt exponentiell (tau 8 Bilder) und erreicht nach 24 Bildern genau 0 (kein Nachschwingen)"""
    if d >= GLIDE_D:
        return 0.0
    d = max(d, 0.0)
    e = math.exp(-GLIDE_D / GLIDE_TAU)
    return (math.exp(-d / GLIDE_TAU) - e) / (1 - e)


def zshape(u):
    """1 -> 0 mit leichtem Überschwingen unter 0 (Zoom federt nach)"""
    return (1 - u) ** 2.4 - 0.05 * math.sin(math.pi * min(max(u, 0), 1))


def ztrans(t, shot):
    """Übergangs-Zustand des Shots bei t: Zoom zx, waagerechte Unschärfe sig (Ausgabepixel), Versatz dx, Dunkel, xin"""
    tl = t - shot.round * LOOP
    st = shot.start - shot.round * LOOP
    en = st + shot.dur
    r = dict(zx=1.0, sig=0.0, dx=0.0, dark=0.0, xin=0.0, active=False)
    if shot.slot == 'A' and shot.round == 1:                  # Wiederholung: Anfang = Schnitt 5,18 s der Runde 1
        tl, st, en = tl + LOOP, st + LOOP, en + LOOP
    for tr in ZTRANS:
        c = tr['cut']
        if abs(st - c) < 0.02 and -1.5 / FPS <= tl - c < GLIDE_D / FPS:   # v13: Zoom/Versatz gleiten exponentiell aus (~24 Bilder)
            ez = glide_exp((tl - c) * FPS)
            r['zx'] = 1 + (tr['z0'] - 1) * ez
            r['dx'] = tr['dx0'] * W * ez
        if abs(st - c) < 0.02 and -1.5 / FPS <= tl - c < tr['dur']:          # neuer Shot: groß + verwischt -> scharf
            u = (tl - c) / tr['dur']
            r['sig'] = tr['s0'] * max(0.0, 1 - u) ** 1.8
            if tr['dp'] > 0.5:                                     # Drop: Bild springt Bild für Bild waagerecht (Vorlage)
                kf = int(round((tl - c) * FPS))
                r['dx'] += (1 if kf % 2 else -1) * 0.05 * W * max(0.0, 1 - u) ** 0.7
            r['active'] = True
        if abs(en - c) < 0.02 and c - tr['pre'] <= tl < c + 1.5 / FPS:      # alter Shot: zoomt verwischt hinein
            v = min(1.0, (tl - (c - tr['pre'])) / tr['pre'])
            r['zx'] = 1 + tr['zp'] * v ** 1.5
            r['sig'] = tr['sp'] * v ** 1.2
            r['dark'] = tr['dp'] * float(sstep(0.1, 0.55, v))
            r['xin'] = tr.get('xin', 0.0) * float(sstep(0.0, 1.0, v))
            r['active'] = True
    return r


# Übergänge der Vorlage (Start s, Länge in Bildern, Stärke Block-Datamosh, Glitch-Fenster in Bildern ab Start, Bereich)
TRW = [(0.53, 11, 0.0, None, None), (1.20, 5, 0.0, None, None), (2.42, 9, 1.0, (1, 9), None),
       (3.01, 19, 1.0, (4, 13), None), (3.87, 5, 0.45, (0, 6), (0.0, 0.5, 0.6, 1.0)), (4.33, 14, 0.30, (0, 8), None),
       (5.16, 6, 0.6, (0, 6), None), (5.71, 7, 0.0, None, None), (6.38, 5, 0.0, None, None), (7.60, 9, 1.0, (1, 9), None),
       (8.19, 19, 1.0, (4, 13), None), (8.92, 13, 0.45, (0, 6), (0.0, 0.5, 0.6, 1.0)), (9.51, 14, 0.0, None, None),
       (9.91, 15, 0.0, None, None)]
# zusätzliche waagerechte Unschärfe (sigma Ausgabepixel) je Übergang
TBLUR = {0.53: 3.5, 1.20: 1.5, 3.87: 2.5, 5.16: 2, 5.71: 3.5, 6.38: 1.5, 8.92: 2.5, 9.91: 2}
# überbelichtete, waagerecht verwischte Körperteile in diesen Übergängen (Vorlage: fast weiß vor tiefem Schwarz)
HOT = {0.53: 0.6, 2.42: 1.0, 3.01: 1.0, 5.16: 0.8, 5.71: 0.6, 7.60: 1.0, 8.19: 1.0}


def trans_glitch(t):
    """Block-Datamosh-Stärke, Bereich und Übergangs-Stärke (0..1) bei t (absolut)"""
    g, region, q, qa, bl = 0.0, None, 0.0, 0.0, 0.0
    for (s, L, gs, win, reg) in TRW:
        e = s + L / FPS
        w = env(t, s - 0.5 / FPS, s + 1.5 / FPS, e - 2.5 / FPS, e)
        q = max(q, HOT.get(s, 0.0) * w)
        qa = max(qa, w)
        bl = max(bl, TBLUR.get(s, 0.0) * w)
        if gs > 0 and win is not None:
            a, b = s + win[0] / FPS, s + win[1] / FPS
            v = gs * env(t, a - 0.5 / FPS, a + 1.0 / FPS, b - 1.5 / FPS, b)
            if v > g:
                g, region = v, reg
    return g, region, q, qa, bl


def fx_at(t, shot):
    """Effektstärken für Bild t (Vorlagen-Übergänge über die Zeit in der Runde, Glitch auf den Schlägen)"""
    tl = t - shot.round * LOOP
    r2 = shot.round == 1
    f = dict(mosh=0.0, bias=0.0, strips=0.0, strip_region=None, tears=0.0, smear=0.0, vstrips=0.0, trq=0.0, tra=0.0, tblur=0.0,
             zoomblur=0.0, dirblur=(0.0, 0.0), dark=0.0, slide=0.0, mirror=0.0, dexp=0.0, ghost=0.0,
             glitter=0.0, build=1.0, fly=0.0, bloom=0.0, bloom_r=0.3)
    # Intro / A: Doppelbild
    if shot.slot == 'A' and not INTRO and os.environ.get('GHOST16'):
        f['ghost'] = 0.85 * (1 - sstep(0.40, 0.55, tl)) if not r2 else 0.85 * (1 - sstep(0.52, 0.61, tl))   # v12: R2 mit dem Übergang (erst ab 5,70 s)
    # 0,53 / 0,66 s: senkrechte Streifen, Schwarz, B fällt von oben herein
    f['vstrips'] = env(tl, 0.50, 0.535, 0.60, 0.66)
    f['dark'] = max(f['dark'], 0.93 * env(tl, 0.535, 0.565, 0.615, 0.645))
    if shot.slot == 'B' and tl < 0.82:
        u = (tl - 0.615) / 0.11
        f['slide'] = 1 - ease_out(u) if u > 0 else 1.0
        f['mirror'] = 0.75 * env(tl, 0.60, 0.62, 0.66, 0.72)
    # 1,2 s: Doppelbelichtung (alter Shot scheint durch), leichte Zoom-Unschärfe – kein Blitz
    f['zoomblur'] = max(f['zoomblur'], 0.10 * env(tl, 1.12, 1.167, 1.18, 1.26))
    if shot.slot == 'C' and os.environ.get('DEXP16'):         # v16: keine Doppelbelichtung
        f['dexp'] = 0.60 * env(tl, 1.14, 1.167, 1.20, 1.31)
    # v11: Block-Datamosh nur in den 14 Übergängen der Vorlage (TRW), kein Glitch in ruhigen Shots
    f['mosh'], f['strip_region'], f['trq'], f['tra'], f['tblur'] = trans_glitch(t)
    if 3.0 <= tl < 3.32:
        f['bias'] = 1.0
    # 3,87–3,95 s: Bloom wächst von der Lichtquelle über Felix, Schnitt darin, schrumpft wieder
    f['zoomblur'] = max(f['zoomblur'], 0.08 * env(tl, 3.89, 3.925, 3.935, 3.965))
    if not r2:                                                # v16: Bloom blüht über den Schnitt und klingt in ~20 Bildern ab
        f['bloom'] = 0.32 * env(tl, 3.78, 3.91, 3.935, 3.975) if not BLOOM16 else 0.40 * env(tl, 3.78, 3.91, 3.95, 4.24)
        f['bloom_r'] = 0.22 + 0.30 * (env(tl, 3.78, 3.91, 3.935, 3.975) if not BLOOM16 else env(tl, 3.78, 3.91, 3.97, 4.24))
    else:                                                   # Runde 2: größer, 13 Bilder am Stück (v15: +2 Bilder, 8,97 s)
        tf = tl - FLASH_SHIFT / FPS
        f['bloom'] = 0.80 * (env(tf, 3.715, 3.80, 3.90, 3.975) if not BLOOM16 else env(tf, 3.715, 3.80, 3.92, 4.12))   # v16: klingt langsamer ab
        f['bloom_r'] = 0.16 + 0.26 * env(tf, 3.70, 3.82, 3.91, 4.0)
    if shot.slot == 'F':                                    # v12: Licht auf der Brust wächst als weiche Wolke (wie Vorlage)
        g = 0.55 * sstep(3.30, 3.48, tl) + 0.45 * sstep(3.48, 3.93, tl) ** 1.3
        if r2:
            tf = tl - FLASH_SHIFT / FPS
            g = 0.6 * sstep(3.28, 3.45, tf) + 0.4 * sstep(3.45, 3.90, tf) ** 1.1
        gb = (0.60 if r2 else 0.45) * g
        if gb > f['bloom']:
            f['bloom'], f['bloom_r'] = gb, max(f['bloom_r'], 0.12 + 0.22 * g)
    if shot.slot == 'F2' and os.environ.get('DEXP16'):
        f['dexp'] = 0.45 * env(tl, 3.915, 3.933, 3.94, 3.965)
    # 4,31 s: Glitzer entsteht über 8 Bilder an der Kontur, füllt den Körper (Schnitt 4,4 s liegt darin)
    f['build'] = float(np.clip((tl - 4.33) / ((25 if GLIT15 else 14) / FPS), 0, 1))   # v12: 14 Bilder; v15: Strom bis ~4,55 s, dann Kontur
    if not r2:
        f['glitter'] = env(tl, 4.30, 4.42, 4.82, 5.02)
    else:
        f['glitter'] = env(tl, 4.30, 4.42, 4.80, 4.93)
        f['fly'] = env(tl, 4.62, 4.70, 4.84, 4.92)           # 9,87 s: Glitzer fliegt nach oben weg
    # 5,1 s (Runde 1): Wisch in die Wiederholung (Blöcke kommen aus TRW)
    if not r2:
        e = env(tl, 4.98, 5.10, 5.17, 5.20)
        if e > 0:
            f['dirblur'] = (60 * e, -20.0)
    # Schluss (Runde 2, 9,91 s): Strahlen aus dem Körper, Wisch wird stärker, Schluss-Blitz (kein Glitch)
    if r2 and shot.slot == 'G':
        tf = tl - FLASH_SHIFT / FPS                          # v15: Schluss-Blitz 2 Bilder später (10,02 s)
        e = float(sstep(4.72, 4.97, tf))                     # v12: Wisch 15 Bilder ab 9,91 s
        if e > 0:
            f['dirblur'] = (150 * e, -25.0)
        eb = env(tf, 4.74, 4.82, 4.92, 4.99)                  # Licht-Ausbruch überstrahlt den Körper
        if eb > 0:
            f['bloom'], f['bloom_r'] = 0.40 * eb, 0.30 + 0.25 * eb
    return f


def tint(y):
    """kühles Schwarz-Weiß wie die Vorlage (Schatten/Mitten leicht blaugrün)"""
    y = np.clip(y, 0, 1)
    r = y * (1 - 0.11 * (1 - y))
    b = y * (1 + 0.03 * (1 - y))
    return np.dstack([r, y, np.clip(b, 0, 1)])


def ref_curve(path, cache):
    """mittlere Helligkeit der Vorlage je Bild (160x100 Graustufen, ohne rechte 20 % mit der TikTok-Leiste)"""
    cf = os.path.join(cache, 'refcurve.npy')
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=160:100:flags=area,format=gray' % (cw, h),
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    m = np.frombuffer(raw, np.uint8).reshape(-1, 100, 160).astype(np.float32).mean(axis=(1, 2)) / 255
    np.save(cf, m)
    return m


QLEV = np.linspace(0, 1, 257)
TR_HI = 0.10
SH1, SH2, CLAR, GRAIN = 1.0, 0.5, 0.25, float(os.environ.get('GRAIN_V12', 2.0)) / 255
BLOOM16 = os.environ.get('BLOOM16', '1') != '0'
FLASH_OK = [(8.85, 9.25), (9.90, 10.30)]                         # nur hier darf das Bild im Mittel über 70 gehen (Vorlagen-Zeit)
FLASH_WIN = [(8.80, 9.35), (9.85, 10.40)]                        # v15: hier Tonwerte der Vorlage FLASH_SHIFT Bilder später
FLASH_PH = [(536 + 2, 547 + 2), (599 + 2, 605 + 2)]              # r2: Blitz-Phasen von v14 (12 und 7 Bilder > 70), 2 Bilder später


def qidx(n):
    """v15: Vorlagen-Bild für Ausgabebild n (in den Blitz-Fenstern um FLASH_SHIFT verzögert)"""
    t = n / FPS
    if any(a <= t < b for a, b in FLASH_WIN):
        return max(0, n - FLASH_SHIFT)
    return n


def ref_quant(path, cache):
    """Tonwert-Verteilung der Vorlage je Bild (257 Quantile, 320x200 grau, ohne rechte 20 %)"""
    cf = os.path.join(cache, 'refquant.npy')
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=320:200:flags=area,format=gray' % (cw, h),
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 200 * 320).astype(np.float32) / 255
    Q = np.quantile(fr, QLEV, axis=1).T.astype(np.float32)
    np.save(cf, Q)
    return Q


def ref_diff(path, cache):
    """Bildänderung der Vorlage je Bild (160x100 grau, ohne rechte 20 %, mittlere absolute Differenz 0..255)"""
    cf = os.path.join(cache, 'refdiff.npy')
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=160:100:flags=area,format=gray' % (cw, h),
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 100, 160).astype(np.float32)
    d = np.concatenate([[0.0], np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))]).astype(np.float32)
    np.save(cf, d)
    return d


def ref_sharp(path, cache):
    """Schärfe der Vorlage je Bild (ohne rechte 20 %): 940 px breit, Median 3, Laplace-Varianz"""
    cf = os.path.join(cache, 'refsharp_%s.npy' % hashlib.md5(os.path.abspath(path).encode()).hexdigest()[:8])
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    h9 = int(round(h * 940 / cw))
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,format=gray' % (cw, h), '-f', 'rawvideo', '-'],
                         capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, cw)
    v = np.array([cv2.Laplacian(cv2.medianBlur(cv2.resize(g, (940, h9), interpolation=cv2.INTER_AREA), 3), cv2.CV_64F).var() for g in fr],
                 np.float32)
    np.save(cf, v)
    return v


def sharp_measure_keep(img, keep):
    """v14: wie sharp_measure, aber nur über die Bildpunkte mit keep > 0,5 (ohne Kopf)"""
    h9 = int(round(img.shape[0] * 940 / img.shape[1]))
    x = (np.clip(cv2.resize(img, (940, h9), interpolation=cv2.INTER_AREA), 0, 1) * 255 + 0.5).astype(np.uint8)
    L = cv2.Laplacian(cv2.medianBlur(x, 3), cv2.CV_64F)
    kk = cv2.resize(keep, (940, h9), interpolation=cv2.INTER_AREA) > 0.5
    return float(L[kk].var()) if kk.sum() > 2000 else float(L.var())


def sharp_measure(img):
    h9 = int(round(img.shape[0] * 940 / img.shape[1]))
    x = (np.clip(cv2.resize(img, (940, h9), interpolation=cv2.INTER_AREA), 0, 1) * 255 + 0.5).astype(np.uint8)
    return float(cv2.Laplacian(cv2.medianBlur(x, 3), cv2.CV_64F).var())


QPREV_W = float(os.environ.get('QPREV_W', 0.75))                 # Anteil der eigenen Tonwerte des Bilds davor
GAMMA_EMA = float(os.environ.get('GAMMA_EMA', 0.7))              # Helligkeits-Gamma zeitlich nachführen (0 = je Bild neu)
QSMOOTH = float(os.environ.get('QSMOOTH', 2.5))                  # Vorlagen-Tonwerte zeitlich glätten (Bilder, außerhalb der Blitze)
_MB = {'g': None}


def match_hist(out, fm, qref, qprev=None, strength=0.85, keep=None, rcap=True):
    """Tonwerte wie die Vorlage: Rang im eigenen Bild -> Wert der Vorlage (außerhalb des Gesichts).
    Damit stimmen Schwarzanteil, Mittelgrau und Spitzlichter je Bild mit der Vorlage überein."""
    o = np.clip(out, 0, 1.6)
    sm = cv2.resize(o, (320, 200), interpolation=cv2.INTER_AREA)
    qo = np.quantile(sm, QLEV).astype(np.float32)
    if qprev is not None:
        qo = QPREV_W * qprev + (1 - QPREV_W) * qo
    qs = qo + QLEV.astype(np.float32) * 1e-4                     # streng steigend
    qref = np.maximum.accumulate(gaussian_filter1d(np.asarray(qref, np.float32), 3.0, mode='nearest'))   # r3: Plateaus der 8-bit-Vorlage -> Rampen (sonst Höhenlinien im Dunst)
    xs = np.linspace(0, 1.6, 1024, dtype=np.float32)
    rank = np.interp(xs, qs, QLEV)
    lut = np.interp(rank, QLEV, qref).astype(np.float32)
    lut = np.convolve(np.pad(lut, 6, mode='edge'), np.ones(13) / 13, mode='valid').astype(np.float32)
    mapped = np.interp(o, xs, lut).astype(np.float32)             # r3: stufenlos (Tabellen-Stufen wurden vom Gamma zu Höhenlinien)
    k = strength * (1 - fm)
    if keep is not None:                                         # v15: Pulli behält seinen Ton
        k = k * (1 - keep)
        if rcap:
            mapped = np.minimum(mapped, o + RAISE_CAP0 + RAISE_CAP1 * o)   # v15: Schwarz wird nicht zu Grau angehoben (nicht im Blitz)
    return o + (mapped - o) * k, qo


def push_top(out, excl, frac_t, thr):
    """hellste Stellen außerhalb `excl` so anheben, dass der Anteil über thr frac_t erreicht (Rangfolge bleibt)"""
    sm = cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    if frac_t <= 0 or (sm > thr).mean() >= frac_t:
        return out
    ex = cv2.resize(excl, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    q = float(np.quantile(sm * (1 - ex), 1 - frac_t))
    if q >= thr or q < 0.25:
        return out
    cand = out * (1 - excl)
    new = thr + (np.clip(cand, q, 1.0) - q) / (1.0 - q) * (1.0 - thr) + 0.004
    w = sstep(q - 0.12, q + 0.03, cand)                         # weich auslaufen (keine Kante)
    return out + (np.maximum(out, new) - out) * w


def match_brightness(out, fm, target, w=0.95, cap=0.36, keep=None):
    """Helligkeit an die Vorlage angleichen: Gamma außerhalb des Gesichts (Schwarz bleibt schwarz, Weiß weiß).
    v15: keep = weitere Ausnahme (Pulli bleibt, der Rest trägt das Mittel)"""
    o = np.clip(out, 0, 1)
    if keep is not None:
        fm = np.maximum(fm, keep)
    sm = cv2.resize(o, (160, 100), interpolation=cv2.INTER_AREA)
    fs = cv2.resize(fm, (160, 100), interpolation=cv2.INTER_AREA)
    m = float(sm.mean())
    if m < 1e-3:
        return o
    want = m ** (1 - w) * max(target, 1e-3) ** w
    want = min(want, cap)
    b0 = 0.045                                                   # Schwarz (< 12) bleibt, wo es ist
    lift = lambda x, g: np.where(x > b0, b0 + (1 - b0) * (np.clip(x - b0, 0, None) / (1 - b0)) ** g, x)
    if keep is not None:                                         # v15: weich ab 0,06–0,20 (keine Kante, Schwarz bleibt schwarz)
        lift0 = lift
        lift = lambda x, g: x + (lift0(x, g) - x) * (sstep(0.06, 0.20, x) if g < 1 else 1.0)
    lo, hi = 0.45, 3.0
    g = 1.0
    for _ in range(14):
        g = 0.5 * (lo + hi)
        mm = float((lift(sm, g) * (1 - fs) + sm * fs).mean())
        if mm > want:
            lo = g
        else:
            hi = g
    if GAMMA_EMA > 0:                                            # r2: Gamma gleitet (Lichthöfe pumpen sonst von Bild zu Bild = Schein-Zoom)
        if _MB['g'] is not None:
            g = GAMMA_EMA * _MB['g'] + (1 - GAMMA_EMA) * g
        _MB['g'] = g
    if abs(g - 1) < 0.01:
        return o
    return lift(o, g) * (1 - fm) + o * fm


# ------------------------------------------------------------------------------------------------ v16: Helligkeits-Folger
FWINS = [0.53, 0.66, 1.20, 2.42, 3.01, 3.87, 4.33, 5.16, 5.71, 6.38, 7.60, 8.19, 8.92, 9.51, 9.91]
FINTRO = [(0, 32), (311, 343)]                                     # Anfang und Wiederholung: Verlauf der Vorlage


def follow_targets(ref, N, pre=3, post=22, taper=12):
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


def _bloom_base(out, c, R):
    """v16: Aufheller = weiches Licht um die hellste Stelle (Lichtquelle) + Bloom der Lichter, ohne Grundschleier"""
    sm = cv2.resize(np.clip(out, 0, 1), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    hl = np.clip(sm - 0.45, 0, None)
    b = 0.6 * cv2.GaussianBlur(hl, (0, 0), 8) + 0.4 * cv2.GaussianBlur(hl, (0, 0), 24)
    b = b / max(float(b.max()), 1e-3)
    ys, xs = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32)
    rad = np.exp(-((xs * 4 - c[0]) ** 2 + (ys * 4 - c[1]) ** 2) / (2 * (R * H) ** 2))
    g = np.clip(0.55 * b ** 0.8 + 0.85 * rad, 0, 1)
    return cv2.resize(g.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def light_center(out, prev=None, k=0.8):
    """hellste Gegend des Bildes (stark weichgezeichnet), zeitlich geglättet"""
    sm = cv2.resize(np.clip(out, 0, 1), (W // 16, H // 16), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), 3)
    y, x = np.unravel_index(int(np.argmax(sm)), sm.shape)
    c = (x * 16 + 8.0, y * 16 + 8.0)
    if prev is None:
        return c
    return (k * prev[0] + (1 - k) * c[0], k * prev[1] + (1 - k) * c[1])


def follow_apply(out, tgt, inwin, hm, pmb, dbg=None, n=0, lc=None, flash=False):
    """Mittel auf das Ziel bringen. Abdunkeln: Multiplizieren (im Übergang alles, sonst Kopf/Pulli nur schwach).
    Aufhellen: weicher Bloom (Screen mit großem Weichzeichner), Kopf und Pulli halb geschützt."""
    m0 = lum160(out)
    w = float(inwin)                                               # 1 = Übergang, 0 = frei, dazwischen weicher Rand
    pull = FOLLOW_PULL + (1 - FOLLOW_PULL) * w
    goal = m0 + pull * (tgt - m0)
    if abs(goal - m0) < 0.15:
        return out
    inwin = w >= 0.999
    if goal < m0:
        wm = np.ones_like(out) if inwin else np.clip(1 - 0.8 * (1 - w) * np.maximum(hm, pmb), 0, 1)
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
        prot = 1 - np.clip(np.maximum((0.5 if flash else FACE_PROT17) * hm, 0.5 * pmb), 0, 1)   # v17: Kopf fast ohne Schleier (im Blitz wie v16)
        lc = lc if lc is not None else light_center(out)
        o1 = np.clip(out, 0, 1)
        for R in (0.42, 0.62, 0.90):                               # erst enges Licht, nur wenn nötig breiter
            g = _bloom_base(out, lc, R) * prot
            f = lambda a, g=g: o1 + (1 - o1) * a * g
            if lum160(f(1.0)) >= goal:
                break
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
        print('FOLLOW %d tgt %.1f goal %.1f m0 %.1f m1 %.1f w %.2f' % (n, tgt, goal, m0, lum160(out), w), file=sys.stderr)
    return out


PCL_W = None


def pcl_blend(D, w):
    """v16: Stabilisierung von v15 nur, wo der Inhalt gleich blieb (w=1); sonst nur der Randzoom 1,02"""
    Z = np.array([[1.02, 0, 128 * (1 - 1.02)], [0, 1.02, 80 * (1 - 1.02)], [0, 0, 1]])
    return w * D + (1 - w) * Z


class Renderer:
    def __init__(self, shots, cache, curve=None, qref=None, refd=None, rsharp=None):
        self.shots, self.cache = shots, cache
        self.glitter = Glitter(5)
        self.prev_clean = None
        self.mosh = None
        self.bmosh = StripMosh() if STRIPS15 else BlockMosh()
        self.cam_prev = None
        self.last_out = None
        self.last_pre = None
        self.fade = None
        self.last_shot = -1
        self.last_shot_q = -1
        self.refd = refd
        self.prev_final = None
        self.grain_r = np.random.default_rng(3)
        self.hot = {}
        self.cent = None
        self.vel = (0.0, 0.0)
        self.bloom_c, self.bloom_prev, self.bloom_shot = None, 0.0, -1
        self.rsharp = None
        self.amt_prev = None
        self.prev_small, self.spd = None, None
        if rsharp is not None:                                  # Ziel-Schärfe je Bild: Vorlage ohne Übergangsbilder, ±15 Bilder Median
            trm = np.zeros(len(rsharp), bool)
            for (s0, L, *_r) in TRW:
                trm[int(round(s0 * FPS)):int(round(s0 * FPS)) + L] = True
            tg = np.zeros(len(rsharp), np.float32)
            for i in range(len(rsharp)):
                a, b = max(0, i - 15), min(len(rsharp), i + 16)
                sel = rsharp[a:b][~trm[a:b]]
                tg[i] = float(np.mean(sel)) if len(sel) else float(rsharp[i])
            self.rsharp = tg
        self.curve = None
        self.qref = None
        self.qprev = None
        self.ftgt = self.fwin = None
        self.hot_t = np.load(HOT_REF)[:, 6].astype(np.float32) if HOT_REF else None
        self.f_lc = None
        self.fdbg = os.environ.get('FOLLOW_DEBUG')
        if FOLLOW and FOLLOW_REF:
            self.ftgt, self.fwin = follow_targets(np.load(FOLLOW_REF)['m'], int(round(DUR * FPS)))
        if curve is not None:                                   # Zielhelligkeit: Vorlage, 9 Bilder Median
            from scipy.ndimage import median_filter
            self.curve = median_filter(curve, size=9, mode='nearest')
        if qref is not None:                                    # Tonwertverteilung: Vorlage, 5 Bilder Median
            from scipy.ndimage import median_filter
            Q = median_filter(qref, size=(5, 1), mode='nearest')
            if QSMOOTH > 0:                                      # r2: außerhalb der Blitze zeitlich glätten (kein Pumpen der Lichthöfe)
                from scipy.ndimage import gaussian_filter1d
                Qs = gaussian_filter1d(Q, QSMOOTH, axis=0, mode='nearest')
                for i in range(len(Q)):
                    if not any(a - 0.1 <= i / FPS < b + 0.1 for a, b in FLASH_WIN):
                        Q[i] = Qs[i]
            c = 80 / 255.0                                       # Mittelgrau (40–120) etwas zu den Enden schieben
            Q = np.clip(Q + 0.38 * (Q - c) * np.exp(-((Q - c) / 0.13) ** 2), 0, 1)
            trf = set()
            for (s0, L, *_r) in TRW:
                trf.update(range(int(round(s0 * FPS)), int(round(s0 * FPS)) + L))
            for i in range(len(Q)):                             # kein Blitz außerhalb der zwei Schluss-Flashes
                tt = i / FPS
                if i in trf:                                    # v12: Übergangsbilder heller in den Lichtern (>200)
                    Q[i] = Q[i] + (1 - Q[i]) * TR_HI * sstep(0.50, 0.82, Q[i])
                if 9.975 <= tt < 10.09:
                    Q[i] = np.clip(Q[i] * 1.08, 0, 1)
                if not any(a <= tt < b for a, b in FLASH_OK):
                    m = float(Q[i].mean())
                    if m > 0.25:
                        Q[i] *= 0.25 / m
            self.qref = Q

    def shot_at(self, t):
        k = 0
        for i, s in enumerate(self.shots):
            if s.start <= t + 1e-6:
                k = i
        return k

    def ensure(self, idxs):
        for i, s in enumerate(self.shots):
            if i in idxs:
                s.load(self.cache)
                if STAB > 0 and getattr(s, 'stab', None) is None:
                    s.stab = s.stab_table(self.cache)
            elif s.frames is not None:
                s.unload()

    def hot_point(self, shot, scene, a, face):
        """hellster Körperbereich außerhalb des Gesichts (Szenenpixel) – Mittelpunkt des Übergangs-Zooms"""
        if shot.i in self.hot:
            return self.hot[shot.i]
        q = 8
        sm = cv2.resize(np.clip(scene, 0, 1.5) * a, (WS // q, HS // q), interpolation=cv2.INTER_AREA)
        fq = face_mask((HS // q, WS // q), face[0] / q, face[1] / q, face[2] / q, 1.6)
        b = cv2.GaussianBlur(sm * (1 - fq), (0, 0), 5)
        yy, xx = np.unravel_index(int(np.argmax(b)), b.shape)
        P = (xx * q + q / 2, yy * q + q / 2)
        self.hot[shot.i] = P
        return P

    def _dbg(self, name, img, t):
        ts = os.environ.get('DBG_STAGES')
        if ts and any(abs(t - float(x)) < 0.5 / FPS for x in ts.split(',')):
            cv2.imwrite(os.environ.get('DBG_DIR', '.') + '/dbg_%.3f_%s.png' % (t, name), (np.clip(img, 0, 1) * 255).astype(np.uint8))

    def pulli(self, g, a, hm, kz, t, shot, y=None):
        """v15: Pulli-Maske (Freistellung, dunkler Stoff, ohne Kopf/Haut) und sein Ton: tiefschwarzer, glatter
        Grundton aus dem weichgezeichneten (entrauschten) Quellbild, dünne Glanzkanten an Falten (Hochpass, weich
        begrenzt), dazu ein weicher Gauß-Lichtverlauf (7,15–7,5 s wandert er über den Pulli). Werte 0..1"""
        hx = np.clip(hm * 1.6, 0, 1)
        # Haut (Hände, Arme) ist in der Quelle klar heller (> 0,5) als der Pulli (< 0,3) mit scharfer Grenze:
        # Maske scharf an der Haut (kein dunkler/grauer Rand an den Händen)
        sk = sstep(SK_LO, SK_HI, cv2.GaussianBlur(g, (0, 0), 0.8 * kz))   # Grenzpixel gehören zum Pulli (kein grauer Saum)
        sk = cv2.GaussianBlur(sk, (0, 0), 0.6 * kz)
        pm = sstep(0.45, 0.85, a) * (1 - hx) * (1 - sk)
        self.pm_nh = sstep(0.45, 0.85, a) * (1 - sk)                  # v17: Stoff/Haare ohne Kopf-Ausschluss (Schutzmaske)
        # Umgebung, die nicht Stoff ist (Haut, Kopf, außerhalb der Freistellung), für Grundton und Glanz durch Stoff-Grau
        # ersetzen: sonst färben helle Hände/Hintergrund den Pulli daneben grau (Saum) und erzeugen Schein-Glanz
        rd = max(1, int(round(2.0 * kz)))
        sk2 = sstep(0.22, 0.36, cv2.GaussianBlur(g, (0, 0), 0.8 * kz))   # auch der verwischte Saum der Hände
        nst = np.maximum(sk2, np.maximum(hx, 1 - sstep(0.3, 0.7, a)))
        nst = cv2.GaussianBlur(cv2.dilate(nst, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1))), (0, 0), 1.0 * kz)
        if PULLI17:                                                   # v17: Lücken mit dem Stoffton der Umgebung füllen (kein Sprung = keine Glanzlinie am Rand)
            keep_ = 1 - nst
            den_ = cv2.GaussianBlur(keep_, (0, 0), 4.0 * kz)
            def _fill(img, c0):
                num_ = cv2.GaussianBlur(img * keep_, (0, 0), 4.0 * kz)
                f_ = np.where(den_ > 0.05, num_ / np.maximum(den_, 1e-3), c0)
                return img * keep_ + np.minimum(f_, c0 * 2.0) * nst
            gp = _fill(g, 0.08)
        else:
            gp = g * (1 - nst) + 0.08 * nst
        Lm = cv2.GaussianBlur(gp, (0, 0), 2.0 * kz)
        near = None
        if PULLI17 and HALO17 > 0:                                    # v17: heller Saum um Hände (Quelle) -> Stoffton von weiter weg (kein grauer Ring)
            hr = max(2, int(round(HALO17 * kz)))
            near = cv2.GaussianBlur(cv2.dilate(sk2 * (1 - hx), _ell(hr)), (0, 0), 0.5 * hr)
            kw_ = (1 - near) * (1 - nst)
            den2 = cv2.GaussianBlur(kw_, (0, 0), 1.5 * hr)
            lfar = np.where(den2 > 0.03, cv2.GaussianBlur(Lm * kw_, (0, 0), 1.5 * hr) / np.maximum(den2, 1e-3), 0.08)
            Lm = Lm - np.maximum(Lm - lfar, 0) * near
        base = 0.035 + 0.15 * sstep(PB_LO, PB_HI, Lm)                 # Quelle: Pulli 0,06–0,20 -> 9–47 (weicher Verlauf)
        yy_ = g if y is None else y                                    # Glanz aus dem Tonwert-Bild (Falten deutlicher)
        yy_ = _fill(yy_, 0.06) if PULLI17 else yy_ * (1 - nst) + 0.06 * nst
        hp = cv2.GaussianBlur(yy_, (0, 0), 1.0 * kz) - cv2.GaussianBlur(yy_, (0, 0), 5.0 * kz)
        gl = sstep(GL_LO, GL_HI, hp) * (1 - nst)                       # nur die stärksten Faltenkanten
        if PULLI17:                                                   # v17: kein Glanz direkt an Haut-/Körperrand (Umriss)
            gl = gl * sstep(0.6, 0.95, cv2.GaussianBlur(cv2.erode(1 - nst, _ell(3.0 * kz)), (0, 0), 1.5 * kz))
        if near is not None:
            gl = gl * (1 - near)                                      # v17: auch kein Glanz am Rand des Saums
        gl = gl * sstep(0.02, 0.25, cv2.GaussianBlur(gl, (0, 0), 0.6 * kz))   # Einzelpunkte (Blöcke) weg, Linien bleiben
        pull = base + GL_AMP * gl
        if os.environ.get('PULLI_SAVE'):
            for ts in os.environ['PULLI_SAVE'].split(','):
                if abs(t - float(ts)) < 0.5 / FPS:
                    np.savez_compressed(os.environ.get('PULLI_SAVE_DIR', '.') + '/psave_%.3f.npz' % t, g=g.astype(np.float16), a=a.astype(np.float16), hm=hm.astype(np.float16), y=(g if y is None else y).astype(np.float16))
        if os.environ.get('PULLI_STATS'):
            mk = pm > 0.5
            if mk.sum() > 100:
                print('PST t %.3f g %s hp %s gl>0.5 %.4f base %s' % (t, np.round(np.percentile(g[mk], [10, 50, 90, 99]), 3),
                      np.round(np.percentile(hp[mk], [50, 90, 99, 99.9]), 3), float((gl[mk] * GL_AMP + base[mk] > 0.55).mean()),
                      np.round(np.percentile(base[mk], [10, 50, 90]), 3)), file=sys.stderr)
        tl = t - shot.round * LOOP
        A = PULLI_LIGHT * env(t, 7.10, 7.22, 7.40, 7.55) if (shot.slot == 'D' and shot.round == 1) else 0.0
        if A > 1e-3:
            q = 8
            ps = cv2.resize(pm, (W // q, H // q), interpolation=cv2.INTER_AREA)
            m = float(ps.sum())
            if m > 20:
                yy, xx = np.mgrid[0:H // q, 0:W // q].astype(np.float32)
                cx, cy = float((ps * xx).sum() / m) * q, float((ps * yy).sum() / m) * q
                sx = float(np.sqrt((ps * (xx * q - cx) ** 2).sum() / m))
                if getattr(self, 'pl_c', None) is not None and self.pl_c[0] == shot.i:
                    cx, cy, sx = [0.7 * o + 0.3 * v for o, v in zip(self.pl_c[1:], (cx, cy, sx))]
                self.pl_c = (shot.i, cx, cy, sx)
                u = float(np.clip((t - 7.10) / 0.45, 0, 1))
                lx = cx + sx * (-0.9 + 1.3 * smootherstep(u))           # wandert weich von links oben zur Mitte
                ly = cy + sx * (-0.6 + 0.6 * smootherstep(u))
                sig = 0.9 * sx
                d2 = ((_OX - lx) ** 2 + (_OY - ly) ** 2) / (2 * sig * sig)
                pull = pull + A * np.exp(-d2) * (0.6 + 0.8 * sstep(PB_LO, PB_HI, Lm))   # Licht folgt dem Stoff
        if os.environ.get('PULLI_SAVE'):
            for ts in os.environ['PULLI_SAVE'].split(','):
                if abs(t - float(ts)) < 0.5 / FPS:
                    np.savez_compressed(os.environ.get('PULLI_SAVE_DIR', '.') + '/pres_%.3f.npz' % t, pm=pm.astype(np.float16), pull=pull.astype(np.float16), sk=sk.astype(np.float16), nst=nst.astype(np.float16))
        return pm.astype(np.float32), pull.astype(np.float32)

    def cam_full(self, t, shot, P):
        """Kamera inkl. Übergangs-Zoom um den hellen Punkt P (Szenenpixel)"""
        f = fx_at(t, shot)
        cam = camera(t, shot)
        if f['slide'] > 0:
            cam[3] -= 0.38 * H * f['slide']
        tr = ztrans(t, shot)
        if tr['active'] or abs(tr['zx'] - 1) > 1e-6 or abs(tr['dx']) > 1e-3:
            Mb = cam_matrix(cam)
            po = Mb @ np.array([P[0], P[1], 1.0])
            cam[2] += tr['dx']
            cam[4], cam[5], cam[6] = tr['zx'], float(po[0]), float(po[1])
        return cam, tr

    def other_shot(self, shot, t, zmul, sig):
        """anderer Shot zum Doppelbelichten (vergrößert, verwischt)"""
        sc, a2, face2, _ = scene_frame(shot, t)
        P = self.hot_point(shot, sc, a2, face2)
        cam = camera(t, shot)
        po = cam_matrix(cam) @ np.array([P[0], P[1], 1.0])
        cam[4], cam[5], cam[6] = zmul, float(po[0]), float(po[1])
        o = cv2.warpAffine(sc, cam_matrix(cam), (W, H), flags=cv2.INTER_LINEAR)
        if sig > 0.5:
            o = cv2.GaussianBlur(o, (0, 0), sigmaX=sig, sigmaY=max(0.6, 0.05 * sig))
        return o

    def frame(self, n):
        t = n / FPS
        k = self.shot_at(t)
        shot = self.shots[k]
        need = {k}
        f = fx_at(t, shot)
        tr0 = ztrans(t, shot)
        if f['dexp'] > 0 and k > 0:
            need.add(k - 1)
        if tr0['xin'] > 0.01 and k + 1 < len(self.shots):
            need.add(k + 1)
        self.ensure(need)
        rng = np.random.default_rng(1000 + n)
        frame_f, asrc, corr = shot.get_src(t)                   # v14: Originalbild (Kopf zeitlich beruhigt), noch kein Resampling
        intro = INTRO and shot.slot == 'A'
        if intro:                                               # v15: Felix klein in der Lichtsäule, unten weich in den Dunst
            asrc = asrc * shot.intro_fade(t)
            self.hot[shot.i] = (INTRO_X * WS, 0.47 * HS)
        Cst = shot.stab.get(n) if (STAB > 0 and getattr(shot, 'stab', None)) else None
        if _CL is not None and n < len(_CL) and np.abs(_CL[n] - np.eye(3)).max() > 1e-7:   # r2: Rest-Ruckeln aus der Messung nachglätten (nur Felix)
            Pq = self.hot.get(shot.i)
            cq = self.cam_full(t, shot, Pq)[0] if Pq is not None else camera(t, shot)
            Kt = _SM_CL @ a3(cam_matrix(cq))
            Ccl = np.linalg.inv(Kt) @ _CL[n] @ Kt                 # Messraster -> Szenenpixel
            Cst = Ccl if Cst is None else Ccl @ Cst
        lf = shot.stab_lf.get(n) if (Cst is not None and getattr(shot, 'stab_lf', None)) else None
        sp = scene_parts(shot, t, f['ghost'], frame_f, asrc, corr, C=Cst, lf=lf)
        a, face, info = sp['a'], sp['face'], sp['info']
        fm_s = face_mask((HS, WS), face[0], face[1], face[2], 1.15)
        # Körperbewegung (für die Glitzer-Partikel)
        q = 8
        aq = cv2.resize(a, (WS // q, HS // q), interpolation=cv2.INTER_AREA)
        msum = aq.sum()
        cent = None
        if msum > 5:
            yy, xx = np.mgrid[0:aq.shape[0], 0:aq.shape[1]]
            cent = (float((aq * xx).sum() / msum * q), float((aq * yy).sum() / msum * q))
        if cent is not None and self.cent is not None and self.last_shot == k:
            v = (cent[0] - self.cent[0], cent[1] - self.cent[1])
            self.vel = (0.6 * self.vel[0] + 0.4 * v[0], 0.6 * self.vel[1] + 0.4 * v[1])
        elif self.last_shot != k:
            self.vel = (0.0, 0.0)
        self.cent = cent
        self.glitter.last_lay = None
        glay = None
        if f['glitter'] > 0:
            self.glitter.draw(0.0, a, fm_s, f['glitter'], t, f['build'], (1.0, 0.0), self.vel, f['fly'], face=face)
            glay = self.glitter.last_lay
        elif self.glitter.parts.shape[0]:
            self.glitter.parts = self.glitter.parts[:0]
        if shot.i not in self.hot:                              # Zoom-Mittelpunkt der Übergänge wie v13 (Szene + Glitzer)
            sc_old, a_old, face_old, _ = scene_frame(shot, t, ghost=f['ghost'])
            self.hot_point(shot, sc_old + (glay if glay is not None else 0.0), a_old, face_old)
        P = self.hot[shot.i]
        cam, tr = self.cam_full(t, shot, P)
        if os.environ.get('FREEZE_CAM'):
            cam = list(cam)
            cam[0], cam[1], cam[2], cam[3] = 1.19, 0.0, 15.0, -5.0
        if os.environ.get('SHARP_DEBUG'):
            print('CAM %d %s tr %s' % (n, ' '.join('%.3f' % v for v in cam[:4]), {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in tr.items()}), file=sys.stderr)
        if self.cam_prev is not None and self.last_shot == k:
            cp = self.cam_prev
        else:                                                   # erstes Bild des Shots: Bewegung aus dem Vorbild davor
            cp, _ = self.cam_full(t - 1.0 / FPS, shot, P)
        if self.last_shot != k and self.last_out is not None:
            stl = shot.start - shot.round * LOOP
            hard = abs(stl - 3.0667) < 0.02 or (BLOOM16 and abs(stl - 3.9333) < 0.02)   # v16: im Aufheller harter Schnitt (kein Doppelbild)
            self.fade = None if hard else dict(img=self.last_pre, n=0,
                                                                   nf=9 if min(abs(stl - 1.1667), abs(stl - 1.9)) < 0.02 else
                                                                   (3 if abs(stl - 3.9333) < 0.02 else 5))
        self.last_shot = k
        calm_cam = f['tra'] < 0.05 and not tr['active']
        # v14: Kamera-Unterbilder wie v13 (Verschluss 288°, Übergänge 180°); Felix je Unterbild mit EINER Abbildung
        # Quelle -> Szene -> Kamera direkt aus dem Originalbild (Lanczos), Ebenen (Licht, Hintergrund, Glitzer) mit der Kamera
        cmats = [cam_matrix(c_) for c_ in cam_subframes(cp, cam, SHUTTER if calm_cam else SHUTTER_TR)]
        Ms3 = a3(sp['M'])
        g_o, a_o = felix_direct(frame_f, asrc, corr, [(a3(Mc_) @ Ms3)[:2] for Mc_ in cmats])
        interp = cv2.INTER_LANCZOS4                              # immer Lanczos wie v13 (Wechsel linear/Lanczos ließ Lichtkanten flackern)
        zer = np.zeros((HS, WS), np.float32)
        L1 = warp_layers(np.dstack([sp['bg'], sp['dunst'], sp['rim'], sp['fo'] if sp['fo'] is not None else zer]).astype(np.float32),
                         cmats, interp)
        bg_o, dunst_o, rim_o, fo_o = L1[..., 0], L1[..., 1], L1[..., 2], L1[..., 3]
        front_o = glay_o = None
        glow_o = np.zeros((H, W), np.float32)                   # v17: wo das weiche Leuchten sitzt
        ray_o = np.zeros((H, W), np.float32)                    # v17: wo Strahlen sind
        if sp['front'] is not None or glay is not None or sp.get('gw') is not None or sp.get('rw') is not None:
            L2 = warp_layers(np.dstack([sp['front'] if sp['front'] is not None else zer, glay if glay is not None else zer,
                                        sp['gw'] if sp.get('gw') is not None else zer,
                                        sp['rw'] if sp.get('rw') is not None else zer]).astype(np.float32), cmats, interp)
            front_o = L2[..., 0] if sp['front'] is not None else None
            glay_o = L2[..., 1] if glay is not None else None
            glow_o = L2[..., 2]
            ray_o = L2[..., 3]
        self.glow_o = glow_o
        ng17 = 1 - sstep(0.004, 0.10, cv2.GaussianBlur(glow_o, (0, 0), 12))   # auch der Auslauf bleibt unberührt
        self.ng17 = ng17
        self.cam_prev = cam
        Mc = cam_matrix(cam)
        fxo, fyo = Mc @ np.array([face[0], face[1], 1.0])
        fho = face[2] * cam[0] * cam[4] / SS
        fm = face_mask((H, W), fxo, fyo, fho, 1.2)
        hreg = head_region((H, W), fxo, fyo, fho)
        hm = np.clip(np.maximum(hreg * sstep(0.1, 0.5, a_o), face_mask((H, W), fxo, fyo, fho, 1.0)), 0, 1)   # Kopf: Gesicht, Haare, Hals
        hz = np.clip(hreg * 1.6, 0, 1)                          # Kopfzone für Glitch (auch direkt daneben)
        self.hm = hm
        kzk = camera(shot.start + 0.5 * shot.dur, shot)[0] / SS    # Kerngröße je Shot fest
        y = felix_tone(g_o, a_o, fm, hm, cam[0] * cam[4] / SS, Mc, kzk)
        pm = np.zeros((H, W), np.float32)
        if PULLI:                                               # v15: Pulli tiefschwarz, glatt, dünne Glanzkanten, weicher Lichtverlauf
            pm, pull = self.pulli(g_o, a_o, hm, cam[0] * cam[4] / SS, t, shot, y=y)
            y = y * (1 - pm) + pull * pm
        if RIM17 > 0:                                           # v17: Kantenlicht aus (Umriss)
            y = y + RIM17 * rim_o * (1 - 0.7 * pm)
        if intro:                                               # v15: Silhouette vor der Lichtsäule (Kantenlicht bleibt)
            y = (y - rim_o) * (INTRO_SIL * (1 - fm) + INTRO_SIL_F * fm) + rim_o
        self.pm = pm
        a_c, y, edge17 = matte17(a_o, np.clip(y, 0, 1.3))      # v17: weiche, kleinere Maske, Saum mit Innenton
        self.edge17 = edge17
        out = bg_o * (1 - a_c) + y * a_c
        self._dbg('G_comp', out, t)
        if sp['fo'] is not None:                                 # Orbs vorn, aber nie über dem Gesicht
            out = out + fo_o * (1 - 0.8 * fm * a_o)
        out = out + dunst_o * a_c                                # Dunst vor Felix (sehr schwach)
        if front_o is not None:                                  # Strahlen brechen durch den Körper (nicht übers Gesicht)
            out = out + front_o * a_c * (1 - face_mask((H, W), fxo, fyo, fho, 1.3))
        if glay_o is not None:
            out = out + glay_o
        pmb = pm * a_o                                           # v15: Pulli-Maske, läuft durch dieselben Unschärfen wie das Bild
        if PULLI and PMB17 > 0:                                  # v17: Schutz deckt sich mit der weichen Mischmaske (Mischpixel nicht halb hochgezogen)
            pmb = self.pm_nh * a_c
        if tr['sig'] > 0.5:                                     # waagerechte Wischunschärfe des Übergangs
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=tr['sig'], sigmaY=max(0.6, 0.05 * tr['sig']))
            pmb = cv2.GaussianBlur(pmb, (0, 0), sigmaX=tr['sig'], sigmaY=max(0.6, 0.05 * tr['sig']))
        body_o = a_o
        lm_o = np.clip(fo_o * 2.0, 0, 1) if sp['fo'] is not None else np.zeros((H, W), np.float32)   # Licht-Orbs vor Felix (keine Haut)
        gl_o = np.clip(glay_o * 3.0, 0, 1) if glay_o is not None else np.zeros((H, W), np.float32)   # Glitzer: weder ausrollen noch nachschärfen
        if tr['xin'] > 0.01 and k + 1 < len(self.shots):        # neuer Shot scheint schon vergrößert + verwischt durch
            nx = self.shots[k + 1]
            trn = [z for z in ZTRANS if abs(z['cut'] - (nx.start - nx.round * LOOP)) < 0.02]
            z0, s0 = (trn[0]['z0'], trn[0]['s0']) if trn else (1.5, 30)
            o2 = self.other_shot(nx, t, z0 * 1.15, s0 * 1.3)
            scr = 1 - (1 - np.clip(out, 0, 1)) * (1 - tr['xin'] * np.clip(o2, 0, 1))
            out = scr * (1 - fm) + out * fm
        if f['slide'] > 0.02:                                     # senkrechte Wischunschärfe beim Hereinfallen
            vel = 0.38 * H * 3 * (1 - f['slide']) ** 0.67 * (1 / 0.11) / FPS * 0.5
            out = dir_blur(out, min(140, vel + 40 * f['slide']), 90.0)
            pmb = dir_blur(pmb, min(140, vel + 40 * f['slide']), 90.0)
        if f['mirror'] > 0:
            mir = np.maximum(out, out[:, ::-1])
            out = out * (1 - f['mirror']) + mir * f['mirror']
            pmb = pmb * (1 - f['mirror']) + np.maximum(pmb, pmb[:, ::-1]) * f['mirror']
        if f['dexp'] > 0 and k > 0:
            ps = self.shots[k - 1]
            o2 = self.other_shot(ps, t, 1.12, 0.0)
            scr = 1 - (1 - np.clip(out, 0, 1)) * (1 - f['dexp'] * np.clip(o2, 0, 1))
            out = scr * (1 - fm) + out * fm
        if f['trq'] > 0.02:                                       # Übergang: Körper überbelichtet + waagerecht verwischt
            hq = f['trq']
            gain = 1 + 2.2 * hq
            ex = 1.15 * (1 - np.exp(-np.clip(out, 0, None) * gain / 1.15))
            ex = cv2.GaussianBlur(ex, (0, 0), sigmaX=6 + 34 * hq, sigmaY=0.8)
            out = out + (np.maximum(ex, out) - out) * (1 - fm) * (1 - pmb)   # v15: Pulli bleibt dunkel
        clean = out.copy()
        # Glitch
        if f['mosh'] > 0.02 or (self.bmosh.items if STRIPS15 else self.bmosh.blocks):
            body = body_o
            dirx = 0
            if self.prev_clean is not None:                       # Bewegungsrichtung des Körpers (waagerecht)
                fb = block_flow(self.prev_clean, clean, 32)
                bq = cv2.resize(body, (fb.shape[1], fb.shape[0]), interpolation=cv2.INTER_AREA)
                if bq.sum() > 1:
                    mx = float((fb[..., 0] * bq).sum() / bq.sum())
                    dirx = 1 if mx > 0.6 else (-1 if mx < -0.6 else 0)
            if dirx == 0 and abs(tr['dx']) > 1:
                dirx = 1 if tr['dx'] < 0 else -1
            out = self.bmosh.step(out, clean, body, hz, f['mosh'], rng, dirx, f['strip_region'])   # v14: Kopfzone frei
        if f['vstrips'] > 0:
            out = cv2.GaussianBlur(vstrips(out, f['vstrips'], rng), (0, 0), sigmaX=3.0, sigmaY=0.6)
        if f['smear'] > 0.15:
            out = smear_blocks(out, f['smear'], hz, rng)
        if f['strips'] > 0.15:
            out = pixel_strips(out, f['strips'], hz, rng, f['strip_region'])
        if f['tears'] > 0.15:
            out = tears(out, f['tears'], hz, rng)
        if (f['mosh'] > 0.02 and not STRIPS15) or f['vstrips'] > 0:   # Glitch-Kanten leicht weich (v15: Streifen bleiben scharf)
            out = clean + cv2.GaussianBlur(out - clean, (0, 0), 1.0)
        if f['tblur'] > 0.5:                                      # Übergangsbilder weicher (waagerecht)
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=f['tblur'], sigmaY=0.6)
            pmb = cv2.GaussianBlur(pmb, (0, 0), sigmaX=f['tblur'], sigmaY=0.6)
        if f['zoomblur'] > 0:
            out = zoom_blur(out, f['zoomblur'], (fxo, fyo))
            pmb = zoom_blur(pmb, f['zoomblur'], (fxo, fyo))
        if f['dirblur'][0] > 1:
            out = dir_blur(out, *f['dirblur'], n=15)
            pmb = dir_blur(pmb, *f['dirblur'], n=15)
        self.mosh = out.copy()
        self.prev_clean = clean
        dark = min(0.72, max(f['dark'], tr['dark']))
        if dark > 0:                                             # nie ganz schwarz: Restbild + heller verwischter Streifen am Rand
            out = out * (1 - dark)
            if dark > 0.3:
                q4 = cv2.resize(np.clip(clean, 0, 1.2), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
                st = cv2.GaussianBlur(q4, (0, 0), sigmaX=22, sigmaY=1.5)
                xx = np.arange(W // 4, dtype=np.float32)[None] / (W // 4)
                side = 1 if (n // 9) % 2 else 0
                band = sstep(0.78, 0.97, xx) if side else sstep(0.78, 0.97, 1 - xx)
                st = cv2.resize(st * band * 2.2, (W, H), interpolation=cv2.INTER_LINEAR)
                out = out + st * (1 - fm) * float(sstep(0.3, 0.7, dark))
        self._dbg('F_pre_glow', out, t)
        # Glühen der Lichter
        skin_w = body_o * (1 - lm_o) * (1 - gl_o) * (1 - f['tra']) * (1 - min(1.0, max(0.0, f['bloom'] - 0.30) * 3))   # v12: Haut (kein Licht, kein Übergang)
        hi = np.clip(out - 0.80, 0, None) * (1 - 0.85 * skin_w)  # Glühen nur an Lichtern, nicht als Schleier über der Haut
        small = cv2.resize(hi, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(small, (0, 0), 5) * 0.7 + cv2.GaussianBlur(small, (0, 0), 20) * 0.45
        out = out + cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR)
        # Bloom-Übergang: wächst von der Lichtquelle über Felix (nie ganz weiß)
        if f['bloom'] > 0.01:                                    # v12: weiche, unregelmäßige Lichtwolke, Motiv bleibt sichtbar
            fho = face[2] * cam[0] * cam[4] / SS
            if shot.slot == 'F' or info['bsrc'] is None:         # v12: Wolke sitzt auf der Brust, etwas zur Lichtseite (Vorlage)
                bx, by = fxo + 0.2 * fho, fyo + 0.75 * fho
            else:
                bx, by = Mc @ np.array([info['bsrc'][0], info['bsrc'][1], 1.0])
            if os.environ.get('BLOOM_DEBUG'):
                print('BLOOM %d face %.0f %.0f %.0f c %.0f %.0f bloom %.2f r %.2f' % (n, fxo, fyo, fho, bx, by, f['bloom'], f['bloom_r']), file=sys.stderr)
            if self.bloom_c is None or self.bloom_prev < 0.01:
                self.bloom_c = (float(bx), float(by))
            elif self.bloom_shot == k:
                self.bloom_c = (0.8 * self.bloom_c[0] + 0.2 * float(bx), 0.8 * self.bloom_c[1] + 0.2 * float(by))
            self.bloom_shot = k                                  # über den Schnitt: Mitte bleibt (13 Bilder am Stück)
            cx, cy = self.bloom_c
            R = f['bloom_r'] * H
            q4, hq, wq = 4, H // 4, W // 4
            ys, xs = np.mgrid[0:hq, 0:wq].astype(np.float32)
            dxr = xs * q4 - cx
            d = np.hypot(dxr * np.where(dxr > 0, 0.75, 1.15), ys * q4 - cy) / R   # v12: wächst mehr zur Lichtseite (rechts)
            ang = np.arctan2(ys * q4 - cy, xs * q4 - cx)
            ox = int(t * 40) % (WS // 2)
            nz = cv2.resize(SMOKE_A[:HS // 2, ox:ox + WS // 2], (wq, hq), interpolation=cv2.INTER_AREA)
            if BLOOM16:                                          # v16: runder, weicher Bloom (kein ausgefranster Wolkenrand)
                rr = 0.90 + 0.10 * np.sin(3 * ang + t * 2.1 + 0.7) + 0.06 * np.sin(5 * ang - t * 3.3 + 1.3) + 0.25 * (nz - 0.35)
            else:
                rr = 0.80 + 0.30 * np.sin(3 * ang + t * 2.1 + 0.7) + 0.20 * np.sin(5 * ang - t * 3.3 + 1.3) + 1.0 * (nz - 0.35)
            shape = np.exp(-(d / np.clip(rr, 0.30, None)) ** 0.9)     # spitz: heller Kern, langer weicher Auslauf
            bq = cv2.resize(np.clip(out, 0, 1) * body_o, (wq, hq), interpolation=cv2.INTER_AREA)
            shape = np.maximum(shape, np.clip(cv2.GaussianBlur(bq, (0, 0), 12 if BLOOM16 else 4) * 2.2, 0, 1) * np.exp(-(d / 1.5) ** 2))   # wächst über das Motiv (v16: weicher Rand)
            shape = cv2.GaussianBlur(shape, (0, 0), 16)          # Rand ≥ 60 px weich
            rays_ = np.exp(-0.7 * d) * np.clip(0.5 + 0.5 * np.sin(11 * ang + 3 * nz + t * 0.8), 0, 1) ** 3
            rays_ = cv2.GaussianBlur(rays_.astype(np.float32), (0, 0), 2.5)
            lay = f['bloom'] * (1.0 * shape + 0.28 * np.exp(-d * 0.45) + (0.0 if BLOOM16 else 0.18) * rays_)   # langer Auslauf (v16: ohne Sternzacken)
            lay = 0.80 * (1 - np.exp(-lay / 0.80))
            lay = cv2.resize(lay.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * (1 - 0.5 * fm)
            o1 = np.clip(out, 0, 1)
            mod = 0.45 + 0.55 * np.clip(cv2.GaussianBlur(o1, (0, 0), 3) * 2.5, 0, 1) * body_o + 0.55 * (1 - body_o)   # dunkler Stoff bleibt im Licht sichtbar
            core = cv2.resize(np.clip(shape * 1.3 - 0.3, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) ** 2
            lay = lay * (mod + (1 - mod) * core)                   # im Kern brennt das Licht durch (Vorlage), außen bleibt das Motiv
            out = 1 - (1 - o1) * (1 - lay)
            out = out + lay * 0.7 * (o1 - cv2.GaussianBlur(o1, (0, 0), 4)) * (1 - hm)   # Zeichnung des Motivs bleibt (v14: Kopf ohne)
        self.bloom_prev = f['bloom']
        out = np.clip((out - 0.04) / 0.96, 0, None)                # Schwarz tiefer
        self.rc_w = 1.0
        if self.fade is not None:                                # Schnitt (vor dem Tonwert-Abgleich, sonst Grauschleier): altes Bild läuft vergrößert + verwischt aus
            fd = self.fade
            fd['n'] += 1
            NF = fd.get('nf', 5)
            if fd['n'] > NF:
                self.fade = None
            else:
                z = 1 + 0.035 * fd['n']
                Mz = np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]])
                old = cv2.warpAffine(fd['img'], Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                old = cv2.GaussianBlur(old, (0, 0), sigmaX=4 + 5 * fd['n'], sigmaY=1 + fd['n'])
                wn = 1 - (1 - fd['n'] / (NF + 1)) ** 2              # v12: Wechsel vorn, ruhiges Ende (kein Ruck am Schluss)
                out = out * wn + old * (1 - wn)
                pmb = pmb * wn
                self.rc_w = wn
        self.last_pre = out
        pre_m = out
        if self.qref is not None:
            if self.last_shot_q != k:
                self.qprev = None
                _MB['g'] = None
            self.last_shot_q = k
            qn = self.qref[min(qidx(n), len(self.qref) - 1)]
            fm_t = face_mask((H, W), fxo, fyo, face[2] * cam[0] * cam[4] / SS, 0.9)
            if intro:                                            # v15: Bühne ohne Rang-Abgleich (keine Konturen im Dunst), nur Mittel; Felix bleibt Silhouette
                sm_ = cv2.resize(np.clip(out, 0, 1), (160, 100), interpolation=cv2.INTER_AREA)
                bq_ = cv2.resize(a_o, (160, 100), interpolation=cv2.INTER_AREA)
                mb = float((sm_ * (1 - bq_)).mean())
                kk = float(np.clip((INTRO_MEAN - float((sm_ * bq_).mean())) / max(mb, 1e-3), 0.6, 1.6))
                out = np.minimum(out * (1 - a_o) * kk, 1.0) + out * a_o
                if os.environ.get('INTRO_DEBUG'):
                    print('INTRO %d gain %.2f mean %.1f face %.3f' % (n, kk, float(np.clip(out, 0, 1).mean()) * 255, float((out * fm).sum() / max(fm.sum(), 1))), file=sys.stderr)
            else:
                kp = np.maximum(pmb, hm) if PULLI else None      # v15: Pulli und Kopf behalten ihren Ton (sonst wandert das Licht der Vorlage in Haare/Falten)
                if PULLI and PMB17 > 0:                          # v17: dunkle Pixel am Hand-/Hautrand im Körper wie Pulli (sonst grauer Ring)
                    kp = np.maximum(kp, cv2.dilate(pmb, _ell(6)) * a_c * (1 - sstep(0.12, 0.30, out)))
                self.kp17 = kp
                flash = PULLI and any(a_ <= t - FLASH_SHIFT / FPS < b_ for a_, b_ in FLASH_OK) and float(qn.mean()) > 72 / 255
                if flash:
                    kp = hm                                      # r2: im Blitz wird alles außer dem Kopf hell (sonst bleibt der Blitz nach dem Schnitt unter 70)
                out, self.qprev = match_hist(out, fm_t, qn, self.qprev, strength=1.0, keep=kp, rcap=not flash)
                out = match_brightness(out, fm_t, float(qn.mean()) * (BR_T if PULLI else 1.0), w=1.0, cap=1.0, keep=None if flash else kp)   # Gesicht/Pulli bleiben: Rest trägt das Mittel
        elif self.curve is not None:
            tgt = float(self.curve[min(n, len(self.curve) - 1)])
            out = match_brightness(out, fm, tgt)
        self._dbg('E_post_match', out, t)
        # v12: Haut nicht ausbrennen: Lichter weich ausrollen, Hautzeichnung aus dem Bild vor dem Abgleich zurück
        if skin_w.max() > 0.05:
            knee, sc = 0.64, 0.20                                # Kurve je Pixel (keine hellen Ränder an den Händen), Haut endet bei ~0,80
            ex = np.clip(out - knee, 0, None)
            rp = knee + sc * (1 - np.exp(-ex / sc)) + np.minimum(out - knee, 0)
            lost = 1 - np.exp(-ex / sc)                          # was die Kurve an Zeichnung wegdrückt
            dp = np.clip(cv2.GaussianBlur(pre_m, (0, 0), 0.8) - cv2.GaussianBlur(pre_m, (0, 0), 3.0), -0.035, 0.035)   # Hautzeichnung ohne Pixelrauschen, ohne Kanten-Saum
            dbd = np.clip(cv2.GaussianBlur(pre_m, (0, 0), 3.0) - cv2.GaussianBlur(pre_m, (0, 0), 8.0), -0.06, 0.06)
            dbd = np.minimum(dbd, 0) + 0.3 * np.maximum(dbd, 0)       # kein heller Rahmen an der Handkante
            sk4 = cv2.resize(((wsk0 := skin_w * (1 - fm)) > 0.5).astype(np.uint8) * (out > 0.55).astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
            dist = cv2.resize(cv2.distanceTransform(sk4, cv2.DIST_L2, 3), (W, H), interpolation=cv2.INTER_LINEAR) * 4
            vol = 0.86 + 0.14 * sstep(1.0, 26.0, dist)           # Hände rund: zum Rand hin dunkler (keine ausgeschnittene Fläche)
            skm = cv2.GaussianBlur(cv2.resize(sk4.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
            nhm = 1 - hm                                         # v14: im Kopf nur die Kurve, keine Zeichnung/Schattierung
            rolled = (rp + (dp * 1.5 * sstep(0.55, 0.75, out) * flat_w(pre_m) + dbd * lost * flat_w(pre_m, grow=17)) * nhm) * (1 - (1 - vol) * skm * nhm)
            wsk = skin_w * (1 - fm)                              # Gesicht behält die Kurve wie v11
            out = out + (rolled - out) * wsk
        out = out + (1.0 - out) * 0.65 * (1 - 0.3 * f['tra']) * sstep(0.84, 0.97, out) * (1 - fm) * (1 - 0.95 * skin_w)   # Spitzlichter (Lichter, nicht Haut)
        self._dbg('D_pre_sharp', out, t)
        # v12: Nachschärfen nach Zoom/Warp (Bild ist S/W = Helligkeit): Radius 1,2 px kräftig, 2,6 px mittel, lokaler Kontrast
        tq = 1 - 0.85 * f['tra']
        o = out
        b1 = cv2.GaussianBlur(o, (0, 0), 1.2)
        b2 = cv2.GaussianBlur(o, (0, 0), 2.6)
        b3 = cv2.resize(cv2.GaussianBlur(cv2.resize(o, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3.5), (W, H),
                        interpolation=cv2.INTER_LINEAR)
        om = cv2.GaussianBlur(o, (0, 0), 0.7)                   # feine Stufe ohne Einzelpixel-Rauschen (sonst krisselige Haut)
        shadow = (1 - sstep(0.10, 0.32, o)) * (1 - fm)          # lokaler Kontrast in dunklem Stoff (Vorlage: Zeichnung bis ins Schwarz)
        det = (om - b1) * (SH1 - 0.3 * fm) + (o - b2) * (SH2 - 0.25 * fm + 0.9 * shadow) + (o - b3) * (CLAR - 0.13 * fm) * (1 - sstep(0.75, 0.95, o))
        sw = (0.3 + 0.7 * body_o) * (1 - lm_o) * (1 - gl_o)     # Felix (Haut, Haare, Stoff), nicht Lichter/Glitzer
        k5 = np.ones((5, 5), np.uint8)
        ne17 = 1 - edge17                                       # v17: weiche Kante nicht wieder scharf machen
        dsw = det * sw * (1 - hm) * (1 - pmb) * ne17            # v14: Kopf bekommt nur den schwachen Unsharp unten (v15: Pulli glatt)
        keep = ((1 - hm) * (1 - pmb)).astype(np.float32)
        kz = cam[0] * cam[4] / SS                               # v14: Felix-Schärfe von v13 (vorher in der Szene) jetzt hier, einmal
        fix = (o - cv2.GaussianBlur(o, (0, 0), 1.3 * kz)) * LOOK['sharp'] * body_o * (1 - hm) * (1 - lm_o) * (1 - gl_o) * tq * (1 - pmb) * ne17
        o_f = o + fix
        amt = tq * (self.amt_prev if self.amt_prev is not None else 1.0)   # Übergang: Stärke läuft weiter (kein Sprung danach)
        c_lo, c_hi = cv2.erode(o, k5) - 0.025, cv2.dilate(o, k5) + 0.025   # Grenzen gegen helle/dunkle Säume
        if self.rsharp is not None and f['tra'] < 0.05 and not tr['active']:   # Schärfe je Bild wie die Vorlage (ruhige/bewegte Shots)
            rdn = float(self.refd[min(n, len(self.refd) - 1)]) if self.refd is not None else 0.0
            T = float(self.rsharp[min(n, len(self.rsharp) - 1)]) * (1.10 if rdn < 4.0 else 0.92)   # ruhig etwas über der Vorlage (dunkle Szenen erreichen sie nicht)
            if self.prev_small is not None:                     # v13: Ziel nach Bildtempo (Bewegungsunschärfe bleibt stehen)
                v_ = frame_speed(self.prev_small, small_gray(o))
                if v_ is not None:
                    self.spd = v_ if self.spd is None else 0.5 * v_ + 0.5 * self.spd
                T *= speed_gain(self.spd if self.spd is not None else 0.0)
            cands = [-0.8, -0.4, 0.0, 0.5, 1.0, 1.6, 2.3, 3.0, 3.8, 4.8, 6.0]   # wie v13 (mehr macht dunkle Körper knusprig, Kopf zählt nicht mehr mit)
            vals = [sharp_measure_keep(np.clip(o_f + c_ * dsw, c_lo, c_hi), keep) for c_ in cands]   # v14: Ziel nur außerhalb des Kopfs
            sv = np.sqrt(np.maximum(vals, 0))
            amt = float(np.interp(np.sqrt(T), sv, cands)) if all(np.diff(sv) > 0) else cands[int(np.argmin(np.abs(np.array(vals) - T)))]
            amt = 0.3 * amt + 0.7 * self.amt_prev if self.amt_prev is not None else amt   # weich nachführen (sonst pumpt die Schärfe)
            self.amt_prev = amt
            if os.environ.get('SHARP_DEBUG'):
                print('SHARP %d T %.1f amt %.2f lo %.1f hi %.1f' % (n, T, amt, vals[0], vals[-1]), file=sys.stderr)
        out = np.clip(o_f + dsw * amt, c_lo, c_hi)
        self._dbg('C_sharp', out, t)
        hs = HEAD_SHARP_SLOT.get(shot.slot, HEAD_SHARP) * (1 - 0.85 * f['tra'])
        if hs > 0:                                               # v14: Kopf: einmal schwach nachschärfen (Radius <= 1 px), kein Saum
            k3 = np.ones((3, 3), np.uint8)
            hsh = np.clip(o + (o - cv2.GaussianBlur(o, (0, 0), HEAD_SIG)) * hs, cv2.erode(o, k3) - 0.01, cv2.dilate(o, k3) + 0.01)
            hmk = hm * ne17                                      # v17: Haar-/Kopfkante bleibt weich
            out = out * (1 - hmk) + hsh * hmk
        if self.qref is not None:
            fl_ok = any(a_ <= t - FLASH_SHIFT / FPS < b_ for a_, b_ in FLASH_OK)
            if f['tra'] > 0.3 and not fl_ok:                    # Übergangsbilder: Lichter etwas heller
                out = push_top(out, np.maximum(hm, pmb) if getattr(self, 'kp17', None) is None else self.kp17, min(0.5, float((qn > 200 / 255).mean())), 0.79)
        if dark > 0.3:
            q4 = cv2.resize(np.clip(clean, 0, 1.2), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            prof = np.sort(q4, axis=1)[:, -max(4, W // 40):].mean(axis=1)           # hellste Stellen je Zeile
            prof = cv2.GaussianBlur(prof[:, None], (0, 0), 3)[:, 0]
            prof = prof / (prof.max() + 1e-4)
            xx = np.arange(W // 4, dtype=np.float32)[None] / (W // 4)
            band = sstep(0.80, 0.985, xx) if (n // 9) % 2 else sstep(0.80, 0.985, 1 - xx)
            streak = cv2.resize((prof[:, None] * band).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            m = float(cv2.resize(np.clip(out, 0, 1), (160, 100), interpolation=cv2.INTER_AREA).mean())
            sm_ = float(cv2.resize(streak, (160, 100), interpolation=cv2.INTER_AREA).mean())
            want = 5.5 / 255
            if m < want and sm_ > 1e-4:
                out = out + streak * (1 - fm) * min(1.2 / max(float(streak.max()), 1e-3), (want - m) / sm_)
        self._dbg('B_hot', out, t)
        if MIDC_A > 0:                                           # r5: weniger Mittelgrau (Vorlage ~11 %): Dunst/Licht um 0,25 gespreizt, Kopf und Pulli nicht
            wv = sstep(0.07, 0.15, out) * (1 - sstep(0.42, 0.56, out)) * ng17   # v17: Leuchten bleibt weich
            out = out + (MIDC_C - out) * (-MIDC_A * wv) * (1 - hm) * (1 - pmb)
        if HOT240 > 0:                                           # v15: Licht-Kerne heller (Flares, Lichtquellen, Funken), nie Pulli/Haut/Kopf
            lsrc = np.clip((1 - body_o) * sstep(0.30, 0.75, bg_o) + lm_o + (1 - body_o) * gl_o, 0, 1) * (1 - hm) * (1 - pmb) * ng17
            core = sstep(HOT_LO, HOT_HI, out) * lsrc
            out = out + (1.0 - out) * 0.92 * core
        if EDGE_RC > 0:                                          # v17: Kante neu mischen: Ton innen/außen je nach weicher Maske (keine Linie/Halo aus Abgleich, Schärfen, Lichtern)
            wrc = EDGE_RC * self.rc_w * (1 - f['tra']) * (tr['sig'] <= 0.5) * (f['slide'] <= 0.02) * (f['mirror'] <= 0) * (tr['xin'] <= 0.01) * (f['dexp'] <= 0)
            if os.environ.get('RC_DEBUG'):
                print('RC %d wrc %.2f rcw %.2f tra %.2f sig %.2f slide %.2f mir %.2f xin %.2f dexp %.2f' % (n, wrc, self.rc_w, f['tra'], tr['sig'], f['slide'], f['mirror'], tr['xin'], f['dexp']), file=sys.stderr)
                self._dbg('Y_ac', a_c, t)
            if wrc > 0.01:                                       # Kopf/Haare ausgenommen (halbdurchsichtige Strähnen sind echte Zeichnung)
                out = recomp17(out, a_c, wrc * (1 - np.clip(hreg * 2.0, 0, 1)))
        if RAYDIM17 > 0 and float(ray_o.max()) > 0.05:          # v17: Strahlen dezenter: Überschuss über die Umgebung verkleinern (Kopf/Körper frei)
            out = raydim17(out, ray_o, a_c, hm)
        self._dbg('A_lim', out, t)
        if self.refd is not None and self.prev_final is not None:
            rd = float(self.refd[min(n, len(self.refd) - 1)])
            if True:                                               # Sprung höchstens Vorlage + 2 (ruhig) bzw. 1,35 × Vorlage + 3 (Übergang)
                cur_s = cv2.resize(np.clip(out, 0, 1), (160, 100), interpolation=cv2.INTER_AREA)
                prv_s = cv2.resize(np.clip(self.prev_final, 0, 1), (160, 100), interpolation=cv2.INTER_AREA)
                dd = float(np.abs(cur_s - prv_s).mean()) * 255
                lim = max(11.5, rd + 2.0) if rd <= 12.0 else rd * 1.1 + 2.0
                if shot.slot == 'F2' and t - shot.start < 4.0 / FPS:   # Schnitt 3,93 s: Vorlage schneidet hart (sonst zieht sich der Wechsel über 8 Bilder)
                    lim = max(lim, 30.0) if not BLOOM16 else 1e9      # v16: harter Schnitt im Aufheller, kein Doppelbild
                if os.environ.get('SHARP_DEBUG'):
                    print('LIM %d dd %.1f lim %.1f rd %.1f fade %s' % (n, dd, lim, rd, None if self.fade is None else self.fade['n']), file=sys.stderr)
                if dd > lim:
                    al = lim / dd
                    out = self.prev_final + (out - self.prev_final) * al
        if self.qref is not None:                                # r2/r3: Blitz-Phasen genau halten, sonst nie über 67 (kein dritter Blitz)
            m_ = float(cv2.resize(np.clip(out, 0, 1), (160, 100), interpolation=cv2.INTER_AREA).mean())
            inph = any(a_ <= n <= b_ for a_, b_ in FLASH_PH)
            if inph and m_ < 73 / 255:
                out = out + (1 - np.clip(out, 0, 1)) * ((73 / 255 - m_) / max(1 - m_, 1e-3))
            elif not inph and m_ > 67 / 255:
                out = out * (67 / 255 / m_)
        self.prev_final = out
        self.prev_small = small_gray(out)
        self.last_out = out
        self.last_body = (Mc, a)
        if os.environ.get('SHARP_DEBUG'):
            print('PRE %d %.1f' % (n, sharp_measure(out)), file=sys.stderr)
        if _PCL is not None and n < len(_PCL) and np.abs(_PCL[n] - np.eye(3)).max() > 1e-7:
            Dn = _PCL[n] if PCL_W is None else pcl_blend(_PCL[n], PCL_W[n])   # v16: neue Inhalte -> nur Randzoom
            Wp = (np.linalg.inv(_SM_CL) @ Dn @ _SM_CL)[:2]           # Messraster -> Ausgabepixel
            out = cv2.warpAffine(out, Wp, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            hm = cv2.warpAffine(hm, Wp, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pmb = cv2.warpAffine(pmb, Wp, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if isinstance(pmb, np.ndarray) and pmb.ndim == 2 else pmb
        out = out + self.grain_r.normal(0, GRAIN, (H, W)).astype(np.float32) * (0.6 + 0.4 * np.clip(out, 0, 1)) * (1 - hm) * (1 - pmb)   # feines Korn, nicht im Kopf/Pulli
        self.pmb = pmb
        if FOLLOW and self.ftgt is not None and n < len(self.ftgt):  # v16: Helligkeit je Bild wie die Vorlage
            flash17 = GLOW17 > 0 and any(a_ <= n <= b_ for a_, b_ in FLASH_PH)
            self.f_lc = light_center(out * self.ng17 if flash17 else out, self.f_lc if getattr(self, 'f_shot', None) == k else None)
            self.f_shot = k                                      # v17: Blitz-Licht nicht am Randleuchten (sonst runde weiße Scheibe), sondern wie v16
            out = follow_apply(out, float(self.ftgt[n]), float(self.fwin[n]), hm, pmb, self.fdbg, n, self.f_lc, flash=flash17)
        if self.hot_t is not None and n < len(self.hot_t):       # v17: Anteil > 240 wie v16 (Lichtkerne im Leuchten am Rand statt Kugeln)
            out = hot_fill17(out, float(self.hot_t[n]), a_c, np.maximum(hm, fm), pmb, glow_o)
        if os.environ.get('SHARP_DEBUG'):
            print('FIN %d %.1f' % (n, sharp_measure(out)), file=sys.stderr)
        self._dbg('Z_final', out, t)
        return (tint(out) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ Hauptprogramm
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project')
    ap.add_argument('faces')
    ap.add_argument('out')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--audio')
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=DUR)
    ap.add_argument('--stills')
    ap.add_argument('--ref')
    ap.add_argument('--bitrate', default='24M')
    ap.add_argument('--prep', action='store_true')
    ap.add_argument('--ref-curve', help='Vorlage: Helligkeit je Bild als Ziel')
    ap.add_argument('--ref-orig', help='Original-Aufnahme der Vorlage (Schärfe-Ziel je Bild, sonst --ref-curve)')
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    shots = load_shots(a.project, a.faces)
    global PCL_W
    if _PCL is not None:                                           # v16: neue Quellstellen -> Stabilisierung aus (weich 6 Bilder)
        N = len(_PCL)
        wv = np.ones(N, np.float32)
        for s_ in shots:
            if 'clips120_v16' in s_.path:
                wv[max(0, int(s_.start * FPS)):min(N, int((s_.start + s_.dur) * FPS) + 1)] = 0.0
        wv = np.clip(gaussian_filter1d(wv, 2.5, mode='nearest'), 0, 1)
        wv[wv > 0.995] = 1.0
        PCL_W = wv
    curve = ref_curve(a.ref_curve, a.cache) if a.ref_curve else None
    qref = ref_quant(a.ref_curve, a.cache) if a.ref_curve else None
    refd = ref_diff(a.ref_curve, a.cache) if a.ref_curve else None
    rsrc = a.ref_orig or a.ref_curve
    rsharp = ref_sharp(rsrc, a.cache) if rsrc else None
    R = Renderer(shots, a.cache, curve, qref, refd, rsharp)
    if a.prep:
        for s in shots:
            s.load(a.cache)
            print('Alpha', s.i, s.key, flush=True)
            s.unload()
        return
    if a.stills:
        ts = [float(x) for x in a.stills.split(',')]
        rows = []
        for tt in ts:
            n = int(round(tt * FPS))
            for m in range(max(0, n - 6), n):                      # Vorlauf (Datamosh, Kamera)
                R.frame(m)
            img = R.frame(n)[..., ::-1]
            if a.ref:
                raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.4f' % (n / FPS), '-i', a.ref, '-frames:v', '1',
                                      '-vf', 'scale=%d:%d' % (W, H), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                                     capture_output=True).stdout
                ref = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                img = np.hstack([ref, img])
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.putText(img, '%.3f' % tt, (8, 24), 0, 0.8, (0, 255, 255), 2)
            rows.append(img)
        cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    n0, n1 = int(round(a.t0 * FPS)), min(int(round(a.t1 * FPS)), int(round(DUR * FPS)))
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS),
           '-i', '-']
    if a.audio:
        cmd += ['-ss', '%.4f' % (n0 / FPS), '-t', '%.4f' % ((n1 - n0) / FPS), '-i', a.audio, '-map', '0:v', '-map', '1:a',
                '-c:a', 'aac', '-b:a', '256k']
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-b:v', a.bitrate, '-maxrate', '40M', '-bufsize', '60M',
            '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-movflags', '+faststart', a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for m in range(max(0, n0 - 6), n0):
        R.frame(m)
    import time
    t_start = time.time()
    pdump = os.environ.get('PULLI_DUMP')                         # v15-Prüfung: Pulli-Maske je Bild speichern
    pms = []
    for n in range(n0, n1):
        p.stdin.write(R.frame(n).tobytes())
        if pdump:
            pms.append((cv2.resize(R.pmb, (W // 2, H // 2), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8))
        if (n - n0) % 30 == 0:
            print('Bild %d/%d  %.1f s' % (n, n1, time.time() - t_start), flush=True)
    p.stdin.close()
    p.wait()
    if pdump:
        np.savez_compressed(pdump, pm=np.stack(pms), n0=n0)
    print('FERTIG', a.out)


if __name__ == '__main__':
    main()
