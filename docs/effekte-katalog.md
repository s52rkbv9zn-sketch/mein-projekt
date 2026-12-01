# Effekt- und Übergangs-Katalog

Gemessen am Referenz-Edit von @sorinyx (Han / Stray Kids, Song mit ca. 136 BPM), Bild für Bild.
Umgesetzt in `projects/felix-sorinyx/render.py` (Stand v15, vom Nutzer abgenommen).

Alle Zeiten in **Bildern bei 30 fps** (Bild n = n/30 s). „Schnittbild“ = erstes Bild des neuen Clips.
Offsets wie `-2`, `0`, `+1` beziehen sich auf das Schnittbild.

---

## 1. Bausteine (Parameter im Renderer)

| Kürzel | Bedeutung | Typische Werte |
|---|---|---|
| `L` + `d` | Streifen-Bewegungsunschärfe (Box-Blur), Länge = L × Bildbreite; Richtung `v` vertikal, `h` horizontal, `d` diagonal 45° | 0,03 (Hauch) … 0,50 (voll verwischt) |
| `sig` | weiche Gauß-Unschärfe (Pixel bei 1080 px) | 1 … 40 |
| `mul` | Helligkeit / Abdunkeln | 0,15 (fast schwarz) … 0,9 |
| `echo` | Doppelbild: dieselbe Aufnahme 1,18× vergrößert, um (−10 %, −3 %) versetzt, überblendet | 0,10 … 0,45 |
| `cout` / `cin` | schwarzer Kreis wächst über das alte Bild / neues Bild erscheint im Kreis (Radius × Bildbreite, harte Kante) | 0,006 … 0,55 |
| `vig` | zusätzliche Randabdunkelung | 0,1 … 0,5 |
| `expo`, `glow`, `leak` | Belichtung ×, Leuchten heller Stellen, warmer Lichtfleck oben rechts | |
| Kamera | Zoom pro Bild aus der Referenz gemessen (`ref_camera.json`) + Bewegungsunschärfe passend zur Zoom-Geschwindigkeit (180°-Verschluss, in starken Übergangsbildern 360°) | |

---

## 2. Kamerabewegung – der Hauptgrund, warum es „flüssig“ wirkt

* Jeder Clip zoomt **durchgehend**: 2–5 % pro Bild (Mittel 2,3 %), die Richtung wechselt pro Clip (rein / raus).
* Vor dem Schnitt **beschleunigt** die Bewegung (Beispiel: +1,4 → +1,7 → +6,7 % pro Bild).
* Am Schnitt kehrt die Richtung um, so wie in der Referenz. In schnellen Abschnitten läuft der Zoom dagegen in dieselbe Richtung weiter.
* **Fehler, den ich vorher gemacht hatte:** Ich hatte zu langsam gezoomt (~0,9 %/Bild), und die Richtung kippte kurz vor und nach jedem Schnitt. Das wirkte abgehackt.
* Grenzen: Zoom maximal 1,42× (sonst wird das Bild unscharf), minimal 1,0 (keine gespiegelten Ränder).
* Drehungen aus der Messung **nicht** übernehmen. Sie stammen meist von Kopf- oder Körperbewegungen. Prüfen lässt sich das mit `kamera_profil.py --maske hintergrund`.
* Ergebnis: Korrelation mit der Referenz 0,87 (vorher 0,34), gleiche mittlere Zoom-Geschwindigkeit.

---

## 3. Übergänge der Referenz (Teil 1; Teil 2 = dieselben Effekte 214 Bilder später)

| Schnittbild | Typ | Ablauf |
|---|---|---|
| 117 (3,90 s) | Intro → Clip 1 | siehe Abschnitt 4 |
| 131 | horizontale Zoom-Streifen | −2/−1 diagonale Streifen, leicht dunkler · 0: starke horizontale Streifen (L .45), Helligkeit .48 · +1 Streifen + leichtes Echo · +2 fast scharf |
| 143 | leicht | 0: kurze diagonale Streifen (L .08), +1 fast scharf |
| 159 | tief, vertikal + Echo | −3…−1 vertikale Streifen L .05/.30/.50, bis Helligkeit .2 · 0: L .25, .5 · +2…+4 Echo .45/.40/.28 |
| 173 | tiefer Dunkel-Übergang | −2: L .30 · −1/0: L .45/.40 + sig 3, Helligkeit .35 · +1/+2 diagonal ausklingend |
| 186 | vertikal, mittel | −1: L .40, .6 · 0: L .35, .7 |
| 199 | vertikal → weich | −1: L .45, .55 · 0: sig 4 · +1: sig 2 |
| 211 | tief | −2: sig 1,5 · −1: L .50 + sig 6, Helligkeit .35 · 0…+2 diagonal ausklingend |
| 226 | horizontal + Echo | in den hellen Teal-Clip, Echo .40/.25 bei +2/+3 |
| 239 | **schwarzer Kreis** | Kreis wächst über 5 Bilder: Radius .006 → .023 → .054 → .12 → .283 × Breite, harte Kante, rein schwarz; dabei Rand abdunkeln (vig .1/.28/.5) und leicht hineinzoomen · 0: neues Bild **im** Kreis (cin .40) mit vertikalen Streifen · +1: cin .55 · +2 fast scharf |
| 252 | vertikal, mittel | −1: L .50, .75 · 0: L .20 + sig 2 |
| 264 | weich + langes Echo | 0: sig 5 · +2…+6 Echo .32 → .10 |
| 279–330 | schneller Teil | in der Referenz harte Schnitte mit Lichtfleck/Belichtung, **bei uns auf Trommelschläge umgebaut** (Abschnitt 5) |
| 331 | Start Teil 2 | Einblendung aus dem Dunkeln wie bei 117 |

Teal-Clip (226–238): heller High-Key-Look (`teal_look.py`) passend zum Kreis.

---

## 4. Intro (Bild 0–116) – immer nur EIN Clip

* **Stotter-Sprünge im selben Clip** an den Flacker-Beats: Sprünge bei Bild 48, 52, 53, 59, 65, 85 (`INTRO_SEG`).
* **Schwarz-Weiß-Flackern** für 2–3 Bilder: 45–47, 50–51, 55–56, 59–61.
* **Zoom-Stöße** aus der Referenz-Kamerakurve (bis 1,5×): Schübe von +3 bis +4,7 % pro Bild bei 0,6–0,8 s und 2,1–3,3 s.
* **Farbe blendet weich aus** ab Bild 101 (Sättigung nach Referenzkurve 0,26 → 0,04 bis Bild 116). Kein harter Sprung auf S/W.
* **Lichtblitz**: Bild 111 stark, 112 schwach, als weißer Streifen am linken Rand.
* **Übergang in Clip 1** (Bild 111–127):
  * **Kippen:** Drehung 0 → −9,2° (gegen den Uhrzeigersinn) über die Bilder 111–116. Dabei rutscht das Bild etwa 5 % nach oben und 1 % nach links. Gemessen am Hintergrund (Lautsprecher), nicht an der Person.
  * **Wellen-Shake („kleiner Shake, ohne dass das Bild wackelt“):** Eine feine Wellenverzerrung beginnt bei Bild 113 mit 0,1 % der Breite. Bei 117–119 erreicht sie 0,5 % und klingt bis 127 aus. Wellenlängen: 0,45 × Breite plus eine feine von 0,09 ×. Die Phase springt in jedem Bild. In der Referenz erkennt man den Effekt an einer gewellten dunklen Kante am rechten Bildrand und an welligen Lautsprecher-Linien. Bleib dezent, sonst wirkt das Gesicht „flüssig“.
  * Bild 117 ist fast schwarz und sehr weich (sig 40, Helligkeit .32). Bild 118 ist weich unscharf mit kurzen diagonalen Streifen. 119–120 klingen aus.
  * Der neue Clip kommt um +5° gedreht herein und dreht sich bis Bild 120 an seinen Platz zurück, in derselben Richtung wie das Kippen.

---

## 5. Trommel-Break 9,15–10,90 s (Wunsch des Nutzers, weicht von der Referenz ab)

* In der Tonspur gibt es 9 Trommelschläge im Achtel-Abstand (~137 BPM). Gemessen mit `beats.py song 8.9 11.2`.
* Deshalb 9 Clips mit je einem **Schnitt auf jedem Schlag**: Schnittbild = floor(t × 30) → 274, 280, 287, 294, 300, 307, 313, 320, 327.
* **Alle gleicher Übergang:** Jeder Clip zoomt mit derselben Geschwindigkeitskurve hinein (5 % → 2,2 % → 4,5 % pro Bild). Der Zoom läuft über die Schnitte durch.
* Auf jedem Schlag ein kurzer **Lichtimpuls**: Belichtung ×1,12 im Schlagbild, ×1,04 im nächsten Bild.
* **Clean:** keine Streifen, kein Abdunkeln, kein Echo; alle Clips mit derselben Farbstimmung.

---

## 6. Looks

* **CC-Filter** (`edit-toolkit/look.py`, nachgebaut nach einem vom Nutzer geschickten Avatar-Edit):
  * Tonwerte: Schwarzpunkt 0,018, Weißpunkt 0,975, Gamma 1,06, S-Kurve 40 %
  * Farbe: Sättigung ×1,3 (weniger bei schon satten Farben), Schatten kühl / Lichter warm
  * Schärfe und Glow: Klarheit 0,22, Detail 0,30, Glow 0,12
  * Danach eine Vignette von 22 %.
* **Teal-High-Key** (`teal_look.py`): luftiges Weiß, dunkle und neutrale Töne werden weich türkis, Haut, Rot und Pink bleiben erhalten.
* **Pink-Selektiv** (ffmpeg `colorhold`) für Clip 12, der danach weich auf S/W ausbleicht; **Rot-Selektiv** für den Clip mit roten Haaren.

---

## 7. Technik und Qualität

* **Bildschirmaufnahmen** sind 60-fps-Container mit doppelten Bildern. Duplikate entfernen (mittlere Differenz < 0,18), echte Bildzeiten über `showinfo` nutzen. Tempo je Quelle:
  * 60 fps → 1,0
  * 50 fps → 1,2 (im Intro 0,6)
  * 30 fps → 1,0
  * 25 fps → 25/30
  * 24 fps → 24/30
* **Zuschnitt:** Videobereich der iPhone-Aufnahme `crop=2096:1180:230:0` (nach Drehung). Danach je Szene ein quadratischer Ausschnitt ohne Untertitel, Logos und Leisten (`scenes.py`). Jede Szene über ihre ganze Länge prüfen.
* **Ausgabe:** 1080×1080, 30 fps, x264 slow CRF 15, tune film, BT.709, AAC 256k. Der Ton ist die Tonspur der Referenz.
* **Vorverarbeitung:** Rauschfilter `hqdn3d=2.2:1.8:3:3` vor dem Hochskalieren, Skalierung mit Lanczos.


---

# Referenz 4: Konzert-Edit (@mitanori), umgesetzt in `projects/felix-konzert`

576×576, 30 fps, 17,4 s. Bildnummern = t × 30. Edit bis Bild 469, danach schwarz (Musik läuft bis 17,4 s).

* **Aufbau:** 10 Szenen (Schnitte 0, 22, 60, 75, 97, 119, 141, 177, 190, 214). Ab Bild 235 kommen **dieselben Clips mit denselben Momenten** noch einmal (alle Schnitte +235).
* **Übergang „Unschärfe-Blende“**, an jedem Schnitt einzeln gemessen (Tabelle `TR` im Renderer):
  * raus: 3 Bilder (σ 1 → 2–4 → 4–9 bei 576 px), dazu leicht dunkler (×0,9 → ×0,6)
  * rein: 5–6 Bilder (σ 8–24 → 5–12 → 3–6 → 2–3 → 1–2), dazu wieder heller werdend
* **Messmethode:** Unschärfe über die bandbegrenzte Schärfe schätzen (Bild auf 144 px verkleinern, Energie Bild minus Blur σ 1,5), **ohne Ausrichtung**. Vergleich mit einem 6 Bilder entfernten Bild überschätzt σ wegen Zoom und Bewegung. Volle Laplace-Schärfe unterschätzt σ wegen Kompressions-Blöcken. Sehr starke Unschärfe (σ > 15) nach Augenmaß ergänzen.
* **Dunkle Takt-Blitze:** einzelne Bilder ×0,31 mit leichter Unschärfe (σ 3) auf jeder Achtelnote, in Szene B (31, 39, 47, 54) und G (147, 154, 162, 169), jeweils +235.
* **Schiebe-Übergang** (Bild 140): Die linke Hälfte zeigt das neue Bild (dunkel, waagerecht verwischt), die rechte Hälfte das alte Bild (unscharf). Danach 141–142 waagerechte Wischunschärfe (0,10 und 0,03 × Breite).
* **Kamera:** weiche Zoom-Kurven je Szene aus der Referenz (`ref_camera.json`), Richtung wechselt pro Szene.
* **Look** `rose_look.py`: tiefe Schwarztöne, rosa Lichter (a +8..+12), kühl-magenta Schatten, leicht weich.

# Referenz 3: „home.“-Edit (@dohwxn), vorbereitet in `projects/home-edit`

768×576 (4:3), 30 fps, Edit bis Bild 779.

* **Schnitte:** 13 harte Schnitte ohne Übergangseffekte bei 0, 52, 103, 155, 227, 286, 322, 352, 407, 462, 521, 556, 597, 670.
* **Ruckel-Look:** neues Bild nur auf dem globalen Raster floor(k × 3,54 + 1,75), also 8,47 Bilder/s. Schnitte liegen außerhalb des Rasters.
* **Lichtblitz** 546–549: Doppelbelichtung mit einem hellen, bläulichen Geist, 12 % nach oben versetzt.
* **Ende** ab 670: der letzte Clip als quadratisches Foto (70 % der Bildhöhe) mittig auf dunklem Grund mit weichem Schatten. Ab 780 schwarz.
* **Schriftzug** „home.“: hellila (232, 206, 238), mittig, Playfair Display Italic mit zusätzlicher Neigung. **Nur auf ausdrücklichen Wunsch einsetzen** (Regel 1).
* **Look** `home_look.py`: warm, weich, leicht verblasst.


## Referenz 4 mit Hyunjin (`projects/hyunjin-konzert`)

* Derselbe Renderer wie Felix v3, nur Szenen, sichere Bereiche und Material getauscht. Doppelte Bilder werden relativ gefiltert (`dedupe.unique_indices`).
* Szenen-Wahl nach Handlung im Vorbild:
  * A Blick in die Kamera (Bühne)
  * B verspielt mit Takt-Blitzen (Herz-Hände)
  * C singt (Konzert)
  * D/E ruhig und hell (Fotoshooting, Brille)
  * F altes Spiegel-Selfie
  * G Geste mit Takt-Blitzen („Psst“)
  * H kurz und süß (Kusshand)
  * I Konzert (Gesicht sichtbar, nicht nach oben geneigt)
  * J Kapuze
* **Bewegte Sticker** (z. B. Glitzer-Emoji am Kopf in H5a ab 1,55 s) lassen sich nicht sauber wegrechnen. Lieber einen Zeitraum ohne Sticker wählen. Gefunden über die Zahl gelber, gesättigter Pixel je Bild.
* **v3 (Feedback: „noch flüssiger, Clip 7 wackelig, Clip 8 raus“):**
  * Gleichmäßige Zeitlupe mit `slowmo.resample()`. Ursache war ein ungleichmäßiger Bildtakt der Quellen.
  * Wechsel-Unruhe je Szene im Mittel 0,26 → 0,13 (Vorbild 0,12). Clip 3 0,81 → 0,09, Clip 7 0,64 → 0,26.
  * Clip 7 jetzt ein ruhiger Bühnen-Moment statt der schnellen „Psst“-Geste.
  * Clip 8 jetzt das Vlog mit schwarzer Weste statt der Kusshand.
  * Clip 1 und 10 auf den jeweils ruhigsten Moment gelegt. Gesichtsführung weicher (σ 0,18 s).
  * Ruckel-Check: Vorbild 7, Edit 0 ungleichmäßige Stellen.

## Referenz 4, Version 2 (Feedback des Nutzers: „Zeitlupe, Felix mittig, Übergänge zu hart“)

* **Zeitlupe:** Felix-Szenen aus 60-fps-Quellen mit halber Geschwindigkeit, silver (41 fps) mit 0,7. Bildänderung innerhalb der Szenen: v1 8,9, v2 5,4, Vorbild 3,9.
* **Mittig:** YuNet-Gesichtserkennung (100 % Treffer), Spur geglättet (Gauß 0,12 s). Ausschnittgröße = Gesichtshöhe ÷ (Vorbild-Anteil × 0,78), so begrenzt, dass das Gesicht im sicheren Bereich immer exakt mittig sitzen kann.
* **Unschärfe am Schnitt** (σ bei 576 px): rein 14–20 → 9–13 → 6–7 → 4 → 2,5 → 1,5; raus 1,5 → 3,5 → 6. Am Bild abgeglichen (Vorbild-Bild neben schärferem Nachbarbild, das unterschiedlich stark weichgezeichnet wurde). Automatische Schätzungen lagen daneben: Ausrichtung überschätzt, Bandenergie und Spektrum unterschätzen (Logo-Einblendungen bleiben scharf).
* **Farbangleichung je Szene** an die Vorbild-Szene (Lab, Stärke L 0,45, a/b 0,6, Streuungsverhältnis begrenzt auf 0,75–1,35).
* **Härte-Maß:** mittlere größte Bildänderung am Schnitt (64×64-Bilder): Vorbild 54,7, v1 67,0, v2 53,0.
* **Schiebe-Übergang:** Die neue Hälfte stark abgedunkelt (×0,45) und gestreift, wie im Vorbild.

---

# Referenz 5: „Anzug“-Edit (Fashion-Event, schwarzer Anzug), umgesetzt in `projects/felix-anzug`

576×768 (3:4 Hochformat), 30 fps, 14 s, Song ca. 99 BPM (Achtel = 9 Bilder). Ausgabe bei uns 1080×1440.

* **Aufbau:**
  * Intro 0–103: EIN Clip, Zeitlupe, ruhige Kamera (Zoom ±0,5 %).
  * Hauptteil 104–251: 6 Szenen (Schnitte 104, 124, 140, 178, 196, 215).
  * **252–399 = exakt dieselben Bilder wie 104–251** (Pixel-Abweichung nur Kompression).
  * Ab 400 schwarz.
* **Seitlicher Wisch** (Intro raus, 101–106, und S6 → S1, 250–253), waagerechte Bewegungsunschärfe als Anteil der Breite, Bild läuft seitlich herum:
  * raus: 0,024 (Versatz +1,4 %) → 0,20 (+9,8 %) → 0,85 (+14 %)
  * rein: ≥1,4 (ganz verwischt) → 0,71 (Versatz −15 %) → 0,135 → 0,03
  * Das neue Bild wächst dabei von 0,76 auf 1,0 (Zoom hinein, abbremsend).
* **Weißblitz** (Bild 115): Schwarz-Weiß und stark aufgehellte Kurve `20 + 235·(1−e^(−4y))/(1−e^(−4))`. Dunkles bleibt mittelgrau, Helles wird weiß.
* **Unschärfe-Blitz** (123–127):
  * 123 altes Bild σ 60 (bei 576 px) ×1,13
  * dann das neue Bild σ 14 → 7 → 3 → 1, das von 1,25× herauszoomt
* **Geteiltes Bild** (140/141):
  * 140: oben (bis 49,5 %) das alte Bild weiter hineingezoomt mit Zoom-Unschärfe, unten das neue Bild in S/W, 1,7× mit Zoom-Unschärfe
  * 141: oben (bis 55 %) das neue Bild in S/W 1,35× hell, unten S/W senkrecht verwischt und dunkler
  * 142–145: Farbe mit abklingender Zoom-Unschärfe, Helligkeit 1,14 → 1,0
* **Farbe ↔ Schwarz-Weiß im Takt** innerhalb derselben Szene: S/W 153–163, Farbe 164, S/W 171–179; S6: S/W 226–236, Farbe 237, S/W 245–251.
  * An jedem Wechsel ein **Zoom-Stoß**: 2 Bilder davor zunehmend, 2–3 Bilder danach abklingend.
  * Zoom-Unschärfe um das Gesicht, log-Umfang etwa 0,2–0,3. Die angepassten Werte waren ~0,5, das war am Bild zu stark.
  * Danach zoomt es wieder heraus. Zurück in Farbe kommt ein Sprung hinein (S6: +42 % über 237–239).
  * S/W = Luma mit Kontrast ×1,05.
* **Negativ-Kästchen** (je 1 Bild): Rechteck mit umgekehrter Helligkeit (Graustufen-Negativ).
  * 165: x 0,170–0,339, y 0,293–0,670
  * 241: Augenbalken x 0,3125–0,672, y 0,255–0,339
* **Senkrechter Wisch** (176–183), senkrechte Unschärfe als Anteil der Höhe:
  * 176: 0,15
  * 177: 1,5 (ganz verwischt)
  * 178/179: neues Bild S/W 1,1/0,8, sehr hell (×1,45/×1,2)
  * 180: Farbe 0,35 ×1,13
  * 181: 0,22
  * 182: 0,10 + σ 2
* **Heller Wisch** (196/197):
  * 196: neues Bild schräg verwischt (Winkel 24°, Länge 1,6 × Breite) ×1,1 + 18 % weiß
  * 197: S/W, verwischt, 55 % weiß
  * 198: fast scharf
* **Weißer Schiebe-Balken** (214/215):
  * 214: linke Hälfte altes Bild, rechte Hälfte Balken
  * 215: linke Hälfte Balken, rechte Hälfte neues Bild σ 40
  * Balken = senkrechter Verlauf, oben 254, ab 37 % abfallend auf 156 unten
  * Danach langes Scharfwerden σ 24 → 19 → 15 → 12 → 8,5 → 8 → 5,5 → 3 → 1,5 (216–224)
* **Kamera:** Zoom je Bild aus `ref_camera.json`:
  * vor Schnitten und Farbwechseln beschleunigt hinein
  * danach abbremsend heraus
* **Mess-Werkzeug:** Bild-Anpassung (Skalierung, Versatz, Unschärfe-Art, Helligkeit) gegen ein scharfes Nachbarbild, `edit-toolkit/analyse/bild_anpassung.py`. Bei Zoom-Unschärfe überschätzt die Anpassung, deshalb am Bild nachregeln.
* **Felix-Umsetzung:**
  * Die Quellen sind enger gefilmt als das Vorbild (Gesicht 300–500 px bei 1180 px Höhe). Deshalb größter Ausschnitt (volle Höhe), Gesicht darf ±0,08 von der Vorbild-Höhe abweichen.
  * Zoom-Umfang höchstens 1,32, bezogen auf die scharfen Bilder.
  * Farben blass wie im Vorbild: Lab-Angleichung a/b 0,75, Streuung bis 0,5, Sättigung je Szene 0,72–0,85.

---

# Referenz 6: „Drachen“-Edit (Animationsfilm, 16:9), umgesetzt in `projects/felix-drachen`

1024×576, 30 fps, 33,6 s.

* **Länge:** Edit bis Bild 887 (29,6 s), danach TikTok-Abspann. Den lassen wir weg.
* **Ausgabe:** 1920×1080.
* **Ton:** Die Vorbild-Musik ist sehr leise (−25,5 LUFS) und läuft bis 29,5 s, danach kommt der laute TikTok-Ton. Wir nehmen die Musik bis 29,6 s, normalisieren auf −14 LUFS und blenden 0,6 s aus.
* **Aufbau:** 27 Szenen. Schnitte bei 0, 22, 45, 66, 118, 146, 172, 215, 247, 269, 322, 353, 375, 430, 481, 537, 565, 589, 649, 670, 692, 750, 775, 797, 821, 840, 868.
  * Szene 27 ist dieselbe Einstellung wie Szene 1 (Klammer). Bei uns ist das derselbe Felix-Clip (Konzert, blau).
* **Musik:** ruhig, kaum Schläge (`beats.py` findet nur schwache Einsätze). Die Schnitte folgen der Melodie, deshalb übernehmen wir die Schnittbilder 1:1.
* **Übergänge** (Bildnummern; Stärken per `calibrate.py` gemessen):
  * Zoom-Stoß + Aufhellen 18–21: Zoom 1,12 → 1,06, Helligkeit ×1,35 → ×1,15
  * waagerechter Wisch: 143–155, 169–171, 319–321, 586–594, 646–648, 667–669, 840–844
  * senkrechter Wisch: 115–117, 212–214, 322–324 (322 + Glitch-Streifen), 478–485, 818–820
  * Zoom-Unschärfe: 353–357, 427–434, 534–548, 562–564, 649–654
  * weiches Scharfwerden: 66–70, 118–122, 215–219, 244–251 (247 dunkler ×0,6), 325–326, 670–674, 689–696, 747–754, 772–779, 797–801, 821–826, 865–872 (867 mit 30 % Weißschleier)
  * **Ring-Bokeh**: 66–69, 269–273, 350–352, 431–433, 478–480, 649–651 (größere Ringe), 794–796, 837–839, 869–871.
    * Helle Detail-Spitzen werden zu einzelnen dünnen Ringen mit leichtem Rot/Blau-Saum. Radius ~12 px bei 1024, Linie ~2,5 px.
    * Die Ringe bilden Ketten entlang heller Kanten.
    * Umsetzung: Spitzen mit Mindestabstand 0,75·Radius, höchstens 30 + 110·Stärke Ringe.
    * Das Gesicht wird geschont, sonst wirken die Augen „doppelt“. Erster Versuch per Faltung mit Ring-Kern gab Doppel-Konturen statt Ringen.
  * **Strecken** 371–374: Das Bild wird ab x0 waagerecht 5–10× gestreckt, ab 373 um x0 gespiegelt, so entstehen V-Formen. Bei Felix x0 auf den Kopf legen, sonst wird nur grauer Hintergrund gestreckt.
  * **Wölbung** 375–379: Die Mitte wird nach unten gebogen (0,30 → 0,03 der Höhe) und senkrecht gestreckt (3 → 1).
  * **Sanduhr** 567–570: Breite je Zeile m(y) = m0 + m1·|2y−1|, von 0,20/1,2 bis 0,97/0,05. Außen schwarz, senkrecht verwischt.
* **Kamera:** Zoom und Drehung je Bild aus `ref_camera.json`.
  * gedämpft: Zoom ×0,55, Drehung ×0,3
  * je Szene Zoom höchstens 1,40, Drehung höchstens ±3°
  * Bewegungsunschärfe passend zur Geschwindigkeit
* **Unschärfe messen statt schätzen (`projects/felix-drachen/calibrate.py`):**
  * Für jedes Übergangsbild das Schärfe-Verhältnis wie im Vorbild einstellen: Detail-Energie relativ zu den ruhigen Bildern der Szene.
  * Gemessen ohne Ränder, TikTok-Zeichen und Schrift. Die scharfen Einblendungen täuschen sonst Schärfe vor: unmaskiert 0,60, maskiert 0,03.
  * **Lehre:** Unschärfe nach Augenmaß in kleinen Rastern war etwa 10× zu stark (v1: hb 0,10–0,45; gemessen meist 0,01–0,05).
  * Bei sehr weichen Vorbild-Bildern reicht eine Wisch-Unschärfe allein nicht, weil Kanten in Wischrichtung erhalten bleiben. Dann Wisch auf 0,12 begrenzen und den Rest per Gauß ausgleichen.
* **Farben:** sanfter CC-Filter plus Lab-Angleichung an die Vorbild-Szene, getrennt nach Mittelwert und Streuung:
  * Mittelwert (Helligkeit, Farbstich): L 0,90, a/b 0,95
  * Streuung (Kontrast, Sättigung): L 0,70, a/b 0,80, Verhältnis begrenzt auf 0,4–1,5
  * v1 hatte 0,65/0,82 für beides. Dadurch waren dunkle Szenen zu hell und helle zu dunkel, und der Kontrast war doppelt so hoch wie im Vorbild. Die Schnitte waren zu hart: größte Bildänderung 69,7 statt 55,1.
  * Das Vorbild ist weich, kontrastarm und blaustichig (L-Streuung 9–23).
* **Helligkeit Bild für Bild wie im Vorbild** (`match_lum`). Die Szenen-Angleichung allein reichte nicht: Im Vorbild wird z. B. Szene 7 zum Ende hin dunkler, die Kamera fliegt in Wolken, und der Schnitt in die dunkle Szene 8 ist dadurch weich.
  * Lab-Helligkeit je Vorbild-Bild messen (ohne TikTok-Zeichen), innerhalb der Szene leicht glätten (σ 1 Bild).
  * Eigenes Bild zu 80 % angleichen, höchstens ±30. Dunkler: Richtung Schwarz skalieren. Heller: Richtung Weiß, so bleiben Schwarz und Weiß sauber.
  * **Härte am Schnitt** (größte Bildänderung, 64×36): Vorbild 56,5; v2 ohne Bild-Angleichung 71,3.

---

# Referenz 7a: rotes Bühnen-Edit (Cowboyhut), mit Hyunjin umgesetzt in `projects/vorbild7` (EDIT=hyunjin)

576×576, 30 fps, Song ca. 136 BPM.

* **Länge:** Edit bis 567, danach schwarz bis 601 (die Musik läuft weiter), dann TikTok-Abspann (weggelassen).
* **Ausgabe:** 1080×1080.
* **Aufbau:**
  * Intro 0–143: EIN Clip. Einblendung aus Schwarz über ~30 Bilder, zwei Lichtblitze (49, 59).
  * Weißblitz 144.
  * Hauptteil 145–355 mit 13 Szenen. Schnitte: 145, 170, 184, 209, 221, 231, 237, 249, 275, 287, 315, 328, 336.
  * **356–567 = 144–355 noch einmal.**
* **Übergänge:**
  * Einzelbild-Weißblitze: 144, 230, 335 (hellgrau), 356
  * dunkle Unschärfe-Dips: 183–185, 209, 221, 249, 275, 328
  * waagerechter Wisch 169–171
  * Scharfwerden nach dem Blitz: 145–152
  * Lichtblitze in der Szene: 187, 192–193
  * Schwarz-Weiß-Szene 231–236
  * **rote Wellen-Verzerrung** 237–238: jede Zeile im Zickzack verschoben, Dreieckswelle, Amplitude 0,07–0,10 der Breite, Periode 0,07 der Höhe
* **Kamera:** durchgehender Zoom hinein (~1,1–1,4 % pro Bild), vor dem Schnitt schneller (bis +3,7 %).
* **Tempo:** normal, keine Zeitlupe. Bewegung im Vorbild 6–10, Intro mit Lichtgeflacker.
* **Gesichter:** halbnah, Gesicht bei y ≈ 0,30, Größe ≈ 0,15–0,24.
* **Hyunjin-Szenen** (v3):
  * Intro: Konzert-Fancam, ein Clip
  * 1: Bühne
  * 2: grüne Weste
  * 3: Brille
  * 4: Konzert mit Mikro
  * 5: Bühne ruhig
  * 6: Fotoshooting in S/W
  * 7: Konzert
  * 8: Kapuze mit Händen
  * 9: Vlog
  * 10: Bühne mit Handschuh
  * 11: Herz-Hände
  * 12: graue Kapuzenjacke
  * 13: Spiegel-Selfie
  * **Selfie-Nahaufnahmen** (z. B. Kappe H4a) passen nicht in halbnahe Szenen: Der Ausschnitt kann nicht weiter werden als die Quelle, dann sind die Augen abgeschnitten. Lieber Bühnen- oder Halbtotal-Aufnahmen nehmen.
  * Messwerte: Unschärfe-Verlauf 0,97, Helligkeit 0,98, Härte am Schnitt 80 (Vorbild 75).

## Vorbild 7 – Übergänge v2 (Feedback „noch nicht so flüssig wie im Beispiel“)

**Ursachen**, durch den direkten Vergleich jedes Schnitts gefunden (Vorbild oben, Edit unten, Bilder c−3 … c+4):

1. **Starke Unschärfe war zu schwach.** Die alte Messung (nur feinste Detail-Stufe) hielt das Kompressionsrauschen des Vorbilds für Schärfe.
2. **Kasten-Wischunschärfe** (hb/vb) erzeugt sichtbare Doppelbilder. Im Vorbild sind die Wische weich.
3. **Einzelbild-Abdunklungen und -Aufhellungen wurden weggeglättet**, weil die Helligkeitskurve geglättet wurde.
4. **Spezial-Übergänge fehlten:**
   * geteilte Einblendung (7b, 151–159)
   * Geisterbild-Echo (7a, 145–148 u. a.)
   * Lichtstreifen (7a, 183)
   * flüssige Wellen (7a, 250–252)
5. **Farbsprünge:** Das Vorbild ist durchgehend rot, unsere Bühnen-Clips waren lila.

**Lösung (`projects/vorbild7/trans.py` + `trans_frame` im Renderer):**

* **Jedes Übergangsbild einzeln vermessen** (Schnitt −3 … +5 und alle Effekt-Bilder):
  * Detail-Energie in 4 Frequenzbändern (DoG 0,7–11,2 px bei 288 px), getrennt waagerecht/senkrecht, relativ zur ruhigen Szene.
  * Das eigene Bild vorher auf den Ziel-Kontrast bringen.
  * Verhältnisse unter 3 % zählen nicht (Rauschboden), grobe Bänder zählen mehr.
  * Ergebnis: weiche Gauß-Unschärfe **σx/σy** (Gittersuche).
* **Helligkeit, Kontrast und Farbigkeit je Bild exakt** wie das Vorbild-Bild (Lab: Mittel L, Streuung L, mittlere Chroma, relativ zur Szene). Die Glättung der Helligkeitskurve überspringt Übergangsbilder.
* Bei sehr dunklen Ausblend-Bildern misst das Verfahren unsicher (Rest > 2) → Werte von Hand am Bild setzen (`TRANS_OVERRIDE`).
* **Geteilte Einblendung:** Das Bild wird in der Mitte auseinandergeschoben, der Spalt grau gefüllt. Höhe 0,345 → 0,194 → 0,139 → 0,102 → 0,073 → 0,054 → 0,036 → 0,012 → 0,005, Grau 152 → 30 (gemessen über flache Zeilen).
* **Echo:** um das Gesicht vergrößerte Kopie (1,1–1,28×), 10–45 % deckend.
* **Lichtstreifen:** dünne helle Linie mit zwei Lichtpunkten auf Augenhöhe.
* **Wellen:** senkrechte Verschiebung je Spalte, Sinus mit Oberwelle, Amplitude 1,5–3,5 % der Höhe.
* **Zickzack:** Ausschlag nur ~5 % der Breite. Mit 10 % war die Figur nicht mehr zu erkennen.
* **Hyunjin-Look:** Farbtöne zu 50 % Richtung Rot gezogen (nur farbige Pixel), wie das durchgehend rote Vorbild.

**Messwerte Felix:**

| | Vorbild | vorher | jetzt |
|---|---|---|---|
| Härte am Schnitt | 43,4 | 51,3 | 42,6 |
| Abweichung des Bildänderungs-Verlaufs | – | 10,9 | 8,2 |
| Schärfe-Verlauf (Korrelation mit Vorbild) | – | 0,84 | 0,93 |

**Messwerte Hyunjin (v5):**
* Abweichung des Bildänderungs-Verlaufs an den Schnitten: 6,8 → 4,5.
* Herz-Hände-Szene ruhiger (Bildänderung 27 → 11–16 je Bild).
* Verbleibende „ungleichmäßige Stellen“ liegen in Übergangs-Abdunklungen oder in ruhigen Vlog-Momenten (24-fps-Quelle), nicht in echten Rucklern.

# Referenz 7b: Michael-Jackson-Intro, mit Felix umgesetzt in `projects/vorbild7` (EDIT=felix)

576×576, 30 fps.

* **Länge:** Edit bis 479, Weiß → Schwarz bis 509, dann TikTok-Abspann.
* **Intro 0–150 (Michael Jackson, Schwarz-Weiß):** Wunsch des Nutzers: unverändert lassen. Es wird aus dem Vorbild übernommen.
  * TikTok-Logo und Name oben links (0–125 × 0–102 px) weggerechnet (`cv2.inpaint`).
  * Ebenso die rot/türkis blinkenden Punkte in der Bildmitte (Erkennung: Farbe im S/W-Bild).
  * Danach auf 1080 hochskaliert (Lanczos + leicht nachgeschärft).
* **Farbteil:** 6 Szenen, Schnitte bei 151, 173, 191, 234, 252, 271. **316–479 = 151–314 noch einmal.**
* **Übergänge:**
  * dunkle Wisch-Übergänge (waagerecht): 171–176, 191–195, 232–238, 250–253, 270–274
  * Einstieg aus dem Intro 151–157: grau, entsättigt, verwischt, dann scharf werdend
* **Zoom-Pulse auf den Schlägen** (204, 216, 225, 282, 293, 304):
  * Die Kamera zoomt im Wechsel heraus und hinein, mit bis zu 10 % pro Bild am Schlag.
  * Dazu ein Lichtblitz (+25 Helligkeit) und kurze Wisch-Unschärfe.
  * Ohne Zeitsprung im Clip.
  * Umsetzung: Kamerakurve des Vorbilds mit Dämpfung 0,9.
* **Ende:** 480 weiß, blendet bis 507 ins Schwarze (Grauwerte wie im Vorbild).
* **Tempo:** normal (Bewegung im Vorbild 6,7–8,6).
* **Felix-Szenen:**
  * C1: lacht, rote Haare
  * C2: Anzug, Hand am Mund (wie MJ mit Handschuh)
  * C3: Ziegelwand, lacht
  * C4: Bühne, Drehung
  * C5: Fotoshooting
  * C6: Bühne, Arm hoch
  * Messwerte: Unschärfe 0,91, Helligkeit 0,94, Härte 53 (Vorbild 46), Ruckeln 9 (Vorbild 10). Das Intro weicht im Mittel 2,4 Graustufen ab (nur die entfernten Zeichen).

---

# Referenz 8: „Spam my phone if … is your bias“ (Trend-Video), mit Hyunjin in `projects/vorbild7` (EDIT=spam)

576×576, 30 fps.

* **Länge:** Edit bis Bild 537 (17,93 s), danach TikTok-Abspann. Die Musik klingt bei 17,76 s aus, der Abspann-Ton beginnt bei 17,94 s.
* **Aufbau:** 11 Szenen, **harte Schnitte** bei 55, 82, 104, 155, 219, 271, 320, 366, 429, 457.
* **Keine eigenen Effekte:** keine Zooms, keine Unschärfe, normales Tempo. Die Zoom-Werte in einzelnen Szenen (Selfies) kommen aus den Original-Clips.
* **Text** „Spam my phone if Bangchan is your bias“ (weiß, schwarze Kontur, Mitte unten) auf Wunsch weggelassen. Falls später gewünscht: „Spam my phone if Hyunjin is your bias“ im TikTok-Stil (Regel 1).
* **Umsetzung:**
  * Gesichtsgrößen je Szene wie im Vorbild, Nahaufnahmen etwas weiter (Qualität).
  * Natürliche Farben (`PLAIN`): nur sanfter CC-Filter, keine Angleichung an die Farben einer anderen Person.
* **Szenen:**
  * 1: grüne Weste
  * 2: Spiegel-Selfie
  * 3: grüne Weste mit Kamera
  * 4: Selfie mit Kappe
  * 5: Vlog
  * 6: Bühne mit Handschuh
  * 7: Herz-Hände
  * 8: Fotoshooting
  * 9: Bühne ruhig
  * 10: Brille
  * 11: Kapuze mit Händen
* **Achtung, Szenen-Grenzen der Quellen:**
  * Wenn eine Szene über eine Schnittstelle im Original-Clip hinausläuft, entsteht ein Doppelbild (Zwischenbild-Berechnung über den Schnitt).
  * Auch Überblendungen im Original selbst gibt es: H3b ab 8,37 s.
  * Deshalb Start + Länge × Tempo immer innerhalb der Szene halten, notfalls Tempo 0,92–0,98.

## Referenz 8 mit Felix (`EDIT=spamfelix`)

* Gleicher Ton, gleiche Schnitte und gleiche Gesichtslagen wie die Hyunjin-Version. Nur die Szenen sind Felix-Szenen aus `felix-sorinyx/scenes.py`, nach Art der Vorbild-Szene gewählt:
  1. Ziegelwand, lächelt
  2. isst am Tisch
  3. Kamera im Bild
  4. Bärenmütze
  5. Selfie nah
  6. sitzt, Blick zur Seite
  7. lacht auf der Bühne
  8. Lederjacke nah
  9. Kaffee mit Strohhalm
  10. Kussmund, rosa Haare
  11. pinke Fell-Jacke nah
* **Schnitte und Einblendungen in den Quellen:** Der Kaffee-Clip (clip9) hat bei 7,30 s einen Schnitt, deshalb ab 7,40 s. Im Mango-Clip (clip9) steht ab 2,75 s ein kleiner Untertitel „(냠)“ neben dem Kopf, deshalb 1,80–2,70 s. Der Anzug-Clip hat zwischen 1,5 und 3,6 s die Hand vor dem Gesicht, deshalb nicht genommen.
* **Gesicht weit oben in der Quelle** (Bärenmütze, Fell-Jacke): Wird es auf 42 % Höhe gesetzt, wird der Ausschnitt sehr klein (×1,9). Gesicht stattdessen auf 27–32 % Höhe setzen, dann ×1,2–1,5.

## Referenz 7b mit Felix im Intro (Wunsch: „Anfang gleich lassen, aber mit Felix“)

* **Intro 0–150 nachgebaut:** EIN Felix-Clip (Anzug mit Brille, `suit` ab 0,95 s) in Schwarz-Weiß.
* **Läuft und friert ein wie im Vorbild:**
  * Bewegung in 1–19, 39–54, 73–90, 109–118, 130–140
  * am Ende langsam anlaufend 145–150
  * dazwischen Standbild
* **Lade-Punkte** (rot 254,44,85 / türkis 37,244,238, Radius 0,014 × Breite, Mitte, tauschen alle 18 Bilder die Seite) während der Standbilder.
* **Schwarzer Balken oben:** 144–150 wächst von 0,2 % auf 12,5 % der Höhe.
* **S/W-Tonkurve:** Gesicht → L 48, Lichter → 64–68 (grau wie die Wand im Vorbild), Schatten fast schwarz.
  * Lehre: Histogramm-Angleichung an das Vorbild machte große helle Flächen flach grau (Straße hinter Felix).
* **Szene C2** jetzt Bärenmütze, weil der Anzug schon im Intro ist.

# Referenz 9: „Beggin'“-Lyric-Edit (ausgestanzter Text, Flackern), mit allen 8 Mitgliedern in `projects/beggin`

1024×576, 30 fps. Wunsch des Nutzers: **Text und Effekte bleiben, nur der Hintergrund wird getauscht** (Mitglieder in kurzen Abständen).

* **Länge:** Inhalt bis Bild 665 (22,2 s). Der Song endet bei 22,20 s, ab 22,22 s kommt der TikTok-Abspann-Ton.
* **Effekt „Verwaschen“:**
  * Das ganze Bild wechselt im Takt zwischen „normal“ und „verwaschen“.
  * Verwaschen heißt W(x) = A·x + B mit A ≈ (0,50; 0,53; 0,51) und B ≈ (118; 114; 116) je Kanal RGB, also 50 % fast-Weiß.
  * Die Wörter zeigen immer den **umgekehrten** Zustand („ausgestanzt“).
* **62 Wechsel** (10, 13, 19, … 650), im Achtel- oder Viertel-Takt (Song ≈ 129 BPM).
  * Lange Strecken: 217–253 normal (Titel „beggin'“) und 436–481 verwaschen („BABY“).
* **Text-Animation:**
  * Wörter blinken 1–2 Bilder.
  * Wörter werden getippt (BA → BABY, DAR → DARLING).
  * „hand“ und „girl“ stehen senkrecht.
  * Die Textebene gleitet langsam: ~0,1–0,2 px pro Bild bei 1024 Breite, oben und unten verschieden, dazu ein leichter Zoom.
* **Abblende:** 653–663 Helligkeit 0,93 → 0,26, danach fast schwarz.
* **Text-Masken** (`text_mask.py`, komplett: `make_masks.sh`, ~8 min):
  * Je Bildpaar gibt es drei Beziehungen: gleich, wird normal, wird verwaschen.
  * Der Zustand jedes Punktes wird vorwärts und rückwärts verfolgt. Text = Zustand ≠ Zustand des ganzen Bildes.
  * **Vorher die Bilder in „ruhende Text-Koordinaten“ umrechnen** (Bewegung aus `text_drift.py`, gespeichert in `text_drift.npz`).
    * Sonst friert die Maske zwischen zwei Wechseln ein und springt dann.
    * Buchstaben werden dabei auf einer Seite bis 7 px dünner, und das „i“ in „beggin'“ fehlte ganz.
  * Danach in dieser Reihenfolge:
    * aufräumen: Rand, TikTok-Logos, dieselbe Form muss in ±3 Bildern wiederkehren, kleine Teile nur in Wortgruppen
    * vervollständigen: Mehrheit aus ±12 Bildern
    * glätten: Schließen 3, Median 5
    * zurück in Bildkoordinaten (weiche Kanten)
  * Median 3 (statt 5) und Glättung der Beziehungen σ 0,5, sonst verschwinden dünne Striche kleiner Wörter.
  * Grenze: Kleine Wörter („of girl fact“, kleines „beggin'“) bleiben etwas rau. Dort ist der Hintergrund des Vorbilds fast weiß oder sehr unruhig.
* **Hintergrund** (`render.py`):
  * 26 Szenen der 8 Mitglieder.
  * Schnitt nur auf einem Flacker-Wechsel, alle 0,4–1,5 s. Das Bild springt dort ohnehin.
  * Zeitlupe 0,5× (`slowmo.resample`).
  * **Gesicht mittig:**
    * Der Ausschnitt ist so schmal, dass das Gesicht in jedem Bild der Szene mittig stehen kann.
    * Höchstens 2,1× vergrößern. Die Hochformat-Quellen von Bang Chan sind nur 1180 px breit.
  * Leichter Zoom 1,00 → 1,04 je Szene.
  * Farbe: CC-Filter, dann teilweise Lab-Angleichung an die Nahaufnahme des Vorbilds. Verwaschene Bilder werden dafür zurückgerechnet. Stärke: L 45 %, a/b 35 %.
  * Danach Verwaschen und Ausstanzen mit den Vorbild-Masken, Abblende, Ton bis 22,19 s.
* **Achtung, Schnitte und Blitze in den Quellen:** Die Vlogs haben Jump-Cuts, die Fotoshootings Kamerablitze. Das gab Doppelbilder und Flackern:
  * Changbin 3a: Schnitt bei 0,55 s
  * Han 7b: Schnitt bei 10,53 s
  * Changbin 3c: Blitze bei 6,35 / 6,75 / 7,29 s
  * Hyunjin Wappen: schnelle Bewegung ab 11,02 s
  * `render.py` warnt jetzt automatisch („ACHTUNG … Schnitt/Blitz in der Quelle“), wenn die Bildänderung in einer Szene über 15 liegt. Normale Bewegung liegt bei 1–9.
* **Ausschnitte (sicherer Bereich, volle Koordinaten 2556×1180):**
  * Han (RACHA-Logo oben rechts, Untertitel): x < 2010, y < 980
  * Felix Fell-Jacke (Untertitel, 2 Zeilen): y < 925
  * Seungmin weißes Studio (Text oben links): y ≥ 130
  * Lee Know und I.N (TALKER-Logo): x < 2060
  * Hyunjin Wappen-Fotoshooting (heller Rahmen, „Paper Tale“-Zeichen oben links bis x 460): x ≥ 470, y ≥ 90

## Referenz 9, Version 2: Schrift neu gesetzt (Feedback: „die Schrift ist schlecht, mach sie 1:1 neu“)

* **Lehre:** Aus dem Vorbild herausgerechnete Schrift wirkt ausgefranst (raue Kanten, Löcher, kleine Wörter unvollständig). Der Nutzer will die Schrift **neu gesetzt**, gestochen scharf und 1:1 an derselben Stelle.
* **Schriftart:** schmale Helvetica.
  * Am besten passt `Nimbus Sans Narrow` (Paket fonts-urw-base35) oder `TeX Gyre Heros Cn` (fonts-texgyre).
  * Überdeckung mit dem Vorbild ≈ 0,90 bei Streckung 1,00–1,03 und Laufweite 0.
  * Normale Helvetica/Arial passt nur gestaucht (sx ≈ 0,82) und schlechter.
* **Ablauf (`fit_words.py`, Ergebnis `words_fit.json`):**
  1. Alle Wörter mit Zeitbereich von Hand aus den Masken ablesen (`words.py`, 47 Wörter).
  2. Jedes Wort in ~60 Größen per Kreuzkorrelation suchen, nach Überdeckung im Umfeld bewerten, fein anpassen (Größe, Streckung, Lage).
     * Reihenfolge: immer das Wort zuerst, das am eindeutigsten passt. Gleichzeitig sichtbare Wörter danach aus dem Suchbild entfernen.
     * Sonst setzen sich kurze Wörter („of“, „i“) oder kleine lange Wörter („HEART“) auf ein großes Wort.
  3. Je Bild den sichtbaren Teil jedes Wortes entlang der Schreibrichtung messen.
* **Animationen im Vorbild:**
  * **Wisch beim Erscheinen:** Im ersten Bild ist nur der hintere Teil zu sehen, mit gerader Kante mitten durch einen Buchstaben („ees“ → „knees“, „OU“ → „YOU“, „ut“ → „put“, „JT“ → „OUT“). Danach 1–2 Bilder nichts, dann das ganze Wort.
  * **Eintippen:** BE → BEGGIN, be → beggin', BA → BABY, DAR → DARLING.
  * **Blinken:** einzelne Wörter oder alles für 1–2 Bilder weg.
* **Zeichnen (`text_layer.py`):**
  * Jedes Wort einmal in Ausgabegröße rendern (PIL, Kantenglättung) und auf den sichtbaren Teil zuschneiden (weiche Kante 0,6 px).
  * Mit der gemessenen Bewegung der Textebene (`text_drift.npz`) verschieben.
  * Für `render.py` reichen `words_fit.json`, `text_drift.npz` und `ref_state.json` (Flacker-Zustand und Abblende je Bild). Die großen Masken braucht man nur zum Neu-Anpassen.

# Vorlage 10: „my moon“ (TikTok mit schwarz-weißer Lilie), mit Hyunjin und Felix in `projects/mymoon`

* **Vorlage:** Bildschirmaufnahme der TikTok-App (Hochformat 1180×2556). Das Video liegt bei x 0–1180, y 737–1570, Seitenverhältnis 1,417.
* **Ausgabe:** 1440×1016, 30 fps, 616 Bilder (20,5 s). Ton aus der Aufnahme, auf −14 LUFS, am Ende 0,7 s ausgeblendet.
* **Licht** (`light.json`, Bild für Bild gemessen):
  * 0–5 dunkelgrau
  * 6–18 schwarz, Lilie blendet ein (Helligkeit 0,2 → 0,5)
  * 19–34 Grau-Rampe 128 → 225
  * 35–49 schwarz
  * 51–64 weiß
  * 65–73 schwarz
  * 74–123 weiß
  * ab 124 schwarz
  * Die Wechsel liegen auf den Schlägen (Bild 20, 36, 51, 66, 81). Nach 4,3 s bleibt die Vorlage stehen, die Musik läuft weiter.
  * Ausblenden 575–615.
* **Text links** (`text_fit.json`): Helvetica (TeX Gyre Heros), leicht schmal (Streckung 0,84–0,96).
  * 9–73 graue Punkte „…“: Helligkeit 26 → 53, der rechte Punkt kommt zuerst.
  * 74–78 kleine schwarze Punkte
  * 79–92 „my“
  * 93–108 „my / moon“
  * 109–121 „my / moon, / my“ (kleiner)
  * ab 127 weiße Punkte
  * In der Vorlage liegt Staub auf den Buchstaben (weiße Flecken, dunkle Punkte daneben). Nachgebildet, leicht.
* **Umsetzung Wunsch „Blume weg, Hyunjin und Felix“:**
  * Die Personen stehen in kontrastreichem Schwarz-Weiß rechts, wo die Lilie war (Gesicht bei 70 % Breite, 40 % Höhe, 30 % Bildhöhe).
  * Sie stehen in einem weichen Lichtkegel um Kopf und Schultern, der links in den Hintergrund übergeht (schwarz oder bei Blitzen weiß).
  * Freistellen per Personen-Erkennung ging nicht: Ein Zusatzpaket zu installieren war nicht erlaubt.
* **Belichtung je Szene:** Gesichtshelligkeit per Gamma auf ~150 bringen, nicht per Verstärkung. Verstärkung brannte Felix' blonde Haare aus.
* **Szenen:** 8 Stück, abwechselnd Felix/Hyunjin, Intro = ein Clip, Zeitlupe 0,5×, Schnitte auf den Schlägen (130, 209, 277, 344, 397, 471, 516).
  * Weiß-Blitze auf den drei stärksten Schlägen (397, 471, 516, je 14 Bilder) wie die Weiß-Teile der Vorlage.

# Vorlage 11: GTA-VI-Edit (gezeichnete Figuren, VI-Logo, Kacheln), mit Hyunjin in `projects/gta-hyunjin`

* **Vorlage:** TikTok-Export 1024×576, 30 fps, 15,3 s. Ab Bild 339 TikTok-Abspann, der wird nicht übernommen. Das Edit hat 339 Bilder (11,3 s), Ton aus der Vorlage, am Ende 0,35 s ausgeblendet.
* **Ausgabe:** 1920×1080 (×1,875). Alle Messwerte sind in Vorbild-Pixeln (1024×576) und Bildnummern (fps=30, start_time=0).
* **Hintergrund-Lila:** BGR (47,6 / 12,3 / 33,7), zu den Ecken leicht dunkler.
* **Ablauf:**
  * **0–12:** Einblenden aus Lila. Deckkraft je Bild: 0 / 0,017 / 0,027 / 0,048 / 0,096 / 0,16 / 0,26 / 0,35 / 0,47 / 0,62 / 0,79 / 0,96 / 1.
  * **12–192, Teil 1–2:** schräger Himmelsstreifen zwischen zwei lila Bändern, darauf gezeichnete Figuren als Ebenen, jede mit eigener Bewegung.
    * Oberkante des oberen Bandes y = b + m·x. Sie dreht sich von m = 0, b = 27 (Bild 0) zu m = −0,142, b = 219 (ab 111) und rutscht dann bis b = 269 (186).
    * Der Streifen ist 552 px hoch (bei Zoom 1) und zoomt aus: Zoom 1,0 (12) → 0,84 (54) → 0,76 (90) → 0,62 (129) → 0,54 (144) → 0,48 (186).
    * Der Himmel schwenkt hin und her (±60–80 px, gemessen mit optischem Fluss).
  * **Figuren** (Gesichtsmitte und -höhe aus YuNet, `analyse/messwerte/faces_dense.json`):
    * A groß: Gesicht 176/113/235 (Bild 12) → 393/100/210 (36) → 315/152/192 (72) → 528/191/169 (120) → 339/210/140 (150) → 552/225/119 (ab 183).
    * B kommt ab ~50 von rechts, bremst bis 858/105 (75), dann leicht nach rechts. Ab ~125 nach rechts hinaus (wird von D überdeckt).
    * C kommt ab ~85 von links mit ~21 px pro Bild, steht 381/126/195 bei 120, dann 200/143/169 (150), dann 477/176/145 (ab 186).
    * Nahaufnahme D kommt 126–150 von rechts (1150 → 706), dann nach rechts bis 886/210/~294 (ab 186).
    * Nahaufnahme E kommt 158–184 von links (−110 → 240), Gesicht 240/389/242.
    * Reihenfolge von hinten nach vorne: B, A, C, D, E.
  * **192–232, VI-Fenster:** Alles außerhalb einer VI-förmigen Maske wird lila. Maßstab ln s = 0,894 − 0,0377·(t − 202), also s ≈ 3,6 (192) → 1,8 (210) → 1,07 (224), danach weich auf 1,01 (232). Mitte etwa (481, 308), am Ende (501, 297).
  * **196–233, Logo wächst:** Logo-Maßstab 0,067 (196) → 0,10 (200) → 0,28 (210) → 0,54 (220) → 0,82 (228) → 1,0 (233). Mitte (523, 297) → (501, 297). Ab 233 ist nur noch das Logo zu sehen.
  * **235–246, Logo ausblenden:** Deckkraft 1 / 0,9 / 0,81 / 0,71 / 0,62 / 0,52 / 0,41 / 0,33 / 0,25 / 0,17 / 0,09 / 0,04 / 0.
  * **250–318, Teil 3, Himmels-Keil:** Fläche unter der Geraden y = 0,384·x + b. Werte für b:
    * 575 (250), 513 (258), 390 (270), 214 (282), 107 (290)
    * 17 (300), −27 (310), −35,8 (ab 316)
    * Die Bewegung ist weich (ease in/out).
    * A gleitet davor von links herein: Gesichtsmitte x −45 (272) → 30 (276) → 183 (288) → 318 (300) → 400 (312), y 186, Höhe 218.
  * **299–334, drei Kacheln:** links x 0–337, Mitte 337–685, rechts 685–1024. Sie sind etwa 19 px höher als das Bild, damit am Ende kein Rand bleibt.
    * Gemeinsame Bewegungskurve über 19 Bilder (gemessen an der B-Kachel): 0 / 0,032 / 0,069 / 0,118 / 0,178 / 0,254 / 0,341 / 0,435 / 0,533 / 0,630 / 0,715 / 0,796 / 0,856 / 0,905 / 0,944 / 0,974 / 0,989 / 0,997 / 0,999 / 1.
    * Links: von unten ab Bild 299. Oberkante 576 → −18,5, Gesicht 97 px unter der Oberkante, Höhe 127.
    * Mitte: von oben ab Bild 308,5. Unterkante 0 → 595, Gesicht 503 px über der Unterkante, Höhe 116.
    * Rechts: von unten ab Bild 316,1. Gesicht 225 px unter der Oberkante, Höhe 192.
  * **330–338, Ausblenden nach Lila:** Deckkraft 0,92 / 0,71 / 0,48 / 0,32 / 0,18 / 0,11 / 0,03 / 0,01 / 0.
* **Umsetzung mit 5 Fotos des Nutzers:**
  * Freistellen per GrabCut mit nachgezeichneten Umrissen (Haare sauber).
  * Doppelte Auflösung, dann GTA-Ladebild-Stil (`prep.py`):
    * Bilateral-Filter und 20 Farben aus der Figur (62 % flach + 38 % weich)
    * Tusche-Linien
    * Lichter warm, Schatten nur leicht lila
    * Sättigung ×1,25, Gamma 0,82
    * dunkle Kontur (BGR 34/10/22)
  * **Wichtig:** Ohne Sättigung/Gamma wirkten die Figuren grau und kalt gegen das warme Vorbild.
  * Am Fotorand abgeschnittene Körper werden weitergeführt:
    * Silhouette an der Seite wie eine Schulter (bis 0,22 Gesichtshöhen), nach unten gerade
    * Farbe per Inpainting, weit weg vom Rand stark weichgezeichnet und abgedunkelt
    * In Kacheln muss das Foto trotzdem bis unter die Kachel reichen (`MIN_H`).
  * Fotos je Rolle: A→A, B→B, C→C, D→D, Nahaufnahme E→B (rote Brille), Teil 3→A, Kacheln: links E, Mitte C, rechts D.
    * Das Foto mit zurückgelegtem Kopf (E) taugt nicht als große Nahaufnahme: Man sieht die Nasenlöcher.
  * Gesichtslage und -größe je Rolle mit `calibrate.py` angleichen: Gesichter im fertigen Bild suchen wie beim Vorbild, zwei Durchgänge, `role_corr.json`. Die YuNet-Kästen sind je Foto verschieden groß (bis 20 %).
  * Hintergründe gemalt:
    * Verlauf aus Vorbild-Farbproben
    * weiche Wolkenstreifen
    * Kokospalmen als Silhouette: gebogener Stamm, ~12 Wedel aus spitzen, hängenden Fiederblättchen, 4-fach Unterabtastung
    * Möwen
  * Logo aus Bild 233/234 freigestellt und ×1,875 vergrößert (`logo.py`). Der VI-Umriss dient als Vieleck für das Fenster.

## Vorlage 11, Version 2 (Feedback: „unsauber ausgeschnitten, wackelt viel zu doll“)

* **Wackeln:** Die Gesichtsmessung im Vorbild schwankt von Bild zu Bild (Periode 5–7 Bilder, ±2 px).
  * Mit Gauß σ = 1,2 blieb das als Schwimmen und „Atmen“ (Größe) im Edit.
  * Die Animation im Vorbild ist von Hand gesetzt und vollkommen glatt.
  * **Lösung:** Jede Spur als Ausgleichs-Spline anlegen (kubisch, Knoten alle 9 Bilder für x/y, alle 24 für die Größe; `build_data.py: spline_fit`).
  * Prüfen: Die Geschwindigkeit je Bild muss zwischen den Wendepunkten gleichmäßig steigen oder fallen.
* **Freistellen per KI:** RobustVideoMatting ResNet50 (ONNX, onnxruntime ist installiert; Modell aus den GitHub-Releases), `matte.py`.
  * Standbild 6× durchschicken, damit sich der innere Zustand einschwingt.
  * Haare einzeln, auch vor dunklem Hintergrund.
  * Kombiniert mit den alten Umriss-Vielecken: als Grenze, und um innere Lücken zu füllen (heller Mantel war halb durchsichtig).
  * Feste Zusatzflächen, wo die KI Kleidung für Hintergrund hält (roter Mantel vor rotem Stuhl).
* **Ränder:**
  * Kantenfarbe aus der KI-Vordergrundschätzung, dann Innenfarbe in den Saum ziehen.
  * Roten Schimmer vom Hintergrund im Haarsaum herausnehmen (Rot ≤ 1,15·max(Blau, Grün) + 10).
  * Rand straffen: Smoothstep 0,28–0,72, sonst wirken die Haarspitzen vor dem Himmel wie Dunst.
  * Dünne dunkle Kontur hinter der Figur.
* **Malstil ohne Flecken:**
  * Kantenerhaltende Glättung (`edgePreservingFilter`, σs = 22·s, σr = 0,16) plus 55 % Feindetail.
  * Dünne XDoG-Linien, warme Lichter, Sättigung ×1,18, Gamma 0,88.
  * Die 20-Farben-Stufen (k-means) erzeugten fleckige Haut und Kleidung. Nicht mehr verwenden.
* **Keine verschmierten Körperverlängerungen:**
  * Die Fotos sind den Rollen so zugeteilt, dass der untere Fotorand außerhalb liegt: A groß, Foto E als B, C, D, Foto B als Nahaufnahme E, Teil 3 A, Kacheln E/C/D.
  * In den Kacheln Mindestgröße (`MIN_H`).
  * Seitlich abgeschnittene Kleidung oder Arme werden gespiegelt weitergeführt: Stoff bleibt scharf, glatte Kante, leicht abgedunkelt. Das betrifft A rechts, D links, E links.
* **Abgleich der Gesichter:** YuNet liefert bei großen Nahaufnahmen zwei verschiedene Kästen (Stirn oder Kinn).
  * Deshalb pro Durchgang höchstens ±8 % Größe und ±0,05 Gesichtshöhen Versatz.
  * Die große Nahaufnahme D wird nicht nachgeführt (Werte aus dem Sichtvergleich).

## Vorlage 11, Version 3 (neue Fotos vom Nutzer)

* **Feedback zu v2:** Der gespiegelte Arm wirkte doppelt. Fotos mit nach hinten gekipptem Kopf oder rotem Licht im Gesicht wirkten unnatürlich. → Ich habe um bessere Fotos gebeten (siehe unten).
* **Bitte an den Nutzer, die funktioniert hat:**
  * Oberkörper bis zur Hüfte, Arme ganz im Bild
  * ruhiger Hintergrund, normales Licht
  * Gesicht gerade, große Originalbilder
  * 5–8 Stück
* **Wasserzeichen** (JYP, „dazzling days“, „Elaine“, „vivacious“, Unterschrift) mit `clean_photos.py` entfernen:
  * Suchkasten je Foto, Schrift über Helligkeit bzw. Abweichung vom Median erkennen, dann Inpainting.
  * Auf Rippstoff: grobe Schattierung per Inpainting, feine Stoffstruktur 66 px von oben kopiert. Reines Inpainting gab einen verschmierten Fleck, reines Stempeln Geisterbilder.
* **Rollen:** P1 Sport-Top (A, Teil 3), P5 Sonnenbrille (B, linke Kachel), P4 „IT TAPE“, ganzer Oberkörper (C, mittlere Kachel), P3 blond (Nahaufnahme D), P2 Weste gespiegelt (Nahaufnahme E) und ungespiegelt (rechte Kachel).
  * Spiegeln nur ganzer Fotos, nie Körperteile.
  * Der untere Fotorand liegt immer unter dem Bild: Die Größe wird bei Bedarf angehoben (`render.py: track`).
* **Schwarzer Hintergrund hinter schwarzen Haaren/Shirt (P1):**
  * Lücken zwischen Arm und Körper schließen (`FILL_HOLES`). Sonst entsteht vor dem hellen Himmel eine wellige Öffnung.
  * Haarrand weich lassen (`SOFT_EDGE`, Matte^0,85, ohne Straffung). Hart gestrafft sah es aus wie ein Helm.
  * Keine Kontur, wo der Rand weich ist.
* **Ablauf mit dem Nutzer:** Erst ein Vorschaubild schicken (Ausschnitte plus 4 Stellen aus dem Video), dann rendern.
  * Der Nutzer zoomt in die Vorschau und zeigt einzelne Stellen.

## Vorlage 11, Version 4 (Feedback: „flüssiger und mehr gezeichnet wie GTA“, dann „der Anfang hängt“)

* **Gezeichneter Stil** (`figures.py: gta_paint`):
  * Hautton per Lab-Verschiebung auf den des Vorbilds (L 174, a 154, b 158,5; nur Hautpixel, weich gewichtet, L zu 50 %).
  * Bilateral 2× plus `edgePreservingFilter` (σs = 32·s).
  * Weiche Tonstufen: 5 Stufen, Sigmoid-Kanten, 55 % beigemischt.
  * Klarheit +35 %, Sättigung ×1,15, XDoG-Linien (75 %).
  * Leichte schräge Pinselstruktur (2 %), S-Kurve 30 %.
  * `STYLE=foto` gibt den alten Stil.
* **60 Bilder/s:** `render.py` liest jede Tabelle über `at(table, t)` (linear zwischen den Bildern). Die Zwischenbilder sind echt berechnet, weil alles Kurven sind. Ausgabe mit `-r 60`.
* **„Der Anfang hängt“:**
  * Im Vorbild fährt die Kamera am Anfang zurück: A wird zwischen Bild 18 und 36 etwa 12 % kleiner, während sie zur Seite gleitet.
  * Die Bedingung „unterer Fotorand unter dem Bild“ hielt mit `max()` die Größe fest. A glitt nur und blieb dann stehen.
  * **Lösung:**
    * Größenspur für A mit Knoten alle 14 Bilder
    * A 8 px tiefer, Faktor 1,03
    * weiches Maximum statt `max()`, und die Bedingung nur bis Bild ~140, solange A unten sichtbar ist
  * **Prüfen:** Zoom aus dem optischen Fluss im Bereich von A, Vorbild gegen Edit, Bild für Bild.

## Vorlage 12: TikTok „Dior PFW“ (Bildschirmaufnahme) mit Hyunjin in `projects/hyunjin-dior`

* **Vorlage:** iPhone-Aufnahme 1180×2556, 60 fps, 8,47 s. Ton wird übernommen.
* **Aufbau:**
  * Eine durchgehende Szene bis 8,22 s (Person läuft, Mantel, Blitze).
  * Letzte 0,25 s: andere Nahaufnahme (Clip B), unscharf.
* **Blitze (gemessen je Bild):**
  * gelb um 5,0–5,3 s (Rot-Blau bis +17)
  * dunkler Einbruch um 5,9 s (bis −9)
  * Unschärfe-Blitz 7,8–8,1 s (Schärfe fällt auf 0,4), danach oranger Blitz mit Weiß
  * Die Blitze liegen auf Schlägen (Tempo ca. 164 BPM, Schläge bei 4,95 / 5,65 / 6,04 / 7,85 s).
* **Umsetzung:** Farbe und Schärfe je Bild aus der Vorlage übertragen. Die Schärfe wird in der Messgröße der Vorlage gemessen (Kantenstärke im Maßstab 270×480), so trifft sie das Original bis auf etwa 1 %.
* **Ergebnis:** Farbverlauf stimmt zu 0,91 (Korrelation), Schärfe mittlerer Fehler 0,007.
* **Wasserzeichen:**
  * Das TikTok-Logo springt in der Vorlage von links unten (bis etwa 4,8 s) nach rechts unten.
  * Dazu das MTV-Logo oben rechts sowie bei Clip B der @-Name und eine Schrift in der Bildmitte.
  * Diese Stellen sind fest in `render.py` gesetzt. Eine Mustersuche hat sie unzuverlässig gefunden.
  * Gefüllt wird mit den Farben am Rand der Stelle, nicht mit leerer Fläche.
* **Kamera:** Im Original nur leicht (mittlere Verschiebung 0,7 px auf 295 px Breite). Bewusst nicht übernommen.
* **Bildrate:** 30 Bilder pro Sekunde, weil die eigenen Clips 30 fps haben. Mehr würde nur doppelte Bilder bedeuten.

## Vorlage 13: „Video Star“ (a07d7d2d, 16,3 s, quadratisch) mit den eigenen Clips in `projects/hyunjin-videostar`

Der Takt der Vorlage ist 19,3 Bilder (0,64 s). Auf jedem Takt passiert ein Effekt (schwarzer Blitz, Unschärfe, Grau oder Kreis). Geschnitten wird aber nur an 13 dieser Takte, nicht an jedem Schlag. Die Dior-Aufnahme (Vorlage 12) war die falsche Vorlage.

* **Schnitte:** 13 Schnitte bei den Bildern 47, 67, 86, 105, 125, 145, 183, 201, 221, 240, 259, 279, 299 (14 Szenen; erstes Bild der neuen Szene, nach dem schwarzen Blitz das nächste helle Bild). Auf den Takten 27, 162 und 316 passiert nur ein Effekt, kein Schnitt. Die Vorlage hat 6 Szenen (A bis F), die in der zweiten Hälfte ähnlich, aber nicht identisch wiederkehren.
* **Übergänge, gemessen je Bild (Helligkeit, Farbe, Schärfe, Kreis):**
  * **Schwarz-Blitz:** Bilder 85, 104, 124, 239, 258 und 277–278 (Helligkeit unter 40 von 255; 124 fast schwarz).
  * **Unschärfe-Blitz:** Bilder 27–31, 46–48, 84–87, 104–108, 123–124, 143–146, 162–165, 181–185, 200–202, 238–241, 258–262, 277–279, 296–300, 315–319 (Schärfe unter 70 % der Umgebung).
  * **Schwarz-Weiß (fast ohne Farbe):** Bilder 67–76 und 221–230 (je ca. 0,3 s), dazu einzelne Bilder bei den Blitzen.
  * **Kreis-Übergang:** Bilder 123, 162–167 und 277, 316–321 (Radius 21 → 231 → 296 → 334 → 393). Außen schwarz.
  * **Ende der Montage:** Bild 334. Ab 335 das Neon-Katzen-Logo, ab 368 der TikTok-Endbildschirm. Der Endbildschirm wird **nicht** übernommen.
* **Umsetzung:**
  * Helligkeit je Bild: Verstärkung so wählen, dass die **mittlere Helligkeit im Lab-Raum** stimmt. Einfaches Multiplizieren der RGB-Werte verfehlt die Helligkeit um ca. 13 Punkte.
  * Farbe: a/b-Kanäle je Bild skaliert, dazu ein Farbstich je Schnitt. Ergebnis: Korrelation 0,96.
  * Schärfe: Kantenstärke im Messmaßstab der Vorlage. Unschärfe per Suche (bis 12 px), Nachschärfen bis 1,8-fach. Ergebnis: Korrelation 0,85. Bei normalen Bildern bleibt es etwas weicher als das Original, weil die Clips 576 px haben.
  * Ausschnitt: Ziel je Szene ist die Höhe der Hauptperson (Gesichter am unteren Rand/Publikum werden nicht gezählt), die Person waagerecht in der Mitte. Zu große Gesichter kann man nicht verkleinern (keine schwarzen Ränder).
  * Auswahl: Je Szene (14) ein Ausschnitt aus B, C, D, M (Gesicht sicher erkannt, passende Größe, mittig, nicht zu dunkel). Die Reihenfolge wird über 300 Zufallsversuche auf die beste Gesamtpassung gesetzt.
  * Wasserzeichen: Nur die weißen Schriftpixel und die farbigen Ränder des TikTok-Logos in festen Zonen (unten links, unten rechts, oben rechts, Bildschrift Clip B) werden gefüllt. Hände und Kleidung bleiben.
* **Ergebnis (Version 1, überholt):** 334 Bilder, 11,1 s, Schnitt auf jedem Schlag. Siehe Version 5 bis 7 unten.
* **Grenzen:** Clip C ist sehr dunkel und wird selten gewählt. Die Gesichter in D und C sind näher dran als in der Vorlage.

### Version 4 (Feedback: „das Edit, wie es die Vorlage hat, mit Sound und so“)

* **Schluss:** Bilder 334–366 kommen unverändert aus der Vorlage (Neon-Logo mit Schriftzug). Nur das TikTok-Zeichen unten rechts (x 494–567, y 479–566) wird entfernt. Der TikTok-Endbildschirm (ab Bild 368) wird nicht übernommen.
* **Länge:** 367 Bilder (12,2 s). Der Ton ist die Tonspur der Vorlage, mit 0,5 s Ausblendung.
* **Ausschnitte:** Quellen B und M bevorzugt (Gesichtsgröße nahe an der Vorlage), D nur mit Abzug (Gesichter zu groß), C wegen Helligkeit nicht gewählt.
* **Schärfe:** Nachschärfen bis 2,2-fach (vorher 1,8).
* **Ergebnis:** Helligkeit 0,98, Farbe 0,95, Schärfe 0,86 (Korrelation zur Vorlage). Schluss: Abweichung zur Vorlage unter 2,5 Punkten.

### Version 5 bis 7 (Korrektur nach „das ist nicht das Edit, wie ich es haben wollte“)

* **Ursachen der Fehler:** (1) Die Schläge aus `beats.py` (ca. 9,6 Bilder Abstand) wurden alle als Schnitt gesetzt. Die Vorlage schneidet nur auf jedem zweiten Takt (19,3 Bilder), die Schläge dazwischen haben keinen Schnitt. (2) Die Gesichtserkennung der Vorlage fand in den Szenen B und B' überwiegend kleine Gesichter im Publikum am unteren Bildrand (Höhe 35–40) und setzte dadurch falsche Ziele. Jetzt zählen nur Gesichter oben und groß, waagerecht ist die Person immer mittig.
* **Szenen:** 14 Szenen, Schnitte bei 47, 67, 86, 105, 125, 145, 183, 201, 221, 240, 259, 279, 299 (bildgenau nachgemessen, vorher 1–2 Bilder zu früh). Ab Bild 335 das Logo. Jede Szene hat einen eigenen Ausschnitt.
* **Messung v7 gegen Vorlage (Bild für Bild, gleiche Messung wie im Renderer):** Helligkeit im Mittel 3,3 Punkte Abweichung (Versatz +1,6), Schärfe Median 0,91 der Vorlage. Schwarze Blitze, Grau-Stellen, Unschärfe und Kreise liegen auf denselben Bildern wie in der Vorlage.
* **Grenze:** Die Vorlage zeigt einige Szenen aus der Weite (Gesicht 60–80 Pixel hoch). Die Clips sind meist Nahaufnahmen (Gesicht 90–200 Pixel). Verkleinern geht nicht, deshalb sind diese Szenen näher dran. Die Clips haben dafür keine passenden weiten Einstellungen.
* **Alter Messfehler:** Eine Helligkeitsmessung nach Y (RGB-Gewichtung, ganzes Bild) zeigte 14 Punkte Unterschied. Das war ein Messfehler, die Renderer-Messung (Lab, obere 460 Zeilen) zeigt 4 Punkte. Die Messung muss immer dieselbe sein wie beim Renderer.
* **Version 8 bis 11 (neue Clips B, C, D, M; Vorlage unverändert):**
  * Die hochgeladenen Clips B, C, D und M sind bitgleich mit den bisherigen. `Hyunjin_Dior_Edit.mp4` ist unser altes Dior-Edit (Clips D und B mit den alten Effekten) und wird nicht als Quelle verwendet.
  * Schnittbilder bildgenau: 47, 67, 86, 105, 125, 145, 183, 201, 221, 240, 259, 279, 299, Logo ab 335.
  * Ausschnitt: Nur Fenster mit ruhigem Gesicht (eine Person, springt nicht) werden gewählt. Die Kamera folgt dem Gesicht Bild für Bild (Gesichtsdaten geglättet). Ergebnis: Gesicht im Mittel 20 px von der Mitte.
  * Clip C ist sehr dunkel (Helligkeit im Mittel 46 von 255). Aufgehellt auf die Helligkeit der Vorlage brennen die Lichter aus. Deshalb nicht verwendet.
  * Messung v11: Helligkeit 3,4 Punkte Abweichung, Schärfe 0,91 der Vorlage, Blitze, Grau und Kreise auf denselben Bildern.
  * Grenze: Viele Szenen der Vorlage zeigen die Person aus der Weite, die Clips sind Nahaufnahmen. Dort ist das Gesicht 1,5- bis 3-mal so groß wie im Original. Verkleinern geht nicht, ohne schwarze Ränder.

### Version 12 bis 15 (Feedback: „variiere mit den Clips“, „das geht gar nicht“ nach Vergleich der ersten Sekunde)

* **Clipfolge:** Jeder Clip kommt 2- bis 4-mal vor, nie derselbe Clip zweimal hintereinander (v11 hatte B 8-mal und C gar nicht). 3000 Zufallsversuche, Bewertung als Summe von log(q + 0,05), damit einzelne sehr schlechte Ausschnitte nicht von guten ausgeglichen werden. Ergebnis v15: B C M C B D B D M D M C B D.
* **Kamerazoom je Szene:** Die Vorlage zoomt jede Szene gleichmäßig hinein oder heraus (−19 % bis +13 %). Die Wiederholungen der Szenen in der zweiten Hälfte liefern dieselben Werte, das spricht für eine verlässliche Messung. Gemessen mit `refzoom.py` (dichtes Bewegungsfeld über das ganze Bild, nur scharfe Bilder), im Renderer als `SCENE_ZOOM`. Der Zoom geht um den Gesichtspunkt und liegt nie unter 1 (beim Herauszoomen beginnt der Ausschnitt näher). Messung am Edit mit demselben Verfahren: mittlere Abweichung 0,014.
* **Hintergrund-Wackeln nicht übernommen:** Versuche, die Hintergrundverschiebung je Bild per ORB, Phasenkorrelation und Bewegungsfeld zu messen, widersprachen sich (Korrelation um 0, selbst die beste mögliche Verschiebung brachte nur 0,91 → 0,93). Der Hintergrund der Vorlage bewegt sich kaum. Das Skript `refcam.py` wurde deshalb entfernt.
* **Unschärfe getrennt waagerecht und senkrecht** (Gauß σx, σy): Die Kantenstärke je Richtung wird wie in der Vorlage eingestellt, so entstehen die Schwenk-Schlieren (Bilder 46–48, 143–146). Messung an den 57 Unschärfe-Bildern: Edit/Vorlage waagerecht 0,92, senkrecht 1,00. Die frühere Einstellung nur nach der Gesamtstärke ließ z. B. Bild 30 scharf, wo die Vorlage stark verwischt war.
* **Streifen-Übergang** (Bilder 120–129 und, um 154 versetzt, 274–283): Das Bild liegt in drei senkrechten Tafeln, die schwarzen Spalten öffnen sich (120–123), Bild 124 und 278 sind ganz schwarz, danach schließen sie sich (125–129). Die Spalten je Bild stehen in `build.py` als `GAPS`. Die Mini-Kreise bei 123 und 277 aus früheren Versionen waren eine Fehlmessung und sind entfernt.
* **MTV-Zeichen:** In den Clips C und D steht oben rechts ein durchscheinendes MTV-Zeichen (x 392–445, y 67–101 im Quellbild), in B und M nicht. Die Suche nach hellen Pixeln fand nur ein Viertel davon. Die Form wurde aus dem Zeitmedian vieler Bilder bestimmt (`logo_mask.npz`) und mit `cv2.inpaint` gefüllt.
* **Dunkler Clip C:** Aufhellen mit Gamma statt Verstärkung, damit die Lichter nicht ausbrennen. Die Auswahl bestraft starke Aufhellung (Faktor ab 1,6-facher Aufhellung).
* **Messung v15:** Helligkeit 3,5 Punkte Abweichung, Schärfe 0,91, Gesicht im Mittel 21 px von der Mitte (Szene 8 mit 117 px, der Clip lässt keinen Spielraum), Zoom 0,014, schwarze Blitze, Grau, Kreise und Streifen auf denselben Bildern wie in der Vorlage.
* **Grenzen:** C und D sind Nahaufnahmen (Gesicht 200–270 px), die Vorlage zeigt viele Szenen aus der Weite (60–140 px). Dort passt die Größe nicht. Die Drehung der Schlieren bei Bild 29–30 (Dreh- und Zoom-Unschärfe) ist nicht nachgebaut.

## Vorlage 14: Jungkook-Edit mit GTA-Zeichen (754f8973, 20,7 s, quadratisch 576) mit allen Hyunjin-Quellen in `projects/hyunjin-fancammix`

Der Nutzer wollte „dieses Edit nur mit Hyunjin, gleiche Übergänge und so“ und danach ausdrücklich **alle** Hyunjin-Aufnahmen aus dem Chat nutzen (hyunjin_01 bis 06 aus `skz-material` plus die TikTok-Clips B, C, D und die Dior-Aufnahme M). Die Vorlage hat 621 Bilder, die TikTok-Endkarte ab Bild 501 und den TikTok-Jingle ab 16,65 s: beides wird **nicht** übernommen (Ende bei Bild 500, Ton bis 16,60 s mit kurzer Ausblendung).

* **Aufbau (gemessen):**
  * Einleitung 0–166, 8 Szenen: S1 0–21, S2 22–42, S3 43–63, S4a 64–84, S4b 85–104, S5 105–124, S6 125–145, S7 146–166.
  * Hauptteil 167–322, 9 Szenen: A1 167–184, A2 185–204, A3 205–223, A4 224–245, A5 246–264, A6 265–283, A7 284–303, A8 304–317, A9 318–322 (323 noch ein Schleier-Bild).
  * **Der Hauptteil wiederholt sich Bild für Bild** bei 324–479 (Versatz 157, Korrelation 1,0). Bild 480 ist das letzte Hauptteil-Bild unter einem gleichmäßigen Schleier.
* **Sonder-Übergänge, Bild für Bild gemessen** (Zahlen für das 576er-Bild, die Wiederholung liegt jeweils 157 Bilder später):
  * **Schwarzbilder** (Helligkeit unter 8): 37–38, 120–122, 245, 290–292, 315–317 und 495–500.
  * **Schwarz-Weiß-Blitze:** 39–42 und 123–124 (Rest der Szene in Farbe). A7 (284–303) und A9 (318–323) sind ganz Schwarz-Weiß.
  * **Weißer Schleier:** Bild 166 nur untere Hälfte (ab Zeile 288, Weiß-Anteil 0,65 → 0,36 nach unten), 323 ebenso (0,70 → 0,36). Bilder 167–172 über das ganze Bild, Anteil oben/unten: 0,78/0,35, 0,73/0,26, 0,55/0,15, 0,37/0,10, 0,23/0,06, 0,10/0,02. Bild 480 gleichmäßig 0,34. Gemessen als Weiß-Anteil je Zeile gegen saubere Nachbarbilder (`measure_ref.py`).
  * **Vorhang:** Bild 204 schwarz bis Spalte 274 (das alte Bild bleibt rechts stehen), Bild 205 schwarz ab Spalte 294 (das neue Bild steht links). Danach ist das neue Bild ganz da.
  * **Schwenk-Unschärfe (waagerecht viel stärker als senkrecht):** 185–186 (Kantenstärke waagerecht 0,11 / senkrecht 0,33 der Szene), 224–226, 265–268. **Tiefenunschärfe (gleichmäßig):** Einblendung 146–153 (0,3–0,6), 304–306 (0,7). Die Unschärfen kommen meist am Szenenanfang; zwei Szenenenden sind kurz vor dem Schnitt verwischt (145, 263–264).
  * **Ende:** 481 rein weiß, 482–494 Grau-Verlauf (Helligkeit 239 → 12), 495–500 schwarz.
  * **Kamerazoom je Szene** (Gesamtfaktor): S1 1,03; S2 1,10; S3 1,07; S4a 1,11; S4b 1,08; S5 1,17; S6 1,02; S7 0,91; A1 1,04; A2 1,12; A3 1,10; A4 0,91; A5 1,12; A6 0,91; A7 0,96; A8 1,00; A9 0,96 (Tabelle `SCENES` im Renderer).
* **Auswahl der Ausschnitte** (Datei `plan.json`, Bewertungen mit `auswahl.py`, Vorschaubilder mit allen Optionen je Szene, dann von Hand): B (S1), stage_look/h03 (S2), C (S3), concert_mic/h06 (S4a), M (S4b), green_pose/h04 (S5), stage_calm/h03 (S6), kiss/h04 (S7), concert/h06 (A1), D (A2), crest/h05 (A3), vlog/h02 (A4), mirror/h01 (A5), heart/h05 (A6), C (A7), grey_hood/h04 (A8), glasses/h05 (A9). Jede der 10 Quellen kommt vor, nie dieselbe Datei in zwei aufeinanderfolgenden Szenen, auch nicht über die Schleife (A9 → A1) und nicht von S7 zu A1.
  * Eine vollautomatische Auswahl mit „jeder Clip mindestens einmal“ erzwang schlechte Fenster (z. B. M in einer hellen Nahaufnahme). Besser: erlaubte Quellen je Szene nach Vorschaubild festlegen oder gleich von Hand wählen.
  * Stellen mit herunterfallendem Konfetti (stage_calm 9,1–9,4 s) und mit dem Handy vor dem Gesicht (mirror) vermeiden bzw. nur wenn es passt.
* **Umsetzung (alles je Bild der Vorlage, gleiche Messung wie bei der Vorlage: obere 460 Zeilen, Lab, 576er Fassung):**
  * **Helligkeit:** mittlere Lab-Helligkeit je Bild wie in der Vorlage. Heller machen: Verstärkung bis 1,5-fach, darüber Gamma. **Deutlich dunkler machen (Ziel unter 60 % der Quelle): Lichtkegel um das Gesicht** (Hintergrund wird dunkel, Gesicht bleibt hell), ab Ziel unter 50 % der Quelle zusätzlich Gamma (bis 2,0 bei unter 15 %). Gleichmäßiges Abdunkeln (Gamma oder Verstärkung) schwärzt das Gesicht und sättigt den Himmel violett: erster Versuch, verworfen.
  * **Farbe:** Die Farbstärke der Szene wird an die Vorlage angepasst, aber höchstens auf das 0,55- bis 1,15-fache der eigenen Farbe (stärker lässt Gesichter glühen), der Farbton nur zu 25 % in Richtung Vorlage (höchstens ±4). Farbblitze je Bild relativ zur Szene (bis 1,6-fach), Schwarz-Weiß-Bilder ganz entsättigt. Rechnung in Gleitkomma-Lab: 8-Bit-Lab verfälscht dunkle Farbtöne.
  * **Schärfe/Unschärfe:** nicht die absolute Schärfe der Vorlage übernehmen (hängt vom Bildinhalt ab), sondern das **Verhältnis zur Szene**: Bilder unter 85 % Schärfe bekommen Unschärfe. Ist die Unschärfe waagerecht viel stärker (Verhältnis senkrecht/waagerecht ab 1,45), getrennte Gauß-σx/σy (Schwenk), sonst eine gleichmäßige σ (Tiefenunschärfe). Die Stärke der Tiefenunschärfe wird über aufeinanderfolgende Bilder geglättet (weiche Schärfeverlagerung). Zusätzlich fein nachschärfen (0,45, 1 px) und bei stark vergrößerten Clips etwas Kontrast.
  * **Gleichmäßiger Bildtakt:** Bildschirmaufnahmen und Fancams enthalten doppelte Bilder, bei 24-fps-Videos im 30-fps-Behälter jedes 5. Bild. `dedupe.unique_indices` allein ließ solche Doppelbilder stehen (kurzes Stocken). `real_frames()` wirft zusätzlich Bilder unter 8 % der typischen Änderung weg, danach `slowmo.resample()` auf den 30-fps-Takt. Das gilt jetzt auch für B, C, D und M.
  * **Ausschnitt:** Gesicht waagerecht in der Mitte, Höhe und Größe wie in der Vorlage, soweit die Quelle es zulässt (sicherer Bereich je Quelle, keine Ränder), Gesichtsspur mit YuNet bei jedem Bild, geglättet (σ 0,2 s). Größte Kamerageschwindigkeit je Szene unter 1 % der Ausschnittsbreite pro Bild.
  * **Wasserzeichen:** Nur beim Anfang von D (bis 5,5 s) liegt das wandernde TikTok-Zeichen im Ausschnitt (links Mitte, x 0–104, y 452–566): Füllung wie bei Version 15. Die MTV-Zeichen von C und D (oben rechts) liegen nie im Ausschnitt, die Maske ist trotzdem eingebaut. Bei B und C liegt das TikTok-Zeichen an den gewählten Stellen unten rechts, außerhalb des Ausschnitts.
  * **ffmpeg:** `crop` rundet bei YUV 4:2:0 ungerade Breiten selbst ab. Dann stimmt die Bildgröße nicht mehr zur Rechnung (Fehler „cannot reshape“). Maße und Versatz gerade wählen.
* **Ergebnis (Version 5, Messung mit `verify.py`):**
  * Helligkeit: mittlere Abweichung 2,2 Punkte, Median je Szene −0,2 bis −2,9, kein Bild mehr als 20 Punkte daneben.
  * Schwarzbilder, Schwarz-Weiß-Blitze, Schleier, Vorhang, Schwenk-Unschärfen und Grau-Verlauf liegen auf denselben Bildern wie in der Vorlage (Streifen „Vorlage oben / Edit unten“).
  * Gesicht: waagerecht im Median je Szene bei 0,48–0,53 (einzelne Fehlerkennungen fremder Gesichter in S4b und A2 ausgenommen), Höhe wie in der Vorlage (höchstens 0,03 daneben); Wiederholung des Hauptteils bis auf Kodierrauschen gleich (0,06 Grauwerte); Ton: Versatz 0 ms zur Vorlage.
  * Größte Bildänderung an den Schnitten: Edit 21–133, Vorlage 24–118.
* **Grenzen:** In Weitaufnahmen der Vorlage (S4a, S4b, S7, A2) und bei A4/A9 sind die Gesichter größer als im Original (0,19–0,73 statt 0,09–0,36), weil die Quellen Nahaufnahmen sind; Verkleinern geht nicht ohne Ränder. Die Gesichter in B, C, D (TikTok, 576 breit) sind bis zu 2,1-fach vergrößert und etwas weicher als die Aufnahmen aus den Bildschirmaufnahmen. Die Schärfe (Kantenstärke) einzelner Szenen liegt unter der Vorlage (A3, A5, A8, A9, S4a/b), weil die Quellen weicher sind; sie wurde bewusst nicht erzwungen.

### Vorlage 14, Version 2 (Feedback: „Übergänge viel flüssiger“, „Qualität höher / Filter, damit es wie geleckt aussieht“, „GTA-Zeichen am linken Rand stehen lassen“)

* **Warum es nicht flüssig war:** Version 1 hatte an den Übergängen nur Unschärfe auf einem stehenden Bild. Die Vorlage **bewegt** dort die Kamera: Wisch-Schwenks, Zoom-Stöße vor dem Schnitt, Einschübe, die abbremsen. Unschärfe ohne Bewegung wirkt hart.
* **Kamerabewegung der Vorlage, Bild für Bild gemessen** (`measure_motion.py` → `ref_motion.json`; Zoom und Verschiebung je Bildpaar):
  * Bewegungsfeld (DIS) über das ganze Bild + Ähnlichkeitsabbildung (RANSAC), wo die Bilder scharf sind (mindestens 35 % passende Punkte). In verwischten Bildern trägt das nicht; dort ein Vorlagenvergleich der Bildmitte (Zoom in 0,5-%-Schritten). Sein Zoom ist zu groß (aufsummiert z. B. 1,75 statt 1,15 in S4a) und wird halbiert. In ruhigen Abschnitten gilt der gleichmäßige Szenenzoom (Tabelle `SCENES`), nur deutliche Abweichungen (Stöße, Wischer, Schwenks) werden einzeln übernommen.
  * Gefunden, in 576er Pixeln je Bild: **A5 → A6** Wischer nach rechts, beschleunigend hinaus (11, 18, 31, 62), danach abbremsend herein (105, 57, 39, 30, 18, 12, 10). **S6** Zoom-Stoß heraus vor dem Schnitt (2,4 %, 5 %, 13,5 % je Bild bei 142–144), ebenso **A7** (301–302). **S7** Schwenk nach links während der Unschärfe-Einblendung (146–160, 27 → 9 px). **A8** Einschub von oben (304–308, 21 → 10 px). **A4** Wischer von rechts (224: 72 px), danach Zoom heraus. **A2** Wischer 185–186: die Bilder sind so verschmiert, dass die Messung nicht trägt (±132 px) → fest als Einschub von rechts (120, 40 px).
* **Umsetzung:** `camera_path` summiert die Bildpaare je Szene auf (Zoom höchstens 1,45, kleine Verschiebungen unter 3 px fallen weg, das ist meist Bewegung der Person). In ruhigen Bildern liegt die Kamera auf dem Grundausschnitt, das Gesicht bleibt also mittig. `camera_crops`: Läuft der Ausschnitt bei einem Wischer aus der Quelle, zoomt die Kamera etwas näher heran, statt gespiegelte Ränder zu zeigen. Dieser Zusatzzoom ist über etwa 5 Bilder verteilt. `warp_motion`: echte Bewegungsunschärfe als Mittel über Zwischenstellungen der Kamera (Verschluss halbe Bilddauer, bis 28 Stellungen). Danach wird nur noch die Rest-Unschärfe ergänzt, die die Vorlage zusätzlich hat.
* **Ergebnis Bewegung** (`verify_motion.py`, dieselbe Messung am Edit): 63 Bildpaare mit starker Kamerabewegung, Korrelation waagerecht 0,78, mittlere Abweichung 4,9 px waagerecht und 1,1 px senkrecht. Der größte Unterschied liegt beim festen A2-Wischer.
* **Clean-Filter „wie geleckt“** (`polish`): kantenerhaltend glätten (bilateral, Farbe 12, Raum 3 px), fein nachschärfen (1,0 bei 1,4 px und 0,35 bei 0,8 px), Klarheit 0,35 (22 px), Kontrast +8 %, Glanz 12 % auf hellen Stellen (18 px weich, „Screen“). Er läuft in Quellauflösung vor dem Ausschnitt (Stärken umgerechnet), damit die Bewegungsunschärfe danach natürlich bleibt. Schärfe danach (Kantenstärke, gleiche Messung): S1, S3, S5, A1, A2, A4, A6 wie die Vorlage (±10 %), die Bühnenszenen S2/S6 schärfer, S4a/S4b/A3/A8/A9 weicher (Inhalt der Quellen).
* **GTA-Zeichen** (`logos.py` → `logos.npz`): Die Zeichen stehen fest, der Hintergrund wechselt. Pixel mit kleiner zeitlicher Streuung gehören zum Zeichen (Deckkraft). Die Farbe kommt aus den Schwarzbildern der Vorlage (dort Zeichen auf Schwarz = vormultiplizierte Farbe). Vergrößerung ×1,875 mit leichtem Nachschärfen. Einleitung (Bild 0–166) das bunte VI-Zeichen bei x 38, y 840 (216×167 px im 1080er Bild), Hauptteil (167–480) „San Andreas“ bei x 54, y 825 (221×202 px). Beide liegen über allem, auch über Schwarzbildern, Schleier und Vorhang, wie in der Vorlage. Auf Weiß/Grau/Schwarz ab Bild 481 kein Zeichen. Das TikTok-Zeichen wird weiterhin nicht übernommen.

### Vorlage 14, Version 3 (Feedback: „genau solche Übergänge und Prozesse wie bei Video Star; die anderen Edits sehen besser aus, die benutzen KI“)

* **Was gute Edits zusätzlich machen:** KI-Zwischenbilder (Optical Flow, „Velocity“, 60 Bilder/s), KI-Hochrechnen („Enhance“ wie Remini/Topaz), Keyframes mit weichen Kurven (Ease), Bewegungsunschärfe auf jeder Kamerabewegung, Shake/Zoom-Stöße auf dem Takt. Kurven und Bewegungsunschärfe kamen mit Version 2. Für die KI gibt es jetzt `edit-toolkit/ai/`.
* **KI ohne fremde Programme:** Die fertigen Programme (rife-ncnn-vulkan, realesrgan-ncnn-vulkan von GitHub) hat die Sicherheitsprüfung beim Ausführen blockiert. Deshalb werden nur die Gewichte geladen (`fetch_models.sh`, GitHub-Releases: Real-ESRGAN realesr-general-x4v3 + wdn, vs-rife flownet_v4.6.pkl). `torch_weights.py` liest sie sicher: Der Unpickler lässt nur Tensor-Bausteine zu. Die Netze werden als ONNX gebaut und mit onnxruntime auf der CPU gerechnet. Hinweis: das `onnx`-Paket schreibt IR 14, onnxruntime 1.29 liest höchstens 13, deshalb `m.ir_version = 9`.
  * **RIFE** geprüft an echten Mittelbildern: 60-fps-Dior-Aufnahme 33,0 dB (DIS-Fluss 32,7 dB, Überblenden 24,1 dB), schnelle Handbewegung (hyunjin_03) 25,6 dB statt 23,5 dB (einzelne Paare +5 dB). Bei ganz ruhigen Bildern ist DIS minimal besser (43 gegen 45 dB, beides sehr gut).
  * **Real-ESRGAN** (denoise 0,5): deutlich sauberere Haut, klare Haare und Augen. TikTok-Clips werden direkt 4-fach hochgerechnet (Bereich ca. 3,4-fach), Bildschirmaufnahmen erst halbiert und dann 4-fach (2-fach). Danach nur noch leichte Nachbearbeitung (Klarheit, Kontrast, Glanz, kaum Schärfen).
* **Renderer:** `FPS_OUT=60` (Standard) und `KI=1`. Die Klasse `Source` liefert zu jeder Ausgabezeit den per KI hochgerechneten Quellbereich. Zwischen echten Bildern rechnet RIFE das Bewegungsfeld auf den Originalbildern und wendet es auf die hochgerechneten Fassungen an (`apply_flow`, spart Zeit). Der Kameraweg wird mit PCHIP (ohne Überschwingen) auf den 60er-Takt gelegt. Helligkeit, Farbe, Schwarz-/Weißbilder, Schleier, Vorhang und Rest-Unschärfe gelten je Vorlagenbild für beide Ausgabebilder. Prüfskripte lesen das 60-fps-Video mit `fps=30`.
* **Video-Star-Werkzeugkasten** `edit-toolkit/videostar.py` für künftige Edits: `ease`/`Keys` (linear, in, out, inout, expo, back_out), `render_cam` (Kamera mit Bewegungsunschärfe), `whip`, `zoom_punch`, `spin`, `shake`, `flash`, `rgb_split`, `glow`, `velocity_times`.
* **Rechenzeit:** 22–147 s je Szene (KI-Hochrechnen der echten Bilder + RIFE + Kamera), ganzes Edit 1415 s (ca. 24 Minuten) für 1002 Bilder mit 60 fps.
* **Ergebnis (gegen Version 2, gleiche Messung):** Helligkeit unverändert (mittlere |Abw. L| 1,9). Schärfe höher (z. B. S2 62,7 → 77,0, S6 78,3 → 87,0), Haut sauber ohne Blockrauschen. Wechsel-Unruhe gleich oder kleiner (S6 0,42 → 0,33, A3 0,37 → 0,32). Kamerabewegung gegen die Vorlage: Korrelation waagerecht 0,78 (vorher 0,77), Zoom 0,90 (vorher 0,85). Im 60er-Takt sind die Halbschritte gleichmäßig: optischer Fluss Bild 2i→2i+1 gegen 2i+1→2i+2, Median-Verhältnis 1,18, nur 6 von 231 Paaren über 2, alle an Schleier-/Wischerbildern. Doppelte Bilder nur in Schwarzbildern (gewollt). Prüfskript für 60 fps: Halbschritte per DIS-Fluss vergleichen, Schnitte und Schwarzbilder ausnehmen.
