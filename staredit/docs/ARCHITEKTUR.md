# StarEdit – Architektur

StarEdit ist ein Videoeditor für Fan-, Musik- und TikTok-Edits. Vom Funktionsumfang orientiert er sich an Video Star,
Code, Oberfläche, Namen und Grafiken sind aber eigenständig. Im Mittelpunkt steht ein **KI-Editor**
(Arbeitstitel „AI Edit Studio“). Er baut aus Clips, Musik und einem Wunschtext selbst ein fertiges Edit
und ändert es danach auf Zuruf („weniger Shakes“, „nur Clip 3 anders“).

## 1. Plattform-Entscheidung

| Geprüft | Ergebnis |
|---|---|
| Betriebssystem | Linux (Ubuntu 24.04), 4 CPU-Kerne, 15 GB RAM, keine Grafikkarte |
| iOS-Werkzeuge | kein Xcode, kein Swift für iOS, kein Metal: **native iPhone-App hier nicht baubar und nicht testbar** |
| Vorhanden | Python 3.13, numpy, scipy, OpenCV 5, Pillow, onnxruntime, ffmpeg 6.1 (libx264, libx265, rubberband), Node 22, Chromium + Playwright |

Daraus folgt:

* **Engine in Python** (numpy/OpenCV, vektorisiert; ffmpeg für Dekodieren, Audio und Export). Sie läuft
  auf Linux, macOS und Windows. KI-Modelle (Real-ESRGAN, RIFE) laufen über onnxruntime aus `edit-toolkit/ai`.
* **Web-Oberfläche** (HTML/JS, ohne Build-Schritt). Ein kleiner HTTP-Server der Engine liefert sie aus.
  Sie läuft in jedem Browser, auch in Safari auf dem iPhone, wenn der Rechner mit der Engine im selben WLAN ist.
* **Chat-Bedienung**: In dieser Cloud-Sitzung ist Claude der Sprach-Agent und ruft dieselben Werkzeuge auf.
* Eine GPU-Beschleunigung (Metal/CUDA/WebGL) ist hier nicht testbar. Die Effekte sind als reine Bildfunktionen
  geschrieben, damit sie später als Shader nachgebaut werden können (siehe STATUS.md, „Grenzen“).

## 2. Schichten

```
 ┌───────────────────────────── Oberflächen ─────────────────────────────┐
 │  Web-UI (staredit/web)   CLI (staredit/cli.py)   Chat mit Claude       │
 └───────────────┬──────────────────────┬────────────────────┬───────────┘
                 │                      │                    │
          ┌──────▼──────────────────────▼────────────────────▼──────┐
          │          Werkzeug-API  (staredit/tools.py)               │  ← einzige Schreib-Schnittstelle:
          │  add_clip, trim, split, set_keyframe, add_effect, …      │     geprüft, mit Undo, Autosave
          └──────┬───────────────────────────────────────┬───────────┘
                 │                                       │
   ┌─────────────▼─────────────┐           ┌─────────────▼──────────────────┐
   │ KI-Agent (staredit/ai)    │           │ Editing-Engine                  │
   │  Sprache → Absichten      │  benutzt  │  model, anim, timemap          │
   │  Regisseur (Auto-Edit)    │ ────────► │  effects/*, masks, blend, text │
   │  Farbabgleich             │  nur die  │  transitions, compositor       │
   │  Qualitätsprüfung (QA)    │ Werkzeuge │  audio, render (Export)        │
   │  Versionen                │           │  history, library, presets     │
   └─────────────┬─────────────┘           └─────────────▲──────────────────┘
                 │ liest                                 │ liest
          ┌──────▼──────────────────────────────────────┴──┐
          │ Analyse (staredit/analysis): Clips, Musik, Vorlage │  → Cache als JSON
          └─────────────────────────────────────────────────────┘
```

Die Engine trifft keine kreativen Entscheidungen. Sie rendert genau, was im Projekt steht.
Der Agent entscheidet und schreibt seine Entscheidungen nur über die Werkzeug-API ins Projekt.

Absicherung der Werkzeug-API: Jede Änderung läuft unter einer Sperre je Projekt (`Session.lock`; Oberfläche, KI-Jobs und
Vorschau greifen nie gleichzeitig zu, `snapshot_json()` liefert einen festen Stand, der Export rendert einen solchen).
Eingaben werden geprüft (Zahlen bleiben Zahlen, Farben Listen, Kurven gültig, Clip-Art passt zur Spur); danach prüft
`model.validate` das ganze Projekt und nimmt die Änderung zurück, wenn sie einen *neuen* Fehler erzeugt (alte Fehler aus
früheren Versionen blockieren nichts). Der Compositor übersteht trotzdem kaputte Altprojekte (Einstellungsebene oder Ton auf
einer Bildspur, kaputte Transformation, Bildbereich, Kurve, fehlendes Freistell-Modell). Geprüft mit einem Zufallstest
(Tausende zufällige Werkzeug-Aufrufe mit kaputten Eingaben, dazwischen Rendern).
Deshalb ist jedes KI-Edit in der Timeline sichtbar und von Hand nachbearbeitbar.

## 3. Datenmodell (`project.json`, Format `staredit/1`)

```
Projekt
 ├─ settings: width, height, fps, duration (0 = automatisch), background
 ├─ media: {id: {path, kind video|image|audio, duration, fps, width, height, has_audio, crop, tags{person}}}
 ├─ tracks: [unten → oben]  Track {id, kind video|audio|text|adjust, name, visible, locked, muted, clips[]}
 │    └─ Clip {id, start, dur (Timeline-Sekunden), media | text | adjust,
 │             src_in, time{speed | speed_keys | map, reverse, interp},
 │             transform{x, y, scale, scale_x, scale_y, rotation, anchor_x, anchor_y, opacity,
 │                       skew_x, skew_y, persp_x, persp_y, flip_h, flip_v, crop_l/t/r/b},
 │             motion_blur{on, shutter, samples}, effects[], masks[], blend, transition_in,
 │             audio{volume, fade_in, fade_out, pitch, mute}, group, locked, visible, name}
 ├─ grade: Effekt-Stapel für das ganze Video (Farblook)
 ├─ markers: Schläge, Takt-Anfänge, Drop, eigene Marken
 └─ ai: Plan des Regisseurs (Abschnitte, Schnitte, Szenen), Stil, Verlauf der Anweisungen
```

* **Animierbare Werte**: Zahl oder `{"keys": [{"t": s, "v": wert, "i": kurve}]}`. `t` zählt in Sekunden ab
  Clip-Anfang. Die Kurve gilt vom Keyframe bis zum nächsten: `linear`, `hold`, `easeIn`, `easeOut`, `easeInOut`,
  `expoIn/Out`, `back` (Überschwingen), `elastic`, `bounce`, kubische Bezier `[x1,y1,x2,y2]` oder eigene Kurve
  `{"points": [[x,y], …]}` aus dem Graph-Editor. Farben und Listen werden komponentenweise interpoliert.
* **Zeitabbildung** (Velocity/Time Mapper): konstante Geschwindigkeit, Geschwindigkeitskurve (Keyframes,
  integriert zur Quellzeit) oder direkte Zeitabbildung (Quellzeit als Keyframes). Rückwärts, Standbild
  (Geschwindigkeit 0) und Rampen sind Sonderfälle davon. Für Zwischenzeiten: nächstes Bild, Überblenden,
  optischer Fluss oder KI (RIFE).
* **Effekte**: `{"id", "type", "on", "params": {…animierbar}, "mask": optional}`. Jeder Effekt ist eine
  registrierte Klasse mit Parameter-Schema (Standard, Bereich, animierbar). UI, Presets und Agent lesen
  nur dieses Schema. Neue Effekte brauchen keine Änderung an anderer Stelle.

## 4. Render-Pipeline (Vorschau und Export identisch)

Für jedes Ausgabebild zur Zeit T (Vorschau: kleinere Skalierung und weniger Unschärfe-Proben, sonst dieselbe Logik):

1. Leinwand = Hintergrund.
2. Spuren von unten nach oben, je aktivem Clip:
   1. Quellzeit = Zeitabbildung(T); Quellbild holen (Puffer-Decoder; Zwischenbild nach `interp`).
   2. Masken → Alphakanal im Clip-Raum (wandert mit der Transformation mit).
   3. Transformation (Position, Skalierung, Drehung, Anker, Scherung, Perspektive, Spiegeln, Zuschnitt)
      als 3×3-Matrix. **Bewegungsunschärfe**: mehrere Matrizen über die Verschlusszeit
      (Verschlusswinkel/360 × Bilddauer), Probenzahl nach Verschiebung, gemittelt.
   4. Effekt-Stapel in Reihenfolge (Farbe auf ungemischten Farben, Geometrie/Unschärfe auf vormultipliziertem
      Bild und Alpha, optional nur innerhalb der Effekt-Maske).
   5. Übergang: Liegt T im Übergang zum nächsten Clip derselben Spur, werden beide Clips gerendert und
      gemischt (Überblenden, Zoom, Wischer, Glitch, Morph …).
   6. Mischen auf die Leinwand: Mischmodus × Deckkraft.
   Einstellungs-Spuren (`adjust`) wenden ihre Effekte auf alles darunter an.
3. Projekt-Farblook (`grade`).
4. Export: Bilder per Pipe an ffmpeg (H.264/HEVC, MP4/MOV, CRF oder Bitrate); Audio getrennt gemischt
   (Trimmen, Tempo, Tonhöhe, Rückwärts, Lautstärke, Blenden) und dazugemuxt. Fortschritt per Rückruf,
   Abbruch über ein Flag (ffmpeg wird beendet, Teildatei gelöscht).

Caches: Decoder-Puffer je Quelle (LRU), Analyse-Ergebnisse als JSON je Datei-Fingerabdruck, Vorschau-Bilder.

## 5. KI-Teil („AI Edit Studio“)

| Baustein | Datei | Was er wirklich tut |
|---|---|---|
| Clip-Analyse | `analysis/video.py` | Schärfe, Helligkeit, Farbe, Rauschen, Bewegung (optischer Fluss), Kamerabewegung, Szenenwechsel, Gesichter (YuNet: Lage und Größe), doppelte Bilder, Bildbereich, Bild-Brüche (Bedienleisten am Ende von Bildschirmaufnahmen), Überblendungen in der Quelle (`source_dissolves`), eingeblendete Schrift (Textzeilen, die in mehreren Bildern auf derselben Höhe stehen: Lage, Breite, Zeitraum); daraus Abschnitte mit Eignung (Zeitlupe, Zoom, Drop, ruhig, Nah/Weit) und Qualitätswert. Alle Lagen beziehen sich auf den Bildbereich des Mediums (automatisch erkannt oder vom Nutzer gesetzt, `crop_user`) |
| Musik-Analyse | `analysis/audio.py` | Onsets, Tempo (BPM), Schläge (dynamische Programmierung), Takt-Anfänge, Kick/Snare/Hi-Hat (Frequenzbänder), Lautstärkeverlauf, Abschnitte (Neuheitskurve), Drops, Stille |
| Vorlagen-Analyse | `analysis/reference.py` | Schnitte, Szenenlängen, Kamerabewegung je Bild, Shakes, Tempo, Übergangsarten, Farbe, Effekte; jede Angabe als „gemessen“ oder „geschätzt“ markiert; daraus ein Stil-Profil |
| Stile | `ai/styles.py` | smooth, cinematic, dark, soft, dynamic, aggressive, velocity, minimal, glow, high-energy, dreamy als Zahlen (Schnitttempo, Zoom, Shake, Velocity, Unschärfe, Übergänge, Farblook, Effekt-Budget) |
| Regisseur | `ai/director.py` | Song-Ausschnitt → Abschnitte → Schnittpunkte (musikalisch gewichtet, nicht jeder Schlag) → Clip-Auswahl (Qualität, Bewegung passend zur Musik, Abwechslung, nie zweimal derselbe Clip hintereinander) → Velocity-Kurven → Kamera-Keyframes (Zoom, Schwenk mit Gesicht in der Mitte, Shakes auf Akzenten) → Bewegungsunschärfe → Übergänge je Schnitt → Effekte im Budget → Farbabgleich + Look → Timeline |
| Farbabgleich | `ai/coloring.py` | gleicht Clips im Lab-Raum an ein gemeinsames Ziel an, schützt Hauttöne, legt den Stil-Look darüber |
| Sprache | `ai/language.py` | versteht deutsche und englische Anweisungen über Wortlisten und Muster (Bereich, Aspekt, Richtung, Stärke). Offline, ohne Sprachmodell. Unbekanntes wird gemeldet statt geraten |
| Sprachmodell (optional) | `ai/llm.py` | Claude-API mit Werkzeugaufrufen auf dieselben Absichten; nur aktiv mit `ANTHROPIC_API_KEY` |
| Qualitätsprüfung | `ai/qa.py` | misst das gerenderte Video (Schwarzbilder, Standbilder, Flackern, Shake-Stärke, Ruckeln, Überschärfe, Ränder, Farbsprünge, Schnitt-Takt-Abstand, Überladung, Ton-Spitzen, Länge) und gibt Befunde mit Messwerten aus |
| Agent | `ai/agent.py` | Ablauf Analyse → Plan → Timeline → Rendern → Prüfen → Verbessern (bis 3 Runden); jede Änderung wird eine neue Version mit Notiz; Bereichs-Änderungen („nur Clip 3“) lassen den Rest unverändert |

**Ehrliche Abgrenzung:** Die kreativen Entscheidungen treffen Algorithmen auf Basis der Messwerte (Bewertung,
Optimierung, Regeln je Stil). Ein großes Sprachmodell steckt nur in der optionalen Claude-Anbindung und in der
Chat-Bedienung. **Personen werden nicht am Gesicht erkannt** (Projektregel und Datenschutz). Der Nutzer benennt
einmal, wer in einem Clip ist (`tags.person`), danach wählt der Regisseur danach aus.

## 5b. Vorlagen-Nachbau (Übertragung Bild für Bild)

* `analysis/transfer.py`: ein Durchlauf über die Vorlage (`iter_frames`, Bild für Bild): Tonkurve (5 Helligkeitsstufen) und
  Lab-Farbe, Schärfe je Richtung, Kamerabewegung, schwarze Balken, RGB-Versatz, kleine Graubilder; danach versteckte
  Schnitte, Effekt-Bilder (Schwarzbild, Blitz, S/W, Helligkeitsstoß), Szenenfarbe, Tempo je Szene, Überblendungen.
  Ergebnis: `transfer.json` im Projekt.
* `reconstruct.py`: macht aus dem Profil **bearbeitbare Ebenen** (Effekt-Ebenen über den eigenen Clips, von unten nach oben):
  `Vorlage · Kamera` (je Szene ein Block, x/y/Zoom/Drehung als lineare Keyframes, ausgedünnt), `Vorlage · Balken`,
  `Vorlage · Unschärfe` (rel_x/rel_y je Bild als Halte-Keys), `Vorlage · Glitch` (Streifen/Welle/Teilung, RGB, Auflösen je
  Effekt-Strecke), `Vorlage · Licht & Farbe` (Tonkurve, Lab-Farbe, Blitz/Schwarzbild je Bild) und die versteckte, gesperrte
  Spur `Vorlage (Original)` für den Vergleich. Alles ist normal änderbar (Keyframes, Graph, Ebenen aus/an); eigene Clips
  lassen sich tauschen (`replace_media`), die Clip-Farbe wird je Szene neu gemessen (`ctx['render_base']`).
  Gleiches Bild wie der frühere feste Filter (`reftransfer.py`, bleibt für alte Projekte): Test `test_tracks_render_like_the_fixed_filter`.
  Übergänge als Objekte: `transition_at` (Bilder um einen Schnitt mit Kamera, Unschärfe, Glitch, Blitz),
  `save_transition` (→ Effektbibliothek), `apply_transition` (schreibt Keyframes/Blöcke an einem anderen Schnitt, die
  Bewegung wird auf die vorhandene gerechnet), `apply_library` (gelernte Übergänge in Edits ohne Vorlage).
* `effects/reference.py`: die Effekte dieser Ebenen (`ref_camera` mit Bewegungsunschärfe zwischen zwei Bildern über
  `ctx['params_at']`, `ref_bars`, `ref_blur`, `ref_glitch`, `ref_rgb`, `ref_flat`, `ref_flash`, `ref_tone`). Sie teilen sich
  Werte je Bild über `ctx['frame_shared']` (Schärfe vor der Kamera-Unschärfe, Balken-Raster).
* `calibrate.py`: Abgleich-Schleife – Edit und Vorlage (Spur „Vorlage (Original)“, `Renderer.frame(T, only=…)`) mit
  derselben Messung je Szene vergleichen und Helligkeit (`ref_tone.darken`) und Unschärfe (`ref_blur.rel_*`) nachstellen.
  Jede Runde ist ein Undo-Schritt. Lernen: `estimate` schätzt je Projekt den Gesamtwert, der gepasst hätte (Versatz von
  `darken` und Unschärfe-Stärke, inklusive der Startwerte des Nachbaus aus `p['reference']['learned']` und der bisherigen
  Korrekturen `calib_blur`), nicht nur die letzte Nachbesserung. `<Bibliothek>/learn/calibration.json` hält je Projekt die
  neueste Schätzung (mehrmals abgleichen zählt nicht doppelt) und das Mittel der neuesten 20 Projekte; der nächste Nachbau
  startet damit (`learned_defaults`, vorsichtig: bei n Projekten mit n/(n+1) Gewicht).
* `reftransfer.py`: früherer fester Filter nach allen Ebenen (für ältere Projekte; `reference_to_tracks` wandelt sie um).
  Die Kamerabahn wird je Szene geglättet (`smooth_path`, `scene_camera`).
* `transfer_presets.py`: Effektbibliothek – Übergänge einer Vorlage als Presets (`<Bibliothek>/presets/transitions`),
  einsetzbar an jedem Schnitt (`apply_transition`, Oberfläche: Schnitt-Marke antippen).
* `ai/compare.py`: Vergleich Vorlage/Edit mit denselben Messungen (auch für lange Videos Bild für Bild).
* `uploads.py`: Upload großer Dateien in Stücken (start / PUT mit Versatz / Stand / finish), fortsetzbar.

## 6. Dateien eines Projekts

```
<Bibliothek>/<projekt-id>/
   project.json        aktueller Stand
   autosave.json       letzter automatischer Stand (Wiederherstellung nach Absturz)
   versions/v001.json  Versionen mit Notiz (KI-Änderungen, manuelle Sicherungen)
   renders/            Exporte und Prüf-Renderings
   cache/              Vorschaubilder, Wellenformen
```

Medien werden referenziert, nicht kopiert (Option „in Projekt kopieren“ in der Bibliothek).
Analyse-Caches liegen zentral in `<Bibliothek>/.analysis/` je Datei-Fingerabdruck.
