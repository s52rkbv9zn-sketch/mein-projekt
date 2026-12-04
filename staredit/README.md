# StarEdit – KI-Videoeditor für Fan- und Musik-Edits

StarEdit macht aus deinen Clips, einem Song und einem Satz ein fertiges Edit. Es übernimmt Schnitte im Takt, Velocity,
Zooms, Shakes, Bewegungsunschärfe, Übergänge und Coloring. Danach änderst du es mit normalen Sätzen, zum Beispiel
„weniger Shakes“, „nur Clip 3 anders“ oder „mach den Drop stärker“. Jede Änderung wird eine eigene Version. Die KI prüft
jedes Ergebnis selbst und bessert nach.

Alles, was die KI macht, steht danach in einer normalen Timeline. Dort kannst du es auch von Hand weiterbearbeiten:
Ebenen, Keyframes, Graph-Editor, 97 Effekte, Masken, 24 Übergänge, Text, Ton und Export.

## Starten

Voraussetzungen: Python 3.10+, ffmpeg, `pip install numpy scipy opencv-python-headless pillow`.

```bash
cd staredit
python3 -m staredit serve            # Web-Oberfläche: http://127.0.0.1:8765
```

Für das iPhone im selben WLAN: `python3 -m staredit serve --host 0.0.0.0`, dann im iPhone-Browser `http://<Rechner-IP>:8765` öffnen.

## Die KI per Befehl

Schnellster Weg (ein Befehl): Vorlage + Clips + Wunsch -> fertiges Video. Größe, Länge, Ton und Schnitte kommen aus der
Vorlage, Stil aus Vorlage und Wunsch; danach Selbstprüfung und Export.

```bash
python3 -m staredit make "smooth, dunkel, kleine Shakes" --ref vorlage.mp4 --clips c1.mov c2.mov --person Hyunjin --out fertig.mp4
# danach Änderungen an der neuesten Version: python3 -m staredit ask PID "weniger Shakes" && python3 -m staredit render PID neu.mp4 --res 1080p
python3 -m staredit make "…" --ref teil1.mp4 teil2.mp4 teil3.mp4 --clips …   # lange Vorlage in Teilen (werden verbunden)
python3 -m staredit compare vorlage.mp4 fertig.mp4 --project PID --image vergleich.jpg   # Vorlage und Edit vergleichen
python3 -m staredit join gesamt.mp4 teil1.mp4 teil2.mp4                      # Videoteile verbinden
python3 -m staredit calibrate PID --rounds 2                                 # Edit gegen die Vorlage abgleichen (lernt mit)
```

Der Nachbau ist ein normales Projekt: In der Timeline liegen die Ebenen „Vorlage · Kamera / Balken / Unschärfe / Glitch /
Licht & Farbe“ mit allen Keyframes über deinen Clips. Orange Marken oben sind die Schnitte der Vorlage: antippen zeigt den
Übergang Bild für Bild, speichert ihn als Preset oder setzt einen anderen ein. „Vergleich“ zeigt Vorlage und Edit
nebeneinander, „Mit Vorlage abgleichen“ stellt Helligkeit und Unschärfe nach. Clips tauschst du im Clip-Bereich
(„Clip tauschen gegen …“), der Rest bleibt.

Einzelschritte:

```bash
python3 -m staredit new "Mein Edit" --size 1080x1920 --fps 30            # gibt die Projekt-ID aus
python3 -m staredit import PID clip1.mov clip2.mov --person Felix          # wer ist zu sehen? (wird nicht am Gesicht erkannt)
python3 -m staredit import PID song.mp3
python3 -m staredit auto PID "smoothes Felix Edit, am Anfang langsam, ab dem Drop dynamisch, kleine Shakes, dunkles scharfes Coloring"
python3 -m staredit ask PID "Weniger Shakes und Übergänge flüssiger"
python3 -m staredit ask PID "Ändere nur Clip 3"
python3 -m staredit versions PID
python3 -m staredit diff PID 1 2
python3 -m staredit render PID fertig.mp4 --res 1080p --fps 60 --codec hevc
```

Optional: Claude als Sprachmodell für freie Sätze (`pip install anthropic`, Zugang über `ANTHROPIC_API_KEY`).
Ohne Zugang benutzt StarEdit sein eingebautes Offline-Sprachverständnis.

## Aufbau

* `staredit/` Engine (Modell, Keyframes, Effekte, Masken, Übergänge, Compositor, Audio, Export), Werkzeug-API, Bibliothek
* `staredit/analysis/` Clip-, Musik- und Vorlagen-Analyse
* `staredit/ai/` Stile, Sprachverständnis, Regisseur, Coloring, Qualitätsprüfung, Agent, Claude-Anbindung
* `staredit/web/` Web-Oberfläche
* `docs/ARCHITEKTUR.md` Aufbau · `docs/STATUS.md` was fertig ist und was nicht
* `tests/` automatische Tests: `python3 -m pytest -q tests`
