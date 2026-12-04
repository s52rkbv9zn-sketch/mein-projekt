# StarEdit – Entwicklungsstand

Stand: 2026-12-04 · Tests: `cd staredit && python3 -m pytest -q tests` (92 Tests: Engine, QR-Codes, Export, Audio, Werkzeuge, Upload, KI Ende-zu-Ende, Vorlagen-Nachbau als Ebenen, Übergänge, Abgleich, Glitch, Vergleich, kaputte Eingaben, Server-Anfragen, gleichzeitige Zugriffe)

Legende: ✅ umgesetzt und getestet · 🟡 umgesetzt, aber mit Grenzen (siehe Spalte) · ❌ fehlt noch

## Engine (Bearbeiten und Rendern)

| Modul | Stand | Umgesetzt | Grenzen / nächste Schritte |
|---|---|---|---|
| 1 Projektbibliothek | ✅ | anlegen, umbenennen, duplizieren, löschen (Papierkorb), wiederherstellen, öffnen, speichern, Autosave mit Wiederherstellung nach Absturz | Medien werden verlinkt, nicht kopiert (Upload über die Web-Oberfläche kopiert in den Projektordner) |
| 2 Medien-Import | ✅ | Video, Bild (auch mit Transparenz), Audio; Eigenschaften, Vorschaubilder, Wellenform, Person-Markierung | HEIC nur, wenn ffmpeg/Pillow es lesen kann |
| 3 Arbeitsbereich | 🟡 | Web-Oberfläche mit Vorschau, Timeline, Ebenen, Medien, Effekt-Bibliothek, Inspektor, Keyframes, Graph-Editor, Masken, Ton, Export, KI-Chat, Versionen | Einzelbild-Vorschau ruckelt beim Abspielen (5-12 Bilder/s); **⚡ flüssig** rechnet ein kleines Vorschau-Video (360 px, mit Ton, wenige Sekunden) und spielt es mit mitlaufender Timeline ab; nach jeder Änderung zurück auf Einzelbilder |
| 4 Timeline | ✅ | mehrere Video-/Bild-/Audio-/Text-/Effekt-Spuren, Reihenfolge, Auswahl, Trimmen, Teilen, Duplizieren, Löschen (auch Ripple), Verschieben, Gruppen, Sperren, Sichtbarkeit, Zoom, Einrasten (Kanten, Marken), bildgenaue Zeiten, Undo/Redo | Mehrfachauswahl in der Oberfläche fehlt (API kann Gruppen) |
| 5 Clip-Transformer | ✅ | Position, Skalierung (auch getrennt x/y), Drehung, Zuschnitt, Deckkraft, Anker, Perspektive, Scherung, Spiegeln, Rückwärts, Tempo, Zeitabbildung, Kamera-Effekte, Unschärfe, Masken, Farbe – alles mit Keyframes | |
| 6 Effekt-Werkstatt (Re-Effect) | ✅ | beliebig viele Effekte je Clip, Parameter mit Keyframes, Reihenfolge, entfernen, duplizieren, kopieren/einfügen, als Preset, Effekt-Maske, Stärke (mix), auf andere Clips/ganzes Video | |
| 7 Effekt-Bibliothek | ✅ | 97 Effekte in 9 Gruppen (Farbe 28, Unschärfe 8, Leuchten 7, Verzerrung 13, Bewegung 11, Bild 11, Overlay 7, Layout 11, Turbulenz 1) | Sticker = eigene Formen (Stern, Herz, Funkeln …) oder eigene Bilder; keine fremden Grafiken |
| 8 Keyframes | ✅ | linear, hold, easeIn/Out/InOut, smooth, expo, back (Überschwingen), elastic, bounce, kubische Bezier, eigene Kurven (Punkte); Zahlen, Farben, Punktlisten. **Wie Video Star direkt im Bild:** ziehen = Position, Mausrad/2 Finger = Größe, Shift+ziehen/2 Finger drehen = Drehung; **Keyframe-Modus** setzt dabei Keyframes an der Abspielposition (`set_transform`, ein Undo-Schritt). **Keyframe-Leiste** unter der Vorschau: Keyframes des Clips als Rauten, ⟨◆ ◆⟩ springen, ◆+ Keyframe auf Position/Größe/Drehung (`keyframe_all`), ◆− alle Keyframes an der Stelle löschen (`delete_keyframes_at`), ⟲ zurücksetzen | Live-Vorschau beim Ziehen verschiebt das ganze Bild (genaues Bild nach dem Loslassen) |
| 9 Graph-Editor | ✅ | Kurve sehen, Punkte setzen/verschieben/löschen, Bezier-Griffe ziehen, Kurvenart wählen, kopieren/einfügen, als Preset speichern/anwenden | eigene Punkt-Kurven nur über die API (nicht in der Oberfläche zeichenbar) |
| 10 Bewegungsunschärfe | ✅ | Verschlusswinkel, Probenzahl (adaptiv nach Weg), echte Zeit-Proben der Transformation **und** des Bildinhalts, Vektor-Unschärfe aus optischem Fluss | Vektor-Unschärfe ist langsam (Export, nicht Vorschau) |
| 11 Motion Morph | 🟡 | Zwischenbilder per optischem Fluss (DIS, mit Verdeckungs-Prüfung; wo der Fluss in beide Richtungen unsicher ist, weiche Mischung statt Verformung) oder KI (RIFE v4.6), Morph-Übergang (die KI setzt ihn nur zwischen zwei Stellen derselben Aufnahme), Bildmischung | KI-Zwischenbilder nur im Export (zu langsam für Vorschau) |
| 12 Velocity & Time Mapper | ✅ | Zeitlupe, Zeitraffer, rückwärts, Standbild, Rampen, Geschwindigkeitskurven mit Keyframes, direkte Zeitabbildung, Zwischenbilder, Stottern | Ton bei Tempo-Kurven folgt wie ein Tonband (Tonhöhe ändert sich mit); bei festem Tempo bleibt die Tonhöhe |
| 13 Masken | ✅ | Kreis, Rechteck (rund), Vieleck, Freihand, Formen, linearer und radialer Verlauf, Person (KI-Freistellung, wenn Modell da); Lage, Größe, Drehung, Weichheit, Unschärfe, Deckkraft, umkehren, ausdehnen/schrumpfen, verrechnen; animierbar; auf Clips und auf Effekte | Personen-Maske braucht das RobustVideoMatting-Modell (STAREDIT_RVM); Freihand-Masken mit Finger/Maus direkt ins Vorschaubild zeichnen (✎, auch bei verschobenem/gedrehtem Clip lagerichtig) |
| 14 Ebenen-Compositing | ✅ | beliebig viele Ebenen mit eigener Transformation, Keyframes, Effekten, Masken, Deckkraft, Mischmodus; Gruppen, Reihenfolge, Sichtbarkeit, Sperre, Duplikat; Effekt-Ebenen (wirken auf alles darunter) | |
| 15 Mischmodi | ✅ | alle 15 geforderten + subtract, color dodge/burn, linear light (19) | |
| 16 Color Grading | ✅ | alle geforderten Regler, RGB- und Gesamtkurven, Farbräder (Lift/Gamma/Gain), .cube-LUTs, selektive Farbe, Farb-Isolierung, Teiltonung, Looks speichern/kopieren/anwenden | |
| 17 Übergänge | ✅ | 24: Schnitt, Überblenden, Ab-/Schwarz-/Weißblende, Blitz, Zoom rein/raus, Unschärfe, Drehung, Wischer (Whip), Schieben, Kante, Kreis, Formen (Stern, Herz …), Uhr, Jalousie, Wackeln, Glitch, RGB, Verzerren, Kacheln, Helligkeit, Verpixeln, Strecken, Morph; Dauer, Kurve, Lage | eigene Übergänge über Keyframes der Clips |
| 18 Layout-Effekte | ✅ | Raster, Multi-Raster, Kacheln, Spiegel, Kaleidoskop, Streifen, Vieleck, Waben, Rauten, Kreise, Spirale; Kachel-Animation (Pop, Drehen, Klappen, Einblenden, Schieben, Welle, Mischen) mit Versatz und Reihenfolge | |
| 19 Turbulenz-Labor | ✅ | Perlin, Simplex, Value-Noise; fBm, ridged, billow, turbulence; Stärke, Größe, Frequenz, Komplexität, Richtung, Entwicklung, Wandern, Verwirbeln, Wellen – alles animierbar | |
| 20 Text | ✅ | Schriftart, Größe, Fett, Laufweite, Ausrichtung, Farbe, Verlauf, Kontur, Schatten, Leuchten, Deckkraft, Drehung, Perspektive; 14 Animationen (fade, slide, drop, pop, scale, rotate, swing, bounce, reveal, typewriter, blur, tracking …) | Projektregel: Text nur, wenn der Nutzer ihn ausdrücklich will |
| 21 Audio | ✅ | mehrere Spuren, Trimmen, Teilen, Lautstärke (auch Keyframes), Ein-/Ausblenden, Tonhöhe, Tempo, rückwärts, Wellenform, Schlag-/BPM-Erkennung, Schlag-Marken, Schnitte auf Schläge ziehen | |
| 22 Presets | ✅ | Effekte, Stapel, Farblooks, Kurven, Animationen, Übergänge, Shake, Text, Layouts, Masken: speichern, laden, duplizieren, löschen, anwenden; eingebaute Presets. **QR-Codes**: jedes Preset als QR-Bild teilen (große Presets in mehreren Codes), QR-Fotos/Screenshots einlesen → Preset gespeichert und auf den gewählten Clip angewendet (`share_qr`, `import_qr`, eigener QR-Encoder `qr.py`) | Video-Star-QR-Codes enthalten nur eine Server-Nummer (z. B. `nN9Zfh5`), die Effektdaten liegen bei Video Star: nicht lesbar. Stattdessen Effekt in Video Star auf einen Testclip legen, Bildschirmaufnahme als Vorlage nachbauen |
| 23 Render-Engine | 🟡 | Dekodieren mit Puffer und Duplikat-Erkennung, nur sichtbarer Bildbereich, Compositing, Effekte, Masken, Keyframes, Bewegung, Grading, Audio-Mix; Vorschau = gleiche Logik in kleiner | **CPU** (keine Grafikkarte hier): 1080×1920 ca. 0,3-1 s je Bild und Prozess; Export parallel mit 4 Prozessen |
| 24 Export | ✅ | MP4/MOV, H.264/HEVC, 720p-4K, 24/25/30/50/60 fps, Bitrate oder Qualitätsstufe, Ton synchron, Fortschritt, Abbruch (Teildatei wird gelöscht), Fehlermeldungen; Teilprozesse frisch gestartet (kein Hängenbleiben), Lesepuffer nach Speicher begrenzt, bei Absturz eines Prozesses automatische Wiederholung mit weniger Prozessen | |
| 25 Speichern | ✅ | Autosave, Undo/Redo (200 Schritte), Wiederherstellung, Duplikat, Papierkorb, Versionen mit Notiz und Vergleich | |
| 26 Bedienung | 🟡 | Web-Oberfläche, auch am Handy nutzbar (Spalten untereinander, KI zuerst) | keine native iPhone-App (siehe Grenzen) |
| 27 Tests | ✅ | 92 automatische Tests mit künstlichen und echten Medien; dazu ein Zufallstest der Werkzeug-API (je Lauf ~1500 zufällige Aufrufe mit kaputten Eingaben, Rendern dazwischen): 0 Abstürze, 0 Bildfehler | Zufallstest: `python3 tests/fuzz_tools.py SEED AUFRUFE` |

## KI-Editor („AI Edit Studio“)

| Baustein | Stand | Umgesetzt | Grenzen |
|---|---|---|---|
| Agent | ✅ | Wunsch -> Analyse -> Plan -> Timeline -> Vorschau rendern -> messen -> selbst korrigieren (bis 2 Runden) -> Version mit Notizen | |
| Clip-Analyse | ✅ | Bildbereich (Leisten/iPhone-Aufnahmen, auch wenn am Ende Bedienleisten hineinragen), Bild-Brüche (Video wird kleiner, Bedienleiste: werden nicht verwendet), Überblendungen in der Quelle (z. B. TV-Kamerawechsel, 15 Bilder/s gemessen; schnelle Kopfdrehungen mit starker Bewegungsunschärfe werden teils mit ausgespart), **eingeblendete Schrift** (Untertitel, Namensleisten, Senderzeichen mit Lage und Zeit; LED-Wände, Haare und Muster zählen nicht), echte Bildrate, Helligkeit, Kontrast, Farbe, Schärfe, Rauschen, Bewegung (Person/Kamera), Wackeln, Gesichter (Lage/Größe), Szenen, Qualität, Eignung, beste Momente | **Wer** zu sehen ist, wird nicht am Gesicht erkannt (Projektregel, Datenschutz) – der Nutzer markiert es einmal |
| Musik-Analyse | ✅ | BPM, Schläge (auf Kick gelegt, Latenz ausgeglichen), Takt-Anfänge, Kick/Snare/Hi-Hat, Lautstärke, Abschnitte, Drops, Stille | Abschnittsnamen und Gesang sind Schätzungen |
| Vorlagen-Analyse | 🟡 | Schnitte, Szenenlängen, Übergangsarten, Zoom, Schwenk, Shake, Drehung, Tempo-Wechsel, Blitze, Schwarzbilder, S/W, Farbe, Vignette, Unschärfe, Gesichter, Schnitte auf Takt; alles mit „gemessen/geschätzt“ | an Vorlage 14 geprüft: 13 von 16 Schnitten gefunden, 6 Fehlalarme; Übergangsarten nur geschätzt |
| Regisseur | ✅ | Song-Ausschnitt um den Drop, Abschnitte mit Intensität (Wunsch des Nutzers hat Vorrang), Schnitte auf Schlägen (gewichtet), Clip-Auswahl (Qualität, Bewegung, Gesicht, Abwechslung, nie gleich hintereinander), Velocity (3 Rampenformen, Zeitlupe im ruhigen Teil), Kamera (Gesicht mittig, Dauer-Zoom, Zoom-Stöße, Shakes auf Akzenten), Ränder-Schutz, Schrift-Schutz (Ausschnitt und Zoom so, dass Untertitel außerhalb bleiben; Clips mit viel Schrift seltener), Übergänge je Schnitt, Akzent-Effekte im Budget, Coloring | |
| Sprachverständnis | ✅ | Deutsch/Englisch offline: Stile, Aspekte, mehr/weniger, Stärke, Bereiche (Anfang, Drop, Clip 3, Sekunde 5), Sperren, „nur …“; Unbekanntes wird gemeldet | Wortlisten – freie, ungewöhnliche Sätze besser mit Claude |
| Claude-Anbindung | 🟡 | freie Sätze -> dieselben Absichten (strukturierte Ausgabe, Ablehnungs-Fallback serverseitig aktiv) | braucht `pip install anthropic` und einen Zugang (ANTHROPIC_API_KEY); hier ohne Schlüssel nur mit nachgebauter Antwort getestet |
| Coloring | ✅ | Szenen angleichen (Lab), Haut geschützt, Look aus Stil, andere Looks auf Wunsch, Angleichung wird bei Farbsprüngen stufenweise stärker | |
| Qualitätsprüfung | ✅ | Schwarzbilder, Standbilder, Flackern, Ränder (exakt über die Geometrie), sichtbare Untertitel/Senderzeichen (Geometrie + Zeit), abgesoffene Schatten, schwarze Kanten, Wackeln, Ruckeln, Farbsprünge, Schnitte neben dem Takt, Überladung, Überschärfe, Ton-Länge/-Spitzen | misst technische Fehler, nicht Geschmack |
| Versionen | ✅ | jede KI-Änderung = neue Version mit Notizen und Prüfbericht; Bereichs-Änderungen lassen alle anderen Szenen unverändert (getestet) | |

## Vorlagen-Nachbau (Kernfunktion)

Ein Befehl: `python3 -m staredit make "Wunsch" --ref VORLAGE [TEIL2 …] --clips … --person NAME --out OUT.mp4`

| Baustein | Stand | Umgesetzt | Grenzen |
|---|---|---|---|
| Schnitte & Timing | ✅ | Schnitte der Vorlage bildgenau, auch versteckte hinter Schwarzbildern/Blitzen/geteilten Bildern; Länge, Ton (Original-Tonspur, ohne TikTok-Endkarte), Bildrate der Vorlage | Abschluss-Prüfung: 34 von 35 Schnitten ±1 Bild |
| Kamerabewegung | ✅ | je Bild gemessen (Zoom, Drehung, Verschiebung), Zittern geglättet, schnelle Übergangsbewegungen erhalten, echte Bewegungsunschärfe, nie Ränder (Bewegung wird sonst abgeschwächt), 60 fps flüssig | Bewegung an Schnitten im Mittel 70-85 % der Vorlage (Vergrößerung höchstens 1,3x) |
| Licht & Farbe | ✅ | Schwarzbilder, Blitze, Schwarz-Weiß je Bild; Szenenfarbe ruhig je Szene (kein Flackern); Filter der Vorlage, Lichter nicht ausgebrannt; fast farblose Vorlagen: Farbstich ganz übernommen (keine bunten Clip-Farben); `lift`/`spread` erlauben, dunkle Clips weiter an eine hellere Vorlage heranzuholen | Farbe wird auf die eigenen Clips übertragen, nicht 1:1 kopiert |
| Unschärfe | ✅ | je Bild und Richtung (Schwenk waagerecht/senkrecht), relativ zur Szene, auch in hellen verwischten Bildern | |
| Geteilte Bilder, Glitch | ✅ | schwarze Balken/Bildhälften, RGB-Versatz je Bild; Glitch-Übergänge Bild für Bild gemessen (`analysis/glitch.py`, zweiter Durchlauf): Streifen-Versatz (Zeilenversatz gegen das saubere Nachbarbild derselben Szene, jede Streifenkante muss eine neue harte Kante sein), Welle (Zickzack von Zeile zu Zeile), schwarze Teilung (ganze Zeilen schwarz) – auf die eigenen Clips mit denselben Zeilen übertragen; Schlieren (starke Einzelbild-Unschärfe) bleiben erhalten | weiße Flächen werden bewusst nicht als Balken gedeutet; senkrechtes Stauchen in Wellenbildern wird nicht nachgebaut |
| Keyframe-Erkennung | ✅ | gemessene Kamera einer Vorlage -> wenige Keyframes mit gemeinsamen Zeiten (wie ein Video-Star-Keyframe) und je Wert der passenden Kurve: linear, Ease In/Out, Expo, Überschwingen oder frei angepasste Bezier (`curvefit.py`, dynamische Programmierung über Kandidaten an Knicken der Geschwindigkeit). Im Nachbau halb so viele Keyframes bei gleicher Genauigkeit | |
| Bauplan | ✅ | `bauplan PID` / Werkzeug `blueprint` / Knopf „Bauplan“ / automatisch nach `make` (`*_bauplan.txt`): je Szene Kamera-Keyframes mit Kurven, Tempo, S/W; je Schnitt alle Bestandteile des Übergangs in Reihenfolge (Unschärfe-Art und Richtung, Blitz, Schwarzbild, Glitch, RGB-Split, Streifen, Echo, Kreisblende, Überblendung) mit Video-Star-Entsprechung; Effekte mitten in Szenen getrennt; Taktlage jedes Schnitts (Schlag, halbe Zählzeit …); unterscheidet Clipwechsel / Übergang im selben Clip, Effekt auf ganzem Clip / Teil / über mehrere Clips, gleichzeitige Ebenen, Aufbau (gemeinsam, nacheinander, überlappend), Zoom-Stöße und Wischer; Unsicheres markiert | |
| Render-Prüfung | ✅ | `pruefen PID [--fix]` / Werkzeug `verify_edit` / automatisch nach `make` (`*_pruefung.txt`): fertiges Video mit derselben Analyse messen, je Übergang und Bestandteil: fehlt, zu früh/spät, zu kurz/lang, zu schwach/stark, falsche Art/Richtung, zusätzlich; Clipwechsel fehlt bzw. Clip wechselt, wo die Vorlage im Clip bleibt (Regel 19); Kameraverlauf je Szene. `--fix`: Keyframes verschieben, Stärke anpassen, Ebenen einschalten, neu rendern, nur behalten wenn besser | Fehlt ein Bestandteil ganz und hat die Ebene ihn schon, wird nur gemeldet |
| Übergangs-Arten | ✅ | erkannt durch Vergleich mit dem nächsten scharfen Bild derselben Szene (Kantenenergie je Zelle und Richtung): **Wisch** (Richtung), **Zoom-Unschärfe** (Mittelpunkt), **Wirbel** (Drehung), **Spirale**, sonst weiche Unschärfe; Länge und weicher Anteil gemessen (`analysis/blurkind.py`, Wiedergabe `effects/smear.py`). **3D-Streifen** (Bild in N senkrechte Streifen, jeder kippt um seine Achse, dazwischen schwarz; `analysis/strips.py`, Effekt `ref_strips`). **Zoom-Echo** (vergrößerte Kopie über dem Bild, zieht sich zusammen; `analysis/echo.py`, Effekt `ref_echo`). Alles als Keyframes in den Ebenen, als Preset speicherbar und an anderen Schnitten einsetzbar (Bezeichnungen Wisch, Wirbel, Zoom-Unschärfe, Spirale, 3D-Streifen, Echo) | sehr stark verwischte Einzelbilder (nur noch Farbfleck) werden mit der Unschärfe-Stärke nachgebaut, nicht Pixel für Pixel |
| Überblendungen | ✅ | an Schnitten erkannt (Mischanteil wandert gleichmäßig), als Überblendung gleicher Länge nachgebaut | |
| Tempo / Velocity | 🟡 | je Szene aus der Bewegung der Person geschätzt (Zeitlupe, Rampen 0,6-1,4x) | Schätzung: das Original-Tempo der Vorlagen-Clips ist nicht messbar |
| Text/Logos der Vorlage | – | werden absichtlich nicht übernommen (Projektregel); Text nur auf ausdrücklichen Wunsch | |
| Bearbeitbares Projekt | ✅ | Nachbau als Ebenen mit Keyframes statt festem Filter: Kamera, Balken, Unschärfe, Glitch, Licht & Farbe je Szene/Bild; alles in der Timeline änderbar, eigene Effekte darüber/darunter; Clips tauschen ohne Verlust (`replace_media`, Oberfläche „Clip tauschen gegen …“); Bild gleich wie vorher (PSNR ≥ 55 dB am echten Projekt) | ca. 2000 Keyframes je 17 s (Kamera Bild für Bild gemessen); im Graph gut sichtbar, aber viele |
| Übergänge als Objekte | ✅ | Schnitt-Marken in der Timeline: Übergang Bild für Bild ansehen (Bewegung, Zoom, Drehung, Unschärfe, Glitch, Blitz), als Preset speichern, anderes Preset mit Stärke einsetzen (schreibt Keyframes, auf die vorhandene Bewegung gerechnet) | |
| Vergleich in der Oberfläche | ✅ | „Vergleich“: Vorlage und Edit nebeneinander, Bild für Bild, auch beim Abspielen | |
| Abgleich-Schleife (Lernen) | ✅ | `calibrate` / Knopf „Mit Vorlage abgleichen“ / automatisch in `make`: Helligkeit je Szene und Unschärfe gegen die Vorlage messen und nachstellen; Gelerntes startet den nächsten Nachbau (gelernt wird je Projekt der Gesamtwert, nicht nur die Nachbesserung) | Helligkeit am Testprojekt: ±4,5 → ±2,0 L in 2 Runden (1 min); abdunkeln nur bis +3 L (sonst dunkle, rotstichige Gesichter: dafür ist der Lichtkegel da); Kamera und Farbe werden noch nicht nachgeregelt |
| Effektbibliothek | ✅ | jeder Übergang einer Vorlage wird ein Preset (Wischer, Zoom-Stoß, Blitz, Schwarzbild, geteilt, Unschärfe, Glitch) und ist an jedem Schnitt anwendbar (Schnitt-Marke, `apply_transition`, `set_transition type=vorlage`); in KI-Edits ohne Vorlage auf Wunsch („mit meinen gelernten Übergängen“) | |
| Vergleichsprüfung | ✅ | `compare` und automatisch nach `make`: Schnitt-Timing, Bewegung je Schnitt, Flackern, Wackler, Unschärfe, Helligkeit je Szene, Ton-Versatz, Vergleichsbild | |
| Lange Vorlagen | ✅ | Analyse Bild für Bild (3 min: ca. 1,5 min Rechenzeit, unter 200 MB Speicher) | |
| Große Dateien | ✅ | Web-Oberfläche: Upload in 8-MB-Stücken, fortsetzbar, Fortschritt, direkt auf die Platte; `join`/`make --ref A B C` verbindet Teile | Die 30-MB-Grenze im Chat-Upload liegt nicht im Programm und lässt sich von hier nicht ändern: lange Vorlagen in Teilen schicken |

## Grenzen dieser Umgebung (ehrlich)

* **Keine native iPhone-App:** Hier gibt es kein Xcode, kein Swift für iOS und kein Metal. StarEdit läuft als Programm auf einem
  Rechner (Linux, macOS, Windows mit Python 3.10+ und ffmpeg) mit Web-Oberfläche; das iPhone kann sie im selben WLAN öffnen.
  In dieser Cloud-Sitzung bedient Claude StarEdit über den Chat.
* **Keine Grafikkarte:** Rendern läuft auf der CPU (numpy/OpenCV, parallel). Die Effekte sind als reine Bildfunktionen
  geschrieben, damit sie später als GPU-Shader (Metal/WebGL) umgesetzt werden können.
* **Fertige KI-Programme von GitHub** (ncnn-Varianten) wurden von der Sicherheitsprüfung blockiert; die KI-Modelle (RIFE,
  Real-ESRGAN) sind deshalb aus ihren Gewichten selbst nachgebaut (`edit-toolkit/ai`).

## Nächste Schritte (Vorschlag)

1. Vorschau flüssiger: Proxy-Dateien (kleine Kopien der Clips) und Bild-Cache für die Timeline-Wiedergabe.
2. GPU-Pfad: Effekte als Shader (WebGL in der Oberfläche oder Metal in einer späteren iOS-App).
3. Oberfläche: Mehrfachauswahl, Keyframes in der Timeline ziehen (Anzeige und Antippen gibt es).
3b. Abgleich erweitern: Kamerabewegung an Schnitten und Farbe (a/b) je Szene nachregeln; Kamera-Keyframes als Bezier-Kurven
    zusammenfassen (weniger, leichter änderbare Keys).
4. Vorlagen-Analyse genauer (Schnitt-Erkennung mit Fluss-Prüfung, Übergangsarten an Beispielen eichen).
4b. Kleine Senderzeichen in den Ecken (z. B. „MBC K-POP“) werden nur erkannt, wenn sie breit genug sind; sonst hält sie
    meist schon der gesichtszentrierte Hochformat-Ausschnitt fern. Eine Ecken-Maske aus vielen Bildern (wie bei
    `projects/hyunjin-videostar/logo_mask.npz`) wäre der nächste Schritt.
5. KI-Hochrechnen (Real-ESRGAN) als Option im Export der KI-Edits.
