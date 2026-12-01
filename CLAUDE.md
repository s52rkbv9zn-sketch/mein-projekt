# Projekt: K-Pop-Fan-Edits (Video-Star-Stil)

Der Nutzer macht Fan-Edits (z. B. Felix / Stray Kids) und schickt Bildschirmaufnahmen der Clips,
Beispiel-Edits als Vorlage („Referenz“) und Wünsche. Claude baut die Edits hier in der Cloud mit
ffmpeg + Python (numpy, scipy, opencv-python-headless) und schickt die MP4 im Chat.
**Immer auf Deutsch antworten, einfach und ohne Fachchinesisch erklären.**

Wichtige Dateien:
* `docs/effekte-katalog.md`: alle Übergänge und Effekte der Referenz mit genauen Werten. **Vor jedem Edit lesen.**
* `edit-toolkit/`: CC-Filter (`look.py`), Teal-Look, Analyse-Werkzeuge (`analyse/`)
* `projects/felix-sorinyx/`: fertiges Projekt (Renderer v15, Szenenliste, gemessene Kamerakurve)
* `projects/felix-anzug/`: Felix-Edit nach Referenz 5 (Hochformat 3:4, Farbe/Schwarz-Weiß im Takt, Wische, Negativ-Kästchen; Hauptteil wiederholt sich)
* `projects/hyunjin-konzert/`: Hyunjin-Edit nach Referenz 4 (Konzert), abgeleitet aus `felix-konzert` (Szenen aus `skz-material`, Kennungen H2a–H6b)
* `projects/vorbild7/`: EIN Programm für mehrere Edits: `EDIT=hyunjin` (Referenz 7a, rotes Bühnen-Edit), `EDIT=felix` (Referenz 7b, Intro mit Felix in S/W nachgebaut statt Michael Jackson), `EDIT=spam` (Referenz 8, „Spam my phone“-Trend mit Hyunjin, harte Schnitte, ohne Text), `EDIT=spamfelix` (dasselbe mit Felix). Kann Intros aus dem Vorbild übernehmen (TikTok-Zeichen wegrechnen), Teile wiederholen und gemessene Effekte je Bild anwenden. Gute Vorlage für neue Edits.
* `projects/beggin/`: Lyric-Edit nach Referenz 9 („Beggin'“). Flackern aus dem Vorbild herausgerechnet, Schrift neu gesetzt (schmale Helvetica, jedes Wort an Lage/Animation angepasst: `make_masks.sh` → `fit_words.py` → `words_fit.json`, gezeichnet von `text_layer.py`), Hintergrund neu: alle 8 Mitglieder im Wechsel (`render.py`). Vorlage, wenn der Nutzer den Text eines Vorbilds behalten und nur den Hintergrund tauschen will.
* `projects/mymoon/`: „my moon“-Edit mit Hyunjin und Felix nach einem Lilien-TikTok (Bildschirmaufnahme). Schwarz-Weiß, Licht Bild für Bild aus der Vorlage (`light.json`), Text links neu gesetzt (`text_fit.json`), Personen im Lichtkegel statt der Blume. Dem Nutzer hat dieses Edit sehr gut gefallen: Schwarz-Weiß mit Lichtkegel und neu gesetzter Schrift ist ein guter Stil für ähnliche Wünsche.
* `projects/gta-hyunjin/`: GTA-VI-Edit nach Referenz 11, aus 5 Fotos des Nutzers (keine Clips). Ablauf: `clean_photos.py` (Wasserzeichen weg) → `matte.py` (KI-Freistellung) → `prep.py` mit `MATTE=…` (`figures.py`: sauberer Malstil, Seiten gespiegelt weiterführen; Palmen-Himmel) → `logo.py` → `analyse/measure.py` → `build_data.py` (`ref_data.json`) → `calibrate.py` (Gesichter je Rolle aufs Vorbild) → `render.py`. Vorlage, wenn der Nutzer Fotos statt Videos schickt.
* `projects/hyunjin-dior/`: Hyunjin-Edit nach der TikTok-Vorlage „Dior PFW“ (Bildschirmaufnahme). Farbblitze und Schärfe je Bild aus der Vorlage übernommen, Schnitt auf den Schlag bei 8,22 s, Ton aus der Vorlage, Wasserzeichen an festen Stellen entfernt. Ein Lauf: `python3 render.py OUT.mp4` (ca. 2 Minuten).
* `projects/hyunjin-videostar/`: Hyunjin-Edit nach der Vorlage „Video Star“ (a07d7d2d, quadratisch, Schnitte nur an den Szenenwechseln, Effekte auf dem Takt von 19,3 Bildern, Schwarz-/Unschärfe-Blitze, Schwarz-Weiß, Kreis-Übergänge). Übertragung je Bild gemessen (Helligkeit, Farbe, Schärfe, Kreis), beste Szenen aus den eigenen Clips, Ton aus der Vorlage. Ein Lauf: `python3 build.py OUT.mp4` (ca. 1,5 Minuten). Clips abwechselnd (jeder 2- bis 4-mal, nie zweimal hintereinander), Kamerazoom je Szene (`refzoom.py`), Unschärfe waagerecht/senkrecht getrennt, Streifen-Übergang, MTV-Zeichen in C und D per Maske entfernt (`logo_mask.npz`).
* `projects/hyunjin-fancammix/`: Hyunjin-Edit nach Vorlage 14 („Jungkook-GTA-Edit“, 754f8973, 20,7 s, quadratisch), aus **allen** Hyunjin-Quellen (hyunjin_01–06 aus `skz-material` plus die TikTok-Clips B, C, D und die Dior-Aufnahme M). 17 Szenen, der Hauptteil (167–322) wiederholt sich Bild für Bild (Versatz 157), danach Schleier, Weiß, Grau-Verlauf, Schwarz (die TikTok-Endkarte und der Jingle werden nicht übernommen). Bildgenau aus der Vorlage übertragen: Helligkeit, Schwarzbilder, Schwarz-Weiß-Blitze, weißer Schleier, Vorhang, Schwenk- und Tiefenunschärfe, Kamerazoom je Szene. Gesichter immer mittig. Ein Lauf: `python3 render.py OUT.mp4` (ca. 2 Minuten), prüfen mit `verify.py` (Messwerte, Streifen „Vorlage oben / Edit unten“) und `vergleichsbild.py` (Bild für den Nutzer). Auswahl der Ausschnitte: `plan.json`, bewertet mit `auswahl.py`. Gute Vorlage, wenn eine Vorlage viele verschiedene Szenen und Sonder-Übergänge hat und nur eine Person gezeigt werden soll.
* `projects/felix-drachen/`: Felix-Edit nach Referenz 6 (16:9, 27 Szenen, Ring-Bokeh, Strecken/Wölbung/Sanduhr). `calibrate.py` gleicht jede Unschärfe per Schärfe-Messung ans Vorbild an. **Unschärfe nie nach Augenmaß setzen.**

## Regeln des Nutzers (gelernt, bitte einhalten)

1. **Keine eigene Schrift / kein Text im Video.** Aus den Quellen alles wegschneiden, was nicht zur Person gehört: Untertitel, Übersetzungen, YouTube-Leisten, Sender-Logos, Wasserzeichen. Schrift auf der Person selbst (Kleidung) ist erlaubt. **Ausnahme:** Der Nutzer nennt den Text ausdrücklich (z. B. TikTok-Trend „STAYs, you have one job… / Like for Felix / Comment your bias“). Dann TikTok-Stil: TikTok Sans SemiBold (`edit-toolkit/TikTokSans-600.ttf`), weiß mit schwarzer Kontur. **Solche Trend-Videos schlicht halten** (Wunsch des Nutzers): keine Effekte (kein Zoom, keine Blitze, kein Pop-in, keine Zeitlupe), keine schnelle Folge aller Mitglieder, harte Schnitte auf dem Takt, Text steht ruhig, etwa 12 s. Vorlage: `projects/onejob/render_plain.py`.
2. **Intro = ein einziger Clip.** Die Effekte gehören in den Clip: Stotter-Sprünge im selben Clip, S/W-Flackern, Zoom-Stöße, Farbe weich ausblenden. Mehrere verschiedene Clips im Intro sind nicht gewollt.
3. **Übergänge 1:1 wie in der Referenz.** Nicht schätzen, sondern Bild für Bild messen und vergleichen (siehe Ablauf). Gewünscht: „flüssig, clean, smooth“.
4. **Schnitte exakt auf den Beat.** Schläge aus der Tonspur messen (`beats.py`). Schnittbild = floor(t × 30). In reinen Trommel-Passagen: jeder Schlag ein Schnitt, alle mit **demselben** sauberen Übergang hintereinander. **Aber nur, wenn die Vorlage so schneidet:** Die Vorlage entscheidet, welche Schläge Schnitte sind (Video Star: nur jeder zweite Takt, dazwischen nur Effekte). Die Schläge aus `beats.py` sind nicht automatisch Schnitte.
5. **Flüssigkeit kommt von der Kamerabewegung.** Jeder Clip zoomt durchgehend (2–5 % pro Bild), vor dem Schnitt schneller werdend. Keine Richtungs-Ruckler, keine gespiegelten Bildränder, kein hartes Stehenbleiben.
6. **Qualität ist wichtig.** CC-Filter verwenden, Zoom maximal ~1,4×, doppelte Bilder der Bildschirmaufnahmen entfernen, Export in hoher Qualität (siehe Katalog, Abschnitt 7).
7. **Keine Clips selbst von YouTube oder TikTok laden.** Der Nutzer liefert sie. Erlaubnis des Nutzers ändert daran nichts.
8. **Zeitlupe wie im Vorbild.** Bewegt sich die Person im Vorbild langsam, Felix ebenfalls verlangsamen: bevorzugt 60-fps-Quellen in halber Geschwindigkeit (echte Einzelbilder, keine erfundenen Zwischenbilder). Bewegung messen (`vergleich.py`, Median-Bildänderung) und mit dem Vorbild vergleichen.
9. **Die Person immer mittig.** Ausschnitt per Gesichtserkennung (`edit-toolkit/face_track.py`) führen: Gesicht waagerecht in der Mitte, Höhe und Größe wie im Vorbild. Ausschnitt nur im „sicheren Bereich“ ohne Einblendungen. Kleine Einblendungen am Rand notfalls wegrechnen (`cv2.inpaint`).
10. **Weiche Übergänge.** Unschärfe am Schnitt eher stärker als gedacht (am Bild abgleichen, nicht nur schätzen). Farben jeder Szene an die passende Vorbild-Szene angleichen (Lab-Mittelwert/Streuung), damit die Farbsprünge am Schnitt klein bleiben. Maß: größte Bildänderung am Schnitt ≈ Vorbild.
11. Wenn der Nutzer auf eine Stelle zeigt (Screenshot oder Sekunde), genau diese Stelle ändern und den Rest so lassen. Bei Unklarheit (welche Szene?) Szenen in der Antwort benennen.
12. **Schrift aus einem Vorbild übernehmen = neu setzen**, nicht aus dem Video ausschneiden. Ausgeschnittene Schrift war dem Nutzer zu ausgefranst. Schriftart bestimmen und jedes Wort an Lage, Größe und Animation anpassen. Vorlage: `projects/beggin/fit_words.py` und `text_layer.py`.
13. **Freigestellte Personen müssen sauber sein** (Feedback GTA-Edit: „unsauber, schneide alles präzise aus“). KI-Matte nehmen (`projects/gta-hyunjin/matte.py`, RobustVideoMatting über onnxruntime), Hintergrundfarbe am Rand entfernen, keine verwischten Körperverlängerungen und keine fleckigen Farbstufen. Fotos so auf Rollen verteilen, dass Bildränder außerhalb liegen. Nie Körperteile spiegeln oder dazumalen. Wenn die Fotos nicht reichen, um bessere bitten: Oberkörper bis zur Hüfte, Arme im Bild, ruhiger Hintergrund. Vor dem ganzen Video ein Vorschaubild der Ausschnitte schicken.
14. **Messwerte aus Gesichtserkennung nie roh als Bewegung nehmen** (Feedback: „wackelt viel zu doll“). Immer mit Ausgleichs-Spline glätten (Knoten alle ~9 Bilder, Größe ~24) und die Geschwindigkeitskurve prüfen. Zoom/Größenänderung des Vorbilds nie durch Randbedingungen (z. B. `max()`) festhalten, sonst „hängt“ das Bild (Feedback GTA-Anfang); Zoom per optischem Fluss gegen das Vorbild prüfen.
15. **Wasserzeichen an festen Stellen entfernen und prüfen**, nicht per Mustersuche (Feedback Dior-Edit: Logos wandern, die Suche findet sie nicht zuverlässig). Zum Prüfen Ausschnitte an den Stellen zeigen, nicht nur Kennzahlen.
16. **Effekte einer Vorlage übertragen**: Helligkeit, Farbe und Schärfe je Bild messen und umgekehrt auf die eigenen Clips anwenden. Die Helligkeit im Lab-Raum einstellen (RGB-Multiplikation verfehlt sie um ca. 13 Punkte). Schnitte nur an den Szenenwechseln der Vorlage setzen, nicht auf jeden Schlag (Video Star: 13 Schnitte, Effekte auf jedem Takt von 19,3 Bildern). Helligkeit und Schärfe von Vorlage und Edit immer mit derselben Messung vergleichen (Lab-Helligkeit über dieselben Zeilen). Nicht den Inhalt der Vorlage übernehmen (fremde Logos, Abspann, Namen), nur Effekte und Rhythmus.
17. **Clips abwechseln lassen** (Feedback Video Star: „variiere mit den Clips und nimm nicht immer die selbe“): Jeder Clip kommt mehrfach vor (bei 14 Szenen 2- bis 4-mal), nie derselbe Clip zweimal hintereinander. Quell-Logos (z. B. MTV oben rechts in den Clips C und D) mit einer aus vielen Bildern bestimmten Maske füllen, nicht nur helle Pixel suchen. Dunkle Clips mit Gamma aufhellen, nicht mit Verstärkung. Zoom, Unschärfe-Richtung und Sonderübergänge (Streifen) der Vorlage mitmessen, nicht nur Helligkeit, Farbe und Schärfe.

## Ablauf, der sich bewährt hat

1. **Medien:** Uploads liegen unter `/root/.claude/uploads/<session>/`. Für das Felix-Projekt ordnet `projects/felix-sorinyx/link_media.py` sie automatisch zu (über md5), für die anderen Mitglieder `projects/skz-material/link_media.py` (Liste mit Szenen: `projects/skz-material/manifest.json`).
   * **Wer ist drauf?** Personen nie am Gesicht bestimmen. Bei neuen Clips ein Übersichtsbild mit nummerierten Szenen (1a, 1b …) schicken und den Nutzer sagen lassen, wer drauf ist. Das dann in `manifest.json` eintragen.
   * Upload-Grenze des Nutzers: 30 MB, also etwa 12 s Bildschirmaufnahme pro Datei.
2. **Referenz zerlegen:**
   * Alle Bilder mit Zeitstempel ausgeben: `ffmpeg -i ref.mp4 -vf drawtext=...%{pts} -fps_mode passthrough f_%04d.png`
   * Raster zu je 10 Bildern pro Zeile ansehen, Schnitte und Effekte notieren.
   * Bildnummer im Edit = round(pts × 30); TikTok-Exporte beginnen oft bei 0,161 s.
3. **Messen:**
   * `analyse/kamera_profil.py`: Zoom, Drehung und Verschiebung pro Bild
   * `analyse/beats.py`: Schläge
   * bei Bedarf Helligkeit und Schärfe pro Bild
   * Feine Effekte (Shake, Wellen, Ränder) nur in Vergrößerungen von Bildausschnitten erkennbar, z. B. 6× horizontal am Bildrand.
4. **Bauen:** Renderer kopieren und anpassen (Pipeline siehe `projects/felix-sorinyx/render.py`):
   * pro Bild: Quelle holen, Kamera (Zoom/Drehung) mit Bewegungsunschärfe
   * dann Übergangseffekte
   * dann CC-Filter, dann Vignette
   * Ausgabe per Pipe an ffmpeg
5. **Prüfen vor dem Abschicken:**
   * `analyse/vergleich.py ref edit out/ <Schnittbilder>`: Streifen oben Referenz / unten Edit, plus Ruckel-Messung
   * Streifen ansehen und Schnitte gegen die Schläge prüfen
   * erst dann schicken
6. **Zwischenmeldungen:** Lange Renderläufe (3–5 min) im Hintergrund laufen lassen und dem Nutzer kurz sagen, was gerade passiert.

## Technische Fallstricke

* **Zeitachse:** ffmpeg füllt beim Dekodieren nach rawvideo ab t=0 auf. Deshalb mit `fps=30:start_time=0` dekodieren, dann ist Index = Bildnummer. Mit der Datei-Bildnummer (+5) gerechnet, liegt alles 5 Bilder daneben.
* **Bildschirmaufnahmen:**
  * iPhone-Aufnahmen sind 1180×2556, um 90° gedreht und 60 fps mit doppelten Bildern.
  * Videobereich bei Querformat-Quellen: `crop=2096:1180:230:0`.
  * Viele Aufnahmen haben denselben Dateinamen, deshalb über md5 oder Länge zuordnen.
* **ECC-Messung:** In verschwommenen Übergangsbildern ist sie unzuverlässig (cc < 0,8). Die Bewegung der Person verfälscht Drehung und Zoom; mit Hintergrund-Maske gegenprüfen.
* **Ränder:** `warpAffine` mit `BORDER_REFLECT_101` zeigt gespiegelte Ränder, sobald der Zoom unter die nötige Abdeckung fällt. Die Abdeckung bei Drehung θ beträgt cos θ + sin θ.
* **Ruckel-Check:** Ein Edit ist gut, wenn die Zahl der „ungleichmäßigen Stellen“ ≈ Referenz ist (Referenz-Edit: 5).
* **Übergänge prüfen:** Immer jeden Schnitt als Streifen „Vorbild oben / Edit unten“ (Bilder c−3 … c+4) ansehen, nicht nur Kennzahlen. Unschärfe mehrstufig messen (`projects/vorbild7/trans.py`). Die feinste Stufe allein hält Kompressionsrauschen für Schärfe. Keine Kasten-Wischunschärfe (Doppelbilder), sondern weiche Gauß-Unschärfe σx/σy. Einzelbild-Abdunklungen und -Blitze nie glätten. Auf Spezial-Übergänge achten (Spalt, Echo, Lichtstreifen, Wellen).
* **Ungleichmäßiger Bildtakt:** TV-Mitschnitte und bearbeitete Fancams liefern neue Bilder mal nach 17, 33 oder 67 ms. In Zeitlupe ruckelt das sichtbar („total wackelig“, Hyunjin-Edit Clip 7). Deshalb `slowmo.resample()` nehmen, nicht `double_rate`: Es liefert pro Ausgabebild genau ein Bild zur richtigen Zeit (echtes Bild oder Zwischenbild) und gleicht die Schärfe der Zwischenbilder an. Kontrolle je Szene über die Wechsel-Unruhe der Bildänderung (Mittelwert |Δd| / d, Vorbild ≈ 0,1–0,2). Bei schnellen Händen vor dem Gesicht einen ruhigeren Moment wählen. Bei 24-fps-Videos im 30-fps-Behälter ist jedes 5. Bild doppelt und `dedupe.unique_indices` lässt es stehen (Stocken): danach `real_frames()` aus `projects/hyunjin-fancammix/render.py` (wirft Bilder unter 8 % der typischen Änderung weg), dann `resample()`. Die Wechsel-Unruhe steigt auch durch Helligkeitsblitze, die man aus der Vorlage übernimmt: nur dort messen, wo die Helligkeit gleichmäßig ist.
* **Dunkle Vorlage-Szene, helle Quelle:** Gleichmäßiges Abdunkeln (Gamma/Verstärkung auf die mittlere Helligkeit) schwärzt das Gesicht und sättigt den Himmel violett. Besser **Lichtkegel um das Gesicht** (Hintergrund dunkel, Gesicht hell), bei sehr starkem Abdunkeln zusätzlich Gamma (`match_L` in `projects/hyunjin-fancammix/render.py`). Der Modus gilt je Szene, nicht je Bild (sonst flackert der Kegel). Farbstärke einer Szene höchstens 1,15-fach der eigenen anheben (sonst glühen Gesichter) und Lab in Gleitkomma rechnen.
* **Unschärfe der Vorlage übertragen:** Nicht die absolute Schärfe, sondern das Verhältnis zur Schärfe der Szene (die absolute Schärfe hängt vom Bildinhalt ab: dunkle Weitaufnahmen haben auch bei gleicher Unschärfe viel weniger Kantenstärke). Waagerecht viel stärker als senkrecht (Verhältnis ab 1,45) = Schwenk (σx, σy getrennt), sonst Tiefenunschärfe mit einer σ; deren Stärke über aufeinanderfolgende Bilder glätten.
* **ffmpeg `crop` bei YUV 4:2:0:** ungerade Breite/Höhe/Versatz werden stillschweigend abgerundet, die rohen Bilder haben dann ein anderes Maß als gerechnet („cannot reshape“). Maße gerade wählen.
