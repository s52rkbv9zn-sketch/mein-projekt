"""Quellen fuer das harte S/W-Edit: Datei, Vorfilter (Videobereich, ggf. Drehung), sicherer Bereich ohne Logos/Schrift."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, '..', 'felix-sorinyx', 'media')
BASE = 'crop=2096:1180:230:0'

# name: (Datei, Vorfilter nach BASE, sicherer Bereich (x0, y0, x1, y1) in Koordinaten nach dem Vorfilter, Beschreibung)
SOURCES = {
    'blau':   ('clip7.mov',  'transpose=1', (0, 0, 1180, 2096), 'Nahaufnahme blau, weisses Top (hochkant)'),
    'rot':    ('clip7.mov',  '', (290, 0, 2096, 1180), 'rote Buehne, Weste'),
    'silber': ('clip13.mov', '', (0, 0, 1700, 1180), 'silberne Haare, dunkelblau, Nahaufnahme'),
    'boden':  ('clip13.mov', '', (0, 0, 2096, 936), 'Buehnenboden, Lampenraster, Mikro'),  # darunter YouTube-Fortschrittsbalken
    'handschuh': ('clip8.mov', '', (0, 0, 2096, 995), 'Konzert, Handschuhe, rote Spots'),
    'konzert2':  ('clip9.mov', '', (0, 0, 2096, 995), 'Konzert, pinkes Licht'),
    'show':   ('clip6.mov',  '', (290, 0, 2096, 1080), 'Musikshow, Lichtstrahlen, Tanz'),
    'mikro':  ('clip5.mov',  'transpose=1', (0, 80, 1180, 1950), 'Mikro-Nahaufnahme (hochkant)'),
}
# eingeblendete Schrift im sicheren Bereich, wird weggerechnet (x0, y0, x1, y1)
PATCHES = {
    'mikro': [(64, 926, 162, 1170)],
}


def vf(name):
    f, pre, _, _ = SOURCES[name]
    return BASE + (',' + pre if pre else '')


def path(name):
    return os.path.join(MEDIA, SOURCES[name][0])
