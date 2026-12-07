"""Sprachverständnis (offline, Deutsch und Englisch) für Edit-Wünsche und Änderungen.

Arbeitet mit Wortlisten und Mustern, nicht mit einem Sprachmodell: Es erkennt Stile, Aspekte (Zoom, Shake, Velocity,
Übergänge, Coloring …), Richtung (mehr/weniger), Stärke (etwas/sehr), Bereiche (Anfang, Drop, Clip 3, Sekunde 5–8)
und Sperren („lass den Schnitt“, „nur das Coloring“). Was es nicht versteht, meldet es zurück, statt zu raten.
Mit ANTHROPIC_API_KEY kann ai/llm.py dieselben Absichten aus freien Sätzen ableiten."""
import re
import unicodedata

STYLE_WORDS = {
    'smooth': ['smooth', 'flussig', 'fliessend', 'geschmeidig', 'sanft', 'weich', 'fluid', 'smoother'],
    'cinematic': ['cinematic', 'filmisch', 'kinoreif', 'kino', 'film look'],
    'dark': ['dunkel', 'dunkles', 'dunkle', 'dark', 'duster', 'moody'],
    'soft': ['soft', 'zart', 'gentle'],
    'dynamic': ['dynamisch', 'dynamischer', 'dynamic', 'lebendig', 'schwungvoll', 'energisch'],
    'aggressive': ['aggressiv', 'aggressiver', 'aggressive', 'heftig', 'brutal', 'hart'],
    'velocity': ['velocity', 'velo', 'speed ramp', 'speedramp', 'tempo-rampe'],
    'minimal': ['minimal', 'minimalistisch', 'schlicht', 'simpel', 'dezent', 'nicht uberladen', 'nicht zu viel', 'clean und schlicht'],
    'glow': ['glow', 'glowy', 'leuchtend', 'gluhen', 'strahlend', 'glanz'],
    'high_energy': ['high energy', 'high-energy', 'energiegeladen', 'hype', 'krass', 'power'],
    'dreamy': ['dreamy', 'vertraumt', 'traumhaft', 'traumerisch', 'dreamlike'],
    'clean': ['clean', 'hochwertig', 'professionell', 'professional', 'sauber', 'wie geleckt', 'high quality', 'qualitat'],
    'bw': ['schwarz-weiss', 'schwarzweiss', 'schwarz weiss', 's/w', 'black and white', 'b&w', 'monochrom'],
}

ASPECTS = {
    'zoom': ['zoom', 'zooms', 'ranzoomen', 'reinzoomen', 'zoomt'],
    'punch': ['zoom-stoss', 'zoomstoss', 'punch', 'zoom punch', 'impact zoom'],
    'shake': ['shake', 'shakes', 'wackeln', 'wackler', 'wackelt', 'shaky'],
    'motion_blur': ['motion blur', 'motionblur', 'bewegungsunscharfe', 'bewegungsunschaerfe', 'blur'],
    'velocity': ['velocity', 'speed ramp', 'tempo-rampe', 'velo'],
    'slowmo': ['slow motion', 'slowmo', 'slow-mo', 'zeitlupe'],
    'flash': ['flash', 'flashes', 'blitz', 'blitze', 'aufblitzen'],
    'transitions': ['ubergang', 'ubergange', 'transition', 'transitions', 'ubergangen'],
    'color': ['coloring', 'colour', 'color', 'farbe', 'farben', 'grading', 'look', 'cc', 'farbgebung', 'filter'],
    'brightness': ['heller', 'helligkeit', 'brighter', 'darker', 'dunkler'],
    'contrast': ['kontrast', 'contrast'],
    'saturation': ['sattigung', 'saturation', 'bunter', 'farbiger', 'blasser', 'satter'],
    'warmth': ['warmer', 'warm', 'kalter', 'kalt', 'cold', 'warmer look'],
    'sharpen': ['scharf', 'scharfer', 'sharp', 'sharper', 'scharfe', 'schaerfe'],
    'glow': ['glow', 'leuchten', 'gluhen'],
    'grain': ['grain', 'kornung', 'filmkorn', 'korn'],
    'rgb': ['rgb', 'glitch', 'chromatic', 'farbsaum'],
    'vignette': ['vignette', 'vignettierung'],
    'cuts': ['schnitt', 'schnitte', 'cuts', 'cut', 'schneiden', 'geschnitten'],
    'speed': ['schneller', 'langsamer', 'faster', 'slower', 'tempo', 'geschwindigkeit'],
    'effects': ['effekt', 'effekte', 'effects', 'fx'],
    'clips': ['clips', 'szenen', 'material', 'aufnahmen', 'andere clips', 'andere szenen'],
    'motion': ['bewegung', 'bewegungen', 'kamera', 'movement', 'movements', 'animation', 'animationen'],
    'drop': ['drop', 'beat drop', 'beatdrop'],
    'quality': ['hochwertiger', 'qualitat', 'quality', 'professioneller', 'besser aussehen', 'hochwertig', 'wie geleckt'],
    'overload': ['uberladen', 'zu viel', 'too much', 'zu voll', 'overloaded', 'zu hektisch', 'hektisch', 'chaotisch'],
    'reference': ['wie die referenz', 'wie die vorlage', 'like the reference', 'wie im vorbild', 'wie das vorbild', 'referenz', 'vorlage'],
    'intensity': ['dynamischer', 'ruhiger', 'aggressiver', 'smoother', 'intensiver', 'energischer', 'entspannter', 'calmer', 'more dynamic'],
}

MORE = ['mehr', 'starker', 'more', 'stronger', 'viel mehr', 'deutlich mehr', 'zu schwach', 'zu wenig', 'grosser', 'intensiver',
        'erhohen', 'verstarken', 'verstarke', 'plus']
LESS = ['weniger', 'schwacher', 'less', 'weaker', 'zu stark', 'zu viel', 'zu doll', 'zu krass', 'zu heftig', 'reduzieren', 'reduziere',
        'kleiner', 'kleinere', 'leichter', 'dezenter', 'abschwachen', 'runter']
NONE = ['keine', 'keinen', 'kein', 'ohne', 'no ', 'without', 'weg mit', 'entferne', 'entfernen', 'raus']
VERY = ['sehr', 'extrem', 'richtig', 'deutlich', 'viel', 'stark', 'really', 'very', 'super', 'mega', 'komplett']
BIT = ['etwas', 'leicht', 'bisschen', 'bissel', 'kleine', 'kleinen', 'wenig', 'dezent', 'slightly', 'a bit', 'little', 'small']
DISLIKE = ['gefallt mir nicht', 'nicht gut', 'schlecht', 'hasslich', 'passt nicht', "don't like", 'dont like', 'mag ich nicht', 'anders']

PART_START = ['am anfang', 'anfang', 'intro', 'erster teil', 'ersten teil', 'erste halfte', 'beginning', 'first part', 'zu beginn', 'start']
PART_END = ['zweiter teil', 'zweiten teil', 'zweite halfte', 'am ende', 'ende', 'schluss', 'second part', 'outro', 'zum schluss']
PART_DROP = ['beim drop', 'nach dem drop', 'ab dem drop', 'mit dem drop', 'im drop', 'den drop', 'der drop', 'drop']
PART_BUILD = ['vor dem drop', 'build', 'aufbau']

NUMBER_WORDS = {'ersten': 1, 'erste': 1, 'erster': 1, 'zweiten': 2, 'zweite': 2, 'zweiter': 2, 'dritten': 3, 'dritte': 3, 'dritter': 3,
                'vierten': 4, 'vierte': 4, 'vierter': 4, 'funften': 5, 'funfte': 5, 'funfter': 5, 'sechsten': 6, 'sechste': 6,
                'siebten': 7, 'siebte': 7, 'achten': 8, 'achte': 8, 'neunten': 9, 'zehnten': 10, 'letzten': -1, 'letzte': -1, 'letzter': -1}


def norm(text):
    t = unicodedata.normalize('NFKD', text.lower())
    t = ''.join(c for c in t if not unicodedata.combining(c))
    return t.replace('ß', 'ss')


def _has(t, words):
    """Wort (bei längeren Wörtern auch mit Endung, z. B. smooth -> smoothes) im Text?"""
    for w in words:
        tail = r'[a-z]{0,3}' if len(w) >= 4 and w[-1].isalpha() else ''
        if re.search(r'(?<![a-z])' + re.escape(w) + tail + r'(?![a-z])', t):
            return True
    return False


def _clauses(t):
    return [c.strip() for c in re.split(r'[.!?;\n]|,\s*(?:aber|dann|und dann|danach)\s|\s(?:aber|dann|danach|but|then)\s', t) if c.strip()]


def _amount(c):
    if _has(c, VERY):
        return 0.6
    if _has(c, BIT):
        return 0.2
    return 0.35


def _direction(c):
    if _has(c, NONE):
        return 'none'
    if _has(c, LESS):
        return -1
    if _has(c, MORE):
        return 1
    if _has(c, DISLIKE):
        return 'other'
    return 0


def parse_scope(c, n_shots=None):
    m = re.search(r'(?:clip|szene|shot|abschnitt)\s*(?:nr\.?\s*|nummer\s*)?(\d+)', c) or re.search(r'(\d+)\.\s*(?:clip|szene|shot)', c)
    if m:
        return {'type': 'shots', 'shots': [int(m.group(1))]}
    for w, k in NUMBER_WORDS.items():
        if re.search(r'(?<![a-z])' + w + r'\s+(?:clip|szene|shot)', c):
            return {'type': 'shots', 'shots': [k if k > 0 else (n_shots or 1)]}
    m = re.search(r'(?:von|ab|zwischen|from)?\s*(?:sekunde|sek\.?|s)?\s*(\d+(?:[.,]\d+)?)\s*(?:s|sek|sekunden|seconds)?\s*(?:bis|-|und|to)\s*'
                  r'(\d+(?:[.,]\d+)?)\s*(?:s|sek|sekunden|seconds)', c)
    if m:
        return {'type': 'time', 'from': float(m.group(1).replace(',', '.')), 'to': float(m.group(2).replace(',', '.'))}
    m = re.search(r'(?:bei|an|um|at)\s*(?:sekunde|sek\.?)?\s*(\d+(?:[.,]\d+)?)\s*(?:s|sek|sekunden|seconds)?(?![a-z])', c)
    if m and re.search(r'sek|sekunde|\d\s*s\b', c):
        t = float(m.group(1).replace(',', '.'))
        return {'type': 'time', 'from': max(0.0, t - 0.6), 'to': t + 0.6}
    if _has(c, PART_BUILD):
        return {'type': 'part', 'part': 'build'}
    if _has(c, PART_DROP):
        return {'type': 'part', 'part': 'drop'}
    if _has(c, PART_START):
        return {'type': 'part', 'part': 'start'}
    if _has(c, PART_END):
        return {'type': 'part', 'part': 'end'}
    return {'type': 'all'}


CUBE_WORDS = ['wurfel', 'cube', '3d', '3 d']           # 3D-Würfel-Übergänge (Video Star „3D“)

LIBRARY_WORDS = ['gelernte ubergange', 'gelernten ubergange', 'gelernten ubergangen', 'ubergange aus der bibliothek',
                 'ubergange aus der effektbibliothek', 'meine ubergange', 'meinen ubergangen', 'gespeicherte ubergange',
                 'gespeicherten ubergange', 'gespeicherten ubergangen', 'ubergange aus den vorlagen', 'ubergange aus meinen vorlagen',
                 'ubergange der vorlagen', 'wie in meinen vorlagen', 'learned transitions', 'saved transitions', 'my transitions']


def parse_prompt(text, known_persons=()):
    """Wunsch für ein neues Edit -> Stil-Gewichte, Einstellungen, Personen, Dauer, Format, Abschnitts-Hinweise"""
    t = norm(text)
    res = {'styles': {}, 'overrides': {}, 'persons': [], 'duration': None, 'size': None, 'sections': {}, 'understood': [], 'text': None,
           'notes': []}
    for name, words in STYLE_WORDS.items():
        if _has(t, words):
            res['styles'][name] = res['styles'].get(name, 0) + 1.0
            res['understood'].append('Stil: ' + name)
    if not res['styles']:
        res['styles'] = {'smooth': 0.6, 'dynamic': 0.4}
        res['notes'].append('kein Stil genannt: smooth mit etwas Dynamik')
    for p in known_persons:
        if re.search(r'(?<![a-z])' + re.escape(norm(p)) + r'(?![a-z])', t):
            res['persons'].append(p)
            res['understood'].append('Person: ' + p)
    m = re.search(r'(\d+(?:[.,]\d+)?)\s*(?:s|sek|sekunden|seconds|sec)(?![a-z])', t)
    if m:
        res['duration'] = float(m.group(1).replace(',', '.'))
        res['understood'].append('Länge: %.0f s' % res['duration'])
    if _has(t, ['tiktok', 'reels', 'reel', 'shorts', 'hochformat', '9:16', 'story']):
        res['size'] = (1080, 1920)
    elif _has(t, ['quadratisch', 'square', '1:1']):
        res['size'] = (1080, 1080)
    elif _has(t, ['querformat', '16:9', 'youtube', 'landscape']):
        res['size'] = (1920, 1080)
    if _has(t, LIBRARY_WORDS):
        res['library_transitions'] = True
        res['understood'].append('Übergänge aus der Effektbibliothek')
    ov = res['overrides']
    if _has(t, CUBE_WORDS) and not re.search(r'(ohne|kein\w*|no|without)\W+(?:\w+\W+){0,2}(wurfel|cube|3d)', t):
        ov['add_transitions'] = {'cube': 0.35}
        res['understood'].append('Übergänge: 3D-Würfel')
    for c in _clauses(t):
        d, amt = _direction(c), _amount(c)
        part = parse_scope(c)['part'] if parse_scope(c)['type'] == 'part' else None
        calm = _has(c, ['langsam', 'ruhig', 'smooth', 'soft', 'sanft', 'weich', 'slow', 'calm', 'entspannt'])
        hot = _has(c, ['dynamisch', 'dynamischer', 'schnell', 'schneller', 'aggressiv', 'energie', 'starker', 'heftig', 'fast', 'power', 'hype'])
        if part == 'start' and calm:
            res['sections']['start'] = 0.3
            res['understood'].append('Anfang ruhig')
        if part in ('drop', 'end') and hot:
            res['sections']['drop'] = 0.9
            res['understood'].append('ab dem Drop dynamischer')
        if part == 'start' and hot:
            res['sections']['start'] = 0.8
        if _has(c, ASPECTS['shake']):
            ov['shake'] = 0.0 if d == 'none' else 0.18 if amt <= 0.2 or _has(c, ['kleine', 'kleinen', 'leichte', 'leichten', 'dezente']) else 0.45 + 0.4 * (amt - 0.35)
            if d != 'none':
                ov['shake_density'] = 0.3 if ov['shake'] < 0.3 else 0.55
            res['understood'].append('Shake %.2f' % ov['shake'])
        if _has(c, ASPECTS['zoom']):
            ov['zoom'] = 0.0 if d == 'none' else 0.55 + (0.2 if amt > 0.5 else 0.0)
            if _has(c, ['smooth', 'weich', 'sanft', 'fliessend', 'flussig']):
                ov['smooth'] = max(ov.get('smooth', 0), 0.9)
            res['understood'].append('Zoom %.2f' % ov['zoom'])
        if _has(c, ASPECTS['velocity']):
            ov['velocity'] = 0.0 if d == 'none' else 0.75 + (0.2 if amt > 0.5 else 0.0)
            res['understood'].append('Velocity %.2f' % ov['velocity'])
        if _has(c, ASPECTS['motion_blur']):
            ov['motion_blur'] = 0.0 if d == 'none' else 0.85
            res['understood'].append('Bewegungsunschärfe %.2f' % ov['motion_blur'])
        if _has(c, ASPECTS['slowmo']):
            ov['slowmo'] = 0.0 if d == 'none' else 0.7
        if _has(c, ASPECTS['flash']):
            ov['flash'] = 0.0 if d == 'none' else 0.6
        if _has(c, ASPECTS['transitions']) and (_has(c, ['gut', 'gute', 'guten', 'richtig gute', 'smooth', 'flussig', 'clean', 'weich', 'schon']) or d == 1):
            ov['trans_density'] = max(ov.get('trans_density', 0), 0.65)
            ov['smooth'] = max(ov.get('smooth', 0), 0.85)
            res['understood'].append('gute Übergänge')
        if _has(c, ['scharf', 'scharfes', 'scharfe', 'sharp']):
            ov['sharpen'] = 0.75
            res['understood'].append('scharf')
        if _has(c, ['dunkel', 'dunkles', 'dunkle', 'dark']) and _has(c, ASPECTS['color'] + ['coloring', 'look']):
            ov['darkness'] = 0.55
            ov['look'] = 'Dunkel & scharf'                      # ausdrücklicher Farbwunsch entscheidet den Look
            res['understood'].append('Look: dunkel & scharf')
        if _has(c, ASPECTS['overload']) or _has(c, ['nicht uberladen', 'nicht zu viel']):
            ov['budget'] = 3
            ov['rgb'] = 0.0
            res['understood'].append('nicht überladen')
        if _has(c, ['text', 'schrift', 'caption']) and not _has(c, NONE):
            q = re.search(r'["„“](.+?)["“”]', text)
            if q:
                res['text'] = q.group(1)
                res['understood'].append('Text: ' + q.group(1))
    if re.search(r'(dunkl|dark)\w*\W+(?:\w+\W+){0,3}(coloring|look|farb\w*|color\w*|grading)', t):
        ov['darkness'] = max(ov.get('darkness', 0), 0.55)
        ov['look'] = 'Dunkel & scharf'                          # ausdrücklicher Farbwunsch entscheidet den Look
        if 'Look: dunkel & scharf' not in res['understood']:
            res['understood'].append('Look: dunkel & scharf')
    if res['styles'].get('smooth') and ov.get('trans_density', 0) >= 0.6:
        # gute, smoothe Übergänge: keine harten Effekt-Übergänge
        ov['transitions'] = {'zoom_in': 0.32, 'whip': 0.24, 'dissolve': 0.2, 'blur': 0.12, 'morph': 0.12}
    if 'start' in res['sections'] and 'drop' not in res['sections'] and res['sections']['start'] < 0.5:
        res['sections']['drop'] = 0.8
    return res


def parse_change(text, n_shots=None):
    """Änderungswunsch -> {'changes': [...], 'scope': ..., 'locks': [...], 'only': [...], 'unknown': bool}"""
    t = norm(text)
    out = {'changes': [], 'scope': parse_scope(t, n_shots), 'locks': [], 'only': [], 'understood': [], 'unknown': False}
    if _has(t, ['lass den schnitt', 'lass die schnitte', 'schnitt lassen', 'schnitte lassen', 'schnitt behalten', 'schnitte behalten',
                'keep the cut', 'keep the cuts', 'schnitt bleibt', 'gleichen schnitt']):
        out['locks'].append('cuts')
        out['understood'].append('Schnitte bleiben')
    if _has(t, ['lass die clips', 'gleichen clips', 'clips behalten', 'clips lassen', 'keep the clips']):
        out['locks'].append('clips')
    m = re.search(r'(?:nur|only|ausschliesslich)\s+(?:das|die|den|the)?\s*([a-z\-]+(?:\s[a-z\-]+)?)', t)
    if m:
        for asp, words in ASPECTS.items():
            if _has(m.group(1), words):
                out['only'].append(asp)
        if out['only']:
            out['understood'].append('nur: ' + ', '.join(out['only']))
    for c in _clauses(t) or [t]:
        d, amt = _direction(c), _amount(c)
        found = False
        sc = parse_scope(c, n_shots)
        if sc['type'] != 'all':
            out['scope'] = sc

        def add(aspect, delta=None, mode='scale', value=None, note=None):
            nonlocal found
            found = True
            out['changes'].append({'aspect': aspect, 'delta': delta, 'mode': mode, 'value': value})
            out['understood'].append(note or '%s %s' % (aspect, ('+' if (delta or 0) > 0 else '') + ('%.0f%%' % ((delta or 0) * 100) if delta else (mode if value is None else str(value)))))

        if _has(c, ASPECTS['reference']):
            add('reference', mode='reference', note='Stil der Vorlage übernehmen')
            continue
        if _has(c, ASPECTS['overload']) and d != 1:
            add('overload', -0.4, note='weniger überladen')
            continue
        if _has(c, ['drop']) and (_has(c, ['starker', 'stronger', 'krasser', 'mehr', 'harter', 'heftiger', 'zu schwach', 'intensiver', 'punch'])):
            add('drop', 0.5, note='Drop stärker')
            continue
        if _has(c, ASPECTS['quality']):
            add('quality', 0.5, note='hochwertiger')
        if _has(c, ['dynamischer', 'more dynamic', 'energischer', 'intensiver', 'aggressiver', 'lebendiger', 'mehr energie', 'action']):
            add('intensity', 0.6 if _has(c, ['aggressiver', 'deutlich', 'viel']) else 0.35, note='intensiver')
        elif _has(c, ['ruhiger', 'calmer', 'entspannter', 'chilliger', 'sanfter', 'weicher', 'smoother']) and not _has(c, ASPECTS['transitions']):
            add('intensity', -0.35, note='ruhiger')
        if _has(c, CUBE_WORDS):
            if d in (-1, 'none'):
                add('cube_transitions', -1.0, note='keine Würfel-Übergänge' if d == 'none' else 'weniger Würfel-Übergänge')
            else:
                add('cube_transitions', 0.5, note='mehr 3D-Würfel-Übergänge')
            continue
        if _has(c, ASPECTS['transitions']):
            if _has(c, ['flussiger', 'smoother', 'weicher', 'sanfter', 'flussig', 'smooth', 'cleaner', 'besser']):
                add('transitions_smooth', 0.5, note='Übergänge flüssiger')
            elif d == 1:
                add('transitions', 0.4, note='mehr Übergänge')
            elif d in (-1, 'none'):
                add('transitions', -0.6 if d == 'none' else -0.4, note='weniger Übergänge')
            elif d == 'other':
                add('transitions_other', mode='regenerate', note='andere Übergänge')
        for asp in ('zoom', 'punch', 'shake', 'motion_blur', 'velocity', 'slowmo', 'flash', 'glow', 'grain', 'rgb', 'vignette', 'sharpen', 'contrast'):
            if asp in ('glow', 'sharpen') and _has(c, ASPECTS['transitions']):
                continue
            if _has(c, ASPECTS[asp]):
                if asp == 'sharpen' and _has(c, ['unscharf', 'zu scharf']) is False and d == 0:
                    add(asp, 0.4)
                elif d == 'none':
                    add(asp, mode='set', value=0.0, note='%s aus' % asp)
                elif d == 'other':
                    add(asp + '_other', mode='regenerate', note='%s anders' % asp)
                elif d != 0:
                    add(asp, amt * (1 if d == 1 else -1) * (1.6 if asp == 'shake' and d == -1 else 1.0))
                else:
                    add(asp, amt)
        if _has(c, ASPECTS['color']) and not _has(c, ASPECTS['transitions']):
            if d == 'other' or _has(c, DISLIKE) or _has(c, ['andere', 'anderes', 'neues', 'different']):
                add('color_other', mode='regenerate', note='anderes Coloring')
            elif _has(c, ['dunkler', 'darker', 'dunkel']):
                add('darkness', 0.3)
            elif _has(c, ['heller', 'brighter']):
                add('darkness', -0.3)
            elif _has(c, ['warmer', 'warm']):
                add('warmth', 0.3, mode='add')
            elif _has(c, ['kalter', 'kalt', 'cold', 'cooler']):
                add('warmth', -0.3, mode='add')
            elif _has(c, ['schwarz-weiss', 'schwarzweiss', 'schwarz weiss', 's/w', 'black and white']):
                add('bw', mode='set', value=1.0)
            elif _has(c, ['bunter', 'farbiger', 'satter', 'kraftiger']):
                add('saturation', 0.3, mode='add')
            elif _has(c, ['blasser', 'entsattigt']):
                add('saturation', -0.3, mode='add')
            elif not found:
                add('color_other', mode='regenerate', note='anderes Coloring')
        else:
            if _has(c, ['dunkler', 'darker']):
                add('darkness', 0.3)
            elif _has(c, ['heller', 'brighter']):
                add('darkness', -0.3)
            if _has(c, ['warmer', 'warmere', 'warmeren']):
                add('warmth', 0.3, mode='add')
            elif _has(c, ['kalter', 'kaltere', 'cooler']):
                add('warmth', -0.3, mode='add')
            if _has(c, ['bunter', 'farbiger', 'satter']):
                add('saturation', 0.3, mode='add')
        if _has(c, ASPECTS['cuts']) and not out['locks']:
            if _has(c, ['mehr', 'schneller', 'ofter', 'more', 'faster', 'kurzer']):
                add('cuts', -0.4, note='schneller schneiden')
            elif _has(c, ['weniger', 'langsamer', 'seltener', 'less', 'slower', 'langer']):
                add('cuts', 0.5, note='langsamer schneiden')
        elif _has(c, ['schneller', 'faster']) and not found:
            add('speed', 0.4, note='schneller')
        elif _has(c, ['langsamer', 'slower']) and not found:
            add('speed', -0.4, note='langsamer')
        if _has(c, ASPECTS['clips']) and (d == 'other' or _has(c, ['andere', 'anderen', 'neue', 'different', 'tausch', 'wechsel'])):
            add('clips_other', mode='regenerate', note='andere Clips')
        if _has(c, ASPECTS['motion']) and (d == 'other' or _has(c, ['andere', 'verandere', 'andern', 'neue', 'change'])):
            add('motion_other', mode='regenerate', note='andere Bewegungen')
        if not found and _has(c, ['anders', 'andern', 'andere', 'verandere', 'change', 'neu', 'tausche', 'austauschen']) and out['scope']['type'] == 'shots':
            add('shot_other', mode='regenerate', note='diese Szene neu')
    if not out['changes']:
        out['unknown'] = True
    return out
