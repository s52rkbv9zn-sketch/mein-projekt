"""Editing-Stile als Zahlen. Der Regisseur liest nur diese Werte; Sprache, Vorlagen und Änderungswünsche verändern sie.

Werte (meist 0..1):
  energy          Grundintensität             shot_beats    Szenenlänge in Schlägen (ruhige Teile länger)
  zoom            Dauer-Zoom je Szene         punch         Zoom-Stöße auf Akzenten
  shake           Shake-Stärke                shake_density Anteil starker Schläge mit Shake
  velocity        Tempo-Rampen                slowmo        Zeitlupe in ruhigen Teilen
  motion_blur     Bewegungsunschärfe          smooth        weiche Kurven, längere Übergänge
  trans_density   Anteil Schnitte mit Übergang (Rest: harter Schnitt auf dem Takt)
  transitions     Gewichte je Übergangsart    flash         Blitze auf Drops/Akzenten
  glow, grain, vignette, sharpen, contrast, saturation, darkness, warmth, bw, rgb, light_leak
  budget          höchstens so viele verschiedene Effektarten
  look            Grund-Farblook (Preset-Name)
"""
import copy

BASE = {
    'energy': 0.5, 'shot_beats': 2.0, 'zoom': 0.5, 'punch': 0.3, 'shake': 0.25, 'shake_density': 0.35, 'velocity': 0.3,
    'slowmo': 0.3, 'motion_blur': 0.6, 'smooth': 0.6, 'trans_density': 0.5,
    'transitions': {'whip': 0.25, 'zoom_in': 0.25, 'dissolve': 0.15, 'flash': 0.1, 'blur': 0.1, 'spin': 0.05, 'morph': 0.1},
    'flash': 0.3, 'glow': 0.2, 'grain': 0.1, 'vignette': 0.3, 'sharpen': 0.4, 'contrast': 0.3, 'saturation': 0.0, 'darkness': 0.0,
    'warmth': 0.0, 'bw': 0.0, 'rgb': 0.0, 'light_leak': 0.0, 'budget': 4, 'look': 'Clean (wie geleckt)',
}

STYLES = {
    'smooth': {'smooth': 0.95, 'zoom': 0.55, 'punch': 0.15, 'shake': 0.08, 'shake_density': 0.15, 'motion_blur': 0.85, 'trans_density': 0.6,
               'transitions': {'zoom_in': 0.3, 'whip': 0.25, 'dissolve': 0.2, 'blur': 0.15, 'morph': 0.1}, 'flash': 0.15, 'shot_beats': 2.5},
    'cinematic': {'energy': 0.4, 'shot_beats': 4.0, 'zoom': 0.35, 'punch': 0.1, 'shake': 0.05, 'slowmo': 0.6, 'smooth': 0.9, 'grain': 0.45,
                  'vignette': 0.5, 'contrast': 0.35, 'transitions': {'dissolve': 0.4, 'blur': 0.3, 'zoom_in': 0.15, 'morph': 0.15},
                  'trans_density': 0.45, 'look': 'Cinematic Teal-Orange', 'flash': 0.05},
    'dark': {'darkness': 0.6, 'contrast': 0.45, 'sharpen': 0.7, 'vignette': 0.55, 'saturation': -0.15, 'look': 'Dunkel & scharf', 'glow': 0.1},
    'soft': {'energy': 0.35, 'smooth': 0.95, 'shake': 0.0, 'punch': 0.05, 'glow': 0.45, 'contrast': 0.0, 'sharpen': 0.15, 'shot_beats': 3.0,
             'transitions': {'dissolve': 0.45, 'blur': 0.35, 'morph': 0.2}, 'look': 'Soft Dreamy', 'flash': 0.05},
    'dynamic': {'energy': 0.75, 'shot_beats': 1.5, 'zoom': 0.65, 'punch': 0.5, 'shake': 0.4, 'shake_density': 0.5, 'velocity': 0.55,
                'trans_density': 0.65, 'transitions': {'whip': 0.35, 'zoom_in': 0.35, 'flash': 0.1, 'spin': 0.1, 'glitch': 0.1}, 'flash': 0.5},
    'aggressive': {'energy': 0.95, 'shot_beats': 1.0, 'zoom': 0.7, 'punch': 0.8, 'shake': 0.75, 'shake_density': 0.7, 'velocity': 0.6,
                   'smooth': 0.3, 'trans_density': 0.7, 'rgb': 0.6, 'contrast': 0.5, 'flash': 0.7,
                   'transitions': {'glitch': 0.3, 'whip': 0.25, 'zoom_in': 0.25, 'flash': 0.1, 'shake': 0.1}, 'budget': 6},
    'velocity': {'velocity': 0.95, 'slowmo': 0.6, 'motion_blur': 0.9, 'zoom': 0.6, 'smooth': 0.8, 'punch': 0.35,
                 'transitions': {'zoom_in': 0.35, 'whip': 0.35, 'morph': 0.15, 'blur': 0.15}},
    'minimal': {'shake': 0.0, 'punch': 0.05, 'flash': 0.0, 'glow': 0.0, 'grain': 0.0, 'rgb': 0.0, 'trans_density': 0.2, 'budget': 2,
                'transitions': {'dissolve': 0.6, 'zoom_in': 0.4}, 'vignette': 0.15, 'zoom': 0.35},
    'glow': {'glow': 0.8, 'light_leak': 0.3, 'look': 'Warmes Leuchten', 'sharpen': 0.25},
    'high_energy': {'energy': 1.0, 'shot_beats': 1.0, 'zoom': 0.75, 'punch': 0.7, 'shake': 0.6, 'shake_density': 0.6, 'velocity': 0.5,
                    'flash': 0.6, 'trans_density': 0.75, 'transitions': {'whip': 0.3, 'zoom_in': 0.3, 'flash': 0.15, 'glitch': 0.15, 'spin': 0.1}},
    'dreamy': {'energy': 0.3, 'smooth': 1.0, 'slowmo': 0.8, 'glow': 0.6, 'light_leak': 0.45, 'shake': 0.0, 'punch': 0.0, 'shot_beats': 4.0,
               'transitions': {'dissolve': 0.5, 'blur': 0.3, 'morph': 0.2}, 'look': 'Soft Dreamy', 'flash': 0.0},
    'clean': {'look': 'Clean (wie geleckt)', 'sharpen': 0.5, 'grain': 0.0},
    'bw': {'bw': 1.0, 'look': 'Schwarz-Weiß Kontrast'},
}


def blend_styles(weights, overrides=None):
    """Mischung mehrerer Stile (z. B. {'smooth': 1.0, 'dynamic': 0.6}) plus einzelne Werte"""
    s = copy.deepcopy(BASE)
    total = sum(w for w in weights.values() if w > 0)
    if total > 0:
        num = {}
        for name, w in weights.items():
            if w <= 0 or name not in STYLES:
                continue
            for k, v in STYLES[name].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    num.setdefault(k, []).append((v, w))
                elif k == 'transitions':
                    for t, tw in v.items():
                        num.setdefault('tr:' + t, []).append((tw, w))
                elif k == 'look' and w >= max(weights.values()):
                    s['look'] = v
        for k, vals in num.items():
            avg = sum(v * w for v, w in vals) / sum(w for _, w in vals)
            mix = min(1.0, sum(w for _, w in vals) / total)
            if k.startswith('tr:'):
                continue
            s[k] = s[k] * (1 - mix) + avg * mix if isinstance(s.get(k), (int, float)) else avg
        tr = {}
        for k, vals in num.items():
            if k.startswith('tr:'):
                tr[k[3:]] = sum(v * w for v, w in vals) / total
        if tr:
            s['transitions'] = tr
    for k, v in (overrides or {}).items():
        if k == 'add_transitions':                      # zusätzliche Übergangsarten (z. B. 3D-Würfel) zum Stil dazu
            tr = dict(s.get('transitions') or {})
            for t, w in v.items():
                tr[t] = tr.get(t, 0.0) + float(w) * (sum(tr.values()) or 1.0)
            s['transitions'] = tr
            s['trans_density'] = max(float(s.get('trans_density', 0.4)), 0.5)
            continue
        s[k] = v
    return clamp(s)


def clamp(s):
    for k, v in list(s.items()):
        if k in ('shot_beats',):
            s[k] = float(min(16.0, max(0.5, v)))
        elif k == 'budget':
            s[k] = int(min(10, max(1, round(v))))
        elif k in ('warmth', 'saturation'):
            s[k] = float(min(1.0, max(-1.0, v)))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            s[k] = float(min(1.0, max(0.0, v)))
    tot = sum(s['transitions'].values()) or 1.0
    s['transitions'] = {k: v / tot for k, v in s['transitions'].items() if v > 0}
    return s


def describe(s):
    """kurze deutsche Beschreibung für die Notizen"""
    parts = []
    lvl = lambda v: 'kaum' if v < 0.15 else 'wenig' if v < 0.4 else 'mittel' if v < 0.7 else 'viel'
    parts.append('Intensität %s' % lvl(s['energy']))
    parts.append('Zoom %s, Zoom-Stöße %s, Shake %s' % (lvl(s['zoom']), lvl(s['punch']), lvl(s['shake'])))
    parts.append('Velocity %s, Zeitlupe %s, Bewegungsunschärfe %s' % (lvl(s['velocity']), lvl(s['slowmo']), lvl(s['motion_blur'])))
    parts.append('Übergänge: %s' % ', '.join('%s %d%%' % (k, round(v * 100)) for k, v in sorted(s['transitions'].items(), key=lambda x: -x[1])))
    parts.append('Look: %s' % s['look'])
    return '; '.join(parts)
