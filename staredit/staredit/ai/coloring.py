"""KI-Coloring: Clips aneinander angleichen (Lab-Helligkeit, Kontrast, Farbstich; Hauttöne geschützt) und einen
Stil-Look für das ganze Video bauen (aus Presets plus Stilwerten). „Anderes Coloring“ wählt einen anderen passenden Look."""
import copy

import numpy as np

from ..effects import base as fxb
from ..presets import BUILTIN
from ..model import new_id

LOOK_ORDER = ['Clean (wie geleckt)', 'Dunkel & scharf', 'Cinematic Teal-Orange', 'Kaltes Blau', 'Warmes Leuchten', 'Soft Dreamy',
              'Vintage', 'Schwarz-Weiß Kontrast']


def shot_stats(analysis, src_in, src_out):
    """mittlere Lab-Werte eines Quellbereichs aus der Clip-Analyse"""
    segs = [s for s in analysis.get('segments', []) if s['end'] > src_in and s['start'] < src_out] or analysis.get('segments', [])
    if not segs:
        return {'L': 50.0, 'a': 0.0, 'b': 0.0, 'contrast': 20.0}
    smp = analysis.get('samples')
    L = None
    if smp:
        t = np.array(smp['t'])
        sel = (t >= src_in) & (t <= src_out)
        if sel.any():
            L = float(np.mean(np.array(smp['L'])[sel]))
    seg = max(segs, key=lambda s: min(s['end'], src_out) - max(s['start'], src_in))
    return {'L': L if L is not None else seg['L'], 'a': seg.get('a', 0.0), 'b': seg.get('b', 0.0), 'contrast': seg.get('contrast', 20.0)}


def match_params(stats_list, style, strength=0.9):
    """Parameter für color_match je Szene: alle Szenen auf ein gemeinsames Ziel (Median) ziehen.
    style['match_boost'] (von der Qualitätsprüfung erhöht) zieht stärker an das gemeinsame Ziel."""
    if not stats_list:
        return []
    boost = float(style.get('match_boost', 0))
    k_l, lim_l = min(0.95, 0.75 + 0.1 * boost), 14.0 + 6.0 * boost
    k_c, lim_c = min(0.95, 0.6 + 0.15 * boost), 8.0 + 4.0 * boost
    Ls = np.array([s['L'] for s in stats_list])
    As = np.array([s['a'] for s in stats_list])
    Bs = np.array([s['b'] for s in stats_list])
    Cs = np.array([s['contrast'] for s in stats_list])
    tL, tA, tB, tC = float(np.median(Ls)), float(np.median(As)), float(np.median(Bs)), float(np.median(Cs))
    tL = min(max(tL, 32.0), 62.0)
    out = []
    for s in stats_list:
        dl = tL - s['L']
        # dunkle Szenen über Versatz (wirkt wie Gamma in den Mitten) statt Verstärkung aufhellen, begrenzt
        out.append({'l_gain': float(np.clip(tC / max(s['contrast'], 1.0), 0.85, 1.2)), 'l_mean': float(s['L']),
                    'l_off': float(np.clip(dl * k_l, -lim_l, lim_l)), 'a_gain': 1.0, 'b_gain': 1.0,
                    'a_off': float(np.clip((tA - s['a']) * k_c, -lim_c, lim_c)), 'b_off': float(np.clip((tB - s['b']) * k_c, -lim_c, lim_c)),
                    'strength': min(1.0, strength + 0.05 * boost), 'protect_skin': 0.6})
    return out


def build_grade(style, variant=0):
    """Farblook für das ganze Video als Effekt-Liste"""
    look = style.get('look', 'Clean (wie geleckt)')
    if variant:
        order = [l for l in LOOK_ORDER if l != look]
        look = order[(variant - 1) % len(order)]
    effects = [dict(copy.deepcopy(e), id=new_id('e')) for e in BUILTIN['grade'].get(look, BUILTIN['grade']['Clean (wie geleckt)'])]

    def find(t):
        return next((e for e in effects if e['type'] == t), None)

    def ensure(t, **p):
        e = find(t)
        if e is None:
            e = dict(fxb.new_effect(t, **p))
            effects.append(e)
        else:
            e['params'].update(p)
        return e
    if style.get('darkness', 0) > 0.05 and look != 'Dunkel & scharf':
        ensure('exposure', stops=-0.5 * style['darkness'])
    sp = float(style.get('shadow_protect', 0.0))
    if sp > 0:                                            # von der Prüfung gesetzt: Tiefen nicht absaufen lassen
        b = find('blacks')
        if b is not None:
            b['params']['amount'] = float(b['params']['amount']) * (1 - sp)
        ensure('shadows', amount=round(0.12 + 0.25 * sp, 3))
    c = find('contrast')
    if c is not None:
        c['params']['amount'] = float(np.clip(c['params']['amount'] + 0.25 * (style.get('contrast', 0.3) - 0.3), -0.2, 0.6))
    elif style.get('contrast', 0.3) > 0.35:
        ensure('contrast', amount=0.25 * style['contrast'])
    sh = find('sharpen')
    if style.get('sharpen', 0.4) > 0.1:
        amt = 0.25 + 0.6 * style['sharpen']
        if sh is None:
            ensure('sharpen', amount=amt, radius=1.2)
        else:
            sh['params']['amount'] = amt
    elif sh is not None:
        effects.remove(sh)
    if abs(style.get('saturation', 0.0)) > 0.05:
        ensure('saturation', amount=0.4 * style['saturation'])
    if abs(style.get('warmth', 0.0)) > 0.05:
        ensure('temperature', amount=0.35 * style['warmth'])
    if style.get('bw', 0) > 0.5 and not find('black_white'):
        effects.insert(0, fxb.new_effect('black_white'))
    if style.get('glow', 0) > 0.3 and not find('glow') and not find('bloom'):
        ensure('glow', threshold=0.6, radius=30.0, intensity=0.25 + 0.5 * style['glow'])
    v = find('vignette')
    if style.get('vignette', 0) > 0.15:
        if v is None:
            ensure('vignette', amount=0.15 + 0.4 * style['vignette'], radius=0.8, softness=0.6)
        else:
            v['params']['amount'] = 0.15 + 0.4 * style['vignette']
    elif v is not None:
        effects.remove(v)
    g = find('film_grain')
    if style.get('grain', 0) > 0.2 and g is None:
        ensure('film_grain', amount=0.03 + 0.06 * style['grain'])
    elif style.get('grain', 0) <= 0.05 and g is not None:
        effects.remove(g)
    return look, effects
