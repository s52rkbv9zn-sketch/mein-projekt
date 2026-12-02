"""Bewegungs-Effekte. Kamera-Effekte (Shake, Zoom, Drehung, Schwenk, Pulsieren) liefern Änderungen der
Clip-Transformation und bekommen dadurch echte Bewegungsunschärfe. Zeit-Effekte (Bewegungsspuren, Bildmischung,
Vektor-Unschärfe, Stottern) wertet der Compositor aus; hier stehen nur ihr Schema und ihre Beschreibung."""
import math

from .base import register, P
from .. import noise


def _smooth_noise(t, freq, seed, ch):
    return float(noise.perlin3(t * freq, 0.37 * ch + 0.11, seed * 0.173 + 0.5, int(seed) + ch))


@register('shake', 'Wackeln (Shake)', 'motion', kind='transform', params=[
    P('amplitude', 18.0, 0.0, 400.0, 'Stärke', unit='px'), P('rotation', 1.5, 0.0, 45.0, 'Drehung', unit='°'),
    P('frequency', 9.0, 0.2, 40.0, 'Frequenz', unit='Hz'), P('zoom', 1.06, 1.0, 1.6, 'Zoom (gegen Ränder)'),
    P('style', 'smooth', label='Art', choices=['smooth', 'jitter', 'impact']), P('seed', 1, 0, 9999, 'Zufall')],
    desc='Kamera-Wackeln; Stärke per Keyframes auf den Takt legen (der KI-Regisseur macht das automatisch)')
def shake(p, ctx):
    t = ctx.get('t', 0.0)
    amp = p['amplitude']
    if amp <= 0 and p['rotation'] <= 0:
        return {}
    W, H = ctx.get('W_out', 1080), ctx.get('H_out', 1920)
    s = int(p['seed'])
    f = p['frequency']
    if p['style'] == 'jitter':
        k = int(t * f)
        nx, ny, nr = (noise.hash01(s, k, c) * 2 - 1 for c in range(3))
    elif p['style'] == 'impact':
        # gedämpfte Schwingung (Aufprall) – Einsatz über Keyframes der Stärke
        nx = math.sin(2 * math.pi * f * t) * _smooth_noise(t, 1.0, s, 0)
        ny = math.cos(2 * math.pi * f * 1.3 * t) * _smooth_noise(t, 1.0, s, 1)
        nr = math.sin(2 * math.pi * f * 0.7 * t + 1.0)
    else:
        nx, ny, nr = (_smooth_noise(t, f, s, c) * 1.6 for c in range(3))
    return {'dx': nx * amp / W, 'dy': ny * amp / H, 'rot': nr * p['rotation'], 'scale': p['zoom']}


@register('zoom', 'Zoom', 'motion', kind='transform', params=[P('scale', 1.15, 0.1, 10.0, 'Zoom')],
          desc='zusätzlicher Zoom (mit Keyframes für Zoom-Stöße)')
def zoom(p, ctx):
    return {'scale': p['scale']}


@register('rotate', 'Drehung', 'motion', kind='transform', params=[P('angle', 0.0, -3600.0, 3600.0, 'Winkel', unit='°')])
def rotate(p, ctx):
    return {'rot': p['angle']}


@register('pan', 'Schwenk', 'motion', kind='transform', params=[P('x', 0.0, -2.0, 2.0, 'waagerecht (Bildbreiten)'), P('y', 0.0, -2.0, 2.0, 'senkrecht (Bildhöhen)')])
def pan(p, ctx):
    return {'dx': p['x'], 'dy': p['y']}


@register('pulse', 'Pulsieren', 'motion', kind='transform', params=[
    P('amount', 0.06, 0.0, 1.0, 'Stärke'), P('bpm', 120.0, 20.0, 300.0, 'Tempo (BPM)'), P('sharpness', 0.7, 0.0, 1.0, 'Härte')],
    desc='Zoom-Puls im Takt')
def pulse(p, ctx):
    t = ctx.get('t', 0.0)
    ph = (t * p['bpm'] / 60.0) % 1.0
    k = 2 + 10 * p['sharpness']
    return {'scale': 1.0 + p['amount'] * math.exp(-k * ph)}


@register('motion_trails', 'Bewegungsspuren (Echo)', 'motion', kind='temporal', params=[
    P('count', 4, 1, 8, 'Anzahl'), P('interval', 2, 1, 12, 'Abstand (Bilder)'), P('decay', 0.55, 0.05, 0.95, 'Abklingen'),
    P('mode', 'screen', label='Mischung', choices=['normal', 'screen', 'add', 'lighten'])],
    desc='frühere Bilder des Clips halbdurchsichtig dahinter')
def motion_trails(*a):
    return None


@register('frame_blend', 'Bildmischung', 'motion', kind='temporal', params=[
    P('frames', 3, 2, 12, 'Bilder'), P('spread', 1.0, 0.25, 4.0, 'Spanne (Bilder)')],
    desc='mittelt benachbarte Quellbilder (weiche Zeitlupe, Traumeffekt)')
def frame_blend(*a):
    return None


@register('vector_blur', 'Vektor-Bewegungsunschärfe', 'motion', kind='temporal', params=[
    P('strength', 0.5, 0.0, 2.0, 'Verschlussanteil'), P('samples', 8, 2, 24, 'Proben')],
    desc='Bewegungsunschärfe aus dem optischen Fluss der Quelle (Bewegung im Bild, nicht nur Kamera)')
def vector_blur(*a):
    return None


@register('stutter', 'Stottern / Strobe', 'motion', kind='temporal', params=[
    P('hold', 3, 1, 30, 'Bilder halten'), P('rate', 0.0, 0.0, 30.0, 'oder: Bilder pro Sekunde')],
    desc='hält Bilder (abgehackte Bewegung, Video-Star-„Stutter“-Look)')
def stutter(*a):
    return None


@register('freeze', 'Standbild', 'motion', kind='temporal', params=[P('at', 0.0, 0.0, 600.0, 'ab Clip-Sekunde'), P('length', 0.5, 0.0, 600.0, 'Dauer', unit='s')],
          desc='friert das Bild ein (Zeit läuft danach weiter)')
def freeze(*a):
    return None
