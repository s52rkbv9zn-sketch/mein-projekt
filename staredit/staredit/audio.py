"""Audio-Mix: alle Tonquellen (Audiospuren und, falls nicht stumm, der Ton der Videoclips) auf die Timeline legen.
Pro Clip: Trimmen, Tempo (konstant: Tonhöhe bleibt; Kurve: wie ein Band – Tonhöhe folgt), Tonhöhe (Halbtöne),
Rückwärts, Lautstärke (auch Keyframes), Ein-/Ausblenden. Am Ende ein Begrenzer gegen Übersteuern."""
import subprocess

import numpy as np

from . import anim, timemap
from .model import project_duration

SR = 48000


def _ffmpeg_audio(path, start, dur, sr=SR, filters=None):
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-ss', '%.6f' % max(0.0, start), '-t', '%.6f' % max(dur, 0.01), '-i', path, '-vn',
           '-ac', '2', '-ar', str(sr)]
    if filters:
        cmd += ['-af', filters]
    cmd += ['-f', 'f32le', '-']
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError('Ton nicht lesbar (%s): %s' % (path, r.stderr.decode('utf-8', 'replace')[-300:]))
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).copy()


def _process_buffer(x, filters, sr=SR):
    """numpy-Ton durch einen ffmpeg-Filter schicken (z. B. rubberband für Tonhöhe)"""
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-i', '-', '-af', filters,
           '-ac', '2', '-ar', str(sr), '-f', 'f32le', '-']
    r = subprocess.run(cmd, input=x.astype(np.float32).tobytes(), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError('Tonfilter %s: %s' % (filters, r.stderr.decode('utf-8', 'replace')[-300:]))
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).copy()


def _atempo_chain(v):
    parts = []
    while v > 2.0:
        parts.append('atempo=2.0')
        v /= 2.0
    while v < 0.5:
        parts.append('atempo=0.5')
        v /= 0.5
    parts.append('atempo=%.6f' % v)
    return ','.join(parts)


def clip_audio(project, clip, sr=SR):
    """Ton eines Clips als (n, 2) float32 in Timeline-Länge clip['dur'] (ohne Platzierung)"""
    media = project['media'][clip['media']]
    if not media.get('has_audio'):
        return None
    au = clip.get('audio', {})
    n_out = int(round(clip['dur'] * sr))
    if n_out <= 0:
        return None
    tm = clip.get('time', {})
    speed = tm.get('speed', 1.0)
    animated = anim.is_animated(speed) or tm.get('map') is not None
    a, b = timemap.needed_source(clip, media.get('duration') or None)
    if not animated and not tm.get('reverse') and abs(float(speed) - 1.0) < 1e-6:
        x = _ffmpeg_audio(media['path'], clip['src_in'], clip['dur'], sr)
    elif not animated and au.get('keep_pitch', True) and float(speed) > 0:
        x = _ffmpeg_audio(media['path'], a, b - a, sr, _atempo_chain(float(speed)))
        if tm.get('reverse'):
            x = x[::-1].copy()
    else:
        # Band-Verfahren: jede Ausgabeprobe liest die Quelle an der abgebildeten Zeit (Tonhöhe folgt dem Tempo)
        pad = 0.05
        src = _ffmpeg_audio(media['path'], max(0.0, a - pad), (b - a) + 2 * pad, sr)
        base = max(0.0, a - pad)
        ts = np.arange(0, clip['dur'] + 1.0 / 100, 1.0 / 100)
        st = np.array([timemap.src_time(clip, float(t), media.get('duration') or None) for t in ts])
        t_out = np.arange(n_out) / sr
        s_out = np.interp(t_out, ts, st)
        idx = (s_out - base) * sr
        i0 = np.clip(np.floor(idx).astype(np.int64), 0, max(len(src) - 2, 0))
        f = (idx - i0)[:, None]
        x = src[i0] * (1 - f) + src[np.minimum(i0 + 1, len(src) - 1)] * f
        sp = np.abs(np.gradient(s_out) * sr)
        x *= np.clip(sp / 0.05, 0, 1)[:, None]                         # Standbild = Stille statt Brummen
    pitch = float(au.get('pitch', 0.0) or 0.0)
    if abs(pitch) > 1e-3:
        x = _process_buffer(x, 'rubberband=pitch=%.6f' % (2.0 ** (pitch / 12.0)), sr)
    if len(x) < n_out:
        x = np.concatenate([x, np.zeros((n_out - len(x), 2), np.float32)])
    x = x[:n_out]
    # Lautstärke (Keyframes) und Blenden
    vol = au.get('volume', 1.0)
    if anim.is_animated(vol):
        ts = np.arange(0, clip['dur'] + 0.01, 0.01)
        env = np.interp(np.arange(n_out) / sr, ts, [float(anim.value(vol, float(t))) for t in ts]).astype(np.float32)
        x *= env[:, None]
    else:
        x *= float(vol)
    fi, fo = float(au.get('fade_in', 0.0) or 0.0), float(au.get('fade_out', 0.0) or 0.0)
    if fi > 0:
        k = min(n_out, int(fi * sr))
        x[:k] *= np.sin(np.linspace(0, np.pi / 2, k, dtype=np.float32))[:, None] ** 2
    if fo > 0:
        k = min(n_out, int(fo * sr))
        x[n_out - k:] *= np.cos(np.linspace(0, np.pi / 2, k, dtype=np.float32))[:, None] ** 2
    return x


def mix(project, sr=SR, duration=None):
    """gesamter Ton der Timeline als (n, 2) float32 und Bericht"""
    dur = project_duration(project) if duration is None else duration
    n = int(round(dur * sr))
    out = np.zeros((n, 2), np.float32)
    used = []
    for tr in project['tracks']:
        if tr.get('muted') or tr['kind'] not in ('audio', 'video'):
            continue
        for c in tr['clips']:
            if c.get('kind') != 'media' or c.get('audio', {}).get('mute') or not c.get('visible', True):
                continue
            med = project['media'].get(c['media'])
            if not med or not med.get('has_audio'):
                continue
            x = clip_audio(project, c, sr)
            if x is None:
                continue
            a = int(round(c['start'] * sr))
            b = min(n, a + len(x))
            if b > max(a, 0):
                out[max(a, 0):b] += x[max(0, -a):b - a]
                used.append(c['id'])
    peak = float(np.abs(out).max()) if n else 0.0
    if peak > 0.98:
        out *= 0.98 / peak                                              # Begrenzer (einfach, ohne Pumpen)
    return out, {'sources': used, 'peak_before_limiter': round(peak, 3), 'duration': dur}


def write_wav(path, x, sr=SR):
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-i', '-', '-c:a', 'pcm_s16le', path]
    r = subprocess.run(cmd, input=x.astype(np.float32).tobytes(), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError('WAV schreiben: ' + r.stderr.decode('utf-8', 'replace')[-300:])
    return path
