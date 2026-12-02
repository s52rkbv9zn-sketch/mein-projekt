"""Gemeinsame Test-Hilfen: künstliche Testmedien (ffmpeg testsrc + Klick-Spur mit bekanntem Tempo) und echte Clips aus
dem Repository, falls vorhanden."""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
REAL = os.path.join(ROOT, '..', 'projects', 'skz-material', 'media')


def _ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *args], check=True)


@pytest.fixture(scope='session')
def media_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('media')
    # bewegtes Testbild mit Ton (Sinus), 30 fps, 4 s
    _ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=30:duration=4', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=4',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(d / 'clip_a.mp4'))
    # zweites Video ohne Ton, 60 fps, mit doppelten Bildern (wie Bildschirmaufnahmen): 30 echte Bilder/s
    _ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=480x854:rate=30:duration=3', '-vf', 'fps=60', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            str(d / 'clip_b_60fps.mp4'))
    # Bild mit Transparenz
    from PIL import Image, ImageDraw
    im = Image.new('RGBA', (300, 300), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((20, 20, 280, 280), fill=(255, 80, 160, 255))
    im.save(d / 'sticker.png')
    # Klick-Spur 120 BPM (Kick auf jedem Schlag, Hi-Hat dazwischen), 8 s, dann lauter Teil (Drop)
    sr = 44100
    n = sr * 8
    x = np.zeros(n, np.float32)
    t = np.arange(int(0.12 * sr)) / sr
    kick = (np.sin(2 * np.pi * 60 * t * np.exp(-t * 8)) * np.exp(-t * 18)).astype(np.float32)
    hat = (np.random.default_rng(0).standard_normal(int(0.03 * sr)) * np.exp(-np.arange(int(0.03 * sr)) / (0.005 * sr))).astype(np.float32) * 0.25
    for b in range(16):
        s = int((0.25 + b * 0.5) * sr)
        g = 0.5 if b < 8 else 1.0
        if s + len(kick) > n:
            break
        x[s:s + len(kick)] += kick * g
        h = s + int(0.25 * sr)
        if h + len(hat) < n:
            x[h:h + len(hat)] += hat * g
    x[int(4.5 * sr):] += (np.random.default_rng(1).standard_normal(n - int(4.5 * sr)) * 0.03).astype(np.float32)
    raw = d / 'beat.f32'
    raw.write_bytes(np.clip(x, -1, 1).astype(np.float32).tobytes())
    _ffmpeg('-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', str(raw), '-c:a', 'pcm_s16le', str(d / 'beat_120bpm.wav'))
    return d


@pytest.fixture
def lib(tmp_path):
    from staredit.library import Library
    return Library(str(tmp_path / 'lib'))


@pytest.fixture
def session(lib, media_dir):
    from staredit.tools import Session
    s = Session.new(lib, 'Test', 360, 640, 30)
    a = s.call('import_media', path=str(media_dir / 'clip_a.mp4'), person='A')['media']
    b = s.call('import_media', path=str(media_dir / 'clip_b_60fps.mp4'), person='B')['media']
    st = s.call('import_media', path=str(media_dir / 'sticker.png'))['media']
    song = s.call('import_media', path=str(media_dir / 'beat_120bpm.wav'))['media']
    s.ids = {'a': a, 'b': b, 'sticker': st, 'song': song, 'video': s.p['tracks'][0]['id'], 'music': s.p['tracks'][1]['id']}
    return s


def real_clip(name):
    p = os.path.join(REAL, name)
    return p if os.path.exists(p) else None
