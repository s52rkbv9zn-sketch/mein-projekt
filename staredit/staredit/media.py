"""Medien: Eigenschaften lesen, Bilder dekodieren (mit Puffer und Zwischenbildern), Audio, Vorschaubilder, Wellenform."""
import collections
import fractions
import hashlib
import json
import math
import os
import subprocess
import threading

import numpy as np
import cv2

VIDEO_EXT = {'.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi', '.mts', '.3gp'}
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff', '.heic'}
AUDIO_EXT = {'.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.aiff', '.aif'}


class MediaError(Exception):
    pass


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode != 0:
        raise MediaError('%s: %s' % (cmd[0], r.stderr.decode('utf-8', 'replace').strip()[-400:]))
    return r.stdout


def fingerprint(path):
    """schneller Fingerabdruck (Größe + Anfang + Ende), für Analyse-Caches"""
    st = os.stat(path)
    h = hashlib.md5(str(st.st_size).encode())
    with open(path, 'rb') as f:
        h.update(f.read(2 << 20))
        if st.st_size > 4 << 20:
            f.seek(-(2 << 20), 2)
            h.update(f.read())
    return h.hexdigest()


def probe(path):
    """Eigenschaften eines Mediums (Video, Bild oder Audio)"""
    if not os.path.exists(path):
        raise MediaError('Datei fehlt: %s' % path)
    ext = os.path.splitext(path)[1].lower()
    out = _run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path])
    info = json.loads(out)
    vs = [s for s in info.get('streams', []) if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')]
    aus = [s for s in info.get('streams', []) if s.get('codec_type') == 'audio']
    fmt = info.get('format', {})
    d = {'path': os.path.abspath(path), 'name': os.path.basename(path), 'size_bytes': int(fmt.get('size', 0) or 0),
         'has_audio': bool(aus), 'duration': float(fmt.get('duration', 0) or 0)}
    if aus:
        d['audio_sr'] = int(aus[0].get('sample_rate', 44100) or 44100)
        d['audio_ch'] = int(aus[0].get('channels', 2) or 2)
    if vs and (ext in IMAGE_EXT or vs[0].get('codec_name') in ('mjpeg', 'png', 'webp', 'bmp', 'tiff') and d['duration'] < 0.5):
        img = load_image(path)
        d.update(kind='image', width=img.shape[1], height=img.shape[0], fps=0.0, duration=0.0, has_alpha=img.shape[2] == 4)
        return d
    if vs:
        v = vs[0]
        w, h = int(v['width']), int(v['height'])
        rot = 0
        for sd in v.get('side_data_list', []) or []:
            if 'rotation' in sd:
                rot = int(round(float(sd['rotation'])))
        if 'rotate' in v.get('tags', {}):
            rot = int(v['tags']['rotate'])
        if abs(rot) % 180 == 90:
            w, h = h, w
        fr = v.get('avg_frame_rate') or v.get('r_frame_rate') or '30/1'
        try:
            fps = float(fractions.Fraction(fr)) if fr not in ('0/0', '0/1') else 30.0
        except (ValueError, ZeroDivisionError):
            fps = 30.0
        rfr = v.get('r_frame_rate', fr)
        try:
            rfps = float(fractions.Fraction(rfr))
        except (ValueError, ZeroDivisionError):
            rfps = fps
        if rfps > 0 and abs(rfps - round(rfps)) < 0.02 and abs(fps - rfps) / rfps < 0.1:
            fps = rfps
        dur = float(v.get('duration', d['duration']) or d['duration'])
        d.update(kind='video', width=w, height=h, fps=round(fps, 3), duration=dur, rotation=rot,
                 codec=v.get('codec_name'), nb_frames=int(v.get('nb_frames', 0) or 0))
        return d
    if aus:
        d.update(kind='audio', width=0, height=0, fps=0.0)
        return d
    raise MediaError('kein Bild/Ton gefunden: %s' % path)


def load_image(path):
    """Bild als uint8 RGB oder RGBA (EXIF-Drehung beachtet)"""
    from PIL import Image, ImageOps
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        if im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info):
            return np.array(im.convert('RGBA'))
        return np.array(im.convert('RGB'))
    except Exception:
        out = _run(['ffmpeg', '-v', 'error', '-i', path, '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'])
        arr = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise MediaError('Bild nicht lesbar: %s' % path)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return arr


def load_audio(path, sr=44100, channels=2, start=None, dur=None):
    """Audio als float32 (n, channels) im Bereich -1..1"""
    cmd = ['ffmpeg', '-v', 'error']
    if start:
        cmd += ['-ss', '%.4f' % start]
    cmd += ['-i', path]
    if dur:
        cmd += ['-t', '%.4f' % dur]
    cmd += ['-vn', '-ac', str(channels), '-ar', str(sr), '-f', 'f32le', '-']
    raw = _run(cmd)
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def thumbnail(path, t=0.0, max_side=320, media=None):
    """Vorschaubild als JPEG-Bytes"""
    info = media or probe(path)
    if info['kind'] == 'image':
        img = load_image(path)[..., :3]
    elif info['kind'] == 'video':
        t = min(max(t, 0.0), max(info['duration'] - 0.05, 0.0))
        out = _run(['ffmpeg', '-v', 'error', '-ss', '%.3f' % t, '-i', path, '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'])
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        wf = waveform(path, 160)
        img = np.full((90, 160, 3), 24, np.uint8)
        for x, (lo, hi) in enumerate(wf):
            cv2.line(img, (x, int(45 - hi * 40)), (x, int(45 - lo * 40)), (120, 200, 255), 1)
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes()


def waveform(path, n=800, start=None, dur=None):
    """n Paare (min, max) für die Wellenform-Anzeige"""
    x = load_audio(path, sr=8000, channels=1, start=start, dur=dur)[:, 0]
    if len(x) == 0:
        return [[0.0, 0.0]] * n
    edges = np.linspace(0, len(x), n + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = x[a:max(b, a + 1)]
        out.append([float(seg.min()), float(seg.max())])
    return out


# ------------------------------------------------------------------------------------------ Dekodieren
def decode_size(info, crop, max_w, max_h):
    """Dekodiergröße: so groß wie nötig (max_w x max_h deckt die Ausgabe), nie größer als die Quelle"""
    sw, sh = (crop[2], crop[3]) if crop else (info['width'], info['height'])
    s = min(1.0, max(max_w / sw, max_h / sh))
    w, h = max(2, int(round(sw * s / 2)) * 2), max(2, int(round(sh * s / 2)) * 2)
    return w, h


class VideoReader:
    """Liest Bilder einer Videodatei in fester Größe. Sequenzielles Lesen über eine ffmpeg-Pipe, Sprünge starten
    ffmpeg neu. Optional werden doppelte Bilder (Bildschirmaufnahmen) erkannt und beim Interpolieren übersprungen."""

    def __init__(self, path, size, crop=None, fps=None, info=None, dedupe=True, max_buffer=96):
        self.info = info or probe(path)
        self.path = path
        self.w, self.h = size
        self.crop = crop
        self.fps = float(fps or self.info['fps'] or 30.0)
        self.n = max(1, int(round(self.info['duration'] * self.fps)))
        self.buf = collections.OrderedDict()
        # Puffer nach Speicher begrenzen (ca. 200 MB je Clip), nicht nur nach Bildzahl
        self.max_buffer = int(max(6, min(max_buffer, 200e6 / max(1, self.w * self.h * 3))))
        self.proc = None
        self.pos = 0
        self.dedupe = dedupe
        self.dup = {}              # Index -> Index des ersten gleichen Bildes
        self._small_prev = None
        self._lock = threading.Lock()
        self._flow_cache = collections.OrderedDict()

    # --- ffmpeg
    def _start(self, i):
        self.close()
        t = max(0.0, i / self.fps)
        vf = []
        if self.crop:
            x, y, w, h = [int(v) for v in self.crop]
            vf.append('crop=%d:%d:%d:%d' % (w - w % 2, h - h % 2, x - x % 2, y - y % 2))
        vf.append('scale=%d:%d:flags=area' % (self.w, self.h))
        vf.append('fps=%s' % repr(self.fps))
        cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-ss', '%.6f' % t, '-i', self.path, '-an', '-vf', ','.join(vf),
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.w * self.h * 3 * 4)
        self.pos = int(round(t * self.fps))
        self._small_prev = None

    def close(self):
        if self.proc:
            try:
                self.proc.stdout.close()
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None

    def __del__(self):
        self.close()

    def _read_one(self):
        nbytes = self.w * self.h * 3
        data = self.proc.stdout.read(nbytes)
        if len(data) < nbytes:
            return None
        return np.frombuffer(data, np.uint8).reshape(self.h, self.w, 3)

    def _store(self, i, fr):
        self.buf[i] = fr
        self.buf.move_to_end(i)
        while len(self.buf) > self.max_buffer:
            self.buf.popitem(last=False)
        if self.dedupe:
            small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            if self._small_prev is not None:
                prev_i, prev_small = self._small_prev
                if prev_i == i - 1 and np.abs(small - prev_small).mean() < 0.35:
                    self.dup[i] = self.dup.get(prev_i, prev_i)
                    self._small_prev = (i, prev_small)
                    return
            self._small_prev = (i, small)

    def frame(self, i):
        """Bild Nummer i (uint8 RGB, wird geklemmt)"""
        i = int(min(max(i, 0), self.n - 1))
        with self._lock:
            if i in self.buf:
                self.buf.move_to_end(i)
                return self.buf[i]
            if self.proc is None or i < self.pos or i > self.pos + 150:
                back = 2 if (self.buf and i >= max(self.buf)) or not self.buf else 24
                self._start(max(0, i - back))
            last = None
            while self.pos <= i:
                fr = self._read_one()
                if fr is None:
                    self.n = max(1, self.pos)
                    self.close()
                    break
                self._store(self.pos, fr)
                last = fr
                self.pos += 1
            if i in self.buf:
                return self.buf[i]
            if last is not None:
                return last
            if self.buf:
                return self.buf[min(self.buf, key=lambda k: abs(k - i))]
            self._start(max(0, self.n - 3))
            fr = self._read_one()
            if fr is None:
                raise MediaError('kein Bild lesbar: %s' % self.path)
            return fr

    def is_dup(self, i):
        return self.dedupe and i in self.dup

    def _unique_around(self, x):
        """echte (nicht doppelte) Nachbarbilder um die gebrochene Bildposition x: (i0, t0, i1, t1)"""
        i0 = int(np.floor(x))
        self.frame(i0)
        k0 = self.dup.get(i0, i0) if self.dedupe else i0
        i1 = i0 + 1
        for _ in range(8):
            if i1 >= self.n:
                break
            self.frame(i1)
            if not (self.dedupe and i1 in self.dup):
                break
            i1 += 1
        i1 = min(i1, self.n - 1)
        return k0, i1

    def get(self, t, mode='nearest', roi=None):
        """Bild zur Quellzeit t (Sekunden). mode: nearest | blend | flow | ai. roi = (x0, y0, x1, y1): nur diesen Ausschnitt liefern"""
        x = min(max(t * self.fps, 0.0), self.n - 1.0)

        def crop(img):
            if roi is None:
                return img
            x0, y0, x1, y1 = roi
            return img[y0:y1, x0:x1]

        if mode == 'nearest':
            return crop(self.frame(int(round(x))))
        k0, k1 = self._unique_around(x)
        if k1 <= k0:
            return crop(self.frame(k0))
        u = (x - k0) / float(k1 - k0)
        if u <= 0.02:
            return crop(self.frame(k0))
        if u >= 0.98:
            return crop(self.frame(k1))
        a, b = self.frame(k0), self.frame(k1)
        if mode == 'blend':
            return cv2.addWeighted(crop(a), 1 - u, crop(b), u, 0)
        if mode == 'ai':
            try:
                return crop(ai_interpolate(a, b, u))
            except Exception:
                mode = 'flow'
        return self._flow_mid(k0, k1, a, b, u, roi)

    def _flow_mid(self, k0, k1, a, b, u, roi=None):
        key = (k0, k1)
        fl = self._flow_cache.get(key)
        if fl is None:
            fl = flows(a, b)
            self._flow_cache[key] = fl
            while len(self._flow_cache) > 16:
                self._flow_cache.popitem(last=False)
        return flow_interpolate(a, b, u, fl, roi)


class ImageReader:
    def __init__(self, path, size=None, info=None):
        img = load_image(path)
        if size and (img.shape[1], img.shape[0]) != tuple(size):
            img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA if size[0] < img.shape[1] else cv2.INTER_CUBIC)
        self.img = img
        self.info = info or {'kind': 'image', 'width': img.shape[1], 'height': img.shape[0], 'fps': 0.0, 'duration': 0.0}
        self.w, self.h = img.shape[1], img.shape[0]
        self.fps = 30.0

    def get(self, t, mode='nearest', roi=None):
        if roi is None:
            return self.img
        x0, y0, x1, y1 = roi
        return self.img[y0:y1, x0:x1]

    def close(self):
        pass


def join_videos(paths, out):
    """Mehrere Teile (z. B. eine lange Vorlage, die wegen einer Upload-Grenze in Stücken geschickt wurde) zu einem Video
    verbinden. Gleiche Codecs, Größe und Bildrate: verlustfrei ohne Neukodieren; sonst in hoher Qualität neu kodiert
    (Größe/Bildrate des ersten Teils). Gibt den Pfad zurück."""
    import tempfile
    if len(paths) < 2:
        raise MediaError('mindestens zwei Teile angeben')
    infos = [probe(p) for p in paths]
    if any(i['kind'] != 'video' for i in infos):
        raise MediaError('nur Videos lassen sich verbinden')
    key = lambda i: (i['width'], i['height'], round(i.get('fps') or 0, 2), i.get('codec'), bool(i.get('has_audio')))
    out = os.path.abspath(out)
    if all(key(i) == key(infos[0]) for i in infos):
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            for p in paths:
                f.write("file '%s'\n" % os.path.abspath(p).replace("'", "'\\''"))
            lst = f.name
        try:
            r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', out],
                               capture_output=True)
        finally:
            os.remove(lst)
        if r.returncode == 0:
            return out
    W, H, fps = infos[0]['width'], infos[0]['height'], infos[0].get('fps') or 30
    cmd = ['ffmpeg', '-v', 'error', '-y']
    for p in paths:
        cmd += ['-i', p]
    flt, ins = [], []
    for k, (p, i) in enumerate(zip(paths, infos)):
        flt.append('[%d:v]scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=%s[v%d]' % (k, W, H, W, H, fps, k))
        if i.get('has_audio'):
            flt.append('[%d:a]aresample=48000,aformat=channel_layouts=stereo[a%d]' % (k, k))
        else:
            flt.append('anullsrc=r=48000:cl=stereo,atrim=0:%.3f[a%d]' % (i['duration'], k))
        ins.append('[v%d][a%d]' % (k, k))
    flt.append('%sconcat=n=%d:v=1:a=1[v][a]' % (''.join(ins), len(paths)))
    cmd += ['-filter_complex', ';'.join(flt), '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', out]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise MediaError('Teile verbinden: ' + r.stderr.decode('utf-8', 'replace')[-300:])
    return out


# ------------------------------------------------------------------------------------------ Zwischenbilder
_DIS = None


def flows(a, b, max_side=640):
    """optischer Fluss vorwärts/rückwärts (DIS) auf verkleinerten Graubildern"""
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = a.shape[:2]
    s = min(1.0, max_side / max(h, w))
    sz = (max(8, int(w * s)), max(8, int(h * s)))
    ga = cv2.cvtColor(cv2.resize(a, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    f01 = _DIS.calc(ga, gb, None)
    f10 = _DIS.calc(gb, ga, None)
    # Vertrauen (auf dem kleinen Gitter): Vorwärts- und Rückwärtsfluss sollen sich aufheben
    hh, ww = f01.shape[:2]
    gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
    d = f01 + cv2.remap(f10, gx + f01[..., 0], gy + f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ea = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2) / s
    d = f10 + cv2.remap(f01, gx + f10[..., 0], gy + f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    eb = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2) / s
    return f01, f10, s, ea, eb


def flow_interpolate(a, b, u, fl, roi=None):
    """Zwischenbild zur Zeit u (0..1) aus beiden Richtungen gewarpt und nach Verdeckung gemischt (nur im Ausschnitt roi)"""
    f01, f10, s, ea_l, eb_l = fl
    h, w = a.shape[:2]
    x0, y0, x1, y1 = roi if roi is not None else (0, 0, w, h)
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    lx, ly = gx * s, gy * s                                            # Stellen im kleinen Flussgitter
    F01 = cv2.remap(f01, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / s
    F10 = cv2.remap(f10, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / s
    ea = cv2.remap(ea_l, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    eb = cv2.remap(eb_l, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wa = cv2.remap(a, gx - u * F01[..., 0], gy - u * F01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, gx - (1 - u) * F10[..., 0], gy - (1 - u) * F10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ca = (1 - u) / (1 + ea)
    cb = u / (1 + eb)
    m = (cb / np.maximum(ca + cb, 1e-6))[..., None]
    out = wa.astype(np.float32) * (1 - m) + wb.astype(np.float32) * m
    # Fluss in beiden Richtungen unsicher (Überblendung, Verdeckung, sehr schnelle Bewegung): verformte Bilder sähen
    # „geschmolzen“ aus -> dort weich überblenden (bis 1,5 px Fehler: Fluss, ab 4 px: Mischung)
    err = np.minimum(ea, eb)
    if float(err.max()) > 1.5:
        conf = np.clip((4.0 - err) / 2.5, 0.0, 1.0)[..., None]
        lin = a[y0:y1, x0:x1].astype(np.float32) * (1 - u) + b[y0:y1, x0:x1].astype(np.float32) * u
        out = out * conf + lin * (1 - conf)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


_AI = None


def ai_available():
    try:
        _ai_module()
        return True
    except Exception:
        return False


def _ai_module():
    global _AI
    if _AI is None:
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        tk = os.environ.get('STAREDIT_TOOLKIT', os.path.join(here, '..', '..', 'edit-toolkit'))
        sys.path.insert(0, os.path.join(tk, 'ai'))
        import rife                                   # noqa
        models = os.environ.get('AI_MODELS', rife.MODELS)
        if not os.path.exists(os.path.join(models, 'flownet_v4.6.pkl')) and not os.path.exists(os.path.join(models, 'rife46_block0.onnx')):
            raise MediaError('RIFE-Gewichte fehlen (edit-toolkit/ai/fetch_models.sh)')
        _AI = rife
    return _AI


def ai_interpolate(a, b, u):
    rife = _ai_module()
    return rife.interpolate(a, b, float(u))


PROXY_SIDE = 720                     # kürzere Seite der Vorschau-Kopie


def needs_proxy(info):
    """große oder schwer zu dekodierende Videos (4K, HEVC/ProRes, hohe Bitrate) bekommen eine kleine Vorschau-Kopie"""
    if info.get('kind') != 'video':
        return False
    short = min(info.get('width') or 0, info.get('height') or 0)
    br = 8 * (info.get('size_bytes') or 0) / max(info.get('duration') or 1, 1e-3)
    return short > 1.25 * PROXY_SIDE or br > 25e6 or (info.get('codec') or '') in ('hevc', 'prores', 'vp9', 'av1')


def make_proxy(info, out, progress=None, cancel=None):
    """Vorschau-Kopie: kürzere Seite 720, gleiche Bildrate und Länge (Bildnummern bleiben gleich), Schlüsselbild alle
    10 Bilder (schnelles Springen), ohne Ton. Streamt über ffmpeg, braucht kaum Speicher."""
    w, h = info['width'], info['height']
    k = min(1.0, PROXY_SIDE / float(min(w, h)))
    pw, ph = max(2, int(round(w * k / 2)) * 2), max(2, int(round(h * k / 2)) * 2)
    tmp = out + '.tmp.mp4'
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', info['path'], '-an', '-sn', '-vf', 'scale=%d:%d:flags=bicubic' % (pw, ph),
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-g', '10', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough',
           '-progress', 'pipe:1', tmp]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dur = max(info.get('duration') or 1.0, 1e-3)
    try:
        for line in proc.stdout:
            if cancel is not None and cancel.is_set():
                proc.kill()
                raise MediaError('abgebrochen')
            if line.startswith('out_time_us=') and progress:
                try:
                    progress(min(1.0, int(line.split('=')[1]) / 1e6 / dur))
                except ValueError:
                    pass
        proc.wait()
        if proc.returncode != 0:
            raise MediaError('Vorschau-Kopie fehlgeschlagen: %s' % proc.stderr.read()[-300:])
    finally:
        if proc.poll() is None:
            proc.kill()
    os.replace(tmp, out)
    return {'path': out, 'width': pw, 'height': ph}


def open_reader(info, size, crop=None, dedupe=True, preview=False):
    if info['kind'] == 'image':
        return ImageReader(info['path'], size, info)
    if info['kind'] == 'video':
        px = info.get('proxy')
        if preview and px and os.path.exists(px.get('path', '')) and max(size) <= max(px['width'], px['height']) * 1.05:
            k = px['width'] / float(info['width'])           # Bildbereich in Kopie-Pixeln
            pcrop = [v * k for v in crop] if crop else None
            pinfo = dict(info, path=px['path'], width=px['width'], height=px['height'])
            return VideoReader(px['path'], size, crop=pcrop, info=pinfo, dedupe=dedupe)
        return VideoReader(info['path'], size, crop=crop, info=info, dedupe=dedupe)
    raise MediaError('%s hat kein Bild' % info.get('name'))


def ref_size(info):
    """Projektgröße nach dem Seitenverhältnis einer Vorlage (kurze Seite 1080)"""
    w, h = info.get('width') or 1080, info.get('height') or 1920          # probe hat die Drehung schon berücksichtigt
    r = w / float(h)
    for name, (W, H) in (('9:16', (1080, 1920)), ('3:4', (1080, 1440)), ('1:1', (1080, 1080)), ('4:3', (1440, 1080)), ('16:9', (1920, 1080))):
        if abs(r - W / float(H)) < 0.04:
            return W, H
    return (1080, int(round(1080 / r / 2)) * 2) if r < 1 else (int(round(1080 * r / 2)) * 2, 1080)


def ref_fps(info):
    """übliche Bildrate, die der Vorlage am nächsten liegt"""
    rf = (info or {}).get('fps') or 30
    return float(min((24, 25, 30, 50, 60), key=lambda v: abs(v - rf)))


def end_card(path, info=None, tail=4.0, fps=30):
    """Endkarte am Schluss einer Vorlage finden (TikTok-Abspann, Logo des Erstellers auf Schwarz): ein harter Wechsel
    in fast schwarze Bilder, die bis zum Ende bleiben. Rückgabe: Startzeit (s) oder None. Fremde Abspänne/Logos
    gehören nicht in den Nachbau (nur Effekte und Rhythmus übernehmen)."""
    info = info or probe(path)
    dur = float(info.get('duration') or 0)
    if dur < 3:
        return None
    t0 = max(0.0, dur - tail)
    raw = _run(['ffmpeg', '-v', 'error', '-ss', '%.3f' % t0, '-i', path, '-vf', 'fps=%d,scale=64:64,format=gray' % fps,
                '-f', 'rawvideo', '-'])
    fr = np.frombuffer(raw, np.uint8)
    if len(fr) < 64 * 64 * 4:
        return None
    fr = fr[:len(fr) // 4096 * 4096].reshape(-1, 64, 64)
    med = np.array([float(np.median(x)) for x in fr])
    darkf = np.array([float((x < 30).mean()) for x in fr])
    dark = (med < 20) & (darkf > 0.6)
    k = len(fr)
    while k > 0 and dark[k - 1]:
        k -= 1
    run = len(fr) - k
    if run < 0.5 * fps or k == 0:
        return None
    if med[max(0, k - 2):k].max() < 60:                       # langsames Ausblenden ist Teil des Edits, keine Endkarte
        return None
    start = math.floor((t0 + k / float(fps)) * fps + 0.25) / float(fps)     # auf das Bildraster der Vorlage
    return round(start, 3) if start >= 0.6 * dur else None


def extract_audio(src, dst, duration=None):
    """Tonspur (z. B. der Vorlage) als WAV speichern"""
    import subprocess
    cut = ['-t', '%.3f' % duration] if duration else []
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vn', '-ac', '2', '-ar', '44100'] + cut + [dst], capture_output=True)
    if r.returncode != 0:
        raise ValueError('Tonspur nicht lesbar: ' + r.stderr.decode('utf-8', 'replace')[-200:])
    return dst
