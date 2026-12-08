"""Compositor: setzt ein Ausgabebild zur Timeline-Zeit T aus allen Spuren zusammen.
Vorschau und Export benutzen dieselbe Klasse (nur die Skalierung und die Höchstzahl der Unschärfe-Proben unterscheiden sich).

Ablauf je Clip: Quellbild (Zeitabbildung, Zwischenbilder, Bildmischung, Vektor-Unschärfe) -> Masken + Zuschnitt als Alpha
-> Transformation (Matrix 3x3 inkl. Kamera-Effekte) mit Bewegungsunschärfe über die Verschlusszeit -> Effekt-Stapel
-> Deckkraft. Übergänge mischen zwei Clips einer Spur. Einstellungs-Spuren wirken auf alles darunter."""
import collections
import math

import numpy as np
import cv2

from . import anim, timemap, masks as masks_mod, text as text_mod, transitions as tr_mod, blend as blend_mod, obj3d
from .effects import base as fxb
from . import model
from .model import TRANSFORM_DEFAULTS, clip_end, project_duration
from .media import open_reader, decode_size


OBJ3D_KINDS = ('media', 'solid', 'shape', 'text')


def _even(v):
    return max(2, int(round(v / 2.0)) * 2)


class Renderer:
    def __init__(self, project, scale=1.0, preview=False, max_samples=None, project_dir=None, ai_interp=True):
        self.p = project
        s = project['settings']
        self.W, self.H = _even(s['width'] * scale), _even(s['height'] * scale)
        self.px = self.W / float(s['width'])
        self.fps = float(s['fps'])
        self.preview = preview
        self.max_samples = max_samples if max_samples is not None else (4 if preview else 32)
        self.readers = collections.OrderedDict()
        n3d = sum(len((c.get('object3d') or {}).get('faces') or {}) for tr in project.get('tracks', []) for c in tr.get('clips', [])
                  if isinstance(c.get('object3d'), dict))
        self.max_readers = 4 + min(int(n3d), 8)                     # eigene Inhalte je 3D-Fläche: kein ständiges Neuöffnen
        self.project_dir = project_dir
        self.ai_interp = ai_interp
        self.bg = np.array(s.get('background', [0, 0, 0]), np.float32)
        self.interp = cv2.INTER_LINEAR if preview else cv2.INTER_CUBIC
        self.stats = collections.Counter()
        self._ctx_shared = {}
        self._frame = {}                                               # Zustand des gerade entstehenden Bildes

    def close(self):
        for r in self.readers.values():
            r.close()
        self.readers.clear()

    # ------------------------------------------------------------------ Quellen
    def _reader(self, clip, media):
        crop = media.get('crop')
        if crop and not (isinstance(crop, (list, tuple)) and len(crop) == 4 and crop[2] >= 16 and crop[3] >= 16):
            crop = None                                        # kaputter Bildbereich (alte Projekte): ganze Quelle
        maxz = self._max_zoom(clip)
        dw, dh = decode_size(media, crop, self.W * maxz, self.H * maxz) if media['kind'] == 'video' else (None, None)
        if media['kind'] == 'image':
            iw, ih = media['width'], media['height']
            sc = min(1.0, max(self.W * maxz / iw, self.H * maxz / ih))
            dw, dh = max(2, int(iw * sc)), max(2, int(ih * sc))
        key = (clip['id'], clip['media'], dw, dh)
        r = self.readers.get(key)
        if r is None:
            r = open_reader(media, (dw, dh), crop=crop, dedupe=media.get('dedupe', True), preview=self.preview)
            self.readers[key] = r
            while len(self.readers) > self.max_readers:
                _, old = self.readers.popitem(last=False)
                old.close()
        else:
            self.readers.move_to_end(key)
        return r

    def _max_zoom(self, clip, depth=0):
        tf = clip.get('transform', {})
        z = 1.0
        for k in ('scale', 'scale_x', 'scale_y'):
            v = tf.get(k, 1.0)
            vals = [kk['v'] for kk in v['keys']] if anim.is_animated(v) else [v]
            z *= max(1.0, max(abs(float(x)) for x in vals))
        for e in clip.get('effects', []):
            if e.get('type') in ('zoom', 'shake') and e.get('on', True):
                v = e.get('params', {}).get('scale' if e['type'] == 'zoom' else 'zoom', 1.0)
                vals = [kk['v'] for kk in v['keys']] if anim.is_animated(v) else [v]
                z *= max(1.0, max(float(x) for x in vals))
        par = self._clip_by_id(clip.get('parent')) if clip.get('parent') else None
        if par is not None and par is not clip and depth < 8:
            z *= self._max_zoom(par, depth + 1)
        return min(z, 3.0)

    def _time_effects(self, clip, t):
        """Standbild und Stottern verändern die Clip-Zeit, bevor die Zeitabbildung greift"""
        for e in clip.get('effects', []):
            if not e.get('on', True):
                continue
            if e['type'] == 'freeze':
                p = fxb.eval_params(e, t)
                if t >= p['at']:
                    t = p['at'] if t < p['at'] + p['length'] else t - p['length']
            elif e['type'] == 'stutter':
                p = fxb.eval_params(e, t)
                step = 1.0 / p['rate'] if p['rate'] > 0 else p['hold'] / self.fps
                t = math.floor(t / step + 1e-6) * step
        return t

    def _source_size(self, clip):
        if clip['kind'] == 'media':
            rd = self._reader(clip, self.p['media'][clip['media']])
            return rd.w, rd.h
        return self.W, self.H

    def _roi(self, mats, sw, sh, margin=6):
        """sichtbarer Bereich der Quelle (über alle Unschärfe-Proben), damit nur dieser umgerechnet wird"""
        x0, y0, x1, y1 = sw, sh, 0, 0
        corners = np.array([[-margin, -margin, 1], [self.W + margin, -margin, 1], [-margin, self.H + margin, 1],
                            [self.W + margin, self.H + margin, 1], [self.W / 2, -margin, 1], [self.W / 2, self.H + margin, 1],
                            [-margin, self.H / 2, 1], [self.W + margin, self.H / 2, 1]], np.float64).T
        for M in mats:
            try:
                Mi = np.linalg.inv(M)
            except np.linalg.LinAlgError:
                return 0, 0, sw, sh
            q = Mi @ corners
            if np.any(q[2] <= 1e-9):
                return 0, 0, sw, sh
            q = q[:2] / q[2]
            x0, y0 = min(x0, q[0].min()), min(y0, q[1].min())
            x1, y1 = max(x1, q[0].max()), max(y1, q[1].max())
        pad = 4
        x0, y0 = max(0, int(math.floor(x0)) - pad), max(0, int(math.floor(y0)) - pad)
        x1, y1 = min(sw, int(math.ceil(x1)) + pad), min(sh, int(math.ceil(y1)) + pad)
        if x1 <= x0 or y1 <= y0:
            return 0, 0, 2, 2
        return x0, y0, x1, y1

    def source_rgba(self, clip, t, roi=None, fast=False):
        """Quellbild des Clips als vormult. float32 RGBA (nur der Bereich roi = x0, y0, x1, y1) + Quellzeit.
        fast: einfache Zwischenbilder (für die Unterproben der Bewegungsunschärfe)"""
        media = self.p['media'][clip['media']]
        rd = self._reader(clip, media)
        w, h = rd.w, rd.h
        x0, y0, x1, y1 = roi if roi is not None else (0, 0, w, h)
        t_eff = self._time_effects(clip, t)
        mode = clip.get('time', {}).get('interp', 'blend')
        if mode == 'ai' and (self.preview or not self.ai_interp):
            mode = 'flow' if not self.preview else 'blend'
        if (self.preview or fast) and mode in ('flow', 'ai'):
            mode = 'blend'
        s = timemap.src_time(clip, t_eff, media.get('duration') or None)
        effs = [e for e in clip.get('effects', []) if e.get('on', True)]
        fb = next((e for e in effs if e['type'] == 'frame_blend'), None)
        vb = next((e for e in effs if e['type'] == 'vector_blur'), None) if not self.preview else None
        subject = any(mk.get('type') == 'subject' for mk in clip.get('masks', []))
        full_needed = subject or (vb is not None and media['kind'] == 'video')
        img = rd.get(s, mode, None if full_needed else roi)
        if fb is not None and media['kind'] == 'video':
            p = fxb.eval_params(fb, t)
            n = int(p['frames'])
            acc = np.zeros(img.shape, np.float32)
            for k in range(n):
                off = (k - (n - 1) / 2.0) * p['spread'] / max(rd.fps, 1)
                acc += rd.get(min(max(s + off, 0.0), max(media['duration'] - 1e-3, 0.0)), 'nearest', None if full_needed else roi).astype(np.float32)
            img = (acc / n + 0.5).astype(np.uint8)
        if vb is not None and media['kind'] == 'video':
            img = self._vector_blur(rd, s, img, fxb.eval_params(vb, t))
        alpha = None
        if img.shape[2] == 4:
            alpha = img[..., 3].astype(np.float32) / 255.0
            if not full_needed and alpha.shape != (h, w):
                full = np.ones((h, w), np.float32)
                full[y0:y1, x0:x1] = alpha
                alpha = full
        tf = clip.get('transform', {})
        cl, ct, cr, cb = (float(anim.value(tf.get(k, 0.0), t)) for k in ('crop_l', 'crop_t', 'crop_r', 'crop_b'))
        if cl or ct or cr or cb:
            m = np.zeros((h, w), np.float32)
            m[max(0, int(round(ct * h))):max(0, h - int(round(cb * h))), max(0, int(round(cl * w))):max(0, w - int(round(cr * w)))] = 1.0
            alpha = m if alpha is None else alpha * m
        if clip.get('masks'):
            mk = masks_mod.combine(clip['masks'], t, w, h, src_img=img[..., :3] if full_needed else None, src_key=(clip['media'], round(s * 100)))
            if mk is not None:
                alpha = mk if alpha is None else alpha * mk
        sub = img[y0:y1, x0:x1, :3] if full_needed else img[..., :3]
        out = np.empty((y1 - y0, x1 - x0, 4), np.float32)
        if alpha is None:
            np.multiply(sub, 1.0 / 255.0, out=out[..., :3], casting='unsafe')
            out[..., 3] = 1.0
        else:
            a = alpha[y0:y1, x0:x1]
            out[..., :3] = sub.astype(np.float32) * (a / 255.0)[..., None]
            out[..., 3] = a
        return out, s

    def _vector_blur(self, rd, s, img, p):
        from .media import flows
        dt = 1.0 / max(rd.fps, 1)
        a, b = rd.get(max(0.0, s - dt), 'nearest'), rd.get(s + dt, 'nearest')
        f01, _, sc, _, _ = flows(a, b, 480)
        h, w = img.shape[:2]
        f = cv2.resize(f01, (w, h)) / sc * 0.5 * p['strength']          # Bewegung je Bild * Verschlussanteil
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        n = int(p['samples'])
        acc = np.zeros(img.shape, np.float32)
        for k in range(n):
            u = (k / (n - 1) - 0.5)
            acc += cv2.remap(img, gx + f[..., 0] * u, gy + f[..., 1] * u, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return (acc / n + 0.5).astype(np.uint8)

    # ------------------------------------------------------------------ Transformation
    def transform_params(self, clip, t):
        tf = clip.get('transform', {})
        v = {k: anim.value(tf.get(k, d), t) for k, d in TRANSFORM_DEFAULTS.items()}
        for k, d in TRANSFORM_DEFAULTS.items():        # kaputte Werte (alte/von Hand geänderte Projekte): Standard
            if not isinstance(v[k], (int, float)):
                v[k] = d
        mp = clip.get('motion_path') or {}
        if mp.get('on') and (anim.is_animated(tf.get('x')) or anim.is_animated(tf.get('y'))):
            try:                                        # Video-Star-„Pfad“: weiche Bahn durch die Positions-Keys
                v['x'], v['y'] = anim.path_position(tf.get('x', 0.0), tf.get('y', 0.0), t,
                                                    aspect=self.W / float(self.H), alpha=float(mp.get('alpha', 0.5)))
            except (TypeError, ValueError):
                pass
        ctx = {'t': t, 'W_out': self.p['settings']['width'], 'H_out': self.p['settings']['height'], 'fps': self.fps}
        dx, dy, sc, rot = fxb.transform_deltas(clip.get('effects', []), t, ctx)
        v['x'] += dx
        v['y'] += dy
        v['scale'] *= sc
        v['rotation'] += rot
        return v

    def matrix(self, clip, t, src_w, src_h, media=None):
        v = self.transform_params(clip, t)
        W, H = self.W, self.H
        fit = clip.get('fit', 'cover')
        if clip['kind'] in ('text', 'shape', 'solid', 'adjust', 'null'):
            sx0 = sy0 = 1.0
        elif fit == 'cover':
            sx0 = sy0 = max(W / src_w, H / src_h)
        elif fit == 'contain':
            sx0 = sy0 = min(W / src_w, H / src_h)
        elif fit == 'stretch':
            sx0, sy0 = W / src_w, H / src_h
        else:                                                          # none: 1 Quellpixel = 1 Exportpixel
            mw = (media or {}).get('width', src_w)
            sx0 = sy0 = self.px * mw / src_w
        M = self._compose(v, sx0, sy0, v['anchor_x'] * src_w, v['anchor_y'] * src_h)
        P = self.parent_matrix(clip, t)
        if P is not None:
            M = P @ M
        return M, v

    def _compose(self, v, sx0, sy0, ax, ay):
        """Anker -> Skalierung -> Scherung -> Drehung -> Perspektive -> an die Position (Bildmitte + x/y)"""
        W, H = self.W, self.H
        sx = sx0 * v['scale'] * v['scale_x'] * (-1 if v['flip_h'] else 1)
        sy = sy0 * v['scale'] * v['scale_y'] * (-1 if v['flip_v'] else 1)
        Tm = np.array([[1, 0, -ax], [0, 1, -ay], [0, 0, 1]], np.float64)
        S = np.diag([sx, sy, 1.0])
        kx, ky = math.tan(math.radians(v['skew_x'])), math.tan(math.radians(v['skew_y']))
        K = np.array([[1, kx, 0], [ky, 1, 0], [0, 0, 1]], np.float64)
        a = math.radians(v['rotation'])
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float64)
        M = R @ K @ S @ Tm
        if v['persp_x'] or v['persp_y']:
            th, ph = math.radians(v['persp_x']), math.radians(v['persp_y'])
            f = 1.2 * max(W, H)
            P = np.array([[math.cos(ph), math.sin(th) * math.sin(ph), 0], [0, math.cos(th), 0],
                          [-math.sin(ph) / f, math.sin(th) * math.cos(ph) / f, 1]], np.float64)
            M = P @ M
        ox = W / 2 + v['x'] * W                                        # Anker landet hier (Bildmitte + Verschiebung)
        oy = H / 2 + v['y'] * H
        Tp = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], np.float64)
        return Tp @ M

    def _clip_by_id(self, cid):
        idx = getattr(self, '_clip_index', None)
        if idx is None or idx[0] is not self.p['tracks']:
            idx = (self.p['tracks'], {c['id']: c for tr in self.p['tracks'] for c in tr['clips']})
            self._clip_index = idx
        return idx[1].get(cid)

    def parent_matrix(self, clip, t, depth=0):
        """Nullebene / Eltern-Ebene (Video Star „Nullebene“): die Bewegung des Elternteils (Position, Größe, Drehung,
        Scherung, Perspektive um seinen Anker im Bild) wirkt zusätzlich auf das Kind. Zeit = gleiche Timeline-Zeit;
        außerhalb seiner Dauer behält das Elternteil den End- bzw. Anfangswert. Ketten bis 8 Stufen, Kreise werden ignoriert."""
        pid = clip.get('parent')
        if not pid or depth > 8:
            return None
        par = self._clip_by_id(pid)
        if par is None or par is clip:
            return None
        tp = min(max(clip['start'] + t - par['start'], 0.0), par['dur'])
        v = self.transform_params(par, tp)
        Mp = self._compose(v, 1.0, 1.0, v['anchor_x'] * self.W, v['anchor_y'] * self.H)
        Pp = self.parent_matrix(par, tp, depth + 1)
        return Pp @ Mp if Pp is not None else Mp

    def cover_factor(self, clip, t, sw, sh, media=None):
        """Wie viel zusätzlicher Zoom (um den Ankerpunkt) nötig ist, damit die Quelle das ganze Bild deckt (1 = deckt schon).
        Exakt für affine Transformationen (Zoom, Drehung, Verschiebung, Shake); Perspektive wird nicht geprüft."""
        M, v = self.matrix(clip, t, sw, sh, media)
        if abs(M[2, 0]) > 1e-12 or abs(M[2, 1]) > 1e-12:
            return 1.0
        Mi = np.linalg.inv(M)
        A = np.array([v['anchor_x'] * sw, v['anchor_y'] * sh, 1.0])          # Anker im Quellbild (auch mit Eltern-Ebene)
        f = 1.0
        for cx, cy in ((0, 0), (self.W, 0), (0, self.H), (self.W, self.H)):
            B = Mi @ np.array([cx, cy, 1.0])
            for a, b, hi in ((A[0], B[0], sw), (A[1], B[1], sh)):
                if b < -0.5:
                    f = max(f, (a - b) / max(a, 1e-6))
                elif b > hi + 0.5:
                    f = max(f, (b - a) / max(hi - a, 1e-6))
        return float(f)

    def _warp(self, src, M):
        if abs(M[2, 0]) < 1e-12 and abs(M[2, 1]) < 1e-12:
            return cv2.warpAffine(src, M[:2].astype(np.float32), (self.W, self.H), flags=self.interp, borderMode=cv2.BORDER_CONSTANT)
        return cv2.warpPerspective(src, M.astype(np.float64), (self.W, self.H), flags=self.interp, borderMode=cv2.BORDER_CONSTANT)

    def _corners(self, M, w, h):
        c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64).T
        q = M @ c
        return (q[:2] / q[2:3]).T

    # ------------------------------------------------------------------ Clip rendern
    def _layer_source(self, clip, t, roi=None):
        k = clip['kind']
        if k == 'media':
            return self.source_rgba(clip, t, roi)
        if k == 'text':
            return self._text_layer(clip, t), None
        if k == 'shape':
            return text_mod.render_shape(clip['shape'], t, self.W, self.H, self.px), None
        if k == 'solid':
            out = np.ones((self.H, self.W, 4), np.float32)
            out[..., :3] = np.array(anim.value(clip.get('color', [0, 0, 0]), t), np.float32)
            return out, None
        if k in ('adjust', 'null'):                     # in Übergängen bzw. Nullebene: durchsichtig
            return np.zeros((self.H, self.W, 4), np.float32), None
        raise ValueError('Clip-Art %r kann nicht gerendert werden' % k)

    def _text_layer(self, clip, t):
        """Textebene; ruhende Texte (keine Animation gerade aktiv) werden zwischengespeichert"""
        import json
        spec = clip['text']
        n = len(str(spec.get('text', '')))
        static = not any(anim.is_animated(spec.get(k)) for k in ('text', 'size', 'stroke', 'tracking', 'color'))
        ai, ao = spec.get('anim_in') or {}, spec.get('anim_out') or {}
        if ai.get('type', 'none') != 'none' and t < ai.get('dur', 0.5) + ai.get('stagger', 0.03) * n:
            static = False
        if ao.get('type', 'none') != 'none' and t > clip['dur'] - ao.get('dur', 0.5) - ao.get('stagger', 0.03) * n:
            static = False
        key = None
        if static:
            key = (clip['id'], json.dumps(spec, sort_keys=True), self.W, self.H)
            hit = self._ctx_shared.get('text', {}).get(key)
            if hit is not None:
                return hit
        out = text_mod.render_text(spec, t, clip['dur'], self.W, self.H, self.px)
        if key is not None:
            cache = self._ctx_shared.setdefault('text', {})
            if len(cache) > 32:
                cache.clear()
            cache[key] = out
        return out

    def render_clip(self, clip, T, with_trails=True):
        t = T - clip['start']
        if clip['kind'] == 'null' or (clip['kind'] == 'media' and
                                      (self.p['media'].get(clip.get('media')) or {}).get('kind', 'audio') == 'audio'):
            return np.zeros((self.H, self.W, 4), np.float32)   # Nullebene / reiner Ton auf einer Bildspur: unsichtbar
        trails = next((e for e in clip.get('effects', []) if e['type'] == 'motion_trails' and e.get('on', True)), None) if with_trails else None
        layer = self._render_clip_core(clip, t)
        if trails is not None:
            p = fxb.eval_params(trails, t)
            acc = np.zeros_like(layer)
            for k in range(int(p['count']), 0, -1):                     # älteste Spur zuerst
                prev = self._render_clip_core(clip, t - k * p['interval'] / self.fps) * (p['decay'] ** k)
                if p['mode'] == 'normal':
                    acc = acc * (1 - prev[..., 3:4]) + prev
                elif p['mode'] == 'lighten':
                    acc = np.maximum(acc, prev)
                elif p['mode'] == 'add':
                    acc = acc + prev * 0.5
                else:                                                   # screen
                    acc = 1 - (1 - acc) * (1 - prev)
            acc = np.clip(acc, 0, 1)
            if p['mode'] == 'normal':
                layer = layer + acc * (1 - layer[..., 3:4])
            else:
                layer = np.clip(1 - (1 - layer) * (1 - acc * 0.8), 0, 1) if p['mode'] == 'screen' else np.clip(np.maximum(layer, acc), 0, 1)
        return layer

    def _render_clip_core(self, clip, t):
        if isinstance(clip.get('object3d'), dict) and clip['kind'] in OBJ3D_KINDS:
            return self._render_3d(clip, t)
        mb = clip.get('motion_blur', {})
        sw, sh = self._source_size(clip)
        media = self.p['media'].get(clip.get('media')) if clip['kind'] == 'media' else None
        M0, v0 = self.matrix(clip, t, sw, sh, media)
        samples = 1
        offsets = [0.0]
        if mb.get('on') and self.max_samples > 1:
            shutter = float(anim.value(mb.get('shutter', 180.0), t)) / 360.0 / self.fps
            Ma, _ = self.matrix(clip, t - shutter / 2, sw, sh, media)
            Mb, _ = self.matrix(clip, t + shutter / 2, sw, sh, media)
            disp = float(np.abs(self._corners(Ma, sw, sh) - self._corners(Mb, sw, sh)).max())
            n = int(math.ceil(disp / 2.5))
            if mb.get('content', True) and clip['kind'] == 'media' and media and media['kind'] == 'video':
                sa = timemap.src_time(clip, t - shutter / 2, media['duration'])
                sb = timemap.src_time(clip, t + shutter / 2, media['duration'])
                n = max(n, int(math.ceil(abs(sb - sa) * media.get('fps', 30) * 1.5)))
            samples = int(np.clip(n, 1, max(1, min(int(mb.get('samples', 12) or 1), self.max_samples))))
            if samples > 1:
                offsets = [(k / (samples - 1) - 0.5) * shutter for k in range(samples)]
        mats = [M0] if samples == 1 else [self.matrix(clip, t + off, sw, sh, media)[0] for off in offsets]
        roi = None
        if clip['kind'] == 'media':
            roi = self._roi(mats, sw, sh)
            shift = np.array([[1, 0, roi[0]], [0, 1, roi[1]], [0, 0, 1]], np.float64)
        src, _ = self._layer_source(clip, t, roi)
        if samples == 1:
            layer = self._warp(src, M0 @ shift if roi else M0)
        else:
            layer = np.zeros((self.H, self.W, 4), np.float32)
            content = mb.get('content', True) and clip['kind'] == 'media'
            for off, M in zip(offsets, mats):
                s_img = (self.source_rgba(clip, t + off, roi, fast=abs(off) > 1e-9)[0]
                         if (content and media and media['kind'] == 'video') else src)
                layer += self._warp(s_img, M @ shift if roi else M)
            layer /= samples
        self.stats['samples'] += samples
        return self._finish_layer(clip, t, layer, M0, v0, sw, sh)

    def _finish_layer(self, clip, t, layer, M0, v0, sw, sh):
        ctx = self._ctx(clip, t)
        ctx['opaque'] = bool(layer[..., 3].min() > 0.999)
        if clip.get('effects'):
            layer = fxb.apply_stack(clip['effects'], layer, t, ctx, mask_fn=lambda mk, tt: self._effect_mask(mk, tt, M0, sw, sh))
        op = float(v0['opacity'])
        if op < 1.0:
            layer *= max(0.0, op)
        return layer

    # ------------------------------------------------------------------ 3D-Objekt (Würfel, Platte, Kugel, Röhre)
    def matrix_3d(self, clip, t):
        """2D-Transformation, die auf das Bild des 3D-Objekts wirkt (um den Anker im Bild, mit Eltern-Ebene)"""
        v = self.transform_params(clip, t)
        M = self._compose(v, 1.0, 1.0, v['anchor_x'] * self.W, v['anchor_y'] * self.H)
        P = self.parent_matrix(clip, t)
        return (P @ M if P is not None else M), v

    def _textures_3d(self, clip, t, spec, fast=False):
        if clip['kind'] == 'media':
            tex = self.source_rgba(clip, t, None, fast=fast)[0]
        else:
            tex = self._layer_source(clip, t)[0]
        texs = {'main': tex}
        for face, ref in (spec.get('faces') or {}).items():
            m = self.p['media'].get(ref.get('media')) if isinstance(ref, dict) else None
            if face not in obj3d.FACES or not m or m.get('kind') not in ('video', 'image'):
                continue
            try:
                src_in = float(ref.get('src_in', 0.0))
            except (TypeError, ValueError):
                src_in = 0.0
            pc = {'id': '%s:%s' % (clip['id'], face), 'kind': 'media', 'media': ref['media'], 'start': clip['start'],
                  'dur': clip['dur'], 'src_in': src_in, 'time': {'speed': 1.0}, 'transform': {}, 'effects': [], 'masks': []}
            texs[face] = self.source_rgba(pc, t, None, fast=fast)[0]
        return texs

    def _render_3d(self, clip, t):
        """3D-Objekt: ein Bild je Zeitpunkt; Bewegungsunschärfe exakt aus der Bahn jedes Oberflächenpunkts über die
        Verschlusszeit (Drehung, Größe und 2D-Bewegung inkl. Eltern-Ebene), ohne Doppelbilder"""
        spec = clip['object3d']
        mb = clip.get('motion_blur', {})
        motion = None
        if mb.get('on') and self.max_samples > 1:
            shutter = float(anim.value(mb.get('shutter', 180.0), t)) / 360.0 / self.fps
            if shutter > 0:
                motion = [(obj3d.params(spec, tt), self.matrix_3d(clip, tt)[0], None)
                          for tt in (t - shutter / 2, t + shutter / 2)]
        ss = 1 if self.preview and self.W * self.H > 400000 else 2
        M2, _ = self.matrix_3d(clip, t)
        texs = self._textures_3d(clip, t, spec)
        layer = obj3d.render(obj3d.params(spec, t), texs, M2, self.W, self.H, ss=ss, motion=motion)
        self.stats['samples'] += 1
        M0, v0 = self.matrix_3d(clip, t)
        sw, sh = self._source_size(clip)
        Ms = M0 @ np.diag([self.W / float(sw), self.H / float(sh), 1.0])     # Effekt-Masken: Quelle flach auf das Bild
        return self._finish_layer(clip, t, layer, Ms, v0, sw, sh)

    def _effect_mask(self, mk, t, M, sw, sh):
        """Effekt-Maske: wie Clip-Masken im Clip-Raum definiert und mit der Clip-Transformation auf die Leinwand gebracht"""
        m = masks_mod.render_mask(mk, t, sw, sh)
        if m is None:
            return None
        return self._warp(m, M)

    def _ctx(self, clip, t):
        return {'t': t, 'T': clip['start'] + t, 'px': self.px, 'fps': self.fps, 'frame': int(round((clip['start'] + t) * self.fps)),
                'W': self.W, 'H': self.H, 'W_out': self.p['settings']['width'], 'H_out': self.p['settings']['height'],
                'project_dir': self.project_dir, 'clip': clip['id'], 'frame_shared': self._frame, 'cache': self._ctx_shared,
                'render_base': self.render_base}

    def render_base(self, T):
        """Bild nur aus den eigenen Ebenen (ohne die Ebenen des Vorlagen-Nachbaus und ohne die Projekt-Farbkorrektur,
        die erst danach kommt) – genau das, was ref_tone als Eingang bekommt; zum Messen der Clip-Farbe"""
        return self.frame(T, transfer=False, skip_ref=True, grade=False)

    # ------------------------------------------------------------------ Bild zusammensetzen
    def frame(self, T, transfer=True, skip_ref=False, only=None, grade=True):
        """Ausgabebild zur Zeit T. skip_ref: ohne die Ebenen des Vorlagen-Nachbaus; only: nur diese Spur (auch wenn
        sie ausgeblendet ist, z. B. die Vorlage selbst für den Vergleich); grade=False: ohne Projekt-Farbkorrektur"""
        prev = self._frame
        self._frame = {}
        try:
            return self._frame_impl(T, transfer and only is None, skip_ref, only, grade and only is None)
        finally:
            self._frame = prev

    def _frame_impl(self, T, transfer, skip_ref, only, grade=True):
        canvas = np.empty((self.H, self.W, 3), np.float32)
        canvas[...] = self.bg
        for tr in self.p['tracks']:
            if tr['kind'] == 'audio':
                continue
            if only is not None:
                if tr['id'] != only:
                    continue
            elif not tr.get('visible', True) or (skip_ref and tr.get('ref_part')):
                continue
            if tr['kind'] == 'adjust':
                for c in tr['clips']:
                    if c.get('visible', True) and model.active(c, T):
                        canvas = self._adjust(c, T, canvas)
                continue
            for item in self._track_items(tr, T):
                if item[0] == 'single':
                    c = item[1]
                    if c['kind'] == 'adjust':          # Einstellungsebene auf einer Bildspur (alte/von Hand geänderte Projekte)
                        canvas = self._adjust(c, T, canvas)
                        continue
                    if c['kind'] == 'null':            # Nullebene: nur Bewegung für ihre Kinder, kein Bild
                        continue
                    layer = self.render_clip(c, T)
                    blend_mod.composite(canvas, layer, c.get('blend', 'normal'))
                else:
                    _, a, b, pl, tdef = item
                    la = self.render_clip(a, T) if a is not None else np.zeros((self.H, self.W, 4), np.float32)
                    lb = self.render_clip(b, T)
                    ctx = self._ctx(b, T - b['start'])
                    ctx['opaque'] = bool(la[..., 3].min() > 0.999 and lb[..., 3].min() > 0.999)
                    ctx['morph_key'] = (b['id'], 'morph')
                    ctx['_morph_cache'] = self._ctx_shared.setdefault('morph', {})
                    layer = tr_mod.apply(tdef, la, lb, pl, ctx)
                    blend_mod.composite(canvas, layer, b.get('blend', 'normal'))
        if self.p.get('grade') and grade:
            rgba = np.concatenate([canvas, np.ones((self.H, self.W, 1), np.float32)], axis=2)
            ctx = {'t': T, 'T': T, 'px': self.px, 'fps': self.fps, 'frame': int(round(T * self.fps)), 'W': self.W, 'H': self.H,
                   'opaque': True, 'project_dir': self.project_dir}
            rgba = fxb.apply_stack(self.p['grade'], rgba, T, ctx)
            canvas = rgba[..., :3]
        if transfer and self.p.get('transfer') and self.p['transfer'].get('mode') != 'tracks':   # alter Weg (ältere Projekte)
            if getattr(self, '_xfer', None) is None:
                from .reftransfer import RefTransfer
                self._xfer = RefTransfer.load(self.p, self.project_dir, self.W, self.H) or False
                if self._xfer:
                    self._xfer.raw_fn = lambda t: np.clip(self.frame(t, transfer=False), 0, 1).astype(np.float32)
                    self._xfer.step = float(self._xfer.p['fps']) / float(self.fps or self._xfer.p['fps'])
            if self._xfer:
                canvas = self._xfer.apply(np.clip(canvas, 0, 1).astype(np.float32), T)
        if transfer:
            canvas = self._apply_presets(np.clip(canvas, 0, 1).astype(np.float32), T)
        return np.clip(canvas, 0, 1)

    def _apply_presets(self, canvas, T):
        """Übergänge aus der Effektbibliothek (aus Vorlagen gelernt) an ihren Schnitten anwenden"""
        if getattr(self, '_presets', None) is None:
            self._presets = []
            from .transfer_presets import PresetTransfer
            for tr in self.p['tracks']:
                if tr['kind'] != 'video' or not tr.get('visible', True):
                    continue
                for c in tr['clips']:
                    td = c.get('transition_in') or {}
                    if td.get('type') == 'vorlage' and td.get('preset_data'):
                        pt = PresetTransfer(td['preset_data'], self.W, self.H)
                        a, b = pt.window()
                        self._presets.append((c['start'] + a, c['start'] + b, c['start'], pt))
        for a, b, t0, pt in self._presets:
            if a <= T < b:
                canvas = pt.apply_at(canvas, T - t0)
        return canvas

    def _track_items(self, tr, T):
        clips = sorted([c for c in tr['clips'] if c.get('visible', True)], key=lambda c: c['start'])
        items = []
        consumed = set()
        for i, c in enumerate(clips):
            tdef = c.get('transition_in')
            if not tdef or tdef.get('type', 'none') in ('none', None, 'vorlage') or tdef.get('dur', 0) <= 0:
                continue
            d = tdef['dur']
            w0 = c['start'] - d * tdef.get('align', 0.5)
            if w0 - model.EDGE <= T < w0 + d - model.EDGE:
                prev = clips[i - 1] if i > 0 else None
                items.append((c['start'], ('pair', prev, c, (T - w0) / d, tdef)))
                consumed.add(c['id'])
                if prev is not None:
                    consumed.add(prev['id'])
        for c in clips:
            if c['id'] in consumed:
                continue
            if model.active(c, T):
                items.append((c['start'], ('single', c)))
        items.sort(key=lambda x: x[0])
        return [it for _, it in items]

    def _adjust(self, clip, T, canvas):
        t = T - clip['start']
        rgba = np.concatenate([canvas, np.ones((self.H, self.W, 1), np.float32)], axis=2)
        dx, dy, sc, rot = fxb.transform_deltas(clip.get('effects', []), t, {'t': t, 'W_out': self.p['settings']['width'],
                                                                          'H_out': self.p['settings']['height']})
        tf = self.transform_params(clip, t)
        dx += tf['x']
        dy += tf['y']
        sc *= tf['scale']
        rot += tf['rotation']
        if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(sc - 1) > 1e-6 or abs(rot) > 1e-6:
            M = cv2.getRotationMatrix2D((self.W / 2, self.H / 2), -rot, sc)
            M[0, 2] += dx * self.W
            M[1, 2] += dy * self.H
            rgba = cv2.warpAffine(rgba, M, (self.W, self.H), flags=self.interp, borderMode=cv2.BORDER_REFLECT)
        ctx = self._ctx(clip, t)
        ctx['opaque'] = True
        # Masken einer Einstellungsebene gelten in Bildkoordinaten (je Effekt und für den ganzen Clip)
        rgba = fxb.apply_stack(clip.get('effects', []), rgba, t, ctx,
                               mask_fn=lambda mk, tt: masks_mod.render_mask(mk, tt, self.W, self.H))
        op = float(anim.value(clip.get('transform', {}).get('opacity', 1.0), t))
        out = rgba[..., :3]
        if clip.get('masks'):
            mk = masks_mod.combine(clip['masks'], t, self.W, self.H)
            if mk is not None:
                out = canvas * (1 - mk[..., None]) + out * mk[..., None]
        if op < 1.0:
            out = canvas * (1 - op) + out * op
        return out

    def frame_u8(self, T, only=None):
        return (self.frame(T, only=only) * 255.0 + 0.5).astype(np.uint8)

    def n_frames(self, start=0.0, end=None):
        end = project_duration(self.p) if end is None else end
        return max(0, int(round((end - start) * self.fps)))


def render_still(project, T, scale=0.5, preview=True):
    r = Renderer(project, scale=scale, preview=preview)
    try:
        return r.frame_u8(T)
    finally:
        r.close()
