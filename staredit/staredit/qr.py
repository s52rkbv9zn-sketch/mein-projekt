"""QR-Codes für Presets (wie die QR-Codes in Edit-Apps): ein Preset (Effekt, Stapel, Farblook, Kurve, Animation,
Übergang, Shake, Text, Layout, Maske) wird als QR-Bild geteilt und von einem Foto/Screenshot wieder eingelesen.

Anders als bei Video Star steckt der ganze Inhalt im Code selbst (kein Server nötig). Große Presets werden auf mehrere
nummerierte Codes verteilt (1/3, 2/3, 3/3). Der QR-Encoder ist hier selbst geschrieben (Byte-Modus, Fehlerkorrektur M,
Versionen 1-40); gelesen wird mit OpenCV.

Video-Star-Codes enthalten nur eine kurze Nummer (z. B. "nN9Zfh5"), der Effekt liegt auf deren Server. Solche Codes
werden erkannt und gemeldet: Nachbauen geht über eine Bildschirmaufnahme des Effekts auf einem Testclip
(Vorlagen-Analyse -> Übergangs-Preset)."""
import base64
import json
import os
import re
import uuid
import zlib

import numpy as np
import cv2

PREFIX = 'SE1'
VIDEOSTAR_RE = re.compile(r'^n[0-9A-Za-z]{6}$')

# --------------------------------------------------------------------------- Reed-Solomon über GF(256)
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _rs_divisor(degree):
    res = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            res[j] = _mul(res[j], root)
            if j + 1 < degree:
                res[j] ^= res[j + 1]
        root = _mul(root, 2)
    return res


def _rs_remainder(data, divisor):
    res = [0] * len(divisor)
    for b in data:
        factor = b ^ res.pop(0)
        res.append(0)
        for i, c in enumerate(divisor):
            res[i] ^= _mul(c, factor)
    return res


# --------------------------------------------------------------------------- Tabellen (Stufen L, M, Q, H)
_ECC_PER_BLOCK = [
    [-1, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [-1, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28],
    [-1, 13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [-1, 17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
]
_NUM_BLOCKS = [
    [-1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25],
    [-1, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49],
    [-1, 1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68],
    [-1, 1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81],
]
_FORMAT_ECL = {0: 1, 1: 0, 2: 3, 3: 2}        # L, M, Q, H -> Formatbits
ECL_M = 1


def _raw_modules(ver):
    r = (16 * ver + 128) * ver + 64
    if ver >= 2:
        na = ver // 7 + 2
        r -= (25 * na - 10) * na - 55
        if ver >= 7:
            r -= 36
    return r


def _data_codewords(ver, ecl):
    return _raw_modules(ver) // 8 - _ECC_PER_BLOCK[ecl][ver] * _NUM_BLOCKS[ecl][ver]


def capacity(ver, ecl=ECL_M):
    """Nutzbytes im Byte-Modus"""
    return _data_codewords(ver, ecl) - (2 if ver < 10 else 3)


def _align_positions(ver, size):
    if ver == 1:
        return []
    na = ver // 7 + 2
    step = (ver * 8 + na * 3 + 5) // (na * 4 - 4) * 2
    res = [size - 7 - i * step for i in range(na - 1)] + [6]
    return list(reversed(res))


# --------------------------------------------------------------------------- Matrix bauen
class _Matrix:
    def __init__(self, ver):
        self.ver = ver
        self.size = ver * 4 + 17
        self.m = np.zeros((self.size, self.size), bool)
        self.f = np.zeros((self.size, self.size), bool)          # Funktionsmodule (nicht maskieren)

    def set(self, x, y, dark):
        self.m[y, x] = dark
        self.f[y, x] = True

    def functions(self, ecl):
        n = self.size
        for i in range(n):
            self.set(6, i, i % 2 == 0)
            self.set(i, 6, i % 2 == 0)
        for cx, cy in ((3, 3), (n - 4, 3), (3, n - 4)):
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    x, y = cx + dx, cy + dy
                    if 0 <= x < n and 0 <= y < n:
                        self.set(x, y, max(abs(dx), abs(dy)) not in (2, 4))
        al = _align_positions(self.ver, n)
        k = len(al)
        for i in range(k):
            for j in range(k):
                if (i == 0 and j == 0) or (i == 0 and j == k - 1) or (i == k - 1 and j == 0):
                    continue
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.set(al[i] + dx, al[j] + dy, max(abs(dx), abs(dy)) != 1)
        self.format_bits(ecl, 0)
        if self.ver >= 7:
            rem = self.ver
            for _ in range(12):
                rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
            bits = self.ver << 12 | rem
            for i in range(18):
                b = (bits >> i) & 1 == 1
                a, c = n - 11 + i % 3, i // 3
                self.set(a, c, b)
                self.set(c, a, b)

    def format_bits(self, ecl, mask):
        n = self.size
        data = _FORMAT_ECL[ecl] << 3 | mask
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = (data << 10 | rem) ^ 0x5412
        bit = lambda i: (bits >> i) & 1 == 1
        for i in range(6):
            self.set(8, i, bit(i))
        self.set(8, 7, bit(6))
        self.set(8, 8, bit(7))
        self.set(7, 8, bit(8))
        for i in range(9, 15):
            self.set(14 - i, 8, bit(i))
        for i in range(8):
            self.set(n - 1 - i, 8, bit(i))
        for i in range(8, 15):
            self.set(8, n - 15 + i, bit(i))
        self.set(8, n - 8, True)

    def place(self, codewords):
        n = self.size
        i = 0
        total = len(codewords) * 8
        right = n - 1
        while right >= 1:
            if right == 6:
                right = 5
            for vert in range(n):
                for j in range(2):
                    x = right - j
                    upward = ((right + 1) & 2) == 0
                    y = n - 1 - vert if upward else vert
                    if not self.f[y, x] and i < total:
                        self.m[y, x] = (codewords[i >> 3] >> (7 - (i & 7))) & 1 == 1
                        i += 1
            right -= 2


def _mask_grid(mask, n):
    y, x = np.mgrid[0:n, 0:n]
    return [(x + y) % 2 == 0, y % 2 == 0, x % 3 == 0, (x + y) % 3 == 0, (x // 3 + y // 2) % 2 == 0,
            (x * y) % 2 + (x * y) % 3 == 0, ((x * y) % 2 + (x * y) % 3) % 2 == 0,
            ((x + y) % 2 + (x * y) % 3) % 2 == 0][mask]


def _penalty(m):
    """vereinfachte Bewertung nach Norm (Läufe, 2x2-Blöcke, Balance) – zum Wählen der Maske"""
    p = 0
    for arr in (m, m.T):
        for row in arr:
            run = 1
            for a, b in zip(row[:-1], row[1:]):
                if a == b:
                    run += 1
                else:
                    if run >= 5:
                        p += run - 2
                    run = 1
            if run >= 5:
                p += run - 2
    blk = m[:-1, :-1] == m[1:, :-1]
    blk &= m[:-1, :-1] == m[:-1, 1:]
    blk &= m[:-1, :-1] == m[1:, 1:]
    p += 3 * int(blk.sum())
    dark = float(m.mean())
    p += int(abs(dark * 100 - 50) // 5) * 10
    return p


def encode(data, ecl=ECL_M, min_ver=1, force_mask=None):
    """Bytes -> QR-Matrix (bool, True = dunkel)"""
    if isinstance(data, str):
        data = data.encode('utf-8')
    ver = next((v for v in range(min_ver, 41) if capacity(v, ecl) >= len(data)), None)
    if ver is None:
        raise ValueError('zu viele Daten für einen QR-Code (%d Bytes)' % len(data))
    bits = []

    def put(val, n):
        bits.extend((val >> (n - 1 - i)) & 1 for i in range(n))
    put(0b0100, 4)
    put(len(data), 8 if ver < 10 else 16)
    for b in data:
        put(b, 8)
    cap_bits = _data_codewords(ver, ecl) * 8
    put(0, min(4, cap_bits - len(bits)))
    put(0, (-len(bits)) % 8)
    words = [int(''.join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < _data_codewords(ver, ecl):
        words.append(pad)
        pad ^= 0xEC ^ 0x11
    # Blöcke + Fehlerkorrektur, verschränkt
    nb = _NUM_BLOCKS[ecl][ver]
    ecc_len = _ECC_PER_BLOCK[ecl][ver]
    raw = _raw_modules(ver) // 8
    n_short = nb - raw % nb
    short_len = raw // nb
    div = _rs_divisor(ecc_len)
    blocks, k = [], 0
    for i in range(nb):
        dat = words[k:k + short_len - ecc_len + (0 if i < n_short else 1)]
        k += len(dat)
        ecc = _rs_remainder(dat, div)
        if i < n_short:
            dat = dat + [0]
        blocks.append(dat + ecc)
    out = []
    for i in range(len(blocks[0])):
        for j, b in enumerate(blocks):
            if i != short_len - ecc_len or j >= n_short:
                out.append(b[i])
    mat = _Matrix(ver)
    mat.functions(ecl)
    mat.place(out)
    best = None
    for mask in (range(8) if force_mask is None else [force_mask]):
        m = mat.m ^ (_mask_grid(mask, mat.size) & ~mat.f)
        trial = _Matrix(ver)
        trial.m, trial.f = m.copy(), mat.f.copy()
        trial.format_bits(ecl, mask)
        pen = _penalty(trial.m)
        if best is None or pen < best[0]:
            best = (pen, trial.m)
    return best[1]


def to_image(matrix, scale=8, quiet=4, caption=None):
    """QR-Matrix -> RGB-Bild (weiß, mit Ruhezone); optional Beschriftung darüber"""
    n = matrix.shape[0]
    img = np.full(((n + 2 * quiet) * scale,) * 2, 255, np.uint8)
    big = np.kron(matrix.astype(np.uint8), np.ones((scale, scale), np.uint8))
    img[quiet * scale:(quiet + n) * scale, quiet * scale:(quiet + n) * scale] = np.where(big > 0, 30, 255)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if caption:
        try:
            from PIL import Image, ImageDraw, ImageFont
            hdr = Image.new('RGB', (img.shape[1], 70), 'white')
            d = ImageDraw.Draw(hdr)
            try:
                font = ImageFont.truetype('DejaVuSans-Bold.ttf', 26)
            except OSError:
                font = ImageFont.load_default()
            d.text((img.shape[1] // 2, 38), caption, fill=(20, 60, 110), font=font, anchor='mm')
            img = np.vstack([np.asarray(hdr), img])
        except ImportError:
            pass
    return img


# --------------------------------------------------------------------------- Preset <-> Codes
def pack(kind, name, data, max_bytes=900):
    """Preset -> Liste von Texten (je ein QR-Code). Großes wird auf mehrere nummerierte Codes verteilt."""
    blob = json.dumps({'k': kind, 'n': name, 'd': data}, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    b64 = base64.urlsafe_b64encode(zlib.compress(blob, 9)).decode('ascii').rstrip('=')
    sid = uuid.uuid4().hex[:6]
    room = max_bytes - len('%s:%s:99/99:' % (PREFIX, sid))
    parts = [b64[i:i + room] for i in range(0, len(b64), room)] or ['']
    n = len(parts)
    return ['%s:%s:%d/%d:%s' % (PREFIX, sid, i + 1, n, p) for i, p in enumerate(parts)]


def unpack(texts):
    """Texte aus gelesenen Codes -> (kind, name, data). Teile dürfen in beliebiger Reihenfolge kommen."""
    sets = {}
    for t in texts:
        t = (t or '').strip()
        m = re.match(r'^%s:([0-9a-f]{6}):(\d+)/(\d+):(.*)$' % PREFIX, t)
        if not m:
            continue
        sid, i, n, body = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        sets.setdefault(sid, {'n': n, 'parts': {}})['parts'][i] = body
    if not sets:
        raise ValueError('kein StarEdit-Preset-Code gefunden')
    for sid, s in sets.items():
        missing = [i for i in range(1, s['n'] + 1) if i not in s['parts']]
        if missing:
            raise ValueError('Code-Teile fehlen: %s von %d' % (', '.join(map(str, missing)), s['n']))
        b64 = ''.join(s['parts'][i] for i in range(1, s['n'] + 1))
        raw = zlib.decompress(base64.urlsafe_b64decode(b64 + '=' * (-len(b64) % 4)))
        obj = json.loads(raw.decode('utf-8'))
        return obj['k'], obj['n'], obj['d']


def read_codes(img):
    """alle QR-Texte in einem Bild (Foto, Screenshot; auch mehrere Codes nebeneinander)"""
    if isinstance(img, str):
        img = cv2.imread(img, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('Bild nicht lesbar')
    dets = []
    if hasattr(cv2, 'QRCodeDetectorAruco'):
        dets.append(cv2.QRCodeDetectorAruco())                 # robuster bei großen Codes
    dets.append(cv2.QRCodeDetector())
    found = []
    for s in (1.0, 0.5, 2.0, 0.35):
        if s == 1.0:
            sm = img
        else:
            sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
        for det in dets:
            try:
                ok, vals, _, _ = det.detectAndDecodeMulti(sm)
            except cv2.error:
                ok, vals = False, []
            vals = [v for v in (vals if ok else []) if v]
            if not vals:
                try:
                    v, _, _ = det.detectAndDecode(sm)
                except cv2.error:
                    v = ''
                vals = [v] if v else []
            found += [v for v in vals if v not in found]
        if found and _complete(found):
            break
    return found


def _complete(found):
    nums = [re.match(r'^%s:(\w+):(\d+)/(\d+):' % PREFIX, t) for t in found]
    if not all(nums):
        return any(VIDEOSTAR_RE.match(t.strip()) for t in found)
    return len({m.group(2) for m in nums}) >= int(nums[0].group(3))


def classify(texts):
    """welche Art Codes: 'staredit', 'videostar' (nur Nummer, Effekt liegt beim Anbieter) oder 'unknown'"""
    if any(t.startswith(PREFIX + ':') for t in texts):
        return 'staredit'
    if texts and all(VIDEOSTAR_RE.match(t.strip()) for t in texts):
        return 'videostar'
    return 'unknown'


def write_codes(kind, name, data, out_dir, scale=8):
    """Preset als QR-Bild(er) speichern; gibt die Pfade zurück"""
    os.makedirs(out_dir, exist_ok=True)
    texts = pack(kind, name, data)
    safe = re.sub(r'[^\w.-]+', '_', '%s_%s' % (kind, name))[:60]
    paths = []
    for i, t in enumerate(texts, 1):
        cap = 'StarEdit · %s' % name + (' · %d/%d' % (i, len(texts)) if len(texts) > 1 else '')
        img = to_image(encode(t), scale=scale, caption=cap)
        p = os.path.join(out_dir, '%s%s.png' % (safe, '_%d' % i if len(texts) > 1 else ''))
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        paths.append(p)
    return paths
