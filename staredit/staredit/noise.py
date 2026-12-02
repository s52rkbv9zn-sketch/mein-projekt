"""Prozedurales Rauschen (vektorisiert): Perlin 3D, Simplex 2D, Value-Noise, Fraktale (fBm, ridged, billow).
Grundlage für Turbulenz-Labor, Verschiebung, Körnung, Glitch und Licht-Effekte."""
import numpy as np

_GRAD3 = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                   [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]], np.float32)
_PERM = {}


def _perm(seed):
    seed = int(seed) & 0xFFFFFFFF
    p = _PERM.get(seed)
    if p is None:
        r = np.random.default_rng(seed).permutation(256)
        p = np.concatenate([r, r]).astype(np.int64)
        _PERM[seed] = p
    return p


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin3(x, y, z, seed=0):
    """klassisches Perlin-Rauschen 3D, Wertebereich etwa -1..1"""
    p = _perm(seed)
    x, y, z = [np.asarray(a, np.float32) for a in (x, y, z)]
    x, y, z = np.broadcast_arrays(x, y, z)
    X, Y, Z = np.floor(x), np.floor(y), np.floor(z)
    xf, yf, zf = x - X, y - Y, z - Z
    xi, yi, zi = X.astype(np.int64) & 255, Y.astype(np.int64) & 255, Z.astype(np.int64) & 255
    u, v, w = _fade(xf), _fade(yf), _fade(zf)

    def g(ix, iy, iz, dx, dy, dz):
        h = p[p[p[ix] + iy] + iz] % 12
        gr = _GRAD3[h]
        return gr[..., 0] * dx + gr[..., 1] * dy + gr[..., 2] * dz

    x1, y1, z1 = xi + 1, yi + 1, zi + 1
    n000 = g(xi, yi, zi, xf, yf, zf)
    n100 = g(x1, yi, zi, xf - 1, yf, zf)
    n010 = g(xi, y1, zi, xf, yf - 1, zf)
    n110 = g(x1, y1, zi, xf - 1, yf - 1, zf)
    n001 = g(xi, yi, z1, xf, yf, zf - 1)
    n101 = g(x1, yi, z1, xf - 1, yf, zf - 1)
    n011 = g(xi, y1, z1, xf, yf - 1, zf - 1)
    n111 = g(x1, y1, z1, xf - 1, yf - 1, zf - 1)
    a = n000 + u * (n100 - n000)
    b = n010 + u * (n110 - n010)
    c = n001 + u * (n101 - n001)
    d = n011 + u * (n111 - n011)
    e = a + v * (b - a)
    f = c + v * (d - c)
    return e + w * (f - e)


_F2, _G2 = 0.5 * (np.sqrt(3.0) - 1.0), (3.0 - np.sqrt(3.0)) / 6.0
_GRAD2 = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]], np.float32)


def simplex2(x, y, seed=0):
    """Simplex-Rauschen 2D, Wertebereich etwa -1..1"""
    p = _perm(seed)
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    s = (x + y) * _F2
    i, j = np.floor(x + s), np.floor(y + s)
    t = (i + j) * _G2
    x0, y0 = x - (i - t), y - (j - t)
    i1 = (x0 > y0).astype(np.float32)
    j1 = 1.0 - i1
    x1, y1 = x0 - i1 + _G2, y0 - j1 + _G2
    x2, y2 = x0 - 1.0 + 2.0 * _G2, y0 - 1.0 + 2.0 * _G2
    ii, jj = i.astype(np.int64) & 255, j.astype(np.int64) & 255
    out = np.zeros_like(x)
    for (dx, dy, oi, oj) in ((x0, y0, 0, 0), (x1, y1, i1.astype(np.int64), j1.astype(np.int64)), (x2, y2, 1, 1)):
        tt = 0.5 - dx * dx - dy * dy
        h = p[ii + oi + p[jj + oj]] % 8
        gr = _GRAD2[h]
        n = np.where(tt > 0, (tt * tt) ** 2 * (gr[..., 0] * dx + gr[..., 1] * dy), 0.0)
        out += n
    return 70.0 * out


def value3(x, y, z, seed=0):
    """Value-Noise 3D (weicher, blockiger Charakter)"""
    p = _perm(seed)
    x, y, z = np.broadcast_arrays(*[np.asarray(a, np.float32) for a in (x, y, z)])
    X, Y, Z = np.floor(x), np.floor(y), np.floor(z)
    u, v, w = _fade(x - X), _fade(y - Y), _fade(z - Z)
    xi, yi, zi = X.astype(np.int64) & 255, Y.astype(np.int64) & 255, Z.astype(np.int64) & 255

    def r(ix, iy, iz):
        return p[p[p[ix & 255] + (iy & 255)] + (iz & 255)] / 127.5 - 1.0

    c = [[[r(xi + a, yi + b, zi + c_) for c_ in (0, 1)] for b in (0, 1)] for a in (0, 1)]
    l00 = c[0][0][0] + u * (c[1][0][0] - c[0][0][0])
    l10 = c[0][1][0] + u * (c[1][1][0] - c[0][1][0])
    l01 = c[0][0][1] + u * (c[1][0][1] - c[0][0][1])
    l11 = c[0][1][1] + u * (c[1][1][1] - c[0][1][1])
    a0 = l00 + v * (l10 - l00)
    a1 = l01 + v * (l11 - l01)
    return a0 + w * (a1 - a0)


def base_noise(kind, x, y, z, seed):
    if kind == 'simplex':
        return simplex2(x + z * 0.71, y - z * 0.37, seed)
    if kind == 'value':
        return value3(x, y, z, seed)
    return perlin3(x, y, z, seed)


def fractal(x, y, z=0.0, octaves=4, lacunarity=2.0, gain=0.5, kind='perlin', mode='fbm', seed=0):
    """Fraktales Rauschen. mode: fbm | ridged | billow | turbulence"""
    total = 0.0
    amp, freq, norm = 1.0, 1.0, 0.0
    octaves = max(1, int(round(octaves)))
    for o in range(octaves):
        n = base_noise(kind, x * freq, y * freq, z * (1 + 0.5 * o), seed + 1013 * o)
        if mode == 'ridged':
            n = 1.0 - np.abs(n)
            n = n * n * 2 - 1
        elif mode in ('billow', 'turbulence'):
            n = np.abs(n) * 2 - 1
        total = total + amp * n
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-6)


def field(h, w, scale, z=0.0, octaves=4, kind='perlin', mode='fbm', seed=0, lacunarity=2.0, gain=0.5, step=8,
          offset=(0.0, 0.0)):
    """Rauschfeld h x w (Pixel). scale = Größe der Strukturen in Pixeln. Gerechnet auf grobem Gitter, weich hochskaliert."""
    import cv2
    gh, gw = max(2, h // step + 2), max(2, w // step + 2)
    ys = (np.arange(gh, dtype=np.float32) * step + offset[1]) / max(scale, 1e-3)
    xs = (np.arange(gw, dtype=np.float32) * step + offset[0]) / max(scale, 1e-3)
    X, Y = np.meshgrid(xs, ys)
    n = fractal(X, Y, z, octaves, lacunarity, gain, kind, mode, seed).astype(np.float32)
    big = cv2.resize(n, (gw * step, gh * step), interpolation=cv2.INTER_CUBIC)
    return big[:h, :w]


def hash01(*vals):
    """deterministische Zufallszahl 0..1 aus beliebigen ganzen Zahlen (für Glitch, Partikel, Shake)"""
    h = 2166136261
    for v in vals:
        h = ((h ^ (int(v) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 1274126177) & 0xFFFFFFFF
    return (h & 0xFFFFFF) / float(0xFFFFFF)
