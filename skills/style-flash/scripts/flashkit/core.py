import os
import math
import zlib
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(os.path.dirname(HERE), 'assets', 'fonts')

FONT_FILES = {
    'anton': 'Anton-Regular.ttf',
    'barlow_k': 'BarlowCondensed-Black.ttf',
    'barlow_xb': 'BarlowCondensed-ExtraBold.ttf',
    'barlow_b': 'BarlowCondensed-Bold.ttf',
    'barlow_sb': 'BarlowCondensed-SemiBold.ttf',
    'barlow_m': 'BarlowCondensed-Medium.ttf',
    'barlow_r': 'BarlowCondensed-Regular.ttf',
    'pop_k': 'Poppins-Black.ttf',
    'pop_xb': 'Poppins-ExtraBold.ttf',
    'pop_b': 'Poppins-Bold.ttf',
    'pop_sb': 'Poppins-SemiBold.ttf',
    'pop_m': 'Poppins-Medium.ttf',
    'pop_r': 'Poppins-Regular.ttf',
    'plex_b': 'IBMPlexMono-Bold.ttf',
    'plex_m': 'IBMPlexMono-Medium.ttf',
    'plex_r': 'IBMPlexMono-Regular.ttf',
    'serif': 'DMSerifDisplay-Regular.ttf',
    'slab': 'AlfaSlabOne-Regular.ttf',
    'fat': 'AbrilFatface-Regular.ttf',
    'courier': 'CourierPrime-Bold.ttf',
    'bebas': 'BebasNeue-Regular.ttf',
    'archivo': 'ArchivoBlack-Regular.ttf',
    'bungee': 'Bungee-Regular.ttf',
    'stencil': 'BlackOpsOne-Regular.ttf',
    'marker': 'PermanentMarker-Regular.ttf',
}

_fonts = {}

def font(name, size):
    key = (name, max(4, int(round(size))))
    f = _fonts.get(key)
    if f is None:
        f = ImageFont.truetype(os.path.join(FONT_DIR, FONT_FILES[name]), key[1])
        _fonts[key] = f
    return f

def seed_of(*parts):
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0x7fffffff

def hexc(s):
    if not isinstance(s, str):
        return np.asarray(s, np.float32)
    s = s.lstrip('#')
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0

def mix(a, b, k):
    a = hexc(a)
    b = hexc(b)
    return a * (1.0 - k) + b * k

def u8c(c):
    if not isinstance(c, str) and max(c) > 1:
        return tuple(int(v) for v in c[:3])
    c = hexc(c)
    return tuple(int(round(float(v) * 255)) for v in c)

def vnoise(h, w, cell, r, cell_y=None):
    cx = max(1.0, float(cell))
    cy = max(1.0, float(cell if cell_y is None else cell_y))
    gh = int(math.ceil(h / cy)) + 3
    gw = int(math.ceil(w / cx)) + 3
    g = r.random((gh, gw), dtype=np.float32)
    big = cv2.resize(g, (int(gw * cx), int(gh * cy)), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(big[:h, :w])

def fbm(h, w, cell, r, octaves=4, gain=0.5, cell_y=None):
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    tot = 0.0
    for i in range(octaves):
        out += amp * vnoise(h, w, cell / (2 ** i), r, None if cell_y is None else cell_y / (2 ** i))
        tot += amp
        amp *= gain
    return out / tot

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def ease(t):
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3.0 - 2.0 * t)

def to_f(img):
    return np.asarray(img.convert('RGB'), np.float32) / 255.0

def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

def blur(a, sigma):
    if sigma <= 0:
        return a
    return cv2.GaussianBlur(a, (0, 0), sigma)

def text_w(txt, f):
    return f.getlength(txt)

def cap_h(f):
    b = f.getbbox('H', anchor='ls')
    return -b[1]

def wrap(txt, f, max_w):
    out = []
    for para in txt.split('\n'):
        words = para.split(' ')
        cur = ''
        for wd in words:
            t = (cur + ' ' + wd).strip()
            if f.getlength(t) <= max_w or not cur:
                cur = t
            else:
                out.append(cur)
                cur = wd
        out.append(cur)
    return out

def text_box(d, box, txt, fname, size, fill, align='l', lh=1.14, valign='t', fit=True, min_size=8, max_lines=None):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    s = int(size)
    while True:
        f = font(fname, s)
        lines = wrap(txt, f, bw)
        step = cap_h(f) * lh
        if max_lines is not None:
            ok = len(lines) <= max_lines
        else:
            ok = max(text_w(l, f) for l in lines) <= bw and len(lines) * step <= bh
        if (not fit) or ok or s <= min_size:
            break
        s = int(s * 0.94) if s > 14 else s - 1
    total = len(lines) * step
    y = y0 if valign == 't' else (y0 + (bh - total) / 2 if valign == 'm' else y1 - total)
    ch = cap_h(f)
    for l in lines:
        w = text_w(l, f)
        x = x0 if align == 'l' else (x0 + (bw - w) / 2 if align == 'c' else x1 - w)
        d.text((x, y + ch), l, font=f, fill=fill, anchor='ls')
        y += step
    return y, s

def fit_line(d, box, txt, fname, fill, align='c', valign='m', pad=0.0, max_size=1400):
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) * (1 - pad), (y1 - y0) * (1 - pad)
    lo, hi = 6, max_size
    while hi - lo > 1:
        mid = (lo + hi) // 2
        f = font(fname, mid)
        if text_w(txt, f) <= bw and cap_h(f) <= bh:
            lo = mid
        else:
            hi = mid
    f = font(fname, lo)
    w = text_w(txt, f)
    ch = cap_h(f)
    x = x0 if align == 'l' else (x0 + (bw - w) / 2 if align == 'c' else x1 - w)
    y = y0 if valign == 't' else (y0 + (bh - ch) / 2 if valign == 'm' else y1 - ch)
    d.text((x, y + ch), txt, font=f, fill=fill, anchor='ls')
    return lo

def new_layer(w, h, color=(0, 0, 0, 0)):
    return Image.new('RGBA', (int(w), int(h)), color)

def shadow_paste(base, layer, x=0, y=0, soft=10, alpha=0.35, color=(0, 0, 0)):
    a = layer.split()[3]
    sh = Image.new('L', base.size, 0)
    sh.paste(a, (int(x), int(y)))
    if soft > 0:
        sh = sh.filter(ImageFilter.GaussianBlur(soft))
    sh = sh.point(lambda v: int(v * alpha))
    shimg = Image.new('RGBA', base.size, tuple(color) + (0,))
    shimg.putalpha(sh)
    base.alpha_composite(shimg)
    paste_at(base, layer, x, y)

def place(base, layer, cx, cy, rot=0.0, shadow=None):
    if rot:
        layer = layer.rotate(rot, resample=Image.BICUBIC, expand=True)
    x = int(round(cx - layer.size[0] / 2))
    y = int(round(cy - layer.size[1] / 2))
    if shadow:
        shadow_paste(base, layer, x + shadow[0], y + shadow[1], shadow[2], shadow[3])
    else:
        paste_at(base, layer, x, y)

def paste_at(base, layer, x, y):
    x, y = int(round(x)), int(round(y))
    bx0, by0 = max(x, 0), max(y, 0)
    bx1, by1 = min(x + layer.size[0], base.size[0]), min(y + layer.size[1], base.size[1])
    if bx1 <= bx0 or by1 <= by0:
        return
    base.alpha_composite(layer.crop((bx0 - x, by0 - y, bx1 - x, by1 - y)), (bx0, by0))

def circle_pts(cx, cy, r, n=48, ry=None, ang=0.0, a0=0.0, a1=2 * math.pi):
    ry = r if ry is None else ry
    t = np.linspace(a0, a1, n, endpoint=(a1 - a0) < 2 * math.pi - 1e-6)
    x = np.cos(t) * r
    y = np.sin(t) * ry
    c, s = math.cos(ang), math.sin(ang)
    return np.stack([cx + x * c - y * s, cy + x * s + y * c], 1)

def chaikin(pts, iters=2, closed=True):
    p = np.asarray(pts, np.float64)
    for _ in range(iters):
        if closed:
            q = np.roll(p, -1, axis=0)
            a = p * 0.75 + q * 0.25
            b = p * 0.25 + q * 0.75
            p = np.empty((len(a) * 2, 2))
            p[0::2] = a
            p[1::2] = b
        else:
            a = p[:-1] * 0.75 + p[1:] * 0.25
            b = p[:-1] * 0.25 + p[1:] * 0.75
            m = np.empty((len(a) * 2, 2))
            m[0::2] = a
            m[1::2] = b
            p = np.vstack([p[:1], m, p[-1:]])
    return p

def spline(pts, n=10, closed=False):
    p = np.asarray(pts, np.float64)
    if closed:
        p = np.vstack([p[-1:], p, p[:2]])
    else:
        p = np.vstack([p[:1], p, p[-1:]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(p[-2][None, :])
    return np.vstack(out)

def rot_pts(pts, ang, about=(0.0, 0.0)):
    p = np.asarray(pts, np.float64)
    one = p.ndim == 1
    p = np.atleast_2d(p) - about
    c, s = math.cos(ang), math.sin(ang)
    out = np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], 1) + about
    return out[0] if one else out

def grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx / w, yy / h
