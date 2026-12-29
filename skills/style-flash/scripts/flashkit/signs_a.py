import math
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from .core import *
from .ink import halftone_rgba
from . import surfaces as sf

INK = (18, 18, 20, 255)

def pict_triangle(d, cx, cy, s, fill, inner):
    d.polygon([(cx, cy - s * 0.60), (cx + s * 0.64, cy + s * 0.50), (cx - s * 0.64, cy + s * 0.50)], fill=fill)
    d.polygon([(cx, cy - s * 0.27), (cx + s * 0.36, cy + s * 0.36), (cx - s * 0.36, cy + s * 0.36)], fill=inner)
    d.rounded_rectangle((cx - s * 0.05, cy - s * 0.12, cx + s * 0.05, cy + s * 0.13), s * 0.04, fill=fill)
    d.ellipse((cx - s * 0.06, cy + s * 0.18, cx + s * 0.06, cy + s * 0.30), fill=fill)

def pict_prohibit(d, cx, cy, r, color, width=None):
    width = width or r * 0.17
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=int(width))
    a = math.radians(45)
    k = r * 0.72
    d.line((cx - k * math.cos(a), cy - k * math.sin(a), cx + k * math.cos(a), cy + k * math.sin(a)), fill=color, width=int(width))

def icon_moth(d, cx, cy, s, fill):
    for sx in (-1, 1):
        d.polygon([(cx + sx * s * 0.04, cy - s * 0.10), (cx + sx * s * 0.50, cy - s * 0.36), (cx + sx * s * 0.58, cy - s * 0.10), (cx + sx * s * 0.34, cy + s * 0.06)], fill=fill)
        d.polygon([(cx + sx * s * 0.04, cy), (cx + sx * s * 0.36, cy + s * 0.08), (cx + sx * s * 0.32, cy + s * 0.34), (cx + sx * s * 0.22, cy + s * 0.56), (cx + sx * s * 0.13, cy + s * 0.30), (cx + sx * s * 0.03, cy + s * 0.16)], fill=fill)
        d.line((cx + sx * s * 0.02, cy - s * 0.20, cx + sx * s * 0.15, cy - s * 0.38), fill=fill, width=max(1, int(s * 0.03)))
    d.ellipse((cx - s * 0.05, cy - s * 0.22, cx + s * 0.05, cy + s * 0.26), fill=fill)

def icon_beetle(d, cx, cy, s, fill):
    d.ellipse((cx - s * 0.20, cy - s * 0.02, cx + s * 0.20, cy + s * 0.48), fill=fill)
    d.ellipse((cx - s * 0.17, cy - s * 0.25, cx + s * 0.17, cy + s * 0.05), fill=fill)
    d.ellipse((cx - s * 0.11, cy - s * 0.37, cx + s * 0.11, cy - s * 0.18), fill=fill)
    for sx in (-1, 1):
        d.line([(cx + sx * s * 0.05, cy - s * 0.34), (cx + sx * s * 0.17, cy - s * 0.46), (cx + sx * s * 0.08, cy - s * 0.60)], fill=fill, width=max(1, int(s * 0.05)), joint='curve')
        for (y0, x1, y1) in ((-0.17, 0.40, -0.32), (-0.06, 0.47, -0.02), (0.06, 0.42, 0.28)):
            d.line([(cx + sx * s * 0.14, cy + s * y0), (cx + sx * s * x1, cy + s * y1)], fill=fill, width=max(1, int(s * 0.035)))

def icon_jelly(d, cx, cy, s, fill):
    d.pieslice((cx - s * 0.38, cy - s * 0.44, cx + s * 0.38, cy + s * 0.32), 180, 360, fill=fill)
    for i in range(-3, 4):
        x = cx + i * s * 0.095
        pts = [(x, cy - s * 0.06)] + [(x + s * 0.035 * math.sin(k * 1.3 + i), cy - s * 0.06 + k * s * 0.11) for k in range(1, 6)]
        d.line(pts, fill=fill, width=max(1, int(s * 0.03)), joint='curve')

def icon_lily(d, cx, cy, s, fill):
    for k in range(6):
        a = k * math.pi / 3
        pts = []
        for sg in (1, -1):
            ts = np.linspace(0, 1, 12) if sg == 1 else np.linspace(1, 0, 12)
            for t in ts:
                w = math.sin(math.pi * t) * s * 0.10
                l = t * s * 0.46
                px, py = math.sin(a) * l, -math.cos(a) * l
                nx, ny = math.cos(a), math.sin(a)
                pts.append((cx + px + sg * nx * w, cy + s * 0.10 + py + sg * ny * w))
        d.polygon(pts, fill=fill)
    d.ellipse((cx - s * 0.06, cy + s * 0.04, cx + s * 0.06, cy + s * 0.16), fill=fill)
    d.line((cx, cy + s * 0.12, cx, cy + s * 0.56), fill=fill, width=max(1, int(s * 0.045)))

def icon_paw(d, cx, cy, s, fill):
    d.ellipse((cx - s * 0.21, cy - s * 0.02, cx + s * 0.21, cy + s * 0.32), fill=fill)
    for (x, y) in ((-0.25, -0.10), (-0.09, -0.27), (0.09, -0.27), (0.25, -0.10)):
        d.ellipse((cx + x * s - s * 0.075, cy + y * s - s * 0.095, cx + x * s + s * 0.075, cy + y * s + s * 0.095), fill=fill)

def icon_bolt(d, cx, cy, s, fill):
    d.polygon([(cx + s * 0.08, cy - s * 0.48), (cx - s * 0.22, cy + s * 0.06), (cx - s * 0.02, cy + s * 0.06), (cx - s * 0.10, cy + s * 0.48), (cx + s * 0.22, cy - s * 0.08), (cx + s * 0.02, cy - s * 0.08)], fill=fill)

def icon_arrow(d, cx, cy, s, ang, fill):
    pts = np.array([(-0.46, -0.10), (0.06, -0.10), (0.06, -0.28), (0.46, 0.0), (0.06, 0.28), (0.06, 0.10), (-0.46, 0.10)]) * s
    pts = rot_pts(pts, ang) + (cx, cy)
    d.polygon([tuple(p) for p in pts], fill=fill)

def icon_bfly(d, cx, cy, s, fill):
    for sx in (-1, 1):
        d.polygon([(cx + sx * s * 0.03, cy - s * 0.08), (cx + sx * s * 0.46, cy - s * 0.40), (cx + sx * s * 0.60, cy - s * 0.16), (cx + sx * s * 0.40, cy + s * 0.02)], fill=fill)
        d.polygon([(cx + sx * s * 0.03, cy - s * 0.02), (cx + sx * s * 0.40, cy + s * 0.04), (cx + sx * s * 0.36, cy + s * 0.32), (cx + sx * s * 0.20, cy + s * 0.44), (cx + sx * s * 0.15, cy + s * 0.26), (cx + sx * s * 0.03, cy + s * 0.14)], fill=fill)
        d.line((cx + sx * s * 0.02, cy - s * 0.18, cx + sx * s * 0.16, cy - s * 0.42), fill=fill, width=max(1, int(s * 0.025)))
        d.ellipse((cx + sx * s * 0.16 - s * 0.03, cy - s * 0.45, cx + sx * s * 0.16 + s * 0.03, cy - s * 0.39), fill=fill)
    d.ellipse((cx - s * 0.045, cy - s * 0.20, cx + s * 0.045, cy + s * 0.26), fill=fill)

def icon_bird(d, cx, cy, s, fill):
    d.polygon([(cx - s * 0.10, cy), (cx + s * 0.12, cy - s * 0.06), (cx + s * 0.30, cy - s * 0.02), (cx + s * 0.12, cy + s * 0.06), (cx - s * 0.10, cy + s * 0.04), (cx - s * 0.50, cy + s * 0.22), (cx - s * 0.30, cy + s * 0.02), (cx - s * 0.50, cy - s * 0.18)], fill=fill)
    d.polygon([(cx - s * 0.02, cy - s * 0.04), (cx + s * 0.16, cy - s * 0.10), (cx - s * 0.10, cy - s * 0.46)], fill=fill)
    d.polygon([(cx - s * 0.02, cy + s * 0.04), (cx + s * 0.16, cy + s * 0.08), (cx - s * 0.06, cy + s * 0.44)], fill=fill)

def icon_ray(d, cx, cy, s, fill):
    d.polygon([(cx + s * 0.46, cy), (cx + s * 0.20, cy - s * 0.20), (cx + s * 0.02, cy - s * 0.62), (cx - s * 0.14, cy - s * 0.20), (cx - s * 0.34, cy), (cx - s * 0.14, cy + s * 0.20), (cx + s * 0.02, cy + s * 0.62), (cx + s * 0.20, cy + s * 0.20)], fill=fill)
    d.line((cx - s * 0.34, cy, cx - s * 0.66, cy), fill=fill, width=max(1, int(s * 0.03)))
    for sx in (-1, 1):
        d.polygon([(cx + s * 0.34, cy + sx * s * 0.10), (cx + s * 0.50, cy + sx * s * 0.16), (cx + s * 0.38, cy + sx * s * 0.20)], fill=fill)

def icon_bat(d, cx, cy, s, fill):
    for sx in (-1, 1):
        d.polygon([(cx + sx * s * 0.04, cy - s * 0.08), (cx + sx * s * 0.30, cy - s * 0.30), (cx + sx * s * 0.62, cy - s * 0.16), (cx + sx * s * 0.50, cy - s * 0.04), (cx + sx * s * 0.40, cy + s * 0.12), (cx + sx * s * 0.28, cy + s * 0.02), (cx + sx * s * 0.16, cy + s * 0.16), (cx + sx * s * 0.04, cy + s * 0.08)], fill=fill)
        d.polygon([(cx + sx * s * 0.02, cy - s * 0.16), (cx + sx * s * 0.09, cy - s * 0.36), (cx + sx * s * 0.12, cy - s * 0.14)], fill=fill)
    d.ellipse((cx - s * 0.07, cy - s * 0.16, cx + s * 0.07, cy + s * 0.14), fill=fill)

ICONS = {'moth': icon_moth, 'beetle': icon_beetle, 'jelly': icon_jelly, 'lily': icon_lily, 'paw': icon_paw, 'bolt': icon_bolt, 'bfly': icon_bfly, 'bird': icon_bird, 'ray': icon_ray, 'bat': icon_bat}

def over(base, layer, cx, cy, rot=0.0, shadow=None):
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    place(img, layer, cx, cy, rot, shadow)
    return to_f(img)

def torn_poly(x0, y0, x1, y1, r, rough=1.0, sides='trbl'):
    k = (y1 - y0) / 100.0 * rough
    def edge(p, q, torn):
        ln = math.hypot(q[0] - p[0], q[1] - p[1])
        n = max(10, int(ln / (1.6 * k)))
        t = np.linspace(0, 1, n)
        pts = np.stack([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t], 1)
        if torn:
            nrm = np.array([-(q[1] - p[1]), q[0] - p[0]]) / (ln + 1e-9)
            walk = np.cumsum(r.normal(0, 1, n))
            walk -= np.linspace(walk[0], walk[-1], n)
            walk = walk / (np.abs(walk).max() + 1e-9)
            off = (walk * 3.2 + r.normal(0, 0.9, n)) * k
            pts = pts + nrm[None, :] * off[:, None]
        return pts
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return np.vstack([edge(c[i], c[(i + 1) % 4], 'trbl'[i] in sides)[:-1] for i in range(4)])

def crackle_map(h, w, r, n=150, width=0.8, s=3):
    hh, ww = h // s + 1, w // s + 1
    pts = np.stack([r.uniform(0, ww, n), r.uniform(0, hh, n)], 1)
    gx, gy = np.meshgrid(np.arange(ww), np.arange(hh))
    d, _ = cKDTree(pts).query(np.stack([gx.ravel(), gy.ravel()], 1), k=2)
    e = np.exp(-((d[:, 1] - d[:, 0]).reshape(hh, ww) / width) ** 2).astype(np.float32)
    return cv2.resize(e, (w, h), interpolation=cv2.INTER_LINEAR)

def warn_label(W, H, r, t, header='#f26a1b', wall='#1f4a45', scale=1.0):
    base = sf.painted(H, W, r, wall)
    u = H / 100.0
    lw, lh = int(W * 1.22 * scale), int(H * 1.46 * scale)
    L = new_layer(lw, lh)
    d = ImageDraw.Draw(L)
    rad = 3.2 * u
    bw = 1.0 * u
    d.rounded_rectangle((0, 0, lw - 1, lh - 1), rad, fill=(244, 243, 238, 255))
    d.rounded_rectangle((bw, bw, lw - 1 - bw, lh - 1 - bw), rad * 0.75, outline=INK, width=int(0.9 * u))
    hh = lh * 0.19
    d.rounded_rectangle((bw, bw, lw - 1 - bw, hh), rad * 0.75, fill=u8c(header) + (255,))
    d.rectangle((bw, hh - rad, lw - 1 - bw, hh), fill=u8c(header) + (255,))
    d.line((bw, hh, lw - 1 - bw, hh), fill=INK, width=int(0.9 * u))
    tw = hh * 0.60
    pict_triangle(d, bw * 2.6 + tw * 0.5, hh * 0.53, tw, INK, u8c(header) + (255,))
    fit_line(d, (bw * 2.6 + tw * 1.08, bw * 2.0, lw - bw * 2.6, hh - bw * 2.0), 'WARNING', 'anton', INK, align='l', valign='m')
    cx0, cx1 = bw * 3.0, lw - bw * 3.0
    cy0 = hh + 3.2 * u
    colw = (cx1 - cx0) * 0.36
    bx1 = cx0 + colw
    by1 = cy0 + colw * 0.95
    d.rectangle((cx0, cy0, bx1, by1), outline=INK, width=int(0.5 * u))
    pcx, pcy = (cx0 + bx1) / 2.0, (cy0 + by1) / 2.0
    ICONS[t['icon']](d, pcx, pcy, colw * 0.62, INK)
    pict_prohibit(d, pcx, pcy, colw * 0.36, u8c('#d9281c') + (255,))
    fit_line(d, (cx0, by1 + 1.6 * u, bx1, by1 + 6.4 * u), t['caption'], 'barlow_xb', INK, align='c', valign='t')
    rx0 = bx1 + 3.2 * u
    y, _ = text_box(d, (rx0, cy0, cx1, cy0 + 10 * u), t['head'], 'barlow_xb', 8.5 * u, INK, lh=1.02, max_lines=2)
    y, _ = text_box(d, (rx0, y + 2.4 * u, cx1, y + 2.4 * u + 30 * u), t['body'], 'pop_m', 4.0 * u, (28, 28, 30, 255), lh=1.24)
    y, _ = text_box(d, (rx0, y + 3.4 * u, cx1, y + 3.4 * u + 10 * u), t['head2'], 'barlow_xb', 8.5 * u, INK, lh=1.02, max_lines=2)
    text_box(d, (rx0, y + 2.4 * u, cx1, y + 2.4 * u + 28 * u), t['body2'], 'pop_m', 4.0 * u, (28, 28, 30, 255), lh=1.24)
    text_box(d, (cx0, lh - bw * 3.0 - 2.6 * u, cx1, lh - bw * 3.0), t['footer'], 'barlow_sb', 1.9 * u, (28, 28, 30, 255), fit=False)
    img = over(base, L, W * (0.5 + r.uniform(-0.10, 0.10)), H * (0.5 + r.uniform(-0.06, 0.24)), rot=r.uniform(-3.5, 3.5), shadow=(int(2 * u), int(4 * u), int(3 * u), 0.35))
    return sf.wear(img, r, dirt=0.16)

def caution_tag(W, H, r, t, wall='#e6e2d6', tag='#f5c21b'):
    base = sf.plaster(H, W, r, wall)
    u = H / 100.0
    lw, lh = int(W * 0.62), int(H * 1.08)
    L = new_layer(lw, lh, u8c(tag) + (255,))
    d = ImageDraw.Draw(L)
    text_box(d, (6 * u, 7 * u, lw - 6 * u, 25 * u), t['tag'], 'barlow_k', 22 * u, INK, align='c', valign='m', lh=1.0)
    text_box(d, (6 * u, 26 * u, lw - 6 * u, 40 * u), t['tagline'], 'barlow_xb', 13 * u, INK, align='c', valign='m', lh=1.0)
    cx, cy, rr_ = lw / 2.0, 56 * u, 13 * u
    d.ellipse((cx - rr_, cy - rr_, cx + rr_, cy + rr_), outline=INK, width=int(0.9 * u))
    ICONS[t['icon']](d, cx, cy, rr_ * 1.25, INK)
    y = 74 * u
    for i, s in enumerate(t['steps']):
        d.ellipse((7 * u, y, 10.4 * u, y + 3.4 * u), outline=INK, width=int(0.35 * u))
        d.text((8.7 * u, y + 1.7 * u), str(i + 1), font=font('barlow_b', 2.6 * u), fill=INK, anchor='mm')
        text_box(d, (12 * u, y - 0.2 * u, lw - 6 * u, y + 6.4 * u), s, 'barlow_sb', 3.0 * u, INK, lh=1.16)
        y += 7.6 * u
    img = over(base, L, W * r.uniform(0.28, 0.72), H * 0.5, rot=r.uniform(-4, 4), shadow=(int(3 * u), int(5 * u), int(6 * u), 0.30))
    return sf.wear(img, r, dirt=0.20)

def caution_cyan(W, H, r, t, wall='#14332f', body='#bfe0ee', header='#f5c21b'):
    base = sf.painted(H, W, r, wall)
    u = H / 100.0
    lw, lh = int(W * 1.30), int(H * 1.45)
    L = new_layer(lw, lh)
    d = ImageDraw.Draw(L)
    rad = 3.0 * u
    bw = 0.9 * u
    ink = (16, 24, 40, 255)
    d.rounded_rectangle((0, 0, lw - 1, lh - 1), rad, fill=u8c(body) + (255,), outline=ink, width=int(bw))
    hh = lh * 0.19
    d.rounded_rectangle((bw / 2, bw / 2, lw - 1 - bw / 2, hh), rad * 0.8, fill=u8c(header), outline=ink, width=int(bw))
    d.rectangle((bw, hh - rad, lw - 1 - bw, hh), fill=u8c(header))
    d.line((bw, hh, lw - 1 - bw, hh), fill=ink, width=int(bw))
    tw = hh * 0.6
    pict_triangle(d, bw * 2.4 + tw * 0.5, hh * 0.53, tw, ink, u8c(header))
    fit_line(d, (bw * 2.4 + tw * 1.08, bw * 1.8, lw - bw * 2.4, hh - bw * 1.8), 'CAUTION', 'anton', ink, align='l', valign='m')
    cx0, cx1 = bw * 3, lw - bw * 3
    cy0 = hh + 3 * u
    colw = (cx1 - cx0) * 0.40
    bx1 = cx0 + colw
    by1 = lh - bw * 3 - 7 * u
    d.rectangle((cx0, cy0, bx1, by1), outline=ink, width=int(0.6 * u))
    pcx, pcy = (cx0 + bx1) / 2.0, (cy0 + by1) / 2.0
    ICONS[t['icon']](d, pcx, pcy, colw * 0.75, (24, 40, 110, 255))
    pict_prohibit(d, pcx, pcy, colw * 0.36, u8c('#d9281c') + (255,))
    fit_line(d, (cx0, by1 + 1.4 * u, bx1, by1 + 6.4 * u), t['caption'], 'barlow_xb', ink, align='c', valign='t')
    rx0 = bx1 + 3.5 * u
    d.line((bx1 + 1.7 * u, cy0, bx1 + 1.7 * u, lh - bw * 3), fill=ink, width=int(0.6 * u))
    y, _ = text_box(d, (rx0, cy0, cx1, cy0 + 12 * u), t['keep'], 'barlow_xb', 11 * u, ink, lh=1.0, max_lines=2)
    text_box(d, (rx0, y + 2.5 * u, cx1, lh - bw * 3 - 2 * u), t['keep_body'], 'pop_sb', 4.6 * u, ink, lh=1.24)
    img = over(base, L, W * (0.5 + r.uniform(-0.06, 0.06)), H * (0.5 + r.uniform(-0.05, 0.22)), rot=r.uniform(-2.5, 2.5), shadow=(int(2 * u), int(4 * u), int(3 * u), 0.35))
    return sf.wear(img, r, dirt=0.15)

def torn_layers(W, H, r, t, wall='#16302d', paper_c='#efece2', poster='#2f6b4f', ink=(236, 236, 226, 255)):
    base = sf.painted(H, W, r, wall)
    u = H / 100.0
    L1 = new_layer(W, H)
    ImageDraw.Draw(L1).polygon([tuple(p) for p in torn_poly(-0.12 * W, 0.10 * H, 0.80 * W, 1.15 * H, r, sides='tr')], fill=u8c(paper_c) + (255,))
    L2 = new_layer(W, H)
    d2 = ImageDraw.Draw(L2)
    pts = [tuple(p) for p in torn_poly(0.40 * W, -0.12 * H, 1.16 * W, 0.78 * H, r, sides='lb')]
    d2.polygon(pts, fill=(240, 238, 230, 255), outline=(240, 238, 230, 255), width=int(2.6 * u))
    d2.polygon(pts, fill=u8c(poster) + (255,))
    fit_line(d2, (0.50 * W, 0.10 * H, 1.08 * W, 0.44 * H), t['stencil'], 'stencil', ink, align='c')
    text_box(d2, (0.52 * W, 0.50 * H, 1.02 * W, 0.70 * H), t['sign2'], 'barlow_sb', 4.4 * u, ink, lh=1.2)
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    shadow_paste(img, L1, int(2 * u), int(3 * u), int(2.5 * u), 0.45)
    shadow_paste(img, L2, int(3 * u), int(5 * u), int(3 * u), 0.45)
    return sf.wear(to_f(img), r, dirt=0.25, fade=0.18)

def type_do_not(W, H, r, t, bg='#e9edf2', accent='#d8281c', band='#1c4fa0'):
    base = sf.paper(H, W, r, bg)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    BL = new_layer(W, H)
    gd = ImageDraw.Draw(BL)
    x0 = int(0.70 * W)
    for i in range(W - x0):
        k = i / float(W - x0)
        gd.line((x0 + i, 0, x0 + i, H), fill=u8c(mix('#c4dcf0', band, k)) + (255,))
    img.alpha_composite(BL)
    d = ImageDraw.Draw(img)
    fit_line(d, (0.03 * W, -0.06 * H, 0.80 * W, 0.36 * H), t['tag'], 'anton', u8c(accent), align='l', valign='m')
    y = 0.42 * H
    for s in (t['tagline'], t['caption']):
        text_box(d, (0.05 * W, y, 0.62 * W, y + 0.09 * H), s, 'barlow_xb', 7 * u, (20, 20, 22, 255), lh=1.0)
        y += 0.115 * H
    text_box(d, (0.05 * W, y + 0.03 * H, 0.60 * W, y + 0.30 * H), t['body'], 'pop_sb', 3.6 * u, (30, 30, 32, 255), lh=1.25)
    text_box(d, (0.05 * W, 0.90 * H, 0.66 * W, 0.97 * H), t['footer'], 'barlow_sb', 2.2 * u, (20, 20, 22, 255), fit=False)
    return sf.wear(to_f(img), r, dirt=0.14)

def type_big(W, H, r, t, bg='#f3f2ee', ink=(14, 16, 22, 255), accent='#ff4f9a'):
    base = sf.paper(H, W, r, bg)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    xx, yy = grid(H, W)
    tone = 0.62 * smoothstep(0.55, 0.0, xx) * smoothstep(0.25, 1.0, yy)
    img.alpha_composite(halftone_rgba(W, H, tone, accent, 13 * H / 720.0, 3))
    L = new_layer(W, H)
    d = ImageDraw.Draw(L)
    fit_line(d, (0.02 * W, -0.12 * H, 1.02 * W, 0.70 * H), t['big'], 'archivo', ink, align='c', valign='m')
    fit_line(d, (0.28 * W, 0.60 * H, 1.04 * W, 1.08 * H), t['big2'], 'archivo', ink, align='c', valign='m')
    img.alpha_composite(L)
    d = ImageDraw.Draw(img)
    text_box(d, (0.04 * W, 0.74 * H, 0.30 * W, 0.96 * H), t['body'], 'pop_sb', 2.6 * u, (30, 60, 150, 255), lh=1.3)
    return sf.wear(to_f(img), r, dirt=0.12)

def halftone_field(W, H, r, t, bg='#d9dbd6', ink=(30, 30, 32, 255), accent='#d9281c'):
    base = sf.paper(H, W, r, bg)
    xx, yy = grid(H, W)
    tone = np.clip(0.12 + 0.85 * smoothstep(0.05, 0.95, xx * 0.85 + (1.0 - yy) * 0.25), 0, 1)
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    img.alpha_composite(halftone_rgba(W, H, tone, ink, 15 * H / 720.0, 5, rk=0.55))
    d = ImageDraw.Draw(img)
    d.polygon([(0.62 * W, -0.05 * H), (1.05 * W, 0.55 * H), (0.55 * W, 0.55 * H)], fill=u8c(accent) + (255,))
    d.rectangle((0, 0.66 * H, W, 0.80 * H), fill=(245, 245, 240, 255))
    fit_line(d, (0.08 * W, 0.675 * H, 0.98 * W, 0.785 * H), t['caption'] + '  /  ' + t['head'], 'barlow_xb', ink, align='l')
    return sf.wear(to_f(img), r, dirt=0.16)

def crackle(W, H, r, t, glaze='#efeee8', crack='#2a2622'):
    base = sf.paper(H, W, r, glaze, blotch=0.03)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    L = new_layer(W, H)
    d = ImageDraw.Draw(L)
    fit_line(d, (0.04 * W, 0.18 * H, 0.96 * W, 0.62 * H), t['big'], 'anton', (70, 110, 150, 120), align='c')
    text_box(d, (0.10 * W, 0.66 * H, 0.90 * W, 0.84 * H), t['body'], 'pop_sb', 4.4 * u, (70, 110, 150, 120), align='c', lh=1.24)
    img.alpha_composite(L)
    out = to_f(img)
    c = np.maximum(crackle_map(H, W, r, 90, 0.9), 0.8 * crackle_map(H, W, r, 420, 0.7))
    c = np.clip(c, 0, 1)[..., None]
    f = fbm(H, W, 200, r, 3)[..., None]
    out = out * (0.90 + 0.12 * f)
    out = out * (1.0 - 0.85 * c) + hexc(crack)[None, None, :] * 0.85 * c
    return sf.wear(out, r, dirt=0.14, scratch=0.1)

def plastic_red(W, H, r, t, color='#d81e1e'):
    base = sf.plastic(H, W, r, color)
    u = H / 100.0
    lw, lh = int(W * 0.66), int(H * 0.80)
    L = new_layer(lw, lh)
    d = ImageDraw.Draw(L)
    d.rounded_rectangle((0, 0, lw - 1, lh - 1), 2.4 * u, fill=(236, 232, 238, 255))
    cx, cy, rr_ = lw / 2.0, lh / 2.0, lh * 0.36
    d.ellipse((cx - rr_, cy - rr_, cx + rr_, cy + rr_), outline=(214, 206, 222, 255), width=int(1.6 * u))
    d.ellipse((cx - rr_ * 0.72, cy - rr_ * 0.72, cx + rr_ * 0.72, cy + rr_ * 0.72), outline=(222, 214, 228, 255), width=int(0.8 * u))
    ICONS[t['icon']](d, cx, cy, rr_ * 1.0, (196, 186, 210, 255))
    fit_line(d, (8 * u, 5 * u, lw - 8 * u, 15 * u), t['caption'], 'barlow_xb', (150, 140, 170, 255), align='l')
    text_box(d, (8 * u, lh - 16 * u, lw - 8 * u, lh - 5 * u), t['body'], 'barlow_sb', 3.4 * u, (150, 140, 170, 255), lh=1.2)
    img = over(base, L, W * r.uniform(0.35, 0.65), H * r.uniform(0.4, 0.6), rot=r.uniform(-5, 5), shadow=(int(2 * u), int(4 * u), int(4 * u), 0.3))
    return img

def metal_stencil(W, H, r, t, color='#9ea4a6', ink=(22, 24, 26, 255)):
    base = sf.metal(H, W, r, color)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    L = new_layer(W, H)
    d = ImageDraw.Draw(L)
    fit_line(d, (0.06 * W, 0.14 * H, 0.94 * W, 0.56 * H), t['stencil'], 'stencil', ink, align='c')
    fit_line(d, (0.06 * W, 0.62 * H, 0.60 * W, 0.78 * H), t['caption'], 'stencil', ink, align='l')
    text_box(d, (0.62 * W, 0.62 * H, 0.95 * W, 0.86 * H), t['sign2'], 'barlow_sb', 3.4 * u, ink, lh=1.2)
    for (x, y) in ((0.05, 0.08), (0.95, 0.08), (0.05, 0.92), (0.95, 0.92)):
        cx, cy, rr_ = x * W, y * H, 2.2 * u
        d.ellipse((cx - rr_, cy - rr_, cx + rr_, cy + rr_), fill=(70, 74, 78, 255), outline=(40, 42, 44, 255), width=int(0.4 * u))
        a = r.uniform(0, math.pi)
        d.line((cx - rr_ * 0.7 * math.cos(a), cy - rr_ * 0.7 * math.sin(a), cx + rr_ * 0.7 * math.cos(a), cy + rr_ * 0.7 * math.sin(a)), fill=(30, 32, 34, 255), width=int(0.5 * u))
    img.alpha_composite(L)
    return sf.wear(to_f(img), r, dirt=0.25, fade=0.05, scratch=0.6)

def concrete_sign(W, H, r, t, color='#8f9c90', sign='#f26a1b'):
    base = sf.concrete(H, W, r, color)
    u = H / 100.0
    lw, lh = int(W * 0.50), int(H * 0.78)
    L = new_layer(lw, lh)
    d = ImageDraw.Draw(L)
    d.rounded_rectangle((0, 0, lw - 1, lh - 1), 2.0 * u, fill=u8c(sign) + (255,), outline=(245, 243, 236, 255), width=int(1.2 * u))
    text_box(d, (5 * u, 7 * u, lw - 5 * u, 26 * u), t['sign'], 'barlow_xb', 13 * u, (250, 248, 240, 255), align='c', valign='m', lh=1.0)
    d.line((6 * u, 29 * u, lw - 6 * u, 29 * u), fill=(250, 248, 240, 255), width=int(0.5 * u))
    text_box(d, (6 * u, 33 * u, lw - 6 * u, 50 * u), t['sign2'], 'barlow_sb', 4.4 * u, (250, 248, 240, 255), align='c', valign='m', lh=1.2)
    ICONS[t['icon']](d, lw / 2.0, 62 * u, 16 * u, (250, 248, 240, 255))
    text_box(d, (6 * u, lh - 9 * u, lw - 6 * u, lh - 4 * u), t['caption'], 'barlow_b', 3.4 * u, (250, 248, 240, 255), align='c', fit=False)
    img = over(base, L, W * r.uniform(0.35, 0.65), H * r.uniform(0.42, 0.58), rot=r.uniform(-3, 3), shadow=(int(2 * u), int(3 * u), int(2.5 * u), 0.35))
    return sf.wear(img, r, dirt=0.2)

def keep_out(W, H, r, t, wall='#14332f', header='#f5c21b'):
    base = sf.painted(H, W, r, wall)
    u = H / 100.0
    lw, lh = int(W * 1.10), int(H * 1.30)
    L = new_layer(lw, lh)
    d = ImageDraw.Draw(L)
    rad = 3.0 * u
    bw = 0.9 * u
    d.rounded_rectangle((0, 0, lw - 1, lh - 1), rad, fill=(244, 243, 238, 255), outline=INK, width=int(bw))
    hh = lh * 0.18
    d.rounded_rectangle((bw / 2, bw / 2, lw - 1 - bw / 2, hh), rad * 0.8, fill=u8c(header), outline=INK, width=int(bw))
    d.rectangle((bw, hh - rad, lw - 1 - bw, hh), fill=u8c(header))
    d.line((bw, hh, lw - 1 - bw, hh), fill=INK, width=int(bw))
    tw = hh * 0.6
    pict_triangle(d, bw * 2.6 + tw * 0.5, hh * 0.53, tw, INK, u8c(header))
    fit_line(d, (bw * 2.6 + tw * 1.08, bw * 2.0, lw - bw * 2.6, hh - bw * 2.0), 'CAUTION', 'anton', INK, align='l', valign='m')
    cx0, cx1 = bw * 3.2, lw - bw * 3.2
    cy0 = hh + 4 * u
    colw = (cx1 - cx0) * 0.42
    bx1 = cx0 + colw
    by1 = lh - bw * 3.4 - 8 * u
    d.rectangle((cx0, cy0, bx1, by1), outline=INK, width=int(0.5 * u))
    dx0, dy0 = cx0 + colw * 0.14, cy0 + (by1 - cy0) * 0.08
    dx1, dy1 = cx0 + colw * 0.60, by1 - (by1 - cy0) * 0.08
    d.rectangle((dx0, dy0, dx1, dy1), outline=INK, width=int(0.45 * u))
    d.polygon([(dx1, dy0), (dx1 + colw * 0.20, dy0 + (dy1 - dy0) * 0.06), (dx1 + colw * 0.20, dy1 - (dy1 - dy0) * 0.06), (dx1, dy1)], outline=INK, width=int(0.45 * u))
    d.ellipse((dx1 - colw * 0.07, (dy0 + dy1) / 2 - colw * 0.02, dx1 - colw * 0.03, (dy0 + dy1) / 2 + colw * 0.02), fill=INK)
    fit_line(d, (cx0, by1 + 1.6 * u, bx1, by1 + 6.6 * u), t['caption'], 'barlow_xb', INK, align='c', valign='t')
    rx0 = bx1 + 3.4 * u
    y, _ = text_box(d, (rx0, cy0, cx1, cy0 + 12 * u), t['keep'], 'barlow_xb', 11 * u, INK, lh=1.0, max_lines=2)
    y, _ = text_box(d, (rx0, y + 2.4 * u, cx1, y + 2.4 * u + 22 * u), t['keep_body'], 'pop_sb', 4.4 * u, INK, lh=1.26)
    text_box(d, (rx0, y + 4 * u, cx1, lh - bw * 3.4 - 2 * u), t['body2'], 'pop_m', 4.0 * u, (30, 30, 32, 255), lh=1.26)
    img = over(base, L, W * (0.5 + r.uniform(-0.06, 0.06)), H * (0.5 + r.uniform(-0.04, 0.20)), rot=r.uniform(-2.5, 2.5), shadow=(int(2 * u), int(4 * u), int(3 * u), 0.35))
    return sf.wear(img, r, dirt=0.15)

ARCH = {
    'warn_label': warn_label,
    'caution_tag': caution_tag,
    'caution_cyan': caution_cyan,
    'torn_layers': torn_layers,
    'type_do_not': type_do_not,
    'type_big': type_big,
    'halftone_field': halftone_field,
    'crackle': crackle,
    'plastic_red': plastic_red,
    'metal_stencil': metal_stencil,
    'concrete_sign': concrete_sign,
    'keep_out': keep_out,
}
