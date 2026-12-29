import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
from .core import *
from . import surfaces as sf
from .signs_a import ICONS, shadow_paste
from .creatures import Canvas, SUBJECTS

SUBJ_OF = {'moth': 'luna-moth', 'beetle': 'stag-beetle', 'jelly': 'moon-jelly', 'lily': 'lily', 'bfly': 'swallowtail', 'bird': 'swallow', 'ray': 'manta', 'bat': 'bat'}

def subject_sprite(name, ph, size, color, mode='solid'):
    cv = Canvas(size, size, 2)
    SUBJECTS[name]().draw(cv, ph)
    T, L = cv.finish()
    a = np.clip(T + L, 0.0, 1.0)
    if mode == 'solid':
        alpha = np.clip((a - 0.18) / 0.14, 0.0, 1.0)
    else:
        m = (a > 0.18).astype(np.uint8)
        k = max(1, size // 150)
        ker = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
        alpha = np.clip((cv2.dilate(m, ker) - cv2.erode(m, ker)).astype(np.float32) + L, 0.0, 1.0)
    out = np.zeros((size, size, 4), np.uint8)
    out[..., :3] = u8c(color)[:3]
    out[..., 3] = to_u8(alpha)
    return Image.fromarray(out, 'RGBA')

def paste_icon(img, icon, cx, cy, s, fill, ang):
    n = int(s * 2.8) + 4
    L = new_layer(n, n)
    icon(ImageDraw.Draw(L), n / 2.0, n / 2.0, s, fill)
    L = L.rotate(ang, resample=Image.BICUBIC)
    paste_at(img, L, cx - n / 2.0, cy - n / 2.0)

def leaf_poly(cx, cy, ln, wd, ang, n=14):
    s = np.linspace(0, 1, n)
    w = wd * np.sin(np.pi * s ** 0.8) ** 0.9
    c, sn = math.cos(ang), math.sin(ang)
    px = cx + (s * ln) * c
    py = cy + (s * ln) * sn
    left = np.stack([px - sn * w, py + c * w], 1)
    right = np.stack([px + sn * w, py - c * w], 1)
    return [tuple(p) for p in np.concatenate([left, right[::-1]])]

def night_sky(W, H, r, t):
    u = H / 100.0
    s = W / 1080.0
    xx, yy = grid(H, W)
    top, bot = hexc('#04060f'), hexc('#0e1d38')
    img = top[None, None, :] * (1.0 - yy[..., None]) + bot[None, None, :] * yy[..., None]
    img = img * (0.85 + 0.3 * fbm(H, W, 300, r, 4))[..., None]
    st = np.zeros((H, W), np.float32)
    n = 1100
    xs = np.clip(r.uniform(0, W, n).astype(np.int32), 0, W - 1)
    ys = np.clip(r.uniform(0, H, n).astype(np.int32), 0, H - 1)
    np.add.at(st, (ys, xs), (r.random(n).astype(np.float32) ** 6 + 0.04))
    stars = np.clip(cv2.GaussianBlur(st, (0, 0), 1.4 * s) * 9.0 + cv2.GaussianBlur(st, (0, 0), 5.0 * s) * 30.0, 0, 1)
    img = img + stars[..., None] * np.array([0.85, 0.92, 1.0], np.float32)
    cx, cy, R = 0.72 * W, 0.30 * H, 0.34 * H
    X = xx * W - cx
    Y = yy * H - cy
    d = np.sqrt(X * X + Y * Y) / R
    disc = np.clip((1.0 - d) * R / 1.5, 0.0, 1.0)
    maria = smoothstep(0.42, 0.62, fbm(H, W, 110, r, 4))
    m = (0.86 - 0.26 * maria) * (1.0 - 0.22 * np.clip(d, 0, 1) ** 2)
    moon = hexc('#ece8d8')[None, None, :] * m[..., None]
    glow = np.exp(-(np.clip(d - 1.0, 0, None) * R / (0.30 * H)) ** 2) * (1.0 - disc)
    img = img * (1.0 - disc[..., None]) + moon * disc[..., None] + glow[..., None] * np.array([0.10, 0.13, 0.20], np.float32)
    im = Image.fromarray(to_u8(np.clip(img, 0, 1))).convert('RGBA')
    d2 = ImageDraw.Draw(im)
    k = 9
    pts = np.stack([r.uniform(0.04, 0.56, k) * W, r.uniform(0.05, 0.95, k) * H], 1)
    for a, b in zip(pts[:-1], pts[1:]):
        d2.line((a[0], a[1], b[0], b[1]), fill=(170, 190, 230, 90), width=max(1, int(0.15 * u)))
    for p in pts:
        rr_ = 0.7 * u
        d2.ellipse((p[0] - rr_, p[1] - rr_, p[0] + rr_, p[1] + rr_), fill=(235, 240, 255, 255))
    text_box(d2, (4 * u, H - 9 * u, 70 * u, H - 4 * u), t['map_label'] + '   22:00   MOON 94%', 'plex_m', 2.8 * u, (150, 170, 210, 230), fit=False)
    return to_f(im)

def porch_light(W, H, r, t, wall='#18221e'):
    u = H / 100.0
    base = sf.painted(H, W, r, wall, var=0.10, chips=0.3)
    xx, yy = grid(H, W)
    lx, ly = 0.22 * W, 0.26 * H
    d2 = ((xx * W - lx)) ** 2 + ((yy * H - ly)) ** 2
    glow = np.exp(-d2 / (0.42 * H) ** 2)
    core = np.exp(-d2 / (0.06 * H) ** 2)
    warm = hexc('#ffb04a')
    img = base * (0.55 + 0.9 * glow)[..., None] + warm[None, None, :] * (0.55 * glow + 0.6 * core)[..., None]
    im = Image.fromarray(to_u8(np.clip(img, 0, 1))).convert('RGBA')
    d = ImageDraw.Draw(im)
    d.rectangle((lx - 5 * u, ly - 9 * u, lx + 5 * u, ly - 2 * u), fill=(24, 24, 26, 255))
    d.ellipse((lx - 3.4 * u, ly - 3.4 * u, lx + 3.4 * u, ly + 3.4 * u), fill=(255, 240, 200, 255))
    wx0, wy0, wx1, wy1 = 0.60 * W, 0.10 * H, 1.02 * W, 0.86 * H
    d.rectangle((wx0, wy0, wx1, wy1), fill=(40, 34, 30, 255))
    d.rectangle((wx0 + 3 * u, wy0 + 3 * u, wx1 - 3 * u, wy1 - 3 * u), fill=(236, 186, 96, 255))
    d.rectangle((wx0 + 3 * u, wy0 + 3 * u, wx1 - 3 * u, wy1 - 3 * u), outline=(40, 34, 30, 255), width=int(1.2 * u))
    d.line(((wx0 + wx1) / 2.0, wy0, (wx0 + wx1) / 2.0, wy1), fill=(40, 34, 30, 255), width=int(1.6 * u))
    d.line((wx0, (wy0 + wy1) / 2.0, wx1, (wy0 + wy1) / 2.0), fill=(40, 34, 30, 255), width=int(1.6 * u))
    for k in range(9):
        ang = r.uniform(0, 2 * math.pi)
        rad = r.uniform(0.10, 0.42) * H
        paste_icon(im, ICONS[t['icon']], lx + math.cos(ang) * rad * 1.25, ly + math.sin(ang) * rad * 0.8, r.uniform(2.6, 4.6) * u, (16, 14, 12, 235), r.uniform(0, 360))
    return to_f(im)

def log_rings(W, H, r, t):
    u = H / 100.0
    base = sf.painted(H, W, r, '#1d150f', var=0.2, chips=0.0) * 0.8
    xx, yy = grid(H, W)
    cx, cy, R = 0.50 * W, 0.54 * H, 0.66 * H
    X = xx * W - cx
    Y = yy * H - cy
    rho = np.sqrt(X * X + Y * Y)
    th = np.arctan2(Y, X)
    wob = 1.0 + 0.05 * np.sin(3 * th + r.uniform(0, 6.28)) + 0.035 * np.sin(7 * th + r.uniform(0, 6.28)) + 0.06 * (fbm(H, W, 120, r, 3) - 0.5)
    rr = rho / wob
    ring = (0.5 + 0.5 * np.sin(rr / (1.55 * u) * 2 * math.pi)) ** 3
    c1, c2, c3 = hexc('#d9ae74'), hexc('#9a6a3c'), hexc('#5a3a20')
    wood = c1[None, None, :] * (1 - ring[..., None]) + c2[None, None, :] * ring[..., None]
    heart = np.exp(-(rr / (0.30 * R)) ** 2)
    wood = wood * (1 - 0.35 * heart[..., None]) + c3[None, None, :] * 0.35 * heart[..., None]
    wood = wood * (0.92 + 0.16 * fbm(H, W, 6, r, 2))[..., None]
    for k in range(6):
        a0 = r.uniform(-math.pi, math.pi)
        L = r.uniform(0.35, 0.9) * R
        w = r.uniform(0.5, 1.4) * u
        dth = np.angle(np.exp(1j * (th - a0)))
        cr = np.exp(-((dth * rho) / w) ** 2) * (rho < L) * np.clip(1 - rho / L, 0, 1) ** 0.3
        wood = wood * (1 - 0.85 * cr[..., None]) + hexc('#1a0f08')[None, None, :] * 0.85 * cr[..., None]
    disc = np.clip((R - rr) / (1.5 * u), 0.0, 1.0)
    barkm = np.clip((R * 1.07 - rr) / (1.5 * u), 0.0, 1.0) - disc
    bark = sf.painted(H, W, r, '#3a2a1c', var=0.25, chips=0.0, scratches=120)
    out = base * (1 - np.clip(barkm, 0, 1)[..., None]) + bark * np.clip(barkm, 0, 1)[..., None]
    out = out * (1 - disc[..., None]) + wood * disc[..., None]
    edge = np.exp(-((R - rr) / (2.5 * u)) ** 2) * (rr < R)
    return out * (1 - 0.35 * edge)[..., None]

def trail_cam(W, H, r, t):
    u = H / 100.0
    xx, yy = grid(H, W)
    img = 0.18 + 0.5 * fbm(H, W, 220, r, 5)
    img = img * (0.45 + 0.9 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.55) ** 2) / 0.22))
    for k in range(3):
        x0 = r.uniform(0, W)
        wdt = r.uniform(0.05, 0.11) * W
        m = np.clip(1 - np.abs(xx * W - x0) / wdt, 0, 1)
        img = img * (1 - 0.7 * np.clip(m * 3, 0, 1) * (yy < 0.8))
    img = img * (0.9 + 0.2 * fbm(H, W, 5, r, 2))
    im = Image.fromarray(to_u8(np.repeat(img[..., None], 3, 2))).convert('RGBA')
    spr = subject_sprite(SUBJ_OF[t['icon']], 0.5, int(0.46 * H), (235, 255, 235, 255))
    spr = spr.rotate(r.uniform(-25, 25), resample=Image.BICUBIC, expand=True)
    sx, sy = r.uniform(0.55, 0.72) * W, r.uniform(0.52, 0.66) * H
    shadow_paste(im, spr, int(sx - spr.size[0] / 2.0), int(sy - spr.size[1] / 2.0) + int(3 * u), int(3 * u), 0.6, (0, 0, 0))
    luma = to_f(im).mean(-1)
    arr = np.stack([luma * 0.62, luma, luma * 0.55], -1)
    arr = cv2.GaussianBlur(arr, (0, 0), 0.5 * u)
    im = Image.fromarray(to_u8(arr)).convert('RGBA')
    d = ImageDraw.Draw(im)
    white = (236, 255, 236, 255)
    text_box(d, (4 * u, 4 * u, 40 * u, 9 * u), 'TRAILCAM 04', 'plex_b', 3.4 * u, white, fit=False)
    text_box(d, (W - 46 * u, 4 * u, W - 4 * u, 9 * u), '2026-06-14  02:13:07', 'plex_b', 3.4 * u, white, align='r', fit=False)
    text_box(d, (4 * u, H - 9 * u, 70 * u, H - 4 * u), '12C   HUM 88%   ' + t['latin'], 'plex_m', 3.0 * u, white, fit=False)
    arr = to_f(im) + r.normal(0, 0.05, (H, W, 1)).astype(np.float32)
    scan = 0.94 + 0.06 * np.sin(np.arange(H, dtype=np.float32) * math.pi / 1.5)[:, None, None]
    return np.clip(arr * scan, 0, 1)

def sonar(W, H, r, t, bg='#04121f', line=(40, 220, 170, 255)):
    u = H / 100.0
    base = sf.paper(H, W, r, bg, g=0.015, blotch=0.12, cell=240)
    im = Image.fromarray(to_u8(base)).convert('RGBA')
    d = ImageDraw.Draw(im)
    cx, cy = 0.30 * W, 0.56 * H
    dim = (24, 110, 92, 255)
    for k in range(1, 12):
        rr_ = k * 0.085 * H
        d.ellipse((cx - rr_, cy - rr_, cx + rr_, cy + rr_), outline=dim, width=max(1, int(0.18 * u)))
    d.line((cx - 1.0 * H, cy, cx + 1.0 * H, cy), fill=dim, width=max(1, int(0.15 * u)))
    d.line((cx, cy - 1.0 * H, cx, cy + 1.0 * H), fill=dim, width=max(1, int(0.15 * u)))
    a0 = r.uniform(0, 360)
    SW = new_layer(W, H)
    sd = ImageDraw.Draw(SW)
    for i in range(60):
        sd.pieslice((cx - 1.0 * H, cy - 1.0 * H, cx + 1.0 * H, cy + 1.0 * H), a0 - i * 0.9 - 0.9, a0 - i * 0.9, fill=(40, 230, 170, int(120 * (1 - i / 60.0) ** 1.5)))
    im.alpha_composite(SW)
    arr = to_f(im)
    bl = np.zeros((H, W), np.float32)
    for k in range(140):
        a = math.radians(a0 - r.uniform(0, 55))
        rad = r.uniform(0.05, 0.95) * H
        x = int(cx + math.cos(a) * rad)
        y = int(cy + math.sin(a) * rad)
        if 0 <= x < W and 0 <= y < H:
            np.add.at(bl, (y, x), r.uniform(0.4, 1.0))
    bl = np.clip(cv2.GaussianBlur(bl, (0, 0), 0.6 * u) * 9.0, 0, 1)
    arr = arr + bl[..., None] * np.array([0.45, 1.0, 0.75], np.float32)
    im = Image.fromarray(to_u8(arr)).convert('RGBA')
    d = ImageDraw.Draw(im)
    text_box(d, (4 * u, 4 * u, 50 * u, 9 * u), 'RNG 120 M   GAIN 72%', 'plex_b', 3.0 * u, line, fit=False)
    text_box(d, (W - 50 * u, 4 * u, W - 4 * u, 9 * u), 'BRG %03d   ECHO 3' % int(r.integers(0, 360)), 'plex_b', 3.0 * u, line, align='r', fit=False)
    text_box(d, (4 * u, H - 9 * u, 80 * u, H - 4 * u), t['latin'] + '   BLOOM DENSITY HIGH', 'plex_b', 3.0 * u, line, fit=False)
    return to_f(im)

def water_ripples(W, H, r, t, color='#16707c'):
    u = H / 100.0
    im = Image.fromarray(to_u8(sf.water(H, W, r, color))).convert('RGBA')
    d = ImageDraw.Draw(im)
    p0 = (0.02 * W, 0.80 * H)
    p1 = (1.02 * W, 0.34 * H)
    d.line((p0, p1), fill=(230, 230, 220, 255), width=int(0.5 * u))
    for k in range(9):
        f = (k + 0.5) / 9.0
        x = p0[0] + (p1[0] - p0[0]) * f
        y = p0[1] + (p1[1] - p0[1]) * f
        rr_ = 2.6 * u
        d.ellipse((x - rr_, y - rr_, x + rr_, y + rr_), fill=(250, 250, 245, 255))
        d.pieslice((x - rr_, y - rr_, x + rr_, y + rr_), 90, 270, fill=(216, 40, 28, 255))
    fx, fy = 0.80 * W, 0.20 * H
    d.line((fx, fy, fx, fy + 30 * u), fill=(40, 40, 44, 255), width=int(0.9 * u))
    d.polygon([(fx, fy), (fx + 22 * u, fy + 7 * u), (fx, fy + 14 * u)], fill=(216, 40, 28, 255))
    d.polygon([(fx, fy + 7 * u), (fx + 22 * u, fy + 7 * u), (fx, fy + 14 * u)], fill=(245, 194, 27, 255))
    return to_f(im)

def botanical_plate(W, H, r, t, paper_c='#e9dfc6'):
    u = H / 100.0
    base = sf.paper(H, W, r, paper_c, blotch=0.08, cell=160)
    fox = smoothstep(0.66, 0.78, fbm(H, W, 40, r, 3)) * 0.22
    base = base * (1 - fox[..., None]) + hexc('#a07a48')[None, None, :] * fox[..., None]
    im = Image.fromarray(to_u8(base)).convert('RGBA')
    d = ImageDraw.Draw(im)
    ink = (58, 44, 32, 255)
    d.rectangle((4 * u, 4 * u, W - 4 * u, H - 4 * u), outline=ink, width=int(0.3 * u))
    d.rectangle((5.2 * u, 5.2 * u, W - 5.2 * u, H - 5.2 * u), outline=ink, width=int(0.12 * u))
    S = int(1.45 * H)
    cv = Canvas(S, S, 2)
    SUBJECTS[SUBJ_OF[t['icon']]]().draw(cv, 0.5)
    T, L = cv.finish()
    e = np.clip(T * 0.9 + L, 0.0, 1.0)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    h1 = (np.sin((xx + yy) * 2 * math.pi / (1.1 * u)) > 0.55) * (e > 0.22)
    h2 = (np.sin((xx - yy) * 2 * math.pi / (1.1 * u)) > 0.55) * (e > 0.48)
    alpha = np.clip(L + h1.astype(np.float32) * 0.8 + h2.astype(np.float32) * 0.8 + (e > 0.85), 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.5 * u) * 0.88
    arr = to_f(im)
    x0, y0 = int(0.5 * W - S / 2.0), int(0.50 * H - S / 2.0)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + S, W), min(y0 + S, H)
    a = alpha[ya - y0:yb - y0, xa - x0:xb - x0][..., None]
    sub = arr[ya:yb, xa:xb]
    arr[ya:yb, xa:xb] = sub * (1 - a) + np.array(ink[:3], np.float32) / 255.0 * a
    im = Image.fromarray(to_u8(arr)).convert('RGBA')
    d = ImageDraw.Draw(im)
    text_box(d, (W - 30 * u, 7 * u, W - 8 * u, 12 * u), 'Tab. XII', 'serif', 3.6 * u, ink, align='r', fit=False)
    text_box(d, (0.2 * W, H - 16 * u, 0.8 * W, H - 9 * u), t['latin'], 'serif', 5.0 * u, ink, align='c', fit=False)
    text_box(d, (0.2 * W, H - 8.5 * u, 0.8 * W, H - 5.5 * u), 'Fig. 1. Flower.   Fig. 2. Stamen.   Fig. 3. Bulb.', 'serif', 2.2 * u, ink, align='c', fit=False)
    return sf.wear(to_f(im), r, dirt=0.12, fade=0.18, scratch=0.05)

def greenhouse(W, H, r, t):
    u = H / 100.0
    g = fbm(H, W, 180, r, 4)
    g2 = fbm(H, W, 30, r, 3)
    c1, c2, c3 = hexc('#0f3a26'), hexc('#3f8a4e'), hexc('#b9d98a')
    img = c1[None, None, :] * (1 - g[..., None]) + c2[None, None, :] * g[..., None]
    img = img + (c3[None, None, :] - img) * (smoothstep(0.55, 0.8, g2) * 0.6)[..., None]
    im = Image.fromarray(to_u8(img)).convert('RGBA')
    LL = new_layer(W, H)
    ld = ImageDraw.Draw(LL)
    for k in range(18):
        ld.polygon(leaf_poly(r.uniform(0, W), r.uniform(0.1 * H, 1.05 * H), r.uniform(0.18, 0.42) * H, r.uniform(0.04, 0.09) * H, r.uniform(0, 6.28)), fill=(14, 52, 32, 205))
    im.alpha_composite(LL.filter(ImageFilter.GaussianBlur(1.0 * u)))
    arr = cv2.GaussianBlur(to_f(im), (0, 0), 0.8 * u)
    drops = cv2.GaussianBlur((r.random((H, W)) > 0.9985).astype(np.float32), (0, 0), 0.25 * u) * 5.0
    arr = arr + np.clip(drops, 0, 0.5)[..., None]
    im = Image.fromarray(to_u8(arr)).convert('RGBA')
    d = ImageDraw.Draw(im)
    for x in np.arange(0.06 * W, W, 0.22 * W):
        d.rectangle((x - 1.1 * u, 0, x + 1.1 * u, H), fill=(236, 240, 232, 255))
    for y in np.arange(0.08 * H, H, 0.42 * H):
        d.rectangle((0, y - 1.1 * u, W, y + 1.1 * u), fill=(236, 240, 232, 255))
    GL = new_layer(W, H)
    gd = ImageDraw.Draw(GL)
    for k in range(4):
        x = r.uniform(0, W)
        gd.polygon([(x, 0), (x + 6 * u, 0), (x - 30 * u, H), (x - 36 * u, H)], fill=(255, 255, 255, 26))
    im.alpha_composite(GL)
    return to_f(im)

def specimen_drawer(W, H, r, t):
    u = H / 100.0
    im = Image.fromarray(to_u8(sf.paper(H, W, r, '#efe9da', blotch=0.05, cell=120))).convert('RGBA')
    d = ImageDraw.Draw(im)
    fw = 5.5 * u
    wood = (96, 66, 38, 255)
    d.rectangle((0, 0, W, fw), fill=wood)
    d.rectangle((0, H - fw, W, H), fill=wood)
    d.rectangle((0, 0, fw, H), fill=wood)
    d.rectangle((W - fw, 0, W, H), fill=wood)
    d.rectangle((fw, fw, W - fw, H - fw), outline=(60, 40, 22, 255), width=int(0.5 * u))
    d.rounded_rectangle((W / 2 - 22 * u, 1.2 * u, W / 2 + 22 * u, fw - 1.2 * u), 0.6 * u, fill=(196, 164, 92, 255), outline=(120, 96, 48, 255), width=int(0.2 * u))
    fit_line(d, (W / 2 - 20 * u, 1.8 * u, W / 2 + 20 * u, fw - 1.8 * u), 'COLLECTION  ' + t['pack'], 'serif', (40, 30, 18, 255))
    cols, rows = 5, 3
    cw = (W - 2 * fw) / cols
    chh = (H - 2 * fw) / rows
    for j in range(rows):
        for i in range(cols):
            cx = fw + (i + 0.5) * cw
            cy = fw + (j + 0.5) * chh - 2 * u
            if r.random() < 0.12:
                continue
            spr = subject_sprite(SUBJ_OF[t['icon']], r.choice([0.0, 0.25, 0.5]), int(min(cw, chh) * 0.86), (38, 30, 24, 255))
            spr = spr.rotate(r.uniform(-18, 18), resample=Image.BICUBIC, expand=True)
            shadow_paste(im, spr, int(cx - spr.size[0] / 2.0), int(cy - spr.size[1] / 2.0), int(1.5 * u), 0.35)
            px, py = cx + r.uniform(-1, 1) * u, cy + r.uniform(-2, 1) * u
            d.ellipse((px - 0.8 * u, py - 0.8 * u, px + 0.8 * u, py + 0.8 * u), fill=(210, 214, 220, 255), outline=(90, 94, 100, 255), width=max(1, int(0.15 * u)))
            lx0, ly0 = cx - 0.34 * cw, cy + chh * 0.30
            d.rectangle((lx0, ly0, lx0 + 0.68 * cw, ly0 + 4.6 * u), fill=(250, 248, 240, 255), outline=(120, 110, 96, 255), width=max(1, int(0.12 * u)))
            text_box(d, (lx0 + 0.6 * u, ly0 + 0.5 * u, lx0 + 0.68 * cw - 0.6 * u, ly0 + 2.3 * u), t['latin'], 'serif', 1.9 * u, (30, 26, 22, 255), align='c', fit=False)
            text_box(d, (lx0 + 0.6 * u, ly0 + 2.5 * u, lx0 + 0.68 * cw - 0.6 * u, ly0 + 4.2 * u), '14.VI.2026  ' + t['map_label'], 'plex_m', 1.3 * u, (60, 54, 48, 255), align='c', fit=False)
    return sf.wear(to_f(im), r, dirt=0.15, fade=0.08)

def field_notes(W, H, r, t, paper_c='#f3efe2'):
    u = H / 100.0
    im = Image.fromarray(to_u8(sf.paper(H, W, r, paper_c, blotch=0.05, cell=140))).convert('RGBA')
    d = ImageDraw.Draw(im)
    for y in np.arange(10 * u, H, 6.2 * u):
        d.line((0, y, W, y), fill=(150, 180, 214, 255), width=max(1, int(0.14 * u)))
    d.line((0.12 * W, 0, 0.12 * W, H), fill=(222, 120, 120, 255), width=max(1, int(0.2 * u)))
    ink = (28, 40, 86, 255)
    text_box(d, (0.15 * W, 5 * u, 0.95 * W, 15 * u), t['head'], 'marker', 8 * u, ink)
    for k in range(11):
        y0 = (20 + k * 6.2) * u
        x0 = 0.15 * W + r.uniform(0, 0.04) * W
        x1 = r.uniform(0.55, 0.93) * W
        n = max(8, int((x1 - x0) / (1.1 * u)))
        xs = np.linspace(x0, x1, n)
        ys = y0 + 0.9 * u * np.sin(np.arange(n) * r.uniform(1.4, 2.6) + r.uniform(0, 6.28)) * (0.5 + 0.5 * np.sin(np.arange(n) * 0.13 + k)) + r.normal(0, 0.15 * u, n)
        d.line([tuple(p) for p in np.stack([xs, ys], 1)], fill=ink, width=max(1, int(0.28 * u)), joint='curve')
    spr = subject_sprite(SUBJ_OF[t['icon']], 0.5, int(0.46 * H), ink, mode='outline')
    sx, sy = 0.70 * W, 0.64 * H
    paste_at(im, spr, sx - spr.size[0] / 2.0, sy - spr.size[1] / 2.0)
    d = ImageDraw.Draw(im)
    rr_ = 0.27 * H
    d.ellipse((sx - rr_, sy - rr_, sx + rr_, sy + rr_), outline=ink, width=int(0.4 * u))
    d.line((sx - rr_ * 0.8, sy - rr_ * 0.8, sx - rr_ * 1.5, sy - rr_ * 1.3), fill=ink, width=int(0.4 * u))
    text_box(d, (sx - rr_ * 1.9, sy - rr_ * 1.75, sx - rr_ * 1.3, sy - rr_ * 1.2), '?', 'marker', 9 * u, (190, 44, 34, 255), fit=False)
    CL = new_layer(W, H)
    cd = ImageDraw.Draw(CL)
    cxr, cyr, rc = 0.24 * W, 0.74 * H, 13 * u
    cd.ellipse((cxr - rc, cyr - rc, cxr + rc, cyr + rc), outline=(120, 78, 40, 110), width=int(1.6 * u))
    im.alpha_composite(CL.filter(ImageFilter.GaussianBlur(0.5 * u)))
    return sf.wear(to_f(im), r, dirt=0.12, fade=0.10)

def meadow(W, H, r, t):
    u = H / 100.0
    xx, yy = grid(H, W)
    top, bot = hexc('#5aa0dc'), hexc('#cfe6f2')
    img = top[None, None, :] * (1 - yy[..., None]) + bot[None, None, :] * yy[..., None]
    cl = smoothstep(0.52, 0.72, fbm(H, W, 240, r, 5))
    img = img * (1 - 0.85 * cl[..., None]) + np.array([1.0, 1.0, 1.0], np.float32) * 0.85 * cl[..., None]
    im = Image.fromarray(to_u8(img)).convert('RGBA')
    d = ImageDraw.Draw(im)
    d.polygon([(0, 0.62 * H), (0.3 * W, 0.52 * H), (0.62 * W, 0.60 * H), (W, 0.50 * H), (W, H), (0, H)], fill=(126, 176, 110, 255))
    for k in range(260):
        x = r.uniform(-0.02, 1.02) * W
        hgt = r.uniform(0.14, 0.46) * H * (0.5 + 0.5 * (x / W))
        y0 = H * r.uniform(0.98, 1.06)
        lean = r.uniform(-0.10, 0.10) * hgt
        d.polygon([(x - 1.2 * u, y0), (x + lean, y0 - hgt), (x + 1.2 * u, y0)], fill=(int(r.uniform(40, 90)), int(r.uniform(110, 160)), int(r.uniform(50, 80)), 255))
    cols = [(250, 214, 70), (240, 240, 245), (226, 120, 150), (150, 110, 210)]
    for k in range(46):
        x = r.uniform(0, W)
        y = r.uniform(0.62, 0.98) * H
        rr = r.uniform(1.0, 2.4) * u
        col = cols[int(r.integers(0, 4))]
        for q in range(5):
            a = q * 2 * math.pi / 5
            d.ellipse((x + math.cos(a) * rr - rr * 0.6, y + math.sin(a) * rr - rr * 0.6, x + math.cos(a) * rr + rr * 0.6, y + math.sin(a) * rr + rr * 0.6), fill=col + (255,))
        d.ellipse((x - rr * 0.45, y - rr * 0.45, x + rr * 0.45, y + rr * 0.45), fill=(90, 60, 20, 255))
    return to_f(im)

def sky_clouds(W, H, r, t):
    u = H / 100.0
    xx, yy = grid(H, W)
    top, bot = hexc('#2f7fd0'), hexc('#a9d2ee')
    img = top[None, None, :] * (1 - yy[..., None]) + bot[None, None, :] * yy[..., None]
    n = fbm(H, W, 320, r, 6)
    n2 = fbm(H, W, 90, r, 4)
    dens = smoothstep(0.46, 0.70, n * 0.75 + n2 * 0.25)
    shade = 0.80 + 0.20 * smoothstep(0.3, 0.8, fbm(H, W, 200, r, 3))
    cloud = np.stack([shade, shade, shade * 1.02], -1)
    img = img * (1 - dens[..., None]) + cloud * dens[..., None]
    im = Image.fromarray(to_u8(img)).convert('RGBA')
    for k in range(7):
        paste_icon(im, ICONS['bird'], r.uniform(0.05, 0.95) * W, r.uniform(0.08, 0.5) * H, r.uniform(1.6, 3.0) * u, (30, 40, 60, 220), r.uniform(-30, 30))
    d = ImageDraw.Draw(im)
    text_box(d, (4 * u, H - 9 * u, 80 * u, H - 4 * u), t['map_label'] + '   1013 HPA   WIND SW 12 KT', 'plex_m', 2.6 * u, (250, 252, 255, 230), fit=False)
    return to_f(im)

def ocean(W, H, r, t):
    u = H / 100.0
    xx, yy = grid(H, W)
    top, bot = hexc('#1b8fb0'), hexc('#06283c')
    img = top[None, None, :] * (1 - yy[..., None] ** 0.8) + bot[None, None, :] * yy[..., None] ** 0.8
    shafts = np.zeros((H, W), np.float32)
    for k in range(7):
        x0 = r.uniform(-0.1, 0.9) * W
        wdt = r.uniform(0.03, 0.09) * W
        slant = r.uniform(0.25, 0.5)
        shafts += np.exp(-((xx * W - (x0 + slant * yy * H)) / wdt) ** 2) * r.uniform(0.4, 1.0) * (1 - yy) ** 1.2
    img = img + np.clip(shafts, 0, 1)[..., None] * np.array([0.30, 0.42, 0.40], np.float32)
    bed = smoothstep(0.80, 0.84, yy + 0.05 * (fbm(H, W, 200, r, 3) - 0.5))
    sand = hexc('#c9b98a')[None, None, :] * (0.7 + 0.3 * fbm(H, W, 40, r, 3))[..., None]
    img = img * (1 - bed[..., None]) + sand * bed[..., None]
    im = Image.fromarray(to_u8(np.clip(img, 0, 1))).convert('RGBA')
    d = ImageDraw.Draw(im)
    for k in range(40):
        x = r.uniform(0, W)
        y = r.uniform(0, H)
        rr = r.uniform(0.3, 1.1) * u
        d.ellipse((x - rr, y - rr, x + rr, y + rr), outline=(220, 245, 250, 170), width=max(1, int(0.15 * u)))
    for k in range(14):
        paste_icon(im, ICONS['bird'], r.uniform(0.05, 0.95) * W, r.uniform(0.3, 0.72) * H, r.uniform(1.2, 2.2) * u, (12, 40, 60, 200), r.uniform(-15, 15))
    return to_f(im)

def cave(W, H, r, t):
    u = H / 100.0
    base = sf.painted(H, W, r, '#1a1614', var=0.25, chips=0.0, scratches=60)
    xx, yy = grid(H, W)
    beam = np.exp(-((xx - 0.42) / 0.20) ** 2) * np.exp(-((yy - 0.55) / 0.55) ** 2)
    img = base * (0.5 + 1.6 * beam)[..., None] + np.array([0.10, 0.09, 0.07], np.float32) * beam[..., None]
    im = Image.fromarray(to_u8(np.clip(img, 0, 1))).convert('RGBA')
    d = ImageDraw.Draw(im)
    rock = (14, 11, 10, 255)
    x = -0.02 * W
    while x < W:
        w = r.uniform(0.03, 0.09) * W
        hgt = r.uniform(0.10, 0.42) * H
        d.polygon([(x, 0), (x + w, 0), (x + w * r.uniform(0.4, 0.6), hgt)], fill=rock)
        x += w * r.uniform(0.6, 1.3)
    x = -0.02 * W
    while x < W:
        w = r.uniform(0.04, 0.10) * W
        hgt = r.uniform(0.06, 0.22) * H
        d.polygon([(x, H), (x + w, H), (x + w * r.uniform(0.4, 0.6), H - hgt)], fill=rock)
        x += w * r.uniform(0.7, 1.4)
    for k in range(7):
        paste_icon(im, ICONS['bat'], r.uniform(0.08, 0.92) * W, r.uniform(0.10, 0.34) * H, r.uniform(2.2, 3.6) * u, (8, 7, 6, 255), 180 + r.uniform(-12, 12))
    text_box(d, (4 * u, H - 9 * u, 70 * u, H - 4 * u), t['map_label'] + '   11 C   HUM 92%', 'plex_m', 2.6 * u, (190, 180, 160, 220), fit=False)
    return to_f(im)

ARCH = {
    'night_sky': night_sky,
    'porch_light': porch_light,
    'log_rings': log_rings,
    'trail_cam': trail_cam,
    'sonar': sonar,
    'water_ripples': water_ripples,
    'botanical_plate': botanical_plate,
    'greenhouse': greenhouse,
    'specimen_drawer': specimen_drawer,
    'field_notes': field_notes,
    'meadow': meadow,
    'sky_clouds': sky_clouds,
    'ocean': ocean,
    'cave': cave,
}
