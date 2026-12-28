import math
import numpy as np
import cv2
from .core import hexc, vnoise, fbm, smoothstep, grid

def solid(h, w, color):
    return np.ones((h, w, 3), np.float32) * hexc(color)[None, None, :]

def paper(h, w, r, color='#f1efe8', g=0.028, blotch=0.05, cell=90):
    base = hexc(color)
    f = fbm(h, w, cell, r, 4)
    n = r.normal(0, 1, (h, w)).astype(np.float32)
    return base[None, None, :] * (1.0 + blotch * (f - 0.5) * 2.0)[..., None] + g * n[..., None]

def painted(h, w, r, color, var=0.12, chips=0.7, scratches=40, under='#3b2a22'):
    base = hexc(color)
    f = fbm(h, w, 170, r, 5)
    f2 = fbm(h, w, 14, r, 3)
    shade = 1.0 + var * (f - 0.5) * 2.0 + 0.06 * (f2 - 0.5) * 2.0
    out = base[None, None, :] * shade[..., None]
    m = np.zeros((h, w), np.uint8)
    s = h / 720.0
    for _ in range(scratches):
        x, y = r.uniform(0, w), r.uniform(0, h)
        a = r.uniform(0, math.pi)
        l = r.uniform(20, 220) * s
        cv2.line(m, (int(x), int(y)), (int(x + math.cos(a) * l), int(y + math.sin(a) * l)), int(r.uniform(60, 255)), 1, cv2.LINE_AA)
    out += (m.astype(np.float32) / 255.0)[..., None] * 0.10
    n = fbm(h, w, 30, r, 4)
    chip = smoothstep(0.735, 0.765, n) * chips
    chip = cv2.GaussianBlur(chip, (0, 0), 0.8 * s)
    return out * (1.0 - chip[..., None]) + hexc(under)[None, None, :] * chip[..., None]

def concrete(h, w, r, color='#8d928c'):
    base = hexc(color)
    f = fbm(h, w, 240, r, 5)
    f2 = fbm(h, w, 7, r, 3)
    streak = fbm(h, w, 110, r, 3, cell_y=900)
    shade = 1.0 + 0.20 * (f - 0.5) * 2.0 + 0.12 * (f2 - 0.5) * 2.0 - 0.07 * smoothstep(0.52, 0.8, streak)
    out = base[None, None, :] * shade[..., None]
    pores = (r.random((h, w)) > 0.9975).astype(np.float32)
    pores = cv2.GaussianBlur(pores, (0, 0), 1.2) * 2.2
    return out * (1.0 - 0.55 * np.clip(pores, 0, 1))[..., None]

def metal(h, w, r, color='#9ea4a6'):
    base = hexc(color)
    s1 = vnoise(h, w, 500, r, cell_y=2.0)
    s2 = vnoise(h, w, 80, r, cell_y=1.5)
    f = fbm(h, w, 300, r, 3)
    shade = 1.0 + 0.12 * (s1 - 0.5) * 2.0 + 0.08 * (s2 - 0.5) * 2.0 + 0.10 * (f - 0.5) * 2.0
    out = base[None, None, :] * shade[..., None]
    m = np.zeros((h, w), np.uint8)
    s = h / 720.0
    for _ in range(70):
        x, y = r.uniform(0, w), r.uniform(0, h)
        a = r.normal(0, 0.25)
        l = r.uniform(40, 400) * s
        cv2.line(m, (int(x), int(y)), (int(x + math.cos(a) * l), int(y + math.sin(a) * l)), int(r.uniform(40, 200)), 1, cv2.LINE_AA)
    return out + (m.astype(np.float32) / 255.0)[..., None] * 0.12

def plastic(h, w, r, color):
    base = hexc(color)
    hgt = fbm(h, w, 300, r, 3)
    hgt2 = fbm(h, w, 60, r, 2)
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=5) + 0.35 * cv2.Sobel(hgt2, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=5) + 0.35 * cv2.Sobel(hgt2, cv2.CV_32F, 0, 1, ksize=5)
    g = gx * 0.6 + gy * 0.8
    g = g / (np.percentile(np.abs(g), 95) + 1e-9)
    shade = np.clip(1.0 - 0.34 * g, 0.45, 1.5)
    spec = np.exp(-((g - 0.9) * 1.6) ** 2) * 0.30 + np.exp(-((g + 1.4) * 2.2) ** 2) * 0.10
    return base[None, None, :] * shade[..., None] + spec[..., None]

def cardboard(h, w, r, color='#b2875a'):
    base = hexc(color)
    yy = np.arange(h, dtype=np.float32)[:, None]
    corr = 0.035 * np.sin(yy * 2 * math.pi / (7.0 * h / 720.0))
    fib = vnoise(h, w, 40, r, cell_y=2.0)
    f = fbm(h, w, 200, r, 4)
    shade = 1.0 + corr + 0.10 * (fib - 0.5) * 2.0 + 0.10 * (f - 0.5) * 2.0
    return base[None, None, :] * shade[..., None]

def asphalt(h, w, r, color='#2f3032'):
    base = hexc(color)
    f = fbm(h, w, 260, r, 4)
    sp = r.random((h, w)).astype(np.float32)
    shade = 1.0 + 0.30 * (f - 0.5) * 2.0 + 0.25 * (sp - 0.5)
    out = base[None, None, :] * shade[..., None]
    agg = cv2.GaussianBlur((sp > 0.988).astype(np.float32), (0, 0), 0.9) * 1.6
    return out + np.clip(agg, 0, 0.35)[..., None]

def plaster(h, w, r, color):
    base = hexc(color)
    f = fbm(h, w, 150, r, 5)
    b = fbm(h, w, 5, r, 2)
    shade = 1.0 + 0.14 * (f - 0.5) * 2.0 + 0.07 * (b - 0.5) * 2.0
    return base[None, None, :] * shade[..., None]

def wood(h, w, r, c1='#8a5a34', c2='#5e3a20'):
    a, b = hexc(c1), hexc(c2)
    n = fbm(h, w, 16, r, 3, cell_y=700)
    rings = 0.5 + 0.5 * np.sin(n * 34.0)
    t = (0.15 + 0.85 * rings)[..., None]
    out = a[None, None, :] * (1 - t) + b[None, None, :] * t
    fib = vnoise(h, w, 60, r, cell_y=1.5)
    return out * (1.0 + 0.10 * (fib - 0.5) * 2.0)[..., None]

def water(h, w, r, color='#1d6f78'):
    base = hexc(color)
    a = fbm(h, w, 120, r, 3)
    b = fbm(h, w, 70, r, 3)
    c = 1.0 - np.abs(a - b) * 4.0
    caust = np.clip(c, 0, 1) ** 6
    f = fbm(h, w, 260, r, 3)
    return base[None, None, :] * (0.85 + 0.3 * f)[..., None] + (0.35 * caust)[..., None]

def wear(img, r, dirt=0.22, fade=0.12, scratch=0.25, speck=0.5):
    h, w = img.shape[:2]
    n = fbm(h, w, 80, r, 5)
    d = (smoothstep(0.56, 0.86, n) * dirt)[..., None]
    img = img * (1.0 - d) + (img * 0.55 + np.array([0.09, 0.075, 0.06], np.float32)) * d
    f = fbm(h, w, 220, r, 3)
    fl = (smoothstep(0.5, 0.9, f) * fade)[..., None]
    img = img * (1.0 - fl) + (0.45 * img + 0.55 * np.array([0.93, 0.91, 0.86], np.float32)) * fl
    m = np.zeros((h, w), np.uint8)
    s = h / 720.0
    for _ in range(26):
        x, y = r.uniform(0, w), r.uniform(0, h)
        a = r.uniform(0, math.pi)
        l = r.uniform(30, 260) * s
        cv2.line(m, (int(x), int(y)), (int(x + math.cos(a) * l), int(y + math.sin(a) * l)), int(r.uniform(50, 220)), 1, cv2.LINE_AA)
    img = img + (m.astype(np.float32) / 255.0)[..., None] * scratch * 0.22
    sp = (r.random((h, w)) > 0.9993).astype(np.float32)
    sp = cv2.GaussianBlur(sp, (0, 0), 0.8 * s) * 3.0
    return img * (1.0 - np.clip(sp * speck, 0, 0.6))[..., None]

def photo(img, r, rot=3.0, zoom=1.06, grain_amt=0.02, vig=0.22, soft=0.6):
    h, w = img.shape[:2]
    a = math.radians(r.uniform(-rot, rot))
    z = r.uniform(zoom, zoom + 0.06)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), math.degrees(a), z)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    xx, yy = grid(h, w)
    out *= (1.0 + 0.12 * (0.5 - xx) + 0.08 * (0.5 - yy))[..., None]
    if soft > 0:
        out = cv2.GaussianBlur(out, (0, 0), soft * h / 720.0)
    d = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.7071
    out *= (1.0 - vig * d ** 2.2)[..., None]
    out += r.normal(0, grain_amt, (h, w, 1)).astype(np.float32)
    return np.clip(out, 0.0, 1.0)
