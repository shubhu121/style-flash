import math
import numpy as np
import cv2
from PIL import Image
from .core import fbm, hexc, smoothstep, u8c, to_u8

class Dots:
    def __init__(self, w, h, spacing, seed, jitter=0.45):
        r = np.random.default_rng(seed)
        nx = int(w / spacing) + 3
        ny = int(h / spacing) + 3
        gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
        px = (gx + 0.5) * spacing + (r.random(gx.shape) - 0.5) * spacing * 2 * jitter
        py = (gy + 0.5) * spacing + (r.random(gy.shape) - 0.5) * spacing * 2 * jitter
        self.x = px.ravel().astype(np.float32)
        self.y = py.ravel().astype(np.float32)
        self.u = r.random(self.x.size).astype(np.float32)
        self.v = r.random(self.x.size).astype(np.float32)
        self.xi = np.clip(self.x.astype(np.int32), 0, w - 1)
        self.yi = np.clip(self.y.astype(np.int32), 0, h - 1)
        self.sp = float(spacing)

    def splat(self, tone, rmax, lo=0.04, hi=0.30, gamma=0.62, size_jit=0.22, rmin=0.55):
        t = tone[self.yi, self.xi]
        keep = t > (lo + (hi - lo) * self.u)
        rad = rmax * np.power(np.clip(t, 0.0, 1.0), gamma) * (1.0 - size_jit + 2.0 * size_jit * self.v)
        rad = np.maximum(rad, rmin)
        img = np.zeros(tone.shape, np.uint8)
        f = 16
        xs = (self.x[keep] * f).astype(np.int32).tolist()
        ys = (self.y[keep] * f).astype(np.int32).tolist()
        rs = (rad[keep] * f).astype(np.int32).tolist()
        for x, y, rr in zip(xs, ys, rs):
            cv2.circle(img, (x, y), rr, 255, -1, cv2.LINE_AA, 4)
        return img.astype(np.float32) / 255.0

def halftone_rgba(W, H, tone, color, spacing, seed=0, rk=0.52, gamma=0.5):
    d = Dots(W, H, spacing, seed, jitter=0.0)
    a = d.splat(tone, rk * spacing, lo=0.02, hi=0.05, gamma=gamma, size_jit=0.0, rmin=0.0)
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = u8c(color)
    out[..., 3] = to_u8(a)
    return Image.fromarray(out, 'RGBA')

def rounded_mask(w, h, rad):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    qx = np.abs(xx - (w - 1) / 2.0) - ((w - 1) / 2.0 - rad)
    qy = np.abs(yy - (h - 1) / 2.0) - ((h - 1) / 2.0 - rad)
    sd = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - rad
    return np.clip(0.5 - sd, 0.0, 1.0), sd

class Card:
    def __init__(self, W, H, seed, frac=(0.48, 0.70), rad=0.03, spacing=2.35, paper='#eef2f9', ink='#15171d', blue='#2a3c96', opacity=0.88):
        self.W, self.H = W, H
        self.cw = int(round(W * frac[0]))
        self.ch = int(round(H * frac[1]))
        self.x0 = (W - self.cw) // 2
        self.y0 = (H - self.ch) // 2
        self.mask, self.sd = rounded_mask(self.cw, self.ch, H * rad)
        s = W / 1080.0
        self.dots = Dots(self.cw, self.ch, spacing * s, seed)
        self.half = Dots(self.cw, self.ch, 5.6 * s, seed + 7, jitter=0.0)
        self.paper = hexc(paper)
        self.ink = hexc(ink)
        self.blue = hexc(blue)
        self.opacity = opacity
        self.s = s
        r = np.random.default_rng(seed + 3)
        self.grain = fbm(self.ch, self.cw, 3.0 * s, r, 2)
        self.fib = fbm(self.ch, self.cw, 60.0 * s, r, 4)
        yy, xx = np.mgrid[0:self.ch, 0:self.cw].astype(np.float32)
        u = xx / self.cw
        v = yy / self.ch
        tone = 0.36 * smoothstep(0.42, 1.02, u + 0.10 * (v - 0.5)) + 0.08 * smoothstep(0.55, 1.0, v) * smoothstep(0.2, 0.6, u)
        self.ht = self.half.splat(tone, 0.46 * self.half.sp, lo=0.02, hi=0.06, gamma=0.55, size_jit=0.0, rmin=0.0)
        self.ht = cv2.GaussianBlur(self.ht, (0, 0), 0.5 * s)

    def compose(self, bg, tone=None, lines=None):
        out = bg.copy()
        pad = int(40 * self.s)
        m = np.zeros((self.H, self.W), np.float32)
        m[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw] = self.mask
        sh = cv2.GaussianBlur(m, (0, 0), 12 * self.s)
        sh = np.roll(sh, int(7 * self.s), axis=0)
        out *= (1.0 - 0.30 * sh * (1.0 - m))[..., None]
        reg = out[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw]
        pap = self.paper[None, None, :] * (1.0 + 0.035 * (self.fib - 0.5) + 0.05 * (self.grain - 0.5))[..., None]
        reg[:] = reg * (1.0 - self.opacity) + pap * self.opacity
        rim = np.clip(1.0 - np.abs(self.sd) / (1.2 * self.s), 0.0, 1.0) * 0.35
        reg[:] = reg + rim[..., None] * (1.0 - reg)
        ht = (self.ht * 0.66)[..., None]
        reg[:] = reg * (1.0 - ht) + self.blue[None, None, :] * ht
        if tone is not None:
            a = self.dots.splat(0.84 * np.power(np.clip(tone, 0.0, 1.0), 1.3), 0.58 * self.dots.sp, lo=0.05, hi=0.40, gamma=0.75)
            if lines is not None:
                a = np.maximum(a, lines)
            a = a[..., None]
            reg[:] = reg * (1.0 - a) + self.ink[None, None, :] * a
        mk = self.mask[..., None]
        reg[:] = reg * mk + bg[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw] * (1.0 - mk)
        return out
