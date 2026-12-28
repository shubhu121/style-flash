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

LUMA = np.array([0.299, 0.587, 0.114], np.float32)

class Card:
    def __init__(self, W, H, seed, frac=(0.48, 0.70), rad=0.03, spacing=2.35, paper='#eef2f9', ink='#15171d', blue='#2a3c96', opacity=0.66):
        self.W, self.H = W, H
        self.cw = int(round(W * frac[0]))
        self.ch = int(round(H * frac[1]))
        self.x0 = (W - self.cw) // 2
        self.y0 = (H - self.ch) // 2
        self.mask, self.sd = rounded_mask(self.cw, self.ch, H * rad)
        s = W / 1080.0
        self.s = s
        self.dots = Dots(self.cw, self.ch, spacing * s, seed)
        self.half = Dots(self.cw, self.ch, 5.6 * s, seed + 7, jitter=0.0)
        self.paper = hexc(paper)
        self.ink = hexc(ink)
        self.blue = hexc(blue)
        self.opacity = opacity
        r = np.random.default_rng(seed + 3)
        self.grain = fbm(self.ch, self.cw, 3.0 * s, r, 2)
        self.fib = fbm(self.ch, self.cw, 60.0 * s, r, 4)
        yy, xx = np.mgrid[0:self.ch, 0:self.cw].astype(np.float32)
        u = xx / self.cw
        v = yy / self.ch
        g = smoothstep(0.42, 1.02, u + 0.10 * (v - 0.5)).astype(np.float32)
        tone = 0.36 * g + 0.08 * smoothstep(0.55, 1.0, v) * smoothstep(0.2, 0.6, u)
        self.ht = cv2.GaussianBlur(self.half.splat(tone, 0.46 * self.half.sp, lo=0.02, hi=0.06, gamma=0.55, size_jit=0.0, rmin=0.0), (0, 0), 0.5 * s)
        self.alpha = (opacity - 0.16 * g).astype(np.float32)
        self.light = (1.0 + 0.05 * (0.5 - u) + 0.04 * (0.5 - v) + 0.035 * np.exp(-((u + v - 0.72) / 0.14) ** 2)).astype(np.float32)
        inn = np.clip(-self.sd, 0, None) / s
        edge = np.exp(-inn / 2.2)
        diag = (u + v) / 2.0
        self.rim_hi = (edge * np.clip(1.0 - diag * 1.9, 0, 1) * 0.55).astype(np.float32)
        self.rim_lo = (edge * np.clip(diag * 1.9 - 0.9, 0, 1) * 0.40).astype(np.float32)
        m = np.zeros((self.H, self.W), np.float32)
        m[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw] = self.mask
        tight = np.roll(cv2.GaussianBlur(m, (0, 0), 5 * s), (int(4 * s), int(5 * s)), (0, 1))
        wide = np.roll(cv2.GaussianBlur(m, (0, 0), 24 * s), (int(12 * s), int(16 * s)), (0, 1))
        self.shadow = ((0.30 * tight + 0.24 * wide) * (1.0 - m)).astype(np.float32)

    def backdrop(self, bg):
        s = self.s
        pad = int(96 * s)
        xs = np.clip(np.arange(self.x0 - pad, self.x0 + self.cw + pad), 0, self.W - 1)
        ys = np.clip(np.arange(self.y0 - pad, self.y0 + self.ch + pad), 0, self.H - 1)
        back = bg[ys][:, xs]
        back = 0.55 * cv2.GaussianBlur(back, (0, 0), 16 * s) + 0.45 * cv2.GaussianBlur(back, (0, 0), 44 * s)
        hh, ww = back.shape[:2]
        cx, cy = ww / 2.0, hh / 2.0
        mag = 1.035
        ox, oy = 5.0 * s, 7.0 * s
        chans = []
        for k, f in enumerate((1.30, 1.0, 0.70)):
            M = np.float32([[mag, 0, cx * (1 - mag) + ox * f], [0, mag, cy * (1 - mag) + oy * f]])
            chans.append(cv2.warpAffine(back[..., k], M, (ww, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
        back = np.stack(chans, -1)[pad:pad + self.ch, pad:pad + self.cw]
        luma = back @ LUMA
        return np.clip(luma[..., None] + (back - luma[..., None]) * 1.25, 0.0, 1.0)

    def compose(self, bg, tone=None, lines=None):
        out = bg * (1.0 - self.shadow)[..., None]
        back = self.backdrop(bg)
        paper = self.paper[None, None, :] * (1.0 + 0.035 * (self.fib - 0.5) + 0.05 * (self.grain - 0.5))[..., None]
        a = self.alpha[..., None]
        c = back * (1.0 - a) + paper * a
        c = np.power(np.clip(c, 0.0, 1.0), 0.86) * self.light[..., None]
        c = c + self.rim_hi[..., None] * (1.0 - c)
        c = c * (1.0 - self.rim_lo[..., None])
        ht = (self.ht * 0.80)[..., None]
        c = c * (1.0 - ht * (1.0 - self.blue[None, None, :]))
        if tone is not None:
            ai = self.dots.splat(0.84 * np.power(np.clip(tone, 0.0, 1.0), 1.3), 0.58 * self.dots.sp, lo=0.05, hi=0.40, gamma=0.75)
            if lines is not None:
                ai = np.maximum(ai, lines)
            ai = ai[..., None]
            c = c * (1.0 - ai * (1.0 - self.ink[None, None, :]))
        reg = out[self.y0:self.y0 + self.ch, self.x0:self.x0 + self.cw]
        mk = self.mask[..., None]
        reg[:] = c * mk + reg * (1.0 - mk)
        return out
