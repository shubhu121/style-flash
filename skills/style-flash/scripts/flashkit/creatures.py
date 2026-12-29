import math
import numpy as np
import cv2
from .core import spline, circle_pts, rot_pts, ease, smoothstep

class Canvas:
    def __init__(self, w, h, ss=2):
        self.w, self.h, self.ss = int(w), int(h), ss
        self.W, self.H = self.w * ss, self.h * ss
        self.T = np.zeros((self.H, self.W), np.float32)
        self.L = np.zeros((self.H, self.W), np.float32)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.X = (xx / self.W) * 2.0 - 1.0
        self.Y = (yy / self.H) * 2.0 - 1.0

    def px(self, pts):
        p = np.asarray(pts, np.float64)
        return np.stack([(p[..., 0] * 0.5 + 0.5) * self.W, (p[..., 1] * 0.5 + 0.5) * self.H], -1)

    def _bbox(self, p, pad=3):
        x0 = int(max(0, math.floor(p[:, 0].min()) - pad))
        x1 = int(min(self.W, math.ceil(p[:, 0].max()) + pad))
        y0 = int(max(0, math.floor(p[:, 1].min()) - pad))
        y1 = int(min(self.H, math.ceil(p[:, 1].max()) + pad))
        return x0, y0, x1, y1

    def _comp(self, mf, tone, mode, box):
        y0, y1, x0, x1 = box
        T = self.T[y0:y1, x0:x1]
        t = tone[y0:y1, x0:x1] if isinstance(tone, np.ndarray) else tone
        if mode == 'replace':
            T[:] = T * (1.0 - mf) + mf * t
        elif mode == 'screen':
            T[:] = 1.0 - (1.0 - T) * (1.0 - mf * t)
        elif mode == 'darken':
            T[:] = np.maximum(T, mf * t)
        elif mode == 'lighten':
            T[:] = np.minimum(T, 1.0 - mf * (1.0 - t))
        elif mode == 'erase':
            T[:] = T * (1.0 - mf)

    def _fill(self, p):
        x0, y0, x1, y1 = self._bbox(p)
        if x1 <= x0 or y1 <= y0:
            return None, None
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        q = np.round((p - np.array([x0, y0])) * 16).astype(np.int32)
        cv2.fillPoly(m, [q], 255, cv2.LINE_8, 4)
        return m.astype(np.float32) / 255.0, (y0, y1, x0, x1)

    def poly(self, pts, tone=1.0, mode='replace'):
        mf, box = self._fill(self.px(pts))
        if mf is not None:
            self._comp(mf, tone, mode, box)

    def poly_px(self, p, tone=1.0, mode='replace'):
        mf, box = self._fill(np.asarray(p, np.float64))
        if mf is not None:
            self._comp(mf, tone, mode, box)

    def ellipse(self, cx, cy, rx, ry=None, ang=0.0, tone=1.0, mode='replace', n=56):
        self.poly(circle_pts(cx, cy, rx, n, ry, ang), tone, mode)

    def _ribbon(self, pts, width):
        p = self.px(pts)
        n = len(p)
        width = np.asarray(width, np.float64)
        if width.ndim == 1 and len(width) != n:
            width = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(width)), width)
        wd = np.broadcast_to(width, (n,)) * 0.5 * self.W
        d = np.gradient(p, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        hw = (wd * 0.5)[:, None]
        return p, nrm, hw, wd

    def stroke(self, pts, width, tone=1.0, mode='replace', caps=True):
        p, nrm, hw, wd = self._ribbon(pts, width)
        self.poly_px(np.concatenate([p + nrm * hw, (p - nrm * hw)[::-1]]), tone, mode)
        if caps:
            self.poly_px(circle_pts(p[0, 0], p[0, 1], wd[0] / 2.0, 20), tone, mode)
            self.poly_px(circle_pts(p[-1, 0], p[-1, 1], wd[-1] / 2.0, 20), tone, mode)

    def line(self, pts, width, alpha=1.0):
        p, nrm, hw, wd = self._ribbon(pts, width)
        mf, box = self._fill(np.concatenate([p + nrm * hw, (p - nrm * hw)[::-1]]))
        if mf is None:
            return
        y0, y1, x0, x1 = box
        L = self.L[y0:y1, x0:x1]
        np.maximum(L, mf * alpha, out=L)

    def blob(self, cx, cy, rx, ry, ang, tone, mode='lighten'):
        R = max(rx, ry)
        x0, y0, x1, y1 = self._bbox(self.px([(cx - R, cy - R), (cx + R, cy + R)]))
        if x1 <= x0 or y1 <= y0:
            return
        X = self.X[y0:y1, x0:x1] - cx
        Y = self.Y[y0:y1, x0:x1] - cy
        c, s = math.cos(ang), math.sin(ang)
        u = (X * c + Y * s) / rx
        v = (-X * s + Y * c) / ry
        m = np.clip(1.0 - (u * u + v * v), 0.0, 1.0) ** 2
        self._comp(m, tone, mode, (y0, y1, x0, x1))

    def finish(self):
        T = cv2.resize(self.T, (self.w, self.h), interpolation=cv2.INTER_AREA)
        L = cv2.resize(self.L, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return np.clip(T, 0.0, 1.0), np.clip(L, 0.0, 1.0)

def ik2(c, e, l1, l2, prefer):
    c = np.asarray(c, float)
    e = np.asarray(e, float)
    d = e - c
    dist = float(np.linalg.norm(d))
    u = d / (dist + 1e-9)
    dist = min(max(dist, abs(l1 - l2) * 1.001 + 1e-6), (l1 + l2) * 0.999)
    a_ = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
    h = math.sqrt(max(l1 * l1 - a_ * a_, 0.0))
    mid = c + u * a_
    n = np.array([-u[1], u[0]])
    k1 = mid + n * h
    k2 = mid - n * h
    return (k1 if prefer(k1) else k2), c + u * dist

class LunaMoth:
    cycles = 2
    F = [(0.0, -0.02), (0.10, -0.07), (0.28, -0.14), (0.52, -0.20), (0.78, -0.215), (0.95, -0.18), (1.03, -0.10), (1.01, 0.0), (0.96, 0.12), (0.89, 0.25), (0.80, 0.37), (0.72, 0.44), (0.60, 0.43), (0.42, 0.36), (0.24, 0.24), (0.10, 0.12), (0.0, 0.06)]
    H = [(0.0, -0.02), (0.20, -0.06), (0.45, -0.04), (0.68, 0.05), (0.84, 0.20), (0.89, 0.38), (0.85, 0.56), (0.75, 0.70), (0.62, 0.79), (0.62, 0.95), (0.65, 1.15), (0.70, 1.36), (0.76, 1.52), (0.76, 1.62), (0.69, 1.64), (0.64, 1.52), (0.60, 1.32), (0.56, 1.12), (0.52, 0.94), (0.48, 0.82), (0.30, 0.74), (0.15, 0.56), (0.05, 0.30), (0.0, 0.10)]

    @staticmethod
    def wing(side, root, span, theta, sweep, tail=0.0):
        def T(uv):
            uv = np.asarray(uv, float)
            u = uv[..., 0] * math.cos(theta)
            v = uv[..., 1] * (1.0 - 0.08 * math.sin(theta)) - 0.10 * uv[..., 0] * math.sin(theta)
            c, s = math.cos(sweep), math.sin(sweep)
            x = root[0] + span * (u * c + v * s)
            y = root[1] + span * (-u * s + v * c)
            if tail:
                x = x + 0.05 * np.clip((uv[..., 1] - 0.82) / 0.8, 0, 1) ** 2 * tail
            return np.stack([x * side, y], -1)
        return T

    def draw(self, cv, ph):
        a = 2 * math.pi * ph
        lift = 0.5 - 0.5 * math.cos(a)
        th = math.radians(54) * lift
        th_h = math.radians(54) * (0.5 - 0.5 * math.cos(a - 0.5))
        sw_f = math.radians(-2 + 7 * math.sin(a + 0.3))
        sw_h = math.radians(-6 + 6 * math.sin(a - 0.2))
        brot = math.radians(1.8) * math.sin(a - 0.6)
        sway = 0.012 * math.sin(a)
        def B(pts):
            return rot_pts(np.asarray(pts, float) + (sway, 0.0), brot, (0.0, 0.1))
        X, Y = np.abs(cv.X), cv.Y
        hfield = 0.34 + 0.30 * np.exp(-((X - 0.06) ** 2 + (Y + 0.22) ** 2) / 0.10)
        ffield = 0.38 + 0.34 * np.exp(-((X - 0.07) ** 2 + (Y + 0.36) ** 2) / 0.12)
        for side in (1, -1):
            Hw = self.wing(side, (0.06, -0.22), 0.66, th_h, sw_h, tail=math.sin(a - 1.2))
            cv.poly(B(Hw(spline(self.H, 8, closed=True))), hfield)
            cv.poly(B(Hw(spline(self.H[8:20], 6, closed=True))), 0.66)
            cv.stroke(B(Hw(spline(self.H[3:9], 8) + (-0.02, 0.0))), 0.030, 0.62)
            for tg in ((0.86, 0.26), (0.86, 0.46), (0.76, 0.66), (0.56, 0.80), (0.34, 0.72)):
                mid = (0.06 + (tg[0] - 0.06) * 0.5, 0.04 + (tg[1] - 0.04) * 0.5 - 0.03)
                cv.stroke(B(Hw(spline([(0.06, 0.04), mid, tg], 8))), 0.013, 0.20, 'lighten')
            for rad, tn in ((0.085, 0.92), (0.062, 0.10), (0.040, 0.85), (0.020, 0.12)):
                cv.poly(B(Hw(circle_pts(0.46 + (0.085 - rad) * 0.2, 0.32 + (0.085 - rad) * 0.15, rad, 40, rad * 0.88))), tn)
        for side in (1, -1):
            Fw = self.wing(side, (0.07, -0.36), 0.82, th, sw_f)
            cv.poly(B(Fw(spline(self.F, 8, closed=True))), ffield)
            cv.stroke(B(Fw(spline(self.F[0:7], 8) + (0.0, 0.024))), 0.044, 0.84)
            cv.stroke(B(Fw(spline(self.F[6:12], 8) + (-0.022, 0.0))), 0.034, 0.64)
            for tg in ((0.98, -0.12), (0.99, 0.0), (0.93, 0.14), (0.85, 0.28), (0.76, 0.40), (0.60, 0.42), (0.40, 0.33)):
                mid = (0.08 + (tg[0] - 0.08) * 0.5, 0.02 + (tg[1] - 0.02) * 0.5 - 0.025)
                cv.stroke(B(Fw(spline([(0.08, 0.02), mid, tg], 8))), 0.013, 0.22, 'lighten')
            for rad, tn in ((0.052, 0.92), (0.034, 0.10), (0.018, 0.85)):
                cv.poly(B(Fw(circle_pts(0.58, 0.08, rad, 36, rad * 0.9))), tn)
        cv.stroke(B(spline([(0.0, -0.22), (0.0, -0.05), (0.0, 0.14), (0.0, 0.30)], 10)), np.linspace(0.15, 0.04, 31), 0.78)
        for yy in np.linspace(-0.14, 0.24, 6):
            ww = 0.075 - (yy + 0.22) * 0.10
            cv.stroke(B([(-ww, yy), (ww, yy)]), 0.012, 0.42, 'lighten')
        cv.ellipse(0.0, -0.33, 0.092, 0.125, 0.0, 0.0)
        cv.poly(B(circle_pts(sway, -0.33, 0.092, 56, 0.125)), 0.88)
        cv.poly(B(circle_pts(sway, -0.425, 0.074, 40, 0.030)), 0.48)
        cv.poly(B(circle_pts(sway, -0.478, 0.056, 40, 0.040)), 0.92)
        for side in (1, -1):
            cv.poly(B(circle_pts(sway + side * 0.047, -0.482, 0.018, 20)), 1.0)
            tip = (side * (0.19 + 0.015 * math.sin(a + 0.5)), -0.78)
            rach = spline([(side * 0.03, -0.50), (side * 0.10, -0.66), tip], 14)
            cv.line(B(rach), 0.012, 0.95)
            d = np.gradient(rach, axis=0)
            nrm = np.stack([-d[:, 1], d[:, 0]], 1)
            nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
            for i in range(2, len(rach) - 1):
                t = i / float(len(rach) - 1)
                ln = 0.042 * math.sin(math.pi * min(1.0, t * 1.1)) ** 0.7
                for sg in (1, -1):
                    cv.line(B([rach[i], rach[i] + nrm[i] * ln * sg]), 0.008, 0.85)

LEGS = [
    ((0.20, -0.24), (0.70, -0.58), (0.75, -0.66), 0.0),
    ((0.23, -0.10), (0.90, -0.04), (0.97, 0.24), 0.5),
    ((0.21, 0.03), (0.70, 0.58), (0.72, 0.69), 0.0),
]

class StagBeetle:
    cycles = 2
    E = [(0.0, -0.03), (0.14, -0.035), (0.245, -0.01), (0.29, 0.08), (0.305, 0.24), (0.295, 0.42), (0.255, 0.60), (0.17, 0.76), (0.07, 0.85), (0.0, 0.865)]
    PR = [(0.0, -0.305), (0.14, -0.31), (0.24, -0.285), (0.295, -0.21), (0.29, -0.11), (0.235, -0.045), (0.12, -0.025), (0.0, -0.02)]
    HD = [(0.0, -0.465), (0.10, -0.47), (0.17, -0.44), (0.195, -0.38), (0.17, -0.315), (0.08, -0.30), (0.0, -0.30)]

    @staticmethod
    def mirror(pts):
        p = np.asarray(pts, float).copy()
        p[:, 0] *= -1.0
        return p

    def leg(self, cv, P, k, side, ph):
        coxa, rest, tdir, phs = LEGS[k]
        s = (ph + phs + (0.5 if side < 0 else 0.0)) % 1.0
        A = 0.20
        if s < 0.6:
            dy = A * (0.5 - s / 0.6)
            lf = 0.0
        else:
            q = (s - 0.6) / 0.4
            dy = A * (-0.5 + ease(q))
            lf = math.sin(math.pi * q)
        F = np.array([rest[0] + 0.035 * lf, rest[1] + dy])
        td = np.array(tdir) / np.linalg.norm(tdir)
        E = F - td * 0.22
        pref = (lambda p: p[1] < (coxa[1] + E[1]) / 2.0) if k == 0 else (lambda p: p[0] > (coxa[0] + E[0]) / 2.0)
        K, E = ik2(coxa, E, 0.30, 0.32, pref)
        def M(p):
            return P(np.asarray(p, float) * (side, 1.0))
        cv.stroke(M(spline([coxa, K], 6)), np.linspace(0.078, 0.060, 6), 0.92)
        cv.stroke(M(spline([K, E], 6)), np.linspace(0.052, 0.036, 6), 0.92)
        d = E - K
        nn = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        if nn[0] < 0:
            nn = -nn
        for q in (0.3, 0.55, 0.8):
            b = K + d * q
            cv.poly(M([b + nn * 0.02, b + d / np.linalg.norm(d) * 0.02 + nn * 0.065, b + d / np.linalg.norm(d) * 0.045 + nn * 0.015]), 0.95)
        cv.ellipse(M(K)[0], M(K)[1], 0.020, 0.020, 0.0, 0.55, 'lighten', n=20)
        cv.ellipse(M(E)[0], M(E)[1], 0.016, 0.016, 0.0, 0.55, 'lighten', n=20)
        cv.stroke(M(spline([E, F], 6)), np.linspace(0.024, 0.016, 6), 0.95)
        for q in (0.2, 0.4, 0.6, 0.8):
            b = E + (F - E) * q
            cv.stroke(M([b - nn * 0.013, b + nn * 0.013]), 0.007, 0.5, 'lighten', caps=False)
        for sg in (1, -1):
            e2 = td + nn * sg * 0.45
            cv.stroke(M([F, F + e2 / np.linalg.norm(e2) * 0.045]), np.linspace(0.012, 0.004, 2), 0.95)

    def draw(self, cv, ph):
        a = 2 * math.pi * ph
        yaw = math.radians(2.2) * math.sin(a)
        sh = 0.012 * math.sin(a + 1.0)
        def P(pts):
            return rot_pts(np.asarray(pts, float) + (sh, 0.0), yaw, (0.0, 0.2))
        hy = math.radians(2.0) * math.sin(a + 0.8)
        def Hd(pts):
            return P(rot_pts(np.asarray(pts, float), hy, (0.0, -0.30)))
        for side in (1, -1):
            for k in range(3):
                self.leg(cv, P, k, side, ph)
        e = self.E + [(-x, y) for (x, y) in self.E[-2:0:-1]]
        cv.poly(P(spline(e, 8, closed=True)), 0.90)
        for side in (1, -1):
            for kk in (0.86, 0.70, 0.54, 0.38, 0.22):
                path = spline([(x * kk, -0.02 + (y + 0.02) * (0.25 + 0.75 * kk)) for (x, y) in self.E[1:]], 8)
                cv.stroke(P(path * (side, 1)), 0.010, 0.50, 'lighten')
            c = P([(side * 0.17, 0.28)])[0]
            cv.blob(c[0], c[1], 0.065, 0.27, side * 0.12, 0.40, 'lighten')
        cv.stroke(P([(0.0, -0.02), (0.0, 0.86)]), 0.012, 0.34, 'lighten')
        cv.poly(P([(0.0, -0.035), (0.04, -0.03), (0.0, 0.03)]), 0.58)
        pr = self.PR + [(-x, y) for (x, y) in self.PR[-2:0:-1]]
        cv.poly(P(spline(pr, 8, closed=True)), 0.88)
        c = P([(0.0, -0.17)])[0]
        cv.blob(c[0], c[1], 0.13, 0.07, 0.0, 0.48, 'lighten')
        hd = self.HD + [(-x, y) for (x, y) in self.HD[-2:0:-1]]
        cv.poly(Hd(spline(hd, 8, closed=True)), 0.92)
        ma = math.radians(4 + 5 * math.sin(a + 0.4))
        an = math.radians(9) * math.sin(2 * a + 0.5)
        for side in (1, -1):
            cv.ellipse(*Hd([(side * 0.185, -0.385)])[0], 0.028, 0.028, 0.0, 1.0, n=24)
            cv.ellipse(*Hd([(side * 0.192, -0.392)])[0], 0.008, 0.008, 0.0, 0.4, 'lighten', n=12)
            def Md(pts, base=(0.085, -0.45)):
                return Hd(rot_pts(np.asarray(pts, float), ma, base) * (side, 1))
            mpath = spline([(0.085, -0.45), (0.17, -0.53), (0.225, -0.63), (0.225, -0.73), (0.17, -0.82), (0.09, -0.875)], 8)
            cv.stroke(Md(mpath), np.linspace(0.085, 0.012, len(mpath)) ** 1.0, 0.94)
            cv.poly(Md([(0.20, -0.61), (0.105, -0.655), (0.205, -0.69)]), 0.94)
            cv.stroke(Md([(0.15, -0.825), (0.075, -0.80)]), np.linspace(0.03, 0.008, 2), 0.94)
            def Ad(pts):
                return Hd(rot_pts(np.asarray(pts, float), an, (0.175, -0.43)) * (side, 1))
            cv.line(Ad(spline([(0.175, -0.43), (0.26, -0.455), (0.33, -0.50)], 8)), 0.018, 0.95)
            cv.line(Ad(spline([(0.33, -0.50), (0.37, -0.58), (0.385, -0.665)], 8)), 0.015, 0.95)
            for q in ((0.385, -0.665), (0.402, -0.70), (0.392, -0.735)):
                cv.ellipse(*Ad([q])[0], 0.024, 0.016, 0.3 * side, 0.95, n=20)

class MoonJelly:
    cycles = 2

    def __init__(self):
        r = np.random.default_rng(5)
        self.tl = r.uniform(0.28, 0.56, 22)
        self.tp = r.uniform(0, 6.28, 22)

    def draw(self, cv, ph):
        a = 2 * math.pi * ph
        s = ph % 1.0
        c = ease(s / 0.32) if s < 0.32 else 1.0 - ease((s - 0.32) / 0.68)
        R = 0.52 * (1.0 - 0.26 * c)
        Hb = 0.40 * (1.0 + 0.28 * c)
        yo = -0.05 * math.sin(a - 1.9)
        tilt = math.radians(3.5) * math.sin(a + 0.7)
        ay = -0.66 + yo
        def P(pts):
            return rot_pts(np.asarray(pts, float) * 1.12 + (0.0, 0.06), tilt, (0.0, 0.0))
        y_rim = ay + Hb * (1.0 + math.sin(0.22))
        xr = R * math.cos(0.22)
        def front(u):
            return np.array([-xr + 2 * xr * u, y_rim + 0.05 * math.sin(math.pi * u) + 0.012 * abs(math.sin(8 * math.pi * u))])
        for k in range(22):
            u = (k + 0.5) / 22.0
            m = front(u)
            L = self.tl[k] * (1.0 + 0.05 * c)
            ss = np.linspace(0, 1, 22)
            x = m[0] + 0.035 * ss * np.sin(2 * math.pi * 1.6 * ss - a + self.tp[k]) + 0.02 * ss * math.sin(a + k)
            y = m[1] + L * ss
            cv.line(P(np.stack([x, y], 1)), np.linspace(0.014, 0.006, 22), 0.9)
        y0 = ay + Hb * 0.92
        for k in range(5):
            x0 = (k - 2) * 0.055
            L = (0.98 - 0.10 * abs(k - 2)) * (1.0 + 0.06 * c)
            w0 = 0.062 * (1.0 - 0.12 * c)
            ss = np.linspace(0, 1, 40)
            x = x0 * (1.0 + 0.6 * ss) + 0.07 * ss * np.sin(2 * math.pi * 1.1 * ss - a + k * 0.9) * (0.3 + ss)
            y = y0 + L * ss
            w = w0 * (0.4 + 0.6 * np.clip(ss / 0.2, 0, 1)) * (1.0 - 0.6 * ss)
            lf = np.stack([x - w * (1.0 + 0.4 * np.sin(2 * math.pi * 6 * ss + k + a)), y], 1)
            rt = np.stack([x + w * (1.0 + 0.4 * np.sin(2 * math.pi * 6 * ss + k * 2 - a)), y], 1)
            cv.poly(P(np.concatenate([lf, rt[::-1]])), 0.40)
            cv.line(P(lf), 0.010, 0.70)
            cv.line(P(rt), 0.010, 0.70)
        th = np.linspace(-0.22, math.pi + 0.22, 70)
        dome = np.stack([-R * np.cos(th), ay + Hb * (1.0 - np.sin(th))], 1)
        fr = np.array([front(u) for u in np.linspace(0, 1, 60)])
        bell = np.concatenate([dome, fr[1:-1]])
        X, Y = cv.X, cv.Y
        bf = (0.16 + 0.26 * smoothstep(0.25, 1.05, ((Y - 0.06) / 1.12 - ay) / Hb)).astype(np.float32)
        cv.poly(P(bell), bf, 'screen')
        cv.line(P(dome), 0.014, 0.9)
        cv.line(P(fr), 0.014, 0.9)
        for psi in np.linspace(-1.35, 1.35, 13):
            pp = np.linspace(0.16, 1.42, 20)
            x = R * np.sin(pp) * math.sin(psi)
            y = ay + Hb * (1.0 - np.cos(pp))
            cv.stroke(P(np.stack([x, y], 1)), 0.011, 0.44, 'darken')
        for gx in (-0.13, 0.13):
            ring = circle_pts(gx, ay + Hb * 0.36, 0.095, 40, 0.052)
            cv.stroke(P(np.vstack([ring, ring[:2]])), 0.024, 0.66, 'darken', caps=False)
        cv.blob(0.0, (ay + Hb * 0.30) * 1.12 + 0.06, 0.22, 0.11, 0.0, 0.22, 'darken')

class Lily:
    cycles = 1
    phase0 = 0.16

    def __init__(self):
        r = np.random.default_rng(11)
        self.spots = []
        for k in range(6):
            n = 30
            self.spots.append((r.uniform(0.06, 0.74, n), r.uniform(-0.82, 0.82, n), r.uniform(0.010, 0.022, n)))

    @staticmethod
    def open(ph):
        if ph < 0.40:
            return ease(ph / 0.40)
        if ph < 0.60:
            return 1.0
        return 1.0 - ease((ph - 0.60) / 0.40)

    def draw(self, cv, ph):
        e = self.open(ph)
        a = 2 * math.pi * ph
        lean = 0.42
        el = 0.20
        ax = np.array([0.0, math.cos(lean), math.sin(lean)])
        rv = np.array([1.0, 0.0, 0.0])
        fw = np.array([0.0, -math.sin(lean), math.cos(lean)])
        sway = 0.02 * math.sin(a)
        def proj(P3):
            P3 = np.asarray(P3, float)
            x = P3[..., 0] + sway * (P3[..., 1] + 0.3)
            y = P3[..., 1] * math.cos(el) - P3[..., 2] * math.sin(el)
            return np.stack([x, 0.24 - y], -1)
        def dirv(psi):
            return math.cos(psi) * rv + math.sin(psi) * fw
        def sidev(psi):
            return -math.sin(psi) * rv + math.cos(psi) * fw
        def curve(psi, L, phi0, kap, n=28, W=0.0, curl=0.16):
            s = np.linspace(0, 1, n)
            phi = phi0 + kap * s ** 1.5
            t = np.sin(phi)[:, None] * dirv(psi)[None, :] + np.cos(phi)[:, None] * ax[None, :]
            C = L * np.cumsum(t, axis=0) / (n - 1.0)
            if W <= 0:
                return s, C, None, None, None, t
            w = W * np.sin(np.pi * s ** 0.8) ** 0.85
            sv = sidev(psi)
            nrm = np.cross(t, sv[None, :])
            off = curl * w[:, None] * nrm
            return s, C, w, C - w[:, None] * sv[None, :] + off, C + w[:, None] * sv[None, :] + off, t
        stem = spline([(0.0, 0.24), (0.01, 0.50), (0.035, 0.78), (0.07, 1.08)], 12)
        cv.stroke(stem, np.linspace(0.050, 0.058, len(stem)), 0.74)
        cv.line(stem + (-0.012, 0.0), 0.010, 0.55)
        for (pts, wd) in (([(0.015, 0.78), (-0.26, 0.60), (-0.56, 0.48), (-0.84, 0.54)], 0.095), ([(0.05, 0.95), (0.30, 0.79), (0.58, 0.69), (0.84, 0.77)], 0.090)):
            pth = spline([(x + 0.012 * math.sin(a + x * 3.0), y) for (x, y) in pts], 12)
            ss = np.linspace(0, 1, len(pth))
            cv.stroke(pth, wd * np.sin(np.pi * ss ** 0.7) ** 0.9 + 0.004, 0.56)
            cv.stroke(pth, 0.012, 0.24, 'lighten')
        tep = []
        for k in range(6):
            outer = (k % 2 == 0)
            psi = math.radians(90 + 60 * k)
            phi0 = math.radians(7 + (58 if outer else 46) * e)
            kap = math.radians(8 + (78 if outer else 66) * e)
            s, C, w, lf, rt, t = curve(psi, 0.92, phi0, kap, W=0.150 if outer else 0.138)
            tep.append((float(C[len(C) // 2, 2]), k, s, C, w, lf, rt, outer, t))
        tep.sort(key=lambda q: q[0])
        def draw_tepal(q):
            z, k, s, C, w, lf, rt, outer, t = q
            front = z > 0.0
            L2 = proj(lf)
            R2 = proj(rt)
            base = 0.30 + (0.10 if front else 0.0)
            for i in range(len(s) - 1):
                tn = base + 0.30 * (1.0 - 0.5 * (s[i] + s[i + 1])) ** 1.6
                cv.poly(np.array([L2[i], L2[i + 1], R2[i + 1], R2[i]]), tn)
            cv.line(L2, 0.010, 0.75)
            cv.line(R2, 0.010, 0.75)
            cv.line(proj(C), 0.013, 0.70)
            sv = sidev(math.radians(90 + 60 * k))
            nrm = np.cross(t, sv[None, :])
            sp_s, sp_l, sp_z = self.spots[k]
            for j in range(len(sp_s)):
                i = min(len(s) - 1, int(sp_s[j] * (len(s) - 1)))
                pt = C[i] + sp_l[j] * w[i] * sv + 0.16 * w[i] * nrm[i]
                q2 = proj(pt)
                cv.ellipse(q2[0], q2[1], sp_z[j], sp_z[j] * 1.25, 0.0, 0.95, 'darken', n=14)
        for q in tep:
            if q[0] <= 0.0:
                draw_tepal(q)
        for i in range(6):
            psi = math.radians(60 * i + 26)
            s, C, _, _, _, t = curve(psi, 0.56, math.radians(10 + 30 * e), math.radians(6 + 16 * e), n=12)
            p2 = proj(C)
            cv.line(p2, 0.016, 0.95)
            sv = sidev(psi)
            d2 = proj(C[-1] + sv * 0.08) - p2[-1]
            ang = math.atan2(d2[1], d2[0])
            cv.ellipse(p2[-1][0], p2[-1][1], 0.095, 0.030, ang, 0.95, n=28)
            cv.stroke([p2[-1] - d2 / np.linalg.norm(d2) * 0.06, p2[-1] + d2 / np.linalg.norm(d2) * 0.06], 0.008, 0.45, 'lighten')
        s, C, _, _, _, t = curve(0.9, 0.72, math.radians(5 + 16 * e), math.radians(4 + 10 * e), n=14)
        p2 = proj(C)
        cv.line(p2, 0.022, 0.92)
        for q in range(3):
            off = proj(C[-1] + 0.034 * (math.cos(q * 2.094) * rv + math.sin(q * 2.094) * fw))
            cv.ellipse(off[0], off[1], 0.036, 0.028, 0.0, 0.86, n=20)
        for q in tep:
            if q[0] > 0.0:
                draw_tepal(q)

from .creatures3d import SUBJECTS3D

SUBJECTS = {'luna-moth': LunaMoth, 'stag-beetle': StagBeetle, 'moon-jelly': MoonJelly, 'lily': Lily}
SUBJECTS.update(SUBJECTS3D)
