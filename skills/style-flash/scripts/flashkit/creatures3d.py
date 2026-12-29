import math
import numpy as np
from .core import ease, smoothstep
from .rig import Cam, rot_x, rot_y, rot_z, rigid, spindle, patch, decal, pline, rect_st, disc_st, order_depth

def ease_arr(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

def stroke_fn(up, down, split=0.46):
    def f(t):
        t = np.asarray(t, float) % 1.0
        e = np.where(t < split, ease_arr(t / split), 1.0 - ease_arr((t - split) / (1.0 - split)))
        return down + (up - down) * e
    return f

def wing_fn(side, root, span, lead, trail, beat, tau, lag=0.07, flex=0.07, twist=None):
    def fl(S):
        return beat(tau - lag - flex * S)
    def fn(S, T):
        u = S * span
        v = lead(S) + (trail(S) - lead(S)) * T
        phi = fl(S)
        tw = 0.0 if twist is None else twist(S)
        return np.stack([root[0] + v * np.cos(tw), side * (root[1] + u * np.cos(phi)), root[2] + u * np.sin(phi) + v * np.sin(tw)], -1)
    def nref(S, T):
        phi = fl(S)
        return np.stack([np.zeros_like(S), -side * np.sin(phi), np.cos(phi)], -1)
    return fn, nref

class Butterfly:
    cycles = 3
    phase0 = 0.20

    def draw(self, cv, ph):
        tau = (ph * self.cycles + self.phase0) % 1.0
        a = 2 * math.pi * ph
        cam = Cam(math.radians(-55 + 30 * math.sin(a)), math.radians(38 + 8 * math.sin(a + 0.9)), math.radians(-10 + 8 * math.sin(a + 2.0)), dist=5.0, scale=1.26, shift=(0.0, 0.04))
        beat = stroke_fn(math.radians(78), math.radians(-12))
        bob = 0.045 * math.sin(2 * math.pi * (tau - 0.30))
        pitch = math.radians(7) * math.sin(2 * math.pi * (tau - 0.05))
        Rb = rot_y(pitch)
        off = (0.0, 0.0, bob)
        flead = lambda S: 0.14 + 0.22 * S ** 1.3
        ftrail = lambda S: -0.20 - 0.03 * S + 0.58 * np.clip((S - 0.65) / 0.35, 0, 1) ** 2.0
        hlead = lambda S: 0.02 - 0.12 * S
        htrail = lambda S: -0.34 - 0.12 * np.minimum(S, 0.2) + 0.36 * np.clip((S - 0.2) / 0.8, 0, 1) ** 1.5 - 0.17 * np.exp(-((S - 0.45) / 0.085) ** 2)
        items = []
        for side in (1, -1):
            fn, nr = wing_fn(side, (-0.02, side * 0.03, -0.005), 0.62, hlead, htrail, beat, tau, lag=0.05)
            items.append(dict(fn=fn, nref=nr, bias=-0.05, kind='hind'))
        for side in (1, -1):
            fn, nr = wing_fn(side, (0.10, side * 0.035, 0.0), 0.80, flead, ftrail, beat, tau)
            items.append(dict(fn=fn, nref=nr, bias=0.0, kind='fore'))
        bfn, _ = spindle(0.27, -0.40, lambda S: np.interp(S, [0, 0.08, 0.22, 0.45, 0.8, 1.0], [0.022, 0.036, 0.052, 0.044, 0.026, 0.010]))
        items.append(dict(fn=rigid(bfn, Rb, off), nref=None, bias=0.03, kind='body'))
        for it in order_depth(cam, items):
            if it['kind'] == 'body':
                patch(cv, cam, it['fn'], 18, 14, 0.86)
                continue
            hind = it['kind'] == 'hind'
            base = (lambda S, T: 0.56 + 0.16 * np.exp(-(S / 0.2) ** 2)) if hind else (lambda S, T: 0.52 + 0.18 * np.exp(-(S / 0.18) ** 2))
            fn = it['fn']
            info = patch(cv, cam, fn, 28, 14, base, back=lambda S, T: base(S, T) * 0.7 + 0.12, nref=it['nref'])
            if hind:
                decal(cv, cam, fn, info, rect_st(0.84, 1.0, 0.0, 1.0), 0.95)
                decal(cv, cam, fn, info, disc_st(0.66, 0.70, 0.075, 0.11), 1.0)
                decal(cv, cam, fn, info, disc_st(0.66, 0.70, 0.040, 0.060), 0.10)
                for t0 in (0.22, 0.42):
                    decal(cv, cam, fn, info, disc_st(0.74, t0, 0.040, 0.060), 0.18)
            else:
                decal(cv, cam, fn, info, rect_st(0.88, 1.0, 0.0, 1.0), 0.95)
                for t0 in (0.16, 0.36, 0.56, 0.76):
                    decal(cv, cam, fn, info, disc_st(0.82, t0, 0.030, 0.050), 0.10)
                decal(cv, cam, fn, info, rect_st(0.36, 0.41, 0.10, 0.90), 0.85)
            for t0 in (0.2, 0.4, 0.6, 0.8):
                pline(cv, cam, fn, np.stack([np.linspace(0.03, 0.95, 16), np.full(16, t0)], 1), 0.005, 0.22)
        for side in (1, -1):
            s = np.linspace(0, 1, 14)
            P = np.stack([0.26 + 0.22 * s, side * (0.015 + 0.13 * s ** 1.6), 0.02 + 0.10 * s ** 1.3], -1) @ Rb.T + off
            cv.line(cam.proj(P), 0.011, 0.9)
            q = cam.proj(P[-1])
            cv.ellipse(q[0], q[1], 0.016, 0.016, 0.0, 0.95, n=16)

class Swallow:
    cycles = 3
    phase0 = 0.18

    def draw(self, cv, ph):
        tau = (ph * self.cycles + self.phase0) % 1.0
        a = 2 * math.pi * ph
        cam = Cam(math.radians(-62 + 26 * math.sin(a)), math.radians(22 + 8 * math.sin(a + 1.0)), math.radians(-6 + 8 * math.sin(a + 2.0)), dist=5.0, scale=1.12, shift=(0.0, 0.02))
        amp = 0.30 + 0.70 * (0.5 + 0.5 * math.cos(a))
        up, down = math.radians(52), math.radians(-34)
        mid = 0.5 * (up + down)
        raw = stroke_fn(up, down, split=0.42)
        beat = lambda t: mid + amp * (raw(t) - mid)
        bob = 0.05 * amp * math.sin(2 * math.pi * (tau - 0.32))
        pitch = math.radians(5) * math.sin(2 * math.pi * (tau - 0.08))
        Rb = rot_y(pitch)
        off = (0.0, 0.0, bob)
        twist = lambda S: math.radians(16) * math.sin(2 * math.pi * (tau - 0.12)) * S
        lead = lambda S: np.where(S < 0.4, 0.12 + 0.04 * np.sin(0.5 * np.pi * np.clip(S / 0.4, 0, 1)), 0.16 - 0.26 * np.clip((S - 0.4) / 0.6, 0, 1) ** 1.2)
        trail = lambda S: -0.14 - 0.02 * np.sin(np.pi * S) + 0.0 * S
        items = []
        for side in (1, -1):
            fn, nr = wing_fn(side, (0.06, side * 0.05, 0.02), 0.98, lead, trail, beat, tau, lag=0.0, flex=0.13, twist=twist)
            items.append(dict(fn=fn, nref=nr, bias=0.0, kind='wing'))
        bfn, _ = spindle(0.30, -0.26, lambda S: np.interp(S, [0, 0.06, 0.16, 0.38, 0.7, 1.0], [0.020, 0.056, 0.052, 0.076, 0.056, 0.030]))
        items.append(dict(fn=rigid(bfn, Rb, off), nref=None, bias=0.04, kind='body'))
        def tail_fn(side):
            def fn(S, T):
                w = 0.11 * (1 - S) ** 0.7 + 0.014
                return np.stack([-0.22 - 0.40 * S + 0.06 * (T - 0.5) * S, side * (0.03 + 0.13 * S) + (T - 0.5) * w, -0.01 + 0.03 * S * np.sin(2 * math.pi * (tau - 0.2))], -1) @ Rb.T + off
            return fn
        for side in (1, -1):
            items.append(dict(fn=tail_fn(side), nref=None, bias=0.02, kind='tail'))
        for it in order_depth(cam, items):
            if it['kind'] == 'body':
                patch(cv, cam, it['fn'], 22, 14, lambda S, T: 0.20 + 0.66 * smoothstep(-0.35, 0.35, np.sin(2 * np.pi * T)))
                continue
            if it['kind'] == 'tail':
                patch(cv, cam, it['fn'], 14, 5, lambda S, T: 0.62 + 0.2 * np.sin(np.pi * T))
                continue
            fn = it['fn']
            info = patch(cv, cam, fn, 30, 12, lambda S, T: 0.60 + 0.16 * smoothstep(0.35, 0.9, S), back=lambda S, T: 0.30 + 0.10 * S, nref=it['nref'])
            for t0 in (0.25, 0.5, 0.75):
                pline(cv, cam, fn, np.stack([np.linspace(0.45, 0.97, 14), np.full(14, t0)], 1), 0.006, 0.35)
            pline(cv, cam, fn, np.stack([np.linspace(0.02, 0.97, 16), np.full(16, 0.06)], 1), 0.010, 0.55)
        q = cam.proj(np.array([0.245, 0.0, 0.035]) @ Rb.T + off)
        cv.ellipse(q[0], q[1], 0.014, 0.014, 0.0, 0.08, n=14)
        P = np.array([[0.30, 0.0, 0.0], [0.365, 0.0, -0.006], [0.30, 0.0, 0.022]]) @ Rb.T + off
        cv.poly(cam.proj(P), 0.9)

class Manta:
    cycles = 2
    phase0 = 0.0

    def draw(self, cv, ph):
        tau = (ph * self.cycles + self.phase0) % 1.0
        a = 2 * math.pi * ph
        cam = Cam(math.radians(-48 + 22 * math.sin(a)), math.radians(30 + 8 * math.sin(a + 0.7)), math.radians(5 + 6 * math.sin(a + 2.2)), dist=5.0, scale=0.98, shift=(0.0, 0.0))
        pitch = math.radians(4) * math.sin(2 * math.pi * (tau - 0.2))
        Rb = rot_y(pitch)
        off = (0.0, 0.0, 0.03 * math.sin(2 * math.pi * (tau - 0.3)))
        def fn(S, T):
            y = (0.5 - S) * 2.0 * 0.98
            ay = np.abs(y)
            xf = 0.40 - 0.52 * ay ** 1.25 + 0.15 * np.exp(-((ay - 0.22) / 0.05) ** 2)
            xr = -0.36 + 0.40 * ay ** 1.35
            x = xf + (xr - xf) * T
            z = 0.34 * ay ** 1.4 * np.sin(2 * np.pi * tau - 2.4 * ay - 0.9 * (T - 0.5)) + 0.11 * np.exp(-(ay / 0.28) ** 2) * np.sin(np.pi * T) ** 0.8
            return np.stack([x, y, z], -1) @ Rb.T + off
        def nref(S, T):
            return np.zeros(S.shape + (3,)) + (0.0, 0.0, 1.0)
        info = patch(cv, cam, fn, 46, 16, lambda S, T: 0.70 + 0.12 * np.exp(-((S - 0.5) / 0.1) ** 2), back=lambda S, T: 0.14 + 0.5 * smoothstep(0.40, 0.5, np.abs(S - 0.5)), nref=nref)
        for s0 in (0.36, 0.64):
            decal(cv, cam, fn, info, disc_st(s0, 0.34, 0.055, 0.13), 0.30)
        for s0 in (0.44, 0.56):
            decal(cv, cam, fn, info, disc_st(s0, 0.62, 0.030, 0.10), 0.34)
        s = np.linspace(0, 1, 18)
        P = np.stack([-0.34 - 0.62 * s, 0.03 * s * np.sin(2 * math.pi * (tau - 0.3)), 0.04 * s * np.sin(2 * math.pi * (tau - 0.3) - 1.0)], -1) @ Rb.T + off
        cv.line(cam.proj(P), np.linspace(0.016, 0.005, 18), 0.9)

class Bat:
    cycles = 3
    phase0 = 0.20

    def draw(self, cv, ph):
        tau = (ph * self.cycles + self.phase0) % 1.0
        a = 2 * math.pi * ph
        cam = Cam(math.radians(-66 + 28 * math.sin(a)), math.radians(26 + 8 * math.sin(a + 0.6)), math.radians(-8 + 7 * math.sin(a + 2.4)), dist=5.0, scale=1.10, shift=(0.0, 0.06))
        beat = stroke_fn(math.radians(52), math.radians(-36), split=0.44)
        bob = 0.05 * math.sin(2 * math.pi * (tau - 0.30))
        pitch = math.radians(8) * math.sin(2 * math.pi * (tau - 0.05))
        Rb = rot_y(pitch)
        off = (0.0, 0.0, bob)
        lead = lambda S: np.where(S < 0.38, 0.06 + 0.14 * np.sin(0.5 * np.pi * np.clip(S / 0.38, 0, 1)), 0.20 - 0.22 * np.clip((S - 0.38) / 0.62, 0, 1) ** 1.1)
        trail = lambda S: -0.30 + 0.28 * np.clip((S - 0.38) / 0.62, 0, 1) ** 1.3 + 0.07 * np.abs(np.sin(np.pi * np.clip((S - 0.38) / 0.62, 0, 1) * 3.0)) * (S > 0.38)
        items = []
        for side in (1, -1):
            fn, nr = wing_fn(side, (0.04, side * 0.045, 0.01), 1.0, lead, trail, beat, tau, lag=0.0, flex=0.11)
            items.append(dict(fn=fn, nref=nr, bias=0.0, kind='wing'))
        bfn, _ = spindle(0.17, -0.20, lambda S: np.interp(S, [0, 0.12, 0.4, 0.8, 1.0], [0.040, 0.062, 0.072, 0.050, 0.026]))
        items.append(dict(fn=rigid(bfn, Rb, off), nref=None, bias=0.05, kind='body'))
        for it in order_depth(cam, items):
            if it['kind'] == 'body':
                patch(cv, cam, it['fn'], 16, 14, 0.86)
                continue
            fn = it['fn']
            info = patch(cv, cam, fn, 34, 12, lambda S, T: 0.52 + 0.18 * T + 0.10 * smoothstep(0.3, 0.5, S) * (1 - T), back=lambda S, T: 0.58 + 0.14 * T, nref=it['nref'])
            pline(cv, cam, fn, np.stack([np.linspace(0.02, 0.38, 12), np.full(12, 0.04)], 1), 0.016, 0.9)
            pline(cv, cam, fn, np.stack([np.linspace(0.38, 0.99, 14), np.full(14, 0.03)], 1), 0.012, 0.85)
            for s0 in (0.587, 0.793, 0.995):
                pline(cv, cam, fn, np.stack([np.full(12, s0), np.linspace(0.02, 0.98, 12)], 1), 0.010, 0.8)
        for side in (1, -1):
            P = np.array([[0.13, side * 0.025, 0.045], [0.135, side * 0.085, 0.20], [0.055, side * 0.06, 0.05]]) @ Rb.T + off
            cv.poly(cam.proj(P), 0.82)
        s = np.linspace(0, 1, 8)
        P = np.stack([-0.20 - 0.10 * s, np.zeros_like(s), -0.02 * s], -1) @ Rb.T + off
        cv.line(cam.proj(P), np.linspace(0.014, 0.006, 8), 0.9)

SUBJECTS3D = {'swallowtail': Butterfly, 'swallow': Swallow, 'manta': Manta, 'bat': Bat}
