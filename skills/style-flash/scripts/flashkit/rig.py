import math
import numpy as np

LIGHT = (-0.45, 0.65, 0.60)

def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

class Cam:
    def __init__(self, alpha, eps, roll=0.0, dist=5.0, scale=1.0, shift=(0.0, 0.0)):
        c = np.array([math.cos(eps) * math.cos(alpha), math.cos(eps) * math.sin(alpha), math.sin(eps)])
        ref = np.array([0.0, 0.0, 1.0])
        u = ref - (ref @ c) * c
        if np.linalg.norm(u) < 1e-3:
            ref = np.array([1.0, 0.0, 0.0])
            u = ref - (ref @ c) * c
        u = unit(u)
        r = np.cross(u, c)
        R = np.stack([r, u, c])
        if roll:
            R = rot_z(roll) @ R
        self.R = R
        self.dist = dist
        self.scale = scale
        self.shift = shift

    def view(self, P):
        return np.asarray(P, float) @ self.R.T

    def proj(self, P):
        Q = self.view(P)
        k = self.dist / (self.dist - Q[..., 2])
        return np.stack([Q[..., 0] * k * self.scale + self.shift[0], -Q[..., 1] * k * self.scale + self.shift[1]], -1)

    def line3(self, P, width, alpha=1.0):
        return self.proj(P), width * self.scale, alpha

def rigid(fn, R=None, t=None):
    def g(S, T):
        P = fn(S, T)
        if R is not None:
            P = P @ np.asarray(R).T
        if t is not None:
            P = P + np.asarray(t, float)
        return P
    return g

def spindle(x0, x1, rad):
    def fn(S, T):
        x = x0 + (x1 - x0) * S
        r = rad(S)
        th = 2 * np.pi * T
        return np.stack([x, r * np.cos(th), r * np.sin(th)], -1)
    def nref(S, T):
        th = 2 * np.pi * T
        return np.stack([np.zeros_like(S), np.cos(th), np.sin(th)], -1)
    return fn, nref

def rect_st(s0, s1, t0, t1, n=14):
    a = np.linspace(s0, s1, n)
    b = np.linspace(t0, t1, n)
    return np.concatenate([np.stack([a, np.full(n, t0)], 1), np.stack([np.full(n, s1), b], 1), np.stack([a[::-1], np.full(n, t1)], 1), np.stack([np.full(n, s0), b[::-1]], 1)])

def disc_st(s0, t0, rs, rt, n=28):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([s0 + rs * np.cos(th), t0 + rt * np.sin(th)], 1)

def patch(cv, cam, fn, nu, nv, tone, back=None, nref=None, bias=0.0, expand=0.006, shade=(0.72, 0.60)):
    S, T = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij')
    P = fn(S, T)
    Q = cam.view(P)
    p2 = cam.proj(P)
    d1 = Q[1:, 1:] - Q[:-1, :-1]
    d2 = Q[1:, :-1] - Q[:-1, 1:]
    N = unit(np.cross(d1, d2))
    if nref is not None:
        d1s = P[1:, 1:] - P[:-1, :-1]
        d2s = P[1:, :-1] - P[:-1, 1:]
        Ns = np.cross(d1s, d2s)
        nr = nref(S, T)
        nr = 0.25 * (nr[1:, 1:] + nr[:-1, :-1] + nr[1:, :-1] + nr[:-1, 1:])
        front = np.sum(Ns * nr, -1) > 0
    else:
        front = N[..., 2] >= 0
    lit = np.abs(N @ unit(np.asarray(LIGHT, float)))
    Sq = 0.25 * (S[1:, 1:] + S[:-1, :-1] + S[1:, :-1] + S[:-1, 1:])
    Tq = 0.25 * (T[1:, 1:] + T[:-1, :-1] + T[1:, :-1] + T[:-1, 1:])
    sh = shade[0] + shade[1] * (1.0 - lit)
    tn = tone(Sq, Tq) if callable(tone) else np.full(Sq.shape, float(tone))
    if back is not None:
        tb = back(Sq, Tq) if callable(back) else np.full(Sq.shape, float(back))
        tn = np.where(front, tn, tb)
    tn = np.clip(tn * sh, 0.05, 1.0)
    z = 0.25 * (Q[1:, 1:, 2] + Q[:-1, :-1, 2] + Q[1:, :-1, 2] + Q[:-1, 1:, 2]) + bias
    info = dict(S=S, T=T, P=P, p2=p2, z=z, shade=sh, front=front)
    nv1 = nv - 1
    for k in np.argsort(z.ravel()):
        i, j = divmod(int(k), nv1)
        quad = np.array([p2[i, j], p2[i + 1, j], p2[i + 1, j + 1], p2[i, j + 1]])
        c = quad.mean(0)
        d = quad - c
        quad = quad + unit(d) * expand
        cv.poly(quad, float(tn[i, j]))
    return info

def shade_at(info, s, t):
    nu, nv = info['z'].shape
    i = int(min(nu - 1, max(0, round(s * nu))))
    j = int(min(nv - 1, max(0, round(t * nv))))
    return float(info['shade'][i, j])

def decal(cv, cam, fn, info, st, tone, mode='replace'):
    cv.poly(cam.proj(fn(st[:, 0], st[:, 1])), float(np.clip(tone * shade_at(info, float(st[:, 0].mean()), float(st[:, 1].mean())), 0.05, 1.0)), mode)

def pline(cv, cam, fn, st, width, alpha=1.0):
    cv.line(cam.proj(fn(st[:, 0], st[:, 1])), width, alpha)

def order_depth(cam, items):
    out = []
    for it in items:
        S, T = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 7), indexing='ij')
        z = float(cam.view(it['fn'](S, T))[..., 2].mean()) + it.get('bias', 0.0)
        out.append((z, it))
    out.sort(key=lambda q: q[0])
    return [it for _, it in out]
