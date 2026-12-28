import numpy as np
import cv2
from .core import to_u8, seed_of
from .ink import Card
from .creatures import Canvas, SUBJECTS
from .backgrounds import make_bg
from .themes import THEMES
from .videos import VIDEOS
from .surfaces import LUMA

def bg_stats(img):
    m = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1, 3).mean(0)
    g = cv2.resize(img, (270, 180), interpolation=cv2.INTER_AREA) @ LUMA
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return np.array([2.2 * float(m @ LUMA), float(m[0] - m[1]), float((m[0] + m[1]) / 2.0 - m[2]), 0.5 * float(e.mean())], np.float32)

def sequence(stats, specs):
    n = len(stats)
    def cost(i, j):
        d = float(np.linalg.norm(stats[i] - stats[j]))
        if specs[i][0] == specs[j][0]:
            d -= 0.6
        return d
    order = [0]
    pool = set(range(1, n))
    while pool:
        nxt = max(sorted(pool), key=lambda k: cost(order[-1], k))
        order.append(nxt)
        pool.discard(nxt)
    def total(o):
        return sum(cost(o[i], o[(i + 1) % n]) for i in range(n))
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                o2 = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if total(o2) > total(order) + 1e-9:
                    order = o2
                    improved = True
    return order

def spec_seed(name, spec):
    return seed_of(name, spec[0], sorted((spec[1] if len(spec) > 1 else {}).items()))

def render_frames(name, W=1080, H=720, S=2, n=24, only=None):
    theme = THEMES[name]
    sub = SUBJECTS[name]()
    specs = [VIDEOS[name][i % len(VIDEOS[name])] for i in range(n)]
    Wi, Hi = W * S, H * S
    card = Card(Wi, Hi, seed_of(name, 'card'))
    if only is None:
        bgs = [make_bg(sp, Wi, Hi, spec_seed(name, sp), theme) for sp in specs]
        order = sequence([bg_stats(b) for b in bgs], specs)
        items = [(i, bgs[order[i]]) for i in range(n)]
    else:
        items = [(i, make_bg(specs[i], Wi, Hi, spec_seed(name, specs[i]), theme)) for i in only]
    out = []
    for i, bg in items:
        cv = Canvas(card.cw, card.ch, 2)
        sub.draw(cv, ((i / float(n)) * sub.cycles + getattr(sub, 'phase0', 0.0)) % 1.0)
        T, L = cv.finish()
        frame = card.compose(bg, T, L)
        out.append(to_u8(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)))
    return out
