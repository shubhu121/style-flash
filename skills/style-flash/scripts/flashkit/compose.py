import numpy as np
import cv2
from .core import to_u8, seed_of
from .ink import Card
from .creatures import Canvas, SUBJECTS
from .backgrounds import make_bg
from .themes import THEMES
from .videos import VIDEOS

def render_frames(name, W=1080, H=720, S=2, n=24, only=None):
    theme = THEMES[name]
    sub = SUBJECTS[name]()
    specs = VIDEOS[name]
    Wi, Hi = W * S, H * S
    card = Card(Wi, Hi, seed_of(name, 'card'))
    out = []
    for i in range(n):
        if only is not None and i not in only:
            continue
        bg = make_bg(specs[i % len(specs)], Wi, Hi, seed_of(name, i), theme)
        cv = Canvas(card.cw, card.ch, 2)
        sub.draw(cv, ((i / float(n)) * sub.cycles) % 1.0)
        T, L = cv.finish()
        frame = card.compose(bg, T, L)
        out.append(to_u8(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)))
    return out
