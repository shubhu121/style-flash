import numpy as np
from . import surfaces as sf
from .signs_a import ARCH as A
from .signs_b import ARCH as B

ARCH = dict(A)
ARCH.update(B)

def make_bg(spec, W, H, seed, t):
    kind = spec[0]
    kw = spec[1] if len(spec) > 1 else {}
    r = np.random.default_rng(seed)
    img = ARCH[kind](W, H, r, t, **kw)
    return sf.photo(img, r)
