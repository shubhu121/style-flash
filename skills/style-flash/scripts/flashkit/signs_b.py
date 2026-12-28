import math
import numpy as np
from PIL import Image, ImageDraw
from .core import *
from .ink import halftone_rgba
from . import surfaces as sf
from .signs_a import INK, ICONS, icon_arrow, over, place

def arrow_sign(W, H, r, t, wall='#c9c7c0', sign='#1c4fa0', kind='arrow'):
    base = sf.plaster(H, W, r, wall)
    u = H / 100.0
    R = H * 0.46
    L = new_layer(int(2 * R + 8 * u), int(2 * R + 8 * u))
    d = ImageDraw.Draw(L)
    c = L.size[0] / 2.0
    d.ellipse((c - R, c - R, c + R, c + R), fill=(245, 245, 242, 255))
    if kind == 'arrow':
        d.ellipse((c - R * 0.93, c - R * 0.93, c + R * 0.93, c + R * 0.93), fill=u8c(sign) + (255,))
        icon_arrow(d, c, c, R * 1.25, r.uniform(-0.5, 0.5), (245, 245, 242, 255))
    else:
        d.ellipse((c - R * 0.93, c - R * 0.93, c + R * 0.93, c + R * 0.93), fill=(245, 245, 242, 255))
        d.ellipse((c - R * 0.80, c - R * 0.80, c + R * 0.80, c + R * 0.80), outline=(216, 40, 28, 255), width=int(R * 0.13))
        ICONS[t['icon']](d, c, c, R * 0.95, INK)
        a = math.radians(45)
        k = R * 0.62
        d.line((c - k * math.cos(a), c - k * math.sin(a), c + k * math.cos(a), c + k * math.sin(a)), fill=(216, 40, 28, 255), width=int(R * 0.13))
    img = over(base, L, W * r.uniform(0.3, 0.7), H * r.uniform(0.45, 0.6), rot=r.uniform(-6, 6), shadow=(int(3 * u), int(6 * u), int(5 * u), 0.4))
    return sf.wear(img, r, dirt=0.3, fade=0.1)

def shipping(W, H, r, t, box='#b2875a'):
    base = sf.cardboard(H, W, r, box)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    TL = new_layer(W, H)
    ImageDraw.Draw(TL).rectangle((0, 0.06 * H, W, 0.20 * H), fill=(214, 190, 140, 205))
    img.alpha_composite(TL)
    lw, lh = int(W * 0.56), int(H * 0.66)
    L = new_layer(lw, lh)
    d = ImageDraw.Draw(L)
    d.rounded_rectangle((0, 0, lw - 1, lh - 1), 1.2 * u, fill=(246, 245, 240, 255), outline=(40, 40, 40, 255), width=int(0.35 * u))
    text_box(d, (5 * u, 4 * u, lw * 0.5, 8 * u), 'FROM', 'barlow_b', 3.0 * u, INK, fit=False)
    text_box(d, (5 * u, 8 * u, lw * 0.5, 20 * u), 'NIGHT DESK\n14 LANTERN ROW', 'plex_m', 2.6 * u, INK, lh=1.25)
    d.rectangle((lw * 0.55, 4 * u, lw - 5 * u, 20 * u), outline=INK, width=int(0.4 * u))
    fit_line(d, (lw * 0.57, 5.5 * u, lw - 7 * u, 18.5 * u), t['stamp'], 'barlow_k', u8c('#d9281c'), align='c')
    text_box(d, (5 * u, 23 * u, lw - 5 * u, 27 * u), 'SHIP TO', 'barlow_b', 3.0 * u, INK, fit=False)
    text_box(d, (5 * u, 27 * u, lw * 0.7, 41 * u), t['pack'] + '\n' + t['latin'] + '\nC/O THE PORCH', 'pop_sb', 4.0 * u, INK, lh=1.2)
    x = 5 * u
    while x < lw - 5 * u:
        b = r.choice([0.4, 0.4, 0.8, 1.2]) * u
        if r.random() < 0.6:
            d.rectangle((x, 45 * u, x + b, 58 * u), fill=INK)
        x += b + r.choice([0.4, 0.8]) * u
    text_box(d, (5 * u, 59 * u, lw - 5 * u, 63 * u), '708 555 0148 0000 1234 5678', 'plex_m', 2.4 * u, INK, align='c', fit=False)
    place(img, L, W * r.uniform(0.38, 0.62), H * r.uniform(0.52, 0.62), rot=r.uniform(-5, 5), shadow=(int(2 * u), int(3 * u), int(2 * u), 0.3))
    return sf.wear(to_f(img), r, dirt=0.25, fade=0.15)

def newsprint(W, H, r, t, paper_c='#d8d5ca'):
    base = sf.paper(H, W, r, paper_c, blotch=0.06)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    d = ImageDraw.Draw(img)
    ink = (34, 33, 30, 255)
    text_box(d, (0.05 * W, 0.09 * H, 0.96 * W, 0.28 * H), t['news'], 'serif', 12 * u, ink, lh=1.0, max_lines=2)
    text_box(d, (0.04 * W, 0.28 * H, 0.70 * W, 0.36 * H), t['news_sub'], 'pop_m', 3.0 * u, ink, lh=1.2, max_lines=2)
    d.line((0.04 * W, 0.38 * H, 0.96 * W, 0.38 * H), fill=ink, width=int(0.3 * u))
    d.line((0.04 * W, 0.385 * H, 0.96 * W, 0.385 * H), fill=ink, width=int(0.12 * u))
    body = (t['body'] + ' ' + t['body2'] + ' ' + t['sign2'] + ' ' + t['keep_body'] + ' ' + t['footer'] + ' ') * 3
    cols = 4
    cw = (0.92 * W) / cols
    for c in range(cols):
        x0 = 0.04 * W + c * cw + 1.2 * u
        x1 = x0 + cw - 2.4 * u
        y0 = 0.41 * H
        if c == 2:
            bw_, bh_ = int(x1 - x0), int(0.26 * H)
            yy, xx = np.mgrid[0:bh_, 0:bw_].astype(np.float32)
            tone = np.clip(1.0 - np.sqrt((xx / bw_ - 0.5) ** 2 + (yy / bh_ - 0.45) ** 2) * 1.9, 0, 1) * 0.85
            img.alpha_composite(halftone_rgba(bw_, bh_, tone, (40, 40, 40, 255), 3.2 * u, 9, rk=0.6), (int(x0), int(y0)))
            y0 += 0.28 * H
            text_box(d, (x0, y0, x1, y0 + 4 * u), t['caption'], 'barlow_b', 2.4 * u, ink, fit=False)
            y0 += 5 * u
        text_box(d, (x0, y0, x1, 0.97 * H), body, 'serif', 2.5 * u, ink, lh=1.22)
        if c:
            d.line((x0 - 1.2 * u, 0.41 * H, x0 - 1.2 * u, 0.97 * H), fill=(120, 118, 112, 255), width=1)
    return sf.wear(to_f(img), r, dirt=0.2, fade=0.2)

def blueprint(W, H, r, t, bg='#17458f', line=(214, 232, 250, 255)):
    base = sf.paper(H, W, r, bg, g=0.02, blotch=0.10, cell=200)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    d = ImageDraw.Draw(img)
    s = 4.0 * u
    for x in np.arange(0, W, s):
        d.line((x, 0, x, H), fill=(60, 100, 170, 255), width=1)
    for y in np.arange(0, H, s):
        d.line((0, y, W, y), fill=(60, 100, 170, 255), width=1)
    for x in np.arange(0, W, s * 5):
        d.line((x, 0, x, H), fill=(110, 150, 210, 255), width=int(0.25 * u))
    for y in np.arange(0, H, s * 5):
        d.line((0, y, W, y), fill=(110, 150, 210, 255), width=int(0.25 * u))
    cx, cy, R = 0.36 * W, 0.50 * H, 0.30 * H
    d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=line, width=int(0.45 * u))
    d.ellipse((cx - R * 0.62, cy - R * 0.62, cx + R * 0.62, cy + R * 0.62), outline=line, width=int(0.3 * u))
    d.line((cx - R * 1.25, cy, cx + R * 1.25, cy), fill=line, width=int(0.25 * u))
    d.line((cx, cy - R * 1.25, cx, cy + R * 1.25), fill=line, width=int(0.25 * u))
    for a in np.linspace(0, 2 * math.pi, 13)[:-1]:
        d.line((cx + math.cos(a) * R * 0.62, cy + math.sin(a) * R * 0.62, cx + math.cos(a) * R, cy + math.sin(a) * R), fill=line, width=int(0.25 * u))
    y = cy + R * 1.18
    d.line((cx - R, y, cx + R, y), fill=line, width=int(0.3 * u))
    for x in (cx - R, cx + R):
        d.line((x, cy, x, y + 1.5 * u), fill=line, width=int(0.2 * u))
        sg = 1 if x < cx else -1
        d.polygon([(x, y), (x + sg * 3 * u, y - 1.1 * u), (x + sg * 3 * u, y + 1.1 * u)], fill=line)
    text_box(d, (cx - 12 * u, y + 1.2 * u, cx + 12 * u, y + 5 * u), 'R ' + str(int(r.integers(40, 400))) + ' mm', 'plex_m', 2.6 * u, line, align='c', fit=False)
    d.rectangle((0.62 * W, 0.66 * H, 0.97 * W, 0.95 * H), outline=line, width=int(0.35 * u))
    d.line((0.62 * W, 0.76 * H, 0.97 * W, 0.76 * H), fill=line, width=int(0.25 * u))
    d.line((0.62 * W, 0.855 * H, 0.97 * W, 0.855 * H), fill=line, width=int(0.25 * u))
    fit_line(d, (0.635 * W, 0.675 * H, 0.955 * W, 0.745 * H), t['pack'], 'barlow_xb', line, align='l')
    text_box(d, (0.635 * W, 0.775 * H, 0.955 * W, 0.84 * H), t['latin'], 'plex_m', 2.6 * u, line, fit=False)
    text_box(d, (0.635 * W, 0.87 * H, 0.955 * W, 0.935 * H), 'SHEET ' + str(int(r.integers(1, 9))) + ' / REV ' + str(int(r.integers(2, 9))), 'plex_m', 2.4 * u, line, fit=False)
    return sf.wear(to_f(img), r, dirt=0.10, fade=0.10, scratch=0.4)

def stickers(W, H, r, t, bg='#1b1d20'):
    base = sf.asphalt(H, W, r, bg)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    cols = ['#f5c21b', '#d9281c', '#1c4fa0', '#f3f2ee', '#2f9e5b', '#ff4f9a', '#f26a1b', '#bfe0ee']
    words = (t['caption'], t['tag'], t['keep'], t['stamp'], t['big'])
    g = 0.30 * H
    n = 0
    for j in range(3):
        for i in range(5):
            cx = (i + 0.5 + 0.5 * (j % 2)) * g * 0.95 + r.uniform(-0.02, 0.02) * H
            cy = (j + 0.5) * g + r.uniform(-0.02, 0.02) * H
            col = cols[(n * 3 + j) % len(cols)]
            n += 1
            L = new_layer(int(g), int(g))
            d = ImageDraw.Draw(L)
            c = g / 2.0
            if (i + j) % 2 == 0:
                d.ellipse((1 * u, 1 * u, g - 1 * u, g - 1 * u), fill=u8c(col) + (255,), outline=(250, 250, 250, 255), width=int(1.0 * u))
                ICONS[t['icon']](d, c, c, g * 0.5, INK)
            else:
                d.rounded_rectangle((1 * u, 4 * u, g - 1 * u, g - 4 * u), 2.5 * u, fill=u8c(col) + (255,), outline=(250, 250, 250, 255), width=int(1.0 * u))
                fit_line(d, (4 * u, 9 * u, g - 4 * u, g - 9 * u), words[(i + j) % 5], 'barlow_xb', INK)
            place(img, L, cx, cy, rot=r.uniform(-14, 14), shadow=(int(1.5 * u), int(2.5 * u), int(2 * u), 0.5))
    return sf.wear(to_f(img), r, dirt=0.12)

def hazard(W, H, r, t, a='#f5c21b'):
    base = sf.painted(H, W, r, a, var=0.08, chips=0.5)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    L = new_layer(W, H)
    d = ImageDraw.Draw(L)
    sw = 12 * u
    b = (20, 20, 20, 255)
    for k in range(-int(H / sw) - 2, int(W / sw) + 2):
        x = k * sw
        d.polygon([(x, 0), (x + sw * 0.5, 0), (x + sw * 0.5 - H, H), (x - H, H)], fill=b)
    d.rectangle((0, 0, W, 0.12 * H), fill=b)
    d.rectangle((0, 0.88 * H, W, H), fill=b)
    img.alpha_composite(L)
    pw, ph = int(W * 0.62), int(H * 0.34)
    P = new_layer(pw, ph)
    pd = ImageDraw.Draw(P)
    pd.rounded_rectangle((0, 0, pw - 1, ph - 1), 2.0 * u, fill=b, outline=u8c(a) + (255,), width=int(1.0 * u))
    fit_line(pd, (5 * u, 4 * u, pw - 5 * u, ph * 0.52), t['caption'], 'anton', u8c(a), align='c')
    fit_line(pd, (5 * u, ph * 0.58, pw - 5 * u, ph - 4 * u), t['head'], 'barlow_xb', u8c(a), align='c')
    place(img, P, W * 0.5, H * 0.5, rot=r.uniform(-4, 4), shadow=(int(2 * u), int(4 * u), int(3 * u), 0.4))
    return sf.wear(to_f(img), r, dirt=0.3, fade=0.12, scratch=0.6)

def split_flap(W, H, r, t, bg='#141416'):
    base = sf.painted(H, W, r, bg, var=0.06, chips=0.0)
    u = H / 100.0
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    d = ImageDraw.Draw(img)
    rows = 6
    cw = 0.066 * W
    ch = 0.125 * H
    gap = 0.010 * W
    x0 = (W - (12 * cw + 11 * gap)) / 2.0
    y0 = (H - (rows * ch + (rows - 1) * 0.02 * H)) / 2.0
    b = t['board']
    words = [b[0], b[1], b[2], b[3], ' ' + b[4], ' ' + b[5]]
    for j, wd in enumerate(words):
        wd = (wd + ' ' * 12)[:12]
        for i, chx in enumerate(wd):
            x = x0 + i * (cw + gap)
            y = y0 + j * (ch + 0.02 * H)
            d.rounded_rectangle((x, y, x + cw, y + ch), 0.8 * u, fill=(30, 31, 34, 255), outline=(8, 8, 9, 255), width=int(0.3 * u))
            if chx != ' ':
                col = (245, 243, 236, 255) if j < 4 else (245, 194, 27, 255)
                fit_line(d, (x + cw * 0.12, y + ch * 0.14, x + cw * 0.88, y + ch * 0.86), chx, 'barlow_xb', col, align='c')
            d.line((x, y + ch / 2.0, x + cw, y + ch / 2.0), fill=(8, 8, 9, 255), width=int(0.35 * u))
    return sf.wear(to_f(img), r, dirt=0.10, fade=0.05)

def topo_map(W, H, r, t, paper_c='#ece5d0'):
    base = sf.paper(H, W, r, paper_c, blotch=0.06)
    u = H / 100.0
    n = fbm(H, W, 260, r, 4)
    k = 16.0
    fr = np.abs((n * k) % 1.0 - 0.5) * 2.0
    ln = np.exp(-(fr * 20.0) ** 2) * np.where(np.floor(n * k) % 4 == 0, 1.0, 0.6)
    out = base * (1.0 - 0.95 * ln[..., None]) + hexc('#9a6a3a')[None, None, :] * 0.95 * ln[..., None]
    img = Image.fromarray(to_u8(out)).convert('RGBA')
    d = ImageDraw.Draw(img)
    s = 0.125 * W
    for x in np.arange(0, W, s):
        d.line((x, 0, x, H), fill=(60, 90, 140, 110), width=1)
    for y in np.arange(0, H, s):
        d.line((0, y, W, y), fill=(60, 90, 140, 110), width=1)
    pts = spline([(0.02 * W, 0.80 * H), (0.22 * W, 0.62 * H), (0.40 * W, 0.70 * H), (0.58 * W, 0.40 * H), (0.80 * W, 0.46 * H), (1.02 * W, 0.18 * H)], 14)
    d.line([tuple(p) for p in pts], fill=(216, 40, 28, 255), width=int(1.1 * u), joint='curve')
    px_, py_ = pts[len(pts) // 2]
    d.ellipse((px_ - 2.4 * u, py_ - 2.4 * u, px_ + 2.4 * u, py_ + 2.4 * u), outline=(216, 40, 28, 255), width=int(0.7 * u))
    text_box(d, (px_ + 4 * u, py_ - 5 * u, px_ + 50 * u, py_ + 1 * u), t['map_label'], 'barlow_xb', 4.4 * u, (30, 30, 30, 255), fit=False)
    d.polygon([(0.90 * W, 0.70 * H), (0.93 * W, 0.86 * H), (0.90 * W, 0.82 * H), (0.87 * W, 0.86 * H)], fill=(30, 30, 30, 255))
    text_box(d, (0.885 * W, 0.62 * H, 0.915 * W, 0.69 * H), 'N', 'serif', 5 * u, (30, 30, 30, 255), align='c', fit=False)
    return sf.wear(to_f(img), r, dirt=0.2, fade=0.25)

def dark_shapes(W, H, r, t, bg='#0c1a18', accent='#ff1f8f'):
    base = sf.painted(H, W, r, bg, var=0.10, chips=0.3)
    img = Image.fromarray(to_u8(base)).convert('RGBA')
    d = ImageDraw.Draw(img)
    white = (240, 240, 236, 255)
    d.rectangle((0.56 * W, -0.05 * H, 0.80 * W, 0.30 * H), fill=u8c(accent) + (255,))
    d.polygon([(0.10 * W, 0.02 * H), (0.46 * W, 0.02 * H), (0.46 * W, 0.16 * H), (0.72 * W, 0.50 * H), (0.46 * W, 0.84 * H), (0.46 * W, 1.02 * H), (0.10 * W, 1.02 * H)], fill=white)
    d.rectangle((0.62 * W, 0.62 * H, 0.70 * W, 1.05 * H), fill=white)
    d.rectangle((0.66 * W, 0.30 * H, 0.74 * W, 0.62 * H), fill=white)
    d.rectangle((0.30 * W, 0.88 * H, 0.44 * W, 0.94 * H), fill=white)
    return sf.wear(to_f(img), r, dirt=0.18)

def red_label(W, H, r, t, wall='#14332f', label='#d81e1e'):
    base = sf.painted(H, W, r, wall)
    u = H / 100.0
    lw, lh = int(W * 0.42), int(H * 1.25)
    L = new_layer(lw, lh, u8c(label) + (255,))
    d = ImageDraw.Draw(L)
    white = (250, 248, 242, 255)
    text_box(d, (5 * u, 6 * u, lw - 5 * u, 22 * u), t['tag'], 'barlow_k', 20 * u, white, align='c', valign='m', lh=1.0)
    text_box(d, (5 * u, 24 * u, lw - 5 * u, 36 * u), t['tagline'], 'barlow_xb', 11 * u, white, align='c', valign='m', lh=1.0)
    d.line((5 * u, 40 * u, lw - 5 * u, 40 * u), fill=white, width=int(0.5 * u))
    text_box(d, (7 * u, 44 * u, lw - 7 * u, 74 * u), t['body'], 'barlow_sb', 4.6 * u, white, lh=1.22)
    text_box(d, (7 * u, 78 * u, lw - 7 * u, 100 * u), t['body2'], 'barlow_sb', 4.6 * u, white, lh=1.22)
    ICONS[t['icon']](d, lw / 2.0, 110 * u, 12 * u, white)
    img = over(base, L, W * r.uniform(0.25, 0.75), H * 0.5, rot=r.uniform(-3, 3), shadow=(int(2 * u), int(4 * u), int(3 * u), 0.35))
    return sf.wear(img, r, dirt=0.18)

def receipt(W, H, r, t):
    base = sf.wood(H, W, r, '#4a3524', '#2e2016')
    u = H / 100.0
    lw, lh = int(W * 0.40), int(H * 1.15)
    L = new_layer(lw, lh, (246, 245, 240, 255))
    d = ImageDraw.Draw(L)
    ink = (40, 40, 44, 255)
    text_box(d, (6 * u, 6 * u, lw - 6 * u, 14 * u), 'NIGHT DESK', 'plex_b', 5.0 * u, ink, align='c', fit=False)
    text_box(d, (6 * u, 15 * u, lw - 6 * u, 20 * u), t['pack'] + ' / ' + t['latin'], 'plex_m', 2.4 * u, ink, align='c', fit=False)
    d.text((6 * u, 23 * u), '- - - - - - - - - - - - - - - - -', font=font('plex_m', 2.4 * u), fill=ink)
    y = 28 * u
    for s in t['receipt']:
        d.text((6 * u, y), s, font=font('plex_m', 2.8 * u), fill=ink)
        d.text((lw - 6 * u, y), '%d.%02d' % (r.integers(2, 40), r.integers(0, 99)), font=font('plex_m', 2.8 * u), fill=ink, anchor='ra')
        y += 5.2 * u
    d.text((6 * u, y + 1 * u), '- - - - - - - - - - - - - - - - -', font=font('plex_m', 2.4 * u), fill=ink)
    d.text((6 * u, y + 5 * u), 'TOTAL', font=font('plex_b', 4.0 * u), fill=ink)
    d.text((lw - 6 * u, y + 5 * u), '%d.%02d' % (r.integers(40, 99), r.integers(0, 99)), font=font('plex_b', 4.0 * u), fill=ink, anchor='ra')
    d.text((6 * u, y + 13 * u), t['footer'][:34], font=font('plex_m', 1.9 * u), fill=ink)
    d.text((6 * u, y + 17 * u), 'THANK YOU  ' + t['stamp'], font=font('plex_b', 2.6 * u), fill=ink)
    x = 6 * u
    while x < lw - 6 * u:
        b = r.choice([0.4, 0.8, 1.2]) * u
        if r.random() < 0.55:
            d.rectangle((x, y + 23 * u, x + b, y + 32 * u), fill=ink)
        x += b + 0.5 * u
    img = over(base, L, W * r.uniform(0.3, 0.7), H * 0.5, rot=r.uniform(-8, 8), shadow=(int(3 * u), int(5 * u), int(5 * u), 0.45))
    return sf.wear(img, r, dirt=0.12, fade=0.05)

def seed_packet(W, H, r, t, bg='#2c5a46'):
    base = sf.painted(H, W, r, bg, var=0.12, chips=0.4)
    u = H / 100.0
    lw, lh = int(W * 0.74), int(H * 1.08)
    L = new_layer(lw, lh, (240, 232, 208, 255))
    d = ImageDraw.Draw(L)
    green = (36, 78, 56, 255)
    ink = (44, 38, 30, 255)
    red = (176, 48, 36, 255)
    d.rectangle((3 * u, 3 * u, lw - 3 * u, lh - 3 * u), outline=green, width=int(0.8 * u))
    d.rectangle((4.6 * u, 4.6 * u, lw - 4.6 * u, lh - 4.6 * u), outline=green, width=int(0.25 * u))
    fit_line(d, (10 * u, 9 * u, lw - 10 * u, 25 * u), t['pack'], 'fat', green, align='c')
    text_box(d, (10 * u, 27 * u, lw - 10 * u, 32 * u), t['latin'], 'serif', 4.2 * u, ink, align='c', fit=False)
    bx0, by0, bx1, by1 = 14 * u, 35 * u, lw - 14 * u, 80 * u
    d.rectangle((bx0, by0, bx1, by1), fill=(228, 220, 194, 255), outline=green, width=int(0.3 * u))
    ICONS[t['icon']](d, (bx0 + bx1) / 2.0, by0 + (by1 - by0) * 0.56, (by1 - by0) * 0.72, green)
    text_box(d, (12 * u, 84 * u, lw - 12 * u, 96 * u), t['head'], 'barlow_xb', 7.5 * u, red, align='c', lh=1.0)
    text_box(d, (14 * u, 98 * u, lw - 14 * u, 110 * u), t['body'], 'serif', 3.2 * u, ink, align='c', lh=1.25)
    d.line((12 * u, lh - 12 * u, lw - 12 * u, lh - 12 * u), fill=green, width=int(0.3 * u))
    text_box(d, (12 * u, lh - 10 * u, lw * 0.55, lh - 5.5 * u), '25 SEEDS  /  SOW IN SPRING', 'plex_b', 2.4 * u, green, fit=False)
    text_box(d, (lw * 0.55, lh - 10 * u, lw - 12 * u, lh - 5.5 * u), t['stamp'], 'plex_b', 2.4 * u, red, align='r', fit=False)
    img = over(base, L, W * 0.5, H * 0.5, rot=r.uniform(-4, 4), shadow=(int(3 * u), int(5 * u), int(5 * u), 0.4))
    return sf.wear(img, r, dirt=0.25, fade=0.25)

def wood_notice(W, H, r, t):
    base = sf.wood(H, W, r)
    u = H / 100.0
    lw, lh = int(W * 0.56), int(H * 0.86)
    L = new_layer(lw, lh, (238, 234, 220, 255))
    d = ImageDraw.Draw(L)
    ink = (30, 28, 26, 255)
    red = (190, 44, 34, 255)
    text_box(d, (6 * u, 6 * u, lw - 6 * u, 20 * u), t['tag'], 'slab', 14 * u, red, align='c', valign='m', lh=1.0)
    text_box(d, (6 * u, 22 * u, lw - 6 * u, 34 * u), t['tagline'], 'barlow_k', 11 * u, ink, align='c', valign='m', lh=1.0)
    d.line((6 * u, 37 * u, lw - 6 * u, 37 * u), fill=ink, width=int(0.6 * u))
    text_box(d, (8 * u, 41 * u, lw - 8 * u, 62 * u), t['body'], 'barlow_sb', 4.6 * u, ink, lh=1.22)
    text_box(d, (8 * u, 65 * u, lw - 8 * u, 80 * u), t['sign2'], 'barlow_m', 4.0 * u, ink, lh=1.22)
    text_box(d, (8 * u, lh - 10 * u, lw - 8 * u, lh - 5 * u), t['caption'], 'barlow_xb', 4.2 * u, red, align='c', fit=False)
    for (x, y) in ((4 * u, 4 * u), (lw - 4 * u, 4 * u), (4 * u, lh - 4 * u), (lw - 4 * u, lh - 4 * u)):
        d.ellipse((x - 1.0 * u, y - 1.0 * u, x + 1.0 * u, y + 1.0 * u), fill=(70, 70, 72, 255))
    img = over(base, L, W * r.uniform(0.35, 0.65), H * 0.5, rot=r.uniform(-5, 5), shadow=(int(3 * u), int(5 * u), int(4 * u), 0.45))
    return sf.wear(img, r, dirt=0.3, fade=0.2)

ARCH = {
    'arrow_sign': arrow_sign,
    'shipping': shipping,
    'newsprint': newsprint,
    'blueprint': blueprint,
    'stickers': stickers,
    'hazard': hazard,
    'split_flap': split_flap,
    'topo_map': topo_map,
    'dark_shapes': dark_shapes,
    'red_label': red_label,
    'receipt': receipt,
    'seed_packet': seed_packet,
    'wood_notice': wood_notice,
}
