import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from PIL import Image, ImageDraw
from flashkit.core import to_u8, font, seed_of
from flashkit.backgrounds import make_bg
from flashkit.themes import THEMES

W, H = 1080, 720
theme = sys.argv[1]
names = sys.argv[2].split(',')
out = sys.argv[3]
cols = int(sys.argv[4]) if len(sys.argv) > 4 else 4
tw, th = 450, 300
rows = (len(names) + cols - 1) // cols
sheet = Image.new('RGB', (tw * cols, th * rows), (20, 20, 20))
for i, n in enumerate(names):
    t0 = time.time()
    parts = n.split('|')
    spec = [parts[0], {k: v for k, v in (p.split('=', 1) for p in parts[1:])}]
    img = make_bg(spec, W, H, seed_of(theme, n, i), THEMES[theme])
    im = Image.fromarray(to_u8(img)).resize((tw, th), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 230, 16), fill=(0, 0, 0))
    d.text((3, 1), n[:26] + ' %.1fs' % (time.time() - t0), font=font('plex_m', 11), fill=(255, 255, 0))
    sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
sheet.save(out)
print('ok', out)
