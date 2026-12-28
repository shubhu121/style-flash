import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from PIL import Image
from flashkit.compose import render_frames

name = sys.argv[1]
out = sys.argv[2]
W, H = 360, 240
t0 = time.time()
fr = render_frames(name, W, H, 2, 24)
sheet = Image.new('RGB', (W * 6, H * 4))
for i, f in enumerate(fr):
    sheet.paste(Image.fromarray(f), ((i % 6) * W, (i // 6) * H))
sheet.save(out)
print('ok', out, round(time.time() - t0, 1), 's')
