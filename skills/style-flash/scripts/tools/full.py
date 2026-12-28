import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from PIL import Image
from flashkit.compose import render_frames

name = sys.argv[1]
idx = [int(v) for v in sys.argv[2].split(',')]
W, H = 1080, 720
tw, th = 960, 640
cols = 2
rows = (len(idx) + cols - 1) // cols
sheet = Image.new('RGB', (tw * cols, th * rows))
t0 = time.time()
fr = render_frames(name, W, H, 2, 24, idx)
for i, f in enumerate(fr):
    sheet.paste(Image.fromarray(f).resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
sheet.save(sys.argv[3])
print('ok', sys.argv[3], round(time.time() - t0, 1), 's')
