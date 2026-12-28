import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from PIL import Image
from flashkit.compose import render_frames

name = sys.argv[1]
idx = [int(v) for v in sys.argv[2].split(',')]
W, H = 540, 360
t0 = time.time()
fr = render_frames(name, W, H, 2, 24, idx)
print('time', round(time.time() - t0, 1))
cols = 3 if len(fr) > 4 else 2
rows = (len(fr) + cols - 1) // cols
sheet = Image.new('RGB', (W * cols, H * rows))
for i, f in enumerate(fr):
    sheet.paste(Image.fromarray(f), ((i % cols) * W, (i // cols) * H))
sheet.save(sys.argv[3])
print('ok', sys.argv[3])
