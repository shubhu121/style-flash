import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from PIL import Image
from flashkit.creatures import Canvas, SUBJECTS

name = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
size = 300
sub = SUBJECTS[name]()
cols = 6
rows = (n + cols - 1) // cols
sheet = Image.new('L', (size * cols, size * rows), 255)
t0 = time.time()
for i in range(n):
    cv = Canvas(size, size, 2)
    sub.draw(cv, i / float(n))
    T, L = cv.finish()
    a = np.clip(T + L, 0, 1)
    sheet.paste(Image.fromarray((255 * (1 - a)).astype(np.uint8)), ((i % cols) * size, (i // cols) * size))
sheet.save(sys.argv[3])
print('ok', sys.argv[3], round(time.time() - t0, 1), 's')
