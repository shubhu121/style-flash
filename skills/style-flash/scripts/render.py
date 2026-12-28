#!/usr/bin/env python3
import argparse
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from flashkit.compose import render_frames
from flashkit.export import write_mp4, write_gif, probe

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--out', default='videos')
    ap.add_argument('--previews', default='previews')
    ap.add_argument('--width', type=int, default=1080)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--loops', type=int, default=4)
    ap.add_argument('--gif-width', type=int, default=720)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.previews, exist_ok=True)
    t0 = time.time()
    frames = render_frames(a.name, a.width, a.height, 2, a.frames)
    mp4 = os.path.join(a.out, a.name + '.mp4')
    gif = os.path.join(a.out, a.name + '.gif')
    write_mp4(frames, mp4, loops=a.loops)
    write_gif(frames, gif, size=(a.gif_width, a.gif_width * a.height // a.width))
    tw, th = 360, 360 * a.height // a.width
    sheet = Image.new('RGB', (tw * 6, th * 4))
    for i, f in enumerate(frames):
        sheet.paste(Image.fromarray(f).resize((tw, th), Image.LANCZOS), ((i % 6) * tw, (i // 6) * th))
    sheet.save(os.path.join(a.previews, a.name + '-sheet.jpg'), quality=90)
    for p in (mp4, gif):
        info = probe(p)
        s = info['streams'][0]
        print('%-28s %sx%s  frames=%s  fps=%s  dur=%.2fs  size=%.2f MB' % (os.path.basename(p), s['width'], s['height'], s['nb_read_frames'], s['avg_frame_rate'], float(info['format']['duration']), int(info['format']['size']) / 1e6))
    print('rendered %d frames in %.1fs' % (len(frames), time.time() - t0))

if __name__ == '__main__':
    main()
