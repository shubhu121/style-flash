---
name: style-flash
description: Build style-flash loops: one stippled subject on a translucent halftone card while the background world changes style every frame (the moth-on-a-card GIF look). Use when asked for a style-flash or aesthetic-flash GIF or video, for a GIF where the background changes every frame, or to add a subject or background to the style-flash toolkit. Renders in code (Python + ffmpeg) to MP4 and GIF.
---

# Style-flash loops

A style-flash loop holds one subject on a card and swaps the whole world behind it every frame. The subject is stipple ink on a pale translucent card with a blue halftone gradient; each frame gets a different found-print background (warning labels, torn posters, metal, plastic, newsprint). 24 frames at 150 ms each, 3.6 s, looping.

## Run it

    python3 scripts/render.py luna-moth --out videos --previews previews

Names: `luna-moth`, `stag-beetle`, `moon-jelly`, `lily`. Needs Python 3 with numpy, opencv-python, Pillow and scipy, plus ffmpeg on PATH. About two minutes per loop on two cores. Writes `<name>.mp4` (1080x720, the loop repeated four times), `<name>.gif` (720x480, one loop) and `previews/<name>-sheet.jpg` (every frame on one sheet).

## Make a new loop

1. Subject, in `scripts/flashkit/creatures.py`: a class with `cycles` (motion cycles per loop; it must divide the frame count) and `draw(cv, ph)` with `ph` from 0 to 1. Draw tone with `poly`, `ellipse`, `stroke` and `blob`; put anything thinner than about three stipple dots (legs, antennae, tentacles) in the line layer with `line`. Coordinates are card space: x and y run from -1 to 1, origin at the card centre, y down. Keep the subject inside +-0.9.
2. Check shape and motion before styling: `python3 scripts/tools/sil.py <name> 12 /tmp/sil.png`, then read the sheet. Fix proportions and poses until the silhouette is recognisable at thumbnail size and the motion reads. Only then add tone. The subject is what people look at; the backgrounds are texture.
3. Copy, in `scripts/flashkit/themes.py`: one dict of warning-sign text about the subject. Every background reads from it.
4. Background order, in `scripts/flashkit/videos.py`: 24 `(archetype, kwargs)` entries. Alternate light and dark and change hue between neighbours; the flash only works when each frame is clearly a different world from the one before. Colour variants are kwargs, for example `('warn_label', dict(header='#d9281c', wall='#0f3a4a'))`.
5. Render and inspect: run the renderer, open the contact sheet, then look at six consecutive frames at full size: `ffmpeg -i videos/<name>.mp4 -vf 'select=lt(n\,6),crop=520:505:280:108,tile=3x2' -frames:v 1 /tmp/seq.png`. Check that the subject reads on every background, the card does not move, and frame 23 flows back into frame 0.

## Rules that keep it looking right

- The card never moves: centred, 48% of the width and 70% of the height, corner radius 3% of the height, 88% opaque, blue halftone growing toward the right edge.
- The stipple is a fixed jittered dot field on the card and dot size follows the tone map, so dots stay put while the subject moves through them. Tone is remapped (0.84 * t^1.3) before stippling: keep tone between 0.1 and 0.95, with 0.3 to 0.6 for large light areas, or the subject turns into a black blob.
- One background per frame, 150 ms each. No cross-fades; hard cuts are the effect.
- Backgrounds are built larger than the frame, then rotated a few degrees and zoomed, so type bleeds off the edges like a close-up photo.
- Sign text is about the subject. Keep it short, specific and true.
- A background needs a surface (paper, paint, concrete, metal, plastic, cardboard, asphalt, wood) plus wear, or it looks like clip art.
- GIF: 720x480 with a per-frame palette, aim under 8 MB (X accepts up to 15 MB). If it is too big, lower `colors` or switch to `dither=bayer:bayer_scale=4` in `export.write_gif`.
- MP4: H.264, yuv420p, CRF 16, `-movflags +faststart`, the loop repeated four times so it reads as a video.

## Add a background archetype

In `scripts/flashkit/signs_a.py` or `signs_b.py`, write `def my_bg(W, H, r, t, **kw)` that returns a float32 HxWx3 image in 0..1 at working resolution (twice the output). Start from a surface in `surfaces.py`, draw with PIL, finish with `surfaces.wear`. `backgrounds.make_bg` applies the photo finish. Register the function in the module's `ARCH` dict.

## Layout

    scripts/render.py              render one loop to MP4, GIF and contact sheet
    scripts/flashkit/core.py       noise, type, layers, splines
    scripts/flashkit/ink.py        stipple dots, halftone, card compositing
    scripts/flashkit/surfaces.py   textures, wear, photo finish
    scripts/flashkit/signs_a.py    background archetypes and icons
    scripts/flashkit/signs_b.py    more archetypes
    scripts/flashkit/creatures.py  Canvas and the subjects
    scripts/flashkit/themes.py     sign copy per subject
    scripts/flashkit/videos.py     background order per loop
    scripts/flashkit/compose.py    frame assembly
    scripts/flashkit/export.py     ffmpeg writers
    scripts/tools/                 silhouette, background and frame sheets
    scripts/assets/fonts/          bundled fonts with their licences

## Before delivering

Report for each loop the resolution, frame count, duration and file size from the renderer's own output, whether the contact sheet was inspected, and anything that was not checked.
