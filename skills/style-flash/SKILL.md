---
name: style-flash
description: Build style-flash loops: one stippled subject on a frosted glass card while the background world changes every frame (the moth-on-a-card GIF look). Use when asked for a style-flash or aesthetic-flash GIF or video, for a GIF where the background changes every frame, or to add a subject or background to the style-flash toolkit. Renders in code (Python + ffmpeg) to MP4 and GIF.
---

# Style-flash loops

A style-flash loop holds one subject on a card and swaps the whole world behind it every frame. The subject is stipple ink on a frosted glass card that picks up the colour and shapes behind it. Each frame gets a different world: warning labels and torn posters, the subject's own habitat, screens, charts, field notes. 24 frames at 150 ms each, 3.6 s, looping.

## Run it

    python3 scripts/render.py luna-moth --out videos --previews previews

Names: `luna-moth`, `stag-beetle`, `moon-jelly`, `lily`, `swallowtail`, `swallow`, `manta`, `bat`. Needs Python 3 with numpy, opencv-python, Pillow and scipy, plus ffmpeg on PATH. About three minutes per loop on two cores. Writes `<name>.mp4` (1080x720, the loop repeated four times), `<name>.gif` (720x480, one loop) and `previews/<name>-sheet.jpg` (every frame on one sheet).

## Make a new loop

1. Subject, in `scripts/flashkit/creatures.py` (flat) or `creatures3d.py` (in perspective): a class with `cycles` (motion cycles per loop; it must divide the frame count), an optional `phase0` (where in the cycle frame 0 starts) and `draw(cv, ph)` with `ph` from 0 to 1. Draw tone with `poly`, `ellipse`, `stroke` and `blob`; put anything thinner than about three stipple dots (legs, antennae, tentacles) in the line layer with `line`. Coordinates are card space: x and y run from -1 to 1, origin at the card centre, y down. Keep the subject inside +-0.9.
2. Check shape and motion before styling: `python3 scripts/tools/sil.py <name> 12 previews/_sil.png`, then read the sheet. Fix proportions and poses until the silhouette is recognisable at thumbnail size in every frame, including the folded ones. Only then add tone. The subject is what people look at.
3. Copy, in `scripts/flashkit/themes.py`: one dict of warning-sign text about the subject. Every background reads from it.
4. Background set, in `scripts/flashkit/videos.py`: 24 `(archetype, kwargs)` entries. The first entry is the hero frame and stays first. `sequence()` in `compose.py` orders the rest so that every cut changes value, hue and busyness, including the cut from frame 23 back to frame 0, and keeps the same archetype apart. Colour variants are kwargs, for example `('warn_label', dict(header='#d9281c', wall='#0f3a4a'))`.
5. Preview the sequence at low resolution: `python3 scripts/tools/seq.py <name> previews/_seq.png` (about ten seconds). Read the sheet as a storyboard: every cut should land, the card should read on every background, and no two neighbours should look like the same world.
6. Render and inspect: run the renderer, open the contact sheet, then look at six consecutive frames at full size with `python3 scripts/tools/full.py <name> 0,1,2,3,4,5 previews/_full.png`. Check that the subject reads, the card does not move, and frame 23 flows back into frame 0. Delete the `_*.png` scratch sheets afterwards.

## Subjects in perspective

The original moth GIF is a 3D moth: the wings clap from flat to closed above the body, the camera drifts around it, and the tone changes as the surfaces turn. Flat top-down poses with squashed wings read as forced. For anything that flaps, swims or turns, build it with the rig in `rig.py`; `creatures3d.py` has four worked examples.

- `Cam(alpha, eps, roll, dist, scale)` is a camera with perspective. `alpha` is where you stand around the subject (0 in front, -90 degrees at its right side), `eps` how far above it, `roll` the screen tilt. Let all three drift slowly over the loop so the view changes the way the original does.
- A surface is a function `(S, T) -> 3D points`. `patch()` tessellates it, depth-sorts the quads, shades them by angle (`tone` for the near side, `back` for the far side, `nref` says which side is the top) and draws them into the Canvas. `decal()` and `pline()` draw markings and veins in the surface's own coordinates, so they turn with it. `order_depth()` sorts whole surfaces; give a wing that must always cover another a small positive `bias`.
- Motion that feels natural: an uneven stroke (quick down, slower up), the outer part of a wing or fin lagging the root, the hind wing or far fin lagging the near one, the body bobbing against the stroke, and a first frame with the wings spread (`phase0`).
- Keep the subject large in the card: about two thirds of its width with the wings open.

## Direct the backgrounds

- Span media. A set that is all labels reads as stock. Mix signage and print ephemera with the subject's habitat, screens, charts, maps, fine-art plates and natural textures. Two or three habitat frames per loop is a good share.
- Open on the hero. The first frame is the thumbnail: pick the frame that shows the subject's world best and is not the busiest.
- Compose for the card. It covers the middle 48% by 70% of the frame, so the story has to read in the ring around it. `surfaces.photo` tries 27 crops per frame and keeps the one with detail in the ring and calm under the card.
- Light it like a photographed object: a light gradient, a soft cast shadow, a little print misregistration, grain and vignette, all in `photo`. Flat fills look like clip art.
- Vary scale and density. In every dozen frames have one extreme close-up of type, one dense texture and one quiet colour field.
- Keep sign copy about the subject: short, specific and true.

## Rules that keep it looking right

- The card never moves: centred, 48% of the width and 70% of the height, corner radius 3% of the height, blue halftone growing toward the right edge. It is frosted glass, not a white sticker: the backdrop under it is blurred, magnified a little and offset, the sheet is 66% opaque at the left and thins to 50% at the right, and the ink multiplies onto it. If it reads as a pasted sheet, lower `opacity` or raise the blur sigmas in `Card.backdrop`.
- The stipple is a fixed jittered dot field on the card and dot size follows the tone map, so dots stay put while the subject moves through them. Tone is remapped (0.84 * t^1.3) before stippling: keep tone between 0.1 and 0.95, with 0.3 to 0.6 for large light areas, or the subject turns into a black blob.
- One background per frame, 150 ms each. No cross-fades; hard cuts are the effect.
- A background needs a surface (paper, paint, concrete, metal, plastic, cardboard, asphalt, wood, water) plus wear, or it looks like clip art.
- GIF: 720x480 with a per-frame palette, aim under 8 MB (X accepts up to 15 MB). If it is too big, lower `colors` or switch to `dither=bayer:bayer_scale=4` in `export.write_gif`.
- MP4: H.264, yuv420p, CRF 16, `-movflags +faststart`, the loop repeated four times so it reads as a video.

## Add a background archetype

In `scripts/flashkit/signs_a.py`, `signs_b.py` or `signs_c.py`, write `def my_bg(W, H, r, t, **kw)` that returns a float32 HxWx3 image in 0..1 at working resolution (twice the output). Start from a surface in `surfaces.py`, draw with PIL, finish with `surfaces.wear` when it is print. `backgrounds.make_bg` applies the crop and the photo finish. Register the function in the module's `ARCH` dict. `subject_sprite` and `paste_icon` in `signs_c.py` put the subject itself into a background; a new subject needs an icon in `signs_a.ICONS` and an entry in `SUBJ_OF`.

## Layout

    scripts/render.py              render one loop to MP4, GIF and contact sheet
    scripts/flashkit/core.py       noise, type, layers, splines
    scripts/flashkit/ink.py        stipple dots, halftone, frosted card compositing
    scripts/flashkit/rig.py        camera, depth-sorted surfaces, decals
    scripts/flashkit/surfaces.py   textures, wear, crop chooser, photo finish
    scripts/flashkit/signs_a.py    signage and print archetypes, icons
    scripts/flashkit/signs_b.py    more signage, screens, maps
    scripts/flashkit/signs_c.py    habitat and world archetypes
    scripts/flashkit/creatures.py  Canvas and the flat subjects
    scripts/flashkit/creatures3d.py  subjects in perspective
    scripts/flashkit/themes.py     sign copy per subject
    scripts/flashkit/videos.py     background set per loop
    scripts/flashkit/compose.py    sequencer and frame assembly
    scripts/flashkit/export.py     ffmpeg writers
    scripts/tools/                 silhouette, background, sequence and full-size sheets
    scripts/assets/fonts/          bundled fonts with their licences

## Before delivering

Report for each loop the resolution, frame count, duration and file size from the renderer's own output, whether the contact sheet was inspected, and anything that was not checked.
