# style-flash

One stippled subject on a translucent card. The world behind it changes every frame.

Four loops in the style of the moth-on-a-card GIF: 24 frames, 150 ms each, 3.6 s, looping. Everything is rendered in code (Python + ffmpeg). No generative model, no stock images, no photos.

Inspired by [@unsoleinfinito's moth GIF](https://x.com/unsoleinfinito/status/2137482065989795843).

## The loops

| Luna moth | Stag beetle |
|---|---|
| ![Luna moth](videos/luna-moth.gif) | ![Stag beetle](videos/stag-beetle.gif) |
| **Moon jelly** | **Lily** |
| ![Moon jelly](videos/moon-jelly.gif) | ![Lily](videos/lily.gif) |

Each loop is the subject in motion while the backgrounds flash: the moth beats its wings twice, the beetle walks, the jellyfish pulses, the lily opens and closes. The sign text in every background is about the subject: moth traps, pinch hazard, sting hazard, lilies toxic to cats.

## What is in a frame

- **Card**: fixed and centred, 48% of the width by 70% of the height, 88% opaque, with a blue halftone gradient on the right. It never moves.
- **Subject**: stipple ink. A fixed jittered dot field sits on the card and dot size follows a tone map of the subject, so the dots stay put while the subject moves through them. Thin parts such as legs, antennae and tentacles are drawn as ink lines.
- **Background**: one found-print image per frame, built larger than the frame, then rotated a few degrees and zoomed so type bleeds off the edges. There are 25 kinds: warning labels, torn posters, metal stencils, plastic, newsprint, blueprints, maps, receipts and more. Each has a surface texture and wear.

## Files

| File | What |
|---|---|
| `videos/<name>.mp4` | 1080x720, H.264, the loop repeated four times (14.4 s) |
| `videos/<name>.gif` | 720x480, one loop (3.6 s), 150 ms per frame |
| `previews/<name>-sheet.jpg` | all 24 frames on one sheet |

## Make your own

The generator is an agent skill in `skills/style-flash/`. Copy that folder into your agent's skills directory (in MCode: `.skills/style-flash/`), then ask for a style-flash loop. `SKILL.md` holds the workflow and the rules that keep it looking right.

Or run it directly:

    python3 render.py luna-moth --out videos --previews previews

Names: `luna-moth`, `stag-beetle`, `moon-jelly`, `lily`. Needs Python 3 with numpy, opencv-python, Pillow and scipy, plus ffmpeg on PATH. About two minutes per loop on two cores.

## Layout

    render.py                       runs the skill's renderer
    skills/style-flash/SKILL.md     the agent skill
    skills/style-flash/scripts/     renderer, flashkit package, tools, fonts
    videos/                         the four loops
    previews/                       contact sheets

## Checked

| Loop | MP4 | GIF |
|---|---|---|
| luna-moth | 1080x720, 96 frames, 14.40 s, 16.6 MB | 720x480, 24 frames, 3.60 s, 4.3 MB |
| stag-beetle | 1080x720, 96 frames, 14.40 s, 16.0 MB | 720x480, 24 frames, 3.60 s, 4.4 MB |
| moon-jelly | 1080x720, 96 frames, 14.40 s, 16.7 MB | 720x480, 24 frames, 3.60 s, 4.0 MB |
| lily | 1080x720, 96 frames, 14.40 s, 15.7 MB | 720x480, 24 frames, 3.60 s, 4.6 MB |

Numbers are from ffprobe after the final render. Every GIF has 24 frames at 150 ms and loops forever. All four contact sheets were inspected. Not checked: playback on X, and on phones.

## Credits

- Idea: the moth GIF by [@unsoleinfinito](https://x.com/unsoleinfinito/status/2137482065989795843). The subjects, copy and code here are new.
- Fonts in `skills/style-flash/scripts/assets/fonts/` come from Google Fonts: Anton, Abril Fatface, Alfa Slab One, Archivo Black, Barlow Condensed, Bebas Neue, Black Ops One, Bungee, Courier Prime, DM Serif Display, IBM Plex Mono and Poppins under the SIL Open Font License, and Permanent Marker under the Apache License 2.0. Licence texts sit next to the font files.

## Licence

MIT for the code. See `LICENSE`.
