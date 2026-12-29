# style-flash

One stippled subject on a frosted glass card. The world behind it changes every frame.

Eight loops in the style of the moth-on-a-card GIF: 24 frames, 150 ms each, 3.6 s, looping. Everything is rendered in code (Python + ffmpeg). No generative model, no stock images, no photos.

Inspired by [@unsoleinfinito's moth GIF](https://x.com/unsoleinfinito/status/2137482065989795843).

## The loops

Drawn flat:

| Luna moth | Stag beetle |
|---|---|
| ![Luna moth](videos/luna-moth.gif) | ![Stag beetle](videos/stag-beetle.gif) |
| **Moon jelly** | **Lily** |
| ![Moon jelly](videos/moon-jelly.gif) | ![Lily](videos/lily.gif) |

In perspective, like the original:

| Swallowtail | Swallow |
|---|---|
| ![Swallowtail](videos/swallowtail.gif) | ![Swallow](videos/swallow.gif) |
| **Manta ray** | **Bat** |
| ![Manta ray](videos/manta.gif) | ![Bat](videos/bat.gif) |

The first four are the subject in motion while the backgrounds flash: the moth beats its wings twice, the beetle walks, the jellyfish pulses, the lily opens and closes. The last four are built in 3D the way the original moth is: a camera with perspective drifts around the subject, wings and fins are depth-sorted surfaces that foreshorten as they turn, and their tone changes with the angle. The sign text in every background is about the subject: moth traps, pinch hazard, sting hazard, lilies toxic to cats, protected butterflies, do not feed swallows, do not touch mantas, never handle a bat.

## What is in a frame

- **Card**: a frosted glass sheet, fixed and centred, 48% of the width by 70% of the height. What is behind it is blurred, magnified a little and shifted, so the sheet takes on each scene's colour and shapes. It is 66% opaque at the left and thins to 50% toward the blue halftone on the right. It never moves.
- **Subject**: stipple ink. A fixed jittered dot field sits on the card and dot size follows a tone map of the subject, so the dots stay put while the subject moves through them. Thin parts such as legs, antennae and tentacles are drawn as ink lines. The ink is multiplied onto the sheet, so it sits in the glass instead of on top of it.
- **Background**: one world per frame. There are 39 kinds: warning labels, torn posters, metal stencils, plastic, newsprint, blueprints, maps and receipts, plus the subject's own habitat (night sky and porch light, log rings and a trail camera, sonar and open water, a meadow, a greenhouse, a cave), field notes and museum drawers. Each is built larger than the frame, cropped so its detail sits in the ring around the card, and lit like a photographed object. The 24 are sequenced so every cut changes value and hue.

## Files

| File | What |
|---|---|
| `videos/<name>.mp4` | 1080x720, H.264, the loop repeated four times (14.4 s) |
| `videos/<name>.gif` | 720x480, one loop (3.6 s), 150 ms per frame |
| `previews/<name>-sheet.jpg` | all 24 frames on one sheet |

## Make your own

The generator is an agent skill in `skills/style-flash/`. Copy that folder into your agent's skills directory (in MCode: `.skills/style-flash/`), then ask for a style-flash loop. `SKILL.md` holds the workflow, the rules that keep it looking right, and how to build a subject in perspective.

Or run it directly:

    python3 render.py luna-moth --out videos --previews previews

Names: `luna-moth`, `stag-beetle`, `moon-jelly`, `lily`, `swallowtail`, `swallow`, `manta`, `bat`. Needs Python 3 with numpy, opencv-python, Pillow and scipy, plus ffmpeg on PATH. About three minutes per loop on two cores.

## Layout

    render.py                         runs the skill's renderer
    skills/style-flash/SKILL.md       the agent skill
    skills/style-flash/scripts/       renderer, flashkit package, tools, fonts
    videos/                           the eight loops
    previews/                         contact sheets

## Checked

| Loop | MP4 (1080x720, 96 frames, 14.40 s) | GIF (720x480, 24 frames, 3.60 s) |
|---|---|---|
| luna-moth | 17.4 MB | 3.5 MB |
| stag-beetle | 17.0 MB | 3.5 MB |
| moon-jelly | 17.6 MB | 2.8 MB |
| lily | 16.2 MB | 4.1 MB |
| swallowtail | 16.7 MB | 3.7 MB |
| swallow | 15.5 MB | 2.8 MB |
| manta | 16.1 MB | 2.6 MB |
| bat | 16.1 MB | 3.4 MB |

Numbers are from ffprobe after the final render. Every GIF has 24 frames at 150 ms and loops forever. The four new contact sheets were inspected at full resolution; the first four are unchanged from the previous pass. Not checked: playback on X, and on phones.

## Credits

- Idea: the moth GIF by [@unsoleinfinito](https://x.com/unsoleinfinito/status/2137482065989795843). The subjects, copy and code here are new.
- Fonts in `skills/style-flash/scripts/assets/fonts/` come from Google Fonts: Anton, Abril Fatface, Alfa Slab One, Archivo Black, Barlow Condensed, Bebas Neue, Black Ops One, Bungee, Courier Prime, DM Serif Display, IBM Plex Mono and Poppins under the SIL Open Font License, and Permanent Marker under the Apache License 2.0. Licence texts sit next to the font files.

## Licence

MIT for the code. See `LICENSE`.
