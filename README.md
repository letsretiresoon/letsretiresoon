# letsretiresoon: content engine

Cartoon skits made from a real voice recording, plus a log of every post and how it performed.

## What's here

| Path | What it is |
|---|---|
| `cartoon/toon.py` | Draws the 2D cartoon: the character, the car in the rain, lip sync, an expression for every line, dramatic zooms, real camera shake. |
| `cartoon/prep.py` | Turns a recording into what `toon.py` needs: audio, word timing, camera-shake track. |
| `episodes/EPxx-name/` | One folder per episode: the finished video plus its words and shake data. |
| `content-log.md` | Every post: ID, where it went, stats, what worked. This is the data the future "sounds like me" agent learns from. |

## The style (what made EP01 work)

- **His face and your real voice carry it.** No gags or props. Comedy comes from the cartoon face reacting to a real person's voice.
- **Dramatic camera:** snap zooms on punchlines, slow push-ins on the sad or serious lines, snapping back out wide on the reset line ("That's all.").
- **Visible camera shake** from the phone's real movement, made bigger, with a jolt on every snap zoom.
- **One expression per line:** pleading, sad, stressed, panic, annoyed, crushed (trembling lip), begging, greedy grin, matter-of-fact, blissful.
- **Car in the rain** that reads at a glance: rainy windows, seatbelt, grab handle, visor, dome light.
- Dead space cut, a small breath left between lines. No sound effects (added by hand later). Vertical 1080×1920.

## Making the next episode

1. Record the voice the same way as EP01 (selfie, in the car or wherever).
2. Give Claude the recording and say "new cartoon episode". Claude will:
   - run `cartoon/prep.py` on it,
   - set the cuts (`KEEP`), the expression for each line (`TL`) and the zooms (`ZK`) at the top of `cartoon/toon.py` for the new script,
   - preview stills, render, and check the cuts by re-transcribing,
   - add the episode folder and a line in `content-log.md`.

To run it by hand: `python cartoon/toon.py <episode_dir> <out.mp4> <recording.mp4>`. Add a fourth argument like `1.5,7.0,13.8` to render only stills at those seconds.

Needs ffmpeg, Python with `pycairo numpy opencv-python-headless faster-whisper`, and the Inter font.

## Rules for anything that posts automatically

- Skits are skits. Captions, descriptions and any posted text make **no income claims** and no "you'll make $X" promises (FTC rules on business-opportunity content).
- Affiliate links always carry a clear disclosure.
- Post at a pace the platforms reward (roughly 1–3 reels a day per platform, a few static posts, long-form weekly), not several an hour.
- Re-circulate winners from `content-log.md`, with a fresh caption and hook each time.
