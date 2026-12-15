"""Prepare a recording for the cartoon renderer.

    python cartoon/prep.py <recording.mp4> <episode_dir>

Writes into <episode_dir>:
  audio.f32   16 kHz mono float samples (lip sync)
  words.json  word timestamps from faster-whisper (cuts + timing)
  shake.json  the phone's real movement, tracked from the background (camera shake)
and prints the speech spans found by the voice detector, to fill KEEP in toon.py.

Needs: ffmpeg, numpy, opencv-python-headless, faster-whisper.
Whisper gets raw samples, not a path (newer PyAV breaks faster-whisper's file opener).
"""
import json, subprocess, sys, os
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

# audio
pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                     capture_output=True, check=True).stdout
open(f"{out}/audio.f32", "wb").write(pcm)
a = np.frombuffer(pcm, dtype=np.float32)

# words
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps, VadOptions
m = WhisperModel("small.en", device="cpu", compute_type="int8")
segs, _ = m.transcribe(a, word_timestamps=True, initial_prompt="Um, uh, like, you know, so, I mean.")
words = [dict(w=x.word.strip(), s=round(x.start, 2), e=round(x.end, 2)) for s in segs for x in s.words]
json.dump(words, open(f"{out}/words.json", "w"))
print("TRANSCRIPT:", " ".join(w["w"] for w in words))

# speech spans (pad them a little when filling KEEP; check the first word isn't clipped)
print("SPEECH SPANS:")
for s in get_speech_timestamps(a, VadOptions(min_silence_duration_ms=250, speech_pad_ms=60)):
    print(f"  ({s['start'] / 16000:.2f}, {s['end'] / 16000:.2f})")

# camera shake: phase correlation on the top of the frame (background, no face)
import cv2
W, H = 180, 320
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                      "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
prev, dx, dy = None, [], []
while True:
    b = p.stdout.read(W * H)
    if len(b) < W * H: break
    f = np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float32)
    if prev is None: dx.append(0); dy.append(0)
    else:
        (x, y), _ = cv2.phaseCorrelate(prev[:130], f[:130]); dx.append(x / W); dy.append(y / H)
    prev = f
json.dump(dict(x=np.cumsum(dx).tolist(), y=np.cumsum(dy).tolist()), open(f"{out}/shake.json", "w"))
print("done:", out)
