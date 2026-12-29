# Reproducible Rendering Instructions — AirSeva Motion Graphics Suite

> **Current Public Showcase (`v3.12.0-demo`):** The live narrated `4m 36s` product demo (`AirSeva_LinkedIn_Premium_Final.mp4`, `1920×1080`, `30 fps`, H.264 + AAC, `−15.00 LUFS`) is published on GitHub Releases (`v3.12.0-demo`) and streamed via the GitHub Pages player at <https://nagulsyed123.github.io/AirSeva/>.
>
> The commands below reproduce the **hero banner/intro assets** (`docs/assets/airseva_hero_*`, `airseva_cinematic_intro.mp4`) and the **legacy `~75 s` prototype script** (`generate_narration.py` + `render_product_demo.py`) retained for historical reproducibility.

All animation assets in AirSeva are generated **programmatically** from real project artifacts (no black-box templates, zero external network fetches, zero third-party music licenses).

## Prerequisites (macOS arm64 / x86_64)
- Python 3.9+ with `pillow`, `numpy`, `scipy` (installed in your `.venv`)
- Apple Swift compiler (`swiftc`) — included with Xcode Command Line Tools (`AVFoundation` H.264/AAC encoding, no `ffmpeg` required)
- Built-in macOS speech synthesis (`/usr/bin/say` + `/usr/bin/afconvert`) with Indian-English voice (`Aman` or `Rishi`, `en_IN`)

## 1. Compile the Native H.264 / AAC MP4 Encoder
```bash
swiftc -O docs/animation_src/encode_mp4.swift -o /tmp/encode_mp4
```

## 2. Render the 15-Second Seamless GitHub Animated Banner, Intro MP4 & Static Fallback
```bash
python docs/animation_src/render_hero_banner.py \
  --fps-mp4 30 \
  --fps-gif 10 \
  --gif-width 800 \
  --encoder /tmp/encode_mp4
```
Outputs inside `docs/assets/`:
- `airseva_hero_animated.gif` (`800×360`, `150` frames, `10 fps`, `~3.1 MB`)
- `airseva_hero_static.png` (`1600×720` static fallback)
- `airseva_cinematic_intro.mp4` (`1600×720`, `30 fps`, H.264)

## 3. Synthesize Narration, Original Ambient Underscore & SRT Subtitles
```bash
python docs/animation_src/generate_narration.py \
  --voice Aman \
  --rate 194 \
  --out-dir ../AirSeva_Media_Exports
```
Outputs in `../AirSeva_Media_Exports/` (kept outside the lightweight Git repository):
- `airseva_narration_mix.wav` (`48 kHz` stereo PCM)
- `airseva_narration.srt` (synchronized subtitles)
- `narration_timeline.json` (exact scene timestamps)

## 4. Render the Extended 1920×1080 @ 30 fps Narrated Product Demo Video
```bash
python docs/animation_src/render_product_demo.py \
  --export-dir ../AirSeva_Media_Exports \
  --encoder /tmp/encode_mp4
```
Output: `../AirSeva_Media_Exports/airseva_product_demo.mp4` (`~75 s`, `1920×1080`, `30 fps`, H.264 + AAC).

## Data Source File
`docs/animation_src/animation_data.json` stores the verified `27` hub coordinates, exact frozen metrics (`V3.8.1_2300_Clean`, `V3.9_RT_Snapshot_Hybrid`), and `32` genuine paired Delhi daily observations (`2026-10-08 → 2026-11-08`). Do **not** replace these with synthetic numbers.
