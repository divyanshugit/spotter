# SPEC.md — Workout Montage Harness (full spec, read only the section you need)

## Mission
Turn long workout recordings (~30 min each, no background music) into a **60-second, beat-synced montage set to music**, fully locally on macOS, using only free tools.
The harness does the heavy analysis in code. The agent (Claude Code) acts as the **editor**: it reviews candidates, makes taste calls, and applies revisions requested in plain English.

## Inputs and outputs
**Inputs**
- `input/videos/` holds one or more workout videos (.mp4/.mov, any resolution, ideally 60fps)
- `input/music/` holds one music track (.mp3/.wav) the user has rights to
- Optional `input/notes.md` holds user hints, e.g. "PR deadlift ~18:40 in video2.mov, must include"

**Outputs** (in `output/<run-id>/`)
- `montage-<date>.mp4` (e.g. `montage-2026-11-15.mp4`), the final edit
- `edl.json`, the edit decision list (the single source of truth for the cut)
- `contact_sheet.jpg`, thumbnails of every clip used, numbered in order
- `report.md`, a clip list with source + timestamps, scores and why each clip was chosen

## Stack (all free, all local)
| Purpose | Tool |
|---|---|
| Decode/encode/filters | ffmpeg (Homebrew build, includes libvidstab) |
| Language | Python 3.11+ in `.venv` |
| Body tracking / rep detection | MediaPipe Pose (Tasks API, `pose_landmarker_full.task`) |
| Frame analysis | OpenCV |
| Scene/camera changes | PySceneDetect |
| Beat/energy analysis | librosa |
| Smooth slow-mo (optional) | rife-ncnn-vulkan; fall back to ffmpeg `minterpolate` |

Setup:
```
brew install ffmpeg python
python3 -m venv .venv && source .venv/bin/activate
pip install mediapipe opencv-python scenedetect librosa numpy
```
Prior art for reference (read it, don't depend on it): `ZiadAbdelkarim/beat-synced-edit`, `scherroman/mugen`.

## Repository layout
```
spotter/
  cli.py          # entry point; every subcommand (see CLI)
  analyze.py      # 10 fps pose + quality pass, cached by file hash
  probe.py        # ffprobe metadata, orientation, fps
  activity.py     # pose → activity, reps (coarse), visibility, bbox
  quality.py      # sharpness, stability, exposure scores
  recognize.py    # automatic exercise recognition per set (+ facing)
  labels.py       # manual labels / skip vetoes + auto labels → candidates per real rep
  motion.py       # frame-accurate rep segmentation (start / drive / top, grind)
  candidates.py   # scoring (effort, framing, rescue zoom), balanced pool
  music.py        # BPM, beats, downbeats, energy, drop, window choice
  planner.py      # arc pattern, selection, speed + fx policy → edl.json
  edl.py, fx.py   # timing math, ramps, freeze/rewind/punch, invariants
  revise.py       # swap / set / autofix
  grade.py        # correct → match → look → finish
  typo.py, text.py# titles composited behind the athlete
  render.py       # edl.json → per-clip ffmpeg graph → montage-<date>.mp4
  inspect.py      # check, timeline, strip, scan, sets, cuts, exercise sheet
  review.py       # contact sheets, report.md
  config.py       # defaults (see Config)
.cache/           # per-video analysis + motion, keyed by file hash
input/  output/  tests/
```

## Pipeline

### 1. Probe
- Use ffprobe to read duration, fps, resolution and rotation metadata. Normalize rotation before analysis.

### 2. Analyze video (cached)
Sample at **10 fps** on a downscaled copy (e.g. 640px wide) for speed. For each sample, record:
- **Pose:** 33 landmarks plus visibility
- **Activity score:** smoothed velocity of wrists, hips and shoulders. Rest, walking around and adjusting the camera score low; a lifting set scores high and is periodic.
- **Reps:** peaks in vertical hip/wrist position over time; also mark the **peak frame** of each rep
- **Full-body visibility:** share of key landmarks (shoulders, hips, knees, ankles, wrists) with visibility > 0.5
- **Sharpness:** variance of the Laplacian
- **Stability:** global motion from optical flow (to flag handheld shake)
- **Exposure:** mean luma; penalize very dark or blown-out frames
- Also run PySceneDetect for hard cuts and camera moves.
- Save everything to `.cache/<hash>/analysis.json` and never recompute an unchanged file.

### 3. Propose candidates
- A **set** is a continuous run of high activity with ≥2 detected reps. Candidate clips are windows inside sets, centered on rep peaks.
- Score each candidate (weights in config):
  `score = 0.35*activity + 0.20*rep_clarity + 0.20*visibility + 0.15*sharpness + 0.10*stability`
- Hard rejects: person not in frame, blur below threshold, a scene cut inside the window, the first or last 3 s of a file.
- Rough **exercise signature**: a k-means cluster on normalized pose features, used only to enforce variety.
- Keep the top ~60 candidates.

### 4. Analyze music
- BPM, beat times and downbeats (librosa `beat_track` + onset strength)
- RMS energy curve, with **intro**, **build**, **drop/peak** and **outro** sections
- Pick the best 60 s window of the track (the one containing the drop) unless the user asks for the start. Snap the window start to a downbeat.

### 5. Plan the edit (`planner.py`)
Fill the 60 s beat grid. Workout montage rules:
- **Arc:** the intro (first ~8 s) uses longer clips (4 beats), warm-ups or setup shots → the build uses 2-beat clips with rising intensity → the **peak** (at the drop) uses 1–2-beat clips and the hardest sets → the outro uses a single hero shot, a slow-mo rep, then a fade
- **Hero moments:** 1–2 slow-mo clips (50% speed, 4 beats) on the heaviest reps, placed on the drop
- **Cuts land on beats;** the rep peak lands on a beat where possible
- **Variety:** never two consecutive clips with the same exercise signature; clips from the same source are ≥10 s apart
- **Must-includes** from `notes.md` always win
- Aim for 20–30 clips in total
- Write `edl.json` (schema below) and generate `contact_sheet.jpg` and `report.md`.

### 6. Agent review (Claude Code's job)
- Open `contact_sheet.jpg`, and individual frames when unsure. **Don't** try to watch whole videos; reason from frames and scores.
- Check: is the person clearly visible, is the form or effort visible, is there variety, does the intensity build toward the drop, is the ending strong.
- Swap weak clips with better candidates from `.cache/.../candidates.json` by editing `edl.json`, then render.

### 7. Render (`render.py`)
Per clip: trim → (stabilize if `stability` is low: two-pass `vidstabdetect`/`vidstabtransform`) → crop/scale → grade → speed → concat → music → fade.
- **Vertical (default):** 1080×1920, 30 fps. Crop centered on the **pose bounding box** (smoothed), not the frame center.
- **Horizontal:** 1920×1080.
- **Grade:** `eq=contrast=1.08:saturation=1.12`, an optional `.cube` LUT via `lut3d`, and light `hqdn3d` for dim gyms
- **Slow-mo:** `setpts=2*PTS` from 60 fps sources; RIFE if available; never slow-mo 30 fps footage without interpolation
- **Audio:** mute the original audio, use only the music, run `loudnorm=I=-14:TP=-1.5:LRA=11`, and fade out 1.5 s at the end
- **Encode:** previews with `h264_videotoolbox -b:v 8M`; final with `libx264 -crf 18 -preset veryfast -pix_fmt yuv420p -movflags +faststart`
- Build one filtergraph or render per-clip intermediates (lossless/intra) and then concat. Never stack lossy re-encodes.

## edl.json schema
```json
{
  "version": 1,
  "format": "vertical",
  "fps": 30,
  "music": { "file": "input/music/track.mp3", "start": 42.18, "duration": 60.0, "bpm": 128 },
  "grade": { "contrast": 1.08, "saturation": 1.12, "lut": null },
  "clips": [
    {
      "id": 1,
      "source": "input/videos/video2.mov",
      "in": 1118.40,
      "out": 1120.27,
      "timeline_start": 0.0,
      "beats": 4,
      "speed": 1.0,
      "crop_center": [0.52, 0.48],
      "stabilize": false,
      "exercise": "cluster_3",
      "score": 0.81,
      "why": "deadlift PR, full body visible, rep peak on beat"
    }
  ]
}
```
Invariants: clips are contiguous on the timeline, total = `music.duration`, and `out - in == beats * (60/bpm) * speed`.

## CLI
```
python -m spotter exercises                         # auto-recognise sets → output/<run>/exercises.jpg
python -m spotter label SRC@M:SS-M:SS NAME|skip     # manual label / veto (persists in output/labels.json)
python -m spotter plan --length 20 [--format horizontal] [--from-start]
python -m spotter run                               # plan + preview render
python -m spotter render [--final] [--clip N] [--cut-offset -1]
python -m spotter summary | candidates | check | timeline | strip N | sheet | cuts | scan SRC | sets
python -m spotter swap N [--more-energy | --with cID]
python -m spotter set N --beats|--speed|--ramp|--move|--zoom|--fx|--text|--text-style|--text-ink
python -m spotter look clean|film|moody|golden
```

## Revision loop (plain English → edl.json)
The user will ask things like:
- "Swap clip 7 for something with more energy" → replace it with the best unused candidate with a higher activity score and the same beat count
- "More squats, fewer curls" → reweight by exercise signature and re-plan the affected section
- "End on the deadlift PR" → move or insert it as the final hero clip
- "Faster cuts in the middle" → change beat counts in the build section
- "Start the song from the beginning" → set `music.start = 0`, then re-plan

Always edit `edl.json` and re-render; never re-run analysis for a revision. After each render, give the user the updated clip list (number, source, timestamps, one-line reason).

## Config defaults (`config.py`)
`length=60`, `format="vertical"`, `fps=30`, `sample_fps=10`, `min_visibility=0.6`, `min_sharpness=<auto: 30th percentile>`, `slowmo_count=2`, `same_source_gap_s=10`, score weights as above.

## Quality bar (acceptance)
- Every cut lands within ±1 frame of a beat
- No clip shows rest, camera adjustment, or the person out of frame
- No two consecutive clips show the same exercise
- The intensity visibly builds, and the hardest sets land on the drop
- Vertical crops keep the full body in frame
- Audio peaks ≤ −1.5 dBTP, integrated loudness ≈ −14 LUFS
- 30 min of input analyzes in under ~10 min on an Apple Silicon Mac (cached thereafter)

## Conventions
- Pure functions for analysis and scoring; all side effects in `cli.py` and `render.py`
- Every stage reads and writes JSON so it can be inspected and re-run alone
- Log the exact ffmpeg commands to `output/<run-id>/ffmpeg.log`
- Never modify files in `input/`
- Tests: unit tests for beat-grid math, EDL invariants and candidate scoring on synthetic data; one smoke test that renders a 5 s montage from a short sample clip

## Non-goals
- Generating music or AI-generated video
- Cloud uploads or paid APIs
- Complex motion graphics or titles (export to DaVinci Resolve or CapCut for that)

## Milestones
1. Probe + music analysis + a naive planner (random active segments on beats) → first watchable output
2. MediaPipe activity/rep scoring + candidate filtering → smart picks
3. Pose-centered vertical crop, grading, stabilization, slow-mo
4. Contact sheet + report + revision loop
5. Optional: export the EDL as FCPXML for DaVinci Resolve or Final Cut Pro
