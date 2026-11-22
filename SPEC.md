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
| Language | Python 3.12, managed by uv (`pyproject.toml`, `uv.lock`) |
| Body tracking / rep detection | MediaPipe Pose (Tasks API, `pose_landmarker_full.task`) |
| Frame analysis | OpenCV |
| Scene/camera changes | PySceneDetect |
| Beat/energy analysis | librosa |
| Smooth slow-mo (optional) | rife-ncnn-vulkan; fall back to ffmpeg `minterpolate` |

Setup:
```
brew install ffmpeg python
uv sync                     # Python 3.12 + locked dependencies
```
Prior art for reference (read it, don't depend on it): `ZiadAbdelkarim/beat-synced-edit`, `scherroman/mugen`.

## Repository layout
```
spotter/
  cli/            # 1 command per editing step: footage.py · edit.py · review.py · common.py (runs, inputs, parsing)
  core/           # config.py · ff.py (ffmpeg, probe, one frame decoder) · edl.py (EDL + all timing maths, fx)
  analyse/        # step 1: video.py (pose + quality pass, cached) · pose.py · quality.py · exercises.py
                  #         labels.py · reps.py (frame-accurate reps) · music.py (beats, drop, beat analyzer)
  plan/           # steps 2–3: story.py (music → intents) · candidates.py · planner.py · sync.py · revise.py
  edit/           # step 4: grade.py · titles.py (text behind the athlete) · render.py
  review/         # step 5: measure.py (check, flags) · sheets.py (contact, cuts, timeline, strip, scan) · report.py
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

### 5. Plan the edit (`plan/planner.py`)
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

### 7. Render (`edit/render.py`)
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
uv run spotter exercises                         # auto-recognise sets → output/<run>/exercises.jpg
uv run spotter label SRC@M:SS-M:SS NAME|skip     # manual label / veto (persists in output/labels.json)
uv run spotter plan --length 20 [--format horizontal] [--from-start] [--title "Kicker|Word/Payoff"]
uv run spotter story | beats | sync | use [RUN] | insert N --at SRC@M:SS-M:SS
uv run spotter render [--final] [--clip N] [--cut-offset -1]
uv run spotter summary | candidates | check | timeline | strip N | sheet | cuts | scan SRC | sets
uv run spotter swap N [--more-energy | --with cID]
uv run spotter set N --beats|--speed|--ramp|--move|--zoom|--fx|--text|--text-style|--text-ink
uv run spotter look clean|film|moody|golden
```

## Revision loop (plain English → edl.json)
The user will ask things like:
- "Swap clip 7 for something with more energy" → replace it with the best unused candidate with a higher activity score and the same beat count
- "More squats, fewer curls" → reweight by exercise signature and re-plan the affected section
- "End on the deadlift PR" → move or insert it as the final hero clip
- "Faster cuts in the middle" → change beat counts in the build section
- "Start the song from the beginning" → set `music.start = 0`, then re-plan

Always edit `edl.json` and re-render; never re-run analysis for a revision. After each render, give the user the updated clip list (number, source, timestamps, one-line reason).

## Config defaults (`core/config.py`)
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
- Pure functions for analysis and scoring; all side effects in `cli/` and `edit/render.py`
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

## As built (deviations from the original design)
- **Length is free:** `--length 20|45s|2m|1:30`. The clip budget scales at about 30 per minute, and the intro scales to 15% of the length.
- **Exercise labels drive selection:** `exercises` proposes sets automatically. Manual `label` / `skip` entries override them, and once labels exist only labelled footage is used. Different weights get different names. Back-facing sets are dropped (`SKIP_BACK`).
- **Frame-accurate reps replace window centring:** per labelled range, pose runs on every frame. The working joint (hip / elbow / knee) splits reps into start, drive and top, and grind is a slower-than-median concentric phase. Clips enter at rep start with the drive on a beat.
- **Arc:** intro → build → 1-beat burst → hero **held** on the drop (8 beats) → fast peak → breather → slow-mo + final. Cuts are not dense right on the drop.
- **Speed and fx policy:** heroes get a ramp (1× → 0.5× through drive and lockout → 1×) or 0.5×; rowing and carries play at 1.25–1.5×. Effects are freeze, rewind and punch, timed so `source_span == beats × beat`. The invariant becomes "source span (speed, ramp, fx) equals beats × beat".
- **Weighted rules:** variety and same-source gaps are costs, not hard walls. Coverage bonus: every labelled exercise appears.
- **Self-review:** `plan` runs `check` and auto-swaps flagged clips (`missed-drive`, `dead-lead-in`, `static-cut`, `tiny`, `edge`, `low-vis`, `exposure-jump`).
- **Grade:** correct (subject exposure from the pose bbox, floor white balance) → match (shared subject target) → look by colour range (skin protected) → finish (vignette, grain, edge fades). Looks: clean, film, moody, golden.
- **Text:** big titles composited behind the athlete using MediaPipe segmentation, with a staggered letter rise and slow push-in. `Kicker|Word` adds a small line above. Inks are charcoal and bone. Drawn with Pillow; ffmpeg `drawtext` is not required.
- **Scene detection:** runs on the 10 fps sampled frames (PySceneDetect `ContentDetector`, with a histogram fallback) rather than a second full decode.
- **Not implemented:** RIFE (slow-mo of 30 fps footage uses `minterpolate`), FCPXML export, vidstab when the ffmpeg build lacks it.
- **Pipeline (as built):** analyse (music and workout) → story map → plan → edit → review and fix.
- **Beat analyzer** (`music.accents`): runs HPSS to isolate the percussive part, then measures kick (30–150 Hz) and snare (1.5–6 kHz) onset strength at each eighth, ±35 ms, normalised. Each slot gets a `hit` weight: kick and snare plus metric position, with the downbeat strongest. Cached per music window. `beats` prints the map.
- **Story map** (`story.py`, stored as `edl.story`): refines cuts within a section ±1 beat onto stronger hits, never moving the drop. Per slot it records density, punch and syncopation, which give an intensity target, a tempo (fast/normal/slow), an fx with a musical reason, and a text slot (title or payoff). The planner consumes these intents.
- **Big moments:** hero, final and title slots prefer compound lifts (`config.COMPOUND`) over isolation work (`config.ISOLATION`). The title prefers wide shots.
- **Sync** (`sync.py`): events are rep drives from the motion cache, or frame-difference motion peaks when the clip has no reps. On every save, each clip's in-point and speed (±12%) are searched to maximise the music hit weight under its drives. Pinned moments may move ≤0.15 s at fixed speed. `check` shows `sync` (drives on the grid) and `hit` (mean strength), plus the `off-beat` flag.
- **Editor tools added:** `insert`/`moment` (pinned exact moments), `set --absorb`, `set --frame-y`, `use` (switch runs). The finish uses a hand-drawn athlete-centred vignette overlay (ffmpeg's vignette blackens corners when moved off-centre). The last clip fades over 0.25 s.
- **Known limits:** sync aligns the peak of each movement, not the whole movement. Story tempo decisions are rule-based thresholds on the beat analyzer.
- **Code layout (Nov 2026 restructure):** packages follow the pipeline (`analyse` → `plan` → `edit` → `review`, with `core` and `cli`). One ffmpeg frame decoder (`core.ff.decode`) fails loudly, so broken decodes are never cached. Analysis and rep caches store their settings and recompute when those change. Removed: the `analyze`, `run` and `preview` commands (use `exercises` / `plan` / `render`) and the histogram scene-cut fallback.
- **Any exercise:** recognition no longer uses hand-written rules. Each 4 s window is described by *what moves* (each joint's share of the total travel) plus posture, height change, wrist travel and walking. It's named by its nearest examples taken from the manual labels, and if none is within `RECOGNIZE_LIMIT` it's `unknown` (shown on the sheet, never planned). Rest means no joint travels more than `REST_JOINT_DEG`.
- **Reps for any movement:** one signal, the first principal component of the drift-removed joint coordinates, at 10 fps and full fps alike (`reps.track`). Periodicity = autocorr peak after its first zero crossing (gives the period); peaks ≥ half a period apart, prominent vs the local amplitude; range edges count. Drive = centre of the lift point's fastest rise. Not repeating → only full lift excursions ≥ 0.5 torso (heavy singles); a rep must move the lift point ≥ 0.25 torso (no walking steps). Full-fps pose is cached (`pose_*.npz`).
- **Sets (one finder):** `exercises.recognize` = window costs (distance / per-name limit, 2 × p90 of its own spread) → Viterbi decode (`SET_SWITCH`) → each run's 10 fps reps cut it into sets (split on gaps > max(3 periods, 10 s); ≥2 reps or one full single; unknown ≥3; rep-less only for rep-less classes). Bounds = first rep start → last top + median descent.
- **One drive:** the crest of the oriented PC1 velocity; a set whose median lift excursion is < `LIFT_MIN` is a walk (no reps). 3D world landmarks (Item 4) were tried and reverted: side → front deadlift naming still failed. Harness: `tests/eval_detect.py`.
- **Known limits:** with few labels, a new exercise that resembles a labelled one, such as a row before any row has been labelled, can take that name. Weights of the same lift can't be told apart by pose.
- **Recognition fixes (row vs deadlift):** examples are learned only from windows that contain a detected rep, so the rest, walking and fidgeting inside a label range teach nothing. Lean toward the lens, which is invisible to 2D tilt, is measured as torso foreshortening: legs look longer in torso units. A row *holds* a lean while the arms pull; a deadlift *swings* through one with the hips. Trained on half a set and tested on the other half: row 6/6, curl 15/15, rowing 82/82.

