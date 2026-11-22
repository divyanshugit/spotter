# spotter

Turn raw workout recordings into a **beat-synced, cinematic montage** of any length, entirely locally on macOS with free tools.

spotter does the analysis in code: pose tracking, frame-accurate rep detection, exercise recognition, beat and drop detection, and colour measurement. It then plans an edit the way an editor would. Cuts enter as each rep begins and land on the beat. Intensity builds into the drop. The hardest rep plays in slow-mo with a speed ramp, and titles sit *behind* the athlete. You (or Claude Code, via `/spotter`) act as the editor and refine the cut with short commands.

## Requirements

- macOS (Apple Silicon recommended)
- [ffmpeg](https://ffmpeg.org) via Homebrew
- Python 3.11+

```sh
brew install ffmpeg
python3.11 -m venv .venv && source .venv/bin/activate
pip install mediapipe opencv-python scenedetect librosa numpy pillow matplotlib scipy pytest ruff
```

The MediaPipe pose model is downloaded to `.cache/` on first run. If your ffmpeg build lacks `vidstab`, stabilisation is skipped automatically.

## Quick start

1. Put workout videos (`.mp4`/`.mov`, ideally 60 fps) in `input/videos/`. Subfolders are fine.
2. Put **one** music track you have the rights to in `input/music/`.
3. Optionally, put must-include moments in `input/notes.md`, e.g. `PR deadlift 18:40 in IMG_7126.MOV`.
4. Run:

```sh
python -m spotter exercises              # detect exercise sets → verification sheet
python -m spotter plan --length 20 --title "Here's to|Sunday/Slowburn"   # analyse → story → plan → self-review
python -m spotter story                  # what each music moment needs vs the shot chosen
python -m spotter render --final         # → output/<run>/montage-<date>.mp4
python -m spotter cuts                   # before|after frames of every cut
```

Or, in Claude Code, type **`/spotter make a 20s edit`** and Claude handles the whole loop.

Output lands in `output/<run-id>/`:

| File | What it is |
|---|---|
| `montage-<date>.mp4` | final edit (`render --final`) |
| `preview.mp4` | fast preview (`render`) |
| `edl.json` | edit decision list, the single source of truth for the cut |
| `report.md` | clip list with sources, timestamps, scores and reasons |
| `contact_sheet.jpg`, `cuts.jpg`, `timeline.png`, `exercises.jpg` | review images |

## Know the footage: exercises and labels

`exercises` recognises sets automatically from pose geometry: hip hinge, torso tilt, how far the wrists travel, seated vs standing, walking, and which way the athlete faces. It recognises **deadlift, bent-over row, curl, rowing and carry**, and drops back-facing sets. It writes `exercises.jpg`, a thumbnail per usable set with its label burned in. Correct anything that's wrong; manual labels always win and persist in `output/labels.json`:

```sh
python -m spotter label 7127@2:30-2:58 "bent-over row"     # name a range (seconds or M:SS)
python -m spotter label 7126@1:17-2:08 "deadlift heavy"    # separate names keep different weights distinct
python -m spotter label 7127@0:00-2:29 skip                # veto junk / unwanted footage
python -m spotter scan 7127 --start 2:00 --end 3:30        # timestamped frame grid when unsure
python -m spotter sets                                     # one thumbnail per detected activity set
```

## Revising the cut

Revisions edit `edl.json` in place. Analysis is never re-run, and only changed clips are re-rendered.

```sh
python -m spotter summary | candidates --top 15 | check   # overview, unused clips, measured flags
python -m spotter swap 7 [--more-energy | --with c42]     # replace a clip
python -m spotter set 12 --beats 1 | --move 4             # length (neighbour absorbs) / reorder
python -m spotter set 6 --speed 1.5 | --ramp on           # fast / speed ramp on the rep
python -m spotter set 6 --fx "freeze=1" | rewind | punch | none
python -m spotter set 3 --zoom 1.3                        # punch-in crop
python -m spotter set 1 --text "Here's to|Sunday" --text-style title 
python -m spotter set 6 --text "Slowburn" --text-style title --text-ink bone
python -m spotter look film | moody | golden | clean      # finishing look
python -m spotter render --clip 7 | --cut-offset -1       # one clip / cuts a frame early
python -m spotter timeline | strip 3 | sheet --clips 5-12 # review images
python -m spotter beats | story | sync                     # music hit map · story map · re-sync drives to hits
python -m spotter insert 5 --at 7129@3:50.75-3:51.15 --beats 1 --name ski-erg   # an exact moment
python -m spotter set 4 --beats 1 --absorb 10             # move beats between any two clips
python -m spotter use [RUN]                               # list runs / switch the current one
python -m spotter plan --from-start | --format horizontal
```

## How it works

The pipeline, in an editor's order:

1. **Analyse** the music (tempo, beats, drop, plus the **beat analyzer**: kick, snare and accent strength at every half-beat) and the workout (pose, exercise recognition, frame-accurate reps, framing).
2. **Make sense of it** with the **story map** (`story.py`). For each slot it reads the music (density, punch on the cut, syncopation) and decides what the moment needs: cut placement (±1 beat onto a real hit, never moving the drop), intensity target, tempo (fast / normal / slow), an effect with a musical reason, and where the words go.
3. **Plan** shots from the story map. Selection follows the intensity targets. Big moments (title, hero, final) go to compound lifts, never a curl, and the title lands on a wide shot. Speed, effects and titles come from the intents (`--title "Kicker|Word/Payoff"`).
4. **Edit**: grade → speed / ramp → effects → finishing → titles behind the athlete → one encode per clip → concat + music.
5. **Review and fix**: `check` (flags plus `sync`/`hit` columns), automatic fixes, and **sync**. Every save re-times each clip by its in-point and up to ±12% speed, so each drive lands on the strongest real hit it can reach. Then the editor's pass (`story`, `beats`, `cuts`).

### In detail

1. **Analyse** each video at 10 fps (pose, activity, visibility, sharpness, stability, exposure, scene cuts), cached in `.cache/<file-hash>/`.
2. **Recognise exercises** per set (auto, with manual labels and skips on top).
3. **Frame-accurate reps**: in each labelled range, pose runs on every frame. The working joint (hip for deadlifts, elbow for rows and curls, knee for rowing) splits each rep into start → drive → top, and slower-than-usual reps are scored as **grinders**.
4. **Candidates**: one per real rep, scored on effort, framing (subject size and edge clearance), visibility, sharpness and stability. Wide shots are rescued with an automatic punch-in of up to 1.6×.
5. **Music**: BPM, downbeats, energy and drop. The window is placed with the drop about 45% in, on a constant beat grid.
6. **Plan**: intro → build → a burst of 1-beat cuts into the drop → the **hero held on the drop** → fast cuts → breather → finale. Every exercise is covered, neighbouring clips differ in exercise and angle, and each video gets a fair share.
7. **Editing policy**:
   - **Cuts:** each clip enters as its rep starts, with the fastest drive on a beat.
   - **Speed:** grinding heroes get a speed ramp or slow-mo, and rowing and carries play at 1.25–1.5×.
   - **Effects:** used sparingly. Freeze on the drop hero and the final frame, zoom punches in the burst, one rewind in the peak.
8. **Self-review**: `plan` measures every clip (`check`) and auto-swaps flagged ones.
9. **Render**: per clip, crop around the pose → **grade** → speed or ramp → effects → finishing → one encode, then stream-copy concat. Music only, normalised to −14 LUFS with a −1.5 dBTP ceiling.

### Colour (a colourist's order)
1. **Correct:** expose for the athlete, measured on the pose bounding box, not the frame (backlit gyms otherwise turn people into silhouettes). White balance comes from the neutral floor.
2. **Match:** every clip targets the same subject level, so brightness doesn't jump on cuts.
3. **Look:** colour by range, so skin stays protected and slightly warmed, the sky and roof cool, and the foliage calms down.
4. **Finish:** subtle vignette, fine grain, light fades at the frame edges.

### Titles that live in the shot
Big condensed caps are composited **behind the athlete** using a per-frame body mask. The letters rise in one by one, then push in slowly. `Kicker|Word` adds a small, wide-spaced line above the word. Inks: **bone** (default, warm beige with a soft shadow) and **charcoal**. The kicker picks its ink from the background so it stays readable.

## Where to get music

You supply the track. Free options include the YouTube Audio Library, Pixabay Music, Uppbeat, Free Music Archive and Incompetech; check each licence. For commercial songs, buy a DRM-free copy. On Instagram or TikTok you can mute the render and add the licensed sound in the app. Tracks with a clear beat (about 90–150 BPM) and a noticeable drop work best.

## Capture tips
- Film the whole body with some margin, at 60 fps if possible (for clean slow-mo).
- Face the camera or film from the side. Back views are excluded.
- Use 2–3 angles across a session, and film 10+ minutes of actual sets.

## Development

```sh
python -m pytest -q tests
.venv/bin/ruff check spotter tests
```

Code layout follows the pipeline: `spotter/analyse` → `plan` → `edit` → `review`, with `core` (config, ffmpeg, EDL timing) and `cli`.

Tests cover beat-grid math, the story map (cut refinement, intents), movement-to-beat sync, EDL invariants, revisions, candidate scoring, cut offsets, punch-ins and effect timing. A smoke test renders a 5 s montage (skipped without ffmpeg).

- `SPEC.md`: specification, including an "As built" section
- `AGENTS.md`: rules for AI agents (token budget, review checklist, hard rules)
- `.claude/skills/spotter/SKILL.md`: the `/spotter` editor workflow

## Not in scope

Music generation, AI-generated video, cloud uploads.
