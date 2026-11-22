<p align="center"><img src="assets/logo.svg" alt="spotter — your training, directed." width="640"></p>

# spotter

Turn raw workout recordings into a **beat-synced, cinematic montage** of any length, locally on macOS, with free tools only.

Code does the analysis: pose tracking, frame-accurate reps, exercise recognition, beats, kick and snare hits, and colour. It then plans the edit the way an editor would. You, or Claude Code via `/spotter`, are the editor: you review what it measured and refine the cut with short commands.

## The pipeline

| Step | What happens | Commands |
|---|---|---|
| **1 · Analyse** | **Workout:** pose at 10 fps, sets named from your own labels (any exercise you label once is recognised after that; no match → `unknown`), frame-accurate reps for any movement (start → drive → top, grinders, holds). **Music:** tempo, beats, drop, plus the **beat analyzer** (kick, snare and accent strength at every half-beat). | `exercises`, `label`, `beats` |
| **2 · Make sense** | The **story map** reads what the music does in each slot (density, a hit on the cut, syncopation) and decides what the shot needs: where to cut, how intense, what tempo, which effect, where the words go. | `story` |
| **3 · Plan** | Picks a shot for every slot. Big moments go to compound lifts, the hero lands on the drop, and neighbouring shots differ. It also sets speed (ramp, slow-mo, fast), effects (freeze, rewind, punch) and titles. Finally it reviews itself and auto-fixes flagged clips. | `plan` |
| **4 · Edit** | Crop around the athlete, grade, speed and effects, titles composited *behind* the athlete, one encode per clip, then stream-copy concat with the music (−14 LUFS). | `render` |
| **5 · Review and fix** | Measured flags per clip. **Sync** re-times every clip on each save so each rep's drive lands on the strongest real hit. Then the editor's pass. | `check`, `cuts`, `swap`, `set`, … |

## Setup

Requires macOS (Apple Silicon recommended), Homebrew and [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and every dependency from `pyproject.toml` / `uv.lock`.

```sh
brew install ffmpeg uv
uv sync
```

The MediaPipe pose model downloads to `.cache/` on first run. If your ffmpeg build lacks `vidstab`, stabilisation is skipped.

## Quick start

1. Put workout videos (`.mp4`/`.mov`, ideally 60 fps) in `input/videos/`. Subfolders are fine.
2. Put **one** music track you have the rights to in `input/music/`.
3. Optionally, list must-include moments in `input/notes.md`, e.g. `PR deadlift 18:40 in IMG_7126.MOV`.

```sh
uv run spotter exercises                                       # detect sets → check exercises.jpg
uv run spotter plan --length 20 --title "Here's to|Sunday/Slowburn"
uv run spotter render --final                                  # → output/<run>/montage-<date>.mp4
```

**With Claude Code:** type `/spotter make a 20s edit` (or "swap clip 7", "make it moodier", "final render") and Claude runs the loop as the editor. To run it without a chat session:

```sh
claude -p "/spotter make a 20s edit titled Here's to|Sunday/Slowburn, then final render"
```

## Commands

Run as `uv run spotter <command>`. Every command prints 30 lines or fewer.

**Footage**
```sh
exercises                                   # find sets, name them from your labels → exercises.jpg; "unknown" = label it once
label 7127@2:30-2:58 "bent-over row"        # name a range (seconds or M:SS); manual labels always win
label 7126@1:17-2:08 "deadlift heavy"       # different names keep different weights distinct
label 7127@0:00-2:29 skip                   # veto junk ("-" clears a range)
scan 7127 --start 2:00 --end 3:30           # timestamped frame grid when unsure
sets                                        # one thumbnail per detected set
```

**Plan and revise.** Revisions edit `edl.json` in place. Analysis never re-runs, and only changed clips re-render.
```sh
plan --length 45s|2m|1:30 [--title "Kicker|Word/Payoff"] [--format horizontal] [--from-start]
swap 7 [--more-energy | --with c42 | --at 7127@12:27-12:30]    # replace a clip
insert 5 --at 7129@3:50.75-3:51.15 --beats 1 --name ski-erg   # an exact moment (pinned)
set 4 --beats 1 [--absorb 10] | --move 6    # length (a neighbour or clip 10 absorbs) / reorder
set 6 --speed 1.5 | --ramp on | --zoom 1.3 | --frame-y 0.4
set 6 --fx "freeze=1" | rewind | punch | none
set 2 --text "Here's to|Sunday" --text-style title [--text-ink bone|charcoal]
look film | moody | golden | clean          # finishing look
sync                                        # re-time drives onto hits (runs on every save anyway)
use [RUN]                                   # list runs / switch back to an earlier edit
```

**Render and review**
```sh
render [--final] [--clip N] [--cut-offset -1]
summary | check | story | beats             # clip list · measured flags · story map · music hit map
candidates --top 15                         # unused shots, best first
cuts | sheet --clips 5-12 | timeline | strip 3   # review images
```

## Output

Each `plan` creates `output/<run-id>/`. `use` switches between runs, and labels persist across all of them in `output/labels.json`.

| File | What it is |
|---|---|
| `montage-<date>.mp4` | final edit (`render --final`) |
| `preview.mp4` | fast preview (`render`) |
| `edl.json` | the edit decision list, single source of truth (includes the story map) |
| `report.md` | clips with sources, timestamps, scores and reasons |
| `exercises.jpg`, `contact_sheet.jpg`, `cuts.jpg`, `timeline.png` | review images |

## Craft notes

**Colour, in a colourist's order.** Correct: expose for the athlete (measured on the body, not the frame) and white-balance off the floor. Match: same subject level on every clip. Look: colour by range, with skin protected. Finish: grain, light edge fades and a vignette centred on the athlete that never darkens them. Looks: `film` (default), `moody`, `golden`, `clean`.

**Titles that live in the shot.** Big condensed caps sit behind the athlete using a per-frame body mask; the letters rise in one by one and push in slowly. `Kicker|Word` adds a small line above. Ink is **bone** (warm beige, the default) or **charcoal**. The kicker picks whichever reads against the background, and text shadows never fall on the body.

**Sync.** Cuts land on the beat grid. Inside each clip, the in-point and speed (within ±12%, invisible on gym footage) are tuned so each rep's fastest moment hits a real kick or snare.

## Music and capture

- **Music:** you supply the track. Free sources include YouTube Audio Library, Pixabay Music, Uppbeat, Free Music Archive and Incompetech; check each licence. For commercial songs, buy a DRM-free copy, or mute the render and add the licensed sound in Instagram or TikTok. Tracks with a clear beat (90–150 BPM) and a real drop work best.
- **Capture:** film the whole body with margin, at 60 fps for clean slow-mo, facing the camera or side-on (back views are excluded). Use 2–3 angles and 10+ minutes of actual sets.

## Development

```sh
uv run pytest -q                   # beat grid, story map, sync, EDL invariants, revisions, fx timing; 5 s render smoke test
uv run ruff check                  # lint rules live in pyproject.toml
```

```
spotter/
  cli/       commands by step: footage · edit · review · common (runs, inputs, parsing)
  core/      config · ff (ffmpeg, probe, the one frame decoder) · edl (EDL + all timing maths)
  analyse/   video · pose · quality · exercises · labels · reps · music (+ beat analyzer)
  plan/      story · candidates · planner · sync · revise
  edit/      grade · titles · render
  review/    measure (check) · sheets (review images) · report
```

Dependencies point one way: `cli` → `review` / `edit` / `plan` → `analyse` → `core`. Keep modules under 300 lines and delete dead code instead of keeping fallbacks. See `AGENTS.md` (agent rules), `SPEC.md` (spec plus "As built") and `.claude/skills/spotter/SKILL.md` (the `/spotter` workflow).

Out of scope: music generation, AI-generated video, cloud uploads.
