# AGENTS.md: spotter (workout montage harness)

Turn raw workout videos into a beat-synced, cinematic montage of any length (default 60 s), locally on macOS, using only free tools.
**Code does the analysis. The agent is the editor:** it reads measurements and a few review images, makes taste calls, and applies revisions through the CLI.

- Editor workflow: `.claude/skills/spotter/SKILL.md` (`/spotter …`). Follow it for any edit request.
- Spec: `SPEC.md`. Read only the section you need; the "As built" section lists where the implementation deviates.
- User docs: `README.md`.

## Stack
ffmpeg (Homebrew) · Python 3.11 (`.venv`) · MediaPipe Pose (landmarks + segmentation) · OpenCV · librosa · Pillow · PySceneDetect

## Flow (the editing pipeline)
1. **Analyse** music (beats, drop, beat analyzer: kick/snare/accent per eighth) | workout (`exercises` → verify sheet → `label` fixes; frame-accurate reps)
2. **Make sense**: `story.py` maps each slot's music to an intent: cut on a real hit, intensity target, tempo, fx, text
3. **Plan**: `plan --title "Kicker|Word/Payoff"` picks shots for the intents (compound lifts for big moments), speed/fx/titles from the story
4. **Edit**: `render`
5. **Review and fix**: self-review + `sync` on every save, then `check` / `story` / `beats` / `cuts` → revise → `render --final`

## Modules (`spotter/`)
| Module | Role |
|---|---|
| `cli.py` | entry point; all side effects |
| `analyze.py` | 10 fps pose + quality pass, cached per file hash |
| `activity.py`, `quality.py` | pose → activity / visibility / bbox; sharpness, stability, exposure |
| `recognize.py` | rule-based exercise recognition per set (+ facing) |
| `labels.py` | manual labels / `skip` vetoes + auto labels; candidates per real rep |
| `motion.py` | frame-accurate rep segmentation (start/drive/top, grind), cached |
| `candidates.py` | scoring (effort, framing, rescue zoom), balanced top-N pool |
| `music.py` | beats, downbeats, drop, window choice; **beat analyzer** (`accents`, `beat_map`) |
| `story.py` | music × arc → per-slot intents (cut refinement, target, tempo, fx, text) |
| `sync.py` | drives (reps or motion-energy peaks) → strongest reachable hits (in-point, ±12% speed) |
| `planner.py` | arc pattern → story intents → selection, speed, fx, titles, punch-ins |
| `edl.py`, `fx.py` | timing math: in/out on reps, ramps, freeze/rewind/punch, cut offset, invariants |
| `revise.py` | `swap` / `set` / `insert` / `moment` / `autofix` |
| `grade.py` | correct (subject exposure, floor WB) → match → look → finish |
| `typo.py`, `text.py` | titles behind the athlete (body mask), kicker line, inks |
| `render.py` | per-clip filtergraph, one encode per clip, concat + music |
| `inspect.py`, `review.py` | check, timeline, strip, scan, sets, cuts, exercise sheet; contact sheet, report |

## Commands (all print ≤30 lines)
```
python -m spotter exercises | label SRC@M:SS-M:SS NAME|skip | scan SRC [--start --end] | sets
python -m spotter plan [--length 20|45s|2m|1:30] [--format horizontal] [--from-start] [--title "Kicker|Word/Payoff"]
python -m spotter story | beats | sync | use [RUN]
python -m spotter insert N --at SRC@M:SS-M:SS --beats B --name NAME
python -m spotter set N --absorb M | --frame-y Y
python -m spotter summary | candidates --top 15 | check | beats | sync | timeline | strip N | sheet [--clips a-b] | cuts
python -m spotter swap N [--more-energy | --with cID]
python -m spotter set N --beats B | --speed S | --ramp on|off | --move P | --zoom Z | --fx "freeze=1,rewind,punch|none"
python -m spotter set N --text "Kicker|Word" --text-style title|label --text-ink charcoal|bone
python -m spotter look clean|film|moody|golden
python -m spotter render [--final] [--clip N] [--cut-offset -1]
```

## Token budget rules (mandatory)
The agent's context is the scarcest resource. Video analysis is cheap in code and expensive in tokens.

**Never put raw data in context**
- Never `cat`/Read `analysis.json`, `candidates.json`, `motion_*.json`, `.cache/`, video files, or full ffmpeg output
- Query data through the CLI or a short one-liner that prints only what you need

**Measure first, look second; images are the most expensive input**
- Text tools first: `summary`, `check` (flags: `missed-drive`, `dead-lead-in`, `off-beat`, `static-cut`, `tiny`, `edge`, `low-vis`, `exposure-jump`)
- Then at most one image per question: `exercises.jpg` (footage), `contact_sheet.jpg` (clip choice), `cuts.jpg` (transitions), `timeline.png` (pacing)
- `strip N` / `scan` only to settle a specific doubt; never extract frames in bulk

**Keep commands quiet**
- ffmpeg runs with `-hide_banner -loglevel error -nostats`; full logs go to `output/<run>/ffmpeg.log`; on failure read `tail -n 20`
- Long jobs (first analysis, first motion analysis of a label, final render) run once; don't poll

**Revise surgically**
- Use `swap`/`set`/`label`; never hand-edit `edl.json` or `labels.json`
- Never re-run analysis for a revision; caches are keyed by file hash (+ label range for motion)
- Use `render --clip N` to check a single change; unchanged clips are reused automatically
- After a render, report only the clips that changed

**Read code narrowly**
- `grep` for functions and read only the relevant lines; keep modules <300 lines (`cli.py` is over; split it when you next touch it)
- When changing text design, bump `TYPO_VERSION`; when changing render filters, bump `RENDER_VERSION`, or cached clips won't refresh

## Review checklist
Person fully visible and facing the camera or side-on (never back views) · effort visible, cut enters as the rep starts · no consecutive repeats of an exercise or angle · every requested exercise and weight present · intensity builds to the drop, hero on the drop · the athlete reads as the brightest, warmest thing in frame · strong, clean final rep (not a near-fail)

## Hard rules
- Never modify `input/`
- Cuts land on beats (±1 frame) unless a deliberate `cut_offset` is set; EDL invariants hold (`edl.problems()`)
- Final encode `libx264 -crf 18 -preset veryfast`; previews `h264_videotoolbox`; one lossy encode per clip, stream-copy concat
- Audio: music only, `loudnorm I=-14 TP=-1.5`
- Grade: expose for the athlete, never darken the subject; protect skin hues
- Text: minimal (a title and at most a label or two), composited in the scene, never captions on every clip; default ink bone; titles go on shots with open background
- Finishing must respect the athlete: vignette centred on them, text shadows masked off the body
