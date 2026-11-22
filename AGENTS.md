# AGENTS.md: spotter (workout montage harness)

Turn raw workout videos into a beat-synced, cinematic montage of any length (default 60 s), locally on macOS, using only free tools.
**Code does the analysis. The agent is the editor:** it reads measurements and a few review images, makes taste calls, and applies revisions through the CLI.

- Editor workflow: `.claude/skills/spotter/SKILL.md` (`/spotter …`). Follow it for any edit request.
- Spec: `SPEC.md`. Read only the section you need; the "As built" section lists where the implementation deviates.
- User docs: `README.md`.

## Stack
ffmpeg (Homebrew) · Python 3.12 via uv (`pyproject.toml`, `uv.lock`) · MediaPipe Pose (landmarks + segmentation) · OpenCV · librosa · Pillow · PySceneDetect

## Flow (the editing pipeline)
1. **Analyse** music (beats, drop, beat analyzer: kick/snare/accent per eighth) | workout (`exercises` → verify sheet → `label` fixes; frame-accurate reps)
2. **Make sense**: `story.py` maps each slot's music to an intent: cut on a real hit, intensity target, tempo, fx, text
3. **Plan**: `plan --title "Kicker|Word/Payoff"` picks shots for the intents (compound lifts for big moments), speed/fx/titles from the story
4. **Edit**: `render`
5. **Review and fix**: self-review + `sync` on every save, then `check` / `story` / `beats` / `cuts` → revise → `render --final`

## Modules (`spotter/`, one package per pipeline step)
| Package | Modules |
|---|---|
| `cli/` | `__init__` (parser) · `footage` (exercises, label, scan, sets) · `edit` (plan, swap, set, insert, look, sync, use) · `review` (render, summary, check, story, beats, candidates, sheet, timeline, strip, cuts) · `common` (runs, inputs, parsing) |
| `core/` | `config` · `ff` (ffmpeg/ffprobe, `probe`, `decode`: the only frame decoder) · `edl` (EDL model + all timing maths: in/out, ramps, fx, `timeline_at`, invariants) |
| `analyse/` | `video` (10 fps pose + quality pass, cached) · `pose` · `quality` · `exercises` (recognition learned from labels: nearest examples, else `unknown`) · `labels` · `reps` (frame-accurate reps for any movement: signal chosen by cross-signal agreement, drive = against gravity) · `music` (beats, drop, beat analyzer, `load_track`) |
| `plan/` | `story` (music → intents) · `candidates` · `planner` · `sync` (drives → hits) · `revise` (swap/set/insert/autofix, `ReviseError`) |
| `edit/` | `grade` · `titles` (text behind the athlete) · `render` |
| `review/` | `measure` (check + flags) · `sheets` (all review images) · `report` |

Dependencies point one way: `cli` → `review`/`edit`/`plan` → `analyse` → `core`. No function-local imports of spotter modules (heavy libraries like mediapipe/librosa may be imported lazily).

## Commands (all print ≤30 lines)
```
uv run spotter exercises | label SRC@M:SS-M:SS NAME|skip | scan SRC [--start --end] | sets
uv run spotter plan [--length 20|45s|2m|1:30] [--format horizontal] [--from-start] [--title "Kicker|Word/Payoff"]
uv run spotter story | beats | sync | use [RUN]
uv run spotter insert N --at SRC@M:SS-M:SS --beats B --name NAME
uv run spotter set N --absorb M | --frame-y Y
uv run spotter summary | candidates --top 15 | check | beats | sync | timeline | strip N | sheet [--clips a-b] | cuts
uv run spotter swap N [--more-energy | --with cID]
uv run spotter set N --beats B | --speed S | --ramp on|off | --move P | --zoom Z | --fx "freeze=1,rewind,punch|none"
uv run spotter set N --text "Kicker|Word" --text-style title|label --text-ink charcoal|bone
uv run spotter look clean|film|moody|golden
uv run spotter render [--final] [--clip N] [--cut-offset -1]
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
- `grep` for functions and read only the relevant lines; keep modules <300 lines; delete dead code rather than keeping fallbacks; run `uv run ruff check` and `uv run pytest -q` before committing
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
