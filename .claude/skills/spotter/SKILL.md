---
name: spotter
description: Make or revise a beat-synced, cinematic workout montage from input/videos + input/music. Use for "/spotter make an edit", "/spotter 20s", "/spotter swap 7 for something harder", "/spotter change the title", "/spotter make it moodier", "/spotter final render", or any request to edit, review, title, grade or re-cut the workout montage.
argument-hint: "[make an edit | 20s | horizontal | title: ... | look: ... | revise: ... | final]"
---

# spotter: you are the editor

Code does the analysis and measures everything; you make the taste calls. Follow `AGENTS.md`: its token-budget rules are mandatory. Never read `analysis.json`, `candidates.json`, `motion_*.json`, `.cache/` or video files. Measure with text tools first; use at most one image per question.

Run everything from the repo root as `.venv/bin/python -m spotter …` (below: `S …`).

## 1. Understand the ask
Parse `$ARGUMENTS`:
- **New edit** (a length like `20s`/`45s`/`2m`/`1:30`, `horizontal`, "from the start") → steps 2–6
- **Revision** ("swap 7", "fewer rowing clips", "end on a deadlift", "faster cuts", "no back views") → step 4 on the current run
- **Title / text** → step 4, text rules. **Look / colour** → step 4, colour rules
- **Final** ("final", "export", "ship it") → step 6

The user's standing preferences live in `output/labels.json` (skips, names). Respect them. Must-include moments go in `input/notes.md` as `M:SS in <file>`; ask before editing notes the user wrote.

## 2. Know the footage (new or changed videos only)
```
S exercises
```
This finds every set and names it from the user's own labels: each labelled range teaches recognition, so any exercise works once it's been labelled. A set that matches nothing comes back as **`unknown`**, never a guess. Back-facing sets are dropped. It writes **one** verification sheet, `output/<run>/exercises.jpg` (numbered thumbnails, label burned in, `M` = manual). Open it once and correct only what's wrong:
- wrong name → `S label 7127@2:30-2:58 "bent-over row"`
- different weights of one lift → different names (`"deadlift"` / `"deadlift heavy"`) so both get used
- junk (camera adjusting, tiny in the distance, excluded exercises such as the ski-erg) → `S label 7129@0:00-6:10 skip`

- `unknown` → name it once with `label`; next time that exercise is recognised

Known weak spots: a *new* exercise that looks like a labelled one (a bent-over row before any row is labelled looks like a deadlift: both are hinges) can be misnamed, so check the sheet. Different weights of one lift can't be told apart by pose; name them yourself. Reps are found for any movement (the signal most body parts agree on); nothing repeating → a hold (no reps). When unsure about a stretch: `S scan <video> --start M:SS --end M:SS` (only that stretch).

## 3. Plan (analyse → make sense → plan)
```
S plan --length 20 --title "Here's to|Sunday/Slowburn" [--format horizontal] [--from-start]
S story        # the story map: music character per slot → intent → shot chosen
S beats        # kick/snare map of the music window, with the cut points
```
The pipeline is: analyse music + workout → **story map** (what each music moment needs) → plan from the intents → render → review. Read `story` before judging a plan: if a shot fights its intent (a curl on the title, a slow lift on a busy peak), fix that slot.
- First run per label decodes every frame of that range for rep analysis (slow once, then cached). Run it once; don't poll.
- `WARNING: no reps detected …` means a wrong label range, or a hold (plank, wall sit). Holds are fine; otherwise fix the range.
- "ran out of candidates" means the footage is too short for the length: shorten it and tell the user why.
- `plan` self-reviews: `auto-fix:` lines show flagged clips it already swapped.

What the planner already does (don't redo it by hand):
- **Story:** cuts shift ±1 beat onto real hits (never the drop). Busy or syncopated slots get fast rhythmic footage, open bars get slow-mo, effects need a musical reason (punch only on a hit, rewind on the busiest peak, freeze on the drop hero and the end). The title goes on the first 4+ beat shot, the payoff word on the hero
- **Big moments:** title, hero and final go to compound lifts (never isolation like curls). The title prefers a wide shot
- **Arc:** intro → build → 1-beat burst into the drop → hero held on the drop → fast cuts → breather → finale
- **Cuts and sync:** each clip enters as its rep starts; every save re-times clips (in-point, speed ±12%) so each visible drive lands on the strongest real hit, from the beat analyzer (kick/snare/accent per eighth; `S beats` shows the map) (`S sync`; `check` shows a `sync` column and flags `off-beat`)
- **Speed:** grinding hero reps get a ramp, or 0.5× slow-mo; rowing and carry play at 1.25–1.5×; form lifts play in real time
- **Effects, sparingly:** freeze on the drop hero and the final frame, zoom punch on alternate burst cuts, one rewind on a lift in the peak
- **Variety and coverage:** every labelled exercise appears; neighbours differ in exercise and angle; videos are balanced

## 4. Review and revise (the editor's pass)
Measure first:
- `summary`: ends with `checks:`, so fix every listed problem
- `check`: per clip, with `entry` (cut vs rep start, s), speed, effort, subject height, edge, luma, beat error and flags (`missed-drive`, `dead-lead-in`, `static-cut`, `tiny`, `edge`, `low-vis`, `exposure-jump`)

Then look, once per question:
- clip choice → `S sheet` → `contact_sheet.jpg`
- pacing vs music → `S timeline`
- transitions (after a render) → `S cuts` → `cuts.jpg`
- one doubtful clip → `S strip N` (pose overlay across the clip: is it a real rep, is the head up, is it a near-fail?)

Checklist: fully visible and facing the camera or side-on · effort visible · no repeats back-to-back · all requested exercises and weights present · hero on the drop · athlete is the brightest, warmest thing in frame · **final shot is a clean, confident rep** (never a near-fail or a bad head position)

Fix surgically:
- `S candidates --top 15` → `S swap N [--more-energy | --with cID]`
- exact moments: `S insert N --at 7129@3:50.75-3:51.15 --beats 1 --name ski-erg` (pinned; sync may nudge it ≤0.15 s)
- `S set N --beats B --absorb M` moves beats between any two clips (keeps the drop in place)
- runs: `S use` lists them, `S use RUN` switches back to an earlier edit
- `S set N --beats B | --move P | --zoom 1.3 | --speed 1.5 | --ramp on | --fx "freeze=1" / rewind / punch / none`

**Text rules:** minimal, and it lives in the shot.
- Opening title with kicker, on the **first wide shot**: `S set 2 --text "Here's to|Sunday" --text-style title`
- Payoff word on the drop hero: `S set <hero> --text "Slowburn" --text-style title`
- Ink: `bone` (warm beige with a soft shadow) is the default and the user's preference; `--text-ink charcoal` only on request. The kicker picks its own ink from the background so it stays readable
- Titles sit *behind* the athlete, so they need open background. A close detail shot (e.g. hands and kettlebells) makes a clean **cold open with no text**; the title lands on the next wide shot
- `plan --title "Kicker|Word/Payoff"` places titles from the story map; without `--title`, add them with `set`
- Finishing (vignette, shadows, fades) must never darken the athlete: the vignette centres on them, and text shadows are masked to the background
- Never caption every clip. If you change the text design code, bump `TYPO_VERSION`

**Colour rules:** `S look film | moody | golden | clean`
- The grade exposes for the athlete and balances white off the floor. Don't add darkening; if the user says it looks dark or "off", measure the subject first (target ≈ L 50)
- To compare options, show one before/after still on 2–3 clips rather than rendering everything

## 5. Render and verify
```
S render                 # preview; only changed clips re-render
S render --clip N        # check one change
S cuts                   # verify transitions in one image
```
On failure, read `tail -n 20 output/<run>/ffmpeg.log`.

## 6. Final
```
S render --final         # → output/<run>/montage-<date>.mp4
```

## 7. Report back (short)
- the output path, length, BPM, clip count, where the drop lands
- what changed and why: only the changed clips, one line each
- limits you hit (footage gaps, recognition corrections, a missing filter) and 1–2 suggested next moves

Never modify `input/`. Never hand-edit `edl.json` or `labels.json`.
