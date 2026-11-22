"""Steps 4–5 · render and review: render, summary, check, story, beats, candidates, sheet, timeline, strip, cuts."""
import sys
from pathlib import Path

from spotter.analyse.music import beat_map, load_track
from spotter.cli.common import inputs, load_run, parse_range
from spotter.core import edl as E
from spotter.edit.render import render
from spotter.plan.story import lines
from spotter.plan.sync import edl_accents
from spotter.review.measure import print_check
from spotter.review.sheets import contact_sheet, cut_sheet, strip_png, timeline_png


def spd_tag(c):
    if c.get("ramp"):
        return "~R "
    return ("x%g" % c["speed"])[:3].ljust(3) if c["speed"] != 1 else "   "


def fmt_clip(c):
    return (f"{c['id']:>2} {c['timeline_start']:5.1f}s {c['beats']}b{spd_tag(c)} "
            f"{Path(c['source']).stem[:10]:<10} {c['in']:7.1f} e{c.get('effort', 0):.2f} "
            f"{(c.get('size') or '')[:1]}{'z' if c.get('zoom', 1) > 1 else ' '} {str(c.get('exercise', ''))[-5:]}")


def summary(d, edl, changed=None):
    mu = edl["music"]
    bl = E.beat_len(mu)
    clips = edl["clips"] if changed is None else [c for c in edl["clips"] if c["id"] in changed]
    secs = {}
    for c in edl["clips"]:
        secs.setdefault(c.get("section", "?"), [c["timeline_start"], 0])[1] = c["timeline_start"] + c["beats"] * bl
    print(f"run {d.name} · {edl['format']} {edl['fps']}fps · {len(edl['clips'])} clips · "
          f"{Path(mu['file']).name} @{mu['start']:.2f}s {mu['bpm']:.1f}bpm {mu['duration']:.1f}s")
    print("sections: " + " · ".join(f"{k} {a:.0f}-{b:.0f}s" for k, (a, b) in secs.items()))
    lines = [fmt_clip(c) for c in clips]
    if len(lines) > 22:
        half = -(-len(lines) // 2)
        lines = [f"{a:<52}{b}" for a, b in zip(lines[:half], lines[half:] + [""])]
    print("\n".join(lines))
    probs = E.problems(edl)
    print(f"checks: {'OK' if not probs else '; '.join(probs[:4])}")


def cmd_render(a):
    d, edl, _ = load_run()
    if getattr(a, "cut_offset", None) is not None:
        edl["cut_offset"] = a.cut_offset
        E.save(edl, d / "edl.json")
    probs = [p for p in E.problems(edl) if "exercise" not in p and "source" not in p]
    if probs:
        sys.exit("EDL invariants broken: " + "; ".join(probs))
    out, fresh = render(edl, d, final=a.final, only=a.clip)
    print(f"{out}  (re-rendered clips: {fresh or 'none'})")


def cmd_summary(a):
    d, edl, _ = load_run()
    summary(d, edl)


def cmd_check(a):
    _, edl, _ = load_run()
    print_check(edl)


def cmd_story(a):
    _, edl, _ = load_run()
    if not edl.get("story"):
        print("no story map in this run (planned before the story step); re-plan to get one")
        return
    for line in lines(edl["story"], edl["clips"]):
        print(line)


def cmd_beats(a):
    _, edl, _ = load_run()
    m = edl["music"]
    print(f"{m['bpm']:.1f} BPM · drop at beat {m['drop_beat']} · K kick  S snare  X both  + accent  . quiet")
    cuts = {round(c["timeline_start"] / E.beat_len(edl)): c["id"] for c in edl["clips"]}
    for line in beat_map(edl_accents(edl)):
        print(line)
    print("cuts at beats: " + "  ".join(f"{b}→#{n}" for b, n in sorted(cuts.items())))


def cmd_candidates(a):
    _, edl, pool = load_run()
    used = {c.get("cand") for c in edl["clips"]}
    free = sorted((c for c in pool if c["id"] not in used), key=lambda c: -c["score"])[:a.top]
    print(" id   source      t(s)   act  vis  eff  frm score exercise size")
    for c in free:
        print(f"{c['id']:>4} {Path(c['source']).stem[:10]:<10} {c['t']:7.1f} {c['activity']:.2f} {c['visibility']:.2f} "
              f"{c.get('effort', 0):.2f} {c.get('framing', 0):.2f} {c['score']:.2f}  {c.get('exercise')} {c.get('size', '')}{' MUST' if c.get('must') else ''}")


def cmd_sheet(a):
    d, edl, _ = load_run()
    print(contact_sheet(edl, d / "contact_sheet.jpg", parse_range(a.clips)))


def cmd_timeline(a):
    d, edl, _ = load_run()
    _, music = inputs()
    print(timeline_png(edl, d / "timeline.png", load_track(music)))


def cmd_strip(a):
    d, edl, _ = load_run()
    print(strip_png(edl, a.n, d / f"strip_{a.n:02d}.jpg"))


def cmd_cuts(a):
    d, edl, _ = load_run()
    vids = sorted(d.glob("montage-*.mp4")) or [d / "preview.mp4"]
    print(cut_sheet(edl, vids[-1], d / "cuts.jpg"))
