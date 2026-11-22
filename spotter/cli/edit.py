"""Steps 2–3 · story + plan, and every revision: plan, swap, set, insert, look, sync, use."""
import json
import sys
from pathlib import Path

from spotter.analyse.music import accents, choose_window, load_track
from spotter.cli.common import build_pool, inputs, load_run, parse_at, run_dir, save_run
from spotter.cli.review import summary
from spotter.core import config as C
from spotter.core import edl as E
from spotter.edit.grade import LOOKS
from spotter.plan.planner import plan
from spotter.plan.revise import autofix, insert, moment, set_clip, swap
from spotter.review.sheets import contact_sheet


def cmd_plan(a):
    vids, music = inputs()
    d = run_dir(new=True)
    pool = build_pool(vids)
    (d / "candidates.json").write_text(json.dumps(pool))
    tr = load_track(music)
    mw = choose_window(tr, a.length, a.from_start)
    if mw["duration"] < a.length - 2:
        print(f"note: track only allows {mw['duration']:.0f}s from there (asked {a.length:.0f}s); "
              "use --from-start or a longer track")
    bl = E.beat_len(mw)
    acc = accents(mw["file"], mw["start"], bl, mw["n_beats"])           # beat analyzer, before planning
    edl = plan(pool, mw, a.format, acc=acc, title=a.title)
    for line in autofix(edl, pool):                 # self-review: measured flags get fixed before you see it
        print("auto-fix:", line)
    save_run(d, edl)
    contact_sheet(edl, d / "contact_sheet.jpg")
    summary(d, edl)
    return d, edl


def cmd_swap(a):
    d, edl, pool = load_run()
    at = (*parse_at(a.at), a.name or "moment") if a.at else None
    changed = swap(edl, pool, a.n, a.more_energy, a.with_, at)
    save_run(d, edl)
    summary(d, edl, changed)


def cmd_set(a):
    d, edl, _ = load_run()
    changed = set_clip(edl, a.n, a.beats, a.speed, a.move, a.zoom, a.text, a.text_style, a.ramp, a.fx, a.text_ink, a.frame_y, a.absorb)
    save_run(d, edl)
    summary(d, edl, changed)


def cmd_insert(a):
    d, edl, _ = load_run()
    changed = insert(edl, a.n, moment(*parse_at(a.at), a.name or "moment"), a.beats)
    save_run(d, edl)
    summary(d, edl, changed)


def cmd_look(a):
    d, edl, _ = load_run()
    if a.name not in LOOKS:
        sys.exit(f"looks: {', '.join(LOOKS)}")
    edl["grade"]["look"] = a.name
    save_run(d, edl)
    print(f"look → {a.name} (all clips re-render on next render)")


def cmd_sync(a):
    d, edl, _ = load_run()
    save_run(d, edl)


def cmd_use(a):
    out = Path(C.OUTPUT)
    runs = sorted(p.name for p in out.iterdir() if p.is_dir() and (p / "edl.json").exists())
    if not a.run:
        cur = (out / "current").read_text().strip() if (out / "current").exists() else ""
        for r in runs[-15:]:
            print(("* " if r == cur else "  ") + r)
        return
    if a.run not in runs:
        sys.exit(f"no run {a.run}")
    (out / "current").write_text(a.run)
    print("current run:", a.run)
