"""Step 1 · know the footage: exercises, label, scan, sets."""
import warnings
from pathlib import Path

from spotter.analyse import labels as L
from spotter.analyse.exercises import recognize
from spotter.analyse.video import analyze_video
from spotter.cli.common import inputs, parse_at, resolve_source, run_dir, seconds
from spotter.core import config as C
from spotter.review.sheets import labeled_sheet, scan_video, sets_overview


def cmd_exercises(a):
    """Auto-recognise exercise sets in every video → output/auto_labels.json + one verification sheet."""
    warnings.filterwarnings("ignore")
    d = run_dir(new=not Path(C.OUTPUT, "current").exists())
    vids, _ = inputs()
    lib = L.library(L.load_manual())
    auto = []
    for v in vids:
        an, feats = analyze_video(v)
        auto += [dict(source=v, t0=s_["t0"], t1=s_["t1"], name=s_["name"], facing=s_["facing"], conf=s_["conf"],
                      auto=True) for s_ in recognize(an, feats, lib)]
    L.save_auto(auto)
    used = L.load(unknown=True)
    mm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
    rows = [f"{k:>2} {Path(e['source']).stem[-4:]} {mm(e['t0'])}-{mm(e['t1'])} {e['name'][:13]:<13} "
            f"{e.get('facing', 'manual')[:5]:<5} {'auto' if e.get('auto') else 'MANUAL'}" for k, e in enumerate(used, 1)]
    unk = sum(e["name"] == "unknown" for e in used)
    print(f"{len(auto)} sets detected · {len(used) - unk} usable · {unk} unknown (name them with `label`)"
          f" · learned from {len(set(lib.names))} labelled exercises")
    half = -(-len(rows) // 2)
    for x, y in zip(rows[:half], rows[half:] + [""]):
        print(f"{x:<46}{y}")
    print(labeled_sheet(used, d / "exercises.jpg"))


def cmd_label(a):
    """label 7127@185-310 "farmers carry" (times in seconds or M:SS)."""
    entries = L.add(L.load_manual(), *parse_at(a.range), a.name)
    print(f"{len(entries)} labels · " + ", ".join(sorted({e['name'] for e in entries})))


def cmd_scan(a):
    d = run_dir()
    vids, _ = inputs()
    src = resolve_source(a.video, vids)
    out, every = scan_video(src, d / f"scan_{Path(src).stem}.jpg", a.every,
                            start=seconds(a.start) if a.start else 0.0, end=seconds(a.end) if a.end else None)
    print(f"{out}  (every {every:.1f}s)")


def cmd_sets(a):
    d = run_dir()
    vids, _ = inputs()
    lib = L.library(L.load_manual())
    found = [(v, s_["t0"], s_["t1"]) for v in vids for s_ in recognize(*analyze_video(v), lib)]
    rows = [(f"s{k}", *r) for k, r in enumerate(found, 1)]
    out = sets_overview(rows, d / "sets.jpg")
    line = []
    for sid, v, t0, t1 in rows:
        line.append(f"{sid}:{Path(v).stem[-4:]}@{t0:.0f}-{t1:.0f}")
    for k in range(0, len(line), 6):
        print("  ".join(line[k:k + 6]))
    print(out)
