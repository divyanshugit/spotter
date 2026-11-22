"""Editor-assigned exercise labels: named time ranges per video (output/labels.json).

Manual labels always win, guarantee candidates inside low-activity exercises (curls move only the
arms), let the planner enforce coverage, and teach recognition: each named range is an example.
"""
import json
from pathlib import Path

import numpy as np

from spotter.analyse.exercises import Library, windows
from spotter.analyse.reps import analyze_range
from spotter.analyse.video import analyze_video, cache_dir
from spotter.core import config as C
from spotter.plan.candidates import arrays, candidate_at

PATH = Path(C.OUTPUT) / "labels.json"


AUTO = Path(C.OUTPUT) / "auto_labels.json"


def load_manual():
    return json.loads(PATH.read_text()) if PATH.exists() else []


def library(manual):
    """Every manually named range → recognition examples (skips are not exercises).
    Only windows that contain a detected rep teach: a label range also holds rest, walking and
    fidgeting, which must not be learned as the exercise. Holds (no reps) use the whole range."""
    examples, repless = [], set()
    for e in manual:
        if e["name"] in ("skip", "-"):
            continue
        an, feats = analyze_video(e["source"])
        lo, hi = max(e["t0"], 0.5), min(e["t1"], an["meta"]["duration"] - 0.5)
        reps = analyze_range(e["source"], lo, hi, e["name"], an["meta"], cache_dir(e["source"]))["reps"] if hi - lo >= 2 else []
        if not reps:
            repless.add(e["name"])
        for w0, w1, f, _ in windows(an, feats, e["t0"], e["t1"]):
            if f is not None and (not reps or any(r["start"] < w1 and w0 < r["top"] for r in reps)):
                examples.append((e["name"], (e["source"], w0), f))
    return Library(examples, repless)


def load(unknown=False):
    """Manual labels + automatic ones that don't overlap them. Back-facing sets are dropped;
    "unknown" sets are only returned when asked (for the verification sheet), never planned."""
    manual = load_manual()
    auto = json.loads(AUTO.read_text()) if AUTO.exists() else []
    keep = [a for a in auto if not any(m["source"] == a["source"] and m["t0"] < a["t1"] and a["t0"] < m["t1"]
                                       for m in manual)]
    if C.SKIP_BACK:
        keep = [a for a in keep if a.get("facing") != "back"]
    # "skip" is a manual veto: it hides auto sets in its range and is itself never used
    return [m for m in manual if m["name"] != "skip"] + [a for a in keep if a["name"] != "rest"
                                                               and (unknown or a["name"] != "unknown")]


def save_auto(entries):
    AUTO.parent.mkdir(exist_ok=True)
    AUTO.write_text(json.dumps(entries, indent=1))


def add(entries, src, t0, t1, name):
    """Manual label (overrides auto labels in that range). name "-" just clears the range."""
    entries = [e for e in entries if not (e["source"] == src and e["t0"] < t1 and t0 < e["t1"])]
    if name != "-":                            # "-" just removes labels overlapping the range
        entries.append(dict(source=src, t0=float(t0), t1=float(t1), name=name))
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(json.dumps(sorted(entries, key=lambda e: (e["source"], e["t0"])), indent=1))
    return entries


def label_of(entries, src, t):
    return next((e["name"] for e in entries if e["source"] == src and e["t0"] <= t <= e["t1"]), None)


def range_candidates(an, feats, src, e):
    """One candidate per real rep (frame-accurate, from motion.py); falls back to 2 s sampling."""
    a, dur = arrays(an), an["meta"]["duration"]
    lo, hi = max(e["t0"], 0.5), min(e["t1"], dur - 0.5)
    if hi - lo < 2:
        return []
    mo = analyze_range(src, lo, hi, e["name"], an["meta"], cache_dir(src))
    out = []
    for r in mo["reps"]:
        c = candidate_at(an, a, feats, src, r["drive"], (e["t0"], e["t1"]), len(mo["reps"]), 0.8)
        if c["visibility"] < 0.4:
            continue
        c["rep"] = {k: round(float(r[k]), 3) for k in ("start", "drive", "top", "end", "grind", "peak_vel", "dur")}
        c["effort"] = round(max(c["effort"], 0.55 + 0.45 * r["grind"]), 3)      # a verified rep
        out.append(c)
    if out:
        return out
    return [candidate_at(an, a, feats, src, t, (e["t0"], e["t1"])) for t in np.arange(lo + 1.5, hi - 1.5, 2.0)]


def apply(cands, entries, data):
    """Tag exercises by label, add range candidates, keep only labelled footage when labels exist."""
    if not entries:
        return cands
    for e in entries:
        if e["source"] in data:
            rc = range_candidates(*data[e["source"]], e["source"], e)
            if not e.get("auto") and not any("rep" in c for c in rc):
                print(f"WARNING: no reps detected in {Path(e['source']).name} {e['t0']:.0f}-{e['t1']:.0f}s "
                      f"'{e['name']}' (wrong label or exercise name?) — using 2 s sampling")
            if any("rep" in c for c in rc):                  # real reps replace coarse guesses in the range
                cands = [c for c in cands if not (c["source"] == e["source"] and e["t0"] <= c["t"] <= e["t1"])]
                cands += rc
            else:
                have = [c["t"] for c in cands if c["source"] == e["source"]]
                cands += [c for c in rc if all(abs(c["t"] - h) > 1.5 for h in have)]
    out = []
    for c in cands:
        name = label_of(entries, c["source"], c["t"])
        if name:
            c["exercise"], c["labeled"] = name, True
            out.append(c)
    return out
