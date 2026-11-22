"""Shared CLI plumbing: the current run, inputs, and argument parsing helpers."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from spotter.analyse import labels as L
from spotter.analyse.video import analyze_video, cache_dir
from spotter.core import config as C
from spotter.core import edl as E
from spotter.core.ff import set_log
from spotter.plan.candidates import finalize, must_candidate, propose
from spotter.plan.sync import apply
from spotter.review.report import report


def run_dir(new=False):
    out = Path(C.OUTPUT)
    out.mkdir(exist_ok=True)
    cur = out / "current"
    if new:
        rid = time.strftime("%Y%m%d-%H%M%S")
        (out / rid).mkdir(exist_ok=True)
        cur.write_text(rid)
    elif not cur.exists():
        sys.exit("no run yet — run: python -m spotter plan")
    d = out / cur.read_text().strip()
    set_log(d / "ffmpeg.log")
    return d

def inputs():
    vids = sorted(p for p in Path(C.INPUT, "videos").rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".m4v"))
    music = sorted(p for p in Path(C.INPUT, "music").rglob("*") if p.suffix.lower() in (".mp3", ".wav", ".m4a", ".aac", ".flac"))
    if not vids or not music:
        sys.exit("need input/videos/*.mp4|mov and one track in input/music/")
    return [str(v) for v in vids], str(music[0])

def notes_musts(vids):
    p = Path(C.INPUT, "notes.md")
    if not p.exists():
        return []
    names = {Path(v).name.lower(): v for v in vids}
    out = []
    for m in re.finditer(r"(\d{1,2}):(\d{2})(?::(\d{2}))?\D{0,12}?([\w.\-]+\.(?:mov|mp4|m4v))", p.read_text(), re.I):
        a, b, c, name = m.groups()
        t = int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)
        if name.lower() in names:
            out.append((names[name.lower()], float(t)))
    return out

def build_pool(vids):
    allc, data = [], {}
    for v in vids:
        an, feats = analyze_video(v)
        cp = cache_dir(v) / "candidates_v5.json"
        cands = json.loads(cp.read_text()) if cp.exists() else propose(an, feats, v)
        cp.write_text(json.dumps(cands))
        allc += cands
        data[v] = (an, feats)
    musts = [must_candidate(*data[v], v, t, allc) for v, t in notes_musts(vids)]
    entries = L.load()
    allc = L.apply(allc, entries, data)
    return finalize(allc, musts, top=C.TOP_CANDIDATES * (2 if entries else 1), keep_labels=bool(entries))

def load_run():
    d = run_dir()
    return d, E.load(d / "edl.json"), json.loads((d / "candidates.json").read_text())

def save_run(d, edl, sync=True):
    if sync:                                        # every save: drives land on the beat, not just the cuts
        for line in apply(edl):
            print(line)
    E.save(edl, d / "edl.json")
    report(edl, d / "report.md")

def parse_length(s):
    """'60', '90s', '2m', '1:30' → seconds."""
    s = str(s).strip().lower()
    m = re.fullmatch(r"(\d+):(\d{1,2})", s)
    if m:
        v = int(m[1]) * 60 + int(m[2])
    elif re.fullmatch(r"\d+(\.\d+)?m(in)?", s):
        v = float(re.sub(r"m(in)?$", "", s)) * 60
    elif re.fullmatch(r"\d+(\.\d+)?s?", s):
        v = float(s.rstrip("s"))
    else:
        raise argparse.ArgumentTypeError(f"bad length {s!r}; use e.g. 45, 90s, 2m, 1:30")
    if v < 5:
        raise argparse.ArgumentTypeError("length must be at least 5 s")
    return v

def parse_range(s):
    if not s:
        return None
    ids = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        ids.update(range(int(a), int(b or a) + 1))
    return ids


def seconds(x: str) -> float:
    """'90', '1:30', '12:30.45' → seconds."""
    return sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":"))))


def resolve_source(name: str, vids: list[str]) -> str:
    hits = [v for v in vids if name.lower() in Path(v).name.lower()]
    if len(hits) != 1:
        sys.exit(f"source {name!r} matches {len(hits)} videos")
    return hits[0]


def parse_at(at: str) -> tuple[str, float, float]:
    """'7127@12:30.45-12:31.25' → (video path, t0, t1)."""
    src, _, rng = at.partition("@")
    t0, _, t1 = rng.partition("-")
    return resolve_source(src, inputs()[0]), seconds(t0), seconds(t1)
