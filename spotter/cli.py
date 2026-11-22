"""Entry point: analyze | plan | render | preview | run | summary | candidates | sheet | swap | set.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from spotter.core import config as C
from spotter.core import edl as E
from spotter.core.ff import set_log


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
    from spotter.analyse.video import analyze_video, cache_dir
    from spotter.plan.candidates import finalize, must_candidate, propose
    allc, data = [], {}
    for v in vids:
        an, feats = analyze_video(v)
        cp = cache_dir(v) / "candidates_v5.json"
        cands = json.loads(cp.read_text()) if cp.exists() else propose(an, feats, v)
        cp.write_text(json.dumps(cands))
        allc += cands
        data[v] = (an, feats)
    from spotter.analyse import labels as L
    musts = [must_candidate(*data[v], v, t, allc) for v, t in notes_musts(vids)]
    entries = L.load()
    allc = L.apply(allc, entries, data)
    return finalize(allc, musts, top=C.TOP_CANDIDATES * (2 if entries else 1), keep_labels=bool(entries))


def music_track(path):
    from spotter.analyse.video import file_hash
    from spotter.analyse.music import analyze_track
    p = Path(C.CACHE) / f"music_{file_hash(path)}.json"
    if p.exists():
        return json.loads(p.read_text())
    p.parent.mkdir(exist_ok=True)
    tr = analyze_track(path)
    p.write_text(json.dumps(tr))
    return tr


def load_run():
    d = run_dir()
    return d, E.load(d / "edl.json"), json.loads((d / "candidates.json").read_text())


def save_run(d, edl, sync=True):
    from spotter.review.report import report
    if sync:                                        # every save: drives land on the beat, not just the cuts
        from spotter.plan.sync import apply
        for line in apply(edl):
            print(line)
    E.save(edl, d / "edl.json")
    report(edl, d / "report.md")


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
    bl = 60 / mu["bpm"]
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


def cmd_analyze(a):
    vids, music = inputs()
    run_dir(new=not Path(C.OUTPUT, "current").exists())
    pool = build_pool(vids)
    tr = music_track(music)
    print(f"{len(vids)} videos analyzed · {len(pool)} candidates · music {len(tr['beats'])} beats, drop @{tr['drop']:.1f}s")


def cmd_plan(a):
    from spotter.analyse.music import choose_window
    from spotter.plan.planner import plan
    from spotter.review.sheets import contact_sheet
    vids, music = inputs()
    d = run_dir(new=True)
    pool = build_pool(vids)
    (d / "candidates.json").write_text(json.dumps(pool))
    tr = music_track(music)
    mw = choose_window(tr, a.length, a.from_start)
    if mw["duration"] < a.length - 2:
        print(f"note: track only allows {mw['duration']:.0f}s from there (asked {a.length:.0f}s); "
              "use --from-start or a longer track")
    from spotter.analyse.music import accents
    bl = 60.0 / mw["bpm"]
    acc = accents(mw["file"], mw["start"], bl, mw["n_beats"])           # beat analyzer, before planning
    edl = plan(pool, mw, a.format, acc=acc, title=a.title)
    from spotter.plan.revise import autofix
    for line in autofix(edl, pool):                 # self-review: measured flags get fixed before you see it
        print("auto-fix:", line)
    save_run(d, edl)
    contact_sheet(edl, d / "contact_sheet.jpg")
    summary(d, edl)
    return d, edl


def cmd_render(a):
    from spotter.edit.render import render
    d, edl, _ = load_run()
    if getattr(a, "cut_offset", None) is not None:
        edl["cut_offset"] = a.cut_offset
        E.save(edl, d / "edl.json")
    probs = [p for p in E.problems(edl) if "exercise" not in p and "source" not in p]
    if probs:
        sys.exit("EDL invariants broken: " + "; ".join(probs))
    out, fresh = render(edl, d, final=a.final, only=a.clip)
    print(f"{out}  (re-rendered clips: {fresh or 'none'})")


def cmd_run(a):
    a.final, a.clip, a.cut_offset = False, None, None
    cmd_plan(a)
    cmd_render(a)


def cmd_summary(a):
    d, edl, _ = load_run()
    summary(d, edl)


def cmd_candidates(a):
    _, edl, pool = load_run()
    used = {c.get("cand") for c in edl["clips"]}
    free = sorted((c for c in pool if c["id"] not in used), key=lambda c: -c["score"])[:a.top]
    print(" id   source      t(s)   act  vis  eff  frm score exercise size")
    for c in free:
        print(f"{c['id']:>4} {Path(c['source']).stem[:10]:<10} {c['t']:7.1f} {c['activity']:.2f} {c['visibility']:.2f} "
              f"{c.get('effort', 0):.2f} {c.get('framing', 0):.2f} {c['score']:.2f}  {c.get('exercise')} {c.get('size', '')}{' MUST' if c.get('must') else ''}")


def cmd_sheet(a):
    from spotter.review.sheets import contact_sheet
    d, edl, _ = load_run()
    print(contact_sheet(edl, d / "contact_sheet.jpg", parse_range(a.clips)))


def cmd_swap(a):
    from spotter.plan.revise import swap
    d, edl, pool = load_run()
    at = None
    if a.at:
        vids, _ = inputs()
        src, _, rng = a.at.partition("@")
        sec = lambda x: sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":"))))
        t0, _, t1 = rng.partition("-")
        dur = __import__("spotter.render", fromlist=["meta"]).meta(resolve_source(src, vids))["duration"]
        end = dur + sec(t1) if t1.startswith("end") is False and sec(t1) < 0 else sec(t1)
        at = (resolve_source(src, vids), sec(t0), min(end, dur - 0.05), a.name or "moment")
    changed = swap(edl, pool, a.n, a.more_energy, a.with_, at)
    save_run(d, edl)
    summary(d, edl, changed)


def cmd_set(a):
    from spotter.plan.revise import set_clip
    d, edl, _ = load_run()
    changed = set_clip(edl, a.n, a.beats, a.speed, a.move, a.zoom, a.text, a.text_style, a.ramp, a.fx, a.text_ink, a.frame_y, a.absorb)
    save_run(d, edl)
    summary(d, edl, changed)


def cmd_beats(a):
    from spotter.analyse.music import beat_map
    from spotter.plan.sync import edl_accents
    _, edl, _ = load_run()
    m = edl["music"]
    print(f"{m['bpm']:.1f} BPM · drop at beat {m['drop_beat']} · K kick  S snare  X both  + accent  . quiet")
    cuts = {round(c["timeline_start"] / E.beat_len(edl)): c["id"] for c in edl["clips"]}
    for line in beat_map(edl_accents(edl)):
        print(line)
    print("cuts at beats: " + "  ".join(f"{b}→#{n}" for b, n in sorted(cuts.items())))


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


def cmd_story(a):
    from spotter.plan.story import lines
    _, edl, _ = load_run()
    if not edl.get("story"):
        print("no story map in this run (planned before the story step); re-plan to get one")
        return
    for line in lines(edl["story"], edl["clips"]):
        print(line)


def cmd_sync(a):
    d, edl, _ = load_run()
    save_run(d, edl)


def cmd_check(a):
    from spotter.review.measure import print_check
    _, edl, _ = load_run()
    print_check(edl)


def cmd_timeline(a):
    from spotter.review.sheets import timeline_png
    d, edl, _ = load_run()
    _, music = inputs()
    print(timeline_png(edl, d / "timeline.png", music_track(music)))


def cmd_strip(a):
    from spotter.review.sheets import strip_png
    d, edl, _ = load_run()
    print(strip_png(edl, a.n, d / f"strip_{a.n:02d}.jpg"))


def cmd_sets(a):
    from spotter.review.sheets import sets_overview
    d = run_dir()
    vids, _ = inputs()
    rows, out = sets_overview(vids, d / "sets.jpg")
    line = []
    for sid, v, t0, t1 in rows:
        line.append(f"{sid}:{Path(v).stem[-4:]}@{t0:.0f}-{t1:.0f}")
    for k in range(0, len(line), 6):
        print("  ".join(line[k:k + 6]))
    print(out)


def resolve_source(name, vids):
    hits = [v for v in vids if name.lower() in Path(v).name.lower()]
    if len(hits) != 1:
        sys.exit(f"source {name!r} matches {len(hits)} videos")
    return hits[0]


def cmd_label(a):
    """label 7127@185-310 "farmers carry" (times in seconds or M:SS)."""
    from spotter.analyse import labels as L
    vids, _ = inputs()
    src, _, rng = a.range.partition("@")
    t0, _, t1 = rng.partition("-")
    sec = lambda x: sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":"))))
    entries = L.add(L.load_manual(), resolve_source(src, vids), sec(t0), sec(t1), a.name)
    print(f"{len(entries)} labels · " + ", ".join(sorted({e['name'] for e in entries})))


def cmd_scan(a):
    from spotter.review.sheets import scan_video
    d = run_dir()
    vids, _ = inputs()
    src = resolve_source(a.video, vids)
    sec = lambda x: sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":")))) if x else None
    out, every = scan_video(src, d / f"scan_{Path(src).stem}.jpg", a.every, start=sec(a.start) or 0.0, end=sec(a.end))
    print(f"{out}  (every {every:.1f}s)")


def cmd_cuts(a):
    from spotter.review.sheets import cut_sheet
    d, edl, _ = load_run()
    vids = sorted(d.glob("montage-*.mp4")) or [d / "preview.mp4"]
    print(cut_sheet(edl, vids[-1], d / "cuts.jpg"))


def cmd_exercises(a):
    """Auto-recognise exercise sets in every video → output/auto_labels.json + one verification sheet."""
    import warnings


    from spotter.analyse import labels as L
    from spotter.analyse.video import analyze_video
    from spotter.review.sheets import labeled_sheet
    from spotter.analyse.exercises import recognize
    warnings.filterwarnings("ignore")
    d = run_dir(new=not Path(C.OUTPUT, "current").exists())
    vids, _ = inputs()
    auto = []
    for v in vids:
        an, feats = analyze_video(v)
        for s_ in recognize(an, feats):
            if s_["t1"] - s_["t0"] >= 6:
                auto.append(dict(source=v, t0=s_["t0"], t1=s_["t1"], name=s_["name"], facing=s_["facing"],
                                 conf=s_["conf"], auto=True))
    L.save_auto(auto)
    used = L.load()
    mm = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
    rows = [f"{k:>2} {Path(e['source']).stem[-4:]} {mm(e['t0'])}-{mm(e['t1'])} {e['name'][:13]:<13} "
            f"{e.get('facing', 'manual')[:5]:<5} {'auto' if e.get('auto') else 'MANUAL'}" for k, e in enumerate(used, 1)]
    print(f"{len(auto)} sets detected · {len(used)} usable (manual overrides, back-facing dropped)")
    half = -(-len(rows) // 2)
    for x, y in zip(rows[:half], rows[half:] + [""]):
        print(f"{x:<46}{y}")
    print(labeled_sheet(used, d / "exercises.jpg"))


def cmd_look(a):
    from spotter.edit.grade import LOOKS
    d, edl, _ = load_run()
    if a.name not in LOOKS:
        sys.exit(f"looks: {', '.join(LOOKS)}")
    edl["grade"]["look"] = a.name
    save_run(d, edl)
    print(f"look → {a.name} (all clips re-render on next render)")


def cmd_insert(a):
    from spotter.plan.revise import insert, moment
    d, edl, _ = load_run()
    vids, _ = inputs()
    src, _, rng = a.at.partition("@")
    sec = lambda x: sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":"))))
    t0, _, t1 = rng.partition("-")
    changed = insert(edl, a.n, moment(resolve_source(src, vids), sec(t0), sec(t1), a.name or "moment"), a.beats)
    save_run(d, edl)
    summary(d, edl, changed)


def main(argv=None):
    p = argparse.ArgumentParser(prog="spotter")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("analyze").set_defaults(f=cmd_analyze)
    for name, f in (("plan", cmd_plan), ("run", cmd_run)):
        s = sub.add_parser(name)
        s.add_argument("--length", type=parse_length, default=C.LENGTH, help="e.g. 45, 90s, 2m, 1:30")
        s.add_argument("--format", choices=list(C.SIZES), default=C.FORMAT)
        s.add_argument("--from-start", action="store_true", help="start the song from the beginning")
        s.add_argument("--title", default=None, help='"Kicker|Word/Payoff", e.g. "Here\'s to|Sunday/Slowburn"')
        s.set_defaults(f=f)
    for name in ("render", "preview"):
        s = sub.add_parser(name)
        s.add_argument("--final", action="store_true")
        s.add_argument("--clip", type=int)
        s.add_argument("--cut-offset", type=int, help="frames off the beat for every cut, e.g. -1")
        s.set_defaults(f=cmd_render)
    sub.add_parser("summary").set_defaults(f=cmd_summary)
    s = sub.add_parser("label", help='name an exercise range: label 7127@185-310 "farmers carry" ("-" removes)')
    s.add_argument("range")
    s.add_argument("name")
    s.set_defaults(f=cmd_label)
    s = sub.add_parser("scan", help="timestamped frame grid of one video")
    s.add_argument("video")
    s.add_argument("--every", type=float)
    s.add_argument("--start", help="M:SS")
    s.add_argument("--end", help="M:SS")
    s.set_defaults(f=cmd_scan)
    sub.add_parser("exercises", help="auto-detect exercise sets + verification sheet").set_defaults(f=cmd_exercises)
    s = sub.add_parser("look", help="finishing look: clean | film | moody | golden")
    s.add_argument("name")
    s.set_defaults(f=cmd_look)
    sub.add_parser("cuts", help="before|after frame pair for every cut").set_defaults(f=cmd_cuts)
    sub.add_parser("sets", help="thumbnail per detected set across all videos").set_defaults(f=cmd_sets)
    sub.add_parser("beats", help="beat analyzer: kick/snare map of the music window + cut points").set_defaults(f=cmd_beats)
    u = sub.add_parser("use", help="list runs / switch the current run")
    u.add_argument("run", nargs="?")
    u.set_defaults(f=cmd_use)
    sub.add_parser("story", help="story map: what each music moment needs vs the shot chosen").set_defaults(f=cmd_story)
    sub.add_parser("sync", help="re-time clips so every drive lands on a beat").set_defaults(f=cmd_sync)
    sub.add_parser("check", help="measured per-clip facts + flags").set_defaults(f=cmd_check)
    sub.add_parser("timeline", help="PNG: music energy vs cuts and effort").set_defaults(f=cmd_timeline)
    s = sub.add_parser("strip", help="6 frames of one clip with pose overlay")
    s.add_argument("n", type=int)
    s.set_defaults(f=cmd_strip)
    s = sub.add_parser("candidates")
    s.add_argument("--top", type=int, default=15)
    s.set_defaults(f=cmd_candidates)
    s = sub.add_parser("sheet")
    s.add_argument("--clips")
    s.set_defaults(f=cmd_sheet)
    s = sub.add_parser("swap")
    s.add_argument("n", type=int)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--more-energy", action="store_true")
    g.add_argument("--with", dest="with_")
    g.add_argument("--at", help="exact moment: VIDEO@M:SS-M:SS (e.g. 7127@12:27-12:30)")
    s.add_argument("--name", help="exercise name for an --at moment")
    s.set_defaults(f=cmd_swap)
    s = sub.add_parser("insert", help="insert an exact moment: insert 11 --at 7127@12:30.45-12:31.25 --beats 2")
    s.add_argument("n", type=int)
    s.add_argument("--at", required=True)
    s.add_argument("--beats", type=int, default=2)
    s.add_argument("--name")
    s.set_defaults(f=cmd_insert)
    s = sub.add_parser("set")
    s.add_argument("n", type=int)
    s.add_argument("--beats", type=int)
    s.add_argument("--speed", type=float)
    s.add_argument("--move", type=int, help="move clip to this position in the timeline")
    s.add_argument("--absorb", type=int, help="with --beats: which clip gives/takes the difference")
    s.add_argument("--zoom", type=float, help="punch-in, e.g. 1.3 (1 = full frame)")
    s.add_argument("--frame-y", type=float, help="vertical crop centre, 0..1 of the source (with --zoom > 1)")
    s.add_argument("--text", help='minimal overlay text; "" removes it')
    s.add_argument("--text-style", choices=["label", "title"], help="label = small lower-left, title = centred")
    s.add_argument("--text-ink", choices=["charcoal", "bone"], help="charcoal = dark, bone = warm light + shadow")
    s.add_argument("--fx", help='effects: "freeze=1" (beats), "rewind", "punch" (or punch=secs), "none"')
    s.add_argument("--ramp", type=lambda x: x.lower() in ("1", "on", "yes", "true"), help="speed ramp on|off")
    s.set_defaults(f=cmd_set)
    a = p.parse_args(argv)
    a.f(a)
