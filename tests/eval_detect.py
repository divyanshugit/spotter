"""Detection harness: sets, names, facing, reps and drives vs tests/detect_truth.json + synthetic lifts.

Pure and cache-only (reads the per-video analysis and motion caches). ≤30 lines of output.
    uv run python tests/eval_detect.py [--json PATH]
"""
import glob
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from spotter.analyse import exercises as X
from spotter.analyse import labels as L
from spotter.analyse import pose as A
from spotter.analyse import reps as R
from spotter.analyse.video import analyze_video, cache_dir

warnings.filterwarnings("ignore")
TRUTH = json.loads((Path(__file__).parent / "detect_truth.json").read_text())
OUT, ROWS = {}, []


def src(stem):
    return glob.glob(f"input/videos/**/{stem}.MOV", recursive=True)[0]


def fam(name):
    return "deadlift" if name.startswith("deadlift") else name


def row(metric, value, target, ok):
    OUT[metric] = value
    ROWS.append(f"{metric:<26}{value!s:<28}{target:<16}{'PASS' if ok else 'FAIL'}")


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


# ---------- synthetic lifts: 3D stick figure → MediaPipe-like landmarks ----------
#  per exercise: {param: (u=0, u=1)}, rep period (s), concentric when u falls (True) or rises (False)
MOVES = {
    "squat": (dict(p=(10, 45), a=(0, 80), k=(0, 110), f=(0, 80)), 3.0, True),
    "press": (dict(f=(60, 175), e=(120, 5)), 2.5, False),
    "pull-up": (dict(f=(175, 150), e=(5, 130), lift=(0, 0.35)), 3.0, False),
    "lunge": (dict(a=(0, 70), k=(0, 90), b=(0, -30), kb=(0, 90)), 3.0, True),
    "swing": (dict(p=(0, 70), k=(0, 20), f=(90, 50)), 1.6, True),
    "burpee": (dict(p=(0, 85), a=(0, -80), b=(0, -80), f=(0, 85)), 4.0, True),
    "plank": (dict(p=(90, 90), a=(-90, -90), b=(-90, -90), f=(90, 90)), 0, True),
    "wall-sit": (dict(a=(90, 90), b=(90, 90), k=(90, 90), kb=(90, 90)), 0, True),
    "carry": (dict(), 0, True),
}


def _schedule(T, dur, rng, down):
    """u(t) for irregular reps + exact drive times (fastest instant of the concentric phase)."""
    t, ts, us, drives = 0.5, [0.0, 0.5], [0.0, 0.0], []
    while t < dur - T * 1.3:
        P = T * rng.uniform(0.8, 1.2)
        ecc, con = 0.5 * P, 0.35 * P              # then a 15% pause
        ts += [t + ecc, t + ecc + con, t + P]
        us += [1.0, 0.0, 0.0]
        drives.append(t + ecc + con / 2 if down else t + ecc / 2)
        t += P
    return np.array(ts + [dur]), np.array(us + [0.0]), np.array(drives)


def synth(name, yaw=0, fps=30, dur=30.0, seed=0):
    """→ (lm (N,33,3) normalised x,y,vis with 5% dropout, drive times s)."""
    pr, T, down = MOVES[name]
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fps)) / fps
    if T:
        kt, ku, drives = _schedule(T, dur, rng, down)
        u = np.interp(t, kt, ku)
        u = (1 - np.cos(np.pi * u)) / 2
    else:
        u, drives = np.zeros_like(t), np.array([])
    g = {k: np.radians(np.interp(u, [0, 1], v)) if k != "lift" else np.interp(u, [0, 1], v) for k, v in pr.items()}
    z = np.zeros_like(t)
    p, f, e = g.get("p", z), g.get("f", z), g.get("e", z)
    if name == "carry":                                         # walking with weights at the sides
        a, b = np.radians(20) * np.sin(2 * np.pi * t / 1.1), -np.radians(20) * np.sin(2 * np.pi * t / 1.1)
        k = kb = np.radians(15) * (1 + np.sin(2 * np.pi * t / 1.1)) / 2
    else:
        a, b = g.get("a", z), g.get("b", g.get("a", z))
        k, kb = g.get("k", z), g.get("kb", g.get("k", z))
    if name == "lunge":                                         # alternate the working leg each rep
        rep = np.searchsorted(drives, t) % 2 == 1
        a, b, k, kb = np.where(rep, b, a), np.where(rep, a, b), np.where(rep, kb, k), np.where(rep, k, kb)
    d = lambda phi: np.stack([z, -np.cos(phi), np.sin(phi)], 1)      # unit vector, angle from straight down
    H = np.stack([z, z, 0.3 * t * (name == "carry")], 1)       # a carry walks toward where it faces
    S = H + 0.5 * np.stack([z, np.cos(p), np.sin(p)], 1)
    J = {}
    for side, s, th, kn in ((1, 0, a, k), (-1, 1, b, kb)):
        off = np.array([side, 0, 0.0])
        J[23 + s] = H + 0.1 * off
        J[25 + s] = J[23 + s] + 0.45 * d(th)
        J[27 + s] = J[25 + s] + 0.45 * d(th - kn)
        J[11 + s] = S + 0.18 * off
        J[13 + s] = J[11 + s] + 0.3 * d(-p + f)
        J[15 + s] = J[13 + s] + 0.28 * d(-p + f + e)
    J[0] = S + 0.25 * np.stack([z, np.cos(p), np.sin(p)], 1)
    W = np.stack([J.get(i, J[0]) for i in range(33)], 1)
    W[:, :, 1] -= W[:, :, 1].min(1, keepdims=True) if name != "pull-up" else -g["lift"][:, None]
    if len(drives):                                             # true drive: the lift point rises fastest
        up = np.gradient(W[:, [11, 12, 15, 16], 1].mean(1))
        drives = np.array([t[i0 + np.argmax(up[i0:i0 + int(0.3 * T * fps) * 2 + 1])]
                           for i0 in (np.searchsorted(t, drives) - int(0.3 * T * fps)).clip(0)])
    c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    x, depth = W[:, :, 0] * c + W[:, :, 2] * s_, W[:, :, 2] * c - W[:, :, 0] * s_
    k = 0.3 * 4 / (4 - depth)                                 # perspective: nearer looks bigger
    lm = np.stack([0.5 + k * (x - x[:1].mean()), 0.85 - k * W[:, :, 1], np.full(x.shape, 0.9)], 2)
    lm[:, :, :2] += rng.normal(0, 0.003, lm[:, :, :2].shape)
    lm[rng.random(len(t)) < 0.05, :, :2] = np.nan
    return lm.astype(np.float32), drives


def track(P, V, fps):
    """Rep segmenter under test → list of reps (frame indices)."""
    if hasattr(R, "track"):
        return R.track(P, V, fps)
    kind, sig, _ = R.choose_signal(P, V, fps)
    return [] if kind == "hold" else R.segment(R.orient(sig, P, fps), fps)[0]


def pix(lm):
    return lm[:, :, :2].astype(float) * 480, np.where(np.isfinite(lm[:, :, 0]), lm[:, :, 2], 0.0)


def an_of(lm, fps):
    an = A.series(lm, fps)
    an.update(sample_fps=fps, n=len(lm))
    return an, A.pose_features(lm)


def pose10(an, F, t0, t1):
    """10 fps cached pose (torso units around the hip) → a 33-landmark array for the rep segmenter."""
    i0, i1 = int(t0 * 10), int(t1 * 10)
    P = np.full((i1 - i0, 33, 2), np.nan)
    P[:, A.FEAT] = F[i0:i1].reshape(-1, 12, 2)
    P[:, :, 1] += np.asarray(an["hip_y"][i0:i1])[:, None]
    return P * 100, np.where(np.isfinite(P[:, :, 0]), 1.0, 0.0)


def match(a, b, tol):
    """|a_i − nearest b| for each a with a partner within tol."""
    b = np.asarray(b)
    return [float(np.min(np.abs(b - x))) for x in a if len(b) and np.min(np.abs(b - x)) <= tol]


def win_names(lib, wins):
    return [(fam(lib.name(f)[0]), face) for _, _, f, face in wins if f is not None]


def majority(names):
    return Counter(names).most_common(1)[0][0] if names else "none"


def main():
    t_start = time.time()
    vids = sorted({s["source"] for s in TRUTH["sets"] + TRUTH["rest"]})
    data = {v: analyze_video(src(v), log=lambda *_: None) for v in vids}
    t0 = time.time()
    lib = L.library(L.load_manual())
    det = {v: [s for s in X.recognize(*data[v], lib) if s["name"] != "rest"] for v in vids}
    speed = time.time() - t0
    sets = TRUTH["sets"]
    # --- sets
    ious, frag, bnd, worst = [], [], [], []
    for s in sets:
        d = [x for x in det[s["source"]] if overlap(s["t0"], s["t1"], x["t0"], x["t1"]) > 1.0]
        frag.append(len(d))
        iou = [(overlap(s["t0"], s["t1"], x["t0"], x["t1"]) / (max(s["t1"], x["t1"]) - min(s["t0"], x["t0"])), x) for x in d]
        best = max(iou, key=lambda q: q[0]) if iou else (0.0, None)
        ious.append(best[0])
        if best[0] >= 0.5:
            bnd += [abs(best[1]["t0"] - s["t0"]), abs(best[1]["t1"] - s["t1"])]
        worst.append((len(d) + (best[0] < 0.5) * 5, f"{s['source'][-4:]}@{s['t0']:.0f}: {len(d)} sets, IoU {best[0]:.2f}"))
    row("set recall", f"{np.mean(np.array(ious) >= 0.5):.0%}", "100%", min(ious) >= 0.5)
    row("fragmentation", f"{np.mean(frag):.2f} (max {max(frag)})", "1.0", max(frag) == 1)
    bm = (np.median(bnd), max(bnd)) if bnd else (99, 99)
    row("boundary err s", f"med {bm[0]:.1f} max {bm[1]:.1f}", "≤1.0 / ≤2.5", bm[0] <= 1 and bm[1] <= 2.5)
    fn = fu = 0
    for r in TRUTH["rest"]:
        for x in det[r["source"]]:
            if overlap(r["t0"], r["t1"], x["t0"], x["t1"]) > min(2.0, 0.5 * (x["t1"] - x["t0"])):
                fu += x["name"] == "unknown"
                fn += x["name"] != "unknown"
    row("false sets", f"{fn} named {fu} unknown", "0 / 0", fn + fu == 0)
    # --- naming: half-set holdout, family level
    def wins(s, a=None, b=None):
        an, F = data[s["source"]]
        return X.windows(an, F, s["t0"] if a is None else a, s["t1"] if b is None else b)
    known = [s for s in sets if s["family"] and s["t1"] - s["t0"] >= 8]
    halves = [[(s, s["t0"], (s["t0"] + s["t1"]) / 2), (s, (s["t0"] + s["t1"]) / 2, s["t1"])] for s in known]
    sok, wok, conf = [], [], Counter()
    for k in (0, 1):
        lb = X.Library([(s["family"], (s["source"], a), f) for h in halves for s, a, b in [h[k]]
                        for _, _, f, _ in wins(s, a, b) if f is not None])
        for h in halves:
            s, a, b = h[1 - k]
            names = [n for n, _ in win_names(lb, wins(s, a, b))]
            wok += [n == s["family"] for n in names]
            sok.append(majority(names) == s["family"])
            conf.update(f"{s['family']}→{n}" for n in names if n != s["family"])
    row("naming sets/windows", f"{np.mean(sok):.0%} / {np.mean(wok):.0%}", "100% / ≥97%", all(sok) and np.mean(wok) >= .97)
    # --- unknown rejection: drop a family, and synthetic unseen exercises
    fams = sorted({s["family"] for s in sets if s["family"]})
    full = lambda keep: X.Library([(s["family"], (s["source"], s["t0"]), f) for s in sets if s["family"] in keep
                                   for _, _, f, _ in wins(s) if f is not None])
    unk, wrong = [], 0
    for fm in fams:
        lb = full(set(fams) - {fm})
        for s in [s for s in sets if s["family"] == fm]:
            m = majority([n for n, _ in win_names(lb, wins(s))])
            unk.append(m == "unknown")
            wrong += m not in ("unknown", "none")
    lb = full(set(fams))
    syn_unk = []
    for nm in MOVES:
        for yaw in (0, 45, 90):
            an, F = an_of(synth(nm, yaw, 10)[0], 10)
            syn_unk.append(majority([n for n, _ in win_names(lb, X.windows(an, F))]) in ("unknown", "rest"))
    row("unknown: drop family", f"{np.mean(unk):.0%} wrong {wrong}", "≥90%, 0 wrong", np.mean(unk) >= .9 and wrong == 0)
    row("unknown: synthetic", f"{np.mean(syn_unk):.0%}", "≥90%", np.mean(syn_unk) >= .9)
    # --- facing
    face = [majority([fc for _, _, f, fc in wins(s) if f is not None]) == s["facing"] for s in sets]
    row("facing", f"{np.mean(face):.0%}", "100%", all(face))
    # --- rep counts from the cached frame-accurate motion of the labelled range
    errs, rowing = [], None
    for s in [s for s in sets if s["reps"] is not None]:
        mo = [json.loads(p.read_text()) for p in cache_dir(src(s["source"])).glob("motion_*.json")]
        mo = [m for m in mo if m.get("v") == R.VERSION and overlap(m["t0"], m["t1"], s["t0"], s["t1"]) > 0]
        if not mo:
            errs.append(99)
            continue
        m = max(mo, key=lambda m: overlap(m["t0"], m["t1"], s["t0"], s["t1"]))
        n = sum(s["t0"] - 1 <= r["drive"] <= s["t1"] + 1 for r in m["reps"])
        if s["family"] == "rowing":
            rowing = abs(n - s["reps"]) / s["reps"]
        else:
            errs.append(n - s["reps"])
        worst.append((abs(n - s["reps"]), f"{s['source'][-4:]}@{s['t0']:.0f} {s['family']}: {n} reps vs {s['reps']}"))
    ex = np.mean([e == 0 for e in errs])
    row("rep count", f"exact {ex:.0%} max {max(map(abs, errs))} row {rowing:.1%}", "≥90%, ≤1, ≤2%",
        ex >= .9 and max(map(abs, errs)) <= 1 and rowing is not None and rowing <= .02)
    # --- drive timing (synthetic, 30 fps) and holds
    fe, holds = [], 0
    for nm in MOVES:
        for yaw in (0, 45, 90):
            lm, drv = synth(nm, yaw, 30, seed=yaw)
            reps = track(*pix(lm), 30)
            if not len(drv):
                holds += len(reps)
                continue
            fe += [x * 30 for x in match(drv, [r["drive"] / 30 for r in reps], 0.6)]
            miss = len(drv) - len(match(drv, [r["drive"] / 30 for r in reps], 0.6))
            worst.append((miss / 3, f"synthetic {nm}@{yaw}: {len(reps)} reps vs {len(drv)}"))
    fe = np.array(fe) if fe else np.array([99])
    row("drive timing frames", f"med {np.median(fe):.1f} p95 {np.percentile(fe, 95):.1f}", "≤1 / ≤3",
        np.median(fe) <= 1 and np.percentile(fe, 95) <= 3)
    # --- drive stability on real sets: trim ±2 s (10 fps), and 10 fps vs the full-fps motion cache
    trim, vs = [], []
    for s in [s for s in sets if s["reps"] and s["reps"] >= 3]:
        an, F = data[s["source"]]
        a, b = max(0, s["t0"] - 2), s["t1"] + 2
        d1 = [a + r["drive"] / 10 for r in track(*pose10(an, F, a, b), 10)]
        d2 = [s["t0"] + r["drive"] / 10 for r in track(*pose10(an, F, s["t0"], s["t1"]), 10)]
        trim += match([x for x in d2 if s["t0"] + 1 < x < s["t1"] - 1], d1, 0.5)
        mo = [json.loads(p.read_text()) for p in cache_dir(src(s["source"])).glob("motion_*.json")]
        mo = [m for m in mo if m.get("v") == R.VERSION and overlap(m["t0"], m["t1"], s["t0"], s["t1"]) > 0]
        if mo:
            m = max(mo, key=lambda m: overlap(m["t0"], m["t1"], s["t0"], s["t1"]))
            vs += match([r["drive"] for r in m["reps"]], d1, 0.5)
    p90 = lambda x: np.percentile(x, 90) if x else 99
    row("drive stab trim/10v30 s", f"{p90(trim):.2f} / {p90(vs):.2f}", "≤0.15 / ≤0.15", p90(trim) <= .15 and p90(vs) <= .15)
    row("holds/carry reps", f"{holds}", "0", holds == 0)
    # --- one-shot cross-view: learn every synthetic exercise once at yaw 0, name it at 45°/90°
    lb = X.Library([(nm, (nm, 0), f) for nm in MOVES for _, _, f, _ in X.windows(*an_of(synth(nm, 0, 10)[0], 10))
                    if f is not None])
    cv = [lb.name(f)[0] == nm for nm in MOVES for yaw in (45, 90)
          for _, _, f, _ in X.windows(*an_of(synth(nm, yaw, 10, seed=7)[0], 10)) if f is not None]
    dl = [s for s in sets if s["family"] == "deadlift"]
    lb = X.Library([(s["family"], (s["source"], s["t0"]), f) for s in sets if s["family"] and
                    (s["family"] != "deadlift" or s["source"] == "IMG_7125") for _, _, f, _ in wins(s) if f is not None])
    rv = [n == "deadlift" for s in dl if s["source"] != "IMG_7125" for n, _ in win_names(lb, wins(s))]
    row("cross-view syn/real", f"{np.mean(cv):.0%} / {np.mean(rv):.0%}", "≥90% / ≥90%", np.mean(cv) >= .9 and np.mean(rv) >= .9)
    row("speed s (recognize)", f"{speed:.1f}", "<5", speed < 5)
    print(f"{'metric':<26}{'value':<28}{'target':<16}")
    print("\n".join(ROWS))
    print("confusion:", ", ".join(f"{k} {v}" for k, v in conf.most_common(5)) or "none")
    print("worst:", " | ".join(w for _, w in sorted(worst, key=lambda w: -w[0])[:4]))
    print(f"{sum(r.endswith('PASS') for r in ROWS)}/{len(ROWS)} pass · {time.time() - t_start:.0f}s")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(OUT, indent=1, default=str))


if __name__ == "__main__":
    main()
