"""Movement-to-beat sync: every visible drive (fastest moment of a rep) should hit a beat, not just the cut.

Events come from the cached frame-accurate rep analysis (motion_*.json) when the clip sits in a labelled
range, else from peaks of frame-difference motion energy. The music side comes from the beat analyzer
(music.accents: kick/snare/accent strength per eighth). `optimize` nudges speed (±12%, invisible on gym
movement) and the in-point so drives land on the strongest real hits the clip can reach.
"""
import json
import numpy as np
from scipy.signal import find_peaks


ON, HALF = 0.045, 0.035          # tolerance (s): ≈ ±2.5 frames on a beat, ±2 on an eighth


def events(clip):
    from spotter.analyse.video import cache_dir
    src, out = clip["source"], []
    try:
        files = sorted(cache_dir(src).glob("motion_*.json"))
    except Exception:
        files = []
    for f in files:
        mo = json.loads(f.read_text())
        if mo["t0"] - 1 <= clip["peak"] <= mo["t1"] + 1:
            out += [r["drive"] for r in mo["reps"]]
    out = [t for t in out if clip["in"] - 1 <= t <= clip["out"] + 1]
    if out:
        ev = []
        for t in sorted(out):                       # overlapping label ranges → near-duplicate drives
            if not ev or t - ev[-1] > 0.25:
                ev.append(round(t, 3))
        return ev
    return flow_events(src, clip["in"] - 1.0, clip["out"] + 1.0)


def flow_events(src, t0, t1, fps=30):
    """No rep analysis (carry, ski-erg, …): accents = peaks of frame-difference motion energy, cached."""
    import subprocess

    from spotter.analyse.video import cache_dir
    from spotter.core.ff import QUIET
    t0 = max(0.0, t0)
    key = cache_dir(src) / f"flow_{t0:.2f}_{t1:.2f}.json"
    if key.exists():
        return json.loads(key.read_text())
    W, H = 96, 160
    raw = subprocess.run(["ffmpeg", *QUIET, "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", src, "-vf",
                          f"fps={fps},scale={W}:{H},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8)[: len(raw) // (W * H) * W * H].reshape(-1, H, W).astype(np.float32)
    ev = []
    if len(fr) > fps // 2:
        e = np.abs(np.diff(fr, axis=0)).mean((1, 2))
        e = np.convolve(e, np.ones(3) / 3, "same")
        pk, _ = find_peaks(e, distance=int(fps * 0.35), prominence=0.3 * (np.percentile(e, 95) - np.percentile(e, 5)))
        ev = [round(t0 + (i + 1) / fps, 3) for i in pk]
    key.write_text(json.dumps(ev))
    return ev


def to_out(clip, t):
    """Source time → seconds after the cut (forward part; ramps handled)."""
    d = t - clip["in"]
    if clip.get("ramp"):
        a, b, s = clip["ramp"]
        if d <= a:
            return d
        if d <= a + b:
            return a + (d - a) / s
        return a + b / s + (d - a - b)
    return d / clip["speed"]


def edl_accents(edl):
    """Beat-analyzer slots (eighths) for the edit's music window, cached."""
    from spotter.core.edl import beat_len
    from spotter.analyse.music import accents
    m, bl = edl["music"], beat_len(edl)
    return accents(m["file"], m["start"], bl, int(round(m["duration"] / bl)))


def score(clip, bl, ev=None, acc=None):
    """(hits, misses, mean error in beats, strength). A hit = drive within a frame or two of a beat/eighth;
    strength = sum of the music's hit weight at those slots (kick/snare/downbeat ≈ 1, quiet off-beat ≈ .3)."""
    ev = events(clip) if ev is None else ev
    span, t0 = clip["beats"] * bl, clip.get("timeline_start", 0.0)
    errs, strength = [], 0.0
    for t in ev:
        if clip["in"] <= t <= clip["out"]:
            o = to_out(clip, t)
            if 0.03 < o < span - 0.03:
                e = o / bl - round(o / bl)
                errs.append(e)
                slot = round(o / bl * 2)
                if abs(o - slot * bl / 2) <= (ON if slot % 2 == 0 else HALF):
                    if acc:
                        k = int(round((t0 + slot * bl / 2) / (bl / 2)))
                        strength += acc[k]["hit"] if 0 <= k < len(acc) else 0.5
                    else:
                        strength += 1.0 if slot % 2 == 0 else 0.7
    hits = sum(abs(e) * bl <= ON or abs(abs(e) - 0.5) * bl <= HALF for e in errs)
    return hits, len(errs) - hits, (float(np.mean(np.abs(errs))) if errs else 0.0), strength


def optimize(clip, bl, acc=None):
    """Re-time a clip so its drives sit on the beat. Returns True if it changed."""
    if clip.get("lock") or clip.get("ramp") or (clip.get("fx") or {}).get("rewind"):
        return False
    ev = events(clip)
    if not ev:
        return False
    from spotter.core.edl import forward_time
    T = forward_time(clip, bl)
    base_s, base_in = clip["speed"], clip["in"]
    lo, hi = clip["bounds"]
    if hi - lo < T * base_s * 0.9:
        lo, hi = clip["limit"]
    rep = clip.get("rep") or {}
    best, best_key = None, None
    pinned = bool(clip.get("pin_end"))              # editor's exact moment: nudge ≤0.15 s, no speed change
    if pinned:
        lo, hi = clip["limit"]
        lo, hi = max(lo, base_in - 0.15), min(hi, base_in + T * base_s + 0.15)
    for k in (range(0, 1) if pinned else range(-6, 7)):
        s = round(base_s * (1 + 0.02 * k), 4)
        dur = T * s
        for d in ev:
            for j in range(int(T / bl * 2) + 1):          # drive d on beat/eighth j/2 of the clip
                i = d - j * bl / 2 * s
                if i < lo or i + dur > hi or i < 0:
                    continue
                if rep and not (rep["start"] - 0.6 <= i <= rep["drive"]):   # keep the cut on the chosen rep
                    continue
                c = dict(clip, speed=s, **{"in": i, "out": i + dur})
                h, m, e, st = score(c, bl, ev, acc)
                key = (round(st - m * 0.4, 3), -abs(k) * 0.3 - abs(i - base_in), -e)
                if best_key is None or key > best_key:
                    best, best_key = (s, i, dur), key
    h, m, _, st = score(clip, bl, ev, acc)
    if best is None or best_key[0] <= round(st - m * 0.4, 3) + 0.05:
        return False
    s, i, dur = best
    clip["speed"], clip["in"], clip["out"] = s, round(i, 4), round(i + dur, 4)
    if pinned:
        clip["pin_end"] = clip["out"]               # keep the nudge through later re-timing
    return True


def apply(edl):
    from spotter.core.edl import beat_len
    bl = beat_len(edl)
    out, acc = [], edl_accents(edl)
    for n, c in enumerate(edl["clips"], 1):
        before = score(c, bl, acc=acc)
        if optimize(c, bl, acc):
            after = score(c, bl, acc=acc)
            out.append(f"sync {n}: on beat {before[0]}/{sum(before[:2])} → {after[0]}/{sum(after[:2])},"
                       f" hit strength {before[3]:.2f} → {after[3]:.2f}"
                       f" (speed {c['speed']:g}x)")
    return out
