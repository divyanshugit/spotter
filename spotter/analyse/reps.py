"""Rep analysis for any exercise: one movement signal, the same at 10 fps and at full frame rate.

The movement is the first principal component of the body's joint coordinates (torso units, slow
drift removed): whatever moves together most is the exercise, so no per-exercise table is needed.
Squats, presses, pull-ups, curls and the rowing machine work the same way. Periodicity is the
autocorrelation peak after its first zero crossing, which also gives the rep period.

Each rep is split into start → drive → top. The drive is the concentric phase: the one that lifts
the body or the load (shoulders and wrists rising), or the faster phase for horizontal movement.
A range that doesn't repeat has reps only for full down-up excursions of the lift point (a heavy
single); otherwise it's a hold or a carry: no reps. Grind = a slower drive than the set's median.
"""
import json

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from spotter.analyse.pose import FEAT, interp_nan, smooth
from spotter.analyse.video import model_path
from spotter.core.ff import decode

WIDTH = 480
VERSION = 4                 # bump when segmentation changes → motion caches recompute (pose is kept)
REPEATS = 0.3               # periodicity at or above this → a repeating movement
SINGLE = 0.5                # a non-repeating rep must move the lift point this many torso lengths
LIFT_MIN = 0.2              # reps move the lift point this far (torsos, median over the set); walking doesn't


def _decode_pose(src, t0, t1, meta):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    h = int(round(WIDTH * meta["height"] / meta["width"] / 2)) * 2
    fps = meta["fps"] or 30
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    pts, vis = [], []
    with vision.PoseLandmarker.create_from_options(opts) as pl:
        for i, fr in enumerate(decode(src, WIDTH, h, pix="rgb24", ss=t0, t=t1 - t0)):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr))
            r = pl.detect_for_video(img, int(i * 1000 / fps))
            if r.pose_landmarks:
                L = r.pose_landmarks[0]
                pts.append([(q.x * WIDTH, q.y * h) for q in L])
                vis.append([q.visibility for q in L])
            else:
                pts.append([(np.nan, np.nan)] * 33)
                vis.append([0.0] * 33)
    return np.array(pts, float), np.array(vis, float), fps


def _torso_units(P, V):
    """Joint coordinates in torso lengths, low-confidence points filled from their neighbours."""
    Q = np.where((V > 0.3)[:, :, None], P, np.nan)[:, FEAT]
    torso = np.nanmedian(np.linalg.norm(Q[:, [0, 1]].mean(1) - Q[:, [6, 7]].mean(1), axis=1))
    torso = torso if np.isfinite(torso) and torso > 0 else 1.0
    return interp_nan(Q.reshape(len(Q), -1) / torso)


def movement(P, V, fps):
    """(PC1 movement signal with slow drift removed, lift signal), both in torso lengths."""
    Q = _torso_units(P, V)
    lift = -Q.reshape(len(Q), 12, 2)[:, [0, 1, 4, 5], 1].mean(1)          # shoulders + wrists up
    Q = Q - np.column_stack([smooth(q, 8 * fps) for q in Q.T])
    u, s, _ = np.linalg.svd(Q - Q.mean(0), full_matrices=False)
    return u[:, 0] * s[0] / np.sqrt(len(Q)), lift - lift.mean()


def periodicity(sig, fps):
    """(0..1 how cleanly it repeats, period in frames): autocorr peak after the first zero crossing."""
    x = np.asarray(sig, float)
    if len(x) < 2 * fps or x.std() < 1e-6:
        return 0.0, 0
    x = (x - x.mean()) / x.std()
    ac = np.correlate(x, x, "full")[len(x) - 1:] / len(x)
    neg = np.flatnonzero(ac < 0)
    hi = min(int(10 * fps), len(ac) - 1)
    if not len(neg) or neg[0] >= hi:
        return 0.0, 0
    lag = neg[0] + int(np.argmax(ac[neg[0]:hi]))
    return float(max(ac[lag], 0.0)), int(lag)


def orient(sig, lift, fps, period):
    """Flip the signal so that rising = the drive: the lift point goes up. Horizontal movement
    (no clear link to height) → the faster phase is the drive."""
    d_sig, d_lift = np.gradient(sig), np.gradient(lift)
    if np.std(d_sig) > 0 and np.std(d_lift) > 0:
        r = float(np.corrcoef(d_sig, d_lift)[0, 1])
        if abs(r) > 0.25:
            return sig if r > 0 else -sig
    med = lambda reps: np.median([x["peak_vel"] for x in reps]) if reps else 0.0
    return sig if med(segment(sig, fps, period)) >= med(segment(-sig, fps, period)) else -sig


def segment(sig, fps, period, floor=0.0):
    """Reps (frame indices) of a signal that rises on the drive: start / drive (fastest frame) / top / end.
    Peaks are ≥ half a period apart and prominent against the local (≈4-period) amplitude."""
    if len(sig) < fps:
        return []
    s = savgol_filter(sig, max(5, int(fps * 0.25) | 1), 2) if len(sig) > max(5, int(fps * 0.25) | 1) else sig
    vel = np.gradient(s) * fps
    span = int(max(4 * period, 2 * fps))
    local = np.array([np.ptp(s[max(0, i - span // 2):i + span // 2 + 1]) for i in range(len(s))])
    dist = max(1, int(0.5 * period)) if period else int(fps)

    def peaks(x):                                                # range edges count: a set may start or end mid-rep
        pk, pr = find_peaks(np.r_[x.min(), x, x.min()], distance=dist, prominence=0)
        pk = np.clip(pk - 1, 0, len(x) - 1)
        return list(pk[pr["prominences"] >= np.maximum(0.35 * local[pk], floor)])
    lows, highs = peaks(-s), np.array(peaks(s), int)
    if len(highs) and lows and highs[-1] > lows[-1]:
        lows.append(len(s) - 1)
    reps = []
    for a, b in zip(lows, lows[1:]):
        tops = highs[(highs > a) & (highs < b)]
        if not len(tops):
            continue
        top = int(tops[0])
        drive = a + _crest(vel[a:top + 1])
        thr = 0.25 * vel[drive]
        start = a + int(np.argmax(vel[a:drive + 1] > thr))
        reps.append(dict(start=start, drive=drive, top=top, end=int(b), rom=float(s[top] - s[a]),
                         dur=(top - a) / fps, peak_vel=float(vel[drive])))
    return reps


def _crest(v):
    """Centre of a velocity peak (the part above 70% of its maximum): steadier than the noisy argmax."""
    w = np.clip(v - 0.7 * v.max(), 0, None)
    return int(round(float((w * np.arange(len(v))).sum() / (w.sum() + 1e-12))))


def track(P, V, fps):
    """Pose (N, 33, 2) + visibility (N, 33) → reps (frame indices) with a grind score each."""
    if len(P) < 2 * fps:
        return []
    sig, lift = movement(P, V, fps)
    rep, period = periodicity(sig, fps)
    if rep >= REPEATS:
        reps = segment(orient(sig, lift, fps, period), fps, period)
    else:                                                        # heavy single(s): full excursions only
        reps = segment(lift, fps, 0, floor=SINGLE)
    if reps and np.median([np.ptp(lift[r["start"]:r["end"] + 1]) for r in reps]) < LIFT_MIN:
        return []                                                # steps of a walk or a carry, not reps
    up = np.gradient(savgol_filter(lift, max(5, int(fps * 0.25) | 1), 2))
    for r in reps:                                               # the drive: where the lift point rises fastest
        if lift[r["top"]] - lift[r["start"]] > LIFT_MIN / 2:
            r["drive"] = r["start"] + _crest(up[r["start"]:r["top"] + 1])
    if reps:                                                     # grind: slower concentric than usual = hard rep
        med = np.median([r["dur"] for r in reps])
        for r in reps:
            r["grind"] = float(np.clip((r["dur"] / max(med, 1e-3) - 0.9) / 0.6, 0, 1))
    return reps


def analyze_range(src, t0, t1, name, meta, cache_dir):
    """Cached per labelled range: reps in absolute seconds. Full-frame-rate pose is cached separately,
    so a new segmentation VERSION never decodes the video again."""
    stem = f"{name.replace(' ', '_')}_{t0:.1f}_{t1:.1f}"
    key, pose = cache_dir / f"motion_{stem}.json", cache_dir / f"pose_{stem}_{WIDTH}.npz"
    if key.exists():
        out = json.loads(key.read_text())
        if (out.get("width"), out.get("v")) == (WIDTH, VERSION):
            return out
    if pose.exists():
        z = np.load(pose)
        P, V, fps = z["P"], z["V"], float(z["fps"])
    else:
        P, V, fps = _decode_pose(src, t0, t1, meta)
        np.savez_compressed(pose, P=P.astype(np.float32), V=V.astype(np.float16), fps=fps)
    out = dict(v=VERSION, width=WIDTH, src=src, t0=t0, t1=t1, name=name, fps=fps,
               reps=[{k: (t0 + v / fps if k in ("start", "drive", "top", "end") else v) for k, v in r.items()}
                     for r in track(P, V, fps)])
    key.write_text(json.dumps(out))
    return out
