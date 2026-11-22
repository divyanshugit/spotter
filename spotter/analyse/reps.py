"""Frame-accurate rep analysis for any exercise (side effects: decode + pose, cached).

Pose runs on every frame of a labelled range. Seven body signals are measured: hip, knee, elbow and
shoulder angles, and hip, wrist and shoulder height. The one that repeats most cleanly is the
movement, so no per-exercise table is needed. Squats, presses, pull-ups, swings and the ski-erg work
the same way as deadlifts. Nothing repeating → a hold (plank, wall sit): no reps.

Each rep is split into start → drive → top. The drive is the concentric phase: the one that lifts
the body or the load against gravity (shoulders and wrists rising), or the faster phase for
horizontal movement such as the rowing machine. Grind = a slower drive than the set's median.
"""
import json

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from spotter.analyse.video import model_path
from spotter.core.ff import decode

JOINTS = {  # name: (a, b, c) → angle at b, both sides
    "hip": [(11, 23, 25), (12, 24, 26)],
    "knee": [(23, 25, 27), (24, 26, 28)],
    "elbow": [(11, 13, 15), (12, 14, 16)],
    "shoulder": [(13, 11, 23), (14, 12, 24)],
}
HEIGHTS = {"hipy": (23, 24), "wristy": (15, 16), "shouldery": (11, 12)}   # landmark pairs, height in torsos
HOLD_BELOW = 0.5            # a signal repeats when its periodicity reaches this; none do → a hold


WIDTH = 480
VERSION = 3                 # bump when segmentation changes → motion caches recompute


def _angle(P, a, b, c):
    v1, v2 = P[:, a] - P[:, b], P[:, c] - P[:, b]
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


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


def _fill(x):
    x = np.asarray(x, float)
    m = np.isnan(x)
    if m.all():
        return np.zeros_like(x)
    if m.any():
        idx = np.arange(len(x))
        x[m] = np.interp(idx[m], idx[~m], x[~m])
    return x


def signal(P, V, kind):
    """Movement signal (degrees, or height in torso lengths × 100) + its per-frame confidence."""
    if kind in HEIGHTS:
        a, b = HEIGHTS[kind]
        torso = np.nanmedian(np.linalg.norm(P[:, [11, 12]].mean(1) - P[:, [23, 24]].mean(1), axis=1)) + 1e-6
        return _fill(-P[:, [a, b], 1].mean(1) / torso * 100), V[:, [a, b]].mean(1)
    sides = []
    for a, b, c in JOINTS[kind]:
        conf = V[:, [a, b, c]].min(1)
        sides.append((conf.mean(), _angle(P, a, b, c), conf))
    _, ang, conf = max(sides, key=lambda s: s[0])                # the side the camera sees best
    ang = np.where(conf > 0.3, ang, np.nan)
    return _fill(ang), conf


def periodicity(sig, fps):
    """0..1: how cleanly the signal repeats (autocorrelation peak at a 0.6–8 s rep period)."""
    x = np.asarray(sig, float)
    if len(x) < 2 * fps or np.percentile(x, 95) - np.percentile(x, 5) < 8:
        return 0.0
    x = (x - x.mean()) / (x.std() + 1e-9)
    ac = np.correlate(x, x, "full")[len(x) - 1:] / len(x)
    lo, hi = int(0.6 * fps), min(int(8 * fps), len(ac) - 1)
    return float(max(ac[lo:hi].max(), 0.0)) if hi > lo else 0.0


def choose_signal(P, V, fps):
    """(kind, signal, conf) of the movement, or ("hold", …) when nothing repeats.

    Agreement: a real rep shows up at the same moment in several independent body signals (hip
    angle, shoulder height, bar/wrist height …); a wobble or a mis-timed drive doesn't. Each
    repeating signal scores +1 per drive that most other repeating signals confirm (±0.6 s) and
    −1 per drive they don't; the best-confirmed signal wins."""
    rows = []
    for k in [*JOINTS, *HEIGHTS]:
        sig, conf = signal(P, V, k)
        if periodicity(sig, fps) >= HOLD_BELOW:
            drives = [r["drive"] / fps for r in segment(orient(sig, P, fps), fps)[0]]
            if drives:
                rows.append((k, sig, conf, drives))
    if not rows:
        sig, conf = signal(P, V, "hip")
        return "hold", sig, conf

    def score(row):
        others = [r[3] for r in rows if r is not row]
        if not others:
            return len(row[3])
        ok = [np.mean([min(abs(d - x) for x in o) <= 0.6 for o in others]) >= 0.5 for d in row[3]]
        return sum(ok) - (len(ok) - sum(ok))
    k, sig, conf, _ = max(rows, key=score)
    return k, sig, conf


def orient(sig, P, fps):
    """Flip the signal so that rising = the drive (concentric): the lift point (shoulders + wrists) goes up.
    Horizontal movement (no clear link to height) → the faster phase is the drive."""
    lift = _fill(-P[:, [11, 12, 15, 16], 1].mean(1))
    d_sig, d_lift = np.gradient(sig), np.gradient(lift)
    if np.std(d_sig) > 0 and np.std(d_lift) > 0:
        r = float(np.corrcoef(d_sig, d_lift)[0, 1])
        if abs(r) > 0.25:
            return sig if r > 0 else -sig
    up, down = segment(sig, fps)[0], segment(-sig, fps)[0]
    med = lambda reps: np.median([x["peak_vel"] for x in reps]) if reps else 0.0
    return sig if med(up) >= med(down) else -sig


def segment(sig, fps):
    """Reps from a joint-angle signal → list of dicts with start / drive (fastest frame) / top / end."""
    if len(sig) < fps:
        return [], np.zeros_like(sig)
    win = max(5, int(fps * 0.25) | 1)
    s = savgol_filter(sig, win, 2)
    vel = np.gradient(s) * fps                                   # deg/s
    amp = np.percentile(s, 95) - np.percentile(s, 5)
    if amp < 8:
        return [], np.abs(vel)
    dist = int(fps * 0.8)
    lows, _ = find_peaks(-s, distance=dist, prominence=amp * 0.35)
    highs, _ = find_peaks(s, distance=dist, prominence=amp * 0.35)
    reps = []
    for a, b in zip(lows, lows[1:]):
        tops = highs[(highs > a) & (highs < b)]
        if not len(tops):
            continue
        top = int(tops[0])
        up = vel[a:top]
        drive = a + int(np.argmax(np.abs(up))) if len(up) else a
        thr = 0.25 * np.abs(vel[drive])
        start = a + int(np.argmax(np.abs(vel[a:drive + 1]) > thr)) if drive > a else a
        rom = float(s[top] - s[a])
        reps.append(dict(start=start, drive=drive, top=top, end=int(b), rom=rom,
                         dur=(top - a) / fps, peak_vel=float(np.abs(vel[drive]))))
    if reps:                                                      # grind: slower concentric than usual = hard rep
        med = np.median([r["dur"] for r in reps])
        for r in reps:
            r["grind"] = float(np.clip((r["dur"] / max(med, 1e-3) - 0.9) / 0.6, 0, 1))
    return reps, np.abs(vel)


def analyze_range(src, t0, t1, name, meta, cache_dir):
    """Cached per labelled range: reps (absolute seconds) + per-frame speed for cut placement."""
    key = cache_dir / f"motion_{name.replace(' ', '_')}_{t0:.1f}_{t1:.1f}.json"
    if key.exists():
        out = json.loads(key.read_text())
        if (out.get("width"), out.get("v")) == (WIDTH, VERSION):
            return out
    P, V, fps = _decode_pose(src, t0, t1, meta)
    kind, sig, conf = choose_signal(P, V, fps)
    reps, speed = segment(orient(sig, P, fps), fps) if kind != "hold" else ([], np.zeros(len(sig)))
    sp = speed / (np.percentile(speed, 95) + 1e-6)
    out = dict(v=VERSION, width=WIDTH, src=src, t0=t0, t1=t1, name=name, kind=kind, fps=fps, conf=float(np.mean(conf)),
               speed=np.round(np.clip(sp, 0, 1.5), 3).tolist(),
               reps=[{k: (t0 + v / fps if k in ("start", "drive", "top", "end") else v) for k, v in r.items()}
                     for r in reps])
    key.write_text(json.dumps(out))
    return out
