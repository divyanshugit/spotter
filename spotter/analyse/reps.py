"""Frame-accurate rep analysis for labelled exercises (side effects: decode + pose, cached).

Instead of a 1-second-smoothed activity score, measure the joint that does the work, on every frame:
  deadlift → hip angle · bent-over row / curl → elbow angle · rowing → knee angle · carry → hip height
Each rep is split into start → drive (concentric) → top, giving the exact frame where movement
begins, the frame of fastest drive (the "hit" an editor cuts to), and how hard the rep was (grind).
"""
import json
import subprocess
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from spotter.core.ff import QUIET


JOINTS = {  # name: (a, b, c) → angle at b
    "hip": [(11, 23, 25), (12, 24, 26)],
    "elbow": [(11, 13, 15), (12, 14, 16)],
    "knee": [(23, 25, 27), (24, 26, 28)],
}


PRIMARY = {"deadlift": "hip", "bent-over row": "elbow", "rowing": "knee", "curl": "elbow", "row": "elbow",
           "farmers carry": "hipy"}


WIDTH = 480


def _angle(P, a, b, c):
    v1, v2 = P[:, a] - P[:, b], P[:, c] - P[:, b]
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _decode_pose(src, t0, t1, meta):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from spotter.analyse.video import model_path
    h = int(round(WIDTH * meta["height"] / meta["width"] / 2)) * 2
    fps = meta["fps"] or 30
    cmd = ["ffmpeg", *QUIET, "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", src, "-an",
           "-vf", f"scale={WIDTH}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    pts, vis, n = [], [], WIDTH * h * 3
    with vision.PoseLandmarker.create_from_options(opts) as pl:
        i = 0
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.frombuffer(buf, np.uint8).reshape(h, WIDTH, 3))
            r = pl.detect_for_video(img, int(i * 1000 / fps))
            if r.pose_landmarks:
                L = r.pose_landmarks[0]
                pts.append([(q.x * WIDTH, q.y * h) for q in L])
                vis.append([q.visibility for q in L])
            else:
                pts.append([(np.nan, np.nan)] * 33)
                vis.append([0.0] * 33)
            i += 1
    p.stdout.close()
    p.wait()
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
    """Primary movement signal (degrees, or torso-normalised height for 'hipy') + its confidence."""
    if kind == "hipy":
        torso = np.nanmedian(np.linalg.norm(P[:, [11, 12]].mean(1) - P[:, [23, 24]].mean(1), axis=1)) + 1e-6
        return _fill(-P[:, [23, 24], 1].mean(1) / torso * 100), V[:, [23, 24]].mean(1)
    sides = []
    for a, b, c in JOINTS[kind]:
        conf = V[:, [a, b, c]].min(1)
        sides.append((conf.mean(), _angle(P, a, b, c), conf))
    _, ang, conf = max(sides, key=lambda s: s[0])                # the side the camera sees best
    ang = np.where(conf > 0.3, ang, np.nan)
    return _fill(ang), conf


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
        return json.loads(key.read_text())
    P, V, fps = _decode_pose(src, t0, t1, meta)
    kind = next((v for k, v in PRIMARY.items() if k in name.lower()), None)   # "deadlift heavy" → hip
    if kind is None:
        kind = max(JOINTS, key=lambda k: np.nanstd(signal(P, V, k)[0]))
    sig, conf = signal(P, V, kind)
    reps, speed = segment(sig, fps)
    sp = speed / (np.percentile(speed, 95) + 1e-6)
    out = dict(src=src, t0=t0, t1=t1, name=name, kind=kind, fps=fps, conf=float(np.mean(conf)),
               speed=np.round(np.clip(sp, 0, 1.5), 3).tolist(),
               reps=[{k: (t0 + v / fps if k in ("start", "drive", "top", "end") else v) for k, v in r.items()}
                     for r in reps])
    key.write_text(json.dumps(out))
    return out
