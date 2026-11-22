"""MediaPipe pose landmarks → activity, reps, visibility, sets (pure functions).
"""
import warnings

import numpy as np
from scipy.signal import find_peaks

from spotter.core import config as C

SH, HIPS, WR = [11, 12], [23, 24], [15, 16]


ACT = SH + HIPS + WR


KEY = [11, 12, 23, 24, 25, 26, 27, 28, 15, 16]


FEAT = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def smooth(x, w):
    x = np.asarray(x, float)
    w = max(1, int(w))
    if w == 1 or len(x) == 0:
        return x
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def interp_nan(a):
    a = np.array(a, float)
    flat = a.ndim == 1
    if flat:
        a = a[:, None]
    idx = np.arange(len(a))
    for j in range(a.shape[1]):
        m = np.isnan(a[:, j])
        if m.all():
            a[:, j] = 0.0
        elif m.any():
            a[m, j] = np.interp(idx[m], idx[~m], a[~m, j])
    return a[:, 0] if flat else a


def series(lm, fps):
    """lm: (N, 33, 3) array of x, y, visibility (NaN x/y when no pose). Returns per-sample lists."""
    n = len(lm)
    vis = lm[:, :, 2].astype(float)
    present = ~np.isnan(lm[:, 0, 0])
    visibility = np.where(present, (vis[:, KEY] > 0.5).mean(1), 0.0)
    xy = interp_nan(lm[:, :, :2].reshape(n, -1)).reshape(n, 33, 2)
    sh, hp = xy[:, SH].mean(1), xy[:, HIPS].mean(1)
    torso = np.maximum(smooth(np.linalg.norm(sh - hp, axis=1), 2 * fps), 0.05)
    d = np.diff(xy[:, ACT], axis=0, prepend=xy[:1, ACT])
    vel = np.linalg.norm(d, axis=2).mean(1) * fps / torso
    vel[~present] = 0
    raw = smooth(vel, fps)
    ref = np.percentile(raw[present], 95) if present.any() else 1.0
    act = np.clip(raw / (ref + 1e-6), 0, 1)
    m = (vis > 0.5) & present[:, None]
    X, Y = np.where(m, lm[:, :, 0], np.nan), np.where(m, lm[:, :, 1], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x0, x1, y0, y1 = np.nanmin(X, 1), np.nanmax(X, 1), np.nanmin(Y, 1), np.nanmax(Y, 1)
    box = interp_nan(np.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], 1))
    box = np.stack([smooth(box[:, j], fps) for j in range(4)], 1)
    out = dict(activity=act, visibility=visibility, hip_y=hp[:, 1] / torso,
               wrist_y=(xy[:, WR, 1].mean(1) - sh[:, 1]) / torso,
               cx=box[:, 0], cy=box[:, 1], bw=box[:, 2], bh=box[:, 3])
    return {k: np.round(v, 4).tolist() for k, v in out.items()}


def pose_features(lm):
    """(N, 24) joint positions relative to hip centre, scaled by torso. NaN where no pose."""
    xy = lm[:, :, :2].astype(float)
    hp, sh = xy[:, HIPS].mean(1), xy[:, SH].mean(1)
    torso = np.maximum(np.linalg.norm(sh - hp, axis=1), 0.05)[:, None, None]
    return ((xy[:, FEAT] - hp[:, None]) / torso).reshape(len(lm), -1).astype(np.float32)


def reps(sig, fps):
    """Rep peak indices (highest point of the movement) in a vertical-position signal."""
    s = np.asarray(sig, float)
    if len(s) < 2 * fps:
        return np.array([], int)
    s = smooth(s - smooth(s, 4 * fps), 3)
    sd = s.std()
    if sd < 1e-4:
        return np.array([], int)
    pk, _ = find_peaks(-s, distance=max(1, int(0.8 * fps)), prominence=0.8 * sd)
    return pk


def rep_clarity(pk):
    if len(pk) < 2:
        return 0.0
    iv = np.diff(pk)
    return float(np.clip(1 - iv.std() / iv.mean(), 0, 1) * min(1.0, len(pk) / 4))


def sets(act, fps, thr=C.SET_ACTIVITY, min_s=C.MIN_SET_S):
    """Continuous runs of high activity → [(i0, i1)], short gaps (<1 s) merged."""
    hi = np.asarray(act) > thr
    runs, i = [], 0
    while i < len(hi):
        if hi[i]:
            j = i
            while j < len(hi) and hi[j]:
                j += 1
            if runs and i - runs[-1][1] < fps:
                runs[-1][1] = j
            else:
                runs.append([i, j])
            i = j
        else:
            i += 1
    return [(a, b) for a, b in runs if b - a >= min_s * fps]
