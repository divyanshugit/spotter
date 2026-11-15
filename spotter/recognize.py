"""Automatic exercise recognition from cached pose features (pure; no video decoding).

Each 4 s window (2 s step) is described by body geometry the way a coach would see it:
  torso tilt · hip-hinge range · knee angle/range · elbow range · seated? · walking? · facing camera?
Rules map that to: deadlift · bent-over row · curl · rowing · carry · rest. Consecutive windows with
the same label merge into sets; each set keeps an index so different sets (e.g. two weights) stay distinct.
Manual labels (output/labels.json) always override these.
"""
import numpy as np

from .activity import smooth

# pose_features layout: FEAT = [11,12,13,14,15,16,23,24,25,26,27,28] → (x, y) relative to hip centre / torso
J = {k: i for i, k in enumerate([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])}
WIN_S, STEP_S, MIN_SET_S = 4.0, 2.0, 4.0


def _pt(F, j):
    return F[:, 2 * J[j]:2 * J[j] + 2]


def _ang(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def geometry(F):
    """Per-sample joint angles and body measures (NaN where no pose)."""
    sh = (_pt(F, 11) + _pt(F, 12)) / 2
    hp = (_pt(F, 23) + _pt(F, 24)) / 2
    kn = (_pt(F, 25) + _pt(F, 26)) / 2
    side = lambda f: np.nanmean(np.stack([f(*s) for s in ((11, 23, 25, 13, 15, 27), (12, 24, 26, 14, 16, 28))]), 0)
    hip = side(lambda s, h, k, e, w, a: _ang(_pt(F, s), _pt(F, h), _pt(F, k)))
    knee = side(lambda s, h, k, e, w, a: _ang(_pt(F, h), _pt(F, k), _pt(F, a)))
    elbow = side(lambda s, h, k, e, w, a: _ang(_pt(F, s), _pt(F, e), _pt(F, w)))
    tilt = np.degrees(np.arctan2(np.abs(sh[:, 0] - hp[:, 0]), -(sh[:, 1] - hp[:, 1])))
    wrist_y = (_pt(F, 15)[:, 1] + _pt(F, 16)[:, 1]) / 2
    return dict(hip=hip, knee=knee, elbow=elbow, tilt=tilt, seated=kn[:, 1] - hp[:, 1],
                wrist_knee=wrist_y - kn[:, 1], facing=_pt(F, 11)[:, 0] - _pt(F, 12)[:, 0])


def _rng(x):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 90) - np.percentile(x, 10)) if len(x) > 5 else 0.0


def _med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def classify(g, an, i0, i1):
    """One window → (label, facing, confidence, features)."""
    sl = slice(i0, i1)
    vis = float(np.mean(an["visibility"][sl]))
    present = np.isfinite(g["hip"][sl]).mean()
    if vis < 0.5 or present < 0.6:
        return "none", "?", 0.0, {}
    bh = np.asarray(an["bh"][sl], float)
    f = dict(tilt=_med(g["tilt"][sl]), tilt_r=_rng(g["tilt"][sl]), hip=_med(g["hip"][sl]), hip_r=_rng(g["hip"][sl]),
             knee=_med(g["knee"][sl]), knee_r=_rng(g["knee"][sl]), elbow_r=_rng(g["elbow"][sl]),
             elbow=_med(g["elbow"][sl]), seated=_med(g["seated"][sl]),
             # front-view cues: a hinge toward the lens shows up as the body getting shorter in frame,
             # a curl / row as the wrists travelling while body height stays put
             bh_r=_rng(bh) / (np.median(bh) + 1e-6), wrist_r=_rng(np.asarray(an["wrist_y"][sl], float)),
             cx_r=float(np.ptp(an["cx"][sl])), act=float(np.mean(an["activity"][sl])),
             # curls bring the wrists up to the shoulders; deadlifts / rows never do
             wrist_top=float(np.percentile(np.asarray(an["wrist_y"][sl], float), 10)),
             # walking toward / away from the lens: size changes one way (a rep goes down AND back up)
             bh_trend=abs(float(np.corrcoef(np.arange(len(bh)), bh)[0, 1])) if np.std(bh) > 1e-6 else 0.0,
             facing=_med(g["facing"][sl]))
    face = "front" if f["facing"] > 0.35 else "back" if f["facing"] < -0.35 else "side"
    walking = f["cx_r"] > 0.14 or (f["bh_trend"] > 0.8 and f["bh_r"] > 0.15)
    if f["seated"] < 0.55 and f["knee_r"] > 35:
        return "rowing", face, min(1, f["knee_r"] / 60), f
    if walking and f["hip_r"] < 35:
        return "carry", face, min(1, f["cx_r"] / 0.3), f
    if f["wrist_top"] < 0.45 and f["bh_r"] < 0.15 and not walking:
        return "curl", face, min(1, max(f["wrist_r"] / 0.7, f["elbow_r"] / 80)), f
    if not walking and (f["bh_r"] > 0.18 or (f["hip_r"] > 40 and f["tilt_r"] > 25)):
        return "deadlift", face, min(1, max(f["bh_r"] / 0.3, f["hip_r"] / 70)), f
    hinged = f["tilt"] > 30 or f["hip"] < 135
    if hinged and f["bh_r"] < 0.18 and (f["elbow_r"] > 35 or f["wrist_r"] > 0.3):
        return "bent-over row", face, min(1, max(f["elbow_r"] / 60, f["wrist_r"] / 0.5)), f
    if f["bh_r"] > 0.08 and f["wrist_top"] > 0.6:              # small hinge, wrists stay low: light deadlift
        return "deadlift", face, 0.5, f
    return "rest", face, 0.5, f


def recognize(an, feats):
    """Video → list of sets: {t0, t1, name, facing, conf, set}."""
    fps, n = an["sample_fps"], an["n"]
    g = geometry(feats)
    for k in ("hip", "knee", "elbow", "tilt"):
        m = np.isfinite(g[k])
        if m.sum() > 3:
            g[k] = np.where(m, smooth(np.where(m, g[k], np.nanmedian(g[k])), 3), np.nan)
    w, st = int(WIN_S * fps), int(STEP_S * fps)
    wins = []
    for i0 in range(0, max(1, n - w + 1), st):
        lab, face, conf, _ = classify(g, an, i0, min(n, i0 + w))
        wins.append((i0 / fps, min(n, i0 + w) / fps, lab, face, conf))
    sets = []
    for t0, t1, lab, face, conf in wins:
        if lab in ("none", "rest"):
            continue
        if sets and sets[-1]["name"] == lab and t0 <= sets[-1]["t1"] + 0.01:
            s = sets[-1]
            s["t1"], s["_c"] = t1, s["_c"] + [conf]
            s["_f"].append(face)
        else:
            sets.append(dict(t0=t0, t1=t1, name=lab, _c=[conf], _f=[face]))
    out = []
    for s in sets:
        if s["t1"] - s["t0"] < MIN_SET_S:
            continue
        faces = s.pop("_f")
        s["facing"] = max(set(faces), key=faces.count)
        s["conf"] = round(float(np.mean(s.pop("_c"))), 2)
        s["t0"], s["t1"] = round(s["t0"], 1), round(s["t1"], 1)
        out.append(s)
    for k, s in enumerate(out, 1):
        s["set"] = k
    return out
