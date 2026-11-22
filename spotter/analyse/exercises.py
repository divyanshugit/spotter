"""Exercise recognition learned from your own labels (pure; uses cached pose, no video decoding).

Each 4 s window (2 s step) is described by body geometry, the way a coach sees it: torso tilt,
hip / knee / elbow / shoulder angles and how far they travel, seated or standing, walking, how far
the wrists travel, and whether the body changes height.

Every manually labelled range becomes examples, so any exercise you label once can be recognised
from then on. A window takes the name of its nearest labelled examples. If none are close it's
"unknown" (shown on the verification sheet for you to name), never a guess. Low movement → "rest".
Consecutive windows with the same name merge into sets.
"""
import numpy as np

from spotter.analyse.pose import smooth
from spotter.core import config as C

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
    shoulder = side(lambda s, h, k, e, w, a: _ang(_pt(F, e), _pt(F, s), _pt(F, h)))
    tilt = np.degrees(np.arctan2(np.abs(sh[:, 0] - hp[:, 0]), -(sh[:, 1] - hp[:, 1])))
    # lean toward the lens is invisible to tilt; it foreshortens the torso. Pose is stored in torso
    # units, so the legs (hip → ankle) look longer: lean = 1 − standing leg length / current
    leg = np.linalg.norm((_pt(F, 27) + _pt(F, 28)) / 2 - hp, axis=1)
    lean = np.clip(1 - np.nanpercentile(leg, 10) / (leg + 1e-9), 0, 1)
    wrist_y = (_pt(F, 15)[:, 1] + _pt(F, 16)[:, 1]) / 2
    return dict(hip=hip, knee=knee, elbow=elbow, shoulder=shoulder, tilt=tilt, lean=lean, seated=kn[:, 1] - hp[:, 1],
                wrist_knee=wrist_y - kn[:, 1], facing=_pt(F, 11)[:, 0] - _pt(F, 12)[:, 0])


def _rng(x):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 90) - np.percentile(x, 10)) if len(x) > 5 else 0.0


def _med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def describe(g, an, i0, i1):
    """One window → (feature dict, facing), or (None, "?") when no one is clearly in frame."""
    sl = slice(i0, i1)
    if float(np.mean(an["visibility"][sl])) < 0.5 or np.isfinite(g["hip"][sl]).mean() < 0.6:
        return None, "?"
    bh = np.asarray(an["bh"][sl], float)
    wy = np.asarray(an["wrist_y"][sl], float)
    f = {k: _med(g[k][sl]) for k in ("tilt", "lean", "hip", "knee", "elbow", "shoulder", "seated")}
    f.update({f"{k}_r": _rng(g[k][sl]) for k in ("tilt", "lean", "hip", "knee", "elbow", "shoulder")})
    f.update(bh_r=_rng(bh) / (np.median(bh) + 1e-6),                  # body changes height (hinge toward the lens)
             wrist_r=_rng(wy),                                          # how far the wrists travel
             cx_r=float(np.ptp(an["cx"][sl])),                           # walking across the frame
             bh_trend=abs(float(np.corrcoef(np.arange(len(bh)), bh)[0, 1])) if np.std(bh) > 1e-6 else 0.0)
    face = _med(g["facing"][sl])
    return f, "front" if face > 0.35 else "back" if face < -0.35 else "side"


def resting(f):
    """No joint travels and the body keeps its height: between sets, not a hold-free exercise."""
    moved = max(f["hip_r"], f["knee_r"], f["elbow_r"], f["shoulder_r"])
    return moved < C.REST_JOINT_DEG and f["bh_r"] < 0.12 and f["wrist_r"] < 0.25


def _vec(f):
    """Camera-robust description: *what moves* (share of total joint travel per joint) dominates;
    posture, height change, wrist travel and walking add context."""
    v = lambda k: 0.0 if not np.isfinite(f[k]) else float(f[k])
    travel = np.array([v("hip_r"), v("knee_r"), v("elbow_r"), v("shoulder_r"), max(v("tilt_r"), 90 * v("lean_r"))])
    share = travel / (travel.sum() + 1e-6)
    bent = max(v("tilt") / 90, v("lean"))                       # torso angle, side view or toward the lens
    posture = np.array([bent, v("hip") / 180, v("knee") / 180, v("elbow") / 180, v("shoulder") / 180])
    return np.concatenate([3 * share, posture, [min(v("bh_r"), 1.0), min(v("wrist_r"), 1.5) / 1.5,
                                                 float(v("seated") < 0.55), min(v("cx_r"), 0.5) * 2]])


def windows(an, feats, t0=0.0, t1=None):
    """[(t0, t1, features | None, facing)] for 4 s windows over [t0, t1]."""
    fps, n = an["sample_fps"], an["n"]
    g = geometry(feats)
    for k in ("hip", "knee", "elbow", "shoulder", "tilt"):
        m = np.isfinite(g[k])
        if m.sum() > 3:
            g[k] = np.where(m, smooth(np.where(m, g[k], np.nanmedian(g[k])), 3), np.nan)
    w, st = int(WIN_S * fps), int(STEP_S * fps)
    lo, hi = int(t0 * fps), min(n, int((t1 if t1 is not None else n / fps) * fps))
    out = []
    for i0 in range(lo, max(lo + 1, hi - w + 1), st):
        f, face = describe(g, an, i0, min(hi, i0 + w))
        out.append((i0 / fps, min(hi, i0 + w) / fps, f, face))
    return out


class Library:
    """Labelled examples → nearest-neighbour names. Built fresh from output/labels.json each time."""

    def __init__(self, examples):
        """examples: [(name, set_key, feature dict)]"""
        self.names = [e[0] for e in examples]
        self.X = np.array([_vec(e[2]) for e in examples]) if examples else np.zeros((0, 13))

    def name(self, f, k=5):
        """(name, confidence 0..1) or ("unknown", 0)."""
        if not self.names:
            return "unknown", 0.0
        d = np.linalg.norm(self.X - _vec(f), axis=1)
        near = np.argsort(d)[:k]
        if d[near[0]] > C.RECOGNIZE_LIMIT:
            return "unknown", 0.0
        votes = {}
        for j in near:
            votes[self.names[j]] = votes.get(self.names[j], 0.0) + 1.0 / (d[j] + 1e-3)
        best = max(votes, key=votes.get)
        return best, round(votes[best] / sum(votes.values()), 2)


def recognize(an, feats, lib):
    """Video → list of sets: {t0, t1, name, facing, conf, set}. Names come from the label library."""
    wins = []
    for t0, t1, f, face in windows(an, feats):
        if f is None:
            continue
        lab, conf = ("rest", 0.5) if resting(f) else lib.name(f)
        wins.append((t0, t1, lab, face, conf))
    sets = []
    for t0, t1, lab, face, conf in wins:
        if lab == "rest":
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
