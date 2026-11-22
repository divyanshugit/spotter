"""Exercise recognition learned from your own labels (pure; uses cached pose, no video decoding).

Each 4 s window (2 s step) is described by body geometry, the way a coach sees it: torso tilt,
hip / knee / elbow / shoulder angles and how far they travel, seated or standing, walking, how far
the wrists travel, and whether the body changes height.

Every manually labelled range becomes examples, so any exercise you label once can be recognised
from then on. A window takes the name of its nearest labelled examples. If none are close it's
"unknown" (shown on the verification sheet for you to name), never a guess. Low movement → "rest".
Sets come from one smoothed decode over the windows (Viterbi: names, unknown, rest; switching
costs C.SET_SWITCH), so a long rep cycle can't flip a set mid-rep. An unknown run is kept only if it
repeats (a real exercise worth naming, not fiddling with the camera); edges snap to the reps.
"""
import numpy as np

from spotter.analyse.pose import FEAT, smooth
from spotter.analyse.reps import SINGLE, movement, track
from spotter.core import config as C

J = {k: i for i, k in enumerate([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])}


WIN_S, STEP_S = 4.0, 2.0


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

    def __init__(self, examples, repless=()):
        """examples: [(name, (source, window start s), feature dict)]; repless: names learned without reps
        (carries, holds), whose sets may have none."""
        self.repless = set(repless)
        self.names = [e[0] for e in examples]
        self.X = np.array([_vec(e[2]) for e in examples]) if examples else np.zeros((0, 14))
        self.classes = sorted(set(self.names))
        self.limit = {c: self._limit(c, [e[1] for e in examples]) for c in self.classes}

    def _limit(self, c, keys):
        """2 × p90 of the class's nearest-neighbour distance leaving out overlapping windows (each
        example vs the rest of its class at least one window away), clipped to [0.15, C.RECOGNIZE_LIMIT]:
        a tight class rejects more. Too few examples → the default."""
        idx = [i for i, n in enumerate(self.names) if n == c]
        apart = lambda i, j: keys[i][0] != keys[j][0] or abs(keys[i][1] - keys[j][1]) >= WIN_S
        nn = [min((np.linalg.norm(self.X[i] - self.X[j]) for j in idx if apart(i, j)), default=np.inf) for i in idx]
        nn = [d for d in nn if np.isfinite(d)]
        if len(nn) < 3:
            return C.RECOGNIZE_LIMIT
        return float(np.clip(2 * np.percentile(nn, 90), 0.15, C.RECOGNIZE_LIMIT))

    def costs(self, f):
        """{name: distance to its nearest example / its limit}: below 1 = recognisable."""
        d = np.linalg.norm(self.X - _vec(f), axis=1)
        names = np.array(self.names)
        return {c: float(d[names == c].min()) / self.limit[c] for c in self.classes}

    def name(self, f):
        """(name, confidence 0..1) or ("unknown", 0): confidence = margin to the runner-up."""
        c = sorted(self.costs(f).items(), key=lambda kv: kv[1]) if self.classes else []
        if not c or c[0][1] > 1:
            return "unknown", 0.0
        return c[0][0], round(min(1.0, (c[1][1] if len(c) > 1 else 2.0) - c[0][1]), 2)


def pose_at(an, feats, t0, t1):
    """Cached 10 fps pose (torso units around the hip, plus hip height) → (P (N, 33, 2), V) for reps."""
    fps = an["sample_fps"]
    i0, i1 = int(t0 * fps), min(an["n"], int(t1 * fps))
    P = np.full((max(0, i1 - i0), 33, 2), np.nan)
    P[:, FEAT] = feats[i0:i1].reshape(-1, 12, 2)
    P[:, :, 1] += np.asarray(an["hip_y"][i0:i1])[:, None]
    P[:, :, 0] *= an["meta"]["width"] / an["meta"]["height"]      # normalised x and y differ in scale
    return P, np.where(np.isfinite(P[:, :, 0]), 1.0, 0.0)


def _decode(cost):
    """Viterbi over windows: cost (W, S) → best state per window with C.SET_SWITCH per change."""
    W, S = cost.shape
    acc, back = cost[0].copy(), np.zeros((W, S), int)
    for w in range(1, W):
        stay = acc[:, None] + C.SET_SWITCH * (1 - np.eye(S))
        back[w] = np.argmin(stay, 0)
        acc = stay[back[w], np.arange(S)] + cost[w]
    path = [int(np.argmin(acc))]
    for w in range(W - 1, 0, -1):
        path.append(int(back[w][path[-1]]))
    return path[::-1]


def pieces(reps, lift, base, fps):
    """Reps define sets: split where drives are more than max(3 × median period, 10 s) apart; keep pieces
    with ≥ 2 reps, or one rep that moves the lift point a full SINGLE excursion. No reps → [[]]."""
    if not reps:
        return [[]]
    drives = np.array([r["drive"] for r in reps])
    gap = max(3 * np.median(np.diff(drives)), 10.0) if len(drives) > 1 else 10.0
    cut = np.flatnonzero(np.diff(drives) > gap) + 1
    out = []
    for p in np.split(np.arange(len(reps)), cut):
        piece = [reps[i] for i in p]
        i0, i1 = (int((piece[0][k] - base) * fps) for k in ("start", "end"))
        if len(piece) >= 2 or np.ptp(lift[i0:i1 + 1]) >= SINGLE:
            out.append(piece)
    return out


def _costs(wins, lib):
    """Per window and state (library names, unknown, rest): distance / that name's limit, unknown = 1."""
    cost = np.full((len(wins), len(lib.classes) + 2), 3.0)
    for w, (_, _, f, _) in enumerate(wins):
        if f is None or resting(f):
            cost[w, -1] = 0.0
            continue
        cost[w, :-2] = [min(v, 3.0) for v in lib.costs(f).values()]
        cost[w, -2] = 1.0
    return cost


def _runs(path):
    """Decoded states → [(state, first window, last window)]."""
    cuts = [0, *(w for w in range(1, len(path)) if path[w] != path[w - 1]), len(path)]
    return [(path[a], a, b - 1) for a, b in zip(cuts, cuts[1:])]


def _finish(an, feats, lib, wins, name, w0, w1):
    """One named run → sets: its 10 fps reps cut into pieces, bounds from the reps, facing and confidence
    from the windows they cover."""
    fps, t0, t1 = an["sample_fps"], wins[w0][0], wins[w1][1]
    base = max(0.0, t0 - 2)
    P, V = pose_at(an, feats, base, t1 + 2)
    reps = [{k: base + r[k] / fps for k in ("start", "drive", "top", "end")} for r in track(P, V, fps)]
    out = []
    for piece in pieces([r for r in reps if t0 <= r["drive"] <= t1], movement(P, V, fps)[1], base, fps):
        if not piece and name not in lib.repless or name == "unknown" and len(piece) < 3:
            continue
        a, b = (piece[0]["start"], piece[-1]["top"] + np.median([r["end"] - r["top"] for r in piece])) \
            if piece else (t0, t1)
        ws = [w for w in range(w0, w1 + 1) if wins[w][2] is not None and wins[w][0] < b and a < wins[w][1]]
        faces = [wins[w][3] for w in ws]
        out.append(dict(t0=round(a, 1), t1=round(b, 1), name=name,
                        facing=max(set(faces), key=faces.count) if faces else "?",
                        conf=round(float(np.mean([lib.name(wins[w][2])[1] for w in ws])), 2) if ws else 0.0,
                        reps=piece))
    return out


def recognize(an, feats, lib):
    """Video → sets: {t0, t1, name, facing, conf, reps (10 fps, absolute s), set}. Window costs → one
    smoothed decode into runs → each run finished into sets by its reps."""
    wins = windows(an, feats)
    if not wins:
        return []
    states = [*lib.classes, "unknown", "rest"]
    sets = [s for k, w0, w1 in _runs(_decode(_costs(wins, lib))) if states[k] != "rest"
            for s in _finish(an, feats, lib, wins, states[k], w0, w1)]
    for k, s in enumerate(sets, 1):
        s["set"] = k
    return sets
