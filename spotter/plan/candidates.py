"""Segment proposal + scoring (pure). Candidates are windows inside sets, centred on rep peaks.
"""
import cv2
import numpy as np

from spotter.analyse import pose as A
from spotter.analyse import quality as Q
from spotter.core import config as C


def arrays(an):
    a = {k: np.asarray(an[k], float) for k in
         ("activity", "visibility", "sharpness", "motion", "luma", "hip_y", "wrist_y", "cx", "cy", "bw", "bh")}
    s = a["sharpness"]
    a["sharp_thr"] = np.percentile(s, C.MIN_SHARPNESS_PCT) if len(s) else 0
    a["sharp_n"] = np.clip(s / (np.percentile(s, 90) + 1e-6), 0, 1) if len(s) else s
    a["stab"] = Q.stability_score(a["motion"])
    a["expo"] = Q.exposure_score(a["luma"])
    return a


def score(m, w=C.WEIGHTS):
    return sum(w[k] * m[k] for k in w)


def shot_size(h):
    return "wide" if h < C.SIZE_BANDS[0] else "medium" if h < C.SIZE_BANDS[1] else "close"


def rescue_zoom(h):
    """Punch-in needed to bring a wide shot's subject to a usable size (1 = none)."""
    return float(np.clip(C.RESCUE_TARGET_H / max(h, 1e-3), 1.0, C.RESCUE_ZOOM))


def framing(a, sl, z=1.0):
    """1 = subject big enough and clear of the (zoomed) crop edges; 0 = tiny or cut off."""
    h = a["bh"][sl].mean() * z
    cx, bw = a["cx"][sl], a["bw"][sl] * z
    if z > 1:                                            # crop is centred on the subject
        edge = (1 - (np.ptp(cx) * z + bw.max())) / 2
    else:
        edge = min((cx - bw / 2).min(), 1 - (cx + bw / 2).max(), (a["cy"][sl] - a["bh"][sl] / 2).min() + 0.05)
    size = np.clip((h - C.MIN_SUBJECT_H) / 0.3, 0, 1)
    return float(size * np.clip(edge / 0.04 + 0.5, 0, 1))


def effort(a, sl, signal, clarity):
    """Visible work: a real rep stroke (amplitude) while staying in place (not walking)."""
    sig = a[signal][sl]
    amp = np.clip((sig.max() - sig.min()) / 0.5, 0, 1)
    walk = np.clip(np.ptp(a["cx"][sl]) / 0.25, 0, 1)
    return float(amp * (1 - walk) * (0.5 + 0.5 * clarity))


def candidate_at(an, a, feats, src, t, set_bounds, nreps=0, clarity=0.0, signal="hip_y"):
    fps, n, dur = an["sample_fps"], an["n"], an["meta"]["duration"]
    c, hw = int(round(t * fps)), int(C.CAND_HALF_S * fps)
    i0, i1 = max(0, c - hw), min(n, c + hw + 1)
    sl = slice(i0, i1)
    z = rescue_zoom(a["bh"][sl].mean())
    fr = framing(a, sl, z)
    m = dict(effort=effort(a, sl, signal, clarity), activity=a["activity"][sl].mean(), rep_clarity=clarity,
             visibility=a["visibility"][sl].mean(), framing=fr, sharpness=a["sharp_n"][sl].mean(),
             stability=a["stab"][sl].mean())
    f = feats[sl]
    f = np.nanmean(f, 0) if np.isfinite(f).any() else np.zeros(feats.shape[1])
    lo, hi = max(set_bounds[0], C.EDGE_S), min(set_bounds[1], dur - C.EDGE_S)
    return dict(source=src, t=round(t, 3), bounds=[round(lo, 3), round(hi, 3)], limit=[0.0, round(dur, 3)],
                reps=int(nreps), signal=signal, fps=an["meta"]["fps"],
                score=round(score(m) * (0.7 + 0.3 * a["expo"][sl].mean()), 4),
                **{k: round(float(v), 4) for k, v in m.items()},
                crop_center=[round(float(a["cx"][sl].mean()), 4), round(float(a["cy"][sl].mean()), 4)],
                bbox=[round(float(a["bw"][sl].max()), 4), round(float(a["bh"][sl].max()), 4)],
                dim=bool(a["luma"][sl].mean() < C.DIM_LUMA), size=shot_size(a["bh"][sl].mean()),
                subject_h=round(float(a["bh"][sl].mean() * z), 4), zoom=round(z, 2),
                feat=np.round(np.nan_to_num(f), 3).tolist(),
                # activity ±4 s around the peak (10 fps): lets set_inout cut in on movement, not on a pause
                act_win=np.round(a["activity"][max(0, c - 4 * fps):c + 4 * fps + 1], 2).tolist(),
                act_win_t0=round(max(0, c - 4 * fps) / fps, 2))


def propose(an, feats, src):
    """All non-rejected candidates in one video."""
    a, fps, dur = arrays(an), an["sample_fps"], an["meta"]["duration"]
    cuts, hw, out = np.asarray(an["cuts"], float), C.CAND_HALF_S, []
    for i0, i1 in A.sets(a["activity"], fps):
        best = (np.array([], int), 0.0, "hip_y")
        for sig in ("hip_y", "wrist_y"):
            pk = A.reps(a[sig][i0:i1], fps)
            cl = A.rep_clarity(pk)
            if (cl, len(pk)) > (best[1], len(best[0])):
                best = (pk, cl, sig)
        pk, clar, sig = best
        if len(pk) < 2:          # no clean reps: sample the set every 2 s (rep_clarity stays 0)
            pk, clar = np.arange(int(hw * fps), i1 - i0 - int(hw * fps), 2 * fps), 0.0
        for p in pk:
            t = float((i0 + p) / fps)
            if t - hw < i0 / fps or t + hw > i1 / fps:      # window must stay inside the set
                continue
            if t - hw < C.EDGE_S or t + hw > dur - C.EDGE_S:
                continue
            sl = slice(max(0, i0 + p - int(hw * fps)), i0 + p + int(hw * fps) + 1)
            if a["visibility"][sl].mean() < C.MIN_VISIBILITY or a["bh"][sl].mean() < C.MIN_RAW_H:
                continue
            if np.median(a["sharpness"][sl]) < a["sharp_thr"]:
                continue
            if ((cuts > t - hw) & (cuts < t + hw)).any():
                continue
            out.append(candidate_at(an, a, feats, src, t, (i0 / fps, i1 / fps), len(pk), clar, sig))
    return out


def cluster(cands):
    """Rough exercise signature: k-means on normalized pose features."""
    if not cands:
        return
    X = np.array([c["feat"] + [1.0 if c["signal"] == "wrist_y" else 0.0] for c in cands], np.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    k = int(min(C.MAX_CLUSTERS, max(1, len(cands) // 5)))
    if k == 1:
        labels = np.zeros(len(cands), int)
    else:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
        cv2.setRNGSeed(0)
        _, labels, _ = cv2.kmeans(X, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
    for c, lab in zip(cands, labels):
        c["exercise"] = f"cluster_{int(lab)}"


def balance(cands, top, key="source"):
    """Top N with a fair share per source video: round-robin over sources by score, so one long,
    well-lit video can't crowd out every other angle."""
    by = {}
    for c in cands:                                   # already sorted by score
        by.setdefault(c.get(key), []).append(c)
    out, queues = [], list(by.values())
    while len(out) < top and any(queues):
        for q in queues:
            if q and len(out) < top:
                out.append(q.pop(0))
    return out


def finalize(cands, musts=(), top=C.TOP_CANDIDATES, keep_labels=False):
    """Dedupe (≥2 s apart per source), keep top N plus must-includes, cluster, assign ids."""
    kept = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if not any(k["source"] == c["source"] and abs(k["t"] - c["t"]) < 2.0 for k in kept):
            kept.append(c)
    good = [c for c in kept if c.get("framing", 1) >= 0.15 or c.get("labeled")]   # tiny / cut-off out
    kept = balance(good if len(good) >= 8 else kept, top, key="exercise" if keep_labels else "source")
    for m in musts:
        m["must"] = True
        kept = [k for k in kept if not (k["source"] == m["source"] and abs(k["t"] - m["t"]) < 2.0)] + [m]
    if not keep_labels:
        cluster(kept)
    for i, c in enumerate(sorted(kept, key=lambda c: -c["score"])):
        c["id"] = f"c{i + 1}"
    return sorted(kept, key=lambda c: int(c["id"][1:]))


def must_candidate(an, feats, src, t, all_cands):
    """Nearest proposed candidate within 10 s of a notes.md hint, else a synthesized one."""
    near = [c for c in all_cands if c["source"] == src and abs(c["t"] - t) <= 10]
    if near:
        return dict(min(near, key=lambda c: abs(c["t"] - t)))
    return candidate_at(an, arrays(an), feats, src, t, (t - 3, t + 3), 0, 0.0)
