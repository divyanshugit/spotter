"""EDL revision commands: swap / set (edit edl in place, never re-analyze).
"""
from spotter.analyse.video import analyze_video
from spotter.core import config as C
from spotter.core.edl import beat_len, retime, set_inout
from spotter.plan.candidates import arrays, candidate_at
from spotter.plan.planner import make_clip
from spotter.review.measure import measure


class ReviseError(ValueError):
    """A revision that can't be applied (bad clip number, no candidate, …)."""


def _clip(edl, n):
    if not 1 <= n <= len(edl["clips"]):
        raise ReviseError(f"no clip {n} (have 1–{len(edl['clips'])})")
    return edl["clips"][n - 1]


def moment(src, t0, t1, name="moment"):
    """A candidate for an exact source moment (e.g. the camera being switched off at the end)."""
    an, feats = analyze_video(src)
    c = candidate_at(an, arrays(an), feats, src, (t0 + t1) / 2, (t0, t1))
    c.update(id="manual", exercise=name, t=t1, bounds=[t0, t1], rep=None, pin_end=t1)   # ends exactly at t1
    return c


def swap(edl, pool, n, more_energy=False, with_id=None, at=None):
    old, bl, clips = _clip(edl, n), beat_len(edl), edl["clips"]
    byid = {c["id"]: c for c in pool}
    if at:
        cand = moment(*at)
    elif with_id:
        if with_id not in byid:
            raise ReviseError(f"unknown candidate {with_id}")
        cand = byid[with_id]
    else:
        used = {c.get("cand") for c in clips}
        others = [c for c in clips if c is not old]
        nb = {clips[k].get("exercise") for k in (n - 2, n) if 0 <= k < len(clips)}
        need = old["beats"] * bl * old["speed"]
        free = [c for c in pool if c["id"] not in used and (not more_energy or c["activity"] > old["activity"])]
        tests = [lambda c: c.get("exercise") not in nb,
                 lambda c: all(o["source"] != c["source"] or abs(o["peak"] - c["t"]) >= C.SAME_SOURCE_GAP_S for o in others),
                 lambda c: c["bounds"][1] - c["bounds"][0] >= need]
        cand = None
        for k in (3, 2, 0):
            opts = [c for c in free if all(t(c) for t in tests[:k])]
            if opts:
                cand = max(opts, key=lambda c: (c["activity"], c["score"]) if more_energy else (c["score"], c["activity"]))
                break
        if cand is None:
            raise ReviseError("no suitable unused candidate" + (" with more energy" if more_energy else ""))
    new = make_clip(cand, old["beats"], old["speed"], old.get("section", "swap"), bl)
    clips[n - 1] = new
    retime(edl)
    return [n]


def set_clip(edl, n, beats=None, speed=None, move=None, zoom=None, text=None, text_style=None, ramp=None, fx=None, text_ink=None, frame_y=None, absorb=None):
    bl, clips, changed = beat_len(edl), edl["clips"], [n]
    c = _clip(edl, n)
    if beats is not None and beats != c["beats"]:
        k = n if n < len(clips) else n - 2          # absorb the change in the next (or previous) clip
        if absorb:                                  # …or in a specific clip (keeps the drop on its beat)
            k = absorb - 1
        if k < 0:
            raise ReviseError("only one clip; cannot change its length")
        nb = clips[k]
        if nb["beats"] - (beats - c["beats"]) < 1:
            raise ReviseError(f"clip {k + 1} would drop below 1 beat")
        nb["beats"] -= beats - c["beats"]
        if nb.get("ramp") is not None:
            nb["ramp"] = []
        c["beats"] = int(beats)
        if c.get("ramp") is not None:
            c["ramp"] = []
        set_inout(nb, bl)
        changed.append(k + 1)
    if speed is not None:
        c["speed"], c["ramp"] = float(speed), None
    if fx is not None:                         # "freeze=1,rewind,punch=0.4" or "none"
        d = {}
        for part in [p for p in fx.split(",") if p and p != "none"]:
            k, _, v = part.partition("=")
            d[k] = True if not v else float(v)
        if "punch" in d and d["punch"] is True:
            d["punch"] = round(beat_len(edl) * (c["beats"] // 2), 3)
        c["fx"] = d or None
    if ramp is not None:
        c["speed"], c["ramp"] = 1.0, ([] if ramp and c.get("rep") else None)
    if zoom is not None:
        c["zoom"] = max(1.0, float(zoom))
    if frame_y is not None:                    # vertical crop centre (0..1 of the source frame)
        c["crop_center"] = [c["crop_center"][0], float(frame_y)]
    if text is not None:                       # "" clears the overlay
        c["text"] = text.strip() or None
    if text_style:
        c["text_style"] = text_style
    if text_ink:
        c["text_ink"] = text_ink
    set_inout(c, bl)
    if move is not None:
        if not 1 <= move <= len(clips):
            raise ReviseError(f"--move must be 1–{len(clips)}")
        clips.insert(move - 1, clips.pop(n - 1))
        lo, hi = sorted((n, move))
        changed = list(range(lo, hi + 1))
    retime(edl)
    return sorted(set(changed))


FIXABLE = {"missed-drive", "dead-lead-in", "static-cut", "tiny", "edge", "low-vis", "exposure-jump"}


def autofix(edl, pool, rounds=2):
    """Self-review: measure every clip; swap flagged ones for the best alternative. Returns change log."""
    log = []
    for _ in range(rounds):
        bad = [r for r in measure(edl) if FIXABLE & set(r["flags"])]
        if not bad:
            break
        for r in bad:
            n = r["id"]
            before = edl["clips"][n - 1].get("cand")
            try:
                swap(edl, pool, n)
            except ReviseError:
                continue
            after = edl["clips"][n - 1].get("cand")
            if after != before:
                log.append(f"clip {n}: {','.join(sorted(FIXABLE & set(r['flags'])))} → swapped {before}→{after}")
    return log


def insert(edl, n, cand, beats, section=None):
    """Insert a clip at position n, taking its beats from the clip before it (timeline length unchanged)."""
    bl, clips = beat_len(edl), edl["clips"]
    if not 2 <= n <= len(clips) + 1:
        raise ReviseError(f"insert position must be 2–{len(clips) + 1}")
    prev = clips[n - 2]
    if prev["beats"] - beats < 1:
        raise ReviseError(f"clip {n - 1} has only {prev['beats']} beats")
    prev["beats"] -= beats
    if prev.get("ramp") is not None:
        prev["ramp"] = []
    set_inout(prev, bl)
    clips.insert(n - 1, make_clip(cand, beats, 1.0, section or prev.get("section", "build"), bl))
    retime(edl)
    return [n - 1, n]
