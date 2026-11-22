"""In-clip effects, timed so the clip still fills exactly its beats.

clip["fx"] = {"freeze": beats, "rewind": true, "punch": seconds}
  freeze → hold the last frame for N beats (the lockout); motion time shrinks by that much
  rewind → play forward, then snap back in reverse at 2x (forward = 2/3 of motion time)
  punch  → 1.12x scale jump at `punch` seconds into the clip (put it on a beat)

edl.json helpers: load/save, timeline math, invariants.
"""
import json

PUNCH_ZOOM = 1.12


REWIND_SPEED = 2.0


def freeze_s(clip, bl):
    return (clip.get("fx") or {}).get("freeze", 0) * bl


def motion_time(clip, bl):
    """Timeline seconds that show moving footage (forward + rewind), excluding a freeze."""
    return clip["beats"] * bl - freeze_s(clip, bl)


def forward_time(clip, bl):
    """Timeline seconds of forward footage (the source window is this × speed)."""
    t = motion_time(clip, bl)
    return t * REWIND_SPEED / (REWIND_SPEED + 1) if (clip.get("fx") or {}).get("rewind") else t


def span_from_forward(clip, bl, fwd):
    """Total timeline seconds given forward-footage seconds (inverse of forward_time)."""
    fx = clip.get("fx") or {}
    t = fwd * (1 + 1 / REWIND_SPEED) if fx.get("rewind") else fwd
    return t + freeze_s(clip, bl)


def post_filters(clip, fps, W, H, bl):
    """Filters applied after the clip's time remap (setpts) and fps."""
    fx, f = clip.get("fx") or {}, []
    if fx.get("rewind"):
        f.append(f"split[fw][rw];[rw]reverse,setpts=(PTS-STARTPTS)/{REWIND_SPEED:g}[rv];"
                 f"[fw][rv]concat=n=2:v=1:a=0,fps={fps}")
    if fx.get("freeze"):
        f.append(f"tpad=stop_mode=clone:stop_duration={freeze_s(clip, bl):.4f}")
    if fx.get("punch") is not None:
        p, z = fx["punch"], PUNCH_ZOOM
        f.append(f"scale=w='iw*if(gte(t,{p:.3f}),{z},1)':h='ih*if(gte(t,{p:.3f}),{z},1)':eval=frame,"
                 f"crop={W}:{H}")
    return f


TOL = 1e-3


def load(path):
    with open(path) as f:
        return json.load(f)


def save(edl, path):
    with open(path, "w") as f:
        json.dump(edl, f, indent=2)


def beat_len(edl_or_music):
    """Seconds per beat, from an edl or a music window dict."""
    m = edl_or_music.get("music", edl_or_music)
    return 60.0 / m["bpm"]


def retime(edl):
    t, bl = 0.0, beat_len(edl)
    for i, c in enumerate(edl["clips"], 1):
        c["id"], c["timeline_start"] = i, round(t, 4)
        t += c["beats"] * bl
    return edl


def motion_at(clip, t):
    w = clip.get("act_win")
    if not w:
        return 0.0
    i = int(round((t - clip.get("act_win_t0", 0)) * 10))
    return float(w[i]) if 0 <= i < len(w) else 0.0


def set_ramp(clip, bl):
    """Speed ramp on a real rep: normal lead-in → slow through the drive and lockout → normal.
    clip["ramp"] = [a, b, s]: a s of source at 1x, b s at speed s, the rest at 1x; total = beats*bl."""
    r, T = clip["rep"], forward_time(clip, bl)
    b0, b1 = r["start"] - 0.05, r["top"] + 0.15
    b, s, lead = b1 - b0, 0.5, min(0.4, T * 0.15, max(b0, 0.0))     # can't lead in before the file starts
    rest = T - lead - b / s
    if rest < 0:
        s = b / max(T - lead, 0.2)
        rest = 0.0
        if s >= 0.9:                                # rep too long to slow down: plain clip
            clip.pop("ramp", None)
            return None
    clip["ramp"] = [round(lead, 4), round(b, 4), round(s, 4)]
    clip["in"] = round(max(b0 - lead, 0.0), 4)
    clip["out"] = round(clip["in"] + lead + b + rest, 4)
    return clip


def timeline_at(clip: dict, t: float) -> float:
    """Source time t → seconds after the clip's cut (forward footage; ramp = 1x · slow · 1x)."""
    d = t - clip["in"]
    if not clip.get("ramp"):
        return d / clip["speed"]
    a, b, s = clip["ramp"]
    return min(d, a) + min(max(d - a, 0), b) / s + max(d - a - b, 0)


def source_span(clip: dict, bl: float) -> float:
    """Timeline seconds this clip occupies, computed from its source window (ramps + fx included)."""
    return span_from_forward(clip, bl, timeline_at(clip, clip["out"]))


def set_inout(clip, bl):
    """Place in/out. With a real rep: enter as the movement starts, fastest drive frame on a beat.
    Otherwise: enter where activity is highest, rep peak on a beat. Stays inside the set (or file)."""
    if clip.get("ramp") is not None and clip.get("rep"):
        if set_ramp(clip, bl):
            return clip
        clip["ramp"] = None
        if clip.get("section") == "hero":     # too short to ramp: a hero still gets slow-mo
            clip["speed"] = 0.5
    dur = forward_time(clip, bl) * clip["speed"]
    if clip.get("pin_end"):                    # an exact moment: end precisely where the editor said
        clip["in"] = round(max(clip["pin_end"] - dur, 0.0), 4)
        clip["out"] = round(clip["in"] + dur, 4)
        return clip
    step = bl * clip["speed"]
    rep = clip.get("rep")
    if rep:
        anchor = rep["drive"]
        if clip["speed"] < 1:
            lead = max(0.05, anchor - rep["start"] + 0.08)
        else:
            ks = [k * step for k in range(0 if clip["beats"] == 1 else 1, clip["beats"])] or [0.0]
            lead = min(ks, key=lambda L: abs((anchor - L) - (rep["start"] - 0.08)))
    else:
        anchor = clip["peak"]
        if clip["speed"] < 1:
            opts = [x * 0.1 for x in range(1, 21)]
        elif clip["beats"] >= 2:
            opts = [k * step for k in range(1, clip["beats"])]
        else:
            opts = [dur * f for f in (0.3, 0.5, 0.7)]
        lead = max(opts, key=lambda L: (motion_at(clip, anchor - L), -L))
    lo, hi = clip["bounds"]
    if hi - lo < dur:
        lo, hi = clip["limit"]
    i = min(max(anchor - lead, lo), hi - dur)
    clip["in"] = round(max(i, 0.0), 4)
    clip["out"] = round(clip["in"] + dur, 4)
    return clip


def frame_bounds(edl):
    """Per clip (start_frame, n_frames): rounding cumulative times keeps every cut within ±1 frame."""
    fps, bl, out, t = edl["fps"], beat_len(edl), [], 0.0
    for c in edl["clips"]:
        a, t = round(t * fps), t + c["beats"] * bl
        out.append((a, round(t * fps) - a))
    return out


def cut_frames(edl):
    """Per clip (start_frame, n_frames, lead_s) with the optional cut offset applied.

    edl["cut_offset"] (frames, e.g. -1) moves every interior cut that many frames off the beat;
    lead_s says how much earlier (s, timeline) the clip's content must start to keep its action in place.
    """
    off, fps = int(edl.get("cut_offset", 0)), edl["fps"]
    nominal = frame_bounds(edl)
    starts = [a + (off if i else 0) for i, (a, _) in enumerate(nominal)]
    end = nominal[-1][0] + nominal[-1][1]
    return [(s, (starts[i + 1] if i + 1 < len(starts) else end) - s, (nominal[i][0] - s) / fps)
            for i, s in enumerate(starts)]


def problems(edl):
    """List of invariant / rule violations (empty = OK)."""
    p, bl, t = [], beat_len(edl), 0.0
    for c in edl["clips"]:
        if abs(c["timeline_start"] - t) > TOL:
            p.append(f"clip {c['id']}: not contiguous")
        if abs(source_span(c, bl) - c["beats"] * bl) > 2 * TOL:
            p.append(f"clip {c['id']}: source span != beats*beat (speed/ramp)")
        if c["beats"] < 1:
            p.append(f"clip {c['id']}: beats < 1")
        t += c["beats"] * bl
    if abs(t - edl["music"]["duration"]) > TOL:
        p.append(f"total {t:.3f}s != music.duration {edl['music']['duration']:.3f}s")
    cl = edl["clips"]
    for a, b in zip(cl, cl[1:]):
        if a.get("exercise") and a.get("exercise") == b.get("exercise"):
            p.append(f"clips {a['id']},{b['id']}: same exercise {a['exercise']}")
    for i, a in enumerate(cl):
        for b in cl[i + 1:]:
            if a["source"] == b["source"] and abs(a["peak"] - b["peak"]) < 10 and a.get("cand") != "manual":
                p.append(f"clips {a['id']},{b['id']}: same source <10 s apart")
    return p
