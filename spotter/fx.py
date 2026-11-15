"""In-clip effects, timed so the clip still fills exactly its beats.

clip["fx"] = {"freeze": beats, "rewind": true, "punch": seconds}
  freeze → hold the last frame for N beats (the lockout); motion time shrinks by that much
  rewind → play forward, then snap back in reverse at 2x (forward = 2/3 of motion time)
  punch  → 1.12x scale jump at `punch` seconds into the clip (put it on a beat)
"""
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


def post_filters(clip, fps, W, H):
    """Filters applied after the clip's time remap (setpts) and fps."""
    fx, f = clip.get("fx") or {}, []
    if fx.get("rewind"):
        f.append(f"split[fw][rw];[rw]reverse,setpts=(PTS-STARTPTS)/{REWIND_SPEED:g}[rv];"
                 f"[fw][rv]concat=n=2:v=1:a=0,fps={fps}")
    if fx.get("freeze"):
        f.append(f"tpad=stop_mode=clone:stop_duration={fx['freeze_s']:.4f}")
    if fx.get("punch") is not None:
        p, z = fx["punch"], PUNCH_ZOOM
        f.append(f"scale=w='iw*if(gte(t,{p:.3f}),{z},1)':h='ih*if(gte(t,{p:.3f}),{z},1)':eval=frame,"
                 f"crop={W}:{H}")
    return f
