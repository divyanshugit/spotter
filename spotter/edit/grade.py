"""Colour pipeline, in a colourist's order: correct → match → look → finish.

1. Correct  · expose for the ATHLETE (pose bounding box), not the frame: backlit gym footage has a bright
              roof, so frame averages drag the person into silhouette. A lift curve raises the subject to a
              shared skin level and rolls highlights off instead of darkening everything.
            · white balance from the rubber floor (a known neutral), not gray-world on a green-heavy frame.
2. Match    · every clip targets the same subject level → no brightness jumps on cuts.
3. Look     · colour by range, never globally: skin (reds/yellows) protected and slightly warmed,
              sky/roof (cyans/blues) cooled and calmed, foliage desaturated → athlete separates from the gym.
4. Finish   · gentle vignette, fine grain, light top/bottom fades (applied after speed so grain stays alive).
"""
import tempfile
from pathlib import Path
import cv2
import numpy as np
from spotter.core.ff import ffmpeg


SUBJECT_TARGET = 0.54          # subject mean gray (0..1) after correction ≈ L* 52: healthy skin on screen


MAX_LIFT = 1.8                 # never brighten the subject more than this (noise / banding)


_stats = {}


def _bbox_at(src, t):
    from spotter.analyse.video import analysis
    an = analysis(src)
    if not an:
        return 0.5, 0.5, 0.3, 0.6
    i = min(int(t * an["sample_fps"]), an["n"] - 1)
    return an["cx"][i], an["cy"][i], max(an["bw"][i], 0.08), max(an["bh"][i], 0.15)


def subject_stats(clip):
    """(subject gray 0..1, floor BGR 0..1) from a frame at the clip's peak, measured on the athlete."""
    t = min(max(clip.get("peak", clip["in"]), clip["in"]), clip["out"])
    key = (clip["source"], round(t, 2))
    if key not in _stats:
        with tempfile.TemporaryDirectory() as d:
            ffmpeg(["-ss", f"{t:.3f}", "-i", clip["source"], "-frames:v", "1", "-vf", "scale=270:-2", f"{d}/s.png"])
            img = cv2.imread(f"{d}/s.png")
        if img is None:
            _stats[key] = (SUBJECT_TARGET, (0.5, 0.5, 0.5))
        else:
            h, w = img.shape[:2]
            cx, cy, bw, bh = _bbox_at(clip["source"], t)
            x0, x1 = int(w * (cx - bw * 0.3)), int(w * (cx + bw * 0.3))      # inner torso/limbs, not background
            y0, y1 = int(h * (cy - bh * 0.35)), int(h * (cy + bh * 0.35))
            sub = img[max(0, y0):max(y0 + 2, y1), max(0, x0):max(x0 + 2, x1)].astype(np.float32) / 255
            floor = img[int(h * 0.90):, :].reshape(-1, 3).astype(np.float32) / 255
            _stats[key] = (float(sub.mean()), tuple(float(v) for v in np.median(floor, 0)))
    return _stats[key]


def correct_filters(stats):
    """White balance from the floor + a subject-exposure lift curve with highlight roll-off."""
    subj, (fb, fg, fr) = stats
    gray = (fb + fg + fr) / 3
    gain = lambda c: float(np.clip(1 + 0.7 * (gray / max(c, 1e-3) - 1), 0.9, 1.1))
    x = float(np.clip(subj, 0.08, 0.85))
    y = float(np.clip(SUBJECT_TARGET, x, min(0.9, x * MAX_LIFT)))      # only lift; never darken the athlete
    mid_x, mid_y = (x + 0.85) / 2, (y + 0.88) / 2
    pts = [(0, 0.015), (x * 0.5, y * 0.5), (x, y), (mid_x, max(mid_y, y + 0.02)), (0.85, 0.88), (1, 0.97)]
    pts = [p for i, p in enumerate(pts) if i == 0 or p[0] > pts[i - 1][0] + 0.01]
    curve = " ".join(f"{a:.3f}/{b:.3f}" for a, b in pts)
    return [f"colorchannelmixer=rr={gain(fr):.3f}:gg={gain(fg):.3f}:bb={gain(fb):.3f}", f"curves=master='{curve}'"]


# selectivecolor adjusts C M Y K per colour range (relative). Skin = reds/yellows; sky/roof = cyans/blues.
LOOKS = {
    "clean": dict(look=[], finish=[], fade=0.0),
    "film": dict(look=["huesaturation=saturation=-0.30:colors=g",
                       "selectivecolor=reds='-0.03 0.02 0.05 0':yellows='0 0.02 0.04 0':"
                       "cyans='0.08 0 -0.06 0.04':blues='0.06 0 -0.05 0.05'",
                       "eq=contrast=1.04:saturation=1.04"],
                 finish=["vignette=angle=PI/7", "noise=alls=4:allf=t"], fade=0.55),
    "moody": dict(look=["huesaturation=saturation=-0.40:colors=g",
                        "selectivecolor=reds='-0.02 0.02 0.04 0':cyans='0.12 0 -0.08 0.08':blues='0.10 0 -0.08 0.10'",
                        "eq=contrast=1.08:saturation=0.95"],
                  finish=["vignette=angle=PI/6", "noise=alls=6:allf=t"], fade=0.75),
    "golden": dict(look=["huesaturation=saturation=-0.20:colors=g",
                         "selectivecolor=reds='-0.04 0.03 0.08 0':yellows='-0.02 0.02 0.08 0':blues='0 0 0.03 0'",
                         "eq=contrast=1.03:saturation=1.06"],
                   finish=["vignette=angle=PI/8", "noise=alls=3:allf=t"], fade=0.4),
}


def base_filters(clip, grade):
    """Correct + match + look (applied at source resolution, before speed changes)."""
    look = LOOKS.get(grade.get("look", "film"), LOOKS["film"])
    f = correct_filters(subject_stats(clip)) + list(look["look"])
    if grade.get("lut"):
        f.append(f"lut3d=file={grade['lut']}")
    return f


VIGNETTE = {"clean": 0.0, "film": 0.30, "moody": 0.40, "golden": 0.22}   # max corner darkening (never black)


def finish_png(W, H, fade, vig, u, v):
    """One cached overlay: light top/bottom edge fades + a soft radial vignette centred on the athlete.
    Drawn by hand (ffmpeg's vignette turns far corners pure black when its centre is moved)."""
    from spotter.core import config as C
    key = f"fin_{W}x{H}_{fade:.2f}_{vig:.2f}_{u:.2f}_{v:.2f}.png"
    p = Path(C.CACHE).resolve() / key
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        y = np.linspace(0, 1, H)[:, None]
        x = np.linspace(0, 1, W)[None, :]
        top, bot = np.clip(1 - y / 0.16, 0, 1) ** 2, np.clip((y - 0.80) / 0.20, 0, 1) ** 1.8
        edges = np.maximum(top * 0.7, bot * 0.9) * fade
        d = np.sqrt(((x - u) / 0.75) ** 2 + ((y - v) / 0.95) ** 2)             # elliptical, frame-shaped
        radial = np.clip((d - 0.35) / 0.65, 0, 1) ** 1.6 * vig
        a = 1 - (1 - np.broadcast_to(edges, (H, W))) * (1 - radial)
        img = np.zeros((H, W, 4), np.uint8)
        img[..., 3] = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(p), img)
    return p


def finish(chain_so_far, grade, W, H, center=(0.5, 0.5)):
    """Append finishing (grain + one overlay of edge fades and an athlete-centred vignette)."""
    name = grade.get("look", "film")
    look = LOOKS.get(name, LOOKS["film"])
    grain = [x for x in look["finish"] if not x.startswith("vignette")]
    vf = ",".join([chain_so_far, *grain]) if grain else chain_so_far
    vig, fade = VIGNETTE.get(name, 0.3), look["fade"]
    if vig > 0 or fade > 0:
        u, v = round(center[0], 2), round(center[1], 2)
        vf += f"[lk];movie={finish_png(W, H, fade, vig, u, v)},format=rgba[gr];[lk][gr]overlay"
    return vf
