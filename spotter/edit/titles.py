"""Font lookup for titles (drawn with Pillow in typo.py; no ffmpeg drawtext needed).

Typography that lives inside the shot.

Big condensed caps sit *behind* the athlete: a per-frame body mask (MediaPipe pose segmentation)
cuts the letters wherever the person is, so head and shoulders pass in front of the word.
Letters rise in one by one with a soft ease, the word pushes in slowly with the clip, and a
touch of blur + grain makes the type share the footage's texture instead of floating on top.
"""
from pathlib import Path
from PIL import ImageFont
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw
from spotter.core.ff import QUIET


FONTS = ["/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
         "/System/Library/Fonts/Avenir Next Condensed.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"]


def font(size):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


TYPO_VERSION = 6                                  # bump when the text design changes → titled clips re-render


# Inks (BGR, opacity, shadow): text should belong to the scene's light, not float as flat digital white.
INKS = {
    "charcoal": dict(color=(26, 24, 22), alpha=0.88, shadow=0.0),    # matches black roof steel; strongest on bright roofs
    "bone": dict(color=(200, 214, 229), alpha=0.95, shadow=0.45),    # warm, sunlit off-white with real depth
}


def read_frames(path, W, H):
    p = subprocess.Popen(["ffmpeg", *QUIET, "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    n = W * H * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        p.stdout.close()
        p.wait()


def person_masks(path, W, H, fps):
    """Soft person masks at 1/4 size, temporally smoothed (no flicker), slightly dilated."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from spotter.analyse.video import model_path
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1,
                                        output_segmentation_masks=True)
    w, h = W // 4, H // 4
    masks, prev = [], None
    with vision.PoseLandmarker.create_from_options(opts) as pl:
        for i, fr in enumerate(read_frames(path, W, H)):
            small = cv2.cvtColor(cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            res = pl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=small), int(i * 1000 / fps))
            m = res.segmentation_masks[0].numpy_view()[..., 0].copy() if res.segmentation_masks else np.zeros((h, w), np.float32)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            prev = m if prev is None else 0.55 * m + 0.45 * prev
            masks.append(prev.astype(np.float32))
    return masks


def layout(text, masks, W, H, style):
    """Font size and position: fill the width, sit at head/shoulder height so the athlete overlaps it."""
    union = (np.mean(masks, 0) > 0.35) if masks else np.zeros((4, 4), bool)
    rows = np.where(union.any(1))[0]
    top, bot = (rows[0] / union.shape[0] * H, rows[-1] / union.shape[0] * H) if len(rows) else (0.3 * H, 0.8 * H)
    big = style == "title"
    width_share, max_h = (0.90, 0.30) if big else (0.62, 0.11)
    size = int(H * max_h)
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    while size > 20:
        fnt = font(size)
        track = int(size * 0.02)
        tw = sum(probe.textlength(ch, font=fnt) + track for ch in text) - track
        if tw <= W * width_share:
            break
        size = int(size * 0.94)
    asc, desc = fnt.getmetrics()
    cap = asc * 0.72
    if big:
        # Find the band where the athlete overlaps the word just enough for depth (~20% of it covered)
        # but it stays readable: head height on full-body shots, open floor when the top is cropped.
        cov = (np.mean(masks, 0) if masks else np.zeros((4, 4))) > 0.35
        gh = cov.shape[0]
        x_lo, x_hi = int((W - tw) / 2 / W * cov.shape[1]), int((W + tw) / 2 / W * cov.shape[1])
        best = None
        for cyf in np.linspace(0.12 + cap / H / 2, 0.86 - cap / H / 2, 40):
            r0, r1 = int((cyf - cap / H / 2) * gh), max(int((cyf + cap / H / 2) * gh), int((cyf - cap / H / 2) * gh) + 1)
            c = float(cov[r0:r1, x_lo:x_hi].mean()) if r1 > r0 else 0.0
            score = abs(c - 0.2) + 0.15 * abs(cyf - 0.3)          # prefer some overlap, then the upper frame
            if best is None or score < best[0]:
                best = (score, cyf)
        cy = best[1] * H
        x0 = (W - tw) / 2
    else:
        cy = float(np.clip(top + 0.55 * (bot - top), 0.35 * H, 0.80 * H))   # torso level, left-aligned
        x0 = 0.07 * W
    return fnt, track, x0, cy - asc + cap / 2, cap


def letter_layers(text, fnt, track, x0, y0, W, H):
    """Each letter on its own full-size alpha layer (cropped to its bbox for speed)."""
    out, x = [], x0
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    for ch in text:
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).text((x, y0), ch, font=fnt, fill=255)
        a = np.asarray(im, np.float32) / 255
        ys, xs = np.nonzero(a)
        if len(ys):
            y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            out.append((a[y1:y2, x1:x2], y1, x1))
        x += probe.textlength(ch, font=fnt) + track
    return out


def ease(p):
    return 1 - (1 - np.clip(p, 0, 1)) ** 3


def kicker_layer(text, W, H, cx, top):
    """Small, wide-tracked line ("WELCOME TO") centred above the main word, in front of the athlete."""
    fnt = font(int(H * 0.030))
    track = int(H * 0.030 * 0.45)
    d = ImageDraw.Draw(Image.new("L", (8, 8)))
    tw = sum(d.textlength(ch, font=fnt) + track for ch in text) - track
    asc, _ = fnt.getmetrics()
    im = Image.new("L", (W, H), 0)
    dd, x = ImageDraw.Draw(im), cx - tw / 2
    y = max(8, top - asc * 1.15)                                  # kicker baseline sits just above the word
    for ch in text:
        dd.text((x, y), ch, font=fnt, fill=255)
        x += dd.textlength(ch, font=fnt) + track
    rule_y = int(y + asc * 1.25)
    dd.rectangle([int(cx - 26), rule_y, int(cx + 26), rule_y + max(2, H // 900)], fill=255)
    return np.asarray(im, np.float32) / 255


def composite(base, out, text, style, W, H, fps, enc, ink="bone"):
    """base: lossless graded clip → out: same clip with the word living behind the athlete.
    "Welcome to|Sunday" → small kicker line first, then the big word rises in behind the athlete."""
    spec = INKS.get(ink, INKS["charcoal"])
    kicker, _, text = text.rpartition("|")
    text, kicker = text.upper().strip(), kicker.upper().strip()
    masks = person_masks(base, W, H, fps)
    n = len(masks)
    dur = n / fps
    fnt, track, x0, y0, cap = layout(text, masks, W, H, style)
    letters = letter_layers(text, fnt, track, x0, y0, W, H)
    ink_top = min(ly for _, ly, _ in letters) if letters else y0     # real top edge of the drawn word
    kick = kicker_layer(kicker, W, H, W / 2, ink_top - H * 0.012) if kicker else None
    delay = 0.35 if kicker else 0.0                               # kicker lands first, then the word
    rise, stagger, settle = 0.07 * cap, min(0.05, dur / 12 / max(1, len(letters))), min(0.38, dur / 3)
    rng = np.random.default_rng(7)
    cmd = ["ffmpeg", *QUIET, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", *enc, "-r", str(fps), "-video_track_timescale", "15360", str(out)]
    w = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cx, cy = W / 2, y0 + cap / 2
    kick_spec = None
    for i, fr in enumerate(read_frames(base, W, H)):
        t = i / fps
        layer = np.zeros((H, W), np.float32)
        for k, (a, ly, lx) in enumerate(letters):
            e = ease((t - 0.04 - delay - k * stagger) / settle)
            if e <= 0:
                continue
            dy = int(round((1 - e) * rise))
            y1, y2 = ly + dy, min(H, ly + dy + a.shape[0])
            layer[y1:y2, lx:lx + a.shape[1]] = np.maximum(layer[y1:y2, lx:lx + a.shape[1]], a[:y2 - y1] * e)
        s = 1.0 + 0.045 * t / max(dur, 1e-3)                     # slow push-in with the shot
        M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
        layer = cv2.warpAffine(layer, M, (W, H), flags=cv2.INTER_LINEAR)
        layer = cv2.GaussianBlur(layer, (0, 0), 0.9)             # match the footage's softness
        fade = float(np.clip((dur - t) / 0.22, 0, 1))
        m = cv2.resize(masks[min(i, n - 1)], (W, H), interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (0, 0), 2.5)                     # feathered edge around the athlete
        alpha = layer * (1 - np.clip(m, 0, 1)) * 0.93
        if kick is not None and kick_spec is None:                # pick the kicker ink from what's behind it
            region = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[kick > 0.3]
            kick_spec = INKS["charcoal"] if region.size and region.mean() > 120 else INKS["bone"]
        alpha = alpha * fade
        f32 = fr.astype(np.float32)
        if spec["shadow"] > 0:                                    # soft drop shadow: depth, separation from sky
            sh = cv2.GaussianBlur(np.roll(alpha, int(H * 0.007), 0), (0, 0), H * 0.011) * spec["shadow"]
            sh = sh * (1 - np.clip(m, 0, 1))                      # text is behind the athlete → so is its shadow
            f32 = f32 * (1 - sh[..., None])
        a3 = (alpha * spec["alpha"] / 0.93)[..., None]
        col = np.array(spec["color"], np.float32) + rng.normal(0, 5, (H, W, 1)).astype(np.float32)   # shared grain
        comp = f32 * (1 - a3) + col * a3
        if kick is not None:                                      # kicker sits in front: no occlusion
            ka = (kick * kick_spec["alpha"] * float(ease((t - 0.02) / 0.3)) * fade)[..., None]
            comp = comp * (1 - ka) + np.array(kick_spec["color"], np.float32) * ka
        w.stdin.write(np.clip(comp, 0, 255).astype(np.uint8).tobytes())
    w.stdin.close()
    if w.wait():
        raise RuntimeError("text composite encode failed")
