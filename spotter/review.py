"""Contact sheet (≤30 thumbs, 160 px, numbered, ≤1600 px wide) and report.md."""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .ff import ffmpeg
from .render import crop_filter, meta


def thumb(clip, fmt, w=160):
    ow, oh = C.SIZES[fmt]
    h = int(w * oh / ow) // 2 * 2
    t = clip.get("peak", (clip["in"] + clip["out"]) / 2)
    t = min(max(t, clip["in"]), clip["out"])
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/t.png"
        ffmpeg(["-ss", f"{t:.3f}", "-i", clip["source"], "-frames:v", "1",
                "-vf", f"{crop_filter(clip, meta(clip['source']), fmt)},scale={w}:{h}", p])
        img = cv2.imread(p)
    return img if img is not None else np.zeros((h, w, 3), np.uint8)


def contact_sheet(edl, out, ids=None, cols=10):
    clips = [c for c in edl["clips"] if ids is None or c["id"] in ids][:30]
    thumbs = [thumb(c, edl["format"]) for c in clips]
    if not thumbs:
        raise RuntimeError("no clips selected")
    h, w = thumbs[0].shape[:2]
    cols = min(cols, len(thumbs))
    rows = -(-len(thumbs) // cols)
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, (c, im) in enumerate(zip(clips, thumbs)):
        im = cv2.resize(im, (w, h))
        label = f"{c['id']}" + (" S" if c["speed"] < 1 else "")
        for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(im, label, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, th, cv2.LINE_AA)
        r, q = divmod(k, cols)
        sheet[r * h:(r + 1) * h, q * w:(q + 1) * w] = im
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


def mmss(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def report(edl, out):
    mu = edl["music"]
    lines = [f"# Montage report\n", f"Music: `{mu['file']}` from {mmss(mu['start'])}, {mu['duration']:.2f}s, "
             f"{mu['bpm']:.2f} BPM, drop at beat {mu.get('drop_beat')}\n",
             "| # | at | beats | speed | source | in–out | exercise | score | why |", "|---|---|---|---|---|---|---|---|---|"]
    for c in edl["clips"]:
        lines.append(f"| {c['id']} | {c['timeline_start']:.2f} | {c['beats']} | {c['speed']:g} | {Path(c['source']).name} "
                     f"| {mmss(c['in'])}–{mmss(c['out'])} | {c.get('exercise')} | {c['score']:.2f} | {c['why']} |")
    Path(out).write_text("\n".join(lines) + "\n")
    return out
