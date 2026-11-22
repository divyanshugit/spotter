"""Deterministic inspection tools for the editor: measured facts instead of guesses.

check     → ≤30-line table of per-clip measurements + automatic flags
timeline  → one PNG: music energy, beats, cuts, sections, per-clip effort
strip N   → one PNG row: 6 frames across clip N with the detected pose drawn on
"""
import tempfile
import cv2
import numpy as np
from spotter.core import config as C
from spotter.analyse.video import analysis
from spotter.core.edl import beat_len, cut_frames
from spotter.core.ff import ffmpeg
from spotter.edit.render import crop_filter, meta




def timeline_png(edl, out, track=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mu, bl = edl["music"], beat_len(edl)
    fig, ax = plt.subplots(2, 1, figsize=(16, 4), dpi=100, sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    if track:
        bt, en = np.asarray(track["beats"]), np.asarray(track["energy"])
        m = (bt >= mu["start"]) & (bt <= mu["start"] + mu["duration"])
        ax[0].plot(bt[m] - mu["start"], en[m], color="#555", lw=1.5, label="music energy")
    colors = dict(intro="#9ecae1", build="#6baed6", burst="#fd8d3c", hero="#e6550d", peak="#de2d26",
                  breather="#a1d99b", final="#756bb1")
    for c in edl["clips"]:
        t0, w = c["timeline_start"], c["beats"] * bl
        col = colors.get(c.get("section"), "#ccc")
        ax[1].bar(t0, c.get("effort", 0), width=w, align="edge", color=col, edgecolor="k", lw=0.5)
        ax[1].text(t0 + w / 2, 0.02, str(c["id"]) + ("S" if c["speed"] < 1 else ""), ha="center", fontsize=7)
        for a in ax:
            a.axvline(t0, color=col, lw=1)
    for k in range(int(mu["duration"] / bl) + 1):
        ax[0].axvline(k * bl, color="#ddd", lw=0.5 if k % 4 else 1.0, zorder=0)
    if mu.get("drop_beat") is not None:
        ax[0].axvline(mu["drop_beat"] * bl, color="r", ls="--", lw=1.5, label="drop")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].set_ylabel("effort")
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("timeline (s) · colour = section")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28)]


def strip_png(edl, n, out, k=6, w=200):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from spotter.analyse.video import model_path
    c = edl["clips"][n - 1]
    ow, oh = C.SIZES[edl["format"]]
    h = int(w * oh / ow) // 2 * 2
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())),
                                        running_mode=vision.RunningMode.IMAGE, num_poses=1)
    tiles = []
    with vision.PoseLandmarker.create_from_options(opts) as pl, tempfile.TemporaryDirectory() as d:
        for i, t in enumerate(np.linspace(c["in"], c["out"], k)):
            p = f"{d}/{i}.png"
            ffmpeg(["-ss", f"{t:.3f}", "-i", c["source"], "-frames:v", "1",
                    "-vf", f"{crop_filter(c, meta(c['source']), edl['format'])},scale={w}:{h}", p])
            img = cv2.imread(p)
            if img is None:
                img = np.zeros((h, w, 3), np.uint8)
            res = pl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            if res.pose_landmarks:
                L = res.pose_landmarks[0]
                pt = lambda j: (int(L[j].x * w), int(L[j].y * h))
                for a, b in EDGES:
                    if L[a].visibility > 0.5 and L[b].visibility > 0.5:
                        cv2.line(img, pt(a), pt(b), (0, 255, 0), 2, cv2.LINE_AA)
            mark = "PEAK" if abs(t - c.get("peak", -9)) < (c["out"] - c["in"]) / (2 * k) else ""
            cv2.putText(img, f"{t - c['in']:.2f}s {mark}", (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
    cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


def sets_overview(vids, out, w=160):
    """One thumbnail per detected set across all videos (catalogue of what exercises exist)."""
    from spotter.analyse import pose as A
    rows, thumbs = [], []
    for v in vids:
        an = analysis(v)
        if not an:
            continue
        fps, m = an["sample_fps"], meta(v)
        for i0, i1 in A.sets(an["activity"], fps):
            t0, t1 = i0 / fps, i1 / fps
            rows.append((f"s{len(rows) + 1}", v, t0, t1))
    for sid, v, t0, t1 in rows[:30]:
        m = meta(v)
        h = int(w * m["height"] / m["width"]) // 2 * 2
        with tempfile.TemporaryDirectory() as d:
            ffmpeg(["-ss", f"{(t0 + t1) / 2:.2f}", "-i", v, "-frames:v", "1", "-vf", f"scale={w}:{h}", f"{d}/x.png"])
            img = cv2.imread(f"{d}/x.png")
        img = cv2.resize(img if img is not None else np.zeros((h, w, 3), np.uint8), (w, int(w * 16 / 9)))
        for col, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(img, sid, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, th + 1, cv2.LINE_AA)
        thumbs.append(img)
    cols = min(10, len(thumbs))
    blank = np.zeros_like(thumbs[0])
    thumbs += [blank] * (-len(thumbs) % cols)
    sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return rows, out


def scan_video(src, out, every=None, w=110, cols=12, max_tiles=72, start=0.0, end=None):
    """Timestamped grid of one video (a frame every few seconds) so the editor can see what happens when."""
    import subprocess

    from spotter.core.ff import QUIET
    m = meta(src)
    end = min(end or m["duration"], m["duration"])
    every = every or max(1.0, (end - start) / max_tiles)
    h = int(w * m["height"] / m["width"]) // 2 * 2
    p = subprocess.run(["ffmpeg", *QUIET, "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", src, "-an", "-vf", f"fps=1/{every:g},scale={w}:{h}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    n = len(p.stdout) // (w * h * 3)
    tiles = []
    for i in range(n):
        im = np.frombuffer(p.stdout[i * w * h * 3:(i + 1) * w * h * 3], np.uint8).reshape(h, w, 3).copy()
        t = start + i * every
        label = f"{int(t // 60)}:{int(t % 60):02d}"
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(im, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, th, cv2.LINE_AA)
        tiles.append(im)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return out, every


def cut_sheet(edl, video, out, w=90):
    """Every cut as a pair: last frame before | first frame after (from the rendered montage)."""
    import subprocess

    from spotter.core.ff import QUIET
    cf = cut_frames(edl)
    bounds = [s for s, _, _ in cf[1:]]
    ow, oh = C.SIZES[edl["format"]]
    h = int(w * oh / ow) // 2 * 2
    # decode every frame small and index directly (the select filter's frame counter is unreliable)
    p = subprocess.run(["ffmpeg", *QUIET, "-i", str(video), "-vf", f"scale={w}:{h}", "-fps_mode", "passthrough",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    sz = w * h * 3
    fr = [np.frombuffer(p.stdout[i * sz:(i + 1) * sz], np.uint8).reshape(h, w, 3).copy()
          for i in range(len(p.stdout) // sz)]
    idx = dict(enumerate(fr))
    pairs = []
    for k, b in enumerate(bounds, 1):
        a_, b_ = idx.get(b - 1, np.zeros((h, w, 3), np.uint8)), idx.get(b, np.zeros((h, w, 3), np.uint8))
        gap = np.full((h, 3, 3), 255, np.uint8)
        pair = np.hstack([a_, gap, b_])
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(pair, f"{k}|{k + 1}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th, cv2.LINE_AA)
        pairs.append(np.pad(pair, ((0, 0), (0, 8), (0, 0))))
    cols = min(8, len(pairs))
    pairs += [np.zeros_like(pairs[0])] * (-len(pairs) % cols)
    sheet = np.vstack([np.hstack(pairs[r:r + cols]) for r in range(0, len(pairs), cols)])
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


def labeled_sheet(entries, out, w=150):
    """Verification sheet: one thumbnail per usable set, numbered, with its label burned in."""
    tiles = []
    for k, e in enumerate(entries[:30], 1):
        m = meta(e["source"])
        h = int(w * m["height"] / m["width"]) // 2 * 2
        with tempfile.TemporaryDirectory() as d:
            ffmpeg(["-ss", f"{(e['t0'] + e['t1']) / 2:.2f}", "-i", e["source"], "-frames:v", "1",
                    "-vf", f"scale={w}:{h}", f"{d}/x.png"])
            img = cv2.imread(f"{d}/x.png")
        img = cv2.resize(img if img is not None else np.zeros((h, w, 3), np.uint8), (w, int(w * 16 / 9)))
        tag = "M" if not e.get("auto") else ""
        for y, txt in ((18, f"{k} {tag}"), (int(w * 16 / 9) - 10, e["name"][:14])):
            for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, txt, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th + 1, cv2.LINE_AA)
        tiles.append(img)
    cols = min(10, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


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
