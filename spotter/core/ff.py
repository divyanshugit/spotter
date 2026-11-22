"""Quiet ffmpeg/ffprobe wrappers. Every command is logged to the run's ffmpeg.log.

ffprobe metadata: duration, fps, display resolution (rotation applied).
"""
import json
import os
import shlex
import subprocess
from collections.abc import Iterator

import numpy as np

for _d in ("/opt/homebrew/bin", "/usr/local/bin"):          # Homebrew may not be on PATH
    if os.path.isdir(_d) and _d not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = _d + ":" + os.environ.get("PATH", "")


QUIET = ["-hide_banner", "-loglevel", "error", "-nostats"]


_log = None


def set_log(path):
    global _log
    _log = str(path)


def ffmpeg(args):
    cmd = ["ffmpeg", *QUIET, "-y", *args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if _log:
        with open(_log, "a") as f:
            f.write(shlex.join(cmd) + "\n" + p.stderr)
    if p.returncode:
        tail = p.stderr.strip().splitlines()[-1:] or ["(no stderr)"]
        raise RuntimeError(f"ffmpeg failed: {tail[0]} (see {_log})")


def decode(path, w: int, h: int, vf: str = "", pix: str = "bgr24", ss: float | None = None,
           t: float | None = None) -> Iterator[np.ndarray]:
    """Yield raw frames (h, w, channels). Raises if ffmpeg fails, so a broken decode is never cached."""
    ch = {"gray": 1, "rgb24": 3, "bgr24": 3}[pix]
    seek = (["-ss", f"{ss:.3f}"] if ss is not None else []) + (["-t", f"{t:.3f}"] if t is not None else [])
    scale = f"scale={w}:{h}"
    cmd = ["ffmpeg", *QUIET, *seek, "-i", str(path), "-an", "-vf", f"{vf},{scale}" if vf else scale,
           "-f", "rawvideo", "-pix_fmt", pix, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n, done = w * h * ch, False
    try:
        while len(buf := p.stdout.read(n)) == n:
            yield np.frombuffer(buf, np.uint8).reshape(h, w, ch) if ch > 1 else np.frombuffer(buf, np.uint8).reshape(h, w)
        done = True
    finally:
        p.stdout.close()
        err = p.stderr.read().decode(errors="replace").strip()
        p.stderr.close()
        if p.wait() and done:
            raise RuntimeError(f"ffmpeg decode failed for {path}: {err.splitlines()[-1:] or '?'}")


def ffprobe(path):
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def probe(path):
    d = ffprobe(path)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    rot = int(v.get("tags", {}).get("rotate", rot)) % 360
    w, h = int(v["width"]), int(v["height"])
    if rot % 180 == 90:          # ffmpeg autorotates on decode, so report display size
        w, h = h, w
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    dur = float(d["format"].get("duration") or v.get("duration") or 0)
    return dict(path=str(path), duration=dur, fps=round(fps, 3), width=w, height=h, rotation=rot)
