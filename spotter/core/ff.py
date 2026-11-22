"""Quiet ffmpeg/ffprobe wrappers. Every command is logged to the run's ffmpeg.log.

ffprobe metadata: duration, fps, display resolution (rotation applied).
"""
import json
import os
import shlex
import subprocess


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
