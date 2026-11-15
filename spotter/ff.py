"""Quiet ffmpeg/ffprobe wrappers. Every command is logged to the run's ffmpeg.log."""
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
