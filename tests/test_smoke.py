"""Render a 5 s montage from a synthetic sample clip (skipped without ffmpeg)."""
import shutil
import subprocess

import pytest

from spotter.core import config as C
from spotter.core.ff import ffprobe, set_log
from spotter.edit.render import render

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_render_5s(tmp_path):
    v, m = tmp_path / "v.mp4", tmp_path / "m.wav"
    q = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    subprocess.run(q + ["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=60:duration=20", "-pix_fmt", "yuv420p", str(v)], check=True)
    subprocess.run(q + ["-f", "lavfi", "-i", "aevalsrc='sin(2*PI*880*t)*exp(-40*mod(t,0.5))':d=12", str(m)], check=True)
    clip = lambda t, beats, sp: dict(id=0, source=str(v), **{"in": t, "out": t + beats * 0.5 * sp}, timeline_start=0,
                                     beats=beats, speed=sp, crop_center=[.6, .5], stabilize=False, peak=t)
    clips = [clip(4, 4, 1.0), clip(9, 2, 1.0), clip(12, 4, 0.5)]
    t = 0
    for i, c in enumerate(clips, 1):
        c["id"], c["timeline_start"], t = i, t, t + c["beats"] * 0.5
    edl = dict(version=1, format="vertical", fps=30, music=dict(file=str(m), start=0.0, duration=5.0, bpm=120),
               grade=dict(C.GRADE), clips=clips)
    set_log(tmp_path / "ffmpeg.log")
    out, fresh = render(edl, tmp_path, final=True)
    s = ffprobe(out)
    vs = next(x for x in s["streams"] if x["codec_type"] == "video")
    assert (vs["width"], vs["height"]) == (1080, 1920)
    assert abs(float(s["format"]["duration"]) - 5.0) < 0.1 and fresh == [1, 2, 3]
    assert render(edl, tmp_path, final=True)[1] == []            # unchanged clips are reused
