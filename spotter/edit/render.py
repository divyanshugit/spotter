"""edl.json → per-clip intermediates (one encode each) → stream-copy concat + music.
"""
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from spotter.core import config as C
from spotter.core.edl import cut_frames
from spotter.edit.grade import base_filters
from spotter.core.ff import ffmpeg
from spotter.core.ff import probe


RENDER_VERSION = 10


_meta = {}


_has = {}


def has_filter(name):
    if name not in _has:
        import subprocess
        out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        _has[name] = f" {name} " in out
    return _has[name]


def meta(src):
    if src not in _meta:
        _meta[src] = probe(src)
    return _meta[src]


def subject_pos(clip, m, fmt):
    """Where the athlete sits in the output frame (0..1), so finishing (vignette) centres on them."""
    W, H = m["width"], m["height"]
    ow, oh = C.SIZES[fmt]
    ar = ow / oh
    cx, cy = clip.get("crop_center") or (0.5, 0.5)
    z = max(1.0, float(clip.get("zoom", 1.0)))
    cw, ch = ((H * ar, H) if W / H > ar else (W, W / ar))
    cw, ch = cw / z, ch / z
    x = min(max(cx * W - cw / 2, 0), W - cw)
    y = min(max(cy * H - ch / 2, 0), H - ch)
    return min(max((cx * W - x) / cw, 0.3), 0.7), min(max((cy * H - y) / ch, 0.38), 0.62)   # stay near centre


def crop_filter(clip, m, fmt):
    W, H = m["width"], m["height"]
    ow, oh = C.SIZES[fmt]
    ar = ow / oh
    cx, cy = clip.get("crop_center") or (0.5, 0.5)
    z = max(1.0, float(clip.get("zoom", 1.0)))           # punch-in: tighter shot from the same footage
    if W / H > ar:
        cw, ch = H * ar, H
    else:
        cw, ch = W, W / ar
    cw, ch = int(cw / z) // 2 * 2, int(ch / z) // 2 * 2
    x = min(max(cx * W - cw / 2, 0), W - cw)
    y = min(max(cy * H - ch / 2, 0), H - ch)
    return f"crop={cw}:{ch}:{int(x)}:{int(y)}"


def filters(clip, edl, nframes, last, trf=None):
    m, fps, g = meta(clip["source"]), edl["fps"], edl["grade"]
    ow, oh = C.SIZES[edl["format"]]
    f = [f"vidstabtransform=input={trf}:smoothing=10:zoom=3"] if trf else []
    f += [crop_filter(clip, m, edl["format"]), f"scale={ow}:{oh}:flags=lanczos",
          *base_filters(clip, g)]
    if clip.get("dim"):
        f.append("hqdn3d=1.5:1.5:6:6")
    sp = clip["speed"]
    ramp = clip.get("ramp")
    slowest = min(sp, ramp[2]) if ramp else sp
    if slowest < 1 and m["fps"] < fps / slowest - 1:      # never slow-mo without enough source frames
        f.append(f"minterpolate=fps={min(120, fps / slowest):g}:mi_mode=mci:mc_mode=aobmc:vsbmc=1")
    if ramp:                                              # 1x → slow (drive + lockout) → 1x, as a time remap
        a, b, s = ramp
        f += ["setpts=PTS-STARTPTS",
              f"setpts='if(lt(T,{a}),T,if(lt(T,{a + b:.4f}),{a}+(T-{a})/{s},{a + b / s:.4f}+(T-{a + b:.4f})))/TB'",
              f"fps={fps}"]
    else:
        f += [f"setpts=(PTS-STARTPTS)/{sp:g}", f"fps={fps}"]
    from spotter.core.edl import freeze_s, post_filters
    if clip.get("fx"):
        clip["fx"]["freeze_s"] = freeze_s(clip, 60.0 / edl["music"]["bpm"])
        f += post_filters(clip, fps, ow, oh)
    from spotter.edit.grade import finish
    # end on the beat: a short fade to black (music keeps its own 1.5 s decay)
    tail = ([f"fade=t=out:st={max(0, nframes / fps - 0.25):.3f}:d=0.25"] if last else []) + ["format=yuv420p"]
    return finish(",".join(f), g, ow, oh, subject_pos(clip, m, edl["format"])) + "," + ",".join(tail)


def render_clip(clip, edl, out, nframes, last, final, tmp, lead=0.0):
    src, dur = clip["source"], clip["out"] - clip["in"]
    start = max(0.0, clip["in"] - lead * clip["speed"])      # cut offset: an early cut starts the source earlier
    pre = ["-ss", f"{start:.4f}", "-t", f"{dur + 0.5 + abs(lead) * clip['speed']:.4f}", "-i", src]
    trf = None
    if clip.get("stabilize") and has_filter("vidstabdetect"):
        trf = f"{tmp}/clip{clip['id']:02d}.trf"
        ffmpeg([*pre, "-vf", f"vidstabdetect=result={trf}:shakiness=6", "-f", "null", "-"])
    enc = C.FINAL_ENC if final else C.PREVIEW_ENC
    vf, tail = filters(clip, edl, nframes, last, trf), ["-frames:v", str(nframes), *enc, "-r", str(edl["fps"]),
                                                        "-video_track_timescale", "15360", str(out)]
    if clip.get("text"):
        # Type that lives in the shot: lossless graded base → composite behind the athlete → one lossy encode.
        from spotter.edit.titles import composite
        base = f"{tmp}/base{clip['id']:02d}.mkv"
        ffmpeg([*pre, "-an", "-vf", vf, "-frames:v", str(nframes), "-c:v", "ffv1", "-r", str(edl["fps"]), base])
        W, H = C.SIZES[edl["format"]]
        composite(base, out, clip["text"], clip.get("text_style", "label"), W, H, edl["fps"], enc,
                  clip.get("text_ink", "bone"))
    else:
        ffmpeg([*pre, "-an", "-vf", vf, *tail])


def clip_key(clip, edl, nframes, last, final):
    keys = ("source", "in", "out", "speed", "crop_center", "stabilize", "dim", "zoom", "peak", "text", "text_style", "text_ink", "ramp", "fx")
    from spotter.edit.titles import TYPO_VERSION
    blob = json.dumps([RENDER_VERSION, TYPO_VERSION if clip.get("text") else 0, {k: clip.get(k) for k in keys}, edl["format"], edl["fps"], edl["grade"],
                       nframes, last, final, edl.get("cut_offset", 0)])
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def render(edl, run, final=False, only=None):
    """Render clips (re-using unchanged intermediates) and the montage. Returns (output path, re-rendered ids)."""
    run = Path(run)
    cdir, tmp = run / "clips", run / "tmp"
    cdir.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    fb, n, paths, fresh = cut_frames(edl), len(edl["clips"]), [], []
    for c, (_, nf, lead) in zip(edl["clips"], fb):
        if only is not None and c["id"] != only:
            continue
        last = c["id"] == n
        p = cdir / f"clip{c['id']:02d}_{clip_key(c, edl, nf, last, final)}.mp4"
        if not p.exists():
            for old in cdir.glob(f"clip{c['id']:02d}_*.mp4"):
                old.unlink()
            render_clip(c, edl, p, nf, last, final, tmp, lead)
            fresh.append(c["id"])
        paths.append(p)
    if only is not None:
        return paths[0], fresh
    lst = tmp / "concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))
    mu, dur = edl["music"], edl["music"]["duration"]
    out = run / (f"montage-{date.today():%Y-%m-%d}.mp4" if final else "preview.mp4")
    ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-ss", f"{mu['start']:.4f}", "-t", f"{dur:.4f}",
            "-i", mu["file"], "-map", "0:v", "-map", "1:a", "-c:v", "copy",
            "-af", f"loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=out:st={max(0, dur - 1.5):.3f}:d=1.5",
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-t", f"{dur:.4f}", "-movflags", "+faststart", str(out)])
    shutil.rmtree(tmp, ignore_errors=True)
    return out, fresh
