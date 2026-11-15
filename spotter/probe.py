"""ffprobe metadata: duration, fps, display resolution (rotation applied)."""
from .ff import ffprobe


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
