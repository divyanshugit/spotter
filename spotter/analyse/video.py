"""Per-video analysis at 10 fps on a 640 px copy, cached in .cache/<hash>/ (side effects live here).
"""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scenedetect import FrameTimecode
from scenedetect.detectors import ContentDetector

from spotter.analyse import pose as A
from spotter.analyse import quality as Q
from spotter.core import config as C
from spotter.core.ff import decode, probe


def file_hash(path):
    """Fast content hash: size + three 8 MB chunks."""
    size, chunk = os.path.getsize(path), 8 << 20
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        for off in (0, max(0, size // 2 - chunk // 2), max(0, size - chunk)):
            f.seek(off)
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def cache_dir(path):
    return Path(C.CACHE) / file_hash(path)


def model_path():
    p = Path(C.CACHE) / "pose_landmarker_full.task"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(C.POSE_MODEL_URL, p)
    return p


def frames(meta, fps, width):
    h = int(round(width * meta["height"] / meta["width"] / 2)) * 2
    return decode(meta["path"], width, h, vf=f"fps={fps}")


def scene_detector():
    """Hard-cut detector on the sampled frames (PySceneDetect ContentDetector)."""
    cd = ContentDetector(threshold=C.SCENE_THRESHOLD, min_scene_len=C.SAMPLE_FPS)
    return lambda i, fr: bool(cd.process_frame(FrameTimecode(i, C.SAMPLE_FPS), fr))


def analyze_video(path, log=print):
    """Return (analysis dict, pose features array). Never recomputes an unchanged file."""
    d = cache_dir(path)
    out = d / "analysis.json"
    if out.exists():
        an = json.loads(out.read_text())
        if (an.get("sample_fps"), an.get("width")) == (C.SAMPLE_FPS, C.ANALYSIS_WIDTH):   # settings changed → redo
            return an, np.load(d / "pose.npy")
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    meta = probe(path)
    log(f"analyzing {Path(path).name} ({meta['duration'] / 60:.1f} min) …")
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    lms, sharp, lum, motion, cuts = [], [], [], [], []
    prev, detect, none = None, scene_detector(), [(np.nan, np.nan, 0.0)] * 33
    with vision.PoseLandmarker.create_from_options(opts) as pl:
        for i, fr in enumerate(frames(meta, C.SAMPLE_FPS, C.ANALYSIS_WIDTH)):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            res = pl.detect_for_video(img, int(i * 1000 / C.SAMPLE_FPS))
            lms.append([(p.x, p.y, p.visibility) for p in res.pose_landmarks[0]] if res.pose_landmarks else none)
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            sharp.append(Q.sharpness(gray))
            lum.append(Q.luma(gray))
            small = cv2.resize(gray, (160, max(2, int(160 * gray.shape[0] / gray.shape[1]))))
            motion.append(Q.global_motion(prev, small))
            prev = small
            if detect(i, fr):
                cuts.append(round(i / C.SAMPLE_FPS, 2))
    lm = np.array(lms, dtype=np.float32).reshape(-1, 33, 3)
    r = lambda xs: [round(x, 4) for x in xs]
    analysis = dict(meta=meta, hash=d.name, sample_fps=C.SAMPLE_FPS, width=C.ANALYSIS_WIDTH, n=len(lm), cuts=cuts,
                    sharpness=r(sharp), luma=r(lum), motion=r(motion), **A.series(lm, C.SAMPLE_FPS))
    feats = A.pose_features(lm)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "pose.npy", feats)
    out.write_text(json.dumps(analysis))
    return analysis, feats


_an = {}


def analysis(src):
    pass
    if src not in _an:
        p = cache_dir(src) / "analysis.json"
        _an[src] = json.loads(p.read_text()) if p.exists() else None
    return _an[src]


def value_at(an, key, t0, t1=None):
    fps, arr = an["sample_fps"], an[key]
    i0 = int(max(0, t0) * fps)
    i1 = int(max(t0, t1 or t0) * fps) + 1
    seg = arr[i0:min(i1, len(arr))]
    return float(np.mean(seg)) if seg else 0.0
