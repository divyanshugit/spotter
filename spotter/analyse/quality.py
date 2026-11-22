"""Per-frame quality measures (pure).
"""
import cv2
import numpy as np


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def luma(gray):
    return float(gray.mean())


def global_motion(prev, cur):
    """Median optical-flow magnitude as a fraction of frame width (camera shake / pans)."""
    if prev is None or prev.shape != cur.shape:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 2, 15, 2, 5, 1.1, 0)
    return float(np.median(np.linalg.norm(flow, axis=2)) / cur.shape[1])


def stability_score(motion):
    return np.clip(1 - np.asarray(motion, float) / 0.015, 0, 1)


def exposure_score(lum):
    return np.clip(1 - np.abs(np.asarray(lum, float) - 120) / 110, 0, 1)
