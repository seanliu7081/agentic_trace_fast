"""Native-resolution depth and selectable-scene evidence for the current camera frame."""
from __future__ import annotations

import cv2
import numpy as np

from .sim_iface import Frame


# Plasma is perceptually uniform. This slice runs from warm orange to blue-violet,
# skipping its darkest end so every valid pixel remains distinguishable from black.
_PLASMA = cv2.applyColorMap(
    np.round(np.linspace(210, 13, 256)).astype(np.uint8)[:, None], cv2.COLORMAP_PLASMA
)[:, 0, ::-1].copy()


def render_aligned_depth_validity(frame: Frame) -> tuple[np.ndarray, dict]:
    depth = np.asarray(frame.depth)
    if depth.shape != (512, 512):
        raise ValueError("aligned depth requires a native 512x512 depth raster")
    occluded = np.asarray(frame.robot_mask, dtype=bool)
    held_mask = frame.meta.get("held_mask")
    if occluded.shape != depth.shape or (held_mask is not None and held_mask.shape != depth.shape):
        raise ValueError("occlusion masks must have the same raster as depth")
    if held_mask is not None:
        occluded = occluded | held_mask

    valid = np.isfinite(depth) & (depth > .02) & (depth < 5.) & ~occluded
    depths = depth[valid]
    image = np.zeros((*depth.shape, 3), dtype=np.uint8)
    image[occluded] = (48, 52, 64)
    lo, hi = .05, 2.
    if depths.size:
        lo, hi = np.clip(np.percentile(depths, [2, 98]), .05, 2.)
        if hi - lo < .15:
            # Leave a sub-nanometre margin so subtracting the float endpoints
            # still yields at least 0.15 m, including at either scale limit.
            span = .15 + 1e-12
            lo = np.clip((lo + hi - span) * .5, .05, 2. - span)
            hi = min(2., lo + span)
        normalized = np.clip((depths - lo) / (hi - lo), 0., 1.)
        image[valid] = _PLASMA[np.rint(normalized * 255).astype(np.uint8)]
    return image, {"valid_px_pct": 100. * depths.size / depth.size,
                   "d_min_m": float(lo), "d_max_m": float(hi)}
