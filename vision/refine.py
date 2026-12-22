"""Rank safer boxes first and protect stroke ends at word boundaries."""

import numpy as np
import cv2
from .hybrid import HybridCutter
from .word_cutter import _runs, overlaps


def quality(gray, box):
    x, y, w, h = box
    ink = gray[y : y + h, x : x + w] < 179
    flags = []
    if ink.mean() < 0.055 or ink.mean() > 0.54:
        flags.append("unusual ink density")
    if any(b - a > 0.23 * h for a, b in _runs(~ink.any(axis=0)) if a and b < w):
        flags.append("large internal gap")
    if ink.mean(axis=1).max() > 0.88:
        flags.append("possible ruling")
    for edge in (x, x + w):
        if 0 < edge < gray.shape[1]:
            if (gray[y : y + h, edge - 1 : edge + 1] < 179).all(axis=1).sum() > 0.1 * h:
                flags.append("crossing stroke")
                break
    return flags


class RefinedCutter(HybridCutter):
    def propose(self, path):
        gray, mask, angle, items = super().propose(path)
        # Penalize uncertain boundaries without discarding low-contrast pages.
        ranked = sorted(
            enumerate(items),
            key=lambda pair: pair[0] + 10 * len(quality(gray, pair[1][1])),
        )
        return gray, mask, angle, [item for _, item in ranked]

    def _normalize_crop(self, gray, box):
        x, y, w, h = box
        pad = max(3, round(h * 0.22))
        left, top = max(0, x - pad), max(0, y - pad)
        tile = gray[top : y + h + pad, left : x + w + pad].copy()
        ox, oy = x - left, y - top
        ink = (tile < 193).astype("uint8")
        # Remove long horizontal lines only away from crossing strokes.
        rule = cv2.morphologyEx(
            ink, cv2.MORPH_OPEN, np.ones((1, max(15, int(0.87 * w))), np.uint8)
        )
        near = cv2.dilate(ink - rule, np.ones((5, 1), np.uint8))
        ink[(rule > 0) & (near == 0)] = 0
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        keep = np.zeros(len(stats), np.uint8)
        core = labels[oy : oy + h, ox : ox + w]
        counts = np.bincount(core.ravel(), minlength=len(stats))
        for i, (a, b, c, d, area) in enumerate(stats[1:], 1):
            if (
                area >= 2
                and counts[i] >= max(1, 0.30 * area)
                and -0.04 * h <= b + d / 2 - oy <= 1.04 * h
            ):
                keep[i] = 1
        chosen = keep[labels]
        if chosen.sum() < 5:
            return super()._normalize_crop(gray, box)
        tile[cv2.dilate(chosen, np.ones((3, 3), np.uint8)) == 0] = 255
        a, b, c, d = cv2.boundingRect(chosen)
        # Fit the complete component into a white safety border.
        scale = min((self.canvas_h - 4) / d, (self.canvas_w - 4) / c)
        width, height = max(1, round(c * scale)), max(1, round(d * scale))
        resized = cv2.resize(
            tile[b : b + d, a : a + c],
            (width, height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
        out = np.ones((self.canvas_h, self.canvas_w), np.float32)
        start = (self.canvas_h - height) // 2
        out[start : start + height, 2 : 2 + width] = resized / 127.5 - 1
        return out
