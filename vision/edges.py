"""Conservative box repair. Work in page coordinates, without changing manual selections."""

import cv2
import numpy as np
from .word_cutter import _runs, overlaps


def separate(gray, box):
    """Keep a leading word when two cursive groups have opposite vertical extents."""
    x, y, w, h = box
    if h < 16 or w < 1.55 * h:
        return box
    mask = gray[y : y + h, x : x + w] < 155
    groups = [
        b.tolist()
        for b in cv2.connectedComponentsWithStats(mask.astype("uint8"))[2][1:]
        if b[4] > 0.022 * w * h
    ]
    if len(groups) != 2:
        return box
    (a, b, c, d, _), (l, t, r, s, _) = sorted(groups)
    if not (
        a + c < l
        and c > h * 0.84
        and r > h * 0.52
        and b + d < h * 0.68
        and t + s > h * 0.76
        and t > b + 0.18 * h
    ):
        return box
    band = mask[int(0.28 * h) : int(0.51 * h)]
    if not any(
        i <= a + c and j >= l and j - i > 0.16 * h for i, j in _runs(~band.any(0))
    ):
        return box
    return x + a, y + b, c, d


def extend(gray, box):
    """Look for an isolated high final stroke with its foot on the same rule."""
    x, y, w, h = box
    if w < 2 * h or h < 15:
        return box
    lo = max(0, y - h)
    left = x + w - h // 2
    patch = gray[lo : y + h + h // 4, left : x + w + 2 * h]
    if patch.size == 0:
        return box
    base = y + h - lo
    rules = patch[base - h // 5 : base + h // 6]
    if not rules.size or (rules < 224).mean(1).max() < 0.54:
        return box
    stats = cv2.connectedComponentsWithStats((patch < 140).astype("uint8"))[2]
    for a, b, c, d, area in stats[1:].tolist():
        gap = a - (x + w - left)
        if not (
            -0.25 * h <= gap <= 0.25 * h
            and 0.36 * h < c < 1.3 * h
            and 0.65 * h < d < 1.9 * h
        ):
            continue
        if not (
            abs(b + d - base) < 0.3 * h
            and b <= y - lo + 0.13 * h
            and area > 0.025 * c * d
        ):
            continue
        end = left + a + c
        if end <= x + w + 0.14 * h:
            continue
        top = min(y, lo + b)
        return x, top, end - x, max(y + h, lo + b + d) - top
    return box


def repair(gray, items):
    out = []
    for line, box in items:
        split = separate(gray, box)
        chosen = extend(gray, box) if split == box else split
        if not any(overlaps(chosen, b) for _, b in out):
            out.append((line, chosen))
    return out
