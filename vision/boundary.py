"""Recover connected pen strokes and penalize uncertain boundaries before selection."""

import cv2
import numpy as np
from .refine import RefinedCutter
from .word_cutter import _runs


def isolate(gray, box):
    x, y, w, h = box
    p = max(6, int(h * 0.85))
    l, t = max(0, x - p), max(0, y - p)
    a = gray[t : y + h + p, l : x + w + p].copy()
    u, v = x - l, y - t
    ink = (a < 180).astype("uint8")
    # A rule extends far past the word. Keep crossings where the pen is darker.
    rule = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((1, max(25, int(0.9 * w))), np.uint8)
    )
    ink[(rule != 0) & (a > 98)] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    hits = np.bincount(labels[v : v + h, u : u + w].ravel(), minlength=n)
    keep = np.zeros(n, np.uint8)
    risk = 0
    for k, (X, Y, W, H, A) in enumerate(stats[1:], 1):
        if A < max(3, 0.0015 * h * h) or not hits[k]:
            continue
        cx, cy = (X + W / 2 - u) / w, (Y + H / 2 - v) / h
        if hits[k] < 0.23 * A or not -0.08 < cx < 1.08:
            continue
        if (cy < 0.13 or cy > 0.91) and (W > 0.33 * h or H > 0.32 * h):
            continue
        if H < 0.12 * h and W > 0.65 * h:
            continue
        if H > 1.76 * h or W > 1.52 * w:
            risk += 5
        if H > 2 * h or W > 1.9 * w:
            continue
        if min(X, Y) == 0 or X + W == a.shape[1] or Y + H == a.shape[0]:
            risk += 2
        keep[k] = 1
    # Remove weak detached pieces of notebook ruling only when a long line
    # continues outside this crop. Never erase a connected crossing stroke.
    if w > h:
        for k, (a0, b0, c0, d0, area) in enumerate(stats[1:], 1):
            if not keep[k] or d0 > max(4, 0.085 * h) or c0 < d0 * 1.7:
                continue
            if 0.12 * h < b0 + d0 / 2 - v < 0.86 * h:
                continue
            cy = t + b0 + d0 // 2
            stripe = gray[max(0, cy - 3) : cy + 4, max(0, x - w) : x + 2 * w]
            if (stripe < 224).mean(axis=1).max() > 0.48 and a[
                b0 : b0 + d0, a0 : a0 + c0
            ].min() > 85:
                keep[k] = 0
    m = keep[labels]
    if m.sum() < 6:
        return None, 50
    X, Y, W, H = cv2.boundingRect(m)
    # Nearby strong ink at mid-height suggests a split prefix or suffix.
    row = ink[v + h // 4 : v + 3 * h // 4]
    pad = max(2, int(0.17 * h))
    for fringe in (row[:, max(0, u - pad) : u], row[:, u + w : u + w + pad]):
        if fringe.sum() > 0.18 * h:
            risk += 1
    if H > h * 1.5:
        risk += 5
    if W < w * 0.83:
        risk += 3
    if W < w * 0.76 or H < h * 0.66 or W > 1.22 * w or H > 1.3 * h:
        risk += 2
    if W / H < 1.18 or W / H > 4.5:
        risk += 1
    region = m[Y : Y + H, X : X + W]
    if any(b - a > 0.15 * H for a, b in _runs(~region.any(0))):
        risk += 2
    if any(
        b - a > 0.13 * H and a > 0.23 * H and b < 0.8 * H
        for a, b in _runs(~region.any(1))
    ):
        risk += 4
    # Ignore detached fragments across clearly separate writing bands.
    bands = list(_runs(region.any(1)))
    if len(bands) > 1:
        lo, hi = max(bands, key=lambda pair: region[pair[0] : pair[1]].sum())
        for a0, b0 in bands:
            if (a0 - hi > 0.12 * h or lo - b0 > 0.12 * h) and region[
                a0:b0
            ].sum() > 0.18 * region.sum():
                risk += 4
                m[Y + a0 : Y + b0] = 0
        X, Y, W, H = cv2.boundingRect(m)
    a[cv2.dilate(m, np.ones((3, 3), np.uint8)) == 0] = 255
    return a[Y : Y + H, X : X + W], risk


class BoundaryCutter(RefinedCutter):
    def propose(self, path):
        from .quality import validate

        validate(path)
        g, m, angle, items = super().propose(path)
        return g, m, angle, self.order(g, items)

    def order(self, g, items):
        # Seek isolated connected words when the detector has few alternatives.
        from .word_cutter import overlaps

        items = list(items)
        if 4 <= len(items) < 25:
            height = np.median([box[3] for _, box in items])
            mask = (g < 150).astype("uint8")
            joined = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                np.ones((2, max(3, round(0.10 * height))), np.uint8),
            )
            for x, y, w, h, area in cv2.connectedComponentsWithStats(joined)[2][
                1:
            ].tolist():
                box = (x, y, w, h)
                if y > g.shape[0] * 0.70:
                    continue
                if not (
                    0.84 * height < h < 1.5 * height
                    and 1.32 < w / h < 3.9
                    and 0.075 < area / (w * h) < 0.48
                ):
                    continue
                if any(overlaps(box, other) for _, other in items):
                    continue
                if isolate(g, box)[1] == 0:
                    items.append((-1, box))
        scores = [i + 14 * isolate(g, box)[1] for i, (_, box) in enumerate(items)]
        from .edges import repair

        ordered = repair(g, [items[i] for i in np.argsort(scores, kind="stable")])

        # Prefer unadorned words to headings with nearly full-width underlines.
        def underline(item):
            t, _ = isolate(g, item[1])
            return (
                t is not None and (t[int(0.78 * len(t)) :] < 165).any(0).mean() > 0.97
            )

        return sorted(ordered, key=underline)

    def _normalize_crop(self, gray, box):
        tile, _ = isolate(gray, box)
        if tile is None:
            return super()._normalize_crop(gray, box)
        h, w = tile.shape
        s = min((self.canvas_h - 4) / h, (self.canvas_w - 4) / w)
        rw, rh = max(1, round(w * s)), max(1, round(h * s))
        out = np.ones((self.canvas_h, self.canvas_w), np.float32)
        top = (self.canvas_h - rh) // 2
        out[top : top + rh, 2 : 2 + rw] = (
            cv2.resize(
                tile,
                (rw, rh),
                interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
            )
            / 127.5
            - 1
        )
        return out
