"""Estimate paper colour and coarse illumination. Never paste the writer's original ink."""

import cv2
import numpy as np
from PIL import Image, ImageOps


def background(path, size):
    with Image.open(path) as source:
        a = np.asarray(
            ImageOps.exif_transpose(source).convert("RGB").resize((480, 640))
        )
    # Select bright paper per tile, then smooth out letters and ruled lines.
    tiles = a.reshape(16, 40, 12, 40, 3).transpose(0, 2, 1, 3, 4).reshape(16, 12, -1, 3)
    field = np.percentile(tiles, 90, axis=2).astype("float32")
    field = cv2.GaussianBlur(field, (5, 5), 1.2)
    base = np.median(field, axis=(0, 1))
    if base.mean() < 45:
        raise ValueError("Paper is too dark. Choose a brighter photo.")
    tint = base * 245 / max(base.max(), 1)
    clean = np.clip(tint + 0.55 * (field - base), 202, 255)
    return Image.fromarray(
        cv2.resize(clean, size, interpolation=cv2.INTER_LINEAR).astype("uint8")
    )


def tilt(page, positions, angle):
    if not np.isfinite(angle) or abs(angle) > 1.5:
        raise ValueError("Use a tilt within ±1.5 degrees")
    if not angle:
        return page
    w, h = page.size
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    for item in positions:
        x, y, r, b = item["box"]
        poly = np.array([[x, y, 1], [r, y, 1], [r, b, 1], [x, b, 1]]) @ matrix.T
        if (poly < 1).any() or (poly >= [w - 1, h - 1]).any():
            raise ValueError("Tilt would clip a word")
        item["polygon"] = poly.round(3).tolist()
        item["before_tilt"] = item["box"]
        item["box"] = (
            np.r_[np.floor(poly.min(0)), np.ceil(poly.max(0))].astype(int).tolist()
        )
    return Image.fromarray(
        cv2.warpAffine(
            np.asarray(page),
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    )
