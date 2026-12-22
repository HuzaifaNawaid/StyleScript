"""Extract normalized grayscale word crops from a phone photo (FR-02)."""

from pathlib import Path

import cv2
import numpy as np
import torch


def _runs(active: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(active.astype(np.int8), prepend=0, append=0))
    return list(zip(edges[::2], edges[1::2]))


def _deskew(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = gray.shape
    scale = min(1.0, 650 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    small_h, small_w = small.shape

    def score(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D((small_w / 2, small_h / 2), angle, 1)
        rows = cv2.warpAffine(small, matrix, (small_w, small_h)).sum(
            axis=1, dtype=np.float64
        )
        return float(np.square(np.diff(rows)).sum())

    angle = max(range(-36, 37), key=score)
    angle = float(angle) if score(angle) > 1.05 * score(0) else 0.0
    if angle == 0 or height < 2 or width < 2:
        return gray, mask, 0.0

    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(np.ceil(width * cosine + height * sine))
    new_h = int(np.ceil(height * cosine + width * sine))
    matrix[:, 2] += ((new_w - width) / 2, (new_h - height) / 2)
    gray = cv2.warpAffine(gray, matrix, (new_w, new_h), borderValue=255)
    mask = cv2.warpAffine(mask, matrix, (new_w, new_h), flags=cv2.INTER_NEAREST)
    return gray, mask, angle


def _remove_ruling(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kernel = np.ones((1, max(24, mask.shape[1] // 5)), dtype=np.uint8)
    ruling = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if not np.any(ruling):
        return gray, mask

    handwriting = cv2.subtract(mask, ruling)
    # Keep handwritten pixels where a stroke continues through a rule.
    continuation = cv2.dilate(handwriting, np.ones((5, 1), dtype=np.uint8))
    remove = cv2.subtract(ruling, continuation)
    gray = cv2.inpaint(gray, remove, 3, cv2.INPAINT_TELEA)
    return gray, cv2.subtract(mask, remove)


def _clean(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    # Bring distant paper shades toward white while retaining grayscale ink.
    sigma = max(3, max(gray.shape) / 100)
    background = cv2.GaussianBlur(gray, (0, 0), sigma)
    leveled = cv2.divide(gray, np.maximum(background, 1), scale=255)
    smooth = cv2.medianBlur(leveled, 3)
    _, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask = cv2.bitwise_and(mask, cv2.inRange(smooth, 0, 230))
    # Score skew using all ink so that ruled paper can also guide rotation.
    gray, mask, angle = _deskew(leveled, mask)
    gray, mask = _remove_ruling(gray, mask)
    return gray, mask, angle


class WordCutter:
    """Return reference tensor, RGB preview, and a report using cleaned coordinates."""

    def __init__(self, *, canvas_h: int, canvas_w: int, num_refs: int) -> None:
        self.canvas_h = canvas_h
        self.canvas_w = canvas_w
        self.num_refs = num_refs

    def propose(self, path):
        """Read a local PNG/JPEG, or raise ValueError with a retry instruction."""
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise ValueError(
                "Could not read the photo. Choose an accessible PNG or JPEG."
            ) from exc
        if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise ValueError("Choose a readable PNG or JPEG photo.")
        try:
            gray = cv2.imdecode(
                np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
            )
        except cv2.error as exc:
            raise ValueError(
                "Could not decode the photo. Try a new PNG or JPEG."
            ) from exc
        if gray is None or min(gray.shape) < 3:
            raise ValueError(
                "Could not read enough detail. Try a clear PNG or JPEG photo."
            )
        return self._propose(gray)

    def _propose(self, gray):
        scale = min(1.0, 2200 / max(gray.shape))
        if scale < 1:
            size = tuple(max(3, round(side * scale)) for side in reversed(gray.shape))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        # Keep an unthresholded page for manual recovery.
        if np.std(np.percentile(gray, 90, axis=0)) > 12:
            gray = cv2.divide(gray, np.maximum(cv2.blur(gray, (71, 71)), 1), scale=255)
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 10
        )
        gray, mask, angle = _deskew(gray, mask)
        gray, mask = _remove_ruling(gray, mask)
        background = cv2.blur(gray, (51, 51))
        clean = cv2.divide(gray, np.maximum(background, 1), scale=255)
        mask = cv2.adaptiveThreshold(
            clean, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 14
        )
        H, W = mask.shape
        # Suppress page borders, long rules and tiny specks before grouping.
        for kernel in [(1, max(30, W // 11)), (max(35, H // 6), 1)]:
            rule = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
            mask = cv2.subtract(mask, rule)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        valid = np.zeros(len(stats), np.uint8)
        heights = []
        for k, (x, y, w, h, a) in enumerate(stats[1:], 1):
            if a < 7 or h > H * 0.28 or w > W * 0.48 or w > 10 * h or h > 15 * w:
                continue
            valid[k] = 255
            if h >= 5 and a >= 18 and w >= 3:
                heights.append(h)
        mask = valid[labels]
        if not heights:
            return gray, mask, angle, []
        unit = max(7, float(np.percentile(heights, 72)))
        # Independent components in each dilated band tolerate occupied margins.
        hypotheses = []
        for factor in (0.32, 0.46, 0.62):
            kernel = np.ones(
                (max(2, int(0.24 * unit)), max(3, int(unit * factor))), np.uint8
            )
            joined = cv2.dilate(mask, kernel)
            for x, y, w, h, a in cv2.connectedComponentsWithStats(joined)[2][1:]:
                if w < unit * 0.9 or h < unit * 0.53 or h > unit * 3.2:
                    continue
                u, v, r, s = cv2.boundingRect(mask[y : y + h, x : x + w])
                if not s or not 0.92 <= r / s <= 9 or s < unit * 0.5:
                    continue
                X, Y = int(x + u), int(y + v)
                ink = mask[Y : Y + s, X : X + r]
                density = ink.mean() / 255
                if not 0.055 < density < 0.68:
                    continue
                hypotheses.append((X, Y, r, s))
        # Fuse by spatial agreement instead of exact coordinates.
        ranked = []
        for b in hypotheses[:1800]:
            x, y, w, h = b
            support = 0
            for u, v, r, s in hypotheses[:1800]:
                if abs(v - y) > h * 0.45 or abs(u - x) > w * 0.35:
                    continue
                inter = max(0, min(x + w, u + r) - max(x, u)) * max(
                    0, min(y + h, v + s) - max(y, v)
                )
                support += inter > 0.43 * (w * h + r * s)
            quality = (
                min(support, 3) + min(w / h, 3) * 0.65 - abs(np.log(h / unit)) * 0.8
            )
            if (
                x > W * 0.04
                and x + w < W * 0.98
                and h >= max(8, min(H, W) * 0.009)
                and (support >= 2 or w / h > 1.2)
                and 0.065 < mask[y : y + h, x : x + w].mean() / 255 < 0.54
            ):
                ranked.append((quality, b))
        chosen = []
        for _, b in sorted(ranked, reverse=True):
            if not any(overlaps(b, old) for old in chosen):
                chosen.append(b)
            if len(chosen) >= 120:
                break
        rows = []
        for b in chosen:
            mid = b[1] + b[3] / 2
            for center, row in rows:
                if abs(mid - center) < 0.65 * unit:
                    row.append(b)
                    break
            else:
                rows.append((mid, [b]))
        candidates = [
            (i, row[j])
            for j in range(max([len(r) for _, r in rows], default=0))
            for i, (_, row) in enumerate(rows)
            if j < len(row)
        ]
        return gray, mask, angle, candidates

    def cut(self, path, boxes=None):
        """Manual boxes use x,y,width,height in propose() coordinates."""
        gray, mask, angle, candidates = self.propose(path)
        selected = candidates[: self.num_refs]
        if boxes is not None:
            selected = []
            for x, y, w, h in boxes:
                b = (x, y, w, h)
                if (
                    min(x, y) < 0
                    or min(w, h) < 5
                    or x + w > gray.shape[1]
                    or y + h > gray.shape[0]
                ):
                    raise ValueError("Draw boxes inside the image.")
                if any(overlaps(b, old) for _, old in selected):
                    raise ValueError("Overlapping selections. Choose distinct words.")
                if gray[y : y + h, x : x + w].std() < 3:
                    raise ValueError("Empty selection. Choose visible ink.")
                selected.append((None, b))
        if len(selected) != self.num_refs:
            raise ValueError(
                f"Found {len(selected)} usable word crops. Need {self.num_refs}. Review manually or retry with a clearer page."
            )
        crop_array = np.stack([self._normalize_crop(gray, box) for _, box in selected])
        preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        for index, (_, (x, y, w, h)) in enumerate(selected, start=1):
            cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), (35, 130, 220), 2)
            cv2.putText(
                preview,
                str(index),
                (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (35, 130, 220),
                1,
                cv2.LINE_AA,
            )
        report = {
            "num_candidates": len(candidates),
            "num_lines": len(set(i for i, _ in candidates)),
            "mode": "manual" if boxes is not None else "automatic",
            "skew_correction_deg": angle,
            "selected": [{"line": line, "xywh": box} for line, box in selected],
        }
        return torch.from_numpy(crop_array[:, None]), preview, report

    def _normalize_crop(
        self, gray: np.ndarray, box: tuple[int, int, int, int]
    ) -> np.ndarray:
        x, y, w, h = box
        margin = max(1, round(h * 0.08))
        crop = gray[
            max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin
        ]
        crop_h, crop_w = crop.shape
        scale = min(self.canvas_h / crop_h, (self.canvas_w - 1) / crop_w)
        width = max(1, round(crop_w * scale))
        height = max(1, round(crop_h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(crop, (width, height), interpolation=interpolation)
        canvas = np.ones((self.canvas_h, self.canvas_w), dtype=np.float32)
        top = (self.canvas_h - height) // 2
        canvas[top : top + height, :width] = resized.astype(np.float32) / 127.5 - 1.0
        return canvas


def overlaps(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return area > 0.25 * min(w * h, r * s)
