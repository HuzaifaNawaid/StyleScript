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
        rows = cv2.warpAffine(small, matrix, (small_w, small_h)).sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(rows)).sum())

    angle = max(range(-12, 13), key=score)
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


def _find_words(mask: np.ndarray) -> list[list[tuple[int, int, int, int]]]:
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]
    candidates = heights[(heights >= 4) & (areas >= 8) & (heights <= mask.shape[0] / 4)]
    if not candidates.size:
        return []
    letter_height = float(np.median(candidates))
    row_activity = np.count_nonzero(mask, axis=1) >= max(2, round(letter_height * 0.15))
    row_kernel = np.ones((max(1, round(letter_height * 0.4)), 1), dtype=np.uint8)
    bands = cv2.morphologyEx(row_activity.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, row_kernel)
    # Clip each band's search to the midpoint between neighboring bands.
    runs = _runs(bands[:, 0] != 0)
    cuts = [0] + [(left[1] + right[0]) // 2 for left, right in zip(runs, runs[1:])] + [mask.shape[0]]

    lines = []
    for index, (top, bottom) in enumerate(runs):
        top = max(cuts[index], top - round(letter_height * 0.3))
        bottom = min(cuts[index + 1], bottom + round(letter_height * 0.3))
        band = mask[top:bottom]
        boxes = _words_in_band(band, top, letter_height)
        if boxes:
            lines.append(boxes)
    return lines


def _words_in_band(band: np.ndarray, top: int, letter_height: float) -> list[tuple[int, int, int, int]]:
    column_ink = np.any(band, axis=0).astype(np.uint8)[None, :]
    gap = max(1, round(letter_height * 0.38))
    words = cv2.dilate(column_ink, np.ones((1, 2 * (gap // 2) + 1), dtype=np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(words)
    spans = []
    for left, _, width, _, _ in stats[1:]:
        right = left + width
        cuts = [left]
        # Revisit unusually wide groups using the widest blank gaps inside them.
        # A connected ink stroke is never cut to make a box fit.
        if width > 10 * letter_height:
            for start, end in _runs(column_ink[0, left:right] == 0):
                midpoint = left + (start + end) // 2
                if (end - start >= max(2, round(letter_height * 0.25))
                        and midpoint - cuts[-1] >= letter_height
                        and right - midpoint >= letter_height):
                    cuts.append(midpoint)
        spans.extend(zip(cuts, cuts[1:] + [right]))

    boxes = []
    for left, right in spans:
        xs, ys, w, h = cv2.boundingRect(band[:, left:right])
        ink = band[ys:ys + h, left + xs:left + xs + w]
        area = np.count_nonzero(ink)
        if (h < letter_height * 0.45 or w < max(2, letter_height * 0.12)
                or w > 16 * letter_height or h > 3 * letter_height
                or area < max(5, 0.03 * letter_height ** 2)
                or area > 0.85 * ink.size):
            continue
        boxes.append((int(left + xs), int(top + ys), w, h))
    return sorted(boxes)


class WordCutter:
    """Return reference tensor, RGB preview, and a report using cleaned coordinates."""

    def __init__(self, *, canvas_h: int, canvas_w: int, num_refs: int) -> None:
        self.canvas_h = canvas_h
        self.canvas_w = canvas_w
        self.num_refs = num_refs

    def cut(self, path: str | Path) -> tuple[torch.Tensor, np.ndarray, dict]:
        """Read a local PNG/JPEG, or raise ValueError with a retry instruction."""
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise ValueError("Could not read the photo. Choose an accessible PNG or JPEG.") from exc
        if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise ValueError("Choose a readable PNG or JPEG photo.")
        try:
            gray = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        except cv2.error as exc:
            raise ValueError("Could not decode the photo. Try a new PNG or JPEG.") from exc
        if gray is None or min(gray.shape) < 3:
            raise ValueError("Could not read enough detail. Try a clear PNG or JPEG photo.")
        return self._cut_gray(gray)

    def _cut_gray(self, gray: np.ndarray) -> tuple[torch.Tensor, np.ndarray, dict]:
        scale = min(1.0, 2200 / max(gray.shape))
        if scale < 1:
            size = tuple(max(3, round(side * scale)) for side in reversed(gray.shape))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        gray, mask, angle = _clean(gray)
        groups = _find_words(mask)
        candidates = [(line, box) for line, boxes in enumerate(groups) for box in boxes]
        if len(candidates) < self.num_refs:
            raise ValueError(
                f"Found {len(candidates)} usable word crops. Need {self.num_refs}. "
                "Try another photo with clear, well-spaced words and even lighting."
            )

        indices = np.linspace(0, len(candidates) - 1, self.num_refs, dtype=int)
        selected = [candidates[index] for index in indices]
        crop_array = np.stack([self._normalize_crop(gray, box) for _, box in selected])
        preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        for index, (_, (x, y, w, h)) in enumerate(selected, start=1):
            cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), (35, 130, 220), 2)
            cv2.putText(preview, str(index), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (35, 130, 220), 1, cv2.LINE_AA)
        report = {
            "num_candidates": len(candidates),
            "num_lines": len(groups),
            "skew_correction_deg": angle,
            "selected": [{"line": line, "xywh": box} for line, box in selected],
        }
        return torch.from_numpy(crop_array[:, None]), preview, report

    def _normalize_crop(self, gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        margin = max(1, round(h * 0.08))
        crop = gray[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
        crop_h, crop_w = crop.shape
        scale = min(self.canvas_h / crop_h, self.canvas_w / crop_w)
        width = max(1, round(crop_w * scale))
        height = max(1, round(crop_h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(crop, (width, height), interpolation=interpolation)
        canvas = np.ones((self.canvas_h, self.canvas_w), dtype=np.float32)
        top = (self.canvas_h - height) // 2
        canvas[top:top + height, :width] = resized.astype(np.float32) / 127.5 - 1.0
        return canvas
