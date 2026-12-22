"""Word boxes from pretrained English LSTM OCR and OpenCV ink analysis."""

import csv, io, subprocess, os
import numpy as np
import cv2


def prepare(bgr):
    h, w = bgr.shape[:2]
    if max(h, w) > 2200:
        r = 2200 / max(h, w)
        bgr = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    # Local color-channel contrast retains blue pen on warm paper.
    bg = cv2.blur(bgr, (55, 55)).astype("f")
    diff = (bg - bgr).max(axis=2)
    ink = np.clip((diff - 6) * 240 / max(24, np.percentile(diff, 99.4)), 0, 255).astype(
        "uint8"
    )
    for shape in [(1, max(40, ink.shape[1] // 14)), (max(60, len(ink) // 6), 1)]:
        line = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        ink = cv2.subtract(ink, line)
    return 255 - ink


def ocr(gray, psm):
    raw = subprocess.run(
        [
            "tesseract",
            "stdin",
            "stdout",
            "-l",
            "eng",
            "--oem",
            "1",
            "--psm",
            str(psm),
            "tsv",
        ],
        input=cv2.imencode(".png", gray)[1].tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(os.environ, OMP_THREAD_LIMIT="1"),
        check=True,
        timeout=90,
    )
    out = []
    for row in csv.DictReader(
        io.StringIO(raw.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE
    ):
        word = row["text"] or ""
        letters = sum(c.isalpha() for c in word)
        if letters < 2 or letters < len(word) * 0.65:
            continue
        box = tuple(int(row[k]) for k in ("left", "top", "width", "height"))
        x, y, w, h = box
        if (
            9 <= h <= gray.shape[0] * 0.24
            and 0.7 < w / h < 10
            and w < gray.shape[1] * 0.44
        ):
            out.append((float(row["conf"]), box))
    return out


from functools import lru_cache
from pathlib import Path
from .word_cutter import WordCutter, overlaps, _runs


@lru_cache(1)
def detector():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def rank(g, regions, passes):
    mask = (g < 179).astype("uint8")
    rects = [cv2.boundingRect(np.asarray(poly, dtype="float32")) for poly in regions]
    options = []
    for line, (x, y, w, h) in enumerate(rects):
        if h < 10 or h > g.shape[0] * 0.27:
            continue
        x, y = max(0, x), max(0, y)
        band = mask[y : y + h, x : x + w]
        if not band.size:
            continue
        # Measure spacing inside the middle of each detected band.
        central = band[h // 5 : 4 * h // 5]
        active = central.sum(0) >= max(1, int(0.028 * h))
        gaps = [(a, b) for a, b in _runs(~active) if a > 0 and b < len(active)]
        small = [b - a for a, b in gaps if b - a < 0.19 * h]
        gap = max(0.145 * h, 2.1 * np.median(small) if small else 0)
        cuts = [0] + [(a + b) // 2 for a, b in gaps if b - a >= gap] + [w]
        for l, r in zip(cuts, cuts[1:]):
            patch = band[:, l:r].copy()
            if not patch.size:
                continue
            u, v, b, d = cv2.boundingRect(patch)
            if d < 0.36 * h or b < 0.59 * h or b > 6 * h:
                continue
            options.append((47, line, (int(x + l + u), int(y + v), b, d)))
    for group in passes:
        for conf, box in group:
            x, y, w, h = box
            lines = [
                (abs((y + h / 2) - (b + d / 2)), i)
                for i, (a, b, c, d) in enumerate(rects)
                if a <= x + w / 2 <= a + c
                and b <= y + h / 2 <= b + d
                and 0.28 * d < h < 1.65 * d
            ]
            if lines:
                options.append((max(0, conf), min(lines)[1], box))
    ranked = []
    for conf, line, box in options:
        x, y, w, h = box
        m = mask[y : y + h, x : x + w]
        if not m.size or not 0.045 < m.mean() < 0.66 or not 1.06 < w / h < 6:
            continue
        agree = 0
        for _, _, (u, v, b, d) in options:
            inter = max(0, min(x + w, u + b) - max(x, u)) * max(
                0, min(y + h, v + d) - max(y, v)
            )
            if inter > 0.39 * (w * h + b * d):
                agree += 1
        gap = max([b - a for a, b in _runs(m.sum(0) == 0) if a > 0 and b < w] + [0])
        score = (
            conf * 0.63
            + min(agree, 3) * 23
            - 90 * max(0, gap / h - 0.18)
            - 10 * abs(np.log(w / h / 2.6))
        )
        if y > g.shape[0] * 0.68 and h > g.shape[0] * 0.038:
            continue
        score += min(2.6, w / h) * 7
        score -= 42 * max(0, w / h - 3.35)
        score -= 160 * max(0, gap / h - 0.12)
        ranked.append((score, line, box))
    out = []
    for score, line, box in sorted(ranked, reverse=True):
        if not any(overlaps(box, b) for _, b in out):
            out.append((line, box))
    return out


class HybridCutter(WordCutter):
    def propose(self, path):
        return self._detect(Path(path).read_bytes())

    @lru_cache(2)
    def _detect(self, data):
        a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if a is None or min(a.shape[:2]) < 20:
            raise ValueError("Upload a readable page.")
        if max(a.shape[:2]) > 2200:
            scale = 2200 / max(a.shape[:2])
            a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        g = prepare(a)
        regions, _ = detector()(a, use_cls=False, use_rec=False)
        passes = [ocr(g, 6), ocr(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 11)]
        return g, (g < 179).astype("uint8") * 255, 0.0, rank(g, regions or [], passes)

    def _normalize_crop(self, gray, box):
        # Mask detached neighboring line fragments without binarizing ink.
        x, y, w, h = box
        pad = max(2, int(h * 0.14))
        a, b = max(0, x - pad), max(0, y - pad)
        tile = gray[b : y + h + pad, a : x + w + pad].copy()
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (tile < 193).astype("uint8")
        )
        keep = np.zeros(len(stats), np.uint8)
        for k, (l, t, r, d, size) in enumerate(stats[1:], 1):
            cy = (t + d / 2 + b - y) / h
            if 0.01 < cy < 0.99 and size >= 2 and l + r > x - a and l < x - a + w:
                keep[k] = 1
        tile[cv2.dilate(keep[labels], np.ones((3, 3), np.uint8)) == 0] = 255
        return super()._normalize_crop(tile, (x - a, y - b, w, h))
