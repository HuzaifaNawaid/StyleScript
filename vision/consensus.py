"""V10: estimate skew, propose complete spans and score independent word evidence."""

from functools import lru_cache
from pathlib import Path
import re
import numpy as np
import cv2
from .hybrid import detector, prepare, ocr, rank
from .boundary import BoundaryCutter, isolate
from .quality import validate
from .word_cutter import _runs, overlaps


def straighten(a):
    h, w = a.shape[:2]
    lines = cv2.HoughLinesP(
        cv2.Canny(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 32, 90),
        1,
        np.pi / 720,
        70,
        minLineLength=int(0.28 * w),
        maxLineGap=14,
    )
    angles = [
        np.degrees(np.arctan2(y2 - y, x2 - x))
        for x, y, x2, y2 in (lines[:, 0] if lines is not None else [])
        if x2 - x > w * 0.27 and abs(y2 - y) < 0.35 * (x2 - x)
    ]
    angle = float(np.median(angles)) if len(angles) >= 4 else 0.0
    if abs(angle) < 0.45:
        return a, 0.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    size = np.ceil(abs(M[:, :2]) @ [w, h]).astype(int)
    M[:, 2] += (size - [w, h]) / 2
    return cv2.warpAffine(a, M, tuple(size), borderValue=(255, 255, 255)), angle


def spans(g, regions):
    for j, poly in enumerate(regions):
        x, y, w, h = cv2.boundingRect(np.array(poly, np.float32))
        x, y = max(0, x), max(0, y)
        if h < 11 or w < 0.6 * h:
            continue
        ink = (g[y : y + h, x : x + w] < 164).astype("uint8")
        if not ink.size:
            continue
        for frac in [0.12, 0.21, 0.32, 0.45, 0.60]:
            active = ink[int(0.16 * h) : int(0.84 * h)].any(0)
            cuts = (
                [0]
                + [
                    (l + r) // 2
                    for l, r in _runs(~active)
                    if l > 0 and r < w and r - l >= frac * h
                ]
                + [w]
            )
            for l, r in zip(cuts, cuts[1:]):
                u, v, b, d = cv2.boundingRect(ink[:, l:r])
                if d >= 0.32 * h and 0.55 * d <= b <= 8 * d:
                    yield j, (x + l + u, y + v, b, d)


def proposals(data):
    a = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
    if max(a.shape[:2]) > 2200:
        s = 2200 / max(a.shape[:2])
        a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    a, angle = straighten(a)
    g = prepare(a)
    regions, _ = detector()(a, use_cls=False, use_rec=False)
    regions = [] if regions is None else regions
    passes = [ocr(g, 6), ocr(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 11)]
    prior = rank(g, regions, passes)
    pool = {}
    for j, b in prior:
        pool[b] = [j, 0, 0]
    for j, b in spans(g, regions):
        pool.setdefault(b, [j, 0, 0])[1] += 1
    for group in passes:
        for conf, b in group:
            pool.setdefault(b, [-1, 0, 0])[2] = max(conf, pool.get(b, [-1, 0, 0])[2])
    info = []
    tiles = []
    for b, (j, n, conf) in pool.items():
        x, y, w, h = b
        if h > g.shape[0] * 0.25 or w > g.shape[1] * 0.65:
            continue
        if h < 10 or not 0.54 < w / h < 8:
            continue
        t, risk = isolate(g, b)
        if t is None:
            continue
        H, W = t.shape
        if H < 9 or W < 9 or W / H > 8:
            continue
        pad = max(2, int(0.1 * H))
        tiles.append(
            cv2.cvtColor(
                cv2.copyMakeBorder(
                    t, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
                ),
                cv2.COLOR_GRAY2BGR,
            )
        )
        info.append((j, b, n, conf, risk))
    rec = detector().text_rec(tiles)[0] if tiles else []
    rects = [cv2.boundingRect(np.asarray(poly, np.float32)) for poly in regions]
    line_tiles = [a[max(0, y) : y + h, max(0, x) : x + w] for x, y, w, h in rects]
    rs = detector().text_rec(line_tiles)[0] if line_tiles else []
    return g, angle, [(i, *s[:2]) for i, s in zip(info, rec)], list(zip(rects, rs))


def ranked(g, info, lines):
    from wordfreq import zipf_frequency

    scores = []
    sparse = sum(p > 0.8 for _, _, p in info) < 5
    for (line, b, n, conf, risk), word, prob in info:
        x, y, w, h = b
        if h > g.shape[0] * 0.25 or w > g.shape[1] * 0.65:
            continue
        name = word.strip(" .,:;!?'()-\"").lower()
        english = bool(re.fullmatch("[a-z]+(?:'[a-z]+)?", name))
        freq = zipf_frequency(name, "en") if english else 0
        known = freq >= 3.7
        if len(name) < 2 and not known and w / h < 1.3:
            continue
        if re.search(r"\w\s+\w", name) and prob > 0.75:
            continue
        ink = g[y : y + h, x : x + w] < 170
        gap = max([v - u for u, v in _runs(~ink.any(0)) if u > 0 and v < w] + [0]) / h
        sides = []
        for edge, direction in [(x, -1), (x + w, 1)]:
            length = round(0.75 * h)
            strip = (
                g[y + h // 5 : y + 4 * h // 5, max(0, edge - length) : edge][:, ::-1]
                if direction == -1
                else g[y + h // 5 : y + 4 * h // 5, edge : edge + length]
            )
            occupied = np.where((strip < 165).sum(0) >= max(1, 0.04 * h))[0]
            sides.append(occupied[0] / h if len(occupied) else 0.75)
        isolation = min(sides)
        score = (
            30 * prob
            + 26 * known
            + 8 * english
            + min(n, 4) * 3
            + conf * 0.23
            - 4 * min(risk, 6)
            + min(0.36, isolation) * 48
            - 60 * max(gap - 0.18, 0)
            - 5 * abs(np.log(w / h / 2.6))
        )
        if len(name) < 2:
            score -= 16
        if isolation < 0.065:
            score -= 16
        if not 0.04 < ink.mean() < 0.62:
            score -= 20
        score += min(6, freq) * 4
        if english and len(name) <= 3 and freq < 4.8:
            score -= 11
        if len(name) >= 4:
            score += 7
        if re.search("[A-Z]{3}", word) and any(
            word.upper() in ref for ref in ["ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        ):
            score -= 55
        for (l, t, u, v), (label, certainty) in lines:
            if not (l <= x + w / 2 <= l + u and t <= y + h / 2 <= t + v):
                continue
            if len(label) > 5 and (
                "abcde" in label.lower()
                or "12345" in label
                or len(re.findall("[a-z][A-Z]", label)) >= 3
                or re.search("[A-Z][a-z][A-Z][a-z]", label)
            ):
                score -= 60
            whole = w / u > 0.72 and w / u < 1.2
            if whole and len(label) >= 3 and label.isalpha():
                score += 20
            if len(name) > 1 and name in re.findall("[a-z']+", label.lower()):
                score += 17
            if (
                w / u < 0.67
                and len(label) >= 5
                and label.isalpha()
                and zipf_frequency(label.lower(), "en") >= 3.8
            ):
                score -= 38
        if n == 1 and conf < 15 and len(name) < 5:
            score -= 12
        if min(sides) < 0.22:
            score -= 16
        if risk == 0 and n >= 3:
            score += 6
        if sparse:
            score = (
                45
                + 10 * (w < 1.5 * h)
                + 20 * prob
                + conf * 0.25
                + min(n, 3) * 2
                - 5 * risk
                + 12 * known
                - 25 * (not english)
                - 15 * (len(name) < 2)
                - 15 * (h > np.median([r[0][1][3] for r in info]) * 1.4)
            )
        scores.append((float(score), line, b, word))
    out = []
    for row in sorted(scores, reverse=True):
        if not any(overlaps(row[2], other[2]) for other in out):
            out.append(row)
    return out


class WidePage(np.ndarray):
    pass


class ConsensusCutter(BoundaryCutter):
    def propose(self, path):
        validate(path)
        return self.analyse(Path(path).read_bytes())

    @lru_cache(2)
    def analyse(self, data):
        wide = wide_ink(cv2.imdecode(np.frombuffer(data, np.uint8), 1))
        if wide and len(wide[1]) >= 10:
            gray, boxes = wide
            return gray.view(WidePage), (gray < 179).astype("uint8") * 255, 0.0, boxes
        g, angle, info, lines = proposals(data)
        return (
            g,
            (g < 179).astype("uint8") * 255,
            angle,
            [(int(i), tuple(map(int,b))) for score, i, b, _ in ranked(g, info, lines) if score >= 25],
        )

    def _normalize_crop(self, gray, box):
        if not isinstance(gray, WidePage):
            return super()._normalize_crop(gray, box)
        x, y, w, h = box
        tile = gray[y : y + h, x : x + w]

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


def wide_ink(a):
    """Recover horizontally stretched blue handwriting, using observed glyph width."""
    b, g, r = cv2.split(a.astype("int16"))
    mask = ((b - r > 35) & (b - g > 20) & (r < 165)).astype("uint8")
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    widths = np.array(
        [
            (w, h)
            for x, y, w, h, area in stats
            if area > 50 and min(w, h) > 6 and w < 0.2 * mask.shape[1]
        ]
    )
    if len(widths) < 20 or np.median(widths[:, 0] / widths[:, 1]) < 1.85:
        return None
    w, h = np.median(widths, axis=0)
    groups = cv2.dilate(
        mask, np.ones((max(2, round(0.32 * h)), round(0.6 * w)), np.uint8)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
    gray = prepare(a)
    gray[cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0] = 255
    boxes = []
    for j, (x, y, u, v, area) in enumerate(stats[1:].tolist(), 1):
        if u < 2 * w or area < 1.2 * w * h:
            continue
        seg = mask[y : y + v, x : x + u] * (labels[y : y + v, x : x + u] == j)
        l, t, W, H = cv2.boundingRect(seg)
        if not (2.1 * w < W < 11 * w and 0.8 * h < H < 5 * h and 1.4 < W / H < 12):
            continue
        near = (
            mask[y : y + v, max(0, int(x + l - 1.0 * w)) : x + l].sum()
            + mask[y : y + v, x + l + W : int(x + l + W + 1.0 * w)].sum()
        )
        if near < 0.06 * h * w:
            boxes.append((j, (x + l, y + t, W, H)))
    return gray, sorted(boxes, key=lambda e: abs(np.log(e[1][2] / w / 4)))
