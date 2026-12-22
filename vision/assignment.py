"""A4 notebook layout. All content comes from ordered word images."""

from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageChops

WIDTH, HEIGHT = 1240, 1754
LEFT, RIGHT, STEP = 133, 1160, 56
BLUE, BLACK = "#214d94", "#242936"


def word_mask(word, height):
    if hasattr(word, "detach"):
        word = word.detach().float().cpu().numpy()
    values = np.asarray(word)
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite grayscale word, H x W or 1 x H x W")
    if values.dtype == np.uint8:
        values = values.astype("f") / 127.5 - 1
    if values.min() < -1.001 or values.max() > 1.001:
        raise ValueError("Use floats in [-1,1] with white = 1, or uint8")
    # Bounded contrast stretching preserves faint strokes without thickening all ink.
    depth = np.clip((1 - values) * 0.5, 0, 1)
    core = depth[depth > 0.12]
    if not core.size:
        raise ValueError("Blank word. Check Generator output and polarity.")
    peak = max(0.35, float(np.percentile(core, 95)))
    alpha = Image.fromarray(
        np.rint(255 * np.clip((depth - 0.035) / peak, 0, 1) ** 0.79).astype("uint8")
    )
    bounds = alpha.point(lambda v: 255 if v > 48 else 0).getbbox()
    if not bounds:
        raise ValueError("Blank word. Check Generator output and polarity.")
    alpha = alpha.crop(bounds)
    # Compensate for low contrast in thin downsampled pen marks.
    if np.asarray(alpha).mean() < 40:
        from PIL import ImageFilter

        stroke = alpha.filter(ImageFilter.MaxFilter(3))
        alpha = Image.blend(alpha, stroke, min(0.21, 6 / alpha.height))
    scale = min(height / alpha.height, (RIGHT - LEFT) / alpha.width)
    return alpha.resize(
        (max(1, round(alpha.width * scale)), max(1, round(alpha.height * scale))),
        Image.Resampling.LANCZOS,
    )


def optical_size(mask, size, reference):
    # Middle 80% of ink mass estimates the writing body without distant dots.
    row = np.asarray(mask, dtype=float).sum(axis=1)
    if row.sum() == 0:
        raise ValueError("Blank word after resizing")
    hi, lo = np.searchsorted(row.cumsum(), row.sum() * np.array([0.10, 0.90]))
    target = size * (0.55 if reference else 0.59)
    ratio = float(np.clip(target / (lo - hi + 1), 0.86, 1.08))
    scaled = max(1, min(round(size * 1.18), round(mask.height * ratio)))
    width = max(1, round(mask.width * scaled / mask.height))
    return mask.resize((width, scaled), Image.Resampling.LANCZOS)


def document_seed(words, labels):
    state = hashlib.sha256(" ".join(labels).encode())
    for word in words:
        if hasattr(word, "detach"):
            word = word.detach().float().cpu().numpy()
        state.update(np.ascontiguousarray(word).tobytes())
    return int.from_bytes(state.digest()[:8], "little")


def validate_layout(positions, count):
    if [item["index"] for item in positions] != list(range(count)):
        raise ValueError("Word order or count changed")
    pages = {}
    for item in positions:
        x, y, r, b = item["box"]
        if not LEFT <= x < r <= RIGHT or not 98 <= y < b < HEIGHT - 40:
            raise ValueError("Outside writing area")
        prior = pages.setdefault(item["page"], [])
        if any(x < u and l < r and y < v and t < b for l, t, u, v in prior):
            raise ValueError(
                "Overlapping words. Shorten the heading or review the input."
            )
        prior.append(item["box"])


FIELDS = ("text", "debit", "credit", "amount")


def tokens(blocks):
    return [
        token for b in blocks for field in FIELDS for token in b.get(field, "").split()
    ]


def paper(ruled, rng, n, varied, stock=None):
    from PIL import ImageFont

    page = (
        stock.copy()
        if stock is not None
        else Image.new("RGB", (WIDTH, HEIGHT), "#fdfbf3")
    )
    if varied:
        grain = rng.normal(0, 1.6, (HEIGHT, WIDTH, 1)).astype(np.int16)
        page = Image.fromarray(
            np.clip(np.asarray(page) + grain, 0, 255).astype("uint8")
        )
    pen = ImageDraw.Draw(page)
    if ruled:
        for base in range(155, HEIGHT - 66, STEP):
            pen.line((35, base, WIDTH - 33, base), fill="#b5c8d7", width=1)
        for y in (91, 98):
            pen.line((35, y, WIDTH - 33, y), fill="#99b4c5", width=2)
        pen.line((108, 48, 108, HEIGHT - 54), fill="#e09a96", width=2)
        pen.line((114, 48, 114, HEIGHT - 54), fill="#f2cbc3", width=1)
    font = ImageFont.truetype(
        str(Path(__file__).resolve().parents[1] / "assets/Caveat_400Regular.ttf"), 28
    )
    pen.text((1156, 53), f"Page   {n:02}", font=font, anchor="rt", fill="#708398")
    return page


def build_assignment(
    words,
    blocks,
    folder,
    *,
    varied=True,
    seed=None,
    ruled=True,
    ink=BLUE,
    reference=False,
    paper_photo=None,
    tilt_deg=0.0,
):
    """Consume token images once, in text, debit, credit, amount order."""
    folder = Path(folder)
    blocks = list(blocks)
    words = list(words)
    labels = tokens(blocks)
    if not labels or len(labels) != len(words):
        raise ValueError(f"Layout expects {len(labels)} words, received {len(words)}")
    if seed is None:
        seed = document_seed(words, labels)
    rng = np.random.default_rng(seed)
    from .finish import background, tilt

    stock = background(paper_photo, (WIDTH, HEIGHT)) if paper_photo else None
    phase = rng.uniform(0, 6.28)

    def flow(x, y):
        return round(1.65 * np.sin(phase + y * 0.03 + x * 0.005)) if varied else 0

    def underline(pen, left, right, y, color):
        points = [(xx, y + flow(xx, y)) for xx in range(left, right, 35)]
        pen.line(points + [(right, y + flow(right, y))], fill=color, width=2)

    sheets, positions = [], []

    def start():
        sheets.append(paper(ruled, rng, len(sheets) + 1, varied, stock))
        return 155

    def jitter(n):
        return int(rng.integers(-n, n + 1)) if varied else 0

    def place(index, x, y, mask, desc, color):
        base = y + flow(x, y) + jitter(1)
        top = base + desc - mask.height
        box = (x, top, x + mask.width, top + mask.height)
        if x < LEFT or box[2] > RIGHT or top < 0 or box[3] > HEIGHT:
            raise ValueError("Layout crossed a page margin")
        layer = Image.new("RGB", mask.size, "white")
        layer.paste(color, (0, 0, *mask.size), mask)
        page = sheets[-1]
        page.paste(ImageChops.multiply(page.crop(box), layer), box)
        positions.append(dict(index=index, page=len(sheets), box=box))

    y = start()
    i = 0
    for block in blocks:
        kind = block.get("kind", "body")
        if kind not in ("title", "heading", "meta", "body", "row", "bullet", "total"):
            raise ValueError("Unknown layout kind " + kind)
        if not block["text"].strip():
            raise ValueError("Empty block")
        if block.get("amount") and (block.get("credit") or block.get("debit")):
            raise ValueError("Use either amount or debit and credit")
        if block.get("new_page") and positions:
            y = start()
        elif kind in ("title", "heading") and y > 155:
            y += STEP
        size = {"title": 47, "heading": 37, "meta": 28}.get(kind, 32)
        color = BLACK if kind in ("heading", "meta", "total") else ink
        groups = {}
        for key in FIELDS:
            group = []
            for label in block.get(key, "").split():
                desc = any(c in "gjpqy," for c in label)
                asc = any(c.isupper() or c.isdigit() or c in "bdfhklt" for c in label)
                factor = (
                    1 if asc else 0.90 if desc else 0.64 if len(label) == 1 else 0.75
                )
                h = max(12, round(size * factor) + jitter(1))
                mask = word_mask(words[i], h)
                if (
                    key == "text"
                    and kind not in ("title", "heading")
                    and len(label) > 1
                    and not label[0].isdigit()
                ):
                    mask = optical_size(mask, size, reference)
                if varied:
                    mask = mask.rotate(
                        float(rng.uniform(-1.3, 1.3)),
                        Image.Resampling.BICUBIC,
                        expand=True,
                    )
                    mask = mask.point(
                        lambda v, k=float(rng.uniform(0.94, 1.05)): min(
                            255, round(v * k)
                        )
                    )
                offset = round(mask.height * 0.18) if desc else 1
                if reference:
                    # Ten reference images have no transcription to signal descenders.
                    profile = np.asarray(mask, dtype=float).sum(axis=1)
                    foot = np.searchsorted(profile.cumsum(), 0.90 * profile.sum())
                    offset = int(np.clip(mask.height - foot - 2, 1, 9))
                group.append((i, mask, offset))
                i += 1
            groups[key] = group
        left = LEFT + (34 if kind == "bullet" else 0)
        right = RIGHT
        amounts = []
        for field, anchor in [("debit", 906), ("credit", RIGHT), ("amount", RIGHT)]:
            group = groups[field]
            if not group:
                continue
            width = sum(m.width for _, m, _ in group) + 14 * (len(group) - 1)
            if width > (430 if field == "amount" else 222):
                raise ValueError("Amount too wide for column")
            x = anchor - width
            right = min(right, x - 32)
            for index, m, d in group:
                amounts.append((index, x, m, d))
                x += m.width + 14
        if block.get("debit") or block.get("credit"):
            right = min(right, 660)
        lines = []
        line = []
        used = 0
        for index, m, d in groups["text"]:
            if m.width > right - left:
                m = m.resize(
                    (right - left, max(1, round(m.height * (right - left) / m.width)))
                )
            gap = 15 + jitter(3)
            if line and used + gap + m.width > right - left:
                lines.append((line, used))
                line, used = [], 0
            if line:
                used += gap
            line.append((index, used, m, d))
            used += m.width
        lines.append((line, used))
        # Avoid leaving one short word stranded at the start of the final line.
        if len(lines) > 1 and len(line) == 1 and len(lines[-2][0]) > 2:
            before = lines[-2][0]
            last = before[-1]
            advance = last[2].width + 18
            if advance + used <= right - left:
                before.pop()
                lines[-2] = (before, before[-1][1] + before[-1][2].width)
                lines[-1] = (
                    [
                        (last[0], 0, last[2], last[3]),
                        (line[0][0], advance, line[0][2], line[0][3]),
                    ],
                    advance + used,
                )
        if (
            y + STEP * (len(lines) - 1 + int(kind in ("title", "heading")))
            > HEIGHT - 66
            and y > 155
            and len(lines) < 28
        ):
            y = start()
        for j, (line, length) in enumerate(lines):
            if y > HEIGHT - 66:
                y = start()
            x = left + (right - left - length) // 2 if kind == "title" else left
            pen = ImageDraw.Draw(sheets[-1])
            if kind == "bullet" and j == 0:
                pen.ellipse((LEFT, y - 17, LEFT + 8, y - 9), fill=color)
            for index, offset, m, d in line:
                place(index, x + offset, y, m, d, color)
            if kind in ("title", "heading"):
                underline(pen, x, x + length, y + 12, color)
            if j == len(lines) - 1:
                for index, ax, m, d in amounts:
                    place(index, ax, y, m, d, color)
                    if kind == "total":
                        pen.line(
                            (ax, y + 10, ax + m.width, y + 10), fill=color, width=2
                        )
            y += STEP
    validate_layout(positions, len(labels))
    sheets = [
        tilt(p, [w for w in positions if w["page"] == i], tilt_deg)
        for i, p in enumerate(sheets, 1)
    ]
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("page_[0-9][0-9][0-9].png"):
        if int(old.stem[5:]) > len(sheets):
            old.unlink()
    for n, page in enumerate(sheets, 1):
        page.save(folder / f"page_{n:03}.png", dpi=(150, 150))
    sheets[0].save(
        folder / "assignment.pdf",
        save_all=True,
        append_images=sheets[1:],
        resolution=150,
        quality=95,
    )
    (folder / "layout.json").write_text(json.dumps(positions, indent=2))
    (folder / "settings.json").write_text(
        json.dumps(
            dict(
                seed=int(seed),
                varied=varied,
                ruled=ruled,
                ink=ink,
                photo_stock=bool(paper_photo),
                tilt_deg=tilt_deg,
            ),
            indent=2,
        )
    )
    return sheets
