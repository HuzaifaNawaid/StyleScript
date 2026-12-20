"""Right-region metrics and label-hidden sheets for S3 reconstruction reviews."""

import csv
from pathlib import Path
import random

from PIL import Image, ImageDraw

from models.generator import DECODER_COLUMNS


def baseline_last_conditioned_column(length):
    """Last zero-based output column reachable from valid positions in the baseline."""
    if type(length) is not int or not 1 <= length <= 10:
        raise ValueError("Expected a word length from 1 to 10.")
    # The context reaches through length + 1. Interpolation uses align_corners=False.
    last = max(j for j in range(DECODER_COLUMNS) if (j + 0.5) * 10 / DECODER_COLUMNS - 0.5 < length + 2)
    # Three width-doubling layers extend the right edge to 8*j+14. The final conv adds one.
    return min(127, 8 * last + 15)


def _overlap_summary(total_pixels, target, generated, overlap):
    union = target + generated - overlap
    return {
        "pixels": total_pixels, "target_ink_pixels": target, "generated_ink_pixels": generated,
        "intersection_pixels": overlap, "ink_precision": overlap / generated if generated else None,
        "ink_recall": overlap / target if target else None,
        "ink_iou": overlap / union if union else None,
        "extra_ink_fraction": (generated - overlap) / total_pixels if total_pixels else None,
    }


def spatial_metrics(subset, images, thresholds):
    """Score the area beyond each crop's baseline conditioning limit and pool by cohort."""
    rows, cohorts, all_counts = [], {}, []
    for sample, image, real in zip(subset.samples, images, subset.images, strict=True):
        limit = baseline_last_conditioned_column(len(sample["intended_word"]))
        target_ink = real <= thresholds["ink_threshold"]
        target = target_ink[..., limit + 1:]
        prediction = image[..., limit + 1:] <= thresholds["ink_threshold"]
        counts = (target.numel(), int(target.sum()), int(prediction.sum()), int((target & prediction).sum()))
        if "cohort" in sample:
            group = sample["cohort"]
        elif counts[1]:
            group = "ink_beyond_limit"
        else:
            group = "blank_beyond_limit" if counts[0] else "no_unreachable_columns"
        rows.append({
            **sample, "cohort": group, "legacy_last_conditioned_column": limit,
            "target_ink_fraction_beyond_limit": counts[1] / max(int(target_ink.sum()), 1),
            "right_region": _overlap_summary(*counts),
        })
        cohorts.setdefault(group, []).append(counts)
        all_counts.append(counts)
    return {
        "right_region": _overlap_summary(*(sum(column) for column in zip(*all_counts))),
        "cohorts": {group: _overlap_summary(*(sum(column) for column in zip(*counts)))
                    for group, counts in cohorts.items()},
        "samples": rows,
    }


def save_blind_review(destination, entries, *, seed):
    """Write numbered sheets, a blank transcription CSV, and a separate answer key."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    entries = list(entries)
    random.Random(seed).shuffle(entries)
    for first in range(0, len(entries), 16):
        path = destination / f"sheet-{first // 16 + 1:02d}.png"
        if path.exists():
            continue
        panel = Image.new("L", (264 * 4, 84 * 4), 255)
        draw = ImageDraw.Draw(panel)
        for slot, (_, image_path) in enumerate(entries[first:first + 16]):
            x, y = slot % 4 * 264, slot // 4 * 84
            draw.text((x + 4, y + 2), str(first + slot + 1), fill=0)
            with Image.open(image_path) as crop:
                panel.paste(crop.resize((256, 64), Image.Resampling.NEAREST), (x + 4, y + 16))
        panel.save(path)
    for name, header, rows in (
        ("transcriptions.csv", ["number", "transcription", "confidence", "notes"],
         [(number, "", "", "") for number in range(1, len(entries) + 1)]),
        ("answer-key.csv", ["number", *entries[0][0].keys()],
         [(number, *row.values()) for number, (row, _) in enumerate(entries, 1)]),
    ):
        path = destination / name
        if not path.exists():
            with path.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
    return destination
