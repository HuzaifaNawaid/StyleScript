"""Inventory the IAM mirror and audit the word transcriptions."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from typing import NamedTuple

from PIL import Image, ImageDraw
from yaml import YAMLError

from .loader import load_config


IAM_FORM_ID = re.compile(r"[a-z][0-9]{2}-[0-9]{3}[a-z]*")
IAM_WORD_ID = re.compile(rf"(?P<form>{IAM_FORM_ID.pattern})-[0-9]{{2}}-[0-9]{{2}}")
ORIGINAL_WORD_COUNT = 115_320
ORIGINAL_WRITER_COUNT = 657
PREVIEW_LINES = 5
PREVIEW_CHARS = 240
SPOT_CHECK_SIZE = 20


class WordLabel(NamedTuple):
    status: str
    text: str


@dataclass
class LabelScan:
    records: dict[str, WordLabel]
    duplicates: set[str]
    conflicts: set[str]
    malformed_count: int
    malformed_examples: list[dict]
    component_count_rows: int = 0


def scan_labels(path: Path) -> LabelScan:
    scan = LabelScan({}, set(), set(), 0, [])
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            text = line.rstrip("\r\n")
            if not text.strip() or text.lstrip().startswith("#"):
                continue
            # Some IAM rows have a component count before the bounding box.
            # A numeric eighth field means the grammatical tag is the ninth field.
            label_offset = 8
            fields = text.split(maxsplit=label_offset)
            if len(fields) == 9 and fields[7].removeprefix("-").isdecimal():
                label_offset = 9
                fields = text.split(maxsplit=label_offset)
            if (
                len(fields) != label_offset + 1
                or not IAM_WORD_ID.fullmatch(fields[0])
                or not all(value.removeprefix("-").isdecimal() for value in fields[2:label_offset - 1])
                or fields[label_offset - 1].removeprefix("-").isdecimal()
            ):
                scan.malformed_count += 1
                if len(scan.malformed_examples) < PREVIEW_LINES:
                    scan.malformed_examples.append({"line": line_number, "text": text[:PREVIEW_CHARS]})
                continue
            word_id = fields[0]
            if label_offset == 9:
                scan.component_count_rows += 1
            label = WordLabel(fields[1], fields[label_offset])
            if word_id in scan.records:
                scan.duplicates.add(word_id)
                if scan.records[word_id] != label:
                    scan.conflicts.add(word_id)
            else:
                scan.records[word_id] = label
    return scan


def summarize_labels(path: Path, root: Path, scan: LabelScan, digest: str) -> dict:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": digest,
        "unique_label_id_count": len(scan.records),
        "duplicate_label_id_count": len(scan.duplicates),
        "conflicting_label_id_count": len(scan.conflicts),
        "malformed_row_count": scan.malformed_count,
        "malformed_examples": scan.malformed_examples,
        "rows_with_component_count": scan.component_count_rows,
        "status_counts": dict(Counter(label.status for label in scan.records.values())),
    }


def audit_label_coverage(
    root: Path, images: list[Path], seed: int, label_path: Path, comparison_path: Path | None
) -> dict:
    source = scan_labels(label_path)
    source_digest = sha256(label_path.read_bytes()).hexdigest()
    result = {"source": summarize_labels(label_path, root, source, source_digest)}
    image_stems = Counter(path.stem for path in images)
    eligible = [
        path for path in images
        if image_stems[path.stem] == 1
        and path.stem in source.records
        and path.stem not in source.duplicates
    ]
    missing = image_stems.keys() - source.records.keys()
    orphaned = source.records.keys() - image_stems.keys()
    labeled_png_count = len(images) - sum(image_stems[word_id] for word_id in missing)
    result["coverage"] = {
        "png_with_unique_label_count": len(eligible),
        "png_missing_label_count": len(images) - labeled_png_count,
        "png_with_ambiguous_join_count": labeled_png_count - len(eligible),
        "label_ids_without_png_count": len(orphaned),
        "missing_label_id_examples": sorted(missing)[:PREVIEW_LINES],
        "label_ids_without_png_examples": sorted(orphaned)[:PREVIEW_LINES],
    }

    if comparison_path is not None:
        comparison_digest = sha256(comparison_path.read_bytes()).hexdigest()
        identical = comparison_digest == source_digest
        comparison = source if identical else scan_labels(comparison_path)
        comparison_summary = summarize_labels(comparison_path, root, comparison, comparison_digest)
        shared = source.records.keys() & comparison.records.keys()
        unambiguous = shared - source.duplicates - comparison.duplicates
        result["comparison"] = {
            **comparison_summary,
            "byte_identical": identical,
            "source_only_id_count": len(source.records.keys() - comparison.records.keys()),
            "comparison_only_id_count": len(comparison.records.keys() - source.records.keys()),
            "shared_ambiguous_id_count": len(shared) - len(unambiguous),
            "different_text_count": sum(
                source.records[key].text != comparison.records[key].text for key in unambiguous
            ),
            "different_status_count": sum(
                source.records[key].status != comparison.records[key].status for key in unambiguous
            ),
        }

    samples = random.Random(seed).sample(eligible, min(SPOT_CHECK_SIZE, len(eligible)))
    result["spot_check"] = [
        {
            "image_path": path.relative_to(root).as_posix(),
            "word_id": path.stem,
            "status": source.records[path.stem].status,
            "text": source.records[path.stem].text,
        }
        for path in samples
    ]
    return result


def save_spot_check(root: Path, samples: list[dict], destination: Path) -> list[str]:
    columns, tile_width, tile_height = 4, 300, 132
    rows = max(1, (len(samples) + columns - 1) // columns)
    with Image.new("RGB", (columns * tile_width, rows * tile_height), "white") as grid:
        draw = ImageDraw.Draw(grid)
        unreadable = []
        if not samples:
            draw.text((8, 8), "No unambiguous image-label pairs found.", fill="black")
        for index, entry in enumerate(samples):
            x = (index % columns) * tile_width
            y = (index // columns) * tile_height
            draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), outline="silver")
            draw.text((x + 8, y + 6), f"{index + 1:02}. {entry['word_id']} [{entry['status']}]", fill="black")
            label = ascii(entry["text"])
            if len(label) > 46:
                label = label[:43] + "..."
            draw.text((x + 8, y + 22), label, fill="black")
            try:
                with Image.open(root / entry["image_path"]) as image:
                    word = image.convert("L")
                word.thumbnail((tile_width - 16, tile_height - 50))
                grid.paste(word, (x + 8, y + 42))
            except OSError:
                unreadable.append(entry["image_path"])
                draw.text((x + 8, y + 42), "Unreadable PNG", fill="black")
        grid.save(destination)
    return unreadable


def preview_text(path: Path, root: Path) -> dict:
    first_lines = []
    non_comment_lines = []
    with path.open(encoding="utf-8-sig", errors="backslashreplace") as stream:
        for line_number, line in enumerate(stream, start=1):
            text = line.rstrip("\r\n")
            preview = text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."
            entry = {"line": line_number, "text": preview}
            if len(first_lines) < PREVIEW_LINES:
                first_lines.append(entry)
            if text.strip() and not text.lstrip().startswith("#"):
                non_comment_lines.append(entry)
            if len(non_comment_lines) == PREVIEW_LINES:
                break
    return {
        "path": path.relative_to(root).as_posix(),
        "first_lines": first_lines,
        "first_non_comment_lines": non_comment_lines,
    }


def audit_dataset(
    root: Path, cfg: dict, *, labels: Path | None = None, compare_labels: Path | None = None
) -> dict:
    """Report the observed inventory and optionally verify the image-label join."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"IAM root is not a directory: {root}")
    if not isinstance(cfg, dict) or type(cfg.get("seed")) is not int:
        raise ValueError("The config must contain an integer seed.")

    images = []
    text_paths = []
    metadata_candidates = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".png":
            images.append(path)
        elif suffix == ".txt":
            text_paths.append(path)
        if path.name.lower() == "forms.txt" or suffix == ".xml":
            metadata_candidates.append(path.relative_to(root).as_posix())

    images.sort(key=lambda path: path.as_posix())
    name_counts = Counter(path.stem for path in images)
    form_ids = set()
    unexpected_names = []
    for path in images:
        match = IAM_WORD_ID.fullmatch(path.stem)
        if match:
            form_ids.add(match["form"])
        else:
            unexpected_names.append(path.relative_to(root).as_posix())

    seed = cfg["seed"]
    example_paths = random.Random(seed).sample(images, min(PREVIEW_LINES, len(images)))
    duplicate_ids = sorted(stem for stem, count in name_counts.items() if count > 1)
    report = {
        "root": str(root),
        "root_entries": sorted(path.name for path in root.iterdir() if path.name != ".stylescript-iam-ready"),
        "seed": seed,
        "png_count": len(images),
        "original_iam_word_count": ORIGINAL_WORD_COUNT,
        "difference_from_original_word_count": len(images) - ORIGINAL_WORD_COUNT,
        "png_names_matching_iam_pattern": len(images) - len(unexpected_names),
        "png_names_outside_pattern": len(unexpected_names),
        "unmatched_name_examples": unexpected_names[:PREVIEW_LINES],
        "form_ids_in_matching_names": len(form_ids),
        "duplicate_png_stem_count": len(duplicate_ids),
        "duplicate_png_stem_examples": duplicate_ids[:PREVIEW_LINES],
        "seeded_png_examples": [path.relative_to(root).as_posix() for path in example_paths],
        "txt_count": len(text_paths),
        "txt_previews": [preview_text(path, root) for path in sorted(text_paths, key=lambda path: path.as_posix())],
        "forms_txt_and_xml_candidates": sorted(metadata_candidates),
        "original_iam_writer_count": ORIGINAL_WRITER_COUNT,
        "writer_mapping": "unverified",
    }
    if labels is not None:
        label_paths = [(root / path).resolve() for path in (labels, compare_labels) if path is not None]
        if any(not path.is_relative_to(root) for path in label_paths):
            raise ValueError("Label files must be inside the extracted IAM root.")
        comparison_path = label_paths[1] if len(label_paths) == 2 else None
        report["label_audit"] = audit_label_coverage(root, images, seed, label_paths[0], comparison_path)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Extracted IAM root. Defaults to IAM_ROOT.")
    parser.add_argument("--config", type=Path, required=True, help="StyleScript config.yaml.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where to save audit files.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory-only", action="store_true", help="Inspect file layout and text previews.")
    mode.add_argument("--labels", type=Path, help="Label file, relative to the IAM root.")
    parser.add_argument("--compare-labels", type=Path, help="Second label file, relative to the IAM root.")
    args = parser.parse_args(argv)

    if args.compare_labels is not None and args.labels is None:
        parser.error("--compare-labels requires --labels.")
    root = args.root
    if root is None:
        root_from_env = os.environ.get("IAM_ROOT")
        if not root_from_env:
            parser.error("Pass --root or set IAM_ROOT to the extracted IAM directory.")
        root = Path(root_from_env)

    try:
        report = audit_dataset(root, load_config(args.config), labels=args.labels, compare_labels=args.compare_labels)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.labels is not None:
            audit = report["label_audit"]
            grid_path = args.out_dir / "spot_check.png"
            audit["spot_check_unreadable"] = save_spot_check(root, audit["spot_check"], grid_path)
            audit["spot_check_status"] = "awaiting visual review"
            destination = args.out_dir / "dataset_label_audit.json"
        else:
            destination = args.out_dir / "dataset_inventory.json"
        summary = json.dumps(report, ensure_ascii=True, indent=2)
        destination.write_text(summary + "\n", encoding="utf-8")
    except (OSError, ValueError, YAMLError) as error:
        parser.error(str(error))
    if args.labels is None:
        print(summary)
        print(f"Inventory saved to {destination}")
    else:
        print(json.dumps(report["label_audit"], ensure_ascii=True, indent=2))
        print(f"Spot-check grid saved to {grid_path}")
        print(f"Label audit saved to {destination}")


if __name__ == "__main__":
    main()
