"""Inventory the IAM mirror before deciding how to parse its label files."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re

from yaml import YAMLError

from .loader import load_config


IAM_WORD_ID = re.compile(r"(?P<form>[a-z][0-9]{2}-[0-9]{3}[a-z]*)-[0-9]{2}-[0-9]{2}")
ORIGINAL_WORD_COUNT = 115_320
ORIGINAL_WRITER_COUNT = 657
PREVIEW_LINES = 5
PREVIEW_CHARS = 240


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


def audit_dataset(root: Path, cfg: dict) -> dict:
    """Report observed files and name patterns without interpreting label columns."""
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
    return {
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Extracted IAM root. Defaults to IAM_ROOT.")
    parser.add_argument("--config", type=Path, required=True, help="StyleScript config.yaml.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where to save dataset_inventory.json.")
    parser.add_argument("--inventory-only", action="store_true", help="Inspect file layout and text previews.")
    args = parser.parse_args(argv)

    if not args.inventory_only:
        parser.error("Use --inventory-only until the label formats have been verified.")
    root = args.root
    if root is None:
        root_from_env = os.environ.get("IAM_ROOT")
        if not root_from_env:
            parser.error("Pass --root or set IAM_ROOT to the extracted IAM directory.")
        root = Path(root_from_env)

    try:
        report = audit_dataset(root, load_config(args.config))
        summary = json.dumps(report, ensure_ascii=True, indent=2)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        destination = args.out_dir / "dataset_inventory.json"
        destination.write_text(summary + "\n", encoding="utf-8")
    except (OSError, ValueError, YAMLError) as error:
        parser.error(str(error))
    print(summary)
    print(f"Inventory saved to {destination}")


if __name__ == "__main__":
    main()
