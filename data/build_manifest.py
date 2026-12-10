"""Build the pre-split IAM master manifest and record exclusions."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
from string import ascii_lowercase
from tempfile import TemporaryDirectory

from PIL import Image
from yaml import YAMLError

from .audit_iam import IAM_WORD_ID, scan_labels
from .build_writer_map import WRITER_MAP_COLUMNS
from .loader import load_config


MANIFEST_COLUMNS = (
    "word_id", "image_path", "form_id", "writer_id", "text", "text_len",
    "is_target_eligible", "split",
)
REJECTION_COLUMNS = ("word_id", "image_path", "reason")


def read_writer_map(path: Path) -> dict[str, str]:
    writers = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != WRITER_MAP_COLUMNS:
            raise ValueError(f"{path}: expected writer-map columns word,form,writer.")
        for line, row in enumerate(reader, start=2):
            if len(row) != len(WRITER_MAP_COLUMNS):
                raise ValueError(f"{path}:{line}: expected a word, form and writer.")
            word, form, writer = row
            match = IAM_WORD_ID.fullmatch(word)
            if (
                match is None or match["form"] != form
                or not writer.isascii() or not writer.isdecimal()
            ):
                raise ValueError(f"{path}:{line}: invalid word, form or writer ID.")
            if word in writers:
                raise ValueError(f"{path}:{line}: duplicate writer mapping for {word}.")
            writers[word] = writer
    return writers


def unreadable_png(path: Path) -> bool:
    try:
        with Image.open(path, formats=["PNG"]) as image:
            image.load()
    except (OSError, Image.DecompressionBombError):
        return True
    return False


def build_master_manifest(
    root: Path, labels_path: Path, writer_map_path: Path, max_len: int
) -> tuple[list[tuple], list[tuple[str, str, str]], dict]:
    """Join unambiguous transcriptions, writer IDs and readable local PNGs."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"IAM root is not a directory: {root}")
    if type(max_len) is not int or max_len < 1:
        raise ValueError("The config must contain a positive integer max_len.")
    labels_path = (root / labels_path).resolve()
    writer_map_path = (root / writer_map_path).resolve()
    labels = scan_labels(labels_path)
    if not labels.records:
        raise ValueError(f"No usable IAM label rows in {labels_path}.")
    writers = read_writer_map(writer_map_path)

    images = defaultdict(list)
    for path in root.rglob("*"):
        if path.suffix.lower() == ".png" and path.is_file():
            images[path.stem].append(path)
    if not images:
        raise ValueError(f"No PNGs found in IAM root: {root}")

    target_pattern = re.compile(rf"[a-z]{{1,{max_len}}}")
    manifest = []
    rejections = []
    eligible_words = 0
    letters = Counter({letter: 0 for letter in ascii_lowercase})
    lengths = Counter({length: 0 for length in range(1, max_len + 1)})
    retained_statuses = Counter()
    for word_id, paths in sorted(images.items()):
        if len(paths) > 1:
            rejections.extend(
                (word_id, path.relative_to(root).as_posix(), "duplicate_png_id")
                for path in sorted(paths, key=lambda item: item.as_posix())
            )
            continue
        path = paths[0]
        relative = path.relative_to(root).as_posix()
        match = IAM_WORD_ID.fullmatch(word_id)
        if match is None:
            rejections.append((word_id, relative, "invalid_word_id"))
            continue
        if word_id not in labels.records:
            rejections.append((word_id, relative, "missing_label"))
            continue
        if word_id in labels.duplicates:
            rejections.append((word_id, relative, "ambiguous_label"))
            continue
        if word_id not in writers:
            rejections.append((word_id, relative, "missing_writer_mapping"))
            continue
        if unreadable_png(path):
            rejections.append((word_id, relative, "unreadable_png"))
            continue

        label = labels.records[word_id]
        eligible = target_pattern.fullmatch(label.text) is not None
        manifest.append((
            word_id, relative, match["form"], writers[word_id], label.text,
            len(label.text), "true" if eligible else "false", "",
        ))
        retained_statuses[label.status] += 1
        if eligible:
            eligible_words += 1
            letters.update(label.text)
            lengths[len(label.text)] += 1

    rejected_pngs = len(rejections)
    missing_pngs = (labels.records.keys() | writers.keys()) - images.keys()
    rejections.extend((word_id, "", "missing_png") for word_id in sorted(missing_pngs))
    counts = {
        "label_file": str(labels_path),
        "writer_map_file": str(writer_map_path),
        "png_count": sum(len(paths) for paths in images.values()),
        "manifest_row_count": len(manifest),
        "target_eligible_count": eligible_words,
        "reference_only_count": len(manifest) - eligible_words,
        "retained_writer_count": len({row[3] for row in manifest}),
        "retained_segmentation_status_counts": dict(sorted(retained_statuses.items())),
        "rejected_png_count": rejected_pngs,
        "missing_png_id_count": len(missing_pngs),
        "rejections_by_reason": dict(sorted(Counter(row[2] for row in rejections).items())),
        "malformed_label_row_count": labels.malformed_count,
        "malformed_label_examples": labels.malformed_examples,
        "target_letter_counts": dict(letters),
        "target_length_counts": dict(lengths),
    }
    return manifest, rejections, counts


def write_csv(path: Path, columns: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Extracted IAM root. Defaults to IAM_ROOT.")
    parser.add_argument("--config", type=Path, required=True, help="StyleScript config.yaml.")
    parser.add_argument("--labels", type=Path, required=True, help="Official words.txt path.")
    parser.add_argument("--writer-map", type=Path, required=True, help="Verified writer_map.csv path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Restricted output folder.")
    args = parser.parse_args(argv)
    root_from_env = os.environ.get("IAM_ROOT")
    if args.root is None and not root_from_env:
        parser.error("Pass --root or set IAM_ROOT to the extracted IAM directory.")
    root = args.root if args.root is not None else Path(root_from_env)

    try:
        config = load_config(args.config)
        if not isinstance(config, dict) or "max_len" not in config:
            raise ValueError("The config must contain max_len.")
        manifest, rejections, counts = build_master_manifest(root, args.labels, args.writer_map, config["max_len"])
        args.out_dir.mkdir(parents=True, exist_ok=True)
        summary = json.dumps(counts, ensure_ascii=True, indent=2)
        with TemporaryDirectory(dir=args.out_dir) as directory:
            staging = Path(directory)
            write_csv(staging / "master_manifest.csv", MANIFEST_COLUMNS, manifest)
            write_csv(staging / "manifest_rejections.csv", REJECTION_COLUMNS, rejections)
            (staging / "manifest_counts.json").write_text(summary + "\n", encoding="utf-8")
            for name in ("master_manifest.csv", "manifest_rejections.csv", "manifest_counts.json"):
                (staging / name).replace(args.out_dir / name)
    except (OSError, ValueError, csv.Error, YAMLError) as error:
        parser.error(str(error))
    print(summary)
    print(f"Manifest and reports saved to {args.out_dir}")


if __name__ == "__main__":
    main()
