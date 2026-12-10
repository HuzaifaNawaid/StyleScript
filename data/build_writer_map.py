"""Map IAM word images to verified writer IDs using official forms.txt metadata."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from yaml import YAMLError

from .audit_iam import IAM_FORM_ID, IAM_WORD_ID, PREVIEW_LINES
from .loader import load_config


WRITER_MAP_COLUMNS = ("word", "form", "writer")


@dataclass
class FormMetadata:
    writers: dict[str, set[str]] = field(default_factory=dict)
    duplicate_forms: set[str] = field(default_factory=set)
    malformed_count: int = 0
    malformed_examples: list[dict] = field(default_factory=list)


def read_forms(path: Path) -> FormMetadata:
    metadata = FormMetadata()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            fields = text.split(maxsplit=2)
            if (
                len(fields) < 2
                or not IAM_FORM_ID.fullmatch(fields[0])
                or not fields[1].isascii()
                or not fields[1].isdecimal()
            ):
                metadata.malformed_count += 1
                if len(metadata.malformed_examples) < PREVIEW_LINES:
                    metadata.malformed_examples.append({"line": line_number, "text": text[:120]})
                continue
            form, writer = fields[:2]
            if form in metadata.writers:
                metadata.duplicate_forms.add(form)
            metadata.writers.setdefault(form, set()).add(writer)
    return metadata


def build_writer_map(root: Path, mapping: Path, seed: int) -> tuple[list[tuple[str, str, str]], dict]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"IAM root is not a directory: {root}")
    mapping = (root / mapping).resolve()
    metadata = read_forms(mapping)
    verified = {form: next(iter(ids)) for form, ids in metadata.writers.items() if len(ids) == 1}
    conflicts = sorted(form for form, ids in metadata.writers.items() if len(ids) > 1)

    words = Counter(path.stem for path in root.rglob("*") if path.suffix.lower() == ".png" and path.is_file())
    mapped = []
    exclusions = Counter()
    missing_forms = set()
    forms_in_images = set()
    for word, count in sorted(words.items()):
        match = IAM_WORD_ID.fullmatch(word)
        if match is None:
            exclusions["unrecognized_png_id"] += count
            continue
        form = match["form"]
        forms_in_images.add(form)
        if count > 1:
            exclusions["duplicate_png_id"] += count
        elif form in verified:
            mapped.append((word, form, verified[form]))
        elif form in metadata.writers:
            exclusions["conflicting_form_mapping"] += count
        else:
            exclusions["missing_form_mapping"] += count
            missing_forms.add(form)

    png_count = sum(words.values())
    coverage_complete = bool(png_count) and not exclusions and metadata.malformed_count == 0
    samples = random.Random(seed).sample(mapped, min(PREVIEW_LINES, len(mapped)))
    report = {
        "source": "A",
        "mapping_file": str(mapping),
        "mapping_sha256": sha256(mapping.read_bytes()).hexdigest(),
        "source_form_count": len(metadata.writers),
        "source_verified_writer_count": len(set(verified.values())),
        "duplicate_source_form_count": len(metadata.duplicate_forms),
        "conflicting_source_form_count": len(conflicts),
        "conflicting_form_examples": conflicts[:PREVIEW_LINES],
        "malformed_source_row_count": metadata.malformed_count,
        "malformed_source_examples": metadata.malformed_examples,
        "coverage": {
            "png_count": png_count,
            "png_with_verified_writer_count": len(mapped),
            "png_without_verified_writer_count": png_count - len(mapped),
            "image_form_count": len(forms_in_images),
            "mapped_form_count": len({form for _, form, _ in mapped}),
            "mapped_writer_count": len({writer for _, _, writer in mapped}),
            "missing_form_count": len(missing_forms),
            "missing_form_examples": sorted(missing_forms)[:PREVIEW_LINES],
            "exclusions_by_reason": dict(sorted(exclusions.items())),
            "complete": coverage_complete,
        },
        "seed": seed,
        "seeded_join_examples": [dict(zip(WRITER_MAP_COLUMNS, row)) for row in samples],
    }
    return mapped, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Extracted IAM root. Defaults to IAM_ROOT.")
    parser.add_argument("--config", type=Path, required=True, help="StyleScript config.yaml.")
    parser.add_argument("--mapping", type=Path, required=True, help="Official forms.txt path.")
    parser.add_argument("--source", choices=("A",), required=True, help="A is official IAM metadata.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Restricted output folder.")
    args = parser.parse_args(argv)
    root_from_env = os.environ.get("IAM_ROOT")
    if args.root is None and not root_from_env:
        parser.error("Pass --root or set IAM_ROOT to the extracted IAM directory.")
    root = args.root if args.root is not None else Path(root_from_env)

    try:
        config = load_config(args.config)
        if not isinstance(config, dict) or type(config.get("seed")) is not int:
            raise ValueError("The config must contain an integer seed.")
        rows, report = build_writer_map(root, args.mapping, config["seed"])
        args.out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = args.out_dir / "writer_map.csv"
        report_path = args.out_dir / "writer_mapping_report.json"
        complete = report["coverage"]["complete"]
        report["writer_map_csv"] = str(csv_path) if complete else None
        if not complete and csv_path.exists():
            report["prior_writer_map_present"] = True
        summary = json.dumps(report, indent=2, ensure_ascii=True)
        with TemporaryDirectory(dir=args.out_dir) as staging:
            staging = Path(staging)
            if complete:
                with (staging / csv_path.name).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, lineterminator="\n")
                    writer.writerow(WRITER_MAP_COLUMNS)
                    writer.writerows(rows)
                (staging / csv_path.name).replace(csv_path)
            (staging / report_path.name).write_text(summary + "\n", encoding="utf-8")
            (staging / report_path.name).replace(report_path)
    except (OSError, ValueError, YAMLError) as error:
        parser.error(str(error))
    print(summary)
    print(f"Writer mapping report saved to {report_path}")


if __name__ == "__main__":
    main()
