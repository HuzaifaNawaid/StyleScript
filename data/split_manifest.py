"""Create writer-disjoint IAM manifests and the P5 test lock."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
from tempfile import TemporaryDirectory
from typing import NamedTuple

from yaml import YAMLError

from .audit_iam import IAM_WORD_ID
from .build_manifest import MANIFEST_COLUMNS, write_csv
from .loader import load_config


SPLITS = ("train", "val", "test")
LOCKED_FOLDER = "locked_test"


class ManifestRow(NamedTuple):
    word_id: str
    image_path: str
    form_id: str
    writer_id: str
    text: str
    text_len: str
    is_target_eligible: str
    split: str


@dataclass(frozen=True)
class SplitSettings:
    seed: int
    ratios: tuple[Fraction, ...]
    min_targets: int
    min_references: int
    num_refs: int
    max_len: int

    @classmethod
    def from_config(cls, config: dict):
        keys = ("seed", "min_eligible_targets", "min_reference_candidates", "num_refs", "max_len")
        values = [config.get(key) for key in keys]
        if any(type(value) is not int for value in values) or any(value < 1 for value in values[1:]):
            raise ValueError("Set an integer seed and positive integer eligibility and length settings.")
        raw_ratios = config.get("split_ratio")
        if not isinstance(raw_ratios, list) or len(raw_ratios) != len(SPLITS):
            raise ValueError("split_ratio must contain train, validation and test ratios.")
        ratios = tuple(Fraction(str(value)) for value in raw_ratios)
        if any(value <= 0 for value in ratios) or sum(ratios) != 1:
            raise ValueError("The three split ratios must be positive and sum to one.")
        seed, min_targets, min_references, num_refs, max_len = values
        return cls(seed, ratios, min_targets, min_references, num_refs, max_len)

    def report_values(self) -> dict:
        return {
            "seed": self.seed,
            "ratios": {name: float(ratio) for name, ratio in zip(SPLITS, self.ratios)},
            "min_eligible_targets": self.min_targets,
            "min_reference_candidates": self.min_references,
            "num_refs": self.num_refs,
            "max_len": self.max_len,
        }


def read_presplit_manifest(data: bytes, root: Path, max_len: int) -> list[ManifestRow]:
    rows = []
    word_ids, paths = set(), set()
    form_writers = {}
    target_pattern = re.compile(rf"[a-z]{{1,{max_len}}}")
    with StringIO(data.decode("utf-8"), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != MANIFEST_COLUMNS:
            raise ValueError("Expected the SRS master manifest CSV header.")
        for line, values in enumerate(reader, start=2):
            if len(values) != len(MANIFEST_COLUMNS):
                raise ValueError(f"Master manifest line {line}: expected eight fields.")
            row = ManifestRow(*values)
            image = PurePosixPath(row.image_path)
            match = IAM_WORD_ID.fullmatch(row.word_id)
            if (
                match is None or match["form"] != row.form_id
                or not row.writer_id.isascii() or not row.writer_id.isdecimal()
            ):
                raise ValueError(f"Master manifest line {line}: invalid word, form or writer ID.")
            if form_writers.setdefault(row.form_id, row.writer_id) != row.writer_id:
                raise ValueError(f"Master manifest line {line}: a form maps to multiple writers.")
            if (
                image.is_absolute() or ".." in image.parts or "\\" in row.image_path
                or not image.parts or ":" in image.parts[0]
                or image.as_posix() != row.image_path
                or image.stem != row.word_id or image.suffix.lower() != ".png"
            ):
                raise ValueError(f"Master manifest line {line}: invalid relative PNG path.")
            expected_eligibility = "true" if target_pattern.fullmatch(row.text) else "false"
            if row.split or row.text_len != str(len(row.text)) or row.is_target_eligible != expected_eligibility:
                raise ValueError(f"Master manifest line {line}: invalid pre-split label fields.")
            if row.word_id in word_ids or row.image_path in paths:
                raise ValueError(f"Master manifest line {line}: duplicate word or image.")
            if not (root / row.image_path).is_file():
                raise ValueError(f"Master manifest line {line}: PNG is missing under IAM root.")
            word_ids.add(row.word_id)
            paths.add(row.image_path)
            rows.append(row)
    if not rows:
        raise ValueError("The master manifest is empty.")
    return rows


def writer_counts(total: int, ratios: tuple[Fraction, ...]) -> list[int]:
    quotas = [total * ratio for ratio in ratios]
    counts = [int(quota) for quota in quotas]
    remainder_order = sorted(range(len(counts)), key=lambda i: (counts[i] - quotas[i], i))
    for index in remainder_order[:total - sum(counts)]:
        counts[index] += 1
    if min(counts) == 0:
        raise ValueError("Writer eligibility and split ratios must allow all three splits to be nonempty.")
    return counts


def split_by_writer(rows: list[ManifestRow], settings: SplitSettings) -> tuple[dict, list]:
    by_writer = defaultdict(list)
    for row in rows:
        by_writer[row.writer_id].append(row)

    eligible = []
    exclusions = []
    required_candidates = max(settings.min_references, settings.num_refs)
    for writer, words in sorted(by_writer.items()):
        targets = sum(word.is_target_eligible == "true" for word in words)
        candidates = len(words) - 1
        reasons = []
        if targets < settings.min_targets:
            reasons.append("too_few_targets")
        if candidates < required_candidates:
            reasons.append("too_few_reference_candidates")
        if reasons:
            exclusions.append((writer, targets, candidates, len(words), "|".join(reasons)))
        else:
            eligible.append(writer)

    counts = writer_counts(len(eligible), settings.ratios)
    random.Random(settings.seed).shuffle(eligible)
    splits = {}
    start = 0
    for name, count in zip(SPLITS, counts):
        splits[name] = sorted(
            (row._replace(split=name) for writer in eligible[start:start + count] for row in by_writer[writer]),
            key=lambda row: row.word_id,
        )
        start += count
    return splits, exclusions


def verify_t01(splits: dict, settings: SplitSettings) -> dict:
    """Check creation-time split integrity and reference witnesses before locking."""
    writer_split = {}
    word_ids, paths = set(), set()
    target_count = 0
    for name in SPLITS:
        if not splits[name]:
            raise ValueError("T01 failed: a split is empty.")
        by_writer = defaultdict(list)
        for row in splits[name]:
            if row.split != name or writer_split.setdefault(row.writer_id, name) != name:
                raise ValueError("T01 failed: writer overlap or invalid split membership.")
            if row.word_id in word_ids or row.image_path in paths:
                raise ValueError("T01 failed: a word ID or image path is duplicated.")
            word_ids.add(row.word_id)
            paths.add(row.image_path)
            by_writer[row.writer_id].append(row)
        for writer, group in by_writer.items():
            targets = [row for row in group if row.is_target_eligible == "true"]
            candidates = len(group) - 1
            if len(targets) < settings.min_targets or candidates < max(settings.min_references, settings.num_refs):
                raise ValueError("T01 failed: an assigned writer does not meet the sample thresholds.")
            target = targets[0]
            references = [row for row in group if row.word_id != target.word_id][:settings.num_refs]
            if len({row.word_id for row in references}) != settings.num_refs or any(
                row.writer_id != writer or row.split != name or row.word_id == target.word_id
                for row in references
            ):
                raise ValueError("T01 failed: invalid reference witness.")
            target_count += len(targets)
    return {
        "passed": True,
        "writer_disjoint": True,
        "unique_words_and_images": True,
        "targets_with_reference_capacity": target_count,
        "writer_reference_witnesses_checked": len(writer_split),
    }


def build_splits(root: Path, manifest: Path, out_dir: Path, config: dict) -> dict:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"IAM root is not a directory: {root}")
    settings = SplitSettings.from_config(config)
    manifest = (root / manifest).resolve()
    if LOCKED_FOLDER in manifest.parts or manifest.is_relative_to(out_dir.resolve()):
        raise ValueError("Use the M1-T3 pre-split master, outside the split output folder.")
    source = manifest.read_bytes()
    source_digest = sha256(source).hexdigest()
    configured_hash = config.get("split_hash")
    if out_dir.exists():
        lock = out_dir / "test_manifest_lock.json"
        if not lock.is_file():
            raise ValueError(f"Expected a new output folder or an existing locked split: {out_dir}")
        report = json.loads((out_dir / "split_report.json").read_text(encoding="utf-8"))
        lock_info = json.loads(lock.read_text(encoding="utf-8"))
        if (
            report["source_master_sha256"] != source_digest
            or report["settings"] != settings.report_values()
            or configured_hash not in (None, report["split_hash"])
            or lock_info != report["test_lock"]
        ):
            raise ValueError("This output folder is already locked for different inputs or settings.")
        if any(not (out_dir / name).is_file() for name in report["files"]):
            raise ValueError("The locked split has a missing artifact. Recover it from the original storage.")
        for name in ("train", "val"):
            digest = sha256((out_dir / f"manifest_{name}.csv").read_bytes()).hexdigest()
            if digest != report["split_csv_sha256"][name]:
                raise ValueError(f"The saved {name} manifest differs from the recorded digest.")
        return report

    rows = read_presplit_manifest(source, root, settings.max_len)
    splits, exclusions = split_by_writer(rows, settings)
    t01 = verify_t01(splits, settings)
    if sum(map(len, splits.values())) + sum(row[3] for row in exclusions) != len(rows):
        raise ValueError("T01 failed: the split and exclusion counts do not match the input.")

    split_paths = {
        "train": "manifest_train.csv",
        "val": "manifest_val.csv",
        "test": f"{LOCKED_FOLDER}/manifest_test.csv",
    }
    master_path = f"{LOCKED_FOLDER}/master_manifest.csv"
    train_writer_index = {
        writer: index for index, writer in enumerate(sorted({row.writer_id for row in splits["train"]}))
    }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m1-t4-", dir=out_dir.parent) as directory:
        staged = Path(directory) / "split"
        (staged / LOCKED_FOLDER).mkdir(parents=True)
        for name in SPLITS:
            write_csv(staged / split_paths[name], MANIFEST_COLUMNS, splits[name])
        digests = {name: sha256((staged / split_paths[name]).read_bytes()).hexdigest() for name in SPLITS}
        hash_record = "".join(f"{name}:{digests[name]}\n" for name in SPLITS)
        split_hash = sha256(hash_record.encode("utf-8")).hexdigest()
        if configured_hash not in (None, split_hash):
            raise ValueError("config.yaml split_hash differs from the generated split.")
        test_lock = {
            "manifest": split_paths["test"],
            "sha256": digests["test"],
            "split_hash": split_hash,
            "access": "P5 after approval",
        }
        summaries = {
            name: {
                "writers": len({row.writer_id for row in assigned}),
                "rows": len(assigned),
                "target_eligible": sum(row.is_target_eligible == "true" for row in assigned),
            }
            for name, assigned in splits.items()
        }
        report = {
            "source_master_sha256": source_digest,
            "settings": settings.report_values(),
            "input_rows": len(rows),
            "excluded_writers": len(exclusions),
            "excluded_rows": sum(row[3] for row in exclusions),
            "splits": summaries,
            "t01_at_creation": t01,
            "split_csv_sha256": digests,
            "split_hash": split_hash,
            "test_lock": test_lock,
            "files": [
                *split_paths.values(), master_path, "writer_exclusions.csv", "training_writer_index.json",
                "split_report.json", "test_manifest_lock.json",
            ],
        }
        master = sorted((row for assigned in splits.values() for row in assigned), key=lambda row: row.word_id)
        write_csv(staged / master_path, MANIFEST_COLUMNS, master)
        write_csv(
            staged / "writer_exclusions.csv",
            ("writer_id", "eligible_targets", "reference_candidates_after_target", "excluded_rows", "reason"),
            exclusions,
        )
        for filename, content in (
            ("training_writer_index.json", train_writer_index),
            ("test_manifest_lock.json", test_lock),
            ("split_report.json", report),
        ):
            (staged / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        staged.rename(out_dir)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Extracted IAM root. Defaults to IAM_ROOT.")
    parser.add_argument("--config", type=Path, required=True, help="StyleScript config.yaml.")
    parser.add_argument("--manifest", type=Path, required=True, help="M1-T3 pre-split master manifest.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Restricted split output folder.")
    args = parser.parse_args(argv)
    root_value = args.root or os.environ.get("IAM_ROOT")
    if not root_value:
        parser.error("Pass --root or set IAM_ROOT to the extracted IAM directory.")
    try:
        config = load_config(args.config)
        if not isinstance(config, dict):
            raise ValueError("Expected a YAML config mapping.")
        report = build_splits(Path(root_value), args.manifest, args.out_dir, config)
    except (OSError, ValueError, KeyError, ZeroDivisionError, csv.Error, YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    print(f"Split evidence in {args.out_dir}")


if __name__ == "__main__":
    main()
