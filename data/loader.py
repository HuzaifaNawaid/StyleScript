"""IAM word dataset and writer-capped training sampler."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
from typing import NamedTuple

import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def iam_root(root=None) -> Path:
    root = root or os.environ.get("IAM_ROOT")
    if root is None:
        raise ValueError("Pass the IAM root or set IAM_ROOT.")
    path = Path(root).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"IAM root is not a directory: {path}")
    return path


class Word(NamedTuple):
    word_id: str
    path: Path
    writer: str
    text: str
    eligible: bool


def read_words(manifest: Path, split: str, root: Path, max_len: int) -> list[Word]:
    from .build_manifest import MANIFEST_COLUMNS

    pattern = re.compile(rf"[a-z]{{1,{max_len}}}")
    words = []
    seen_ids, seen_paths = set(), set()
    with manifest.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(f"{manifest}: expected the SRS manifest columns.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{manifest}:{reader.line_num}: invalid field count.")
            path = PurePosixPath(row["image_path"])
            text = row["text"]
            eligible = bool(pattern.fullmatch(text))
            if (
                not path.parts or path.is_absolute() or ".." in path.parts
                or ":" in path.parts[0] or "\\" in row["image_path"]
                or row["split"] != split or row["text_len"] != str(len(text))
                or row["is_target_eligible"] != str(eligible).lower()
                or row["word_id"] in seen_ids or path in seen_paths
                or not row["word_id"] or not row["writer_id"]
            ):
                raise ValueError(f"{manifest}:{reader.line_num}: invalid or duplicate manifest row.")
            seen_ids.add(row["word_id"])
            seen_paths.add(path)
            words.append(Word(row["word_id"], root / path, row["writer_id"], text, eligible))
    if not words:
        raise ValueError(f"{manifest}: no {split} words.")
    return words


def verify_test_manifest(manifest: Path, lock_path: Path, split_hash: str | None) -> str:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (
        lock.get("manifest") != "locked_test/manifest_test.csv"
        or manifest.resolve() != (lock_path.parent / lock["manifest"]).resolve()
        or not split_hash or lock.get("split_hash") != split_hash
    ):
        raise ValueError("The authorized test manifest, lock and split version must agree.")
    digest = sha256(manifest.read_bytes()).hexdigest()
    if digest != lock.get("sha256"):
        raise ValueError("Test manifest digest differs from its lock.")
    return digest


class IAMWordDataset:
    def __init__(self, manifest_path: str, split: str, cfg: dict, train: bool = False, seed: int = 0,
                 *, root=None, invalid_ids=(), test_lock=None):
        if split not in ("train", "val", "test") or (train and split != "train"):
            raise ValueError("Training augmentation requires the train split.")
        manifest = Path(manifest_path)
        if split == "test":
            if test_lock is None:
                raise ValueError("Test requires the lock from the authorized P5 window.")
            verify_test_manifest(manifest, Path(test_lock), cfg.get("split_hash"))
        elif "locked_test" in manifest.resolve().parts:
            raise ValueError("Development datasets require train or validation manifests.")
        words = read_words(manifest, split, iam_root(root or cfg.get("iam_root")), cfg["max_len"])
        self.cfg, self.train, self.seed = cfg, train, seed
        self.num_refs = cfg["num_refs"]
        self.writers = {word.writer for word in words}
        reference_words = defaultdict(list)
        invalid_ids = set(invalid_ids)
        for word in words:
            if word.word_id not in invalid_ids:
                reference_words[word.writer].append(word)
        self.references = {
            writer: group for writer, group in reference_words.items() if len(group) > self.num_refs
        }
        self.reference_positions = {
            word.word_id: index for group in self.references.values() for index, word in enumerate(group)
        }
        self.targets = [
            word for word in words if word.eligible and word.word_id in self.reference_positions
        ]
        self.target_indices = defaultdict(list)
        for index, word in enumerate(self.targets):
            self.target_indices[word.writer].append(index)
        self.writer_indices = None
        if split == "train":
            self.writer_indices = {writer: index for index, writer in enumerate(sorted(self.writers))}
            index_path = manifest.with_name("training_writer_index.json")
            if index_path.is_file() and json.loads(index_path.read_text(encoding="utf-8")) != self.writer_indices:
                raise ValueError("The training manifest and saved writer index disagree.")
        if not self.targets:
            raise ValueError(f"{manifest}: no usable targets with {self.num_refs} reference candidates.")

    def __len__(self):
        return len(self.targets)

    def _encode_target(self, word, rng):
        import torch
        from .preprocess import preprocess_word

        target, _ = preprocess_word(word.path, self.cfg, rng=rng)
        length = len(word.text)
        ids = torch.zeros(self.cfg["max_len"], dtype=torch.long)
        ids[:length] = torch.tensor([ord(letter) - ord("a") + 1 for letter in word.text])
        return target, ids, length

    def _rng(self, index, epoch):
        return random.Random(f"{self.seed}:{epoch if self.train else 0}:{index}")

    def target_item(self, key):
        """Preprocess a target without loading its references."""
        index, epoch = key if isinstance(key, tuple) else (key, 0)
        rng = self._rng(index, epoch) if self.train else None
        return self._encode_target(self.targets[index], rng)

    def __getitem__(self, key):
        import torch
        from .preprocess import preprocess_word

        index, epoch = key if isinstance(key, tuple) else (key, 0)
        word = self.targets[index]
        rng = self._rng(index, epoch)
        group = self.references[word.writer]
        target_position = self.reference_positions[word.word_id]
        choices = rng.sample(range(len(group) - 1), self.num_refs)
        refs = [group[i + (i >= target_position)] for i in choices]
        augment = rng if self.train else None
        target, ids, length = self._encode_target(word, augment)
        ref_images = torch.stack([preprocess_word(ref.path, self.cfg, rng=augment)[0] for ref in refs])
        writer_idx = None if self.writer_indices is None else self.writer_indices[word.writer]
        sample_ids = word.word_id, tuple(ref.word_id for ref in refs)
        return ref_images, target, ids, length, ids != 0, writer_idx, sample_ids


class WriterEpochSampler:
    def __init__(self, dataset: IAMWordDataset, cap: int = 20, seed: int = 0):
        if cap < 1:
            raise ValueError("Writer sample cap must be positive.")
        self.groups = tuple(dataset.target_indices[writer] for writer in sorted(dataset.target_indices))
        self.cap, self.seed, self.epoch = cap, seed, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return sum(min(self.cap, len(group)) for group in self.groups)

    def __iter__(self):
        rng = random.Random(f"{self.seed}:{self.epoch}")
        targets = [index for group in self.groups for index in rng.sample(group, min(self.cap, len(group)))]
        rng.shuffle(targets)
        return iter((index, self.epoch) for index in targets)


def collate_words(batch):
    from torch.utils.data import default_collate

    refs, targets, ids, lengths, masks, writers, sample_ids = zip(*batch)
    writer_indices = None if writers[0] is None else default_collate(writers)
    return (
        default_collate(refs), default_collate(targets), default_collate(ids),
        default_collate(lengths), default_collate(masks), writer_indices, tuple(sample_ids),
    )
