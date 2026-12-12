"""S1 loader verification, previews, and throughput on train and validation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .loader import IAMWordDataset, WriterEpochSampler, collate_words, iam_root, load_config, read_words
from .preprocess import BlankWord, ink_bounds, read_grayscale, to_grayscale
from .split_manifest import SplitSettings


def development_split(train_manifest, val_manifest, cfg):
    """Bind S1 to T4 using the unlocked CSVs and report metadata."""
    manifests = {"train": Path(train_manifest).resolve(), "val": Path(val_manifest).resolve()}
    split_dir = manifests["train"].parent
    for name, manifest in manifests.items():
        if manifest != split_dir / f"manifest_{name}.csv" or "locked_test" in manifest.parts:
            raise ValueError("Use the train and validation manifests from one T4 output folder.")
    report = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    lock = json.loads((split_dir / "test_manifest_lock.json").read_text(encoding="utf-8"))
    digests = report["split_csv_sha256"]
    hash_record = "".join(f"{name}:{digests[name]}\n" for name in ("train", "val", "test"))
    split_hash = sha256(hash_record.encode("utf-8")).hexdigest()
    if (
        lock != report["test_lock"] or lock["split_hash"] != split_hash
        or lock["sha256"] != digests["test"] or report["split_hash"] != split_hash
        or cfg.get("split_hash") not in (None, split_hash)
        or report["settings"] != SplitSettings.from_config(cfg).report_values()
        or not report["t01_at_creation"]["passed"] or not report["t01_at_creation"]["writer_disjoint"]
    ):
        raise ValueError("Config or T4 evidence does not match the recorded split.")
    for name, manifest in manifests.items():
        if sha256(manifest.read_bytes()).hexdigest() != digests[name]:
            raise ValueError(f"The {name} CSV differs from its T4 digest.")
    return manifests, split_hash


def atomic_json(path: Path, value):
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(value, stream, indent=2)
            stream.write("\n")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def inspect_word(word):
    try:
        ink_bounds(read_grayscale(word.path))
    except BlankWord:
        return word.word_id, "blank"
    except (OSError, Image.DecompressionBombError):
        return word.word_id, "unreadable"
    return word.word_id, None


def audit_images(manifests, root, cfg, split_hash, out_dir, workers):
    index_path = out_dir / "ink_audit.json"
    if index_path.is_file():
        audit = json.loads(index_path.read_text(encoding="utf-8"))
        if audit["split_hash"] == split_hash and audit["root"] == str(root):
            print("Reusing the train and validation ink audit.", flush=True)
            return audit
    exclusions, counts = {}, {}
    for split, path in manifests.items():
        words = read_words(path, split, root, cfg["max_len"])
        print(f"{split}: checking {len(words):,} images for blank or unreadable crops...", flush=True)
        invalid = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            # Keep only this chunk of decode jobs in flight.
            for start in range(0, len(words), 512):
                checks = pool.map(inspect_word, words[start:start + 512])
                invalid.update((word_id, reason) for word_id, reason in checks if reason is not None)
        print(f"{split}: scanned {len(words):,}; excluded {len(invalid):,}.", flush=True)
        exclusions[split] = invalid
        counts[split] = {"scanned": len(words), "excluded_by_reason": dict(Counter(invalid.values()))}
    audit = {"split_hash": split_hash, "root": str(root), "counts": counts, "exclusions": exclusions}
    atomic_json(index_path, audit)
    return audit


def save_grid(dataset, indices, path):
    columns = 4
    width, height = dataset.cfg["canvas_w"], dataset.cfg["canvas_h"]
    tile_w, tile_h = width * 2 + 12, height * 2 + 20
    rows = (len(indices) + columns - 1) // columns
    canvas = Image.new("L", (tile_w * columns, tile_h * rows), 255)
    draw = ImageDraw.Draw(canvas)
    for tile, index in enumerate(indices):
        tensor, _, _ = dataset.target_item(index)
        x, y = (tile % columns) * tile_w, (tile // columns) * tile_h
        draw.text((x + 4, y + 2), dataset.targets[index].text, fill=0)
        image = to_grayscale(tensor).resize((width * 2, height * 2), Image.Resampling.NEAREST)
        canvas.paste(image, (x + 4, y + 16))
    canvas.save(path)


def verify_batch(batch, dataset, *, evaluation):
    refs, targets, ids, lengths, mask, indices, sample_ids = batch
    size = len(sample_ids)
    image_shape = (1, dataset.cfg["canvas_h"], dataset.cfg["canvas_w"])
    text_shape = (size, dataset.cfg["max_len"])
    if (
        refs.shape != (size, dataset.num_refs, *image_shape)
        or targets.shape != (size, *image_shape)
        or any(t.dtype != torch.float32 or not torch.isfinite(t).all() or t.min() < -1 or t.max() > 1
               for t in (refs, targets))
        or ids.shape != text_shape or mask.shape != text_shape
        or ids.dtype != torch.long or lengths.dtype != torch.long or mask.dtype != torch.bool
        or not torch.equal(lengths, mask.sum(1)) or not torch.equal(mask, ids.ne(0))
    ):
        raise ValueError("S1 failed: dataset batch contract mismatch.")
    if evaluation:
        if indices is not None:
            raise ValueError("S1 failed: validation items must have no training writer index.")
    elif indices is None or indices.dtype != torch.long or indices.shape != (size,):
        raise ValueError("S1 failed: expected a training writer index for every sample.")
    by_id = {word.word_id: word.writer for group in dataset.references.values() for word in group}
    for target, references in sample_ids:
        if (
            target in references or len(references) != dataset.num_refs or len(set(references)) != len(references)
            or any(by_id[target] != by_id[ref] for ref in references)
        ):
            raise ValueError("T01 failed: invalid within-writer reference selection.")


def smoke_loader(root, train_manifest, val_manifest, cfg, out_dir, *, workers=2, batches=8):
    root, out_dir = iam_root(root), Path(out_dir)
    if workers < 0 or batches < 1:
        raise ValueError("Use nonnegative workers and at least one throughput batch.")
    manifests, split_hash = development_split(train_manifest, val_manifest, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = audit_images(manifests, root, cfg, split_hash, out_dir, workers)
    seed = cfg["seed"]
    train = IAMWordDataset(
        manifests["train"], "train", cfg, train=True, seed=seed, root=root,
        invalid_ids=audit["exclusions"]["train"],
    )
    val = IAMWordDataset(
        manifests["val"], "val", cfg, seed=seed, root=root, invalid_ids=audit["exclusions"]["val"],
    )
    if train.writers & val.writers:
        raise ValueError("T01 failed: writer overlap between train and validation.")
    rng = random.Random(seed)
    val_indices = rng.sample(range(len(val)), min(32, len(val)))
    long_words = [index for index, word in enumerate(val.targets) if 8 <= len(word.text) <= 10]
    long_indices = rng.sample(long_words, min(20, len(long_words)))
    preview_batch = collate_words([val[index] for index in val_indices])
    verify_batch(preview_batch, val, evaluation=True)
    save_grid(val, val_indices, out_dir / "s1_preview.png")
    if long_indices:
        save_grid(val, long_indices, out_dir / "long_words_preview.png")

    sampler = WriterEpochSampler(train, cfg["targets_per_writer_epoch"], seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        train, batch_size=cfg["batch_size"], sampler=sampler, collate_fn=collate_words,
        num_workers=workers, pin_memory=device.type == "cuda",
    )
    print(f"Checking train batch and measuring throughput on {device}...", flush=True)
    iterator = iter(loader)
    verify_batch(next(iterator), train, evaluation=False)
    start, samples = perf_counter(), 0
    for batch in islice(iterator, batches):
        batch[0].to(device, non_blocking=True)
        batch[1].to(device, non_blocking=True)
        samples += len(batch[1])
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    report = {
        "split_hash": split_hash, "s1_contract_passed": True, "item_t01_passed": True,
        "preview_count": len(val_indices), "long_words_to_review": len(long_indices),
        "ink_audit": audit["counts"], "train_epoch_samples": len(sampler),
        "device": str(device), "workers": workers, "timed_samples": samples, "timed_seconds": seconds,
        "samples_per_second": samples / seconds if samples else None,
        "targets_by_split": {
            name: {
                "targets": len(data), "writers": len(data.target_indices),
                "word_lengths": dict(sorted(Counter(len(word.text) for word in data.targets).items())),
                "letters": dict(sorted(Counter(letter for word in data.targets for letter in word.text).items())),
            }
            for name, data in (("train", train), ("val", val))
        },
    }
    atomic_json(out_dir / "loader_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="T4 manifest_train.csv")
    parser.add_argument("--val-manifest", help="Defaults to manifest_val.csv next to --manifest")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()
    val_manifest = args.val_manifest or Path(args.manifest).with_name("manifest_val.csv")
    report = smoke_loader(args.root, args.manifest, val_manifest, load_config(args.config),
                          args.out_dir, workers=args.workers, batches=args.batches)
    print(json.dumps({key: value for key, value in report.items() if key != "targets_by_split"}, indent=2))


if __name__ == "__main__":
    main()
