"""Prepare a source-blind transcription bundle and its private key."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import random
import re
from tempfile import TemporaryDirectory

from PIL import Image

from data.loader import iam_root, load_config, read_words, verify_test_manifest
from data.preprocess import preprocess_word, to_grayscale
from data.smoke_loader import inspect_word


SOURCES = ("generated", "real", "font")
CATALOG_COLUMNS = ("source", "sample_id", "image_path", "text", "writer_id", "reference_word_ids", "target_word_id")
KEY_COLUMNS = ("item_id", "source", "text", "writer_id", "seen_in_train", "sample_id")
RESPONSE_COLUMNS = ("item_id", "reader_id", "response")
SELECTION_RULE = "sorted-word-id-seeded-by-source-v1"
P5_PER_SOURCE = 200
EV02_CER_TARGET = 0.30


@dataclass(frozen=True)
class Stimulus:
    source: str
    sample_id: str
    path: Path
    text: str
    writer: str = ""
    references: tuple[str, ...] = ()
    target_id: str = ""


def write_table(path, columns, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_table(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"{path}: expected columns {columns}.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: invalid number of fields.")
            yield row


def read_catalog(path, max_len):
    stimuli, seen, images = [], set(), set()
    for row in read_table(path, CATALOG_COLUMNS):
        relative = PurePosixPath(row["image_path"])
        source, sample_id = row["source"], row["sample_id"]
        key, image_key = (source, sample_id), (source, relative)
        if (
            source not in SOURCES or not sample_id or key in seen or image_key in images
            or not re.fullmatch(rf"[a-z]{{1,{max_len}}}", row["text"])
            or relative.is_absolute() or not relative.parts or ".." in relative.parts
            or ":" in relative.parts[0] or "\\" in row["image_path"]
        ):
            raise ValueError(f"Invalid or duplicate stimulus: {source}/{sample_id}")
        seen.add(key)
        images.add(image_key)
        stimuli.append(Stimulus(source, sample_id, path.parent / relative, row["text"], row["writer_id"],
                                tuple(row["reference_word_ids"].split()), row["target_word_id"]))
    return stimuli


def read_p5_protocol(protocol_path, intended_path, cfg):
    protocol_bytes = Path(protocol_path).read_bytes()
    plan = json.loads(protocol_bytes)
    if (
        not plan.get("authorized_by") or not plan.get("checkpoint_id") or not plan.get("split_hash")
        or cfg.get("split_hash") not in (None, plan["split_hash"])
        or plan.get("per_source") != P5_PER_SOURCE or plan.get("iam_selection") != SELECTION_RULE
        or plan.get("ev02_generated_cer_target") != EV02_CER_TARGET
        or type(plan.get("seed")) is not int or type(plan.get("bootstrap_seed")) is not int
        or type(plan.get("bootstrap_resamples")) is not int or plan["bootstrap_resamples"] < 1
    ):
        raise ValueError("P5 needs the authorized protocol with its checkpoint, split, fixed selection and bootstrap settings.")
    intended_bytes = Path(intended_path).read_bytes()
    texts = intended_bytes.decode("utf-8").splitlines()
    if (
        sha256(intended_bytes).hexdigest() != plan.get("intended_texts_sha256")
        or len(texts) != P5_PER_SOURCE or not all(re.fullmatch(rf"[a-z]{{1,{cfg['max_len']}}}", text) for text in texts)
    ):
        raise ValueError("Use the protocol's frozen list of 200 eligible intended words.")
    return plan, sha256(protocol_bytes).hexdigest(), texts


def read_p5_words(root, cfg, protocol, lock_path, train_manifest):
    root = iam_root(root)
    lock_path, train_manifest = Path(lock_path).resolve(), Path(train_manifest).resolve()
    split_dir = lock_path.parent
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    report = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    digests = report["split_csv_sha256"]
    combined = "".join(f"{name}:{digests[name]}\n" for name in ("train", "val", "test"))
    if (
        train_manifest != split_dir / "manifest_train.csv" or report["test_lock"] != lock
        or lock["sha256"] != digests["test"] or report["split_hash"] != protocol["split_hash"]
        or sha256(combined.encode("utf-8")).hexdigest() != protocol["split_hash"]
        or sha256(train_manifest.read_bytes()).hexdigest() != digests["train"]
    ):
        raise ValueError("The T4 report, training manifest, lock and P5 protocol disagree.")
    training = read_words(train_manifest, "train", root, cfg["max_len"])
    test_manifest = split_dir / "locked_test" / "manifest_test.csv"
    digest = verify_test_manifest(test_manifest, lock_path, protocol["split_hash"])
    held_out = read_words(test_manifest, "test", root, cfg["max_len"])
    if {word.writer for word in training} & {word.writer for word in held_out}:
        raise ValueError("The P5 test writers overlap the training split.")
    usable = [word for word in held_out if inspect_word(word)[1] is None]
    return training, usable, digest, len(held_out) - len(usable)


def generation_plan(test_words, texts, seed, num_refs):
    by_writer = defaultdict(list)
    for word in sorted(test_words, key=lambda word: word.word_id):
        by_writer[word.writer].append(word)
    candidates = sorted(
        (word for word in test_words if word.eligible and len(by_writer[word.writer]) > num_refs),
        key=lambda word: word.word_id,
    )
    if len(candidates) < len(texts):
        raise ValueError("The locked test split has too few eligible target and reference groups.")
    rng = random.Random(f"{seed}:generation-plan")
    result = {}
    for index, (text, target) in enumerate(zip(texts, rng.sample(candidates, len(texts))), start=1):
        references = rng.sample([word.word_id for word in by_writer[target.writer] if word != target], num_refs)
        result[f"generated_{index:04d}"] = (text, target.writer, tuple(references), target.word_id)
    return result


def plan_generation(root, cfg, protocol, intended_texts, lock, train_manifest, output):
    plan, _, texts = read_p5_protocol(protocol, intended_texts, cfg)
    _, test_words, _, _ = read_p5_words(root, cfg, plan, lock, train_manifest)
    selected = generation_plan(test_words, texts, plan["seed"], cfg["num_refs"])
    by_id = {word.word_id: word for word in test_words}
    root = iam_root(root)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new generation plan destination: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = (
        (sample, text, writer, " ".join(refs), target,
         json.dumps([by_id[ref].path.relative_to(root).as_posix() for ref in refs]), plan["checkpoint_id"])
        for sample, (text, writer, refs, target) in selected.items()
    )
    write_table(output, ("sample_id", "text", "writer_id", "reference_word_ids", "target_word_id",
                         "reference_paths_json", "checkpoint_id"), rows)
    return len(selected)


def locked_stimuli(stimuli, cfg, root, protocol, intended_texts, lock, train_manifest, seed, per_source):
    plan, protocol_hash, texts = read_p5_protocol(protocol, intended_texts, cfg)
    if plan["seed"] != seed or plan["per_source"] != per_source:
        raise ValueError("Selection seed or item count differs from the P5 protocol.")
    if any(item.source == "real" for item in stimuli):
        raise ValueError("P5 selects real stimuli from the locked manifest using the protocol.")
    training, test_words, test_hash, excluded = read_p5_words(root, cfg, plan, lock, train_manifest)
    generated = {
        item.sample_id: (item.text, item.writer, item.references, item.target_id)
        for item in stimuli if item.source == "generated"
    }
    if generated != generation_plan(test_words, texts, seed, cfg["num_refs"]):
        raise ValueError("Generated stimuli must match the P5 plan's frozen text and held-out references.")
    real = [Stimulus("real", word.word_id, word.path, word.text, word.writer)
            for word in test_words if word.eligible]
    evidence = {
        "split_hash": plan["split_hash"], "test_manifest_sha256": test_hash,
        "test_unusable_images": excluded, "checkpoint_id": plan["checkpoint_id"],
        "authorized_by": plan["authorized_by"], "protocol_sha256": protocol_hash,
        "intended_texts_sha256": plan["intended_texts_sha256"], "iam_selection": SELECTION_RULE,
        "ev02_generated_cer_target": EV02_CER_TARGET,
        "bootstrap_seed": plan["bootstrap_seed"], "bootstrap_resamples": plan["bootstrap_resamples"],
    }
    return [*stimuli, *real], {word.text for word in training if word.eligible}, evidence


def prepare_transcriptions(catalog, out_dir, cfg, *, seed, per_source, root=None,
                           protocol=None, intended_texts=None, lock=None, train_manifest=None):
    catalog, out_dir = Path(catalog), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Choose a new study output directory: {out_dir}")
    stimuli = read_catalog(catalog, cfg["max_len"])
    evidence = {"catalog_sha256": sha256(catalog.read_bytes()).hexdigest()}
    vocabulary = set()
    if protocol is not None:
        if not all((intended_texts, lock, train_manifest)):
            raise ValueError("P5 preparation requires the frozen words, T4 lock and matching training CSV.")
        stimuli, vocabulary, locked_evidence = locked_stimuli(
            stimuli, cfg, root, protocol, intended_texts, lock, train_manifest, seed, per_source,
        )
        evidence.update(locked_evidence)
    elif any((intended_texts, lock, train_manifest)):
        raise ValueError("Use the authorized P5 protocol when supplying locked evaluation inputs.")
    if per_source < 1:
        raise ValueError("Select at least one item per source.")
    selected = []
    for source in SOURCES:
        available = sorted((item for item in stimuli if item.source == source), key=lambda item: item.sample_id)
        if len(available) < per_source:
            raise ValueError(f"{source}: expected {per_source} candidates, found {len(available)}.")
        selected.extend(random.Random(f"{seed}:{source}").sample(available, per_source))
    random.Random(f"{seed}:presentation").shuffle(selected)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".transcription-", dir=out_dir.parent) as temporary:
        staged = Path(temporary) / "study"
        public, private = staged / "reader_bundle", staged / "private"
        images = public / "images"
        images.mkdir(parents=True)
        private.mkdir()
        key, items = [], []
        for index, item in enumerate(selected, start=1):
            item_id = f"item_{index:04d}"
            if protocol is not None and item.source == "real":
                tensor, _ = preprocess_word(item.path, cfg)
                image = to_grayscale(tensor)
            else:
                with Image.open(item.path) as original:
                    image = Image.new("L", original.size, 255)
                    image.paste(original.convert("L"))
            if image.size != (cfg["canvas_w"], cfg["canvas_h"]):
                raise ValueError(f"{item.sample_id}: expected a common 128 × 32 word canvas.")
            path = images / f"{item_id}.png"
            image.save(path)
            seen = str(item.text in vocabulary).lower() if protocol is not None else ""
            key.append((item_id, item.source, item.text, item.writer, seen, item.sample_id))
            items.append({"item_id": item_id, "source": item.source, "sample_id": item.sample_id,
                          "image_sha256": sha256(path.read_bytes()).hexdigest()})
        key_path = private / "answer_key.csv"
        write_table(key_path, KEY_COLUMNS, key)
        write_table(public / "responses_template.csv", RESPONSE_COLUMNS, [])
        template = Path(__file__).with_name("transcription_viewer.html").read_text(encoding="utf-8")
        ids = json.dumps([item["item_id"] for item in items])
        (public / "index.html").write_text(template.replace("__ITEM_IDS__", ids), encoding="utf-8")
        evidence.update({
            "mode": "p5" if protocol is not None else "development", "seed": seed, "per_source": per_source,
            "item_count": len(key), "answer_key_sha256": sha256(key_path.read_bytes()).hexdigest(), "items": items,
        })
        (private / "study.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        staged.rename(out_dir)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--catalog")
    parser.add_argument("--out-dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--per-source", type=int, default=P5_PER_SOURCE)
    parser.add_argument("--root")
    parser.add_argument("--protocol")
    parser.add_argument("--intended-texts")
    parser.add_argument("--lock")
    parser.add_argument("--train-manifest")
    parser.add_argument("--plan-generated", help="Write private P5 Generator inputs to this CSV")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.plan_generated:
        if not all((args.protocol, args.intended_texts, args.lock, args.train_manifest)):
            parser.error("--plan-generated requires --protocol, --intended-texts, --lock and --train-manifest")
        count = plan_generation(args.root, cfg, args.protocol, args.intended_texts, args.lock,
                                args.train_manifest, args.plan_generated)
        print(f"Saved {count} private Generator inputs to {args.plan_generated}")
        return
    if args.catalog is None or args.out_dir is None or args.seed is None:
        parser.error("Preparation requires --catalog, --out-dir and --seed.")
    report = prepare_transcriptions(
        args.catalog, args.out_dir, cfg, seed=args.seed, per_source=args.per_source, root=args.root,
        protocol=args.protocol, intended_texts=args.intended_texts, lock=args.lock, train_manifest=args.train_manifest,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "items"}, indent=2))


if __name__ == "__main__":
    main()
