"""Writer Check: training-writer classifier, frozen loss, S4 smoke test and full training (M3-T2)."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data.loader import load_config, read_words
from data.preprocess import preprocess_word
from data.smoke_loader import atomic_json
from models.reader import reader_data
from models.style_encoder import StyleBody, check_word_images


HOLDOUT_RULE = "srs-7.4-forms-first"
BODY_KEYS = ("style_groupnorm_groups", "style_leaky_slope")


class WriterCheck(nn.Module):
    def __init__(self, cfg, num_writers):
        super().__init__()
        if num_writers < 2:
            raise ValueError("The Writer Check needs at least two training writers.")
        self.num_writers = num_writers
        self.body = StyleBody(cfg)
        self.classify = nn.Linear(self.body.out_dim, num_writers)

    def forward(self, image):
        check_word_images(image, "WriterCheck")
        return self.classify(self.body(image))

    def writer_loss(self, images, writer_idx):
        if writer_idx is None:
            raise ValueError("writer_loss needs training-writer labels. IAM validation and test have none.")
        if writer_idx.shape != (images.shape[0],) or writer_idx.dtype != torch.long:
            raise ValueError("Writer labels must be int64 [B] for the same batch as the images.")
        if not ((0 <= writer_idx) & (writer_idx < self.num_writers)).all():
            raise ValueError(f"Writer labels must be training-writer indices 0..{self.num_writers - 1}.")
        logits = self(images)
        return nn.functional.cross_entropy(logits, writer_idx.to(logits.device))


def load_writer_index(path):
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    if sorted(index.values()) != list(range(len(index))) or list(index) != sorted(index):
        raise ValueError(f"{path}: expected contiguous indices from 0 by sorted training-writer ID.")
    return index


_frozen_writer_check = None


def load_frozen_writer_check(checkpoint, device="cpu", *, writer_index=None, bind_loss=True):
    """Load in evaluation mode with frozen weights while gradients still reach the input images."""
    global _frozen_writer_check
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Writer Check checkpoint not found: {checkpoint}")
    index_path = Path(writer_index) if writer_index else checkpoint.with_name("training_writer_index.json")
    index = load_writer_index(index_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["writer_index"] != index:
        raise ValueError(f"{index_path} differs from the writer mapping saved in {checkpoint.name}.")
    model = WriterCheck(state["body_config"], len(index))
    model.load_state_dict(state["model"])
    model.to(device).eval().requires_grad_(False)
    if bind_loss:
        _frozen_writer_check = model
    return model


def writer_loss(images, writer_idx, *, writer_check=None):
    model = _frozen_writer_check if writer_check is None else writer_check
    if model is None:
        raise RuntimeError("Load a frozen Writer Check checkpoint before using writer_loss.")
    return model.writer_loss(images, writer_idx)


def check_frozen_gradient(model, images, writer_idx):
    probe = images[:4].detach().requires_grad_(True)
    loss = model.writer_loss(probe, writer_idx[:4])
    gradient, = torch.autograd.grad(loss, probe)
    norm = float(torch.linalg.vector_norm(gradient))
    finite = bool(torch.isfinite(loss) and torch.isfinite(gradient).all())
    frozen = not model.training and all(
        parameter.grad is None and not parameter.requires_grad for parameter in model.parameters()
    )
    return {"passed": finite and frozen and norm > 0, "finite": finite, "writer_check_frozen": frozen,
            "input_gradient_norm": norm if finite else None}


class WriterWord(NamedTuple):
    word_id: str
    path: Path
    writer: str
    form: str


def training_words(manifest, root, cfg, exclusions):
    """All readable training words, eligible targets and reference-only rows alike."""
    with Path(manifest).open(encoding="utf-8", newline="") as stream:
        forms = {row["word_id"]: row["form_id"] for row in csv.DictReader(stream)}
    return [
        WriterWord(word.word_id, word.path, word.writer, forms[word.word_id])
        for word in read_words(Path(manifest), "train", root, cfg["max_len"])
        if word.word_id not in exclusions
    ]


def writer_holdout(words, seed, fraction):
    """SRS 7.4: hold out one whole form per multi-form writer, else distinct word IDs of the single form."""
    if not 0 < fraction < 1:
        raise ValueError("The Writer Check holdout fraction must be between 0 and 1.")
    forms_by_writer = defaultdict(lambda: defaultdict(list))
    for word in words:
        forms_by_writer[word.writer][word.form].append(word.word_id)
    held = {}
    for writer in sorted(forms_by_writer):
        forms = forms_by_writer[writer]
        rng = random.Random(f"{seed}:{writer}")
        names = sorted(forms)
        rng.shuffle(names)
        total = sum(len(ids) for ids in forms.values())
        if len(names) > 1:
            chosen = min(names, key=lambda name: abs(len(forms[name]) - fraction * total))
            held[writer] = {"by": "form", "forms": [chosen], "word_ids": sorted(forms[chosen])}
        else:
            ids = sorted(forms[names[0]])
            count = min(len(ids) - 1, max(1, round(fraction * len(ids))))
            held[writer] = {"by": "word", "forms": [], "word_ids": sorted(rng.sample(ids, count)) if count > 0 else []}
    return held


def holdout_coverage(words, held, num_writers):
    held_ids = {word_id for entry in held.values() for word_id in entry["word_ids"]}
    measured = [writer for writer, entry in held.items() if entry["word_ids"]]
    return {
        "classes": num_writers,
        "chance_top1": 1 / num_writers,
        "measured_classes": len(measured),
        "class_coverage": len(measured) / num_writers,
        "writers_held_out_by_form": sum(entry["by"] == "form" for entry in held.values()),
        "writers_held_out_by_word": sum(entry["by"] == "word" and bool(entry["word_ids"]) for entry in held.values()),
        "fit_samples": len(words) - len(held_ids),
        "holdout_samples": len(held_ids),
    }


def prepare_data(root, manifest, cfg, t5_dir):
    manifest = Path(manifest)
    root, manifests, split_hash, audit, audit_hash = reader_data(
        root, manifest, manifest.with_name("manifest_val.csv"), cfg, t5_dir,
    )
    index = load_writer_index(manifest.with_name("training_writer_index.json"))
    words = training_words(manifests["train"], root, cfg, audit["exclusions"]["train"])
    if {word.writer for word in words} != set(index):
        raise ValueError("training_writer_index.json and the readable training words list different writers.")
    if cfg["writer_holdout_enabled"]:
        held = writer_holdout(words, cfg["writer_holdout_seed"], cfg["writer_holdout_fraction"])
    else:
        held = {}
    return root, split_hash, audit_hash, index, words, held


class WriterImages(Dataset):
    def __init__(self, items, cfg, seed, train):
        self.items, self.cfg, self.seed, self.train = items, cfg, seed, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        index, epoch = key if isinstance(key, tuple) else (key, 0)
        path, label = self.items[index]
        rng = random.Random(f"{self.seed}:{epoch}:{index}") if self.train else None
        image, _ = preprocess_word(path, self.cfg, rng=rng)
        return image, label


class CappedWriterSampler:
    def __init__(self, labels, cap, seed):
        if cap < 1:
            raise ValueError("The per-writer epoch cap must be positive.")
        groups = defaultdict(list)
        for index, label in enumerate(labels):
            groups[label].append(index)
        self.groups = [groups[label] for label in sorted(groups)]
        self.cap, self.seed, self.epoch = cap, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return sum(min(self.cap, len(group)) for group in self.groups)

    def __iter__(self):
        rng = random.Random(f"{self.seed}:{self.epoch}")
        chosen = [index for group in self.groups for index in rng.sample(group, min(self.cap, len(group)))]
        rng.shuffle(chosen)
        return iter((index, self.epoch) for index in chosen)


@torch.no_grad()
def top1(model, batches, device):
    model.eval()
    correct = total = 0
    for images, labels in batches:
        predictions = model(images.to(device)).argmax(dim=1).cpu()
        correct += int((predictions == labels).sum())
        total += len(labels)
    return correct, total


def save_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_holdout(out_dir, cfg, held, coverage):
    record = {
        "rule": HOLDOUT_RULE, "enabled": cfg["writer_holdout_enabled"],
        "seed": cfg["writer_holdout_seed"], "fraction": cfg["writer_holdout_fraction"],
        "coverage": coverage, "writers": held,
    }
    atomic_json(out_dir / "writer_holdout.json", record)
    return file_sha256(out_dir / "writer_holdout.json")


def run_s4(root, manifest, cfg, t5_dir, out_dir, *, device=None):
    """Overfit a few training writers on fit-subset words only."""
    seed = cfg["writer_s4_seed"]
    num_writers, per_writer = cfg["writer_s4_writers"], cfg["writer_s4_words_per_writer"]
    batch_size, max_epochs = cfg["writer_s4_batch_size"], cfg["writer_s4_max_epochs"]
    lr, target = cfg["writer_s4_lr"], cfg["writer_s4_acc_target"]
    if min(num_writers - 1, per_writer, batch_size, max_epochs) < 1 or not lr > 0 or not 0 < target <= 1:
        raise ValueError("Check the S4 writer count (at least 2), words, batch size, epochs, learning rate and target.")
    root, split_hash, audit_hash, index, words, held = prepare_data(root, manifest, cfg, t5_dir)
    held_ids = {word_id for entry in held.values() for word_id in entry["word_ids"]}
    fit_by_writer = defaultdict(list)
    for word in words:
        if word.word_id not in held_ids:
            fit_by_writer[word.writer].append(word)
    candidates = sorted(writer for writer, group in fit_by_writer.items() if len(group) >= per_writer)
    if len(candidates) < num_writers:
        raise ValueError(f"S4 needs {num_writers} writers with {per_writer} fit words, found {len(candidates)}.")
    rng = random.Random(seed)
    chosen = [word for writer in rng.sample(candidates, num_writers) for word in rng.sample(fit_by_writer[writer], per_writer)]
    images = torch.stack([preprocess_word(word.path, cfg)[0] for word in chosen])
    labels = torch.tensor([index[word.writer] for word in chosen], dtype=torch.long)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    model = WriterCheck(cfg, len(index)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    images, labels_on_device = images.to(device), labels.to(device)
    history, best, best_state, best_epoch = [], -1.0, None, 0
    started = perf_counter()
    print(f"S4 fits {len(chosen)} words from {num_writers} writers on {device}. Target accuracy {target:.0%}.", flush=True)
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in torch.randperm(len(chosen), generator=generator).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model.writer_loss(images[batch], labels_on_device[batch])
            if not torch.isfinite(loss):
                raise RuntimeError(f"S4 Writer Check loss became nonfinite in epoch {epoch}.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        correct, total = top1(model, zip(images.split(batch_size), labels.split(batch_size)), device)
        accuracy = correct / total
        history.append({"epoch": epoch, "loss": total_loss / len(chosen), "fit_accuracy": accuracy})
        if accuracy > best:
            best, best_epoch = accuracy, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or accuracy >= target:
            print(f"Epoch {epoch:03d} | loss {history[-1]['loss']:.4f} | fit accuracy {accuracy:.1%}", flush=True)
        if accuracy >= target:
            break

    checkpoint = out_dir / "s4_best.pt"
    save_checkpoint(checkpoint, {
        "model": best_state, "writer_index": index, "body_config": {key: cfg[key] for key in BODY_KEYS},
        "epoch": best_epoch, "fit_accuracy": best,
    })
    atomic_json(out_dir / "training_writer_index.json", index)
    frozen = load_frozen_writer_check(checkpoint, device, bind_loss=False)
    gradient = check_frozen_gradient(frozen, images, labels_on_device)
    correct, total = top1(frozen, zip(images.split(batch_size), labels.split(batch_size)), device)
    report = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "device": str(device), "seed": seed,
        "writers": num_writers, "words_per_writer": per_writer, "fit_words": total,
        "word_ids": [word.word_id for word in chosen], "epochs_run": len(history), "best_epoch": best_epoch,
        "fit_accuracy": correct / total, "accuracy_target": target, "s4_passed": correct / total >= target,
        "t03_gradient_passed": gradient["passed"], "t03": gradient,
        "checkpoint_sha256": file_sha256(checkpoint), "elapsed_seconds": perf_counter() - started,
        "history": history,
    }
    atomic_json(out_dir / "s4_report.json", report)
    return report


def train_writer_check(root, manifest, cfg, t5_dir, out_dir, *, epochs, workers=2, device=None):
    """Fit on training writers, select by within-training holdout top-1, resume from the latest epoch."""
    seed, batch_size, lr = cfg["writer_train_seed"], cfg["writer_train_batch_size"], cfg["writer_train_lr"]
    cap, target = cfg["writer_train_words_per_writer_epoch"], cfg["writer_holdout_top1_target"]
    if min(batch_size, epochs, cap) < 1 or workers < 0 or not lr > 0:
        raise ValueError("Check the Writer Check batch size, epochs, per-writer cap, workers and learning rate.")
    root, split_hash, audit_hash, index, words, held = prepare_data(root, manifest, cfg, t5_dir)
    held_ids = {word_id for entry in held.values() for word_id in entry["word_ids"]}
    fit = [(word.path, index[word.writer]) for word in words if word.word_id not in held_ids]
    holdout = [(word.path, index[word.writer]) for word in words if word.word_id in held_ids]
    coverage = holdout_coverage(words, held, len(index))

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout_hash = write_holdout(out_dir, cfg, held, coverage)
    atomic_json(out_dir / "training_writer_index.json", index)
    settings = {key: cfg[key] for key in (
        *BODY_KEYS, "writer_train_seed", "writer_train_batch_size", "writer_train_lr",
        "writer_train_words_per_writer_epoch", "writer_holdout_enabled", "writer_holdout_seed",
        "writer_holdout_fraction", "canvas_h", "canvas_w", "max_len",
    )}
    identity = {"split_hash": split_hash, "ink_audit_sha256": audit_hash, "holdout_sha256": holdout_hash,
                "settings": settings}

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(seed)
    train_set = WriterImages(fit, cfg, seed, train=True)
    sampler = CappedWriterSampler([label for _, label in fit], cap, seed)
    options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, sampler=sampler, **options)
    holdout_loader = DataLoader(WriterImages(holdout, cfg, seed, train=False), shuffle=False, **options)

    model = WriterCheck(cfg, len(index)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    start_epoch, step, best_epoch, best_top1, history, resumes = 0, 0, 0, -1.0, [], []
    saved = sorted(out_dir.glob("epoch-*.pt"))
    if saved:
        state = torch.load(saved[-1], map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError(f"{out_dir} holds a Writer Check run with other data or settings. Use a new folder.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = state["epoch"], state["step"]
        best_epoch, best_top1, history = state["best_epoch"], state["best_top1"], state["history"]
        resumes = state["resume_events"]
        if start_epoch < epochs:
            resumes = resumes + [{"from_epoch": start_epoch, "from_step": step}]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resumed Writer Check from epoch {start_epoch}, step {step}.", flush=True)
    else:
        print(f"Writer Check on {device}: {len(index)} writers, {len(sampler):,} fit words per epoch, "
              f"{len(holdout):,} holdout words.", flush=True)

    state = None
    for epoch in range(start_epoch + 1, epochs + 1):
        started = perf_counter()
        sampler.set_epoch(epoch)
        model.train()
        loss_sum, samples = 0.0, 0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.writer_loss(images.to(device, non_blocking=True), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Writer Check loss became nonfinite at epoch {epoch}, step {step}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            loss_sum += float(loss.detach()) * len(images)
            samples += len(images)
        correct, total = top1(model, holdout_loader, device) if holdout else (0, 0)
        score = correct / total if total else None
        improved = score is None or score > best_top1
        if improved:
            best_epoch, best_top1 = epoch, -1.0 if score is None else score
        history.append({"epoch": epoch, "step": step, "train_loss": loss_sum / samples, "holdout_top1": score,
                        "holdout_correct": correct, "holdout_samples": total, "seconds": perf_counter() - started})
        state = {
            "identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "writer_index": index, "body_config": {key: cfg[key] for key in BODY_KEYS},
            "epoch": epoch, "step": step, "best_epoch": best_epoch, "best_top1": best_top1,
            "history": history, "resume_events": resumes,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        save_checkpoint(out_dir / f"epoch-{epoch:05d}.pt", state)
        if improved:
            save_checkpoint(out_dir / "best.pt", state)
        for older in sorted(out_dir.glob("epoch-*.pt"))[:-3]:
            older.unlink()
        shown = "n/a" if score is None else f"{score:.2%}"
        print(f"Epoch {epoch:03d} | step {step} | loss {loss_sum / samples:.4f} | holdout top-1 {shown}", flush=True)

    best_path = out_dir / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"No best Writer Check checkpoint in {out_dir}. Run at least one epoch.")
    frozen = load_frozen_writer_check(best_path, device, bind_loss=False)
    probe_images, probe_labels = next(iter(DataLoader(WriterImages(fit, cfg, seed, train=False), batch_size=4)))
    gradient = check_frozen_gradient(frozen, probe_images.to(device), probe_labels.to(device))
    best_result = history[best_epoch - 1]
    report = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "device": str(device), "seed": seed,
        "holdout_rule": HOLDOUT_RULE, "holdout_sha256": holdout_hash, **coverage,
        "holdout_note": None if holdout else "Holdout disabled: Writer Check top-1 is not defined for this run.",
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_holdout_top1": best_result["holdout_top1"], "holdout_correct": best_result["holdout_correct"],
        "top1_target": target,
        "top1_passed": None if best_result["holdout_top1"] is None else best_result["holdout_top1"] >= target,
        "train_samples_per_epoch": len(sampler), "t03_gradient_passed": gradient["passed"], "t03": gradient,
        "resume_events": resumes, "best_checkpoint": str(best_path), "checkpoint_sha256": file_sha256(best_path),
        "training_seconds": sum(item["seconds"] for item in history), "history": history,
    }
    atomic_json(out_dir / "writer_check_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("s4", "full"), default="s4")
    parser.add_argument("--root")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="T4 manifest_train.csv")
    parser.add_argument("--t5-dir", required=True, help="Directory with the passing S1 report and ink audit")
    parser.add_argument("--out-dir", required=True, help="Drive folder for checkpoints and reports")
    parser.add_argument("--epochs", type=int, help="Total full training epochs, including completed epochs")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.stage == "s4":
        report = run_s4(args.root, args.manifest, cfg, args.t5_dir, args.out_dir)
        keys = ("device", "writers", "fit_words", "epochs_run", "fit_accuracy", "s4_passed",
                "t03_gradient_passed", "checkpoint_sha256")
        name = "s4_report.json"
    else:
        epochs = cfg["writer_train_epochs"] if args.epochs is None else args.epochs
        report = train_writer_check(args.root, args.manifest, cfg, args.t5_dir, args.out_dir,
                                    epochs=epochs, workers=args.workers)
        keys = ("device", "classes", "chance_top1", "measured_classes", "class_coverage", "fit_samples",
                "holdout_samples", "best_epoch", "best_holdout_top1", "top1_passed", "t03_gradient_passed",
                "checkpoint_sha256")
        name = "writer_check_report.json"
    print(json.dumps({key: report[key] for key in keys}, indent=2))
    print(f"Report: {Path(args.out_dir) / name}")


if __name__ == "__main__":
    main()
