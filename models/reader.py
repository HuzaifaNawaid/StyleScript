"""CNN+CTC Reader Check, S2 smoke test and full Reader training."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from pickle import UnpicklingError
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data.loader import IAMWordDataset, WriterEpochSampler, iam_root, load_config
from data.smoke_loader import atomic_json, development_split
from evaluation.metrics import corpus_character_counts


S2_SAMPLE_COUNT = 200


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 128, (2, 3), padding=(0, 1)), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(), nn.Conv1d(128, 27, 1),
        )

    def forward(self, image):
        if image.ndim != 4 or image.shape[1:] != (1, 32, 128) or image.dtype != torch.float32:
            raise ValueError("Reader expects float32 word images [B,1,32,128].")
        logits = self.classifier(self.encoder(image).squeeze(2))
        # Favor CTC blank in columns with no nearby ink, including white right padding.
        ink = nn.functional.max_pool2d(1 - image, (32, 4)).squeeze(2)
        nearby_ink = nn.functional.max_pool1d(ink, 5, stride=1, padding=2)
        blank_bias = 4 * (1 - nearby_ink / 0.35).clamp(0, 1)
        logits = torch.cat((logits[:, :1] + blank_bias, logits[:, 1:]), dim=1)
        input_lengths = torch.full((image.shape[0],), 32, dtype=torch.long)
        return logits.log_softmax(dim=1).permute(2, 0, 1).contiguous(), input_lengths

    def reader_loss(self, images, ids, lengths):
        log_probs, input_lengths = self(images)
        lengths = lengths.detach().cpu()
        if ids.shape != (images.shape[0], 10) or ids.dtype != torch.long:
            raise ValueError("Reader text IDs must be int64 [B,10].")
        if (
            lengths.shape != input_lengths.shape or lengths.dtype != torch.long
            or not ((1 <= lengths) & (lengths <= 10)).all()
        ):
            raise ValueError("Reader text lengths must be int64 [B] in 1 through 10.")
        positions = torch.arange(ids.shape[1], device=ids.device)
        targets = ids[positions < lengths.to(ids.device)[:, None]].to(images.device)
        if not ((1 <= targets) & (targets <= 26)).all():
            raise ValueError("CTC targets require a-z IDs in the declared word length.")
        return nn.functional.ctc_loss(
            log_probs, targets, input_lengths, lengths, blank=0, zero_infinity=True,
        )


_frozen_reader = None


def load_frozen_reader(checkpoint, device="cpu", *, bind_loss=True):
    """Load a checkpoint in evaluation mode while allowing gradients to its inputs."""
    global _frozen_reader
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Reader()
    model.load_state_dict(state["model"])
    model.to(device).eval().requires_grad_(False)
    if bind_loss:
        _frozen_reader = model
    return model


def reader_loss(images, ids, lengths, *, reader=None):
    model = _frozen_reader if reader is None else reader
    if model is None:
        raise RuntimeError("Load a frozen Reader checkpoint before using reader_loss.")
    return model.reader_loss(images, ids, lengths)


def decode_ctc(log_probs):
    """Collapse adjacent repeats before discarding CTC blanks."""
    sequences = log_probs.argmax(2).transpose(0, 1).tolist()
    return [
        "".join(chr(96 + token) for index, token in enumerate(sequence)
                if token and (index == 0 or token != sequence[index - 1]))
        for sequence in sequences
    ]


def reader_data(root, train_manifest, val_manifest, cfg, t5_dir):
    root = iam_root(root)
    manifests, split_hash = development_split(train_manifest, val_manifest, cfg)
    t5_dir = Path(t5_dir)
    s1 = json.loads((t5_dir / "loader_report.json").read_text(encoding="utf-8"))
    audit_bytes = (t5_dir / "ink_audit.json").read_bytes()
    audit = json.loads(audit_bytes)
    if (
        s1["split_hash"] != split_hash or not s1["s1_contract_passed"] or not s1["item_t01_passed"]
        or audit["split_hash"] != split_hash or audit["root"] != str(root)
        or audit["counts"] != s1["ink_audit"]
    ):
        raise ValueError("Use a passing T5 report and ink audit for this IAM root and split.")
    return root, manifests, split_hash, audit, sha256(audit_bytes).hexdigest()


def select_s2_targets(root, manifest, cfg, t5_dir):
    manifest = Path(manifest)
    root, manifests, split_hash, audit, audit_hash = reader_data(
        root, manifest, manifest.with_name("manifest_val.csv"), cfg, t5_dir,
    )
    seed = cfg["reader_s2_seed"]
    dataset = IAMWordDataset(
        manifests["train"], "train", cfg, root=root, seed=seed, invalid_ids=audit["exclusions"]["train"],
    )
    if len(dataset) < S2_SAMPLE_COUNT:
        raise ValueError(f"S2 requires {S2_SAMPLE_COUNT} eligible training images, found {len(dataset)}.")
    indices = random.Random(seed).sample(range(len(dataset)), S2_SAMPLE_COUNT)
    words = [dataset.targets[index] for index in indices]
    images, ids, lengths = zip(*(dataset.target_item(index) for index in indices))
    inputs = torch.stack(images), torch.stack(ids), torch.tensor(lengths, dtype=torch.long)
    return words, inputs, split_hash, audit_hash


@torch.no_grad()
def evaluate_fit(model, images, references, batch_size):
    model.eval()
    predictions = [
        prediction for batch in images.split(batch_size) for prediction in decode_ctc(model(batch)[0])
    ]
    edits, characters = corpus_character_counts(zip(references, predictions))
    return edits, characters, predictions


def check_frozen_gradient(model, images, ids, lengths):
    probe = images[:4].detach().requires_grad_(True)
    loss = model.reader_loss(probe, ids[:4], lengths[:4])
    gradient, = torch.autograd.grad(loss, probe)
    norm = float(torch.linalg.vector_norm(gradient))
    finite = bool(torch.isfinite(loss) and torch.isfinite(gradient).all())
    frozen = not model.training and all(
        parameter.grad is None and not parameter.requires_grad for parameter in model.parameters()
    )
    return {"passed": finite and frozen and norm > 0, "finite": finite, "reader_frozen": frozen,
            "input_gradient_norm": norm if finite else None}


def save_reader_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_s2(root, manifest, cfg, t5_dir, out_dir, *, device=None):
    """Fit and score only the seeded S2 training subset."""
    seed, batch_size = cfg["reader_s2_seed"], cfg["reader_s2_batch_size"]
    max_epochs, target = cfg["reader_s2_max_epochs"], cfg["reader_s2_cer_target"]
    lr = cfg["reader_s2_lr"]
    if min(batch_size, max_epochs) < 1 or not 0 <= target < 1 or not lr > 0:
        raise ValueError("Use positive S2 batch size, epoch limit and learning rate, and a CER target in [0,1).")
    words, (images, ids, lengths), split_hash, audit_hash = select_s2_targets(root, manifest, cfg, t5_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path, checkpoint_path = out_dir / "s2_report.json", out_dir / "s2_best.pt"
    identity = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "seed": seed,
        "batch_size": batch_size, "max_epochs": max_epochs, "cer_target": target, "learning_rate": lr,
        "canvas": [cfg["canvas_h"], cfg["canvas_w"]], "ink_margin": cfg.get("ink_margin", 2),
        "word_ids": [word.word_id for word in words],
    }
    if report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            previous["settings"] == identity and checkpoint_path.is_file()
            and sha256(checkpoint_path.read_bytes()).hexdigest() == previous["checkpoint_sha256"]
        ):
            print("Reusing saved S2 evidence for this training subset and settings.", flush=True)
            return previous
        raise ValueError("This S2 folder contains evidence from another run. Use a new output folder.")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = Reader().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    images, ids = images.to(device), ids.to(device)
    references = [word.text for word in words]
    best, best_state, best_epoch = float("inf"), None, 0
    history = []
    started = perf_counter()
    print(f"S2 fits {len(words)} seeded training words on {device}. CER target is at most {target:.1%}.", flush=True)
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(words), generator=generator).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model.reader_loss(images[indices], ids[indices], lengths[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f"S2 Reader loss became nonfinite in epoch {epoch}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        edits, characters, _ = evaluate_fit(model, images, references, batch_size)
        score = edits / characters
        entry = {"epoch": epoch, "loss": total_loss / len(words), "fit_cer": score}
        history.append(entry)
        if score < best:
            best, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or score <= target or epoch == max_epochs:
            print(f"Epoch {epoch:03d} | CTC loss {entry['loss']:.4f} | fit CER {score:.2%}", flush=True)
        if score <= target:
            break

    save_reader_checkpoint(checkpoint_path, {
        "model": best_state, "settings": identity, "epoch": best_epoch, "fit_cer": best,
    })
    frozen = load_frozen_reader(checkpoint_path, device, bind_loss=False)
    gradient = check_frozen_gradient(frozen, images, ids, lengths)
    edits, characters, predictions = evaluate_fit(frozen, images, references, batch_size)
    report = {
        "settings": identity, "device": str(device), "fit_words": len(words),
        "epochs_run": len(history), "best_epoch": best_epoch, "fit_cer": edits / characters,
        "character_edits": edits, "reference_characters": characters, "s2_cer_passed": edits / characters <= target,
        "t03_gradient_passed": gradient["passed"], "t03": gradient,
        "checkpoint_sha256": sha256(checkpoint_path.read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - started,
        "examples": [
            {"word_id": word.word_id, "reference": word.text, "prediction": prediction}
            for word, prediction in list(zip(words, predictions))[:12]
        ],
        "failure_examples": [
            {"word_id": word.word_id, "reference": word.text, "prediction": prediction}
            for word, prediction in zip(words, predictions) if word.text != prediction
        ][:12],
        "history": history,
    }
    atomic_json(report_path, report)
    return report


class ReaderTargets(Dataset):
    """Read the target image and its text without decoding ten reference crops."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        return self.dataset.target_item(key)


def verified_s2(s2_dir, cfg, split_hash, audit_hash):
    s2_dir = Path(s2_dir)
    report = json.loads((s2_dir / "s2_report.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (
        settings["split_hash"] != split_hash or settings["ink_audit_sha256"] != audit_hash
        or report["fit_words"] != S2_SAMPLE_COUNT or len(set(settings["word_ids"])) != S2_SAMPLE_COUNT
        or not report["s2_cer_passed"] or not report["t03_gradient_passed"]
        or report["fit_cer"] > cfg["reader_s2_cer_target"]
    ):
        raise ValueError("Use the verified, passing S2 report for this T4 split and T5 audit.")
    digest = sha256((s2_dir / "s2_best.pt").read_bytes()).hexdigest()
    if digest != report["checkpoint_sha256"]:
        raise ValueError("The S2 checkpoint differs from its verified report.")
    return digest


@torch.no_grad()
def evaluate_validation(model, loader, words, device):
    model.eval()
    predictions = [
        prediction for images, _, _ in loader
        for prediction in decode_ctc(model(images.to(device, non_blocking=True))[0])
    ]
    if len(predictions) != len(words):
        raise ValueError("Reader validation must score every eligible validation image once.")
    edits, characters = corpus_character_counts(
        (word.text, prediction) for word, prediction in zip(words, predictions)
    )
    pairs = [
        {"word_id": word.word_id, "reference": word.text, "prediction": prediction}
        for word, prediction in zip(words, predictions)
    ]
    return {
        "val_cer": edits / characters, "character_edits": edits, "reference_characters": characters,
        "validation_samples": len(words), "examples": pairs[:12],
        "failure_examples": [pair for pair in pairs if pair["reference"] != pair["prediction"]][:12],
    }


def ensure_best_checkpoint(out_dir, latest_state):
    """Repair a best-checkpoint write interrupted after the epoch checkpoint was saved."""
    best_path = out_dir / "best.pt"
    best_epoch = latest_state["best_epoch"]
    if best_path.is_file():
        try:
            best = torch.load(best_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, UnpicklingError, IndexError):
            best = None
        if isinstance(best, dict) and best.get("identity") == latest_state["identity"] and best.get("epoch") == best_epoch:
            return best_path
    if latest_state["epoch"] == best_epoch:
        best = latest_state
    else:
        source = out_dir / f"epoch-{best_epoch:05d}.pt"
        if not source.is_file():
            raise FileNotFoundError(f"Restore the full Reader's epoch {best_epoch} best checkpoint.")
        best = torch.load(source, map_location="cpu", weights_only=True)
        if best["identity"] != latest_state["identity"] or best["epoch"] != best_epoch:
            raise ValueError("The alternate best Reader checkpoint belongs to another run.")
    save_reader_checkpoint(best_path, best)
    return best_path


def train_reader(root, train_manifest, val_manifest, config, out_dir, seed, resume_checkpoint=None, *,
                 t5_dir, s2_dir, epochs=15, workers=2, device=None, resume_learning_rate=None):
    """Fit on real train images, select by validation CER and resume at epoch boundaries."""
    cfg = config if isinstance(config, dict) else load_config(config)
    root, manifests, split_hash, audit, audit_hash = reader_data(
        root, train_manifest, val_manifest, cfg, t5_dir,
    )
    s2_digest = verified_s2(s2_dir, cfg, split_hash, audit_hash)
    batch_size, lr = cfg["reader_train_batch_size"], cfg["reader_train_lr"]
    target, cap = cfg["reader_val_cer_target"], cfg["targets_per_writer_epoch"]
    if min(batch_size, epochs, cap) < 1 or workers < 0 or not lr > 0 or not 0 <= target <= 1:
        raise ValueError("Check full Reader batch size, epochs, worker count, learning rate and CER target.")
    if resume_learning_rate is not None and not 0 < resume_learning_rate < lr:
        raise ValueError("The trial learning rate must be positive and below the full Reader rate.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train = IAMWordDataset(
        manifests["train"], "train", cfg, train=True, seed=seed, root=root,
        invalid_ids=audit["exclusions"]["train"],
    )
    val = IAMWordDataset(
        manifests["val"], "val", cfg, root=root, invalid_ids=audit["exclusions"]["val"],
    )
    if train.writers & val.writers:
        raise ValueError("Reader train and validation writers must be disjoint.")
    sampler = WriterEpochSampler(train, cap, seed)
    worker_rng = torch.Generator()
    loader_options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(ReaderTargets(train), sampler=sampler, generator=worker_rng, **loader_options)
    val_loader = DataLoader(
        ReaderTargets(val), generator=torch.Generator().manual_seed(seed), **loader_options,
    )
    source_identity = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "s2_checkpoint_sha256": s2_digest,
        "seed": seed, "config": {**cfg, "split_hash": split_hash},
    }
    identity = source_identity
    if resume_learning_rate is not None:
        identity = {**source_identity, "resume_learning_rate": resume_learning_rate}
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs_on_drive = sorted(out_dir.glob("epoch-*.pt"))
    starting_trial = resume_learning_rate is not None and not epochs_on_drive
    if epochs_on_drive:
        latest = epochs_on_drive[-1]
        if resume_checkpoint is None or Path(resume_checkpoint).resolve() != latest.resolve():
            raise ValueError(f"Resume from the latest full Reader checkpoint: {latest}")
    elif starting_trial:
        if resume_checkpoint is None or (out_dir / "best.pt").exists() or (out_dir / "reader_report.json").exists():
            raise ValueError("Start the lower-rate trial in a separate folder with the latest full Reader checkpoint.")
        latest = Path(resume_checkpoint).resolve()
        source_checkpoints = sorted(latest.parent.glob("epoch-*.pt"))
        if latest.parent == out_dir or not source_checkpoints or latest != source_checkpoints[-1]:
            raise ValueError("Start the trial from the latest epoch checkpoint in the original Reader folder.")
    elif resume_checkpoint is not None or (out_dir / "best.pt").exists():
        raise ValueError("Use the full Reader folder with its latest epoch checkpoint.")

    model = Reader().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    start_epoch, step, best_epoch, best_cer = 0, 0, 0, float("inf")
    history, resume_events = [], []
    trial = None
    if epochs_on_drive or starting_trial:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        expected_identity = source_identity if starting_trial else identity
        if state["identity"] != expected_identity:
            raise ValueError("Checkpoint training settings, S2 evidence or split differ from this run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = state["epoch"], state["step"]
        history, resume_events = state["history"], state["resume_events"]
        if step < 1 or not optimizer.state:
            raise ValueError("The full Reader checkpoint has no saved optimizer updates.")
        if starting_trial:
            if epochs <= start_epoch:
                raise ValueError("Set the trial's total epoch limit above its source epoch.")
            source_lr = optimizer.param_groups[0]["lr"]
            if source_lr != lr:
                raise ValueError("The saved full Reader optimizer rate differs from the configured rate.")
            trial = {
                "source_checkpoint": str(latest), "source_epoch": start_epoch, "source_step": step,
                "source_checkpoint_sha256": sha256(latest.read_bytes()).hexdigest(),
                "source_best_epoch": state["best_epoch"], "source_best_val_cer": state["best_cer"],
                "source_learning_rate": source_lr, "learning_rate": resume_learning_rate,
            }
            # Loading the optimizer restores its original rate as well as its moments.
            for group in optimizer.param_groups:
                group["lr"] = resume_learning_rate
        else:
            trial = state.get("resume_trial")
            best_epoch, best_cer = state["best_epoch"], state["best_cer"]
            ensure_best_checkpoint(out_dir, state)
            for older in epochs_on_drive[:-3]:
                older.unlink()
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resumed full Reader from epoch {start_epoch}, optimizer step {step}.", flush=True)
    else:
        print(f"Full Reader on {device}. {len(sampler):,} sampled train words per epoch, "
              f"{len(val):,} validation words.", flush=True)
    if trial is not None:
        print(f"Lower-rate trial at {optimizer.param_groups[0]['lr']:g}. "
              f"Original best validation CER {trial['source_best_val_cer']:.2%}.", flush=True)
    resumed_step = step
    for epoch in range(start_epoch + 1, epochs + 1):
        started = perf_counter()
        sampler.set_epoch(epoch - 1)
        worker_rng.manual_seed(seed + epoch)
        model.train()
        loss_sum, samples = 0.0, 0
        for images, ids, lengths in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model.reader_loss(
                images.to(device, non_blocking=True), ids.to(device, non_blocking=True), lengths,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Reader loss became nonfinite at epoch {epoch}, step {step}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            loss_sum += float(loss.detach()) * len(images)
            samples += len(images)

        scores = evaluate_validation(model, val_loader, val.targets, device)
        improved = scores["val_cer"] < best_cer
        if improved:
            best_epoch, best_cer = epoch, scores["val_cer"]
        if start_epoch and epoch == start_epoch + 1:
            resume_events.append({"from_epoch": start_epoch, "from_step": resumed_step,
                                  "continued_epoch": epoch, "continued_step": step})
        history.append({"epoch": epoch, "step": step, "train_loss": loss_sum / samples,
                        "train_samples": samples, "seconds": perf_counter() - started, **scores})
        state = {
            "identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "step": step, "best_epoch": best_epoch, "best_cer": best_cer,
            "history": history, "resume_events": resume_events, "resume_trial": trial,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        checkpoint = out_dir / f"epoch-{epoch:05d}.pt"
        save_reader_checkpoint(checkpoint, state)
        if improved:
            save_reader_checkpoint(out_dir / "best.pt", state)
        for older in sorted(out_dir.glob("epoch-*.pt"))[:-3]:
            older.unlink()
        print(f"Epoch {epoch:03d} | step {step} | train CTC loss {loss_sum / samples:.4f} | "
              f"validation CER {scores['val_cer']:.2%} | best {best_cer:.2%}", flush=True)

    best_path = ensure_best_checkpoint(out_dir, state)
    frozen = load_frozen_reader(best_path, device, bind_loss=False)
    probe = DataLoader(
        ReaderTargets(val), batch_size=4, generator=torch.Generator().manual_seed(seed),
    )
    images, ids, lengths = next(iter(probe))
    gradient = check_frozen_gradient(frozen, images.to(device), ids, lengths)
    best_result = history[best_epoch - 1]
    report = {
        "split_hash": split_hash, "device": str(device), "seed": seed,
        "epochs_completed": len(history), "best_epoch": best_epoch, "best_val_cer": best_cer,
        "validation_cer_target": target, "validation_cer_passed": best_cer <= target,
        "character_edits": best_result["character_edits"],
        "reference_characters": best_result["reference_characters"],
        "validation_samples": best_result["validation_samples"],
        "train_samples_per_epoch": len(sampler), "t03_gradient_passed": gradient["passed"], "t03": gradient,
        "resume_verified": bool(resume_events), "resume_events": resume_events,
        "best_checkpoint": str(best_path), "checkpoint_sha256": sha256(best_path.read_bytes()).hexdigest(),
        "training_seconds": sum(item["seconds"] for item in history), "history": history,
    }
    if trial is not None:
        report["resume_trial"] = trial
        report["trial_training_seconds"] = sum(item["seconds"] for item in history[trial["source_epoch"]:])
    atomic_json(out_dir / "reader_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("s2", "full"), default="s2")
    parser.add_argument("--root")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="T4 manifest_train.csv")
    parser.add_argument("--t5-dir", required=True, help="Directory with the passing S1 report and ink audit")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-manifest", help="Required for full training")
    parser.add_argument("--s2-dir", help="Directory with the verified S2 report and checkpoint")
    parser.add_argument("--epochs", type=int, help="Total full training epochs, including completed epochs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--resume-learning-rate", type=float, help="Lower Adam rate for a separate resume trial")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.stage == "full":
        if not args.val_manifest or not args.s2_dir:
            parser.error("full training requires --val-manifest and --s2-dir")
        epochs = cfg["reader_train_epochs"] if args.epochs is None else args.epochs
        report = train_reader(
            args.root, args.manifest, args.val_manifest, cfg, args.out_dir, cfg["reader_train_seed"],
            args.resume_checkpoint, t5_dir=args.t5_dir, s2_dir=args.s2_dir, epochs=epochs, workers=args.workers,
            resume_learning_rate=args.resume_learning_rate,
        )
        summary = {name: report[name] for name in (
            "device", "epochs_completed", "best_epoch", "best_val_cer", "validation_cer_passed",
            "validation_samples", "t03_gradient_passed", "resume_verified", "resume_events", "training_seconds",
        )}
        if "resume_trial" in report:
            summary["resume_trial"] = report["resume_trial"]
            summary["trial_training_seconds"] = report["trial_training_seconds"]
        print(json.dumps(summary, indent=2))
        print(f"Full Reader report: {Path(args.out_dir) / 'reader_report.json'}")
        return
    report = run_s2(args.root, args.manifest, cfg, args.t5_dir, args.out_dir)
    summary = {name: report[name] for name in (
        "device", "fit_words", "epochs_run", "best_epoch", "fit_cer", "character_edits",
        "reference_characters", "s2_cer_passed", "t03_gradient_passed", "elapsed_seconds",
    )}
    print(json.dumps(summary, indent=2))
    print(f"S2 report: {Path(args.out_dir) / 's2_report.json'}")


if __name__ == "__main__":
    main()
