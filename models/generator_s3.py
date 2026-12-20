"""Train and review the SRS S3 reconstruction smoke test on a fixed IAM subset."""

from dataclasses import dataclass
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
import re
from time import perf_counter

from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from data.loader import IAMWordDataset, iam_root
from data.preprocess import to_grayscale
from data.smoke_loader import atomic_json, development_split
from evaluation.metrics import corpus_character_counts
from models.generator import Generator, SPATIAL_VARIANTS
from models.reader import decode_ctc, load_frozen_reader, save_reader_checkpoint
from models.s3_evidence import save_blind_review, spatial_metrics


S3_SAMPLE_COUNT = 200
DIAGNOSTIC_LOSSES = ("plain-l1", "balanced-l1")
MODEL_KEYS = ("max_len", "emb_dim", "style_dim", "noise_dim", "canvas_h", "canvas_w")
CONDITIONING = (
    "Fixed Gaussian vectors keyed by writer and sample ID for S3. "
    "These are synthetic inputs with no learned writer representation."
)


@dataclass(frozen=True)
class S3Subset:
    samples: list[dict]
    images: torch.Tensor
    ids: torch.Tensor
    masks: torch.Tensor
    styles: torch.Tensor
    noise: torch.Tensor

    def fingerprint(self) -> str:
        """Identify the ordered records and exact cached tensors used by the run."""
        digest = sha256(json.dumps(self.samples, sort_keys=True).encode())
        for tensor in (self.images, self.ids, self.masks, self.styles, self.noise):
            digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class ReconstructionInputs:
    train: S3Subset
    validation: S3Subset
    identity: dict


def _gaussian(seed, kind, key, shape):
    digest = sha256(f"{seed}:{kind}:{key}".encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
    return torch.randn(shape, generator=rng, dtype=torch.float32)


def prepare_subset(dataset: IAMWordDataset, cfg: dict, seed: int, *, sample_count=S3_SAMPLE_COUNT) -> S3Subset:
    """Cache fixed targets and conditioning without loading reference crops."""
    if dataset.train:
        raise ValueError("S3 requires target images with augmentation disabled.")
    if type(sample_count) is not int or sample_count < 1:
        raise ValueError("Use a positive integer sample count.")
    if len(dataset) < sample_count:
        raise ValueError(f"S3 requires {sample_count} eligible training images, found {len(dataset)}.")

    ordered = sorted(range(len(dataset)), key=lambda i: dataset.targets[i].word_id)
    selected = random.Random(seed).sample(ordered, sample_count)
    words = [dataset.targets[i] for i in selected]
    samples = [
        {"sample_id": word.word_id, "intended_word": word.text, "writer_id": word.writer}
        for word in words
    ]
    if len({row["sample_id"] for row in samples}) != sample_count:
        raise ValueError("S3 requires distinct sample IDs.")
    return _cache_subset(dataset, cfg, seed, selected, samples)


def _cache_subset(dataset, cfg, seed, selected, samples):
    """Cache audited targets with the original synthetic writer and sample conditioning."""
    images, encoded, _ = zip(*(dataset.target_item(i) for i in selected))
    ids = torch.stack(encoded)
    styles = {
        writer: _gaussian(seed, "style", writer, (cfg["style_dim"],))
        for writer in sorted({sample["writer_id"] for sample in samples})
    }
    noise_shape = (cfg["max_len"], cfg["noise_dim"])
    return S3Subset(
        samples, torch.stack(images), ids, ids.ne(0),
        torch.stack([styles[sample["writer_id"]] for sample in samples]),
        torch.stack([_gaussian(seed, "noise", sample["sample_id"], noise_shape) for sample in samples]),
    )


def _region_errors(images, targets, threshold):
    error = (images - targets).abs()
    ink = targets <= threshold
    counts = torch.stack((ink.sum(), (~ink).sum()))
    sums = torch.stack((error.masked_fill(~ink, 0).sum(), error.masked_fill(ink, 0).sum()))
    return sums / counts.clamp_min(1), counts


def _balanced_l1(images, targets, threshold):
    means, counts = _region_errors(images, targets, threshold)
    return means.sum() / (counts > 0).sum().clamp_min(1)


@torch.no_grad()
def _image_metrics(images, targets, diagnostic):
    ink, saturation = diagnostic["ink_threshold"], diagnostic["saturation_threshold"]
    means, counts = _region_errors(images, targets, ink)
    foreground, background = means.tolist()
    foreground_count, background_count = counts.tolist()
    return {
        "l1": F.l1_loss(images, targets).item(),
        "foreground_l1": foreground if foreground_count else None,
        "background_l1": background if background_count else None,
        "target_ink_fraction": foreground_count / targets.numel(),
        "generated_ink_fraction": (images <= ink).float().mean().item(),
        "white_saturation_fraction": (images >= saturation).float().mean().item(),
        "dark_saturation_fraction": (images <= -saturation).float().mean().item(),
    }


@torch.no_grad()
def reconstruction_metrics(images, targets, thresholds):
    """Report pixel errors and pooled ink overlap at the configured threshold."""
    metrics = _image_metrics(images, targets, thresholds)
    ink = thresholds["ink_threshold"]
    target_ink, generated_ink = targets <= ink, images <= ink
    intersection = (target_ink & generated_ink).sum().item()
    target_count = target_ink.sum().item()
    generated_count = generated_ink.sum().item()
    return {
        **metrics,
        "balanced_l1": _balanced_l1(images, targets, ink).item(),
        "ink_intersection_pixels": intersection,
        "ink_precision": intersection / max(generated_count, 1),
        "ink_recall": intersection / max(target_count, 1),
        "ink_iou": intersection / max(target_count + generated_count - intersection, 1),
    }


def _gradient_norm(module):
    norms = [parameter.grad.detach().norm() for parameter in module.parameters() if parameter.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


@torch.no_grad()
def _fit_images(model, inputs, batch_size):
    model.eval()
    return torch.cat([
        model(*batch).cpu()
        for batch in zip(*(tensor.split(batch_size) for tensor in inputs))
    ])


@torch.no_grad()
def _reader_predictions(reader, images, batch_size, device):
    return [
        word for batch in images.split(batch_size)
        for word in decode_ctc(reader(batch.to(device))[0])
    ]


def _reader_summary(intended, predictions):
    edits, characters = corpus_character_counts(zip(intended, predictions))
    return {
        "cer": edits / characters,
        "exact_matches": sum(pred == ref for pred, ref in zip(predictions, intended)),
        "samples": len(intended),
    }


def _save_panel(path, subset, images, rows, indices):
    width, height = subset.images.shape[-1], subset.images.shape[-2]
    scale = 2
    word_width = width * scale
    word_height = height * scale
    row_height = word_height + 36
    canvas = Image.new("L", (2 * word_width + 24, 20 + row_height * len(indices)), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), "Real target", fill=0)
    draw.text((word_width + 16, 4), "Generated", fill=0)
    for row, index in enumerate(indices):
        top = 20 + row * row_height
        info = rows[index]
        title = f"{info['intended_word']}  |  {info['sample_id']}  |  L1 {info['l1']:.4f}"
        draw.text((8, top), title, fill=0)
        if "reader_prediction" in info:
            draw.text((8, top + 14), f"Reader: {info['reader_prediction'] or '(empty)'}", fill=0)
        for x, tensor in ((8, subset.images[index]), (word_width + 16, images[index])):
            tile = to_grayscale(tensor).resize((word_width, word_height), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, top + 30))
            draw.rectangle((x - 1, top + 29, x + word_width, top + 30 + word_height), outline=200)
    canvas.save(path)


def _save_evidence(out_dir, entry, subset, images, reader, batch_size, device, *,
                   export, snapshot=None, thresholds=None):
    folder = out_dir / (snapshot or f"epoch-{entry['epoch']:05d}")
    folder.mkdir(exist_ok=True)
    losses = (images - subset.images).abs().mean(dim=(1, 2, 3)).tolist()
    rows = [dict(sample, l1=loss) for sample, loss in zip(subset.samples, losses)]
    if thresholds is not None:
        for row, image, target in zip(rows, images, subset.images):
            row.update(reconstruction_metrics(image, target, thresholds))
    if reader is not None:
        predictions = _reader_predictions(reader, images, batch_size, device)
        intended = [sample["intended_word"] for sample in rows]
        matches = [i for i, (pred, ref) in enumerate(zip(predictions, intended)) if pred == ref]
        misses = [i for i, (pred, ref) in enumerate(zip(predictions, intended)) if pred != ref]
        entry["reader"] = _reader_summary(intended, predictions)
        for sample, prediction in zip(rows, predictions):
            sample["reader_prediction"] = prediction
        for label, group in (("reader-matches", matches), ("reader-misses", misses)):
            if group:
                _save_panel(folder / f"{label}.png", subset, images, rows, group[:12])

    for start in range(0, len(rows), 20):
        indices = range(start, min(start + 20, len(rows)))
        _save_panel(folder / f"comparison-{start // 20 + 1:02d}.png", subset, images, rows, indices)
    ranked = sorted(range(len(rows)), key=losses.__getitem__)
    _save_panel(folder / "lowest-l1.png", subset, images, rows, ranked[:12])
    _save_panel(folder / "highest-l1.png", subset, images, rows, ranked[-12:][::-1])

    if export:
        image_dir = folder / "generated"
        image_dir.mkdir(exist_ok=True)
        for row, image in zip(rows, images):
            to_grayscale(image).save(image_dir / f"{row['sample_id']}.png")
        review_path = folder / "visual-review.csv"
        if not review_path.exists():
            with review_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("sample_id", "intended_word", "recognizable", "notes"))
                writer.writerows((row["sample_id"], row["intended_word"], "", "") for row in rows)
    atomic_json(folder / "samples.json", rows)
    atomic_json(folder / "evaluation.json", entry)


def _save_curve(out_dir, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout="tight")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    epochs = [row["epoch"] for row in history]
    axes.plot(epochs, [row["fit_l1"] for row in history], label="Fixed subset after epoch")
    if "validation_l1" in history[0]:
        axes.plot(epochs, [row["validation_l1"] for row in history], label="Validation L1")
        axes.plot(epochs, [row["reconstruction"]["balanced_l1"] for row in history],
                  label="Fixed subset balanced L1")
    if len(history) > 1:
        axes.plot(epochs[1:], [row["train_l1"] for row in history[1:]], label="Training batches")
    axes.set(xlabel="Epoch", ylabel="Mean absolute pixel error", title="S3 reconstruction")
    axes.legend()
    figure.savefig(out_dir / "loss.png", dpi=140)


def _verify_inputs(root, train_manifest, val_manifest, ink_audit, cfg):
    manifests, split_hash = development_split(train_manifest, val_manifest, cfg)
    audit_bytes = Path(ink_audit).read_bytes()
    audit = json.loads(audit_bytes)
    if cfg.get("split_hash") != split_hash or audit["split_hash"] != split_hash:
        raise ValueError("S3 requires a matching config, T4 split, and T5 ink audit.")

    report_path = Path(ink_audit).with_name("loader_report.json")
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if (
            report["split_hash"] != split_hash or report["ink_audit"] != audit["counts"]
            or not report["s1_contract_passed"] or not report["item_t01_passed"]
        ):
            raise ValueError("The T5 ink audit disagrees with its saved loader report.")

    dataset = IAMWordDataset(
        manifests["train"], "train", cfg, train=False, root=iam_root(root),
        invalid_ids=audit["exclusions"]["train"],
    )
    return dataset, split_hash, sha256(audit_bytes).hexdigest()


def _save_epoch(checkpoint_dir, state):
    path = checkpoint_dir / f"epoch-{state['epoch']:05d}.pt"
    # Reuse the Module 1 helper that saves to a sibling file and renames atomically.
    save_reader_checkpoint(path, state)
    if state["epoch"] == state["best_fit_epoch"]:
        save_reader_checkpoint(checkpoint_dir / "best-fit.pt", state)
    for old in sorted(checkpoint_dir.glob("epoch-*.pt"))[:-3]:
        old.unlink()


def prepare_s3_reconstruction(root, train_manifest, val_manifest, ink_audit, cfg,
                              original_subset, reader_checkpoint, *,
                              spatial_conditioning="baseline", comparison_subset=None):
    """Rebuild the original fit subset and a separate, fixed validation subset."""
    if spatial_conditioning not in SPATIAL_VARIANTS:
        raise ValueError(f"Choose spatial_conditioning from {SPATIAL_VARIANTS}.")
    if spatial_conditioning == "global-residual" and comparison_subset is None:
        raise ValueError("The residual reconstruction requires the previous 200-word baseline manifest.")
    settings = cfg["s3_reconstruction"]
    seed, batch_size, lr = settings["seed"], settings["batch_size"], settings["lr"]
    betas = settings["betas"]
    if (
        type(batch_size) is not int or batch_size < 1 or S3_SAMPLE_COUNT % batch_size
        or type(seed) is not int or not 0 <= seed < 2**64 or not isfinite(lr) or lr <= 0
        or len(betas) != 2 or not all(0 <= value < 1 for value in betas)
    ):
        raise ValueError("Invalid reconstruction optimizer or batch settings.")
    steps_per_epoch = S3_SAMPLE_COUNT // batch_size
    max_epochs = settings["max_epochs"]
    if type(max_epochs) is not int or max_epochs < 1:
        raise ValueError("The maximum epoch budget must be a positive integer.")
    milestones = settings["milestone_updates"]
    if (
        not milestones or any(type(step) is not int or step <= 0 or step % steps_per_epoch for step in milestones)
        or milestones != sorted(set(milestones)) or milestones[-1] != max_epochs * steps_per_epoch
    ):
        raise ValueError("Use increasing whole-epoch milestones ending at the maximum update budget.")
    ink, saturation = settings["ink_threshold"], settings["saturation_threshold"]
    if not -1 < ink < 1 or not 0 < saturation < 1:
        raise ValueError("Invalid ink or saturation threshold.")

    dataset, split_hash, audit_hash = _verify_inputs(root, train_manifest, val_manifest, ink_audit, cfg)
    subset = prepare_subset(dataset, cfg, seed)
    reader_hash = sha256(Path(reader_checkpoint).read_bytes()).hexdigest()
    source_bytes = Path(original_subset).read_bytes()
    source = json.loads(source_bytes)
    baseline = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "subset_sha256": subset.fingerprint(),
        "seed": seed, "model_config": {key: cfg[key] for key in MODEL_KEYS}, "reader_sha256": reader_hash,
    }
    if source["samples"] != subset.samples or any(source["identity"].get(key) != value
                                                  for key, value in baseline.items()):
        raise ValueError("The original 200-sample manifest, tensors, split, audit, or Reader do not match.")

    audit = json.loads(Path(ink_audit).read_bytes())
    val_dataset = IAMWordDataset(val_manifest, "val", cfg, root=iam_root(root),
                                 invalid_ids=audit["exclusions"]["val"])
    validation = prepare_subset(val_dataset, cfg, seed, sample_count=settings["validation_samples"])
    identity = {
        **baseline, "original_subset_sha256": sha256(source_bytes).hexdigest(),
        "validation_subset_sha256": validation.fingerprint(),
        "batch_size": batch_size, "learning_rate": lr, "betas": list(betas),
        "loss_mode": "balanced-l1", "ink_threshold": ink, "saturation_threshold": saturation,
        "max_epochs": max_epochs, "steps_per_epoch": steps_per_epoch, "milestone_updates": milestones,
    }
    if comparison_subset is not None:
        comparison_bytes = Path(comparison_subset).read_bytes()
        comparison = json.loads(comparison_bytes)
        comparison_identity = dict(comparison["identity"])
        model_config = dict(comparison_identity["model_config"])
        variant = model_config.pop("spatial_conditioning", "baseline")
        comparison_identity["model_config"] = model_config
        if variant != "baseline" or comparison_identity != identity or comparison["samples"] != subset.samples:
            raise ValueError("The previous baseline does not match the verified crops, validation, Reader or training settings.")
        identity["comparison_subset_sha256"] = sha256(comparison_bytes).hexdigest()
    if spatial_conditioning != "baseline":
        identity["model_config"] = {**identity["model_config"], "spatial_conditioning": spatial_conditioning}
    return ReconstructionInputs(subset, validation, identity)


def _save_reconstruction_epoch(directory, state):
    epoch = state["epoch"]
    save_reader_checkpoint(directory / f"epoch-{epoch:05d}.pt", state)
    _retain_reconstruction_checkpoint(directory, state)
    for old in sorted(directory.glob("epoch-*.pt"))[:-3]:
        old.unlink()


def _retain_reconstruction_checkpoint(directory, state):
    epoch, step = state["epoch"], state["step"]
    if epoch == state["best_validation_epoch"]:
        save_reader_checkpoint(directory / "best-validation.pt", state)
    if step in state["identity"]["milestone_updates"]:
        milestones = directory / "milestones"
        milestones.mkdir(exist_ok=True)
        destination = milestones / f"step-{step:05d}.pt"
        if not destination.exists():
            save_reader_checkpoint(destination, state)


def run_s3_reconstruction(root, train_manifest, val_manifest, ink_audit, cfg, out_dir, checkpoint_dir,
                          *, original_subset, reader_checkpoint, target_updates, resume=False, device=None,
                          spatial_conditioning="baseline", comparison_subset=None):
    """Start a fresh balanced-L1 fit or extend this run to a configured milestone."""
    checkpoints = sorted(Path(checkpoint_dir).glob("epoch-*.pt"))
    if resume and not checkpoints:
        raise ValueError("Resume requires an epoch checkpoint from this reconstruction run.")
    if not resume and any(path.exists() and any(path.iterdir()) for path in map(Path, (out_dir, checkpoint_dir))):
        raise ValueError("Start fresh in empty directories or explicitly resume this run.")
    prepared = prepare_s3_reconstruction(root, train_manifest, val_manifest, ink_audit, cfg,
                                         original_subset, reader_checkpoint,
                                         spatial_conditioning=spatial_conditioning,
                                         comparison_subset=comparison_subset)
    identity = prepared.identity
    if type(target_updates) is not int or target_updates not in identity["milestone_updates"]:
        raise ValueError("Target updates must be a configured reconstruction milestone.")
    if spatial_conditioning != "baseline":
        cfg = {**cfg, "spatial_conditioning": spatial_conditioning}
    return run_s3(
        root, train_manifest, val_manifest, ink_audit, cfg, out_dir, checkpoint_dir,
        epochs=target_updates // identity["steps_per_epoch"], batch_size=identity["batch_size"],
        learning_rate=identity["learning_rate"], seed=identity["seed"], preview_every=identity["max_epochs"],
        reader_checkpoint=reader_checkpoint, device=device, _reconstruction=prepared,
    )


def run_s3(
    root, train_manifest, val_manifest, ink_audit, cfg, out_dir, checkpoint_dir, *,
    epochs=None, batch_size=None, learning_rate=None, seed=None, preview_every=None,
    reader_checkpoint=None, device=None, _diagnostic=None, _reconstruction=None,
):
    """Fit S3 or resume it to a total epoch budget. Read only development inputs.

    Use separate output and checkpoint directories for a run. Reuse both
    directories to resume. Increase epochs to extend the run. Change the
    subset seed, learning rate, batch size, or Reader in a new run directory.
    The Reader, when supplied, only decodes saved evaluations under no_grad.
    """
    started = perf_counter()
    epochs = cfg["s3_epochs"] if epochs is None else epochs
    batch_size = cfg["s3_batch_size"] if batch_size is None else batch_size
    learning_rate = cfg["s3_lr"] if learning_rate is None else learning_rate
    seed = cfg["s3_seed"] if seed is None else seed
    preview_every = cfg["s3_preview_every"] if preview_every is None else preview_every
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size, preview_every)):
        raise ValueError("Use positive integer epoch, batch size, and preview settings.")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Use an integer seed in [0, 2**64).")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use a finite, positive learning rate.")

    out_dir, checkpoint_dir = Path(out_dir).resolve(), Path(checkpoint_dir).resolve()
    if out_dir.is_relative_to(checkpoint_dir) or checkpoint_dir.is_relative_to(out_dir):
        raise ValueError("Use separate directories for S3 results and checkpoints.")
    if _reconstruction is None:
        dataset, split_hash, audit_hash = _verify_inputs(root, train_manifest, val_manifest, ink_audit, cfg)
        sample_count = S3_SAMPLE_COUNT if _diagnostic is None else _diagnostic["sample_count"]
        subset = prepare_subset(dataset, cfg, seed, sample_count=sample_count)
        reader_hash = sha256(Path(reader_checkpoint).read_bytes()).hexdigest() if reader_checkpoint else None
        identity = {
            "split_hash": split_hash, "ink_audit_sha256": audit_hash, "subset_sha256": subset.fingerprint(),
            "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
            "model_config": {key: cfg[key] for key in MODEL_KEYS}, "reader_sha256": reader_hash,
        }
        if _diagnostic is not None:
            identity["diagnostic"] = _diagnostic
        loss_settings = _diagnostic
    else:
        subset, identity = _reconstruction.train, _reconstruction.identity
        loss_settings = identity

    checkpoints = sorted(checkpoint_dir.glob("epoch-*.pt"))
    manifest_path = out_dir / "subset.json"
    manifest = {"identity": identity, "conditioning": CONDITIONING, "samples": subset.samples}
    if manifest_path.is_file():
        if not checkpoints or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("The S3 output directory belongs to a different run or its checkpoints are missing.")
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Use an empty results directory or the original S3 run directory.")

    state = None
    if checkpoints:
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("The S3 checkpoint belongs to a different subset, config, or Reader.")
        if epochs < state["epoch"]:
            raise ValueError(f"Epoch budget is below the saved epoch {state['epoch']}.")
    elif checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise ValueError("Use an empty checkpoint directory or the original S3 run directory.")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    order_rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = Generator(identity["model_config"]).to(device)
    residual_reconstruction = _reconstruction is not None and model.spatial_conditioning == "global-residual"
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=tuple(identity.get("betas", (0.9, 0.999))))
    reader = load_frozen_reader(reader_checkpoint, device, bind_loss=False) if reader_checkpoint else None
    inputs = tuple(tensor.to(device) for tensor in (subset.ids, subset.masks, subset.styles, subset.noise))
    targets = subset.images.to(device)
    if _reconstruction is not None:
        validation = _reconstruction.validation
        val_inputs = tuple(t.to(device) for t in (validation.ids, validation.masks, validation.styles, validation.noise))
        validation_manifest = {
            "split_hash": identity["split_hash"], "subset_sha256": identity["validation_subset_sha256"],
            "samples": validation.samples,
        }
        validation_path = out_dir / "validation_subset.json"
        if validation_path.exists() and json.loads(validation_path.read_text()) != validation_manifest:
            raise ValueError("The saved validation subset differs from the verified validation crops.")
        intended = [sample["intended_word"] for sample in subset.samples]
        reader_ground_truth = _reader_summary(intended, _reader_predictions(reader, subset.images, batch_size, device))
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)

    history, step, start_epoch, best_epoch, best_fit = [], 0, 0, 0, float("inf")
    best_val_epoch, best_val = 0, float("inf")
    step_metrics = []
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, start_epoch, step = state["history"], state["epoch"], state["step"]
        best_epoch, best_fit = state["best_fit_epoch"], state["best_fit_l1"]
        step_metrics = state.get("step_metrics", [])
        order_rng.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["torch_rng"])
        if gpu and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        if _reconstruction is not None:
            best_val_epoch, best_val = state["best_validation_epoch"], state["best_validation_l1"]
            random.setstate(state["python_rng"])
            if (
                step != start_epoch * identity["steps_per_epoch"]
                or (history[-1]["epoch"], history[-1]["step"]) != (start_epoch, step)
                or checkpoints[-1].name != f"epoch-{start_epoch:05d}.pt"
            ):
                raise ValueError("The checkpoint epoch and optimizer counters disagree.")
            if (
                any(int(slot["step"]) != step for slot in optimizer.state.values())
                or any(group["lr"] != learning_rate or list(group["betas"]) != identity["betas"]
                       for group in optimizer.param_groups)
            ):
                raise ValueError("The saved Adam options or counters differ from the run identity.")
            _retain_reconstruction_checkpoint(checkpoint_dir, state)
        elif start_epoch == best_epoch:
            save_reader_checkpoint(checkpoint_dir / "best-fit.pt", state)
        print(f"S3 resumed at epoch {start_epoch}, optimizer step {step}.", flush=True)
    elif _reconstruction is not None:
        random.seed(seed)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"S3 {model.spatial_conditioning} on {gpu or device} with {len(subset.samples)} fixed examples "
          f"and {count:,} trainable parameters.", flush=True)

    def record_epoch(epoch, train_l1, seconds, images, train_objective=None, last_gradients=None):
        nonlocal best_epoch, best_fit, best_val_epoch, best_val
        fit_l1 = F.l1_loss(images, subset.images).item()
        if not isfinite(fit_l1):
            raise RuntimeError(f"S3 produced nonfinite reconstructions at epoch {epoch}.")
        if fit_l1 < best_fit:
            best_epoch, best_fit = epoch, fit_l1
        entry = {
            "epoch": epoch, "step": step, "train_l1": train_l1, "fit_l1": fit_l1, "seconds": seconds,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
        }
        if _diagnostic is not None:
            entry["reconstruction"] = _image_metrics(images, subset.images, _diagnostic)
        if _reconstruction is not None:
            validation_started = perf_counter()
            validation_images = _fit_images(model, val_inputs, batch_size)
            val_l1 = F.l1_loss(validation_images, validation.images).item()
            if not isfinite(val_l1):
                raise RuntimeError(f"S3 produced nonfinite validation images at epoch {epoch}.")
            if val_l1 < best_val:
                best_val_epoch, best_val = epoch, val_l1
            entry.update(
                validation_l1=val_l1, validation_seconds=perf_counter() - validation_started,
                reconstruction=reconstruction_metrics(images, subset.images, identity),
                train_balanced_l1=train_objective, last_gradient_l2=last_gradients, device=str(device),
            )
        history.append(entry)
        epoch_state = {
            "identity": identity, "config": cfg, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "step": step, "history": history, "best_fit_epoch": best_epoch, "best_fit_l1": best_fit,
            "shuffle_rng": order_rng.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if gpu else None,
        }
        if _diagnostic is not None:
            epoch_state["step_metrics"] = step_metrics
        if _reconstruction is None:
            _save_epoch(checkpoint_dir, epoch_state)
        else:
            epoch_state.update(python_rng=random.getstate(), best_validation_epoch=best_val_epoch,
                               best_validation_l1=best_val)
            _save_reconstruction_epoch(checkpoint_dir, epoch_state)
        if _diagnostic is not None:
            atomic_json(out_dir / "step_metrics.json", step_metrics)

    def publish(epoch, images, *, export=False):
        snapshot = f"step-{step:05d}" if _reconstruction is not None else None
        evidence = dict(history[-1]) if _reconstruction is not None else history[-1]
        _save_evidence(out_dir, evidence, subset, images, reader, batch_size, device, export=export,
                       snapshot=snapshot, thresholds=identity if _reconstruction is not None else None)
        if residual_reconstruction:
            folder = out_dir / snapshot
            right = spatial_metrics(subset, images, identity)
            atomic_json(folder / "spatial_metrics.json", {"epoch": epoch, "step": step, **right})
            if export:
                save_blind_review(
                    folder / "blind-review",
                    (({key: sample[key] for key in ("sample_id", "intended_word", "writer_id")},
                      folder / "generated" / f"{sample['sample_id']}.png") for sample in subset.samples),
                    seed=f"{identity['subset_sha256']}:{step}",
                )
        _save_curve(out_dir, history)
        report = {
            "s3_status": "pending_visual_review", "identity": identity, "conditioning": CONDITIONING,
            "trainable_parameters": count, "device": str(device), "gpu": gpu, "pytorch": str(torch.__version__),
            "completed_epoch": epoch, "requested_total_epochs": epochs, "preview_every": preview_every,
            "best_fit_epoch": best_epoch, "best_fit_l1": best_fit, "history": history,
            "training_and_fit_seconds": sum(row["seconds"] for row in history),
            "session_elapsed_seconds": perf_counter() - started,
        }
        if _diagnostic is not None:
            report["s3_status"] = "diagnostic_only"
        if _reconstruction is not None:
            report.pop("preview_every")
            report.update(
                requested_total_epochs=identity["max_epochs"], completed_updates=step,
                stage_target_epoch=epochs, best_validation_epoch=best_val_epoch, best_validation_l1=best_val,
                reader_generated=evidence["reader"], reader_ground_truth=reader_ground_truth,
                validation_seconds=sum(row["validation_seconds"] for row in history),
            )
            if residual_reconstruction:
                report.update(spatial_conditioning=model.spatial_conditioning, right_region=right["right_region"],
                              right_region_cohorts=right["cohorts"])
            if step in identity["milestone_updates"]:
                atomic_json(out_dir / snapshot / "s3_report.json", report)
        atomic_json(out_dir / "s3_report.json", report)
        return report

    if state is None:
        epoch_started = perf_counter()
        initial = _fit_images(model, inputs, batch_size)
        record_epoch(0, None, perf_counter() - epoch_started, initial)

    if not manifest_path.exists():
        atomic_json(manifest_path, manifest)
    if _reconstruction is not None and not validation_path.exists():
        atomic_json(validation_path, validation_manifest)

    if state is None:
        publish(0, initial)
    elif _reconstruction is not None:
        if start_epoch == 0 or step in identity["milestone_updates"]:
            saved_report = out_dir / f"step-{step:05d}" / "s3_report.json"
            if saved_report.is_file():
                report = json.loads(saved_report.read_text())
                if report["identity"] != identity or report["completed_updates"] != step:
                    raise ValueError("The saved milestone report differs from the verified checkpoint.")
                atomic_json(out_dir / "s3_report.json", report)
            else:
                report = publish(start_epoch, _fit_images(model, inputs, batch_size), export=start_epoch > 0)
            if start_epoch == epochs:
                return report
    elif start_epoch == 0 or start_epoch % preview_every == 0 or start_epoch == epochs:
        report = publish(start_epoch, _fit_images(model, inputs, batch_size), export=start_epoch == epochs)
        if start_epoch == epochs:
            return report

    for epoch in range(start_epoch + 1, epochs + 1):
        epoch_started = perf_counter()
        model.train()
        total_loss = 0.0
        total_objective = 0.0
        last_gradients = None
        for indices in torch.randperm(len(subset.samples), generator=order_rng).split(batch_size):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            generated = model(*(tensor[indices] for tensor in inputs))
            target_batch = targets[indices]
            if loss_settings is not None and loss_settings["loss_mode"] == "balanced-l1":
                loss = _balanced_l1(generated, target_batch, loss_settings["ink_threshold"])
            else:
                loss = F.l1_loss(generated, target_batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"S3 reconstruction loss became nonfinite at epoch {epoch}, step {step}.")
            loss.backward()
            batch_l1 = loss.item()
            if _diagnostic is not None:
                metrics = _image_metrics(generated, target_batch, _diagnostic)
                grad_norms = {
                    "output_conv": _gradient_norm(model.decoder[-2]),
                    "text_encoder": _gradient_norm(model.text_encoder),
                }
                if not all(isfinite(norm) for norm in grad_norms.values()):
                    raise RuntimeError(f"Nonfinite S3 gradient norm at epoch {epoch}, update {step + 1}.")
                step_metrics.append({
                    "step": step + 1, "epoch": epoch, "objective_loss": batch_l1,
                    "batch_before_update": metrics, "gradient_l2_before_update": grad_norms,
                })
                batch_l1 = metrics["l1"]
            if _reconstruction is not None:
                total_objective += batch_l1 * indices.numel()
                batch_l1 = F.l1_loss(generated.detach(), target_batch).item()
                if (step + 1) % identity["steps_per_epoch"] == 0:
                    last_gradients = {
                        "generator": _gradient_norm(model), "output_conv": _gradient_norm(model.decoder[-2]),
                        "text_encoder": _gradient_norm(model.text_encoder),
                    }
                    if not all(isfinite(norm) for norm in last_gradients.values()):
                        raise RuntimeError(f"Nonfinite S3 gradient norm at update {step + 1}.")
            optimizer.step()
            step += 1
            total_loss += batch_l1 * indices.numel()
            if _diagnostic is not None and step in _diagnostic["preview_steps"]:
                images = _fit_images(model, inputs, batch_size)
                entry = {"epoch": epoch, "step": step, "reconstruction": _image_metrics(
                    images, subset.images, _diagnostic,
                )}
                _save_evidence(out_dir, entry, subset, images, None, batch_size, device,
                               export=False, snapshot=f"step-{step:05d}")
                model.train()
        images = _fit_images(model, inputs, batch_size)
        record_epoch(epoch, total_loss / len(subset.samples), perf_counter() - epoch_started, images,
                     total_objective / len(subset.samples), last_gradients)
        print(f"S3 epoch {epoch}/{epochs} · fit L1 {history[-1]['fit_l1']:.5f} · optimizer step {step}", flush=True)
        if _reconstruction is not None and step in identity["milestone_updates"]:
            report = publish(epoch, images, export=True)
        elif _reconstruction is None and (epoch % preview_every == 0 or epoch == epochs):
            report = publish(epoch, images, export=epoch == epochs)

    print("S3 budget reached. Review the real and generated grids for recognizable intended words.", flush=True)
    return report


def diagnostic_paths(writable_root, run_name, loss_mode):
    """Return isolated results and checkpoints for one diagnostic objective."""
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name) is None:
        raise ValueError("Use a run name with letters, digits, hyphens, or underscores.")
    if loss_mode not in DIAGNOSTIC_LOSSES:
        raise ValueError("Use plain-l1 or balanced-l1 for the S3 diagnostic.")
    root = Path(writable_root).resolve()
    return tuple(root / kind / "m2-t3-s3-diagnostic" / run_name / loss_mode
                 for kind in ("outputs", "checkpoints"))


def run_s3_diagnostic(
    root, train_manifest, val_manifest, ink_audit, cfg, writable_root, *,
    run_name, loss_mode="plain-l1", resume=False, reader_checkpoint=None, device=None,
):
    """Run the configured small-subset diagnostic. Start fresh unless explicitly resuming."""
    out_dir, checkpoint_dir = diagnostic_paths(writable_root, run_name, loss_mode)
    if any(path.resolve() != path for path in (out_dir, checkpoint_dir)):
        raise ValueError("Use regular diagnostic directories without redirected paths.")
    if not resume and any(path.exists() and any(path.iterdir()) for path in (out_dir, checkpoint_dir)):
        raise ValueError("This diagnostic already has artifacts. Choose a new run name or resume explicitly.")
    if resume and not any(checkpoint_dir.glob("epoch-*.pt")):
        raise ValueError("Explicit diagnostic resume requires a saved epoch checkpoint.")

    settings = cfg["s3_diagnostic"]
    ink, saturation = settings["ink_threshold"], settings["saturation_threshold"]
    if not -1 < ink < 1 or not 0 < saturation < 1:
        raise ValueError("Use an ink threshold in (-1, 1) and a saturation threshold in (0, 1).")
    preview_steps = settings["preview_steps"]
    if any(type(step) is not int or step < 1 for step in preview_steps):
        raise ValueError("Diagnostic preview steps must be positive integers.")
    diagnostic = {
        "loss_mode": loss_mode, "sample_count": settings["sample_count"],
        "ink_threshold": ink, "saturation_threshold": saturation,
        "preview_steps": sorted(set(preview_steps)),
    }
    return run_s3(
        root, train_manifest, val_manifest, ink_audit, cfg, out_dir, checkpoint_dir,
        epochs=settings["epochs"], batch_size=settings["batch_size"], learning_rate=settings["lr"],
        seed=settings["seed"], preview_every=settings["preview_every"],
        reader_checkpoint=reader_checkpoint, device=device, _diagnostic=diagnostic,
    )
