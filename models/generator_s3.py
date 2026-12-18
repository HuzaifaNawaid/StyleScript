"""Train and review the SRS S3 reconstruction smoke test on a fixed IAM subset."""

from dataclasses import dataclass
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from time import perf_counter

from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from data.loader import IAMWordDataset, iam_root
from data.preprocess import to_grayscale
from data.smoke_loader import atomic_json, development_split
from evaluation.metrics import corpus_character_counts
from models.generator import Generator
from models.reader import decode_ctc, load_frozen_reader, save_reader_checkpoint


S3_SAMPLE_COUNT = 200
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


def _gaussian(seed, kind, key, shape):
    digest = sha256(f"{seed}:{kind}:{key}".encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
    return torch.randn(shape, generator=rng, dtype=torch.float32)


def prepare_subset(dataset: IAMWordDataset, cfg: dict, seed: int) -> S3Subset:
    """Cache 200 targets and fixed conditioning without loading reference crops."""
    if dataset.train:
        raise ValueError("S3 requires target images with augmentation disabled.")
    if len(dataset) < S3_SAMPLE_COUNT:
        raise ValueError(f"S3 requires {S3_SAMPLE_COUNT} eligible training images, found {len(dataset)}.")

    ordered = sorted(range(len(dataset)), key=lambda i: dataset.targets[i].word_id)
    selected = random.Random(seed).sample(ordered, S3_SAMPLE_COUNT)
    words = [dataset.targets[i] for i in selected]
    samples = [
        {"sample_id": word.word_id, "intended_word": word.text, "writer_id": word.writer}
        for word in words
    ]
    if len({row["sample_id"] for row in samples}) != S3_SAMPLE_COUNT:
        raise ValueError("S3 requires distinct sample IDs.")
    images, encoded, _ = zip(*(dataset.target_item(i) for i in selected))
    ids = torch.stack(encoded)
    styles = {
        writer: _gaussian(seed, "style", writer, (cfg["style_dim"],))
        for writer in sorted({word.writer for word in words})
    }
    noise_shape = (cfg["max_len"], cfg["noise_dim"])
    return S3Subset(
        samples, torch.stack(images), ids, ids.ne(0),
        torch.stack([styles[word.writer] for word in words]),
        torch.stack([_gaussian(seed, "noise", word.word_id, noise_shape) for word in words]),
    )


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


def _save_evidence(out_dir, entry, subset, images, reader, batch_size, device, *, export):
    folder = out_dir / f"epoch-{entry['epoch']:05d}"
    folder.mkdir(exist_ok=True)
    losses = (images - subset.images).abs().mean(dim=(1, 2, 3)).tolist()
    rows = [dict(sample, l1=loss) for sample, loss in zip(subset.samples, losses)]
    if reader is not None:
        predictions = _reader_predictions(reader, images, batch_size, device)
        intended = [sample["intended_word"] for sample in rows]
        matches = [i for i, (pred, ref) in enumerate(zip(predictions, intended)) if pred == ref]
        misses = [i for i, (pred, ref) in enumerate(zip(predictions, intended)) if pred != ref]
        edits, characters = corpus_character_counts(zip(intended, predictions))
        entry["reader"] = {"cer": edits / characters, "exact_matches": len(matches), "samples": len(rows)}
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


def run_s3(
    root, train_manifest, val_manifest, ink_audit, cfg, out_dir, checkpoint_dir, *,
    epochs=None, batch_size=None, learning_rate=None, seed=None, preview_every=None,
    reader_checkpoint=None, device=None,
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
    dataset, split_hash, audit_hash = _verify_inputs(root, train_manifest, val_manifest, ink_audit, cfg)
    subset = prepare_subset(dataset, cfg, seed)
    reader_hash = sha256(Path(reader_checkpoint).read_bytes()).hexdigest() if reader_checkpoint else None
    identity = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "subset_sha256": subset.fingerprint(),
        "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
        "model_config": {key: cfg[key] for key in (
            "max_len", "emb_dim", "style_dim", "noise_dim", "canvas_h", "canvas_w",
        )},
        "reader_sha256": reader_hash,
    }

    checkpoints = sorted(checkpoint_dir.glob("epoch-*.pt"))
    manifest_path = out_dir / "subset.json"
    if manifest_path.is_file():
        if not checkpoints or json.loads(manifest_path.read_text())["identity"] != identity:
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
    model = Generator(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    reader = load_frozen_reader(reader_checkpoint, device, bind_loss=False) if reader_checkpoint else None
    inputs = tuple(tensor.to(device) for tensor in (subset.ids, subset.masks, subset.styles, subset.noise))
    targets = subset.images.to(device)
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)

    history, step, start_epoch, best_epoch, best_fit = [], 0, 0, 0, float("inf")
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, start_epoch, step = state["history"], state["epoch"], state["step"]
        best_epoch, best_fit = state["best_fit_epoch"], state["best_fit_l1"]
        order_rng.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["torch_rng"])
        if gpu and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        if start_epoch == best_epoch:
            save_reader_checkpoint(checkpoint_dir / "best-fit.pt", state)
        print(f"S3 resumed at epoch {start_epoch}, optimizer step {step}.", flush=True)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"S3 on {gpu or device} with {len(subset.samples)} fixed examples and {count:,} trainable parameters.",
          flush=True)

    def record_epoch(epoch, train_l1, seconds, images):
        nonlocal best_epoch, best_fit
        fit_l1 = F.l1_loss(images, subset.images).item()
        if not isfinite(fit_l1):
            raise RuntimeError(f"S3 produced nonfinite reconstructions at epoch {epoch}.")
        if fit_l1 < best_fit:
            best_epoch, best_fit = epoch, fit_l1
        history.append({
            "epoch": epoch, "step": step, "train_l1": train_l1, "fit_l1": fit_l1, "seconds": seconds,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
        })
        _save_epoch(checkpoint_dir, {
            "identity": identity, "config": cfg, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "step": step, "history": history, "best_fit_epoch": best_epoch, "best_fit_l1": best_fit,
            "shuffle_rng": order_rng.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if gpu else None,
        })

    def publish(epoch, images, *, export=False):
        _save_evidence(out_dir, history[-1], subset, images, reader, batch_size, device, export=export)
        _save_curve(out_dir, history)
        report = {
            "s3_status": "pending_visual_review", "identity": identity, "conditioning": CONDITIONING,
            "trainable_parameters": count, "device": str(device), "gpu": gpu, "pytorch": str(torch.__version__),
            "completed_epoch": epoch, "requested_total_epochs": epochs, "preview_every": preview_every,
            "best_fit_epoch": best_epoch, "best_fit_l1": best_fit, "history": history,
            "training_and_fit_seconds": sum(row["seconds"] for row in history),
            "session_elapsed_seconds": perf_counter() - started,
        }
        atomic_json(out_dir / "s3_report.json", report)
        return report

    if state is None:
        epoch_started = perf_counter()
        initial = _fit_images(model, inputs, batch_size)
        record_epoch(0, None, perf_counter() - epoch_started, initial)

    if not manifest_path.exists():
        atomic_json(manifest_path, {"identity": identity, "conditioning": CONDITIONING, "samples": subset.samples})

    if state is None:
        publish(0, initial)
    elif start_epoch == 0 or start_epoch % preview_every == 0 or start_epoch == epochs:
        report = publish(start_epoch, _fit_images(model, inputs, batch_size), export=start_epoch == epochs)
        if start_epoch == epochs:
            return report

    for epoch in range(start_epoch + 1, epochs + 1):
        epoch_started = perf_counter()
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(subset.samples), generator=order_rng).split(batch_size):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.l1_loss(model(*(tensor[indices] for tensor in inputs)), targets[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f"S3 reconstruction loss became nonfinite at epoch {epoch}, step {step}.")
            loss.backward()
            optimizer.step()
            step += 1
            total_loss += loss.item() * indices.numel()
        images = _fit_images(model, inputs, batch_size)
        record_epoch(epoch, total_loss / len(subset.samples), perf_counter() - epoch_started, images)
        print(f"S3 epoch {epoch}/{epochs} · fit L1 {history[-1]['fit_l1']:.5f} · optimizer step {step}", flush=True)
        if epoch % preview_every == 0 or epoch == epochs:
            report = publish(epoch, images, export=epoch == epochs)

    print("S3 budget reached. Review the real and generated grids for recognizable intended words.", flush=True)
    return report
