"""Matched reconstruction of 16 audited crops with two Generator variants."""

from collections import Counter
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
import re

from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from data.smoke_loader import atomic_json
from models.generator import DECODER_COLUMNS, SPATIAL_VARIANTS, Generator
from models.generator_s3 import (
    CONDITIONING, MODEL_KEYS, S3_SAMPLE_COUNT, _balanced_l1, _cache_subset, _fit_images, _gradient_norm,
    _save_evidence, _verify_inputs, reconstruction_metrics,
)
from models.reader import load_frozen_reader, save_reader_checkpoint


def spatial_paths(writable_root, run_name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name):
        raise ValueError("Use a comparison run name with letters, digits, hyphens, or underscores.")
    root = Path(writable_root).resolve()
    paths = tuple(root / kind / "m2-t3-s3-spatial" / run_name for kind in ("outputs", "checkpoints"))
    if any(p.resolve() != p for p in paths):
        raise ValueError("Use separate, non-redirected directories for the spatial comparison.")
    return paths


def baseline_last_conditioned_column(length):
    """Last zero-based output column reachable from valid positions in the SRS baseline."""
    if type(length) is not int or not 1 <= length <= 10:
        raise ValueError("Expected a word length from 1 to 10.")
    # Two Conv1d layers reach through length + 1; interpolation has align_corners=False.
    last = max(j for j in range(DECODER_COLUMNS) if (j + 0.5) * 10 / DECODER_COLUMNS - 0.5 < length + 2)
    # Each width-doubling layer extends the right edge to 2*j+2. The final conv adds one.
    return min(127, 8 * last + 15)


def prepare_spatial_comparison(root, train_manifest, val_manifest, ink_audit, cfg, source_subset):
    """Verify the locked selection against the earlier 200-word fit and the actual crop tensors."""
    if cfg["max_len"] != 10 or (cfg["canvas_h"], cfg["canvas_w"]) != (32, 128):
        raise ValueError("The spatial comparison uses the SRS 10-position, 32 × 128 canvas.")
    dataset, split_hash, audit_hash = _verify_inputs(root, train_manifest, val_manifest, ink_audit, cfg)
    settings = cfg["s3_spatial_comparison"]
    targets = settings["targets"]
    expected = Counter({(length, group): 2 for length in range(2, 6) for group in ("wide", "narrow")})
    if Counter((len(row["intended_word"]), row["cohort"]) for row in targets) != expected:
        raise ValueError("Select two wide and two narrow crops at each length from 2 to 5.")
    if len({row["sample_id"] for row in targets}) != len(targets):
        raise ValueError("Use distinct sample IDs for all 16 crops.")
    raw = Path(source_subset).read_bytes()
    source = json.loads(raw)
    source_rows = {row["sample_id"]: row for row in source["samples"]}
    historical = source["identity"]
    if (len(source["samples"]) != S3_SAMPLE_COUNT or len(source_rows) != S3_SAMPLE_COUNT
            or historical["split_hash"] != split_hash or historical["ink_audit_sha256"] != audit_hash):
        raise ValueError("The source must be the original 200-crop manifest for this verified split and audit.")
    lookup = {word.word_id: i for i, word in enumerate(dataset.targets)}
    indices, samples = [], []
    for target in targets:
        sample_id, text = target["sample_id"], target["intended_word"]
        if sample_id not in lookup or sample_id not in source_rows:
            raise ValueError(f"{sample_id} is missing from the eligible training crops or 200-word manifest.")
        i = lookup[sample_id]
        word = dataset.targets[i]
        original = source_rows[sample_id]
        if word.text != text or original["intended_word"] != text or original["writer_id"] != word.writer:
            raise ValueError(f"The stored training identity for {sample_id} differs from its verified crop.")
        indices.append(i)
        samples.append({**target, "writer_id": word.writer})
    subset = _cache_subset(dataset, cfg, settings["seed"], indices, samples)
    thresholds = {k: cfg["s3_diagnostic"][k] for k in ("ink_threshold", "saturation_threshold")}
    for row, image in zip(samples, subset.images):
        limit = baseline_last_conditioned_column(len(row["intended_word"]))
        ink = image <= thresholds["ink_threshold"]
        fraction = int(ink[..., limit + 1:].sum()) / max(int(ink.sum()), 1)
        if (fraction < 0.10 if row["cohort"] == "wide" else fraction != 0):
            raise ValueError(f"{row['sample_id']} no longer meets its {row['cohort']} cohort ink criterion.")
    identity = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash,
        "source_manifest_sha256": sha256(raw).hexdigest(),
        "source_subset_sha256": historical["subset_sha256"], "subset_sha256": subset.fingerprint(),
        "model_config": {key: cfg[key] for key in MODEL_KEYS}, "thresholds": thresholds,
        "loss_mode": "balanced-l1",
        "training": {k: settings[k] for k in
                     ("seed", "lr", "betas", "batch_size", "milestone_updates", "recovery_every")},
    }
    return subset, identity


def _overlap_summary(total_pixels, target, generated, overlap):
    union = target + generated - overlap
    return {
        "pixels": total_pixels, "target_ink_pixels": target, "generated_ink_pixels": generated,
        "intersection_pixels": overlap, "ink_precision": overlap / generated if generated else None,
        "ink_recall": overlap / target if target else None,
        "ink_iou": overlap / union if union else None,
        "extra_ink_fraction": (generated - overlap) / total_pixels if total_pixels else None,
    }


def spatial_metrics(subset, images, thresholds):
    """Score the area beyond each crop's legacy conditioning limit and pool by cohort."""
    rows, cohorts = [], {}
    for sample, image, real in zip(subset.samples, images, subset.images):
        limit = baseline_last_conditioned_column(len(sample["intended_word"]))
        target = real[..., limit + 1:] <= thresholds["ink_threshold"]
        prediction = image[..., limit + 1:] <= thresholds["ink_threshold"]
        counts = (target.numel(), int(target.sum()), int(prediction.sum()), int((target & prediction).sum()))
        rows.append({
            **sample, "legacy_last_conditioned_column": limit,
            "target_ink_fraction_beyond_limit": counts[1] / max(int((real <= thresholds["ink_threshold"]).sum()), 1),
            "right_region": _overlap_summary(*counts),
        })
        cohorts.setdefault(sample["cohort"], []).append(counts)
    return {
        "cohorts": {group: _overlap_summary(*(sum(column) for column in zip(*counts)))
                    for group, counts in cohorts.items()},
        "samples": rows,
    }


def _shared_weights_sha256(model):
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name != "column_gain":
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _epoch_batches(seed, epoch, count, batch_size):
    # An epoch-indexed shuffle reconstructs the exact order even from a mid-epoch checkpoint.
    generator = torch.Generator().manual_seed((seed + epoch) % 2**64)
    return torch.randperm(count, generator=generator).split(batch_size)


def _run_arm(subset, identity, out_dir, checkpoint_dir, *, variant, target_updates, device, reader):
    identity = {**identity, "variant": variant}
    settings = identity["training"]
    seed, batch_size, milestones = settings["seed"], settings["batch_size"], settings["milestone_updates"]
    torch.manual_seed(seed)
    model = Generator({**identity["model_config"], "spatial_conditioning": variant}).to(device)
    initial_digest = _shared_weights_sha256(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]))
    files = sorted(checkpoint_dir.glob("step-*.pt"))
    state = torch.load(files[-1], map_location="cpu", weights_only=True) if files else None
    inputs = tuple(t.to(device) for t in (subset.ids, subset.masks, subset.styles, subset.noise))
    targets = subset.images.to(device)
    start, measurements = 0, []
    if state is not None:
        start = state["step"]
        if (state["identity"] != identity or state["initial_shared_sha256"] != initial_digest
                or files[-1].name != f"step-{start:05d}.pt"):
            raise ValueError(f"The saved {variant} checkpoint belongs to different inputs or settings.")
        if start > target_updates:
            raise ValueError(f"The {variant} arm is already past update {target_updates}.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if (
            any(group["lr"] != settings["lr"] or list(group["betas"]) != list(settings["betas"])
                for group in optimizer.param_groups)
            or len(optimizer.state) != (len(list(model.parameters())) if start else 0)
            or any(int(slot["step"]) != start for slot in optimizer.state.values())
        ):
            raise ValueError(f"The saved Adam options or counters differ for the {variant} arm.")
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        measurements = state["measurements"]
        print(f"Resumed {variant} at update {start}.", flush=True)
    elif any(path.exists() and any(path.iterdir()) for path in (out_dir, checkpoint_dir)):
        raise ValueError(f"The {variant} arm has artifacts without a usable checkpoint.")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def publish(step):
        folder = out_dir / f"step-{step:05d}"
        complete = folder / "spatial_metrics.json"
        if complete.is_file():
            return
        fit = _fit_images(model, inputs, batch_size)
        entry = {
            "step": step, "variant": variant, "identity": identity,
            "reconstruction": reconstruction_metrics(fit, subset.images, identity["thresholds"]),
            "last_training_batch": measurements[-1] if measurements else None,
        }
        _save_evidence(out_dir, entry, subset, fit, reader, batch_size, device, export=True,
                       snapshot=folder.name, thresholds=identity["thresholds"])
        atomic_json(complete, {**entry, **spatial_metrics(subset, fit, identity["thresholds"])})

    def checkpoint(step):
        save_reader_checkpoint(checkpoint_dir / f"step-{step:05d}.pt", {
            "identity": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "initial_shared_sha256": initial_digest, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "measurements": measurements,
        })
        rolling = [p for p in sorted(checkpoint_dir.glob("step-*.pt")) if int(p.stem[5:]) not in milestones]
        for old in rolling[:-3]:
            old.unlink()
        if step in milestones:
            publish(step)
        print(f"{variant} checkpoint at update {step}/{target_updates}.", flush=True)

    if state is None:
        checkpoint(0)
    elif start in milestones:
        publish(start)
    batches_per_epoch = len(subset.samples) // batch_size
    batches = ()
    for update in range(start, target_updates):
        epoch, batch = divmod(update, batches_per_epoch)
        if update == start or batch == 0:
            batches = _epoch_batches(seed, epoch, len(subset.samples), batch_size)
        indices = batches[batch].to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        generated = model(*(tensor[indices] for tensor in inputs))
        real = targets[indices]
        loss = _balanced_l1(generated, real, identity["thresholds"]["ink_threshold"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite reconstruction at {variant} update {update + 1}.")
        loss.backward()
        step = update + 1
        save = step in milestones or step % settings["recovery_every"] == 0
        if save:
            gradients = {
                "generator": _gradient_norm(model), "output_conv": _gradient_norm(model.decoder[-2]),
                "text_encoder": _gradient_norm(model.text_encoder),
            }
            if model.column_gain is not None:
                gradients["column_gain"] = model.column_gain.grad.norm().item()
            if not all(isfinite(value) for value in gradients.values()):
                raise RuntimeError(f"Nonfinite gradient at {variant} update {step}.")
            measurements.append({
                "step": step, "balanced_l1": loss.item(), "l1": F.l1_loss(generated.detach(), real).item(),
                "gradient_l2": gradients,
            })
        optimizer.step()
        if save:
            checkpoint(step)
    return {
        "completed_updates": target_updates, "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "initial_shared_sha256": initial_digest, "identity": identity, "training_measurements": measurements,
    }


def run_spatial_comparison(root, train_manifest, val_manifest, ink_audit, cfg, writable_root, *,
                           run_name, source_subset, target_updates, resume=False, reader_checkpoint=None,
                           device="cpu"):
    """Run both paired arms through the requested milestone, or resume each from its own state."""
    subset, identity = prepare_spatial_comparison(root, train_manifest, val_manifest, ink_audit, cfg, source_subset)
    settings = identity["training"]
    seed, lr, betas, batch_size = (settings[k] for k in ("seed", "lr", "betas", "batch_size"))
    milestones, recovery_every = settings["milestone_updates"], settings["recovery_every"]
    if (type(seed) is not int or not 0 <= seed < 2**64 or not isfinite(lr) or lr <= 0
            or len(betas) != 2 or not all(0 <= b < 1 for b in betas)
            or type(batch_size) is not int or batch_size < 1 or len(subset.samples) % batch_size
            or type(recovery_every) is not int or recovery_every < 1):
        raise ValueError("Invalid spatial comparison optimizer, batch size, or recovery settings.")
    if (not milestones or milestones[0] != 0
            or any(type(step) is not int or not 0 <= step <= 4000 for step in milestones)
            or milestones != sorted(set(milestones))
            or type(target_updates) is not int or target_updates not in milestones[1:]):
        raise ValueError("Choose an explicit positive milestone within 4,000 updates.")
    device = torch.device(device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    identity.update(device=str(device), gpu=gpu, pytorch=str(torch.__version__),
                    reader_sha256=sha256(Path(reader_checkpoint).read_bytes()).hexdigest()
                    if reader_checkpoint else None)
    out, checkpoints = spatial_paths(writable_root, run_name)
    manifest_path = out / "subset.json"
    manifest = {"identity": identity, "samples": subset.samples, "conditioning": CONDITIONING}
    if resume:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("The saved comparison differs from the verified subset, runtime or settings.")
    else:
        if any(path.exists() and any(path.iterdir()) for path in (out, checkpoints)):
            raise ValueError("Comparison directories already contain artifacts. Resume explicitly or use a new run name.")
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, manifest)
    for variant in SPATIAL_VARIANTS:
        files = sorted((checkpoints / variant).glob("step-*.pt"))
        if files and int(files[-1].stem[5:]) > target_updates:
            raise ValueError(f"The {variant} arm is already beyond the requested milestone.")
    reader = load_frozen_reader(reader_checkpoint, device, bind_loss=False) if reader_checkpoint else None
    reports = {
        variant: _run_arm(subset, identity, out / variant, checkpoints / variant,
                          variant=variant, target_updates=target_updates, device=device, reader=reader)
        for variant in SPATIAL_VARIANTS
    }
    if len({arm["initial_shared_sha256"] for arm in reports.values()}) != 1:
        raise RuntimeError("The arms did not start from matched shared parameters.")
    atomic_json(out / "comparison_report.json", reports)
    return reports


def prepare_blind_review(outputs, step):
    """Create a shuffled review sheet and a separately stored answer key for a completed pair."""
    outputs = Path(outputs)
    manifest = json.loads((outputs / "subset.json").read_text())
    snapshot = f"step-{step:05d}"
    arms = {variant: outputs / variant / snapshot for variant in SPATIAL_VARIANTS}
    if any(not (folder / "spatial_metrics.json").is_file() for folder in arms.values()):
        raise ValueError("Select a saved milestone for both arms.")
    entries = [(variant, row) for variant in arms for row in manifest["samples"]]
    random.Random(f"{manifest['identity']['subset_sha256']}:{step}").shuffle(entries)
    destination = outputs / "blind-review" / snapshot
    destination.mkdir(parents=True, exist_ok=True)
    for first in range(0, len(entries), 16):
        panel = Image.new("L", (264 * 4, 84 * 4), 255)
        draw = ImageDraw.Draw(panel)
        for slot, (variant, row) in enumerate(entries[first:first + 16]):
            x, y = slot % 4 * 264, slot // 4 * 84
            draw.text((x + 4, y + 2), str(first + slot + 1), fill=0)
            with Image.open(arms[variant] / "generated" / f"{row['sample_id']}.png") as crop:
                panel.paste(crop.resize((256, 64), Image.Resampling.NEAREST), (x + 4, y + 16))
        path = destination / f"sheet-{first // 16 + 1:02d}.png"
        if not path.exists():
            panel.save(path)
    for name, header, rows in (
        ("transcriptions.csv", ["number", "transcription", "confidence", "notes"],
         [(i, "", "", "") for i in range(1, len(entries) + 1)]),
        ("answer-key.csv", ["number", "variant", "sample_id", "intended_word", "cohort"],
         [(i, arm, row["sample_id"], row["intended_word"], row["cohort"])
          for i, (arm, row) in enumerate(entries, 1)]),
    ):
        path = destination / name
        if not path.exists():
            with path.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
    return destination
