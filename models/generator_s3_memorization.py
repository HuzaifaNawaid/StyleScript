"""Update-budget S3 diagnostics for fitting individual strokes and testing text conditioning."""

import json
import re
from math import isfinite
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from data.preprocess import to_grayscale
from data.smoke_loader import atomic_json
from models.generator import Generator
from models.generator_s3 import (
    S3Subset, _balanced_l1, _fit_images, _gaussian, _gradient_norm,
    _image_metrics, _save_evidence, _verify_inputs,
)
from models.reader import save_reader_checkpoint
from models.text_encoder import encode_word


MAX_UPDATES = 1000
ARM_SIZES = {"single": 1, "four": 4}
CONDITIONING = "Identical fixed synthetic style and noise across all targets. Equal-length texts share the same mask."


def memorization_paths(writable_root, run_name, arm):
    """Return isolated output and checkpoint directories for an arm."""
    if arm not in ARM_SIZES or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name) is None:
        raise ValueError("Choose single or four and a run name containing only letters, digits, hyphens, or underscores.")
    root = Path(writable_root).resolve()
    paths = tuple(root / kind / "m2-t3-s3-memorization" / run_name / arm
                  for kind in ("outputs", "checkpoints"))
    if any(path.resolve() != path for path in paths):
        raise ValueError("Use regular directories for memorization results and checkpoints.")
    return paths


def prepare_memorization_subset(dataset, cfg, targets, seed):
    """Use explicit reviewed IAM crops, with shared conditioning for both arms."""
    if dataset.train or len(targets) not in (1, 4):
        raise ValueError("Use one or four approved training crops with augmentation disabled.")
    selected_ids = {target["sample_id"] for target in targets}
    labels = {target["intended_word"] for target in targets}
    if len(selected_ids) != len(targets) or len(labels) != len(targets) or len({len(word) for word in labels}) != 1:
        raise ValueError("Choose distinct sample IDs and distinct words of the same character length.")
    lookup = {word.word_id: (i, word) for i, word in enumerate(dataset.targets) if word.word_id in selected_ids}
    samples, images, ids = [], [], []
    for target in targets:
        sample_id = target["sample_id"]
        if sample_id not in lookup:
            raise ValueError(f"{sample_id} is not an eligible training crop after ink exclusions.")
        i, word = lookup[sample_id]
        if word.text != target["intended_word"]:
            raise ValueError(f"{sample_id} has IAM label {word.text!r}, expected {target['intended_word']!r}.")
        image, encoded, _ = dataset.target_item(i)
        samples.append(dict(target, writer_id=word.writer))
        images.append(image)
        ids.append(encoded)

    n = len(samples)
    ids = torch.stack(ids)
    style = _gaussian(seed, "memorization", "style", (cfg["style_dim"],))
    noise = _gaussian(seed, "memorization", "noise", (cfg["max_len"], cfg["noise_dim"]))
    return S3Subset(samples, torch.stack(images), ids, ids.ne(0),
                    style.repeat(n, 1), noise.repeat(n, 1, 1))


@torch.no_grad()
def memorization_metrics(images, targets, diagnostic):
    """Report pixel errors and pooled ink overlap at the configured threshold."""
    metrics = _image_metrics(images, targets, diagnostic)
    threshold = diagnostic["ink_threshold"]
    target_ink, generated_ink = targets <= threshold, images <= threshold
    intersection = (target_ink & generated_ink).sum().item()
    target_count = target_ink.sum().item()
    generated_count = generated_ink.sum().item()
    return {
        **metrics,
        "balanced_l1": _balanced_l1(images, targets, threshold).item(),
        "ink_intersection_pixels": intersection,
        "ink_precision": intersection / max(generated_count, 1),
        "ink_recall": intersection / max(target_count, 1),
        "ink_iou": intersection / max(target_count + generated_count - intersection, 1),
    }


def _inputs(subset, device):
    return tuple(tensor.to(device) for tensor in (subset.ids, subset.masks, subset.styles, subset.noise))


def _training_options(cfg, updates):
    setting = cfg["s3_memorization"]
    budget = setting["updates"] if updates is None else updates
    if type(budget) is not int or not 1 <= budget <= MAX_UPDATES:
        raise ValueError(f"Use a whole-number update budget from 1 through {MAX_UPDATES}.")
    seed, lr = setting["seed"], setting["lr"]
    if type(seed) is not int or not 0 <= seed < 2**64 or not isfinite(lr) or lr <= 0:
        raise ValueError("Use a valid seed and a finite positive learning rate.")
    previews = setting["preview_updates"]
    if any(type(step) is not int or not 1 <= step <= MAX_UPDATES for step in previews):
        raise ValueError("Preview updates must be positive integers within the diagnostic limit.")
    required = {10, 50, 100, 200, 500, 1000}
    return seed, lr, budget, sorted(required | set(previews))


def run_memorization(
    root, train_manifest, val_manifest, ink_audit, cfg, writable_root, *,
    run_name, arm, updates=None, resume=False, device=None,
):
    """Fit a fixed full batch using balanced L1, with one optimizer update per step."""
    seed, lr, budget, preview_updates = _training_options(cfg, updates)
    out_dir, checkpoint_dir = memorization_paths(writable_root, run_name, arm)
    checkpoints = sorted(checkpoint_dir.glob("step-*.pt"))
    if not resume and any(path.exists() and any(path.iterdir()) for path in (out_dir, checkpoint_dir)):
        raise ValueError("This arm already has artifacts. Use another run name or resume explicitly.")
    if resume and not checkpoints:
        raise ValueError("Resuming requires a saved update checkpoint for this arm.")

    dataset, split_hash, audit_hash = _verify_inputs(root, train_manifest, val_manifest, ink_audit, cfg)
    count = ARM_SIZES[arm]
    targets = cfg["s3_memorization"]["targets"][:count]
    if len(targets) != count:
        raise ValueError(f"The {arm} arm requires exactly {count} configured targets.")
    subset = prepare_memorization_subset(dataset, cfg, targets, seed)
    diagnostic = {key: cfg["s3_diagnostic"][key] for key in ("ink_threshold", "saturation_threshold")}
    identity = {
        "arm": arm, "loss_mode": "balanced-l1", "seed": seed, "learning_rate": lr,
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "subset_sha256": subset.fingerprint(),
        "model_config": {key: cfg[key] for key in ("canvas_h", "canvas_w", "max_len", "style_dim", "emb_dim", "noise_dim")},
        "thresholds": diagnostic, "preview_updates": preview_updates,
    }
    subset_path = out_dir / "subset.json"
    prior = torch.load(checkpoints[-1], map_location="cpu", weights_only=True) if resume else None
    if prior is not None:
        if prior["identity"] != identity or json.loads(subset_path.read_text())["identity"] != identity:
            raise ValueError("Checkpoint and results do not match the selected targets and diagnostic settings.")
        if prior["step"] > budget:
            raise ValueError("The update budget is below the latest checkpoint.")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    model = Generator(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model_inputs = _inputs(subset, device)
    real = subset.images.to(device)
    start, history, snapshots = 0, [], []
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if prior is not None:
        model.load_state_dict(prior["model"])
        optimizer.load_state_dict(prior["optimizer"])
        start, history, snapshots = prior["step"], prior["step_metrics"], prior["snapshots"]
        print(f"S3 {arm} resumed at update {start}.", flush=True)
    else:
        atomic_json(subset_path, {"identity": identity, "samples": subset.samples, "conditioning": CONDITIONING})

    def snapshot(step, *, export):
        images = _fit_images(model, model_inputs, count)
        entry = {"step": step, "reconstruction": memorization_metrics(images, subset.images, diagnostic)}
        snapshots.append(entry)
        _save_evidence(out_dir, entry, subset, images, None, count, device,
                       export=export, snapshot=f"step-{step:05d}")
        save_reader_checkpoint(checkpoint_dir / f"step-{step:05d}.pt", {
            "identity": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "subset": vars(subset), "step_metrics": history, "snapshots": snapshots,
        })
        atomic_json(out_dir / "step_metrics.json", history)
        print(f"S3 {arm} update {step}/{budget} · ink IoU {entry['reconstruction']['ink_iou']:.4f}", flush=True)

    if prior is None:
        snapshot(0, export=False)
    for step in range(start + 1, budget + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        generated = model(*model_inputs)
        loss = _balanced_l1(generated, real, diagnostic["ink_threshold"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite balanced L1 at update {step}.")
        loss.backward()
        norms = {"generator": _gradient_norm(model), "output_conv": _gradient_norm(model.decoder[-2]),
                 "text_encoder": _gradient_norm(model.text_encoder)}
        if not all(isfinite(norm) for norm in norms.values()):
            raise RuntimeError(f"Nonfinite gradient norm at update {step}.")
        history.append({"step": step, "before_update": memorization_metrics(generated, real, diagnostic),
                        "gradient_l2_before_update": norms})
        optimizer.step()
        if step in preview_updates or step == budget:
            snapshot(step, export=step == budget)

    report = {
        "s3_status": "diagnostic_only", "identity": identity, "conditioning": CONDITIONING,
        "completed_updates": budget, "samples": subset.samples, "snapshots": snapshots,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "device": str(device),
    }
    atomic_json(out_dir / "memorization_report.json", report)
    return report


@torch.inference_mode()
def inspect_memorization(out_dir, checkpoint_dir, probe_word, *, step=None, capture_decoder=False, device="cpu"):
    """Score text-only changes and optionally capture decoder activations without training."""
    out_dir, checkpoint_dir = Path(out_dir), Path(checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("step-*.pt"))
    if not checkpoints:
        raise ValueError("No memorization checkpoint is available.")
    path = checkpoints[-1] if step is None else checkpoint_dir / f"step-{step:05d}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if json.loads((out_dir / "subset.json").read_text())["identity"] != identity:
        raise ValueError("This checkpoint belongs to a different memorization run.")
    cfg = identity["model_config"]
    subset = S3Subset(**saved["subset"])
    words = [sample["intended_word"] for sample in subset.samples]
    probe_ids, length, probe_mask = encode_word(probe_word, cfg)
    if length != len(words[0]) or probe_word in words:
        raise ValueError("Use a different probe word of the same character length as the training words.")
    model = Generator(cfg).to(device).eval()
    model.load_state_dict(saved["model"])
    ids, masks, style, noise = _inputs(subset, device)
    variants = words + [probe_word]
    count = len(variants)
    # Identical style, noise and same-length mask leave IDs as the only varying input.
    inputs = (
        torch.cat((ids, probe_ids.unsqueeze(0).to(device))),
        probe_mask.unsqueeze(0).to(device).expand(count, -1),
        style[:1].expand(count, -1), noise[:1].expand(count, -1, -1),
    )
    probe_name = f"text-probe-{probe_word}" + ("-decoder" if capture_decoder else "")
    folder = out_dir / f"step-{saved['step']:05d}" / probe_name
    folder.mkdir(exist_ok=True)

    activations, hooks = {}, []
    if capture_decoder:
        def capture(name):
            def record(_layer, _inputs, output):
                activations[name] = output.cpu()
            return record

        for i, layer in enumerate(model.decoder):
            if isinstance(layer, torch.nn.ReLU):
                hooks.append(layer.register_forward_hook(capture(f"decoder_relu_{i}")))
        hooks.append(model.decoder[-2].register_forward_hook(capture("pre_tanh")))
    try:
        images = model(*inputs).cpu()
    finally:
        for hook in hooks:
            hook.remove()

    distances = (images[:, None] - images[None, :]).abs().mean(dim=(2, 3, 4))
    fit = [[memorization_metrics(image, target, identity["thresholds"])
            for target in subset.images] for image in images]
    report = {
        "checkpoint_step": saved["step"], "generated_text": variants, "target_text": words,
        "pairwise_generated_l1": distances.tolist(), "generated_to_target_metrics": fit,
        "interpretation": "Style, noise, and mask are fixed. Differences show sensitivity to IDs. Review shape and text visually.",
    }
    if capture_decoder:
        stats = {
            name: {"shape": list(values.shape), "min": values.min().item(), "max": values.max().item(),
                   "rms": values.square().mean().sqrt().item(), "zero_fraction": values.eq(0).float().mean().item(),
                   "mean_spatial_std": values.flatten(2).std(dim=-1, unbiased=False).mean().item()}
            for name, values in activations.items()
        }
        stats["pre_tanh"]["output_saturation_fraction"] = activations["pre_tanh"].tanh().abs().ge(
            identity["thresholds"]["saturation_threshold"]
        ).float().mean().item()
        atomic_json(folder / "decoder-feature-stats.json", stats)
        save_reader_checkpoint(folder / "decoder-activations.pt", activations)
    panel = Image.new("L", (272, 88 * count), 255)
    draw = ImageDraw.Draw(panel)
    for index, (text, image) in enumerate(zip(variants, images)):
        top = 88 * index
        draw.text((8, top + 3), text if index < len(words) else f"{text} (unseen probe)", fill=0)
        panel.paste(to_grayscale(image).resize((256, 64), Image.Resampling.NEAREST), (8, top + 20))
    panel.save(folder / "text-probe.png")
    atomic_json(folder / "text-probe.json", report)
    return report
