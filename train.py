"""Joint StyleScript GAN training, recovery, and Colab entry points (SRS 8.2–8.5)."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isfinite
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.loader import IAMWordDataset, WriterEpochSampler, collate_words
from data.smoke_loader import atomic_json, development_split
from models.discriminator import Discriminator, d_loss, g_adv_loss, inspector_metrics
from models.generator import Generator
from models.reader import load_frozen_reader, reader_loss
from models.style_encoder import StyleEncoder
from models.writer_check import load_frozen_writer_check, load_writer_index, writer_loss
from workflow import log_inspector


MODEL_KEYS = ("canvas_h", "canvas_w", "max_len", "num_refs", "emb_dim", "style_dim", "noise_dim",
              "style_groupnorm_groups", "style_leaky_slope")


def file_digest(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_config(cfg):
    return {**{key: cfg[key] for key in MODEL_KEYS},
            "spatial_conditioning": cfg["joint_gan"]["spatial_conditioning"]}


@dataclass
class JointData:
    train: IAMWordDataset
    val: IAMWordDataset
    sampler: WriterEpochSampler
    val_indices: list
    identity: dict
    reader: torch.nn.Module
    writer_check: torch.nn.Module


def _verified_judge(path, report_name, split, audit):
    path = Path(path)
    report = json.loads(path.with_name(report_name).read_text(encoding="utf-8"))
    digest = file_digest(path)
    if report["split_hash"] != split or report["checkpoint_sha256"] != digest or not report["t03_gradient_passed"]:
        raise ValueError(f"Checkpoint, split, or frozen gradient report mismatch for {path}.")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["identity"]["split_hash"], state["identity"]["ink_audit_sha256"], state["epoch"]) != (
        split, audit, report["best_epoch"],
    ):
        raise ValueError(f"Checkpoint audit or selected epoch mismatch for {path}.")
    if report.get("ink_audit_sha256", audit) != audit:
        raise ValueError(f"Report ink audit mismatch for {path}.")
    return digest, report


def prepare_joint_data(root, train_manifest, val_manifest, ink_audit, cfg, reader_checkpoint,
                       writer_checkpoint, *, vocabulary_size=0, device="cpu"):
    """Verify the development split and frozen judges, then build IAM training and validation inputs."""
    paths, split = development_split(train_manifest, val_manifest, cfg)
    audit_bytes = Path(ink_audit).read_bytes()
    audit = json.loads(audit_bytes)
    audit_hash = sha256(audit_bytes).hexdigest()
    if cfg["split_hash"] != split or audit["split_hash"] != split:
        raise ValueError("The GAN config, development split and ink audit must agree.")
    seed = cfg["joint_gan"]["seed"]
    train = IAMWordDataset(paths["train"], "train", cfg, train=True, seed=seed, root=root,
                           invalid_ids=audit["exclusions"]["train"])
    val = IAMWordDataset(paths["val"], "val", cfg, seed=seed, root=root, invalid_ids=audit["exclusions"]["val"])
    m1_index = paths["train"].with_name("training_writer_index.json")
    m3_index = Path(writer_checkpoint).with_name("training_writer_index.json")
    if load_writer_index(m1_index) != train.writer_indices or load_writer_index(m3_index) != train.writer_indices:
        raise ValueError("The Writer Check must use the same class indices as the IAM training loader.")
    reader_sha, reader_report = _verified_judge(reader_checkpoint, "reader_report.json", split, audit_hash)
    writer_sha, writer_report = _verified_judge(writer_checkpoint, "writer_check_report.json", split, audit_hash)
    if not reader_report["validation_cer_passed"] or writer_report["top1_passed"] is not True:
        raise ValueError("Use the validated full Reader and Writer Check reports.")
    reader = load_frozen_reader(reader_checkpoint, device, bind_loss=False)
    writer = load_frozen_writer_check(writer_checkpoint, device, writer_index=m3_index, bind_loss=False)

    if type(vocabulary_size) is not int or vocabulary_size < 0:
        raise ValueError("Vocabulary size must be nonnegative; zero uses the complete vocabulary.")
    vocab = None
    if vocabulary_size:
        val_words = {word.text for word in val.targets}
        counts = Counter(word.text for word in train.targets if word.text in val_words)
        vocab = [text for text in sorted(counts, key=lambda text: (-counts[text], text))[:vocabulary_size]]
        if len(vocab) != vocabulary_size:
            raise ValueError("Insufficient eligible vocabulary shared by the training and validation partitions.")
    allowed = set(vocab or [])
    selected = copy(train)
    selected.target_indices = defaultdict(list)
    for index, word in enumerate(train.targets):
        if not allowed or word.text in allowed:
            selected.target_indices[word.writer].append(index)
    sampler = WriterEpochSampler(selected, cap=cfg["targets_per_writer_epoch"], seed=seed)
    val_indices = [index for index, word in enumerate(val.targets) if not allowed or word.text in allowed]
    # Spread the optional fixed validation cap across writers instead of taking the first manifest rows.
    random.Random(f"{seed}:validation").shuffle(val_indices)
    limit = cfg["joint_gan"]["validation_samples"]
    if type(limit) is not int or limit < 0:
        raise ValueError("Validation sample cap must be a nonnegative integer.")
    val_indices = val_indices[:limit] if limit else val_indices
    val_ids = [val.targets[index].word_id for index in val_indices]
    if not len(sampler) or not val_ids:
        raise ValueError("Both GAN training and validation require eligible samples.")
    identity = {
        "split_hash": split, "ink_audit_sha256": audit_hash, "reader_sha256": reader_sha,
        "writer_check_sha256": writer_sha, "training_writer_index_sha256": file_digest(m1_index),
        "writer_check_index_sha256": file_digest(m3_index), "vocabulary": vocab,
        "validation_count": len(val_ids), "validation_ids_sha256": sha256("\n".join(val_ids).encode()).hexdigest(),
        "training_count_per_epoch": len(sampler),
    }
    return JointData(train, val, sampler, val_indices, identity, reader, writer)


@contextmanager
def evaluating(*models, freeze=False):
    modes = [model.training for model in models]
    parameters = [(param, param.requires_grad) for model in models for param in model.parameters()] if freeze else []
    try:
        for model in models:
            model.eval()
        for param, _ in parameters:
            param.requires_grad_(False)
        yield
    finally:
        for param, flag in parameters:
            param.requires_grad_(flag)
        for model, mode in zip(models, modes):
            model.train(mode)


def gradient_norm(parameters):
    norms = [param.grad.detach().norm() for param in parameters if param.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def check_finite(values):
    if not all(isfinite(value) for value in values):
        raise FloatingPointError("Nonfinite joint loss or gradient. Stop and resume from the last finite checkpoint.")


class JointGAN:
    """One full-precision Inspector update followed by one Generator/Style Encoder update."""

    def __init__(self, cfg, reader, writer_check, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        options = cfg["joint_gan"]
        model_cfg = model_config(cfg)
        self.generator = Generator(model_cfg).to(self.device)
        self.style_encoder = StyleEncoder(model_cfg).to(self.device)
        self.inspector = Discriminator(canvas_h=cfg["canvas_h"], canvas_w=cfg["canvas_w"]).float().to(self.device)
        self.reader = reader.float().to(self.device).eval().requires_grad_(False)
        self.writer_check = writer_check.float().to(self.device).eval().requires_grad_(False)
        for judge in (self.reader, self.writer_check):
            judge.zero_grad(set_to_none=True)
        betas = tuple(options["betas"])
        self.opt_g = torch.optim.Adam([*self.generator.parameters(), *self.style_encoder.parameters()],
                                      lr=options["lr_g"], betas=betas)
        self.opt_d = torch.optim.Adam(self.inspector.parameters(), lr=options["lr_d"], betas=betas)
        self.weights = [options[key] for key in ("lambda_adv", "lambda_style", "lambda_text")]

    def batch_to_device(self, batch):
        refs, real, ids, lengths, mask, labels, keys = batch
        return (refs.to(self.device), real.to(self.device), ids.to(self.device), lengths.cpu(), mask.to(self.device),
                labels.to(self.device) if labels is not None else None, keys)

    def noise(self, count, rng=None):
        # An explicit CPU RNG also makes validation noise independent of the execution device.
        return torch.randn(count, self.cfg["max_len"], self.cfg["noise_dim"],
                           dtype=torch.float32, generator=rng, device="cpu").to(self.device)

    def synthesize(self, batch, noise):
        refs, _, ids, _, mask, _, _ = batch
        return self.generator(ids, mask, self.style_encoder(refs), noise)

    def inspector_step(self, batch, noise):
        self.opt_g.zero_grad(set_to_none=True)
        self.opt_d.zero_grad(set_to_none=True)
        self.inspector.train()
        with torch.no_grad(), evaluating(self.generator, self.style_encoder):
            fake = self.synthesize(batch, noise)
        real = batch[1]
        real_logits, fake_logits = self.inspector(real), self.inspector(fake.detach())
        loss = d_loss(real_logits, fake_logits)
        check_finite([loss.item()])
        loss.backward()
        norm = gradient_norm(self.inspector.parameters())
        check_finite([norm])
        self.opt_d.step()
        # V9.1 monitoring uses post-update logits without advancing spectral-normalization buffers.
        with torch.no_grad(), evaluating(self.inspector):
            real_logits, fake_logits = self.inspector(real), self.inspector(fake)
        check_finite([real_logits.abs().max().item(), fake_logits.abs().max().item()])
        metrics = inspector_metrics(real_logits, fake_logits)
        if metrics["fake_hinge"] < 1e-6:
            metrics.pop("real_to_fake_hinge_ratio")
        metrics.update(real_accuracy=real_logits.ge(0).float().mean().item(),
                       fake_accuracy=fake_logits.lt(0).float().mean().item(),
                       inspector_loss=loss.item(), inspector_grad=norm)
        return metrics, real_logits, fake_logits

    def generator_step(self, batch, noise):
        self.opt_d.zero_grad(set_to_none=True)
        self.opt_g.zero_grad(set_to_none=True)
        self.generator.train()
        self.style_encoder.train()
        _, _, ids, lengths, _, labels, _ = batch
        if labels is None:
            raise ValueError("The Generator update requires IAM training writer indices.")
        with evaluating(self.inspector, freeze=True):
            fake = self.synthesize(batch, noise)
            adv = g_adv_loss(self.inspector(fake))
            style = writer_loss(fake, labels, writer_check=self.writer_check)
            content = reader_loss(fake, ids, lengths, reader=self.reader)
            total = sum(weight * term for weight, term in zip(self.weights, (adv, style, content)))
            values = dict(generator_loss=total.item(), adversarial_loss=adv.item(),
                          style_loss=style.item(), content_loss=content.item())
            check_finite(values.values())
            total.backward()
        values.update(generator_grad=gradient_norm(self.generator.parameters()),
                      text_encoder_grad=gradient_norm(self.generator.text_encoder.parameters()),
                      style_encoder_grad=gradient_norm(self.style_encoder.parameters()))
        check_finite(values.values())
        self.opt_g.step()
        return values

    def step(self, batch, *, writer=None, step=0):
        if batch[5] is None:
            raise ValueError("Joint updates require training data with writer indices.")
        batch = self.batch_to_device(batch)
        noise = self.noise(len(batch[0]))
        inspector, real, fake = self.inspector_step(batch, noise)
        metrics = {**inspector, **self.generator_step(batch, noise)}
        if writer is not None:
            log_inspector(writer, step, real, fake)
            for key, value in metrics.items():
                writer.add_scalar(f"Joint/{key}", value, step)
        return metrics


def atomic_save(path, state):
    path = Path(path)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _rng_state(device):
    np_state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    kind, words, *rest = state["numpy"]
    np.random.set_state((kind, np.asarray(words, dtype="uint32"), *rest))
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _models(gan):
    return {"generator": gan.generator, "style_encoder": gan.style_encoder, "inspector": gan.inspector}


def _warm_start(gan, path, data_identity):
    state = torch.load(path, weights_only=True, map_location="cpu")
    s3 = state["identity"]
    if (
        any(s3[key] != data_identity[key] for key in ("split_hash", "ink_audit_sha256", "reader_sha256"))
        or s3.get("loss_mode") != "balanced-l1"
        or any(model_config(gan.cfg)[key] != value for key, value in s3["model_config"].items())
        or s3["model_config"].get("spatial_conditioning") != "global-residual"
    ):
        raise ValueError("Warm-start requires the matching global-residual S3 experiment and data.")
    gan.generator.load_state_dict(state["model"], strict=True)


def _latest(directory):
    # Epoch files carry complete evaluation and win ties against a recovery file.
    epoch = sorted(directory.glob("epoch-*.pt"))[-1:]
    paths = [directory / "recovery.pt", *epoch]
    return max(((_load(path)["step"], path == paths[-1], path) for path in paths if path.is_file()),
               default=(0, False, None))[2]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_joint_run(checkpoint_dir):
    """Read the most recent saved progress without starting or resuming training."""
    path = _latest(Path(checkpoint_dir))
    if path is None:
        raise FileNotFoundError(f"No joint checkpoint in {checkpoint_dir}.")
    return _load(path)


def inspect_joint_checkpoint(checkpoint_dir, data, folder, *, device="cpu", batch_size=8):
    """Evaluate an epoch or partial recovery checkpoint on its original held-out scope."""
    from evaluation.joint_gan import evaluate_joint

    state = load_joint_run(checkpoint_dir)
    cfg = state["identity"]["config"]
    if state["identity"]["artifacts"] != data.identity:
        raise ValueError("Checkpoint and requested validation artifacts differ.")
    gan = JointGAN(cfg, data.reader, data.writer_check, device)
    for key, model in _models(gan).items():
        model.load_state_dict(state["models"][key], strict=True)
    scores, grids = evaluate_joint(gan, data, batch_size)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    atomic_json(folder / "metrics.json", {"epoch": state["epoch"], "step": state["step"], **scores})
    for key, grid in grids.items():
        grid.save(folder / f"{key}.png")
    return scores


def _run_identity(cfg, data, device, batch_size, warm_start, joint_start):
    return {"schema": 1, "config": cfg, "model_config": model_config(cfg), "artifacts": data.identity,
            "device": {"type": device.type, "torch": str(torch.__version__),
                       "model": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       "threads": torch.get_num_threads() if device.type == "cpu" else None},
            "batch_size": batch_size, "steps_per_epoch": ceil(len(data.sampler) / batch_size),
            "sampler": {"seed": data.sampler.seed, "cap": data.sampler.cap},
            "warm_start_sha256": file_digest(warm_start) if warm_start else None,
            "joint_start_sha256": file_digest(joint_start) if joint_start else None}


def _restore(gan, state, identity):
    if state["identity"] != identity:
        raise ValueError("Joint checkpoint identity differs (config, device, split, data scope or frozen judges).")
    if not 0 <= state["batch_offset"] < identity["steps_per_epoch"] or (
        state["step"] != state["epoch"] * identity["steps_per_epoch"] + state["batch_offset"]
    ):
        raise ValueError("Joint checkpoint epoch, sampler offset and optimizer update counts disagree.")
    if (len(state["history"]) != state["epoch"]
            or (state["history"] and state["history"][-1]["step"] != state["epoch"] * identity["steps_per_epoch"])
            or not 0 <= state["best_epoch"] <= state["epoch"]
            or state["running"]["count"] > state["batch_offset"] * identity["batch_size"]
            or bool(state["running"]["count"]) != bool(state["batch_offset"])):
        raise ValueError("Joint checkpoint history or partial epoch state differs from its counters.")
    for key, model in _models(gan).items():
        model.load_state_dict(state["models"][key], strict=True)
    for name, optimizer in (("g", gan.opt_g), ("d", gan.opt_d)):
        optimizer.load_state_dict(state["optimizers"][name])
        options = identity["config"]["joint_gan"]
        if (
            len(optimizer.state) != sum(len(group["params"]) for group in optimizer.param_groups)
            or any(int(slot["step"]) != state["step"] for slot in optimizer.state.values())
            or any(group["lr"] != options[f"lr_{name}"] or list(group["betas"]) != list(options["betas"])
                   for group in optimizer.param_groups)
        ):
            raise ValueError(f"Checkpoint Adam options or counters disagree for optimizer {name}.")
    _restore_rng(state["rng"], gan.device)


def _run_directories(writable, run_name):
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("Use one directory name for the joint run.")
    root = Path(writable)
    out = root / "outputs" / "m2-t4-joint-gan" / run_name
    checkpoints = root / "checkpoints" / "m2-t4-joint-gan" / run_name
    return out, checkpoints


def run_joint(data, cfg, writable, run_name, *, epochs, stop_after_updates=None, resume=False,
              batch_size=None, workers=0, device="cpu", warm_start=None, recovery_every=None,
              joint_start=None, tensorboard=True):
    """Train to absolute epoch/update caps. Resume a run without repeating completed paired updates."""
    from evaluation.joint_gan import evaluate_joint, publish_validation

    invocation_started = perf_counter()
    batch_size = cfg["batch_size"] if batch_size is None else batch_size
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size)):
        raise ValueError("Epochs and batch size must be positive integers.")
    device = torch.device(device)
    if warm_start and joint_start:
        raise ValueError("Choose either an S3 warm start or a joint phase transfer.")
    options = cfg["joint_gan"]
    interval = options["recovery_every_updates"] if recovery_every is None else recovery_every
    if type(interval) is not int or interval < 1 or type(workers) is not int or workers < 0:
        raise ValueError("Recovery interval must be positive and the worker count nonnegative.")
    out, directory = _run_directories(writable, run_name)
    identity = _run_identity(cfg, data, device, batch_size, warm_start, joint_start)
    maximum = epochs * identity["steps_per_epoch"]
    goal = maximum if stop_after_updates is None else stop_after_updates
    if type(goal) is not int or not 1 <= goal <= maximum:
        raise ValueError(f"Use an absolute update cap in [1, {maximum}] for this epoch budget.")
    state_path = _latest(directory)
    if resume and state_path is None:
        raise FileNotFoundError(f"No recovery or epoch checkpoint for {run_name}.")
    if not resume and any(path.exists() and any(path.iterdir()) for path in (out, directory)):
        raise FileExistsError(f"Run {run_name} already exists. Resume it explicitly or use a new name.")
    if resume and (not (out / "identity.json").is_file() or json.loads((out / "identity.json").read_text()) != identity):
        raise ValueError("The results directory does not describe this checkpoint identity.")
    seed = options["seed"]
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        if hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    gan = JointGAN(cfg, data.reader, data.writer_check, device)
    state = {"identity": identity, "epoch": 0, "batch_offset": 0, "step": 0, "history": [],
             "running": {"count": 0, "metrics": {}, "seconds": 0.0},
             "best_epoch": 0, "best_cer": None, "resume_events": []}
    if resume:
        state = _load(state_path)
        _restore(gan, state, identity)
        if goal <= state["step"]:
            raise ValueError(f"Increase the absolute update target beyond saved update {state['step']}.")
        if state["epoch"] == state["best_epoch"] and state["epoch"] and not state["batch_offset"]:
            # Repair an interruption between publication of the epoch checkpoint and the best alias.
            best = directory / "best-validation.pt"
            if not best.is_file() or _load(best)["step"] < state["step"]:
                atomic_save(best, state)
        state["resume_events"].append({"epoch": state["epoch"], "batch_offset": state["batch_offset"],
                                       "step": state["step"], "checkpoint": state_path.name})
        print(f"Resumed epoch {state['epoch']}, batch offset {state['batch_offset']}, update {state['step']}.")
    elif warm_start:
        _warm_start(gan, warm_start, data.identity)
    elif joint_start:
        source = _load(joint_start)
        source_data = source["identity"]["artifacts"]
        compatible_keys = ("split_hash", "ink_audit_sha256", "reader_sha256",
                           "writer_check_sha256", "training_writer_index_sha256")
        if (source["identity"]["model_config"] != identity["model_config"] or source["step"] < 1
                or any(source_data[key] != data.identity[key] for key in compatible_keys)):
            raise ValueError("The previous joint phase has different models, split, or frozen judges.")
        for key, model in _models(gan).items():
            model.load_state_dict(source["models"][key], strict=True)

    out.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    if not resume:
        atomic_json(out / "identity.json", identity)
    writer = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tensorboard"), purge_step=state["step"] + 1 if resume else None)

    def save(path):
        state.update(models={key: model.state_dict() for key, model in _models(gan).items()},
                     optimizers={"g": gan.opt_g.state_dict(), "d": gan.opt_d.state_dict()}, rng=_rng_state(device))
        atomic_save(path, state)

    try:
        while state["step"] < goal:
            epoch = state["epoch"] + 1
            data.sampler.set_epoch(epoch)
            order = list(data.sampler)
            offset = state["batch_offset"] * batch_size
            loader = DataLoader(data.train, batch_size=batch_size, sampler=order[offset:], collate_fn=collate_words,
                                num_workers=workers, generator=torch.Generator().manual_seed(seed + epoch))
            started = perf_counter()
            for batch in loader:
                step = state["step"] + 1
                metrics = gan.step(batch, writer=writer, step=step)
                check_finite(metrics.values())
                state["step"], state["batch_offset"] = step, state["batch_offset"] + 1
                running = state["running"]
                count = len(batch[0])
                running["count"] += count
                for key, value in metrics.items():
                    if key != "real_to_fake_hinge_ratio":
                        running["metrics"][key] = running["metrics"].get(key, 0.0) + value * count
                running["seconds"] += perf_counter() - started
                if state["batch_offset"] == identity["steps_per_epoch"]:
                    validation_started = perf_counter()
                    scores, grids = evaluate_joint(gan, data, batch_size, workers=workers)
                    validation_seconds = perf_counter() - validation_started
                    improved = state["best_cer"] is None or scores["reader_cer"] < state["best_cer"]
                    if improved:
                        state["best_epoch"], state["best_cer"] = epoch, scores["reader_cer"]
                    state["epoch"], state["batch_offset"] = epoch, 0
                    state["history"].append({"epoch": epoch, "step": step, "seconds": running["seconds"],
                                             "validation_seconds": validation_seconds,
                                             "train": {k: v / running["count"] for k, v in running["metrics"].items()},
                                             "validation": scores})
                    if writer:
                        writer.add_scalar("Runtime/training_seconds_per_epoch", running["seconds"], step)
                        writer.add_scalar("Runtime/validation_seconds", validation_seconds, step)
                    state["running"] = {"count": 0, "metrics": {}, "seconds": 0.0}
                    publish_validation(out, epoch, step, scores, grids, writer)
                    save(directory / f"epoch-{epoch:05d}.pt")
                    if improved:
                        atomic_save(directory / "best-validation.pt", state)
                    for obsolete in sorted(directory.glob("epoch-*.pt"))[:-3]:
                        obsolete.unlink()
                    (directory / "recovery.pt").unlink(missing_ok=True)
                    atomic_json(out / "history.json", state["history"])
                    print(f"Epoch {epoch} | updates {step} | validation Reader CER {scores['reader_cer']:.2%}",
                          flush=True)
                elif step == 1 or step % interval == 0 or step == goal:
                    save(directory / "recovery.pt")
                if step == goal:
                    break
                started = perf_counter()
    finally:
        if writer is not None:
            writer.close()
    report = {key: state[key] for key in ("epoch", "step", "batch_offset", "best_epoch", "best_cer", "resume_events")}
    report.update(output_dir=str(out), checkpoint_dir=str(directory),
                  invocation_seconds=perf_counter() - invocation_started,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    atomic_json(out / "training_report.json", report)
    return report


def main(argv=None):
    """Run the same bounded joint training stage from a shell."""
    import argparse
    from data.loader import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    for flag in ("root", "train-manifest", "val-manifest", "ink-audit", "reader-checkpoint",
                 "writer-checkpoint", "writable", "run"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--vocabulary-size", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--warm-start")
    initialization.add_argument("--joint-start")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    data = prepare_joint_data(args.root, args.train_manifest, args.val_manifest, args.ink_audit,
                              cfg, args.reader_checkpoint, args.writer_checkpoint,
                              device=args.device, vocabulary_size=args.vocabulary_size)
    report = run_joint(data, cfg, args.writable, args.run, epochs=args.epochs, device=args.device,
                       batch_size=args.batch_size, workers=args.workers, resume=args.resume,
                       stop_after_updates=args.stop_after_updates, warm_start=args.warm_start,
                       joint_start=args.joint_start)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
