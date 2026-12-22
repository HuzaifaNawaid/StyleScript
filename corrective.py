"""Bounded reconstruction-led correction and reviewed continuation for StyleScript."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import csv
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch

from data.loader import collate_words
from data.smoke_loader import atomic_json
from evaluation.joint_gan import _conditioning_evidence, _decode, _grid
from evaluation.metrics import edit_distance, normalize
from models.discriminator import g_adv_loss
from models.generator import Generator, load_generator
from models.generator_s3 import _balanced_l1
from models.reader import reader_loss
from models.style_encoder import load_style_encoder
from models.writer_check import writer_loss
from train import JointGAN, _models, atomic_save, check_finite, evaluating, file_digest, model_config


SEED = 50
BATCH_SIZE = 32
VOCABULARY = ("the", "of", "to", "and", "a", "in", "was", "that", "is", "he", "for", "be")
CAPS = {"a-gan": 60, "b-reconstruction": 60, "b0-reconstruction": 40, "b1-adversarial": 40}
OBJECTIVES = ("reconstruction", "adversarial", "style", "content")


def checked_device(name):
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Select cpu or cuda.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a Colab GPU runtime or set DEVICE = 'cpu'.")
    return device


def verify_s3(path, cfg, data_identity, expected_sha256, *, expected_epoch=842):
    """Read the actual best-validation S3 checkpoint on CPU and strictly verify its Generator."""
    path = Path(path)
    digest = file_digest(path)
    if digest != expected_sha256:
        raise ValueError(f"S3 checkpoint SHA-256 differs from the expected Drive file: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    expected_config = model_config(cfg)
    keys = {"canvas_h", "canvas_w", "max_len", "emb_dim", "style_dim", "noise_dim", "spatial_conditioning"}
    history = state["history"]
    last = history[-1]
    if (
        {key: expected_config[key] for key in keys} != identity["model_config"]
        or expected_config["spatial_conditioning"] != "global-residual"
        or identity["loss_mode"] != "balanced-l1"
        or identity["seed"] != 45
        or any(identity[key] != data_identity[key] for key in ("split_hash", "ink_audit_sha256", "reader_sha256"))
        or state["epoch"] != expected_epoch or state["best_validation_epoch"] != expected_epoch
        or state["step"] != expected_epoch * identity["steps_per_epoch"]
        or (last["epoch"], last["step"]) != (state["epoch"], state["step"])
        or not isfinite(last["validation_l1"])
        or last["validation_l1"] != state["best_validation_l1"]
        or last["validation_l1"] != min(row["validation_l1"] for row in history)
    ):
        raise ValueError("Use the selected global-residual, balanced-L1 S3 best-validation checkpoint for this split.")
    with torch.random.fork_rng(devices=[]):
        model = Generator(expected_config)
        model.load_state_dict(state["model"], strict=True)
    if any(not tensor.isfinite().all() for tensor in model.state_dict().values()):
        raise ValueError("The S3 Generator contains nonfinite weights.")
    return state["model"], {"sha256": digest, "epoch": state["epoch"], "step": state["step"],
                            "validation_l1": state["best_validation_l1"]}


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_once(path, value):
    if path.exists():
        if _json(path) != value:
            raise ValueError(f"Recorded configuration or evidence differs: {path}")
    else:
        atomic_json(path, value)


@dataclass
class Pilot:
    batch: tuple
    truths: list
    writers: list


def select_pilot(data, *, per_word=2):
    """Select held-out targets, favoring new writers and distinct writers for each word."""
    candidates = defaultdict(list)
    for index in data.val_indices:
        candidates[data.val.targets[index].text].append(index)
    usage, selected = Counter(), []
    for text in data.identity["vocabulary"]:
        used = set()
        for _ in range(per_word):
            choices = [i for i in candidates[text] if data.val.targets[i].writer not in used]
            if not choices:
                raise ValueError(f"Need {per_word} held-out writers for {text!r}.")
            index = min(choices, key=lambda i: usage[data.val.targets[i].writer])
            writer = data.val.targets[index].writer
            usage[writer] += 1
            used.add(writer)
            selected.append(index)
    batch = collate_words([data.val[index] for index in selected])
    return Pilot(batch, [data.val.targets[i].text for i in selected],
                 [data.val.targets[i].writer for i in selected])


def _geometry(images, real):
    # This catches gross collapse only. It never counts as human readability evidence.
    dark = images < 0
    truth = real < 0
    per_image = dark.flatten(1).sum(1)
    expected = truth.flatten(1).sum(1)
    left = dark[..., :32].flatten(1).sum(1)
    real_left = truth[..., :32].flatten(1).sum(1)
    ratio = per_image / expected.clamp_min(1)
    concentration = left / per_image.clamp_min(1)
    collapsed = (ratio < 0.10) | ((ratio < 0.30) & (concentration >= 0.95)
                                    & (real_left / expected.clamp_min(1) < 0.75))
    return {
        "collapsed": int(collapsed.sum()), "samples": len(images),
        "ink_fraction": dark.float().mean().item(), "real_ink_fraction": truth.float().mean().item(),
        "left_ink_share": left.sum().item() / max(1, per_image.sum().item()),
        "real_left_ink_share": real_left.sum().item() / max(1, expected.sum().item()),
        "saturation": images.abs().ge(0.99).float().mean().item(),
    }


def _persistently_collapsed(folder, step, metrics, *, final):
    def failed(values):
        return values["collapsed"] >= ceil(0.90 * values["samples"])

    if not failed(metrics):
        return False
    previous = sorted(path for path in folder.glob("update-*/metrics.json")
                      if int(path.parent.name.removeprefix("update-")) < step)
    return final or bool(previous and failed(_json(previous[-1])))


def _write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def publish_blind(folder, candidates, pilot, *, checkpoint_hashes, seed=SEED):
    """Publish a label-free grid and response form with a separate operator-only key."""
    folder = Path(folder)
    rows = [(kind, index, image) for kind, images in candidates.items() for index, image in enumerate(images)]
    random.Random(seed).shuffle(rows)
    key, tiles = [], []
    for j, (kind, index, image) in enumerate(rows, start=1):
        code = f"W{j:03d}"
        key.append({"item_id": code, "arm": kind, "label": pilot.truths[index]})
        tiles.append((code, (image,)))
    if (folder / "private" / "key.json").exists():
        _write_once(folder / "private" / "key.json", {"items": key, "checkpoints": checkpoint_hashes})
        return
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as directory:
        temp = Path(directory)
        for start in range(0, len(tiles), 24):
            group = tiles[start:start + 24]
            _grid(group, ["Word ID"]).save(temp / f"words-{start // 24 + 1:02d}.png")
        _write_csv(temp / "responses-template.csv", ("item_id", "transcription", "strokes_ok"),
                   ({"item_id": row["item_id"]} for row in key))
        for path in sorted(temp.iterdir()):
            path.replace(folder / path.name)
    (folder / "private").mkdir(exist_ok=True)
    atomic_json(folder / "private" / "key.json", {"items": key, "checkpoints": checkpoint_hashes})


def score_review(folder, submissions, *, minimum=18):
    """Require two complete independent transcriptions, usable real controls and visible strokes."""
    folder = Path(folder)
    key = _json(folder / "private" / "key.json")
    item_ids = {row["item_id"] for row in key["items"]}
    submissions = [Path(path) for path in submissions]
    if len(submissions) != 2 or len({path.resolve() for path in submissions}) != 2:
        raise ValueError("Use two separate blind review CSVs.")
    scores = []
    for path in submissions:
        rows = _read_csv(path)
        answers = {row["item_id"]: row for row in rows}
        if (
            len(rows) != len(item_ids) or answers.keys() != item_ids
            or any(row.get("strokes_ok", "").strip().lower() not in {"yes", "no"}
                   or not row.get("transcription", "").strip() for row in rows)
        ):
            raise ValueError(f"{path} must answer every row. Use '?' for unreadable and yes/no for strokes_ok.")
        counts = defaultdict(Counter)
        for item in key["items"]:
            answer = answers[item["item_id"]]
            group = counts[item["arm"]]
            group["exact"] += normalize(answer["transcription"]) == item["label"]
            group["strokes"] += answer["strokes_ok"].strip().lower() == "yes"
        scores.append({kind: dict(values) for kind, values in counts.items()})
    usable = all(min(rater["real"]["exact"], rater["real"]["strokes"]) >= minimum for rater in scores)
    passed = [arm for arm in key["checkpoints"] if usable and
              all(min(rater[arm]["exact"], rater[arm]["strokes"]) >= minimum for rater in scores)]
    verdict = {"review_key_sha256": _fingerprint(key), "review_csv_sha256": [file_digest(p) for p in submissions],
               "real_controls_passed": usable, "passed": passed, "scores": scores}
    _write_once(folder / "private" / "verdict.json", verdict)
    return verdict


def _objective(gan, name, fake, batch):
    _, real, ids, lengths, _, labels, _ = batch
    if name == "reconstruction":
        return _balanced_l1(fake, real, 0.5)
    if name == "adversarial":
        return g_adv_loss(gan.inspector(fake))
    if name == "style":
        return writer_loss(fake, labels, writer_check=gan.writer_check)
    return reader_loss(fake, ids, lengths, reader=gan.reader)


def _gradient_size(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
    return torch.stack([grad.detach().norm() for grad in gradients]).norm().item()


def calibrate_objective(gan, batch, noise, objective):
    """Limit a newly introduced loss to half the reconstruction gradient at stage entry."""
    caps = {"adversarial": 0.10, "style": 0.05, "content": 0.25}
    with evaluating(gan.inspector, gan.style_encoder, gan.generator, freeze=False):
        fake = gan.synthesize(batch, noise)
        parameters = tuple(gan.generator.parameters())
        base = _gradient_size(_objective(gan, "reconstruction", fake, batch), parameters)
        added = _gradient_size(_objective(gan, objective, fake, batch), parameters)
    check_finite((base, added))
    weight = min(caps[objective], 0.5 * base / max(added, 1e-8))
    if base <= 0 or added <= 0 or weight <= 0:
        raise ValueError(f"Cannot calibrate {objective}: reconstruction and new-objective gradients must be nonzero.")
    return {"objective": objective, "weight": weight, "reconstruction_grad": base, "introduced_grad": added}


def train_update(gan, batch, noise, weights):
    """One Generator update, with an Inspector update only when adversarial loss is active."""
    metrics = {}
    if weights.get("adversarial", 0) > 0:
        metrics, _, _ = gan.inspector_step(batch, noise)
    gan.opt_g.zero_grad(set_to_none=True)
    gan.opt_d.zero_grad(set_to_none=True)
    gan.generator.train()
    gan.style_encoder.train()
    with evaluating(gan.inspector, freeze=True):
        fake = gan.synthesize(batch, noise)
        terms = {name: _objective(gan, name, fake, batch) for name, weight in weights.items() if weight > 0}
        total = sum(term * weights[name] for name, term in terms.items())
        metrics.update({f"{name}_loss": value.item() for name, value in terms.items()}, total_loss=total.item())
        check_finite(metrics.values())
        total.backward()
    for model in (gan.generator, gan.style_encoder):
        if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite Generator or Style Encoder gradients.")
    gan.opt_g.step()
    return metrics


class CorrectionRun:
    """Checkpointed correction stages using separate output, checkpoint and budget directories."""

    def __init__(self, data, cfg, root, name, s3_checkpoint, s3_sha256, baseline_checkpoint, baseline_sha256,
                 *, device="cpu"):
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Use a new single-directory correction run name.")
        self.data, self.cfg, self.device = data, cfg, checked_device(device)
        options = cfg["joint_gan"]
        if (tuple(data.identity["vocabulary"] or ()) != VOCABULARY
                or options["seed"] != SEED or cfg["batch_size"] != BATCH_SIZE
                or options["lr_g"] != 0.0002 or options["lr_d"] != 0.0002
                or list(options["betas"]) != [0.5, 0.999]
                or any(options[key] != 1 for key in ("lambda_adv", "lambda_style", "lambda_text"))):
            raise ValueError("Use the audited P3 vocabulary and original seed, batch size, learning rates, betas and objective weights.")
        self.pilot = select_pilot(data)
        self.out = Path(root) / "outputs" / "m2-t4-correction" / name
        self.checkpoints = Path(root) / "checkpoints" / "m2-t4-correction" / name
        weights, origin = verify_s3(s3_checkpoint, cfg, data.identity, s3_sha256)
        if file_digest(baseline_checkpoint) != baseline_sha256:
            raise ValueError("The epoch-19 blind control digest differs.")
        baseline = _load(baseline_checkpoint)
        if (baseline["epoch"], baseline["step"]) != (19, 5320) or (
            baseline["identity"]["artifacts"] != data.identity
            or baseline["identity"]["model_config"] != model_config(cfg)
        ):
            raise ValueError("Use the archived epoch-19 P3 validation checkpoint as the blind control.")
        self.identity = {"schema": 1, "config": cfg, "model_config": model_config(cfg), "artifacts": data.identity,
                         "s3": origin, "control_sha256": baseline_sha256,
                         "pilot_ids": [list((target, list(refs))) for target, refs in self.pilot.batch[-1]]}
        self.out.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        _write_once(self.out / "identity.json", self.identity)
        if not (self.checkpoints / "initial.pt").is_file():
            with torch.random.fork_rng(devices=[]):
                # Seed CPU initialization only. Data order and per-update noise have independent seeds.
                torch.random.default_generator.manual_seed(SEED)
                gan = JointGAN(cfg, data.reader, data.writer_check, "cpu")
                gan.generator.load_state_dict(weights)
            atomic_save(self.checkpoints / "initial.pt", {
                "identity": self.identity, "models": {key: model.state_dict() for key, model in _models(gan).items()},
                "optimizers": {"g": gan.opt_g.state_dict(), "d": gan.opt_d.state_dict()},
                "step": 0, "cursor": 0, "stage": "initial", "weights": {}, "d_updates": 0,
            })
        self.control_models = {key: baseline["models"][key] for key in ("generator", "style_encoder")}
        self.orders = {}
        self.gan = None

    def path(self, stage):
        return self.checkpoints / stage / "recovery.pt"

    def budget(self):
        return {stage: self._spent(self.out / stage) for stage in CAPS}

    @staticmethod
    def _spent(folder):
        path = folder / "budget.json"
        return _json(path)["reserved_updates"] if path.is_file() else 0

    def _batch(self, cursor):
        steps = ceil(len(self.data.sampler) / BATCH_SIZE)
        epoch, offset = divmod(cursor, steps)
        if epoch not in self.orders:
            self.data.sampler.set_epoch(epoch + 1)
            self.orders = {epoch: list(self.data.sampler)}
        keys = self.orders[epoch][offset * BATCH_SIZE:(offset + 1) * BATCH_SIZE]
        return collate_words([self.data.train[key] for key in keys])

    def _noise(self, gan, cursor, size):
        return gan.noise(size, torch.Generator().manual_seed(SEED * 1_000_000 + cursor))

    @torch.inference_mode()
    def render(self, models, *, conditioning=True):
        refs, real, ids, _, masks, _, _ = self.pilot.batch
        model_cfg = model_config(self.cfg)
        with torch.random.fork_rng(devices=[]):
            encoder = load_style_encoder(models["style_encoder"], model_cfg, "cpu")
            generator = load_generator(models["generator"], model_cfg, "cpu")
        noise = torch.randn((len(real), self.cfg["max_len"], self.cfg["noise_dim"]),
                            generator=torch.Generator().manual_seed(SEED))
        fake = torch.cat([generator(ids[i:i+4], masks[i:i+4], encoder(refs[i:i+4]), noise[i:i+4])
                          for i in range(0, len(real), 4)])
        check_finite([fake.abs().max().item()])
        stats = _geometry(fake, real)
        reader = self.data.reader.cpu()
        predictions = _decode(reader, fake)
        stats["reader_cer"] = (sum(edit_distance(a, b) for a, b in zip(self.pilot.truths, predictions))
                               / sum(map(len, self.pilot.truths)))
        grids = {"comparison": _grid(
            [(f"{text} / {prediction or '(blank)'}", (r, f))
             for text, prediction, r, f in zip(self.pilot.truths, predictions, real, fake)], ["Real", "Generated"]
        )}
        if conditioning:
            # Evaluate on CPU with the same ten seeds and fixed text for two held-out references.
            interface = SimpleNamespace(cfg=self.cfg, device=torch.device("cpu"), generator=generator,
                                        style_encoder=encoder, reader=reader,
                                        noise=lambda size, rng: torch.randn(
                                            size, self.cfg["max_len"], self.cfg["noise_dim"], generator=rng))
            examples = {}
            for text, reference in zip(self.pilot.truths, refs):
                examples.setdefault(text, reference)
            first, second = 0, next(i for i, writer in enumerate(self.pilot.writers)
                                    if writer != self.pilot.writers[0])
            evidence, images = _conditioning_evidence(interface, dict(list(examples.items())[:10]),
                                                       [refs[first], refs[second]],
                                                       [self.pilot.writers[first], self.pilot.writers[second]])
            stats.update(evidence)
            grids.update(images)
        return fake, stats, grids

    def snapshot(self, stage, step, models, *, conditioning=True):
        folder = self.out / stage / f"update-{step:05d}"
        if (folder / "metrics.json").is_file():
            return _json(folder / "metrics.json")
        _, metrics, grids = self.render(models, conditioning=conditioning)
        folder.mkdir(parents=True, exist_ok=True)
        for name, image in grids.items():
            image.save(folder / f"{name}.png")
        atomic_json(folder / "metrics.json", metrics)
        return metrics

    def preflight(self):
        """Write the fixed update-zero visual review without running an optimizer."""
        initial = _load(self.checkpoints / "initial.pt")
        if initial["identity"] != self.identity:
            raise ValueError("Initial checkpoint belongs to another experiment.")
        return self.snapshot("update-zero", 0, initial["models"])

    def review_pack(self, name, stages):
        outputs = {"real": self.pilot.batch[1], "epoch19-control": self.render(self.control_models, conditioning=False)[0]}
        hashes = {}
        for stage in stages:
            status = self.status(stage)
            if status["status"] == "complete":
                path = self.path(stage)
                outputs[stage] = self.render(_load(path)["models"], conditioning=False)[0]
                hashes[stage] = file_digest(path)
        if not hashes:
            print("No completed stage is eligible for blind review.")
            return None
        folder = self.out / "reviews" / name
        publish_blind(folder, outputs, self.pilot, checkpoint_hashes=hashes)
        return folder

    def status(self, stage):
        path = self.out / stage / "status.json"
        return _json(path) if path.is_file() else {"status": "pending"}

    def _approved(self, stage, review):
        directory = self.out / "reviews" / review / "private"
        key = _json(directory / "key.json")
        verdict = _json(directory / "verdict.json")
        checkpoint = self.path(stage)
        if (stage not in verdict["passed"] or verdict["review_key_sha256"] != _fingerprint(key)
                or file_digest(checkpoint) != key["checkpoints"][stage]):
            raise ValueError(f"{stage} requires a passing two-reviewer result for its exact checkpoint.")
        return checkpoint

    def diagnostics(self, *, fork=False):
        if not (self.out / "update-zero/update-00000/metrics.json").is_file():
            raise ValueError("Generate and inspect the CPU update-zero review before training.")
        if fork:
            parent = self._approved("b-reconstruction", "primary")
            self._run("b0-reconstruction", parent, {"reconstruction": 1.0}, 40)
            self._run("b1-adversarial", parent, {"reconstruction": 1.0}, 40, add="adversarial")
            return self.review_pack("forks", ("b0-reconstruction", "b1-adversarial"))
        parent = self.checkpoints / "initial.pt"
        self._run("a-gan", parent, {"adversarial": 1.0, "style": 1.0, "content": 1.0}, 60)
        self._run("b-reconstruction", parent, {"reconstruction": 1.0}, 60)
        return self.review_pack("primary", ("a-gan", "b-reconstruction"))

    def continue_training(self, name, parent_stage, parent_review, *, updates=60, add=None,
                          reconstruction_only=False):
        if not name or not name.startswith("continue-") or Path(name).name != name:
            raise ValueError("Use a new continuation name beginning with continue-.")
        if type(updates) is not int or not 1 <= updates <= ceil(len(self.data.sampler) / BATCH_SIZE):
            raise ValueError("Use a bounded continuation stage of at most one sampler epoch.")
        parent = self._approved(parent_stage, parent_review)
        weights = _load(parent)["weights"]
        if reconstruction_only:
            if add is not None:
                raise ValueError("A reconstruction-only stage cannot introduce another objective.")
            weights = {"reconstruction": 1.0}
        if not weights.get("reconstruction"):
            raise ValueError("Use a reviewed reconstruction-led parent or explicitly start a reconstruction-only stage.")
        if add is not None and (add not in OBJECTIVES[1:] or weights.get(add)
                                or add in {"style", "content"} and not weights.get("adversarial")):
            raise ValueError("Introduce only one new objective, with reviewed adversarial training before style or content.")
        self._run(name, parent, weights, updates, add=add)
        return self.review_pack(name, (name,))

    def export(self, stage, review, destination):
        from infer import export_inference
        return export_inference(self._approved(stage, review), destination)

    def _run(self, stage, parent_path, starting_weights, limit, *, add=None):
        folder = self.out / stage
        path = self.path(stage)
        if stage in CAPS and limit != CAPS[stage]:
            raise ValueError("Incorrect diagnostic stage budget.")
        spec = {"parent_sha256": file_digest(parent_path), "requested_weights": starting_weights, "add": add,
                "limit": limit, "device": str(self.device), "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None}
        folder.mkdir(exist_ok=True)
        path.parent.mkdir(exist_ok=True)
        _write_once(folder / "stage.json", spec)
        if self.status(stage)["status"] != "pending":
            print(f"{stage} already finished. Reusing its saved result.", flush=True)
            return
        self._train_stage(stage, parent_path, path, folder, spec)

    def _train_stage(self, stage, parent_path, path, folder, spec):
        if self.gan is None:
            if self.device.type == "cuda":
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                if hasattr(torch.backends.cudnn, "conv"):
                    torch.backends.cuda.matmul.fp32_precision = "ieee"
                    torch.backends.cudnn.conv.fp32_precision = "ieee"
                else:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
            self.gan = JointGAN(self.cfg, self.data.reader, self.data.writer_check, self.device)
        gan = self.gan
        # A CPU snapshot can move the shared frozen Reader. Restore its training-stage placement.
        gan.reader.to(self.device)
        parent = _load(parent_path)
        saved = _load(path) if path.exists() else parent
        if saved["identity"] != self.identity or (path.exists() and saved["spec"] != spec):
            raise ValueError("The saved checkpoint belongs to a different correction stage.")
        for name, model in _models(gan).items():
            model.load_state_dict(saved["models"][name])
        gan.opt_g.load_state_dict(saved["optimizers"]["g"])
        gan.opt_d.load_state_dict(saved["optimizers"]["d"])
        cursor = saved["cursor"]
        step = saved["stage_updates"] if path.exists() else 0
        d_updates = saved["d_updates"]
        charged = self._spent(folder)
        if (step > charged or charged > spec["limit"] or cursor != parent["cursor"] + step
                or saved["step"] != cursor or any(int(slot["step"]) != total
                    for optimizer, total in ((gan.opt_g, cursor), (gan.opt_d, d_updates))
                    for slot in optimizer.state.values())):
            raise ValueError("Checkpoint, sampler cursor, optimizer or budget counters disagree.")
        weights = saved["weights"].copy() if path.exists() else spec["requested_weights"].copy()
        calibration = saved.get("calibration") if path.exists() else None
        if spec["add"] and calibration is None:
            batch = gan.batch_to_device(self._batch(cursor))
            calibration = calibrate_objective(gan, batch, self._noise(gan, cursor, len(batch[0])), spec["add"])
            weights[spec["add"]] = calibration["weight"]
        recorded = saved.get("metrics", []) if path.exists() else []
        limit = spec["limit"]
        print(f"{stage}: {step} saved updates, {charged}/{limit} reserved, weights {weights}", flush=True)
        started, attempted = perf_counter(), 0
        condition = None
        if step:
            recovered = self.snapshot(stage, step, saved["models"], conditioning=charged >= limit)
            gan.reader.to(self.device)
            if stage in CAPS and _persistently_collapsed(folder, step, recovered, final=charged >= limit):
                condition = "collapsed"
        while charged < limit and condition is None:
            block = min(20, limit - charged)
            last_saved_step = step
            # A disconnected session may have executed any part of this block. Its reservation
            # remains spent, so physical optimizer rounds cannot exceed the diagnostic caps.
            charged += block
            atomic_json(folder / "budget.json", {"reserved_updates": charged})
            for index in range(block):
                try:
                    batch = gan.batch_to_device(self._batch(cursor))
                    metrics = train_update(gan, batch, self._noise(gan, cursor, len(batch[0])), weights)
                except FloatingPointError as error:
                    atomic_json(folder / "status.json", {"status": "nonfinite", "saved_updates": last_saved_step,
                                                          "reserved_updates": charged, "error": str(error)})
                    print(f"{stage} stopped: {error}", flush=True)
                    return
                step += 1
                cursor += 1
                attempted += 1
                d_updates += int(weights.get("adversarial", 0) > 0)
                recorded.append({"stage_update": step, "cursor": cursor, **metrics})
                if step % 5 == 0 or step == 1:
                    remaining = (limit - charged + block - (index + 1)) * (perf_counter() - started) / attempted
                    print(f"  {stage} update {step} | loss {metrics['total_loss']:.4f} | ~{remaining:.0f}s left",
                          flush=True)
            state = {"identity": self.identity, "spec": spec, "stage": stage, "step": cursor, "cursor": cursor,
                     "stage_updates": step, "d_updates": d_updates, "weights": weights, "calibration": calibration,
                     "models": {key: model.state_dict() for key, model in _models(gan).items()},
                     "optimizers": {"g": gan.opt_g.state_dict(), "d": gan.opt_d.state_dict()}, "metrics": recorded}
            atomic_save(path, state)
            metrics = self.snapshot(stage, step, state["models"], conditioning=charged == limit)
            gan.reader.to(self.device)
            if stage in CAPS and _persistently_collapsed(folder, step, metrics, final=charged >= limit):
                condition = "collapsed"
        status = condition or ("complete" if step else "budget-exhausted")
        atomic_json(folder / "status.json", {"status": status, "saved_updates": step, "reserved_updates": charged,
                                              "checkpoint": str(path) if path.is_file() else None})
        print(f"{stage}: {status}. {step} saved / {charged} reserved updates.", flush=True)
